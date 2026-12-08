#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"
#include "v71_bc_buffers.hpp"

namespace hydra3::v71 {

namespace {

#ifdef HYDRA3_HAS_BC_RUST

using bc_detail::cp_async;
using bc_detail::GpuChunkSlot;
using bc_detail::kTokElemsV71;
using bc_detail::StreamDel;
using bc_detail::V71PinnedChunk;
using cli::Clock;

constexpr int kValB = 512;
constexpr int kValCandCap = 8192;
constexpr int kProbeB = 64;
constexpr std::size_t kProbeMaxDecs = 16384U;
constexpr std::size_t kG1MaxDecs = 1024U;

struct EvalGpuBufs {
    GpuChunkSlot c{};
    GpuArena arena;
    std::uint8_t* c_rank = nullptr;
    std::uint32_t* d_idx = nullptr;
    float* mb_tok = nullptr;
    std::int8_t* mb_desc = nullptr;
    std::uint32_t* mb_off = nullptr;
    std::uint8_t* mb_lc = nullptr;
    std::uint8_t* mb_ch = nullptr;
    std::uint32_t* d_meta = nullptr;
    float* d_logits = nullptr;
    float* d_val4 = nullptr;
    float* d_g1 = nullptr;
    float* d_probe = nullptr;
    double* d_acc = nullptr;

    template <typename Fn>
    void visit(const V71ModelConfig& cfg, std::size_t cc, const Fn& f) {
        const auto mb = static_cast<std::size_t>(kValB);
        const auto mc = static_cast<std::size_t>(kValCandCap);
        const auto g1n =
            static_cast<std::size_t>(cfg.depth) * static_cast<std::size_t>(cfg.heads) * 4U;
        f(c_rank, cc, true);
        f(d_idx, cc, true);
        f(mb_tok, mb * kTokElemsV71, true);
        f(mb_desc, mc * kActionWidth, true);
        f(mb_off, mb, true);
        f(mb_lc, mb, true);
        f(mb_ch, mb, true);
        f(d_meta, 2U, true);
        f(d_logits, mc, true);
        f(d_val4, mb * 4U, true);
        f(d_acc, kernels::kBcV71MetricsFloats, true);
        f(d_g1, g1n, true);
        f(d_probe, 10U, c.has_belief);
    }

    void init(const V71ModelConfig& cfg, std::size_t cc, std::size_t ac, cudaStream_t s) {
        c.init(cc, ac, !cfg.is_priv_critic && cfg.enable_belief_heads);
        ArenaPlanner plan;
        std::array<std::size_t, 13U> offs{};
        std::size_t k = 0U;
        visit(cfg, cc, [&](auto*& ptr, std::size_t n, bool on) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
            offs[k++] = (on && n > 0U) ? plan.reserve<T>(n, 64U) : 0U;
        });
        arena.allocate(plan.total_bytes(256U));
        arena.zero_async(s);
        k = 0U;
        visit(cfg, cc, [&](auto*& ptr, std::size_t n, bool on) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>;
            const std::size_t off = offs[k++];
            ptr = (on && n > 0U) ? arena.at<T>(off) : nullptr;
        });
        std::vector<std::uint32_t> hi(cc);
        std::ranges::iota(hi, 0U);
        cp_async(d_idx, hi.data(), cc * 4U, cudaMemcpyHostToDevice, s);
        cuda_check(cudaStreamSynchronize(s), "val idx sync");
    }
};

struct ProbeAccum {
    std::array<double, 5> bsum{};
    double bw = 0.0;
    std::vector<double> g1_s;
    std::vector<double> g1_s2;
    std::size_t g1_n = 0U;
    std::size_t probed = 0U;
    std::array<std::uint64_t, 256> b2_pos{};
    std::array<std::uint64_t, 256> b2_neg{};
    double b3_n = 0.0, b3_yt = 0.0, b3_yt2 = 0.0, b3_err = 0.0, b3_err2 = 0.0;
};

void compute_prf(double tp, double fp, double fn, double& pr, double& rc, double& f1) noexcept {
    pr = (tp + fp > 0.0) ? (tp / (tp + fp)) : 0.0;
    rc = (tp + fn > 0.0) ? (tp / (tp + fn)) : 0.0;
    f1 = (pr + rc > 0.0) ? (2.0 * pr * rc / (pr + rc)) : 0.0;
}

void probe_belief_and_g1(
    const V71PolicyParams& ep,
    const EvalGpuBufs& g,
    std::size_t n_decs,
    std::size_t max_decs,
    ProbeAccum& acc,
    cudaStream_t s
) {
    if (acc.probed >= kProbeMaxDecs || n_decs == 0U) {
        return;
    }
    const V71ModelConfig& cfg = ep.config();
    const int h = cfg.heads;
    const int hd = cfg.head_dim();
    const std::size_t dh = acc.g1_s.size();
    constexpr auto kProbeStep = static_cast<std::size_t>(kProbeB);
    const std::size_t denom = std::max<std::size_t>(max_decs, 1U);
    const std::size_t prop_budget = (kProbeMaxDecs * n_decs + denom - 1U) / denom;
    const std::size_t chunk_budget = std::min(
        {n_decs, kProbeMaxDecs - acc.probed, std::max<std::size_t>(kProbeStep, prop_budget)}
    );
    const std::size_t n_batches = (chunk_budget + kProbeStep - 1U) / kProbeStep;
    const std::size_t slack = n_decs - chunk_budget;
    V71TrainWorkspace tws(cfg, kProbeB, 0, ep.precision());
    V71PolicyTrainer tr(16U * 1024U * 1024U, false);
    const DeviceProfile& dev_prof = hydra3::query_device_profile();
    const bool g4_w3 = (ep.precision() == PrecisionMode::Bf16Sr) && dev_prof.is_g4 &&
        ((cfg.width % 8) == 0) && ((cfg.ff % 8) == 0) && (tws.v_bank_bf16 != nullptr) &&
        !tws.blocks.empty() && (tws.blocks[0].ln_attn_bf16 != nullptr);
    const bool g4_w4_base = g4_w3 && (hd == 64);
    std::vector<float> hg1(dh * 4U);

    for (std::size_t j = 0U; j < n_batches; ++j) {
        const std::size_t done_in_chunk = j * kProbeStep;
        const std::size_t np_u = std::min<std::size_t>(kProbeStep, chunk_budget - done_in_chunk);
        const int np = static_cast<int>(np_u);
        const std::size_t pos =
            (n_batches <= 1U) ? 0U : (done_in_chunk + (j * slack) / (n_batches - 1U));
        kernels::BcV71GatherViews gv{};
        gv.row_idx = g.d_idx + pos;
        gv.src_tok = g.c.tok;
        gv.dst_tok_f32 = g.mb_tok;
        kernels::launch_v71_bc_gather_minibatch({np, static_cast<int>(kTokElemsV71), 0}, gv, s);
        V71ForwardInputs fi{};
        fi.tokens_f32 = g.mb_tok;
        fi.batch = np;
        fi.expect_backward = false;
        tr.forward(ep, tws, fi, s);

        if (acc.g1_n < kG1MaxDecs) {
            cuda_check(cudaMemsetAsync(g.d_g1, 0, dh * 16U, s), "val zero g1");
            for (int l = 0; l < cfg.depth; ++l) {
                const auto lu = static_cast<std::size_t>(l);
                const auto& ba = tws.blocks[lu];
                const auto& b_ids = ep.ids().blocks[lu];
                float* gl = g.d_g1 + lu * static_cast<std::size_t>(h) * 4U;
                if (dev_prof.is_h100 && g4_w4_base && ba.qgkv_bf16 != nullptr &&
                    ba.attn_gated_bf16 != nullptr) {
                    const kernels::AttnG1FusedQkConfig
                        fq_cfg{np, kTokenCount, h, hd, 0.125F, cfg.rms_eps, true};
                    const kernels::AttnG1FusedQkFwdViews fq_v{
                        ba.qgkv_bf16,
                        ep.f32_ptr(b_ids.q_norm),
                        ep.f32_ptr(b_ids.k_norm),
                        ba.attn_gated_bf16,
                        nullptr,
                        nullptr,
                        nullptr,
                        nullptr,
                        gl
                    };
                    if (kernels::try_launch_v71_attn_g1_fused_qk_fwd_h100(fq_cfg, fq_v, s)) {
                        continue;
                    }
                }
                if (g4_w4_base && ba.qgkv_bf16 != nullptr && ba.q_norm_bf16 != nullptr &&
                    ba.k_norm_bf16 != nullptr && ba.attn_gated_bf16 != nullptr) {
                    kernels::AttnG1TcG4FwdViews av{};
                    av.out_gated_bf16 = ba.attn_gated_bf16;
                    av.g1_head_stats = gl;
                    av.q_norm_bf16 = ba.q_norm_bf16;
                    av.k_norm_bf16 = ba.k_norm_bf16;
                    av.qgkv_bf16 = ba.qgkv_bf16;
                    kernels::launch_v71_attn_g1_fwd_tc_g4({np, kTokenCount, h, hd, true}, av, s);
                } else {
                    kernels::launch_v71_attn_g1_fwd(
                        {np, kTokenCount, h, hd, true},
                        {ba.q_norm, ba.k_norm, ba.qgkv, ba.attn_gated, nullptr, nullptr, gl},
                        s
                    );
                }
            }
            cp_async(hg1.data(), g.d_g1, dh * 16U, cudaMemcpyDeviceToHost, s);
            cuda_check(cudaStreamSynchronize(s), "val g1 sync");
            for (std::size_t i = 0U; i < dh; ++i) {
                acc.g1_s[i] += static_cast<double>(hg1[i * 4U]);
                acc.g1_s2[i] += static_cast<double>(hg1[i * 4U + 1U]);
            }
            acc.g1_n += static_cast<std::size_t>(np);
        }
        if (g.c.has_belief) {
            kernels::BeliefV71Config bcfg{};
            bcfg.batch = np;
            bcfg.rank = cfg.belief_rank;
            bcfg.b3_bins = cfg.hl_gauss_bins;
            bcfg.b3_classes = cfg.b3_outcome_classes;
            kernels::BeliefV71LossViews blv{};
            blv.b1_logits = tws.b1_logits;
            blv.b1_target = g.c.b1 + pos * 34U;
            blv.b2a_logits = tws.b2a_logits;
            blv.b2a_target = g.c.b2a + pos * 3U;
            blv.b2b_logits = tws.b2b_logits;
            blv.b2b_wait_mask = g.c.b2b + pos * 3U;
            blv.d_losses_out = g.d_probe;
            kernels::launch_v71_belief_loss_bwd(bcfg, blv, s);

            cuda_check(cudaMemsetAsync(g.d_probe + 3, 0, sizeof(float), s), "val zero hl");
            kernels::launch_v71_hl_gauss_loss_bwd(
                {np, cfg.hl_gauss_bins, -1.0F, 1.0F, 0.075F, 1.0F},
                {tws.b3_hl_logits, g.c.b3d + pos, nullptr, nullptr, g.d_probe + 3, nullptr},
                s
            );
            kernels::BcV71LossConfig lcfg{};
            lcfg.batch = np;
            lcfg.b3_classes = cfg.b3_outcome_classes;
            kernels::BcV71LossViews lv{};
            lv.b3_cls_logits = tws.b3_cls_logits;
            lv.b3_outcome = g.c.b3c + pos;
            lv.d_losses_out = g.d_probe + 4;
            kernels::launch_v71_bc_loss_bwd(lcfg, lv, s);

            std::array<float, 10> hp{};
            const auto npu = static_cast<std::size_t>(np);
            const auto bins = static_cast<std::size_t>(cfg.hl_gauss_bins);
            std::vector<float> hb2l(npu * 3U);
            std::vector<float> hb3l(npu * bins);
            std::vector<float> hb3d(npu);
            std::vector<std::uint8_t> hb2t(npu * 3U);
            cp_async(hp.data(), g.d_probe, 40U, cudaMemcpyDeviceToHost, s);
            cp_async(hb2l.data(), tws.b2a_logits, npu * 12U, cudaMemcpyDeviceToHost, s);
            cp_async(hb2t.data(), g.c.b2a + pos * 3U, npu * 3U, cudaMemcpyDeviceToHost, s);
            cp_async(hb3l.data(), tws.b3_hl_logits, npu * bins * 4U, cudaMemcpyDeviceToHost, s);
            cp_async(hb3d.data(), g.c.b3d + pos, npu * 4U, cudaMemcpyDeviceToHost, s);
            cuda_check(cudaStreamSynchronize(s), "val belief sync");
            const auto w = static_cast<double>(np);
            for (std::size_t i = 0U; i < 4U; ++i) {
                acc.bsum[i] += w * static_cast<double>(hp[i]);
            }
            acc.bsum[4] += w * static_cast<double>(hp[7]);
            acc.bw += w;
            for (std::size_t i = 0U; i < npu * 3U; ++i) {
                if (hb2t[i] <= 1U) {
                    const double p = 1.0 / (1.0 + std::exp(-static_cast<double>(hb2l[i])));
                    const auto bin = static_cast<std::size_t>(
                        std::clamp<long>(std::lround(p * 255.0), 0L, 255L)
                    );
                    ++(hb2t[i] == 1U ? acc.b2_pos[bin] : acc.b2_neg[bin]);
                }
            }
            for (std::size_t i = 0U; i < npu && bins > 0U; ++i) {
                const float* row = hb3l.data() + i * bins;
                const float mx = *std::max_element(row, row + bins);
                double se = 0.0;
                double ev = 0.0;
                for (std::size_t k = 0U; k < bins; ++k) {
                    const double ex = std::exp(static_cast<double>(row[k] - mx));
                    const double c =
                        -1.0 + (2.0 * (static_cast<double>(k) + 0.5) / static_cast<double>(bins));
                    se += ex;
                    ev += ex * c;
                }
                const double pred = (se > 0.0) ? (ev / se) : 0.0;
                const auto yt = static_cast<double>(hb3d[i]);
                const double err = pred - yt;
                acc.b3_n += 1.0;
                acc.b3_yt += yt;
                acc.b3_yt2 += yt * yt;
                acc.b3_err += err;
                acc.b3_err2 += err * err;
            }
        }
        acc.probed += static_cast<std::size_t>(np);
    }
}

struct EvalCtx {
    const V71PolicyParams* ep = nullptr;
    V71ForwardWorkspace* ws = nullptr;
    V71PolicyRunner* runner = nullptr;
    const EvalGpuBufs* g = nullptr;
    ProbeAccum* acc = nullptr;
    cudaStream_t s = nullptr;
};

void eval_chunk_v71(
    const H3BcV71ChunkDst& host,
    const H3BcChunkMeta& cm,
    std::size_t max_decs,
    const EvalCtx& ctx,
    std::size_t& seen
) {
    const EvalGpuBufs& g = *ctx.g;
    cudaStream_t s = ctx.s;
    const std::size_t use_n = std::min(cm.decisions, max_decs - seen);
    g.c.upload_async(host, cm, s);
    cp_async(g.c_rank, host.final_rank_u8, cm.decisions, cudaMemcpyHostToDevice, s);

    std::size_t pos = 0U;
    while (pos < use_n) {
        const std::size_t lim = std::min<std::size_t>(kValB, use_n - pos);
        std::size_t n_sub = 0U;
        std::size_t sum_a = 0U;
        while (n_sub < lim) {
            const auto lc = static_cast<std::size_t>(host.legal_u8[pos + n_sub]);
            if (n_sub > 0U && sum_a + lc > static_cast<std::size_t>(kValCandCap)) {
                break;
            }
            sum_a += lc;
            ++n_sub;
        }
        if (n_sub == 0U) {
            break;
        }
        const int n_i = static_cast<int>(n_sub);
        const int tc = static_cast<int>(std::min<std::size_t>(sum_a, kValCandCap));
        kernels::BcV71GatherViews gv{};
        gv.row_idx = g.d_idx + pos;
        gv.src_tok = g.c.tok;
        gv.src_desc = g.c.act;
        gv.src_off = g.c.off;
        gv.src_lc = g.c.lc;
        gv.src_ch = g.c.ch;
        gv.dst_tok_f32 = g.mb_tok;
        gv.dst_desc = g.mb_desc;
        gv.dst_off = g.mb_off;
        gv.dst_lc = g.mb_lc;
        gv.dst_ch = g.mb_ch;
        gv.dst_total_cands = g.d_meta;
        gv.dst_overflow_cnt = g.d_meta + 1;
        kernels::launch_v71_bc_gather_minibatch(
            {n_i, static_cast<int>(kTokElemsV71), kValCandCap},
            gv,
            s
        );
        ctx.runner->forward(
            *ctx.ep,
            *ctx.ws,
            {g.mb_tok, g.mb_desc, g.mb_off, g.mb_lc, nullptr, n_i, tc, kValCandCap},
            {g.d_logits, g.d_val4, nullptr, nullptr},
            s
        );
        kernels::launch_v71_bc_eval_metrics(
            n_i,
            kValCandCap,
            {g.d_logits, g.mb_desc, g.mb_off, g.mb_lc, g.mb_ch, g.d_val4, g.c_rank + pos, g.d_acc},
            s
        );
        pos += n_sub;
        seen += n_sub;
    }
    probe_belief_and_g1(*ctx.ep, g, use_n, max_decs, *ctx.acc, s);
    cuda_check(cudaStreamSynchronize(s), "val chunk sync");
}

void finalize_eval(
    const std::array<double, kernels::kBcV71MetricsFloats>& m,
    const ProbeAccum& acc,
    const V71ModelConfig& cfg,
    V71BcEvalResult& r
) {
    r.decisions = static_cast<std::uint64_t>(std::llround(m[0]));
    r.trainable = static_cast<std::uint64_t>(std::llround(m[1]));
    r.discard_n = static_cast<std::uint64_t>(std::llround(m[6]));
    r.call_n = static_cast<std::uint64_t>(std::llround(m[10]));
    r.riichi_n = static_cast<std::uint64_t>(std::llround(m[16]));
    r.logit_max_abs = m[31];
    if (r.trainable > 0U) {
        const double inv = 1.0 / static_cast<double>(r.trainable);
        r.ce_loss = m[2] * inv;
        r.top1_acc = m[3] * inv;
        r.top3_acc = m[4] * inv;
        r.entropy = m[5] * inv;
        r.mean_conf = m[29] * inv;
        r.logit_std = m[30] * inv;
        r.overconf = r.mean_conf - r.top1_acc;
    }
    if (r.discard_n > 0U) {
        const double inv = 1.0 / static_cast<double>(r.discard_n);
        r.discard_ce = m[7] * inv;
        r.discard_top1 = m[8] * inv;
        r.discard_top3 = m[9] * inv;
    }
    if (r.call_n > 0U) {
        const double inv = 1.0 / static_cast<double>(r.call_n);
        r.call_ce = m[11] * inv;
        r.call_top1 = m[12] * inv;
        compute_prf(m[13], m[14], m[15], r.call_prec, r.call_rec, r.call_f1);
    }
    if (r.riichi_n > 0U) {
        const double inv = 1.0 / static_cast<double>(r.riichi_n);
        r.riichi_ce = m[17] * inv;
        r.riichi_top1 = m[18] * inv;
        compute_prf(m[19], m[20], m[21], r.riichi_prec, r.riichi_rec, r.riichi_f1);
    }
    if (r.decisions > 0U) {
        const double inv = 1.0 / static_cast<double>(r.decisions);
        r.value_loss = m[22] * inv;
        r.value_brier = m[23] * inv;
        r.value_top1 = m[24] * inv;
        for (std::size_t c = 0U; c < 4U; ++c) {
            r.value_p_mean[c] = m[25U + c] * inv;
        }
    }
    if (acc.bw > 0.0) {
        const double inv = 1.0 / acc.bw;
        r.b1_loss = acc.bsum[0] * inv;
        r.b2a_loss = acc.bsum[1] * inv;
        r.b2b_loss = acc.bsum[2] * inv;
        r.b3_hl_loss = acc.bsum[3] * inv;
        r.b3_cls_loss = acc.bsum[4] * inv;
    }
    if (acc.g1_n > 0U && !acc.g1_s.empty()) {
        const double den =
            static_cast<double>(acc.g1_n) * kTokenCount * static_cast<double>(cfg.head_dim());
        double mn_sd = std::numeric_limits<double>::infinity();
        double mn_mu = std::numeric_limits<double>::infinity();
        double mx_mu = -std::numeric_limits<double>::infinity();
        int dead = 0;
        for (std::size_t i = 0U; i < acc.g1_s.size(); ++i) {
            const double mu = acc.g1_s[i] / den;
            const double sd = std::sqrt(std::max(0.0, acc.g1_s2[i] / den - mu * mu));
            mn_sd = std::min(mn_sd, sd);
            mn_mu = std::min(mn_mu, mu);
            mx_mu = std::max(mx_mu, mu);
            dead += (sd < 0.01 || mu < 0.05 || mu > 0.95) ? 1 : 0;
        }
        r.g1_min_head_std = mn_sd;
        r.g1_min_head_mean = mn_mu;
        r.g1_max_head_mean = mx_mu;
        r.g1_dead_heads = dead;
    }
    double tot_pos = 0.0;
    double tot_neg = 0.0;
    for (std::size_t b = 0U; b < 256U; ++b) {
        tot_pos += static_cast<double>(acc.b2_pos[b]);
        tot_neg += static_cast<double>(acc.b2_neg[b]);
    }
    if (tot_pos > 0.0 && tot_neg > 0.0) {
        double cum_neg = 0.0;
        double auc = 0.0;
        for (std::size_t b = 0U; b < 256U; ++b) {
            const auto p = static_cast<double>(acc.b2_pos[b]);
            const auto n = static_cast<double>(acc.b2_neg[b]);
            auc += p * (cum_neg + 0.5 * n);
            cum_neg += n;
        }
        r.b2_tenpai_auroc = auc / (tot_pos * tot_neg);
    }
    if (acc.b3_n > 1.0) {
        const double inv = 1.0 / acc.b3_n;
        const double vt = std::max(acc.b3_yt2 * inv - (acc.b3_yt * inv) * (acc.b3_yt * inv), 1e-12);
        const double ve =
            std::max(acc.b3_err2 * inv - (acc.b3_err * inv) * (acc.b3_err * inv), 0.0);
        r.b3_hlgauss_ev = 1.0 - ve / vt;
    }
}

#endif

}  // namespace

V71BcEvalResult run_v71_bc_validation_mjai(
    const H3BcManifest* manifest,
    const V71PolicyParams& params,
    V71PolicyRunner& runner,
    const V71BcOptions& opt,
    cudaStream_t stream
) {
#ifndef HYDRA3_HAS_BC_RUST
    (void)manifest;
    (void)params;
    (void)runner;
    (void)opt;
    (void)stream;
    throw std::runtime_error("run_v71_bc_validation_mjai requires HYDRA3_HAS_BC_RUST=1");
#else
    V71BcEvalResult res{};
    if (manifest == nullptr || opt.val_decisions == 0U) {
        return res;
    }
    if (hydra3::query_device_profile().is_h100) {
        const char* const env = std::getenv("HYDRA3_H100_BC_EVAL_FAST");
        if (env == nullptr || env[0] != '0') {
            return bc_detail::run_v71_bc_validation_mjai_h100(
                manifest,
                params,
                runner,
                opt,
                stream
            );
        }
    }
    const auto t0 = Clock::now();
    std::unique_ptr<V71PolicyParams> eval_copy;
    const V71PolicyParams* ep = &params;
    if (params.precision() != opt.eval_precision) {
        eval_copy = std::make_unique<V71PolicyParams>(params.config(), opt.eval_precision);
        cp_async(
            eval_copy->f32_base(),
            params.f32_base(),
            params.total_numel() * sizeof(float),
            cudaMemcpyDeviceToDevice,
            stream
        );
        if (opt.eval_precision == PrecisionMode::Bf16Sr) {
            eval_copy->sync_bf16_from_f32(false, 0ULL, 0U, stream);
        }
        ep = eval_copy.get();
    }

    const std::size_t cc = std::min<std::size_t>(opt.val_decisions, 16384U);
    const std::size_t ac = cc * 16U;
    V71ForwardWorkspace ws(ep->config(), kValB, kValCandCap, ep->precision());
    EvalGpuBufs g{};
    g.init(ep->config(), cc, ac, stream);

    const std::string assets_s = opt.assets_dir.string();
    H3BcV71StreamOpts so{};
    so.use_val = 1;
    so.chunk_decisions = cc;
    so.max_action_rows = ac;
    so.num_workers = opt.num_workers;
    so.has_shuffle_seed = 1;
    so.shuffle_seed = derive_seed(opt.seed, "bc_v71/val", 0ULL);
    so.grp_lambda_mc = 1.0F;
    so.assets_dir_or_null = assets_s.empty() ? nullptr : assets_s.c_str();
    so.actor_weight_min = 1.0F;
    so.actor_weight_max = 1.0F;
    so.critic_subsample_kyoku = 0;

    std::unique_ptr<H3BcV71Stream, StreamDel> st(h3_bc_v71_stream_open(manifest, &so));
    if (!st) {
        throw std::runtime_error(std::string("h3_bc_v71_stream_open (val): ") + h3_bc_last_error());
    }
    std::array<V71PinnedChunk, 2> chunks{V71PinnedChunk(cc, ac), V71PinnedChunk(cc, ac)};

    std::size_t cur = 0U;
    H3BcChunkMeta cur_cm{};
    int cur_rc = h3_bc_v71_stream_next(st.get(), &chunks[cur].dst, &cur_cm);
    if (cur_rc < 0) {
        throw std::runtime_error(std::string("h3_bc_v71_stream_next (val): ") + h3_bc_last_error());
    }
    const auto dh =
        static_cast<std::size_t>(ep->config().depth) * static_cast<std::size_t>(ep->config().heads);
    ProbeAccum acc{{}, 0.0, std::vector<double>(dh, 0.0), std::vector<double>(dh, 0.0), 0U, 0U};

    const EvalCtx ctx{ep, &ws, &runner, &g, &acc, stream};
    std::size_t seen = 0U;
    while (cur_rc > 0 && cur_cm.decisions > 0U && seen < opt.val_decisions) {
        const std::size_t nxt = 1U - cur;
        H3BcChunkMeta nxt_cm{};
        int nxt_rc = 0;
        std::string nxt_err;
        std::jthread pf;
        const bool want = (seen + cur_cm.decisions) < opt.val_decisions;
        if (want) {
            pf = std::jthread([&] {
                nxt_rc = h3_bc_v71_stream_next(st.get(), &chunks[nxt].dst, &nxt_cm);
                if (nxt_rc < 0) {
                    nxt_err = h3_bc_last_error();
                }
            });
        }
        eval_chunk_v71(chunks[cur].dst, cur_cm, opt.val_decisions, ctx, seen);
        if (pf.joinable()) {
            pf.join();
        }
        if (!want) {
            break;
        }
        if (nxt_rc < 0) {
            throw std::runtime_error("h3_bc_v71_stream_next (val): " + nxt_err);
        }
        cur = nxt;
        cur_cm = nxt_cm;
        cur_rc = nxt_rc;
    }

    std::array<double, kernels::kBcV71MetricsFloats> h_acc{};
    cp_async(h_acc.data(), g.d_acc, h_acc.size() * 8U, cudaMemcpyDeviceToHost, stream);
    cuda_check(cudaStreamSynchronize(stream), "v71 val sync");
    finalize_eval(h_acc, acc, ep->config(), res);
    probe_v71_weight_canaries(*ep, stream, res);
    if (res.decisions == 0U) {
        throw std::runtime_error("run_v71_bc_validation_mjai produced 0 validation decisions");
    }
    res.elapsed_ms = cli::elapsed_ms(t0, Clock::now());
    return res;
#endif
}

}  // namespace hydra3::v71
