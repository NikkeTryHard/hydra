#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/arch/h100_tf32.cuh"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/shared_fwd_ws.hpp"
#include "hydra3/v71/trainer.hpp"
#include "v71_bc_buffers.hpp"

namespace hydra3::v71 {

#ifdef HYDRA3_HAS_BC_RUST

namespace {

using namespace bc_detail;
using cli::Clock;

constexpr int kValB = 512;
constexpr int kValCandCap = 8192;
constexpr int kProbeSpanB = 64;
constexpr int kProbeH100B = 128;
constexpr std::size_t kProbeMaxDecs = 16384U;
constexpr std::size_t kG1MaxDecs = 1024U;
constexpr std::size_t kProbeBufCap = 1024U;
constexpr std::size_t kMaxFlushSpans = 16U;

struct ProbeSpan {
    std::size_t src_pos = 0U;
    std::size_t np = 0U;
    std::size_t buf_row = 0U;
};

struct ProbeAccumH100 {
    std::array<double, 5> bsum{};
    double bw = 0.0;
    std::vector<double> g1_s;
    std::vector<double> g1_s2;
    std::size_t g1_n = 0U;
    std::size_t probed = 0U;
    std::array<std::uint64_t, 256> b2_pos{};
    std::array<std::uint64_t, 256> b2_neg{};
    double b3_n = 0.0;
    double b3_yt = 0.0;
    double b3_yt2 = 0.0;
    double b3_err = 0.0;
    double b3_err2 = 0.0;
};

void compute_prf(double tp, double fp, double fn, double& pr, double& rc, double& f1) noexcept {
    pr = (tp + fp > 0.0) ? (tp / (tp + fp)) : 0.0;
    rc = (tp + fn > 0.0) ? (tp / (tp + fn)) : 0.0;
    f1 = (pr + rc > 0.0) ? (2.0 * pr * rc / (pr + rc)) : 0.0;
}

struct H100EvalGpuBufs {
    std::array<GpuChunkSlot, 2> slots{};
    GpuArena arena;
    std::array<std::uint8_t*, 2> c_rank{nullptr, nullptr};
    std::uint32_t* d_idx = nullptr;
    std::uint32_t* d_g1_idx = nullptr;
    float* d_probe_tok = nullptr;
    float* d_probe_enc = nullptr;
    std::uint8_t* mb_ch = nullptr;
    std::uint32_t* d_meta = nullptr;
    float* d_g1 = nullptr;
    float* d_probe_all = nullptr;
    double* d_acc = nullptr;
    bool has_belief = false;

    template <typename Fn>
    void visit(const V71ModelConfig& cfg, std::size_t cc, const Fn& f) {
        const auto mb = static_cast<std::size_t>(kValB);
        const auto tok_w =
            static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(cfg.width);
        const auto g1n =
            static_cast<std::size_t>(cfg.depth) * static_cast<std::size_t>(cfg.heads) * 4U;
        f(c_rank[0], cc, true);
        f(c_rank[1], cc, true);
        f(d_idx, cc, true);
        f(d_g1_idx, kG1MaxDecs, true);
        f(d_probe_tok, static_cast<std::size_t>(kProbeH100B) * kTokElemsV71, true);
        f(d_probe_enc, kProbeBufCap * tok_w, has_belief);
        f(mb_ch, mb, true);
        f(d_meta, 2U, true);
        f(d_acc, kernels::kBcV71MetricsFloats, true);
        f(d_g1, g1n, true);
        f(d_probe_all, kMaxFlushSpans * 10U, has_belief);
    }

    void init(const V71ModelConfig& cfg, std::size_t cc, std::size_t ac, cudaStream_t s) {
        has_belief = !cfg.is_priv_critic && cfg.enable_belief_heads;
        slots[0].init(cc, ac, has_belief);
        slots[1].init(cc, ac, has_belief);
        ArenaPlanner plan;
        std::array<std::size_t, 11U> offs{};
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
        cli::PinnedBuffer<std::uint32_t> hi(cc);
        std::iota(hi.data(), hi.data() + cc, 0U);
        cp_async(d_idx, hi.data(), cc * sizeof(std::uint32_t), cudaMemcpyHostToDevice, s);
        cuda_check(cudaStreamSynchronize(s), "h100 val idx sync");
    }
};

struct H100ValContext {
    const V71PolicyParams* ep = nullptr;
    V71PolicyRunner* runner = nullptr;
    V71SharedForwardWorkspace* sh_ws = nullptr;
    V71RolloutGraphRunner* gr_run = nullptr;
    V71TrainWorkspace* tws = nullptr;
    V71PolicyTrainer* tr = nullptr;
    const H100EvalGpuBufs* g = nullptr;
    ProbeAccumH100* acc = nullptr;
    cli::PinnedBuffer<std::uint32_t>* h_g1_idx = nullptr;
    cli::PinnedBuffer<float>* h_g1 = nullptr;
    cli::PinnedBuffer<float>* h_probe_all = nullptr;
    cli::PinnedBuffer<float>* h_b2l = nullptr;
    cli::PinnedBuffer<float>* h_b3l = nullptr;
    cudaStream_t s = nullptr;
};

[[nodiscard]] std::vector<ProbeSpan> build_probe_spans(
    std::size_t n_decs,
    std::size_t max_decs,
    std::size_t already_probed
) {
    std::vector<ProbeSpan> out;
    if (already_probed >= kProbeMaxDecs || n_decs == 0U) {
        return out;
    }
    constexpr auto kStep = static_cast<std::size_t>(kProbeSpanB);
    const std::size_t denom = std::max<std::size_t>(max_decs, 1U);
    const std::size_t prop_budget = (kProbeMaxDecs * n_decs + denom - 1U) / denom;
    const std::size_t chunk_budget = std::min(
        {n_decs, kProbeMaxDecs - already_probed, std::max<std::size_t>(kStep, prop_budget)}
    );
    const std::size_t n_batches = (chunk_budget + kStep - 1U) / kStep;
    const std::size_t slack = n_decs - chunk_budget;
    out.reserve(n_batches);
    for (std::size_t j = 0U; j < n_batches; ++j) {
        const std::size_t done = j * kStep;
        const std::size_t np = std::min<std::size_t>(kStep, chunk_budget - done);
        const std::size_t pos = (n_batches <= 1U) ? 0U : (done + (j * slack) / (n_batches - 1U));
        out.push_back({pos, np, 0U});
    }
    return out;
}

void run_g1_probe_h100(
    const H100ValContext& ctx,
    const GpuChunkSlot& slot,
    const std::vector<ProbeSpan>& spans,
    std::size_t g1_start_override = std::numeric_limits<std::size_t>::max()
) {
    ProbeAccumH100& acc = *ctx.acc;
    const std::size_t init_g1_n = (g1_start_override != std::numeric_limits<std::size_t>::max())
        ? g1_start_override
        : acc.g1_n;
    if (init_g1_n >= kG1MaxDecs || spans.empty()) {
        return;
    }
    const V71PolicyParams& ep = *ctx.ep;
    const V71ModelConfig& cfg = ep.config();
    const int h = cfg.heads;
    const int hd = cfg.head_dim();
    const std::size_t dh = acc.g1_s.size();
    cudaStream_t s = ctx.s;

    // Preserve exact span boundary count of bc_eval_v71.cpp (g1 runs on every span started while
    // acc.g1_n < kG1MaxDecs).
    std::size_t g1_rows = 0U;
    std::size_t sim_n = init_g1_n;
    for (const ProbeSpan& sp : spans) {
        if (sim_n >= kG1MaxDecs) {
            break;
        }
        for (std::size_t k = 0U; k < sp.np && (init_g1_n + g1_rows) < kG1MaxDecs; ++k) {
            ctx.h_g1_idx->data()[g1_rows++] = static_cast<std::uint32_t>(sp.src_pos + k);
        }
        sim_n += sp.np;
    }
    if (g1_rows == 0U) {
        return;
    }
    cp_async(
        ctx.g->d_g1_idx,
        ctx.h_g1_idx->data(),
        g1_rows * sizeof(std::uint32_t),
        cudaMemcpyHostToDevice,
        s
    );
    cuda_check(cudaMemsetAsync(ctx.g->d_g1, 0, dh * 4U * sizeof(float), s), "h100 val zero g1");

    const PrecisionMode prec = ep.precision();
    const bool g4_w4_base = (prec == PrecisionMode::Bf16Sr) && ((cfg.width % 8) == 0) &&
        ((cfg.ff % 8) == 0) && (hd == 64) && (ctx.tws->v_bank_bf16 != nullptr) &&
        !ctx.tws->blocks.empty() && (ctx.tws->blocks[0].ln_attn_bf16 != nullptr);

    for (std::size_t off = 0U; off < g1_rows; off += static_cast<std::size_t>(kProbeH100B)) {
        const int np = static_cast<int>(
            std::min<std::size_t>(static_cast<std::size_t>(kProbeH100B), g1_rows - off)
        );
        kernels::BcV71GatherViews gv{};
        gv.row_idx = ctx.g->d_g1_idx + off;
        gv.src_tok = slot.tok;
        gv.dst_tok_f32 = ctx.g->d_probe_tok;
        kernels::launch_v71_bc_gather_minibatch({np, static_cast<int>(kTokElemsV71), 0}, gv, s);

        V71ForwardInputs fi{};
        fi.tokens_f32 = ctx.g->d_probe_tok;
        fi.batch = np;
        fi.expect_backward = false;
        fi.run_critic = false;
        fi.run_value_hl = false;
        fi.run_belief_b12 = false;
        fi.run_belief_b3 = false;
        ctx.tr->forward(ep, *ctx.tws, fi, s);

        for (int l = 0; l < cfg.depth; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            const auto& ba = ctx.tws->blocks[lu];
            const auto& b_ids = ep.ids().blocks[lu];
            float* gl = ctx.g->d_g1 + lu * static_cast<std::size_t>(h) * 4U;
            if (g4_w4_base && ba.qgkv_bf16 != nullptr && ba.attn_gated_bf16 != nullptr) {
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
            if (prec == PrecisionMode::Fp32 && ba.qgkv != nullptr && ba.attn_gated != nullptr) {
                const kernels::AttnG1FusedQkTf32Config
                    f_cfg{np, kTokenCount, h, hd, cfg.rms_eps, true};
                const kernels::AttnG1FusedQkFp32FwdViews f_v{
                    ba.qgkv,
                    ep.f32_ptr(b_ids.q_norm),
                    ep.f32_ptr(b_ids.k_norm),
                    ba.attn_gated,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    gl
                };
                if (kernels::try_launch_v71_attn_g1_fused_qk_fwd_fp32_h100(f_cfg, f_v, s)) {
                    continue;
                }
            }
            if (prec == PrecisionMode::Tf32 && ba.qgkv != nullptr && ba.attn_gated != nullptr) {
                const kernels::AttnG1FusedQkTf32Config
                    t_cfg{np, kTokenCount, h, hd, cfg.rms_eps, true};
                const kernels::AttnG1FusedQkTf32FwdViews t_v{
                    ba.qgkv,
                    ep.f32_ptr(b_ids.q_norm),
                    ep.f32_ptr(b_ids.k_norm),
                    ba.attn_gated,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr,
                    gl
                };
                if (kernels::try_launch_v71_attn_g1_fused_qk_fwd_tf32_h100(t_cfg, t_v, s)) {
                    continue;
                }
            }
            kernels::launch_v71_attn_g1_fwd(
                {np, kTokenCount, h, hd, true},
                {ba.q_norm, ba.k_norm, ba.qgkv, ba.attn_gated, nullptr, nullptr, gl},
                s
            );
        }
    }

    cp_async(ctx.h_g1->data(), ctx.g->d_g1, dh * 4U * sizeof(float), cudaMemcpyDeviceToHost, s);
    cuda_check(cudaStreamSynchronize(s), "h100 val g1 sync");
    for (std::size_t i = 0U; i < dh; ++i) {
        acc.g1_s[i] += static_cast<double>(ctx.h_g1->data()[i * 4U]);
        acc.g1_s2[i] += static_cast<double>(ctx.h_g1->data()[i * 4U + 1U]);
    }
    acc.g1_n += g1_rows;
}

void flush_belief_spans_h100(
    const H100ValContext& ctx,
    const GpuChunkSlot& slot,
    const H3BcV71ChunkDst& host,
    const std::vector<ProbeSpan>& spans,
    std::size_t start_idx,
    std::size_t end_idx
) {
    if (!ctx.g->has_belief || start_idx >= end_idx) {
        return;
    }
    const V71PolicyParams& ep = *ctx.ep;
    const V71ModelConfig& cfg = ep.config();
    const auto bins = static_cast<std::size_t>(cfg.hl_gauss_bins);
    const auto cls = static_cast<std::size_t>(cfg.b3_outcome_classes);
    const auto tok_w = static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(cfg.width);
    cudaStream_t s = ctx.s;

    std::size_t total_rows = 0U;
    for (std::size_t j = start_idx; j < end_idx; ++j) {
        total_rows += spans[j].np;
    }
    if (total_rows == 0U) {
        return;
    }

    // Group spans into <= kProbeH100B (128) batches for forward_belief_from_enc, then evaluate
    // exact per-span (np <= 64) loss reductions to preserve bit-identical per-batch denominators.
    std::size_t cur_j = start_idx;
    std::size_t out_row_off = 0U;
    while (cur_j < end_idx) {
        std::size_t grp_end = cur_j;
        std::size_t grp_rows = 0U;
        const std::size_t grp_buf_base = spans[cur_j].buf_row;
        while (grp_end < end_idx &&
               grp_rows + spans[grp_end].np <= static_cast<std::size_t>(kProbeH100B)) {
            grp_rows += spans[grp_end].np;
            ++grp_end;
        }
        ctx.tr->forward_belief_from_enc(
            ep,
            *ctx.tws,
            ctx.g->d_probe_enc + grp_buf_base * tok_w,
            static_cast<int>(grp_rows),
            s
        );
        std::size_t loc = 0U;
        for (std::size_t j = cur_j; j < grp_end; ++j) {
            const ProbeSpan& sp = spans[j];
            const int np = static_cast<int>(sp.np);
            const std::size_t span_slot = j - start_idx;
            float* d_p = ctx.g->d_probe_all + span_slot * 10U;

            kernels::BeliefV71Config bcfg{};
            bcfg.batch = np;
            bcfg.rank = cfg.belief_rank;
            bcfg.b3_bins = cfg.hl_gauss_bins;
            bcfg.b3_classes = cfg.b3_outcome_classes;
            kernels::BeliefV71LossViews blv{};
            blv.b1_logits = ctx.tws->b1_logits + loc * 34U * 4U;
            blv.b1_target = slot.b1 + sp.src_pos * 34U;
            blv.b2a_logits = ctx.tws->b2a_logits + loc * 3U;
            blv.b2a_target = slot.b2a + sp.src_pos * 3U;
            blv.b2b_logits = ctx.tws->b2b_logits + loc * 3U * 34U;
            blv.b2b_wait_mask = slot.b2b + sp.src_pos * 3U;
            blv.d_losses_out = d_p;
            kernels::launch_v71_belief_loss_bwd(bcfg, blv, s);

            cuda_check(cudaMemsetAsync(d_p + 3, 0, sizeof(float), s), "h100 val zero hl");
            kernels::launch_v71_hl_gauss_loss_bwd(
                {np, cfg.hl_gauss_bins, -1.0F, 1.0F, 0.075F, 1.0F},
                {ctx.tws->b3_hl_logits + loc * bins,
                 slot.b3d + sp.src_pos,
                 nullptr,
                 nullptr,
                 d_p + 3,
                 nullptr},
                s
            );
            kernels::BcV71LossConfig lcfg{};
            lcfg.batch = np;
            lcfg.b3_classes = cfg.b3_outcome_classes;
            kernels::BcV71LossViews lv{};
            lv.b3_cls_logits = ctx.tws->b3_cls_logits + loc * cls;
            lv.b3_outcome = slot.b3c + sp.src_pos;
            lv.d_losses_out = d_p + 4;
            kernels::launch_v71_bc_loss_bwd(lcfg, lv, s);
            loc += sp.np;
        }
        cp_async(
            ctx.h_b2l->data() + out_row_off * 3U,
            ctx.tws->b2a_logits,
            grp_rows * 3U * sizeof(float),
            cudaMemcpyDeviceToHost,
            s
        );
        cp_async(
            ctx.h_b3l->data() + out_row_off * bins,
            ctx.tws->b3_hl_logits,
            grp_rows * bins * sizeof(float),
            cudaMemcpyDeviceToHost,
            s
        );
        out_row_off += grp_rows;
        cur_j = grp_end;
    }

    const std::size_t n_flushed = end_idx - start_idx;
    cp_async(
        ctx.h_probe_all->data(),
        ctx.g->d_probe_all,
        n_flushed * 10U * sizeof(float),
        cudaMemcpyDeviceToHost,
        s
    );
    cuda_check(cudaStreamSynchronize(s), "h100 val belief flush sync");

    ProbeAccumH100& acc = *ctx.acc;
    std::size_t host_row_off = 0U;
    for (std::size_t j = start_idx; j < end_idx; ++j) {
        const ProbeSpan& sp = spans[j];
        const float* hp = ctx.h_probe_all->data() + (j - start_idx) * 10U;
        const auto w = static_cast<double>(sp.np);
        for (std::size_t i = 0U; i < 4U; ++i) {
            acc.bsum[i] += w * static_cast<double>(hp[i]);
        }
        acc.bsum[4] += w * static_cast<double>(hp[7]);
        acc.bw += w;

        const float* b2l = ctx.h_b2l->data() + host_row_off * 3U;
        const std::uint8_t* b2t = host.b2a_tenpai_u8 + sp.src_pos * 3U;
        for (std::size_t i = 0U; i < sp.np * 3U; ++i) {
            if (b2t[i] <= 1U) {
                const double p = 1.0 / (1.0 + std::exp(-static_cast<double>(b2l[i])));
                const auto bin =
                    static_cast<std::size_t>(std::clamp<long>(std::lround(p * 255.0), 0L, 255L));
                ++(b2t[i] == 1U ? acc.b2_pos[bin] : acc.b2_neg[bin]);
            }
        }
        const float* b3l = ctx.h_b3l->data() + host_row_off * bins;
        const float* b3d = host.b3_delta_f32 + sp.src_pos;
        for (std::size_t i = 0U; i < sp.np && bins > 0U; ++i) {
            const float* row = b3l + i * bins;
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
            const auto yt = static_cast<double>(b3d[i]);
            const double err = pred - yt;
            acc.b3_n += 1.0;
            acc.b3_yt += yt;
            acc.b3_yt2 += yt * yt;
            acc.b3_err += err;
            acc.b3_err2 += err * err;
        }
        host_row_off += sp.np;
    }
}

void eval_chunk_v71_h100(
    const H3BcV71ChunkDst& host,
    const H3BcChunkMeta& cm,
    std::size_t slot_idx,
    std::size_t max_decs,
    const H100ValContext& ctx,
    std::size_t& seen,
    const std::vector<ProbeSpan>* prebuilt_spans = nullptr,
    std::size_t explicit_use_n = 0U,
    std::size_t g1_start_override = std::numeric_limits<std::size_t>::max()
) {
    const H100EvalGpuBufs& g = *ctx.g;
    const GpuChunkSlot& slot = g.slots[slot_idx];
    cudaStream_t s = ctx.s;
    const std::size_t use_n =
        (explicit_use_n > 0U) ? explicit_use_n : std::min(cm.decisions, max_decs - seen);
    const auto tok_w =
        static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(ctx.ep->config().width);

    std::vector<ProbeSpan> spans = (prebuilt_spans != nullptr)
        ? *prebuilt_spans
        : build_probe_spans(use_n, max_decs, ctx.acc->probed);
    std::size_t span_cursor = 0U;
    std::size_t next_alloc_span = 0U;
    std::size_t pending_start = 0U;
    std::size_t ready_end = 0U;
    std::size_t pending_rows = 0U;

    V71SharedForwardWorkspace& sh_ws = *ctx.sh_ws;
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
        gv.src_tok = slot.tok;
        gv.src_desc = slot.act;
        gv.src_off = slot.off;
        gv.src_lc = slot.lc;
        gv.src_ch = slot.ch;
        gv.dst_tok_f32 = sh_ws.stage_tokens_f32();
        gv.dst_desc = sh_ws.stage_desc_i8();
        gv.dst_off = sh_ws.stage_offsets();
        gv.dst_lc = sh_ws.stage_legal_count();
        gv.dst_ch = g.mb_ch;
        gv.dst_total_cands = g.d_meta;
        gv.dst_overflow_cnt = g.d_meta + 1;
        kernels::launch_v71_bc_gather_minibatch(
            {n_i, static_cast<int>(kTokElemsV71), kValCandCap},
            gv,
            s
        );

        V71ForwardInputs fin{};
        fin.tokens_f32 = sh_ws.stage_tokens_f32();
        fin.desc_i8 = sh_ws.stage_desc_i8();
        fin.offsets = sh_ws.stage_offsets();
        fin.legal_count = sh_ws.stage_legal_count();
        fin.batch = n_i;
        fin.total_cands = tc;
        fin.cand_cap = tc;
        fin.expect_backward = false;

        V71ForwardOutputs fout{};
        fout.logits_out = sh_ws.stage_logits_out();
        fout.value_4c_out = sh_ws.stage_value_4c_out();
        ctx.gr_run->forward(*ctx.runner, *ctx.ep, sh_ws, fin, fout, s);

        kernels::launch_v71_bc_eval_metrics(
            n_i,
            tc,
            {sh_ws.stage_logits_out(),
             sh_ws.stage_desc_i8(),
             sh_ws.stage_offsets(),
             sh_ws.stage_legal_count(),
             g.mb_ch,
             sh_ws.stage_value_4c_out(),
             g.c_rank[slot_idx] + pos,
             g.d_acc},
            s
        );

        // Capture overlapping encoder outputs directly from sh_ws.workspace().enc_final for belief
        // probes (zero second encoder pass).
        if (g.has_belief && !spans.empty()) {
            const std::size_t mb_end = pos + n_sub;
            while (span_cursor < spans.size() &&
                   spans[span_cursor].src_pos + spans[span_cursor].np <= pos) {
                ++span_cursor;
            }
            for (std::size_t j = span_cursor; j < spans.size() && spans[j].src_pos < mb_end; ++j) {
                ProbeSpan& sp = spans[j];
                if (j == next_alloc_span) {
                    if (pending_rows + sp.np > kProbeBufCap ||
                        (j - pending_start) >= kMaxFlushSpans) {
                        flush_belief_spans_h100(ctx, slot, host, spans, pending_start, ready_end);
                        pending_start = ready_end;
                        pending_rows = 0U;
                    }
                    sp.buf_row = pending_rows;
                    pending_rows += sp.np;
                    ++next_alloc_span;
                }
                const std::size_t ov_s = std::max(pos, sp.src_pos);
                const std::size_t ov_e = std::min(mb_end, sp.src_pos + sp.np);
                if (ov_e > ov_s) {
                    const std::size_t dst_row = sp.buf_row + (ov_s - sp.src_pos);
                    const std::size_t src_row = ov_s - pos;
                    cp_async(
                        g.d_probe_enc + dst_row * tok_w,
                        sh_ws.workspace().enc_final + src_row * tok_w,
                        (ov_e - ov_s) * tok_w * sizeof(float),
                        cudaMemcpyDeviceToDevice,
                        s
                    );
                }
                if (ov_e == sp.src_pos + sp.np) {
                    ready_end = j + 1U;
                }
            }
        }

        pos += n_sub;
        seen += n_sub;
    }

    if (g.has_belief && ready_end > pending_start) {
        flush_belief_spans_h100(ctx, slot, host, spans, pending_start, ready_end);
    }
    if (!spans.empty()) {
        run_g1_probe_h100(ctx, slot, spans, g1_start_override);
        for (const ProbeSpan& sp : spans) {
            ctx.acc->probed += sp.np;
        }
    }
}

void finalize_eval_h100(
    const std::array<double, kernels::kBcV71MetricsFloats>& m,
    const ProbeAccumH100& acc,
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

H3BcV71StreamOpts make_val_stream_opts(
    const V71BcOptions& opt,
    std::size_t cc,
    std::size_t ac,
    const std::string& assets_s
) noexcept {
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
    return so;
}

void copy_weight_canaries(const V71BcEvalResult& src, V71BcEvalResult& dst) noexcept {
    dst.ln_gamma_min = src.ln_gamma_min;
    dst.ln_gamma_max = src.ln_gamma_max;
    dst.attnres_q_max_abs = src.attnres_q_max_abs;
    dst.w2d_rms = src.w2d_rms;
    dst.w2d_max_rms = src.w2d_max_rms;
    dst.w2d_enc_l2 = src.w2d_enc_l2;
    dst.w2d_scorer_l2 = src.w2d_scorer_l2;
    dst.w2d_critic_l2 = src.w2d_critic_l2;
    dst.w2d_belief_l2 = src.w2d_belief_l2;
}

}  // namespace

namespace bc_detail {

V71BcEvalResult run_v71_bc_validation_mjai_h100(
    const H3BcManifest* manifest,
    const V71PolicyParams& params,
    V71PolicyRunner& runner,
    const V71BcOptions& opt,
    cudaStream_t stream
) {
    V71BcEvalResult res{};
    if (manifest == nullptr || opt.val_decisions == 0U) {
        return res;
    }
    const auto t0 = Clock::now();
    const std::size_t cc_cap =
        (opt.chunk_decisions > 0U && opt.chunk_decisions < 16384U) ? opt.chunk_decisions : 16384U;
    const std::size_t cc = std::min<std::size_t>(opt.val_decisions, cc_cap);
    const std::size_t ac = cc * 16U;

    // Start Rust validation workers and chunk 0 prefetch FIRST so CPU game replay overlaps with
    // CUDA parameter copy, workspace allocation, and index setup.
    const std::string assets_s = opt.assets_dir.string();
    const H3BcV71StreamOpts so = make_val_stream_opts(opt, cc, ac, assets_s);

    std::unique_ptr<H3BcV71Stream, StreamDel> st(h3_bc_v71_stream_open(manifest, &so));
    if (!st) {
        throw std::runtime_error(std::string("h3_bc_v71_stream_open (val): ") + h3_bc_last_error());
    }
    std::array<V71PinnedChunk, 2> chunks{V71PinnedChunk(cc, ac), V71PinnedChunk(cc, ac)};

    H3BcChunkMeta cur_cm{};
    int cur_rc = 0;
    std::string cur_err;
    std::jthread first_pf([&] {
        cur_rc = h3_bc_v71_stream_next(st.get(), &chunks[0].dst, &cur_cm);
        if (cur_rc < 0) {
            cur_err = h3_bc_last_error();
        }
    });

    CudaStreamGuard own_compute_s;
    cudaStream_t comp_s = stream;
    if (comp_s == nullptr || comp_s == cudaStreamLegacy) {
        own_compute_s.create(0);
        comp_s = own_compute_s.s;
    }
    CudaStreamGuard h2d_s(0);
    CudaStreamGuard canary_s(0);
    CudaEventGuard eval_copy_done{};
    std::array<CudaEventGuard, 2> h2d_done{};
    std::array<CudaEventGuard, 2> comp_done{};
    StreamSyncGuard exit_sync(comp_s, h2d_s.s);
    StreamSyncGuard canary_exit_sync(canary_s.s, nullptr);

    std::unique_ptr<V71PolicyParams> eval_copy;
    const V71PolicyParams* ep = &params;
    if (params.precision() != opt.eval_precision) {
        eval_copy = std::make_unique<V71PolicyParams>(params.config(), opt.eval_precision);
        cp_async(
            eval_copy->f32_base(),
            params.f32_base(),
            params.total_numel() * sizeof(float),
            cudaMemcpyDeviceToDevice,
            comp_s
        );
        if (opt.eval_precision == PrecisionMode::Bf16Sr) {
            eval_copy->sync_bf16_from_f32(false, 0ULL, 0U, comp_s);
        }
        ep = eval_copy.get();
    }
    cuda_check(cudaEventRecord(eval_copy_done.ev, comp_s), "h100 val rec eval_copy");
    cuda_check(cudaStreamWaitEvent(canary_s.s, eval_copy_done.ev, 0U), "h100 val canary wait");

    // Overlap immutable weight canary scan (112 MB D2H + 28M-float CPU pass = ~165 ms) across
    // the GPU validation chunks on a dedicated non-blocking stream and worker thread.
    V71BcEvalResult canary_res{};
    std::string canary_err;
    int dev_id = 0;
    cuda_check(cudaGetDevice(&dev_id), "h100 val get dev");
    std::jthread canary_thr([&] {
        try {
            cuda_check(cudaSetDevice(dev_id), "h100 val canary set dev");
            probe_v71_weight_canaries(*ep, canary_s.s, canary_res);
        } catch (const std::exception& ex) {
            canary_err = ex.what();
        }
    });

    V71SharedForwardWorkspace sh_ws(
        ep->config(),
        kValB,
        kValCandCap,
        ep->precision(),
        /*support_priv_critic=*/false
    );
    V71RolloutGraphRunner gr_run(/*enable_graphs=*/true);
    V71TrainWorkspace tws(ep->config(), kProbeH100B, 0, ep->precision());
    V71PolicyTrainer tr(16U * 1024U * 1024U, false);
    H100EvalGpuBufs g{};
    g.init(ep->config(), cc, ac, comp_s);

    const auto dh =
        static_cast<std::size_t>(ep->config().depth) * static_cast<std::size_t>(ep->config().heads);
    const auto bins = static_cast<std::size_t>(std::max(ep->config().hl_gauss_bins, 1));
    cli::PinnedBuffer<std::uint32_t> h_g1_idx(kG1MaxDecs);
    cli::PinnedBuffer<float> h_g1(dh * 4U);
    cli::PinnedBuffer<float> h_probe_all(kMaxFlushSpans * 10U);
    cli::PinnedBuffer<float> h_b2l(kProbeBufCap * 3U);
    cli::PinnedBuffer<float> h_b3l(kProbeBufCap * bins);

    ProbeAccumH100 acc{{}, 0.0, std::vector<double>(dh, 0.0), std::vector<double>(dh, 0.0), 0U, 0U};
    const H100ValContext ctx{
        ep,
        &runner,
        &sh_ws,
        &gr_run,
        &tws,
        &tr,
        &g,
        &acc,
        &h_g1_idx,
        &h_g1,
        &h_probe_all,
        &h_b2l,
        &h_b3l,
        comp_s
    };

    first_pf.join();
    if (cur_rc < 0) {
        throw std::runtime_error("h3_bc_v71_stream_next (val): " + cur_err);
    }

    auto upload_slot = [&](std::size_t idx, const H3BcV71ChunkDst& dst, const H3BcChunkMeta& cm) {
        g.slots[idx].upload_async(dst, cm, h2d_s.s);
        cp_async(g.c_rank[idx], dst.final_rank_u8, cm.decisions, cudaMemcpyHostToDevice, h2d_s.s);
        cuda_check(cudaEventRecord(h2d_done[idx].ev, h2d_s.s), "h100 val rec h2d");
    };

    std::size_t cur = 0U;
    std::size_t seen = 0U;
    std::array<bool, 2> slot_used{false, false};
    if (cur_rc > 0 && cur_cm.decisions > 0U && seen < opt.val_decisions) {
        upload_slot(cur, chunks[cur].dst, cur_cm);
    }

    while (cur_rc > 0 && cur_cm.decisions > 0U && seen < opt.val_decisions) {
        const std::size_t nxt = 1U - cur;
        H3BcChunkMeta nxt_cm{};
        int nxt_rc = 0;
        std::string nxt_err;
        std::jthread pf;
        const bool want = (seen + cur_cm.decisions) < opt.val_decisions;
        if (want) {
            if (slot_used[nxt]) {
                cuda_check(
                    cudaEventSynchronize(h2d_done[nxt].ev),
                    "h100 val host chunk reuse sync"
                );
            }
            pf = std::jthread([&] {
                nxt_rc = h3_bc_v71_stream_next(st.get(), &chunks[nxt].dst, &nxt_cm);
                if (nxt_rc < 0) {
                    nxt_err = h3_bc_last_error();
                }
            });
        }

        cuda_check(cudaStreamWaitEvent(comp_s, h2d_done[cur].ev, 0U), "h100 val wait h2d");
        eval_chunk_v71_h100(chunks[cur].dst, cur_cm, cur, opt.val_decisions, ctx, seen);
        cuda_check(cudaEventRecord(comp_done[cur].ev, comp_s), "h100 val rec comp");
        slot_used[cur] = true;

        if (pf.joinable()) {
            pf.join();
        }
        if (!want) {
            break;
        }
        if (nxt_rc < 0) {
            throw std::runtime_error("h3_bc_v71_stream_next (val): " + nxt_err);
        }
        if (nxt_rc > 0 && nxt_cm.decisions > 0U && seen < opt.val_decisions) {
            if (slot_used[nxt]) {
                cuda_check(
                    cudaStreamWaitEvent(h2d_s.s, comp_done[nxt].ev, 0U),
                    "h100 val h2d wait comp"
                );
            }
            upload_slot(nxt, chunks[nxt].dst, nxt_cm);
        }
        cur = nxt;
        cur_cm = nxt_cm;
        cur_rc = nxt_rc;
    }

    cli::PinnedBuffer<double> h_acc_pin(kernels::kBcV71MetricsFloats);
    cp_async(
        h_acc_pin.data(),
        g.d_acc,
        kernels::kBcV71MetricsFloats * sizeof(double),
        cudaMemcpyDeviceToHost,
        comp_s
    );
    cuda_check(cudaStreamSynchronize(comp_s), "h100 v71 val sync");
    std::array<double, kernels::kBcV71MetricsFloats> h_acc{};
    std::copy_n(h_acc_pin.data(), h_acc.size(), h_acc.begin());
    finalize_eval_h100(h_acc, acc, ep->config(), res);
    if (canary_thr.joinable()) {
        canary_thr.join();
    }
    if (!canary_err.empty()) {
        throw std::runtime_error("probe_v71_weight_canaries (h100): " + canary_err);
    }
    copy_weight_canaries(canary_res, res);
    if (res.decisions == 0U) {
        throw std::runtime_error("run_v71_bc_validation_mjai_h100 produced 0 validation decisions");
    }
    res.elapsed_ms = cli::elapsed_ms(t0, Clock::now());
    return res;
}

}  // namespace bc_detail

namespace {

struct MultiValChunkJob {
    H3BcChunkMeta cm{};
    std::size_t use_n = 0U;
    std::vector<ProbeSpan> spans;
    std::size_t g1_start = std::numeric_limits<std::size_t>::max();
};

struct MultiValRankQueue {
    std::array<V71PinnedChunk, 2> h_chunks;
    std::array<MultiValChunkJob, 2> jobs{};
    std::array<bool, 2> slot_busy{false, false};
    std::deque<std::size_t> ready_slots;
    bool producer_done = false;
    bool aborted = false;
    std::mutex mu;
    std::condition_variable cv;

    MultiValRankQueue(std::size_t cc, std::size_t ac)
        : h_chunks{V71PinnedChunk(cc, ac), V71PinnedChunk(cc, ac)} {}
};

struct MultiValRankResult {
    std::array<double, kernels::kBcV71MetricsFloats> h_acc{};
    ProbeAccumH100 probe{};
    V71BcEvalResult canary{};
    std::exception_ptr err;
};

void merge_probe_accum(ProbeAccumH100& dst, const ProbeAccumH100& src) noexcept {
    for (std::size_t i = 0U; i < dst.bsum.size(); ++i) {
        dst.bsum[i] += src.bsum[i];
    }
    dst.bw += src.bw;
    for (std::size_t i = 0U; i < dst.g1_s.size() && i < src.g1_s.size(); ++i) {
        dst.g1_s[i] += src.g1_s[i];
        dst.g1_s2[i] += src.g1_s2[i];
    }
    dst.g1_n += src.g1_n;
    dst.probed += src.probed;
    for (std::size_t b = 0U; b < 256U; ++b) {
        dst.b2_pos[b] += src.b2_pos[b];
        dst.b2_neg[b] += src.b2_neg[b];
    }
    dst.b3_n += src.b3_n;
    dst.b3_yt += src.b3_yt;
    dst.b3_yt2 += src.b3_yt2;
    dst.b3_err += src.b3_err;
    dst.b3_err2 += src.b3_err2;
}

void run_multi_val_worker(
    std::size_t r_idx,
    int dev_id,
    const V71PolicyParams& params,
    V71PolicyRunner* external_runner,
    const V71BcOptions& opt,
    std::size_t cc,
    std::size_t ac,
    cudaStream_t ext_stream,
    MultiValRankQueue& q,
    MultiValRankResult& out
) {
    try {
        cuda_check(cudaSetDevice(dev_id), "h100 multi val set dev");
        CudaStreamGuard own_compute_s;
        cudaStream_t comp_s = ext_stream;
        if (comp_s == nullptr || comp_s == cudaStreamLegacy) {
            own_compute_s.create(0);
            comp_s = own_compute_s.s;
        }
        CudaStreamGuard h2d_s(0);
        CudaStreamGuard canary_s(0);
        CudaEventGuard eval_copy_done{};
        std::array<CudaEventGuard, 2> h2d_done{};
        std::array<CudaEventGuard, 2> comp_done{};
        StreamSyncGuard exit_sync(comp_s, h2d_s.s);
        StreamSyncGuard canary_exit_sync(canary_s.s, nullptr);

        std::unique_ptr<V71PolicyParams> eval_copy;
        const V71PolicyParams* ep = &params;
        if (params.precision() != opt.eval_precision) {
            eval_copy = std::make_unique<V71PolicyParams>(params.config(), opt.eval_precision);
            cp_async(
                eval_copy->f32_base(),
                params.f32_base(),
                params.total_numel() * sizeof(float),
                cudaMemcpyDeviceToDevice,
                comp_s
            );
            if (opt.eval_precision == PrecisionMode::Bf16Sr) {
                eval_copy->sync_bf16_from_f32(false, 0ULL, 0U, comp_s);
            }
            ep = eval_copy.get();
        }
        std::string canary_err;
        std::jthread canary_thr;
        if (r_idx == 0U) {
            cuda_check(cudaEventRecord(eval_copy_done.ev, comp_s), "h100 mval rec copy");
            cuda_check(cudaStreamWaitEvent(canary_s.s, eval_copy_done.ev, 0U), "h100 mval canary");
            canary_thr = std::jthread([&, dev_id, ep] {
                try {
                    cuda_check(cudaSetDevice(dev_id), "h100 mval canary dev");
                    probe_v71_weight_canaries(*ep, canary_s.s, out.canary);
                } catch (const std::exception& ex) {
                    canary_err = ex.what();
                }
            });
        }

        std::unique_ptr<V71PolicyRunner> own_runner;
        V71PolicyRunner* run_ptr = external_runner;
        if (run_ptr == nullptr) {
            own_runner =
                std::make_unique<V71PolicyRunner>(query_device_profile().cublas_ws_bytes, false);
            run_ptr = own_runner.get();
        }
        V71SharedForwardWorkspace sh_ws(
            ep->config(),
            kValB,
            kValCandCap,
            ep->precision(),
            /*support_priv_critic=*/false
        );
        V71RolloutGraphRunner gr_run(/*enable_graphs=*/true);
        V71TrainWorkspace tws(ep->config(), kProbeH100B, 0, ep->precision());
        V71PolicyTrainer tr(16U * 1024U * 1024U, false);
        H100EvalGpuBufs g{};
        g.init(ep->config(), cc, ac, comp_s);

        const auto dh = static_cast<std::size_t>(ep->config().depth) *
            static_cast<std::size_t>(ep->config().heads);
        const auto bins = static_cast<std::size_t>(std::max(ep->config().hl_gauss_bins, 1));
        cli::PinnedBuffer<std::uint32_t> h_g1_idx(kG1MaxDecs);
        cli::PinnedBuffer<float> h_g1(dh * 4U);
        cli::PinnedBuffer<float> h_probe_all(kMaxFlushSpans * 10U);
        cli::PinnedBuffer<float> h_b2l(kProbeBufCap * 3U);
        cli::PinnedBuffer<float> h_b3l(kProbeBufCap * bins);
        out.probe = ProbeAccumH100{
            {},
            0.0,
            std::vector<double>(dh, 0.0),
            std::vector<double>(dh, 0.0),
            0U,
            0U
        };
        const H100ValContext ctx{
            ep,
            run_ptr,
            &sh_ws,
            &gr_run,
            &tws,
            &tr,
            &g,
            &out.probe,
            &h_g1_idx,
            &h_g1,
            &h_probe_all,
            &h_b2l,
            &h_b3l,
            comp_s
        };

        std::array<bool, 2> slot_used{false, false};
        std::size_t local_seen = 0U;
        for (;;) {
            std::size_t s_idx = 0U;
            {
                std::unique_lock lk(q.mu);
                q.cv.wait(lk, [&] {
                    return q.aborted || !q.ready_slots.empty() || q.producer_done;
                });
                if (q.aborted || (q.ready_slots.empty() && q.producer_done)) {
                    break;
                }
                s_idx = q.ready_slots.front();
                q.ready_slots.pop_front();
            }
            const MultiValChunkJob& job = q.jobs[s_idx];
            const H3BcV71ChunkDst& dst = q.h_chunks[s_idx].dst;
            if (slot_used[s_idx]) {
                cuda_check(
                    cudaStreamWaitEvent(h2d_s.s, comp_done[s_idx].ev, 0U),
                    "h100 mval wait comp"
                );
            }
            g.slots[s_idx].upload_async(dst, job.cm, h2d_s.s);
            cp_async(
                g.c_rank[s_idx],
                dst.final_rank_u8,
                job.cm.decisions,
                cudaMemcpyHostToDevice,
                h2d_s.s
            );
            cuda_check(cudaEventRecord(h2d_done[s_idx].ev, h2d_s.s), "h100 mval rec h2d");
            cuda_check(
                cudaStreamWaitEvent(comp_s, h2d_done[s_idx].ev, 0U),
                "h100 mval comp wait h2d"
            );
            eval_chunk_v71_h100(
                dst,
                job.cm,
                s_idx,
                opt.val_decisions,
                ctx,
                local_seen,
                &job.spans,
                job.use_n,
                job.g1_start
            );
            cuda_check(cudaEventRecord(comp_done[s_idx].ev, comp_s), "h100 mval rec comp");
            cuda_check(cudaEventSynchronize(h2d_done[s_idx].ev), "h100 mval h2d host sync");
            slot_used[s_idx] = true;
            {
                const std::scoped_lock lk(q.mu);
                q.slot_busy[s_idx] = false;
            }
            q.cv.notify_all();
        }

        cli::PinnedBuffer<double> h_acc_pin(kernels::kBcV71MetricsFloats);
        cp_async(
            h_acc_pin.data(),
            g.d_acc,
            kernels::kBcV71MetricsFloats * sizeof(double),
            cudaMemcpyDeviceToHost,
            comp_s
        );
        cuda_check(cudaStreamSynchronize(comp_s), "h100 mval comp sync");
        std::copy_n(h_acc_pin.data(), out.h_acc.size(), out.h_acc.begin());
        if (canary_thr.joinable()) {
            canary_thr.join();
        }
        if (!canary_err.empty()) {
            throw std::runtime_error("probe_v71_weight_canaries (h100 multi): " + canary_err);
        }
    } catch (...) {
        out.err = std::current_exception();
        {
            const std::scoped_lock lk(q.mu);
            q.aborted = true;
        }
        q.cv.notify_all();
    }
}

void abort_all_multi_val_queues(
    const std::vector<std::unique_ptr<MultiValRankQueue>>& queues
) noexcept {
    for (const auto& qp : queues) {
        const std::scoped_lock lk(qp->mu);
        qp->aborted = true;
        qp->cv.notify_all();
    }
}

void produce_multi_val_chunks(
    H3BcV71Stream* st,
    const V71BcOptions& opt,
    const std::vector<std::unique_ptr<MultiValRankQueue>>& queues
) {
    const std::size_t world = queues.size();
    std::size_t total_seen = 0U;
    std::size_t total_probed = 0U;
    std::size_t total_g1 = 0U;
    std::size_t chunk_idx = 0U;
    while (total_seen < opt.val_decisions) {
        const std::size_t r = chunk_idx % world;
        MultiValRankQueue& q = *queues[r];
        std::size_t s_idx = 0U;
        {
            std::unique_lock lk(q.mu);
            q.cv.wait(lk, [&] {
                return q.aborted || !q.slot_busy[0] || !q.slot_busy[1];
            });
            if (q.aborted) {
                abort_all_multi_val_queues(queues);
                break;
            }
            s_idx = q.slot_busy[0] ? 1U : 0U;
        }
        H3BcChunkMeta cm{};
        const int rc = h3_bc_v71_stream_next(st, &q.h_chunks[s_idx].dst, &cm);
        if (rc < 0) {
            throw std::runtime_error(
                std::string("h3_bc_v71_stream_next (multi val): ") + h3_bc_last_error()
            );
        }
        if (rc == 0 || cm.decisions == 0U) {
            break;
        }
        const std::size_t use_n = std::min(cm.decisions, opt.val_decisions - total_seen);
        std::vector<ProbeSpan> spans = build_probe_spans(use_n, opt.val_decisions, total_probed);
        const std::size_t g1_start = total_g1;
        std::size_t span_rows = 0U;
        std::size_t sim_g1 = g1_start;
        for (const ProbeSpan& sp : spans) {
            span_rows += sp.np;
            if (sim_g1 < kG1MaxDecs) {
                const std::size_t take = std::min(sp.np, kG1MaxDecs - sim_g1);
                total_g1 += take;
                sim_g1 += sp.np;
            }
        }
        total_seen += use_n;
        total_probed += span_rows;
        q.jobs[s_idx] = MultiValChunkJob{cm, use_n, std::move(spans), g1_start};
        {
            const std::scoped_lock lk(q.mu);
            q.slot_busy[s_idx] = true;
            q.ready_slots.push_back(s_idx);
        }
        q.cv.notify_all();
        ++chunk_idx;
    }
}

void merge_multi_val_results(
    const std::vector<MultiValRankResult>& results,
    const V71ModelConfig& cfg,
    V71BcEvalResult& res
) {
    const auto dh = static_cast<std::size_t>(cfg.depth) * static_cast<std::size_t>(cfg.heads);
    std::array<double, kernels::kBcV71MetricsFloats> merged_acc{};
    ProbeAccumH100
        merged_probe{{}, 0.0, std::vector<double>(dh, 0.0), std::vector<double>(dh, 0.0), 0U, 0U};
    for (const auto& rr : results) {
        for (std::size_t k = 0U; k + 1U < merged_acc.size(); ++k) {
            merged_acc[k] += rr.h_acc[k];
        }
        merged_acc.back() = std::max(merged_acc.back(), rr.h_acc.back());
        merge_probe_accum(merged_probe, rr.probe);
    }
    finalize_eval_h100(merged_acc, merged_probe, cfg, res);
    copy_weight_canaries(results[0].canary, res);
    if (res.decisions == 0U) {
        throw std::runtime_error(
            "run_v71_bc_validation_mjai_h100_multi_gpu produced 0 validation decisions"
        );
    }
}

}  // namespace

V71BcEvalResult run_v71_bc_validation_mjai_h100_multi_gpu(
    const H3BcManifest* manifest,
    std::span<const V71PolicyParams* const> params_per_rank,
    std::span<V71PolicyRunner* const> runners_per_rank,
    std::span<const int> device_ids,
    const V71BcOptions& opt,
    std::span<const cudaStream_t> streams
) {
    V71BcEvalResult res{};
    if (manifest == nullptr || opt.val_decisions == 0U) {
        return res;
    }
    const std::size_t world = device_ids.size();
    if (world == 0U || params_per_rank.size() != world ||
        (!runners_per_rank.empty() && runners_per_rank.size() != world) ||
        (!streams.empty() && streams.size() != world)) {
        throw std::invalid_argument("run_v71_bc_validation_mjai_h100_multi_gpu bad span sizes");
    }
    if (world == 1U) {
        V71PolicyRunner local_run(query_device_profile().cublas_ws_bytes, false);
        V71PolicyRunner* r0 = (!runners_per_rank.empty() && runners_per_rank[0] != nullptr)
            ? runners_per_rank[0]
            : &local_run;
        return bc_detail::run_v71_bc_validation_mjai_h100(
            manifest,
            *params_per_rank[0],
            *r0,
            opt,
            streams.empty() ? nullptr : streams[0]
        );
    }

    const auto t0 = Clock::now();
    int prev_dev = 0;
    const bool has_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (!has_prev) {
        (void)cudaGetLastError();
    }
    const std::size_t cc_cap =
        (opt.chunk_decisions > 0U && opt.chunk_decisions < 16384U) ? opt.chunk_decisions : 16384U;
    const std::size_t cc = std::min<std::size_t>(opt.val_decisions, cc_cap);
    const std::size_t ac = cc * 16U;
    const std::string assets_s = opt.assets_dir.string();
    const H3BcV71StreamOpts so = make_val_stream_opts(opt, cc, ac, assets_s);
    std::unique_ptr<H3BcV71Stream, StreamDel> st(h3_bc_v71_stream_open(manifest, &so));
    if (!st) {
        throw std::runtime_error(
            std::string("h3_bc_v71_stream_open (multi val): ") + h3_bc_last_error()
        );
    }

    std::vector<std::unique_ptr<MultiValRankQueue>> queues;
    queues.reserve(world);
    for (std::size_t r = 0U; r < world; ++r) {
        queues.push_back(std::make_unique<MultiValRankQueue>(cc, ac));
    }
    std::vector<MultiValRankResult> results(world);
    std::exception_ptr prod_err;
    {
        std::vector<std::jthread> workers;
        workers.reserve(world);
        for (std::size_t r = 0U; r < world; ++r) {
            cudaStream_t st_r = streams.empty() ? nullptr : streams[r];
            V71PolicyRunner* run_r = runners_per_rank.empty() ? nullptr : runners_per_rank[r];
            workers.emplace_back([&, r, st_r, run_r] {
                run_multi_val_worker(
                    r,
                    device_ids[r],
                    *params_per_rank[r],
                    run_r,
                    opt,
                    cc,
                    ac,
                    st_r,
                    *queues[r],
                    results[r]
                );
            });
        }

        try {
            produce_multi_val_chunks(st.get(), opt, queues);
        } catch (...) {
            prod_err = std::current_exception();
            abort_all_multi_val_queues(queues);
        }
        for (const auto& qp : queues) {
            const std::scoped_lock lk(qp->mu);
            qp->producer_done = true;
            qp->cv.notify_all();
        }
    }
    if (has_prev) {
        (void)cudaSetDevice(prev_dev);
    }
    if (prod_err) {
        std::rethrow_exception(prod_err);
    }
    for (const auto& rr : results) {
        if (rr.err) {
            std::rethrow_exception(rr.err);
        }
    }

    merge_multi_val_results(results, params_per_rank[0]->config(), res);
    res.elapsed_ms = cli::elapsed_ms(t0, Clock::now());
    return res;
}

#else

namespace bc_detail {

V71BcEvalResult run_v71_bc_validation_mjai_h100(
    const H3BcManifest* manifest,
    const V71PolicyParams& params,
    V71PolicyRunner& runner,
    const V71BcOptions& opt,
    cudaStream_t stream
) {
    (void)manifest;
    (void)params;
    (void)runner;
    (void)opt;
    (void)stream;
    throw std::runtime_error("run_v71_bc_validation_mjai_h100 requires HYDRA3_HAS_BC_RUST=1");
}

}  // namespace bc_detail

V71BcEvalResult run_v71_bc_validation_mjai_h100_multi_gpu(
    const H3BcManifest* manifest,
    std::span<const V71PolicyParams* const> params_per_rank,
    std::span<V71PolicyRunner* const> runners_per_rank,
    std::span<const int> device_ids,
    const V71BcOptions& opt,
    std::span<const cudaStream_t> streams
) {
    (void)manifest;
    (void)params_per_rank;
    (void)runners_per_rank;
    (void)device_ids;
    (void)opt;
    (void)streams;
    throw std::runtime_error(
        "run_v71_bc_validation_mjai_h100_multi_gpu requires HYDRA3_HAS_BC_RUST=1"
    );
}

#endif

}  // namespace hydra3::v71
