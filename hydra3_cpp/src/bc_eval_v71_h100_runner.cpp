#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

#include "bc_eval_v71_h100_internal.hpp"
#include "cli_common.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/arch/h100_tf32.cuh"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"

#ifdef HYDRA3_HAS_BC_RUST

namespace hydra3::v71::bc_detail {
namespace {

void run_g1_probe_h100(
    const H100ValContext& ctx,
    const GpuChunkSlot& slot,
    const std::vector<ProbeSpan>& spans,
    std::size_t g1_start_override = std::numeric_limits<std::size_t>::max()
) {
    ProbeAccum& acc = *ctx.acc;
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

    ProbeAccum& acc = *ctx.acc;
    std::size_t host_row_off = 0U;
    for (std::size_t j = start_idx; j < end_idx; ++j) {
        const ProbeSpan& sp = spans[j];
        accumulate_belief_probe_span(
            acc,
            sp.np,
            bins,
            ctx.h_probe_all->data() + (j - start_idx) * 10U,
            ctx.h_b2l->data() + host_row_off * 3U,
            host.b2a_tenpai_u8 + sp.src_pos * 3U,
            ctx.h_b3l->data() + host_row_off * bins,
            host.b3_delta_f32 + sp.src_pos
        );
        host_row_off += sp.np;
    }
}

}  // namespace

void H100EvalGpuBufs::init(
    const V71ModelConfig& cfg,
    std::size_t cc,
    std::size_t ac,
    cudaStream_t s
) {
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

H100ValRuntime::H100ValRuntime(
    const V71ModelConfig& cfg,
    PrecisionMode prec,
    std::size_t cc,
    std::size_t ac,
    cudaStream_t comp_s
)
    : sh_ws(cfg, kValB, kValCandCap, prec, /*support_priv_critic=*/false),
      gr_run(/*enable_graphs=*/true),
      tws(cfg, kProbeH100B, 0, prec),
      tr(16U * 1024U * 1024U, false),
      h_g1_idx(kG1MaxDecs),
      h_g1(static_cast<std::size_t>(cfg.depth) * static_cast<std::size_t>(cfg.heads) * 4U),
      h_probe_all(kMaxFlushSpans * 10U),
      h_b2l(kProbeBufCap * 3U),
      h_b3l(kProbeBufCap * static_cast<std::size_t>(std::max(cfg.hl_gauss_bins, 1))) {
    g.init(cfg, cc, ac, comp_s);
}

const V71PolicyParams* prepare_eval_params_precision(
    const V71PolicyParams& params,
    PrecisionMode eval_precision,
    cudaStream_t stream,
    std::unique_ptr<V71PolicyParams>& eval_copy
) {
    if (params.precision() == eval_precision) {
        return &params;
    }
    eval_copy = std::make_unique<V71PolicyParams>(params.config(), eval_precision);
    cp_async(
        eval_copy->f32_base(),
        params.f32_base(),
        params.total_numel() * sizeof(float),
        cudaMemcpyDeviceToDevice,
        stream
    );
    if (eval_precision == PrecisionMode::Bf16Sr) {
        eval_copy->sync_bf16_from_f32(false, 0ULL, 0U, stream);
    }
    return eval_copy.get();
}

std::vector<ProbeSpan> build_probe_spans(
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

void eval_chunk_v71_h100(
    const H3BcV71ChunkDst& host,
    const H3BcChunkMeta& cm,
    std::size_t slot_idx,
    std::size_t max_decs,
    const H100ValContext& ctx,
    std::size_t& seen,
    const std::vector<ProbeSpan>* prebuilt_spans,
    std::size_t explicit_use_n,
    std::size_t g1_start_override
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

}  // namespace hydra3::v71::bc_detail

#endif
