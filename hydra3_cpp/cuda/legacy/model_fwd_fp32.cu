#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "detail/l2_persist.hpp"
#include "detail/model_debug.hpp"
#include "hydra3/model.hpp"

namespace hydra3 {

void PolicyRunner::forward_ragged_fp32(
    const PolicyParams& params,
    PolicyForwardWorkspace& ws,
    const float* tokens_fp32,
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    int batch,
    int cand_rows,
    float* out_logits_f32,
    float* out_values_f32,
    cudaStream_t stream,
    ForwardDebugCapture* debug
) {
    if (batch <= 0) {
        return;
    }
    if (ws.fx_a == nullptr) {
        throw std::runtime_error("PolicyForwardWorkspace was constructed without enable_fp32=true");
    }
    if (batch > ws.max_batch() || cand_rows > ws.max_cand_rows()) {
        throw std::invalid_argument("PolicyRunner::forward_ragged_fp32 exceeds workspace capacity");
    }
    const ModelConfig& cfg = params.config();
    const PolicyParamIds& ids = params.ids();
    const int BS = batch * kTokenCount;
    const int W = cfg.width;
    const int F = cfg.ff;
    const bool is_edit = (cfg.scorer == ScorerKind::Edit);
    const int r_seglen = cfg.attn_res_seg_len();
    const int num_segs = (cfg.depth + r_seglen - 1) / r_seglen;

    auto p = [&](int id) noexcept {
        return params.fp32(id);
    };
    auto lin = [&](int m,
                   int n,
                   int k,
                   const float* a,
                   const float* w,
                   const float* b,
                   float* out,
                   GemmEpilogue ep = GemmEpilogue::Bias) {
        cublas_.linear_fp32(m, n, k, a, w, b, out, ep, nullptr, stream);
    };
    auto ln = [&](const float* in, int w_id, int b_id, float* out, int rows) {
        kernels::launch_ln_fwd_fp32(in, p(w_id), p(b_id), out, nullptr, nullptr, rows, W, stream);
    };
    auto add_ln =
        [&](const float* a, const float* b, float* sum_out, int w_id, int b_id, float* ln_out) {
            kernels::launch_add_ln_fwd_fp32(
                a,
                b,
                sum_out,
                p(w_id),
                p(b_id),
                ln_out,
                nullptr,
                nullptr,
                BS,
                W,
                stream
            );
        };

    lin(BS, W, kTokenWidth, tokens_fp32, p(ids.features_w), p(ids.features_b), ws.fx_b);
    kernels::launch_add_role_ln_fwd_fp32(
        ws.fx_b,
        params.role_table_fp32(),
        p(ids.norm_in_w),
        p(ids.norm_in_b),
        nullptr,
        ws.fx_a,
        nullptr,
        nullptr,
        batch,
        kTokenCount,
        W,
        stream
    );
    if (debug != nullptr) {
        detail::download_f32(
            ws.fx_a,
            static_cast<std::size_t>(BS) * static_cast<std::size_t>(W),
            debug->x_in,
            stream
        );
        debug->block_out.resize(static_cast<std::size_t>(cfg.depth));
    }

    if (cfg.attn_res) {
        cuda_check(
            cudaMemcpyAsync(
                ws.fres_summaries[0],
                ws.fx_a,
                static_cast<std::size_t>(BS) * static_cast<std::size_t>(W) * sizeof(float),
                cudaMemcpyDeviceToDevice,
                stream
            ),
            "attnres fp32 copy b0"
        );
    } else {
        ln(ws.fx_a, ids.blocks[0].norm_attn_w, ids.blocks[0].norm_attn_b, ws.fln_buf, BS);
    }
    for (int l = 0; l < cfg.depth; ++l) {
        const auto lu = static_cast<std::size_t>(l);
        const auto& b = ids.blocks[lu];
        const int r_s = l / r_seglen;
        const bool r_seg_start = (l % r_seglen) == 0;
        const bool r_seg_end = ((l + 1) % r_seglen == 0) || (l == cfg.depth - 1);
        if (cfg.attn_res) {
            kernels::AttnResPtrs<float> res_ptrs{};
            for (int i = 0; i <= r_s; ++i) {
                res_ptrs.ptr[i] = ws.fres_summaries[static_cast<std::size_t>(i)];
            }
            int n_src = r_s + 1;
            if (!r_seg_start) {
                res_ptrs.ptr[n_src++] = ws.fres_seg_acc;
            }
            kernels::launch_block_attnres_fwd_fp32(
                res_ptrs,
                n_src,
                p(ids.attn_res_q) + lu * static_cast<std::size_t>(W),
                ws.fx_a,
                nullptr,
                nullptr,
                BS,
                W,
                stream
            );
            ln(ws.fx_a, b.norm_attn_w, b.norm_attn_b, ws.fln_buf, BS);
        }
        lin(BS, 3 * W, W, ws.fln_buf, p(b.qkv_w), p(b.qkv_b), ws.fqkv);
        kernels::launch_attn_fwd_qkv_fp32(
            ws.fqkv,
            ws.fattn_o,
            nullptr,
            batch,
            kTokenCount,
            cfg.heads,
            cfg.head_dim(),
            stream
        );
        if (cfg.gated_attn) {
            kernels::launch_g1_attn_gate_fwd_fp32(
                ws.fattn_o,
                ws.fx_a,
                p(b.attn_gate_w),
                p(b.attn_gate_b),
                ws.fattn_o,
                nullptr,
                BS,
                W,
                cfg.heads,
                stream
            );
        }
        lin(BS, W, W, ws.fattn_o, p(b.attn_out_w), p(b.attn_out_b), ws.fx_b);
        add_ln(
            ws.fx_a,
            ws.fx_b,
            cfg.attn_res ? ws.fencoded : ws.fx_a,
            b.norm_ff_w,
            b.norm_ff_b,
            ws.fln_buf
        );
        lin(BS, F, W, ws.fln_buf, p(b.ff0_w), p(b.ff0_b), ws.fff_h1, GemmEpilogue::GeluBias);
        lin(BS, W, F, ws.fff_h1, p(b.ff2_w), p(b.ff2_b), ws.fx_b);
        if (cfg.attn_res) {
            float* p_dst =
                r_seg_end ? ws.fres_summaries[static_cast<std::size_t>(r_s + 1)] : ws.fres_seg_acc;
            kernels::launch_accum_block_delta_fp32(
                r_seg_start ? nullptr : ws.fres_seg_acc,
                ws.fx_a,
                ws.fencoded,
                ws.fx_b,
                nullptr,
                p_dst,
                BS,
                W,
                stream
            );
        } else if (l + 1 < cfg.depth) {
            const auto& nb = ids.blocks[lu + 1U];
            add_ln(ws.fx_a, ws.fx_b, ws.fx_a, nb.norm_attn_w, nb.norm_attn_b, ws.fln_buf);
        } else {
            add_ln(ws.fx_a, ws.fx_b, ws.fx_a, ids.norm_out_w, ids.norm_out_b, ws.fencoded);
        }
        if (debug != nullptr) {
            detail::download_f32(
                cfg.attn_res ? (r_seg_end ? ws.fres_summaries[static_cast<std::size_t>(r_s + 1)]
                                          : ws.fres_seg_acc)
                             : ws.fx_a,
                static_cast<std::size_t>(BS) * static_cast<std::size_t>(W),
                debug->block_out[lu],
                stream
            );
        }
    }
    if (cfg.attn_res) {
        kernels::AttnResPtrs<float> final_ptrs{};
        for (int i = 0; i <= num_segs; ++i) {
            final_ptrs.ptr[i] = ws.fres_summaries[static_cast<std::size_t>(i)];
        }
        kernels::launch_block_attnres_fwd_fp32(
            final_ptrs,
            num_segs + 1,
            p(ids.attn_res_q) + static_cast<std::size_t>(cfg.depth) * static_cast<std::size_t>(W),
            ws.fx_a,
            nullptr,
            nullptr,
            BS,
            W,
            stream
        );
        ln(ws.fx_a, ids.norm_out_w, ids.norm_out_b, ws.fencoded, BS);
    }
    if (debug != nullptr) {
        detail::download_f32(
            ws.fencoded,
            static_cast<std::size_t>(BS) * static_cast<std::size_t>(W),
            debug->encoded,
            stream
        );
    }

    if (out_values_f32 != nullptr) {
        kernels::launch_gather_pair_ln_fwd_fp32(
            ws.fencoded,
            p(ids.critic_ln_w),
            p(ids.critic_ln_b),
            ws.fcritic_ln,
            nullptr,
            nullptr,
            batch,
            kTokenCount,
            kMatchToken,
            kSelfSeatToken,
            W,
            stream
        );
        lin(batch,
            W,
            2 * W,
            ws.fcritic_ln,
            p(ids.critic1_w),
            p(ids.critic1_b),
            ws.fcritic_h1,
            GemmEpilogue::GeluBias);
        if (cfg.critic_classes == 1) {
            kernels::launch_dot1_bias_fp32(
                ws.fcritic_h1,
                p(ids.critic3_w),
                p(ids.critic3_b),
                out_values_f32,
                batch,
                W,
                stream
            );
        } else {
            kernels::launch_critic_head_c_fwd_fp32(
                ws.fcritic_h1,
                p(ids.critic3_w),
                p(ids.critic3_b),
                out_values_f32,
                batch,
                W,
                cfg.critic_classes,
                stream
            );
        }
    }

    if (cand_rows <= 0 || out_logits_f32 == nullptr) {
        return;
    }

    kernels::launch_extract_tiles_and_seats_fp32(
        ws.fencoded,
        ws.ftiles_in,
        ws.fseats_in,
        batch,
        W,
        stream
    );
    kernels::launch_gather_pair_fp32(
        ws.fencoded,
        ws.fglobal_in,
        batch,
        kTokenCount,
        kMatchToken,
        kSelfSeatToken,
        W,
        stream
    );

    const auto& pk = params.packed_fp32();
    const int tile_cols = is_edit ? (3 * W) : (2 * W);
    lin(batch * kTileFaces,
        tile_cols,
        W,
        ws.ftiles_in,
        pk.w_tile_all,
        nullptr,
        ws.ftile_all,
        GemmEpilogue::Default);
    lin(batch * kSeatTokens,
        W,
        W,
        ws.fseats_in,
        pk.w_seat,
        nullptr,
        ws.fseat_proj,
        GemmEpilogue::Default);
    lin(batch, W, 2 * W, ws.fglobal_in, pk.w_global, p(ids.desc_p0_b), ws.fglobal_term);

    kernels::launch_fused_desc_edit_fwd_fp32(
        desc_i8,
        offsets,
        legal_count,
        tokens_fp32,
        pk.kind_table,
        ws.fseat_proj,
        pk.null_seat_proj,
        ws.ftile_all,
        pk.null_prim,
        ws.fglobal_term,
        pk.w_scal_t,
        pk.w_count,
        pk.w_red,
        is_edit ? p(ids.edit0_b) : nullptr,
        nullptr,
        ws.fdesc_hid,
        ws.fdelta_hid,
        is_edit,
        batch,
        W,
        stream
    );

    lin(cand_rows, W, W, ws.fdesc_hid, p(ids.desc_p2_w), p(ids.desc_p2_b), ws.fpub_out);
    if (debug != nullptr) {
        detail::download_f32(
            ws.fpub_out,
            static_cast<std::size_t>(cand_rows) * static_cast<std::size_t>(W),
            debug->public_out,
            stream
        );
    }

    const float* rep = ws.fpub_out;
    if (is_edit) {
        lin(cand_rows,
            W,
            W,
            ws.fdelta_hid,
            p(ids.edit2_w),
            nullptr,
            ws.fpriv_out,
            GemmEpilogue::Default);
        kernels::launch_cat2_ln_fwd_fp32(
            ws.fpriv_out,
            ws.fpub_out,
            p(ids.fuse_ln_w),
            p(ids.fuse_ln_b),
            ws.ffuse_ln,
            nullptr,
            nullptr,
            cand_rows,
            W,
            stream
        );
        lin(cand_rows,
            W,
            2 * W,
            ws.ffuse_ln,
            p(ids.fuse1_w),
            p(ids.fuse1_b),
            ws.ffuse_h1,
            GemmEpilogue::GeluBias);
        lin(cand_rows, W, W, ws.ffuse_h1, p(ids.fuse3_w), p(ids.fuse3_b), ws.ffuse_out);
        rep = ws.ffuse_out;
        if (debug != nullptr) {
            const std::size_t nc =
                static_cast<std::size_t>(cand_rows) * static_cast<std::size_t>(W);
            detail::download_f32(ws.fpriv_out, nc, debug->private_out, stream);
            detail::download_f32(ws.ffuse_out, nc, debug->fused_out, stream);
        }
    }

    ln(rep, ids.score_ln_w, ids.score_ln_b, ws.fscore_ln, cand_rows);
    lin(cand_rows,
        W,
        W,
        ws.fscore_ln,
        p(ids.score1_w),
        p(ids.score1_b),
        ws.fscore_h1,
        GemmEpilogue::GeluBias);
    kernels::launch_dot1_bias_fp32(
        ws.fscore_h1,
        p(ids.score3_w),
        p(ids.score3_b),
        out_logits_f32,
        cand_rows,
        W,
        stream
    );
}

// Rollout collector built on CUDA Graphs.

namespace {

__global__ void __launch_bounds__(256) compute_turn_old_value_4class_kernel(
    const float* __restrict__ values_f32,
    const std::uint32_t* __restrict__ d_dec_count,
    const float* __restrict__ d_ppo_lambda,
    float* __restrict__ out_old_value,
    int max_games
) {
    const int dec = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int n = static_cast<int>(*d_dec_count);
    if (dec >= n || dec >= max_games) {
        return;
    }
    const std::size_t base = static_cast<std::size_t>(dec) * 4U;
    const float v0 = values_f32[base + 0U];
    const float v1 = values_f32[base + 1U];
    const float v2 = values_f32[base + 2U];
    const float v3 = values_f32[base + 3U];
    const float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    const float e0 = expf(v0 - mx);
    const float e1 = expf(v1 - mx);
    const float e2 = expf(v2 - mx);
    const float e3 = expf(v3 - mx);
    const float inv_s = 1.0f / (e0 + e1 + e2 + e3);
    const float lam = *d_ppo_lambda;
    out_old_value[dec] =
        (6.0f * (e0 * inv_s) + 3.0f * (e1 * inv_s) - lam * (e3 * inv_s)) * (1.0f / 6.0f);
}

void restore_rollout_l2_persist(std::size_t num_bytes) noexcept {
    if (num_bytes == 0U) {
        return;
    }
    int dev = 0;
    int persist_max = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&persist_max, cudaDevAttrMaxPersistingL2CacheSize, dev) !=
            cudaSuccess ||
        persist_max <= 0) {
        return;
    }
    const std::size_t target = std::min(num_bytes, static_cast<std::size_t>(persist_max) / 2U);
    if (target > 0U) {
        (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, target);
    }
}

}  // namespace

void reset_persisting_l2_cache() noexcept {
    detail::reset_l2_persist();
}

GraphedRolloutCollector::GraphedRolloutCollector(
    const ModelConfig& cfg,
    int games,
    int max_turn_acts_per_game
)
    : cfg_(cfg),
      games_(games),
      max_turn_acts_per_game_(max_turn_acts_per_game),
      max_turn_acts_(games * max_turn_acts_per_game),
      ws_(cfg, games, games * max_turn_acts_per_game, false) {
    // Align tail tiers to multiples of 16 when games >= 16 so FP8 rollout never drops to BF16.
    auto align_tier = [g = games_](int raw) noexcept {
        if (g < 16) {
            return std::max(raw, 1);
        }
        return std::min(((std::max(raw, 16) + 15) / 16) * 16, g);
    };
    constexpr std::array<int, kGraphTiers> kNum{1, 1, 7, 3, 5, 1, 3, 1, 3, 1, 1, 1};
    constexpr std::array<int, kGraphTiers> kDen{1, 1, 8, 4, 8, 2, 8, 4, 16, 8, 16, 32};
    for (int t = 0; t < kGraphTiers; ++t) {
        const auto tu = static_cast<std::size_t>(t);
        tier_games_[t] = (t < 2) ? games_ : align_tier((games_ * kNum[tu]) / kDen[tu]);
    }
    tier_acts_[0] = tier_games_[0] * max_turn_acts_per_game_;
    for (int t = 1; t < kGraphTiers; ++t) {
        const int tg = tier_games_[t];
        int ta = std::min(tg * max_turn_acts_per_game_, max_turn_acts_);
        if (tg >= 512) {
            ta = std::min(ta, ((tg * 11 + 255) / 256) * 256);
        } else if (tg >= 256) {
            ta = std::min(ta, tg * std::min(max_turn_acts_per_game_, 12));
        }
        tier_acts_[t] = ta;
    }
    const auto G = static_cast<std::size_t>(games_);
    const auto N = static_cast<std::size_t>(max_turn_acts_);
    const std::size_t tok_elems =
        static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(kTokenWidth);

    ArenaPlanner p;
    const std::size_t o_tok = p.reserve<std::uint16_t>(G * tok_elems);
    const std::size_t o_desc = p.reserve<std::int8_t>(N * static_cast<std::size_t>(kActionWidth));
    const std::size_t o_off = p.reserve<std::uint32_t>(G);
    const std::size_t o_lc = p.reserve<std::uint8_t>(G);
    const std::size_t o_slot = p.reserve<std::uint16_t>(G);
    const std::size_t o_seat = p.reserve<std::uint8_t>(G);
    const std::size_t o_rid = p.reserve<std::uint8_t>(G);
    const std::size_t o_sflg = p.reserve<std::uint8_t>(G);
    const std::size_t o_mro = p.reserve<std::uint8_t>(G);
    const std::size_t o_map = p.reserve<std::int32_t>(G);
    const std::size_t o_cur = p.reserve<std::uint32_t>(4U);
    const std::size_t o_seed = p.reserve<std::uint64_t>(1U);
    const std::size_t o_lam = p.reserve<float>(1U);
    const std::size_t o_log = p.reserve<float>(N);
    const std::size_t o_val = p.reserve<float>(G * static_cast<std::size_t>(cfg_.critic_classes));
    const std::size_t o_ch = p.reserve<std::uint8_t>(G);
    const std::size_t o_olp = p.reserve<float>(G);
    const std::size_t o_oval = p.reserve<float>(G);

    stage_arena_.allocate(p.total_bytes(256U));
    stage_arena_.zero_async(nullptr);

    turn_arch_.tokens = stage_arena_.at<std::uint16_t>(o_tok);
    turn_arch_.desc_i8 = stage_arena_.at<std::int8_t>(o_desc);
    turn_arch_.offsets = stage_arena_.at<std::uint32_t>(o_off);
    turn_arch_.legal_count = stage_arena_.at<std::uint8_t>(o_lc);
    turn_arch_.slot = stage_arena_.at<std::uint16_t>(o_slot);
    turn_arch_.seat = stage_arena_.at<std::uint8_t>(o_seat);
    turn_arch_.round_id = stage_arena_.at<std::uint8_t>(o_rid);
    turn_arch_.step_flags = stage_arena_.at<std::uint8_t>(o_sflg);
    turn_arch_.max_readout = stage_arena_.at<std::uint8_t>(o_mro);
    turn_arch_.turn_dec_map = stage_arena_.at<std::int32_t>(o_map);
    auto* cursors = stage_arena_.at<std::uint32_t>(o_cur);
    turn_arch_.d_dec_cursor = cursors + 0;
    turn_arch_.d_act_cursor = cursors + 1;
    turn_arch_.d_turn_active = nullptr;  // d_dec_cursor tracks active count without extra atomics
    d_step_counter_ = cursors + 3;
    d_rng_seed_ = stage_arena_.at<std::uint64_t>(o_seed);
    d_ppo_lambda_ = stage_arena_.at<float>(o_lam);
    cuda_check(
        cudaHostAlloc(
            reinterpret_cast<void**>(&h_scalars_),
            sizeof(PinnedScalars),
            cudaHostAllocDefault
        ),
        "rollout pinned scalars alloc"
    );
    *h_scalars_ = PinnedScalars{};
    turn_arch_.cap_dec = static_cast<std::uint32_t>(games_);
    turn_arch_.cap_act = static_cast<std::uint32_t>(max_turn_acts_);

    turn_logits_ = stage_arena_.at<float>(o_log);
    turn_values_ = stage_arena_.at<float>(o_val);
    turn_chosen_ = stage_arena_.at<std::uint8_t>(o_ch);
    turn_old_logp_ = stage_arena_.at<float>(o_olp);
    turn_old_value_ = stage_arena_.at<float>(o_oval);

    turn_src_.tokens = turn_arch_.tokens;
    turn_src_.desc_i8 = turn_arch_.desc_i8;
    turn_src_.offsets = turn_arch_.offsets;
    turn_src_.legal_count = turn_arch_.legal_count;
    turn_src_.slot = turn_arch_.slot;
    turn_src_.seat = turn_arch_.seat;
    turn_src_.round_id = turn_arch_.round_id;
    turn_src_.step_flags = turn_arch_.step_flags;
    turn_src_.max_readout = turn_arch_.max_readout;
    turn_src_.chosen_idx = turn_chosen_;
    turn_src_.old_logp = turn_old_logp_;
    turn_src_.old_value = turn_old_value_;
    turn_src_.d_dec_count = turn_arch_.d_dec_cursor;
    turn_src_.d_act_count = turn_arch_.d_act_cursor;
}

GraphedRolloutCollector::~GraphedRolloutCollector() {
    destroy_graph();
    if (h_scalars_ != nullptr) {
        (void)cudaFreeHost(h_scalars_);
        h_scalars_ = nullptr;
    }
}

void GraphedRolloutCollector::destroy_graph() noexcept {
    for (int t = 0; t < kGraphTiers; ++t) {
        if (graph_exec_[t] != nullptr) {
            (void)cudaGraphExecDestroy(graph_exec_[t]);
            graph_exec_[t] = nullptr;
        }
    }
    cap_batch_ = nullptr;
    cap_params_ = nullptr;
    cap_archive_ = nullptr;
}

GraphedRolloutCollector::RolloutStats GraphedRolloutCollector::collect_cohort(
    mahcu::CudaBatch& batch,
    const PolicyParams& params,
    PolicyRunner& runner,
    std::uint64_t rng_seed,
    bool greedy,
    const kernels::EpisodeAppendViews* archive,
    float ppo_lambda
) {
    if (batch.games() != games_) {
        throw std::invalid_argument("GraphedRolloutCollector::collect_cohort games mismatch");
    }
    mahcu::DeviceViews views = batch.device_views();
    auto stream = static_cast<cudaStream_t>(views.stream);

    // Pre-probe all cuBLASLt plans for every graph tier outside capture.
    for (int t = 0; t < kGraphTiers; ++t) {
        runner.prepare_bf16(cfg_, tier_games_[t], tier_acts_[t], stream);
    }

    const void* arch_ptr = (archive != nullptr) ? archive->token_base() : nullptr;
    const bool need_capture =
        (graph_exec_[0] == nullptr || cap_batch_ != &batch || cap_params_ != params.bf16_base() ||
         cap_archive_ != arch_ptr || cap_greedy_ != greedy || cap_fp8_ != runner.use_fp8());
    if (need_capture) {
        destroy_graph();
        const bool defer_4class_val = (archive != nullptr && cfg_.critic_classes == 4);
        for (int t = 0; t < kGraphTiers; ++t) {
            const int tg = tier_games_[t];
            const int ta = tier_acts_[t];
            mahcu::CompactArchiveViews tier_arch = turn_arch_;
            tier_arch.cap_dec = static_cast<std::uint32_t>(tg);
            tier_arch.cap_act = static_cast<std::uint32_t>(ta);

            cudaGraph_t graph = nullptr;
            cuda_check(
                cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                "rollout begin capture"
            );
            kernels::launch_reset_turn_stage(
                tier_arch.d_dec_cursor,
                tier_arch.d_act_cursor,
                tier_arch.d_turn_active,
                tier_arch.legal_count,
                tg,
                stream
            );
            batch.encode_packet_compact_async(tier_arch, stream);
            runner.forward_ragged_bf16(
                params,
                ws_,
                reinterpret_cast<const __nv_bfloat16*>(tier_arch.tokens),
                tier_arch.desc_i8,
                tier_arch.offsets,
                tier_arch.legal_count,
                tg,
                ta,
                turn_logits_,
                (archive != nullptr) ? turn_values_ : nullptr,
                stream
            );
            kernels::launch_ragged_sample_or_argmax_f32(
                turn_logits_,
                (archive != nullptr && !defer_4class_val) ? turn_values_ : nullptr,
                tier_arch.desc_i8,
                tier_arch.offsets,
                tier_arch.legal_count,
                tier_arch.turn_dec_map,
                views.ext_actions,
                (archive != nullptr) ? turn_chosen_ : nullptr,
                (archive != nullptr) ? turn_old_logp_ : nullptr,
                (archive != nullptr && !defer_4class_val) ? turn_old_value_ : nullptr,
                d_rng_seed_,
                d_step_counter_,
                greedy,
                games_,
                stream,
                cfg_.critic_classes,
                12.0F
            );
            if (defer_4class_val) {
                const unsigned int vb = static_cast<unsigned int>((tg + 255) / 256);
                compute_turn_old_value_4class_kernel<<<vb, 256U, 0, stream>>>(
                    turn_values_,
                    tier_arch.d_dec_cursor,
                    d_ppo_lambda_,
                    turn_old_value_,
                    tg
                );
            }
            if (archive != nullptr) {
                kernels::launch_append_turn_to_archive(turn_src_, *archive, tg, ta, stream);
            }
            batch.step_cohort_async(views.ext_actions, stream);

            cuda_check(cudaStreamEndCapture(stream, &graph), "rollout end capture");
            detail::apply_l2_persist_window(graph, ws_.l2_persist_base, ws_.l2_persist_bytes);
            cuda_check(
                cudaGraphInstantiate(&graph_exec_[t], graph, 0),
                "rollout instantiate graph"
            );
            (void)cudaGraphDestroy(graph);
        }
        cap_batch_ = &batch;
        cap_params_ = params.bf16_base();
        cap_archive_ = arch_ptr;
        cap_greedy_ = greedy;
        cap_fp8_ = runner.use_fp8();
    } else {
        restore_rollout_l2_persist(ws_.l2_persist_bytes);
    }

    h_scalars_->rng_seed = rng_seed;
    h_scalars_->ppo_lambda = ppo_lambda;
    h_scalars_->active = static_cast<std::uint32_t>(games_);
    cuda_check(
        cudaMemcpyAsync(
            d_rng_seed_,
            &h_scalars_->rng_seed,
            sizeof(std::uint64_t),
            cudaMemcpyHostToDevice,
            stream
        ),
        "upload rollout rng seed"
    );
    cuda_check(
        cudaMemcpyAsync(
            d_ppo_lambda_,
            &h_scalars_->ppo_lambda,
            sizeof(float),
            cudaMemcpyHostToDevice,
            stream
        ),
        "upload rollout ppo_lambda"
    );
    cuda_check(
        cudaMemsetAsync(d_step_counter_, 0, sizeof(std::uint32_t), stream),
        "zero rollout step counter"
    );

    const auto t0 = std::chrono::steady_clock::now();
    int turns = 0;
    constexpr int kChunk = 32;
    constexpr int kMaxTurns = 4096;

    while (h_scalars_->active > 0U && turns < kMaxTurns) {
        int tier = (turns == 0) ? 0 : 1;
        for (int t = kGraphTiers - 1; t >= 2; --t) {
            if (static_cast<int>(h_scalars_->active) <= tier_games_[t]) {
                tier = t;
                break;
            }
        }
        const int chunk =
            (turns == 0) ? 8 : ((tier >= 8) ? 8 : ((tier >= 5 || turns >= 768) ? 16 : kChunk));
        for (int r = 0; r < chunk; ++r) {
            cuda_check(cudaGraphLaunch(graph_exec_[tier], stream), "rollout graph launch");
        }
        turns += chunk;
        cuda_check(
            cudaMemcpyAsync(
                &h_scalars_->active,
                turn_arch_.d_dec_cursor,
                sizeof(std::uint32_t),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "poll turn_active"
        );
        cuda_check(cudaStreamSynchronize(stream), "sync poll");
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    RolloutStats stats{};
    stats.turns_executed = turns;
    stats.elapsed_ms = ms;
    if (archive != nullptr) {
        cuda_check(
            cudaMemcpyAsync(
                &h_scalars_->ep_dec,
                archive->d_dec_cursor,
                sizeof(std::uint32_t),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "read ep dec"
        );
        cuda_check(
            cudaMemcpyAsync(
                &h_scalars_->ep_act,
                archive->d_act_cursor,
                sizeof(std::uint32_t),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "read ep act"
        );
        cuda_check(cudaStreamSynchronize(stream), "sync ep cursors");
        stats.total_decisions = h_scalars_->ep_dec;
        stats.total_candidates = h_scalars_->ep_act;
    }
    detail::reset_l2_persist();
    return stats;
}

}  // namespace hydra3
