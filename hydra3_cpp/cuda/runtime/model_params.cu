#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "detail/trainer_internal.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels/mxfp8_ffn_sm120a.cuh"
#include "hydra3/model.hpp"

namespace hydra3 {

namespace detail {

bool should_use_qkv_fp8(const ModelConfig& cfg, bool run_fp8) noexcept {
    if (!run_fp8) {
        return false;
    }
    if (!cfg.gated_attn && cfg.heads == 4 && cfg.head_dim() == 32) {
        return kernels::sm120a_ffn_fused_available();
    }
    return cfg.heads == 8 && cfg.head_dim() == 64 && (!cfg.gated_attn || cfg.attn_res) &&
        kernels::sm120a_ffn_fused_available();
}

}  // namespace detail

// Policy parameters.

int PolicyParams::add_param(std::string name, std::vector<std::size_t> shape) {
    std::size_t n = 1U;
    for (const std::size_t d : shape) {
        n *= d;
    }
    const int id = static_cast<int>(specs_.size());
    const std::size_t off = align_up(padded_numel_, 8U);  // >= 16B in BF16, >= 32B in FP32
    specs_.push_back(ParamSpec{std::move(name), std::move(shape), n, off});
    total_numel_ += n;
    padded_numel_ = off + n;
    return id;
}

PolicyParams::PolicyParams(const ModelConfig& cfg) : cfg_(cfg) {
    cfg_.validate();
    const auto w = static_cast<std::size_t>(cfg_.width);
    const auto f = static_cast<std::size_t>(cfg_.ff);

    ids_.features_w =
        add_param("encoder.features.weight", {w, static_cast<std::size_t>(kTokenWidth)});
    ids_.features_b = add_param("encoder.features.bias", {w});
    ids_.role_suit = add_param("encoder.roles.suit.weight", {3U, w});
    ids_.role_rank = add_param("encoder.roles.rank.weight", {9U, w});
    ids_.role_honor = add_param("encoder.roles.honor.weight", {7U, w});
    ids_.role_seat =
        add_param("encoder.roles.seat.weight", {static_cast<std::size_t>(kSeatTokens), w});
    ids_.role_match = add_param("encoder.roles.match", {w});
    ids_.norm_in_w = add_param("encoder.norm_in.weight", {w});
    ids_.norm_in_b = add_param("encoder.norm_in.bias", {w});

    ids_.blocks.resize(static_cast<std::size_t>(cfg_.depth));
    for (int l = 0; l < cfg_.depth; ++l) {
        const std::string p = "encoder.blocks." + std::to_string(l) + ".";
        auto& b = ids_.blocks[static_cast<std::size_t>(l)];
        b.norm_attn_w = add_param(p + "norm_attention.weight", {w});
        b.norm_attn_b = add_param(p + "norm_attention.bias", {w});
        b.qkv_w = add_param(p + "qkv.weight", {3U * w, w});
        b.qkv_b = add_param(p + "qkv.bias", {3U * w});
        b.attn_out_w = add_param(p + "attention_out.weight", {w, w});
        b.attn_out_b = add_param(p + "attention_out.bias", {w});
        b.norm_ff_w = add_param(p + "norm_ff.weight", {w});
        b.norm_ff_b = add_param(p + "norm_ff.bias", {w});
        b.ff0_w = add_param(p + "ff.0.weight", {f, w});
        b.ff0_b = add_param(p + "ff.0.bias", {f});
        b.ff2_w = add_param(p + "ff.2.weight", {w, f});
        b.ff2_b = add_param(p + "ff.2.bias", {w});
        if (cfg_.gated_attn) {
            const auto h = static_cast<std::size_t>(cfg_.heads);
            b.attn_gate_w = add_param(p + "attention_gate.weight", {h, w});
            b.attn_gate_b = add_param(p + "attention_gate.bias", {h});
        }
    }

    if (cfg_.attn_res) {
        ids_.attn_res_q =
            add_param("encoder.attn_res.query", {static_cast<std::size_t>(cfg_.depth) + 1U, w});
    }
    ids_.norm_out_w = add_param("encoder.norm_out.weight", {w});
    ids_.norm_out_b = add_param("encoder.norm_out.bias", {w});

    ids_.desc_kind =
        add_param("scorer.descriptor.kind.weight", {static_cast<std::size_t>(kActionKindCount), w});
    ids_.desc_null_seat = add_param("scorer.descriptor.null_seat", {w});
    ids_.desc_null_tile = add_param("scorer.descriptor.null_tile", {w});
    ids_.desc_p0_w = add_param("scorer.descriptor.projection.0.weight", {w, 6U * w + 14U});
    ids_.desc_p0_b = add_param("scorer.descriptor.projection.0.bias", {w});
    ids_.desc_p2_w = add_param("scorer.descriptor.projection.2.weight", {w, w});
    ids_.desc_p2_b = add_param("scorer.descriptor.projection.2.bias", {w});

    if (cfg_.scorer == ScorerKind::Edit) {
        ids_.edit0_w = add_param("scorer.edit.0.weight", {w, w + 2U});
        ids_.edit0_b = add_param("scorer.edit.0.bias", {w});
        ids_.edit2_w = add_param("scorer.edit.2.weight", {w, w});
        ids_.edit2_b = add_param("scorer.edit.2.bias", {w});
        ids_.fuse_ln_w = add_param("scorer.fuse.0.weight", {2U * w});
        ids_.fuse_ln_b = add_param("scorer.fuse.0.bias", {2U * w});
        ids_.fuse1_w = add_param("scorer.fuse.1.weight", {w, 2U * w});
        ids_.fuse1_b = add_param("scorer.fuse.1.bias", {w});
        ids_.fuse3_w = add_param("scorer.fuse.3.weight", {w, w});
        ids_.fuse3_b = add_param("scorer.fuse.3.bias", {w});
    }

    ids_.score_ln_w = add_param("score.net.0.weight", {w});
    ids_.score_ln_b = add_param("score.net.0.bias", {w});
    ids_.score1_w = add_param("score.net.1.weight", {w, w});
    ids_.score1_b = add_param("score.net.1.bias", {w});
    ids_.score3_w = add_param("score.net.3.weight", {1U, w});
    ids_.score3_b = add_param("score.net.3.bias", {1U});

    ids_.critic_ln_w = add_param("critic.net.0.weight", {2U * w});
    ids_.critic_ln_b = add_param("critic.net.0.bias", {2U * w});
    ids_.critic1_w = add_param("critic.net.1.weight", {w, 2U * w});
    ids_.critic1_b = add_param("critic.net.1.bias", {w});
    const auto c = static_cast<std::size_t>(cfg_.critic_classes);
    ids_.critic3_w = add_param("critic.net.3.weight", {c, w});
    ids_.critic3_b = add_param("critic.net.3.bias", {c});

    padded_numel_ = align_up(padded_numel_, 8U);
    if (total_numel_ != cfg_.parameter_count()) {
        throw std::runtime_error("PolicyParams parameter count mismatch vs ModelConfig");
    }

    const std::size_t tile_mult = (cfg_.scorer == ScorerKind::Edit) ? 3U : 2U;
    ArenaPlanner p;
    const std::size_t off_fp32 = p.reserve<float>(padded_numel_, 64U);
    const std::size_t off_bf16 = p.reserve<__nv_bfloat16>(padded_numel_, 64U);
    const std::size_t off_role_bf16 =
        p.reserve<__nv_bfloat16>(static_cast<std::size_t>(kTokenCount) * w, 64U);
    const std::size_t off_role_fp32 =
        p.reserve<float>(static_cast<std::size_t>(kTokenCount) * w, 64U);

    auto reserve_packed = [&](auto tag) {
        using T = decltype(tag);
        struct Offs {
            std::size_t tile, seat, glob, kind, scal, ktab, nseat, nprim, wc, wr;
        };
        return Offs{
            p.reserve<T>(tile_mult * w * w, 64U),
            p.reserve<T>(w * w, 64U),
            p.reserve<T>(2U * w * w, 64U),
            p.reserve<T>(w * w, 64U),
            p.reserve<T>(14U * w, 64U),
            p.reserve<T>(static_cast<std::size_t>(kActionKindCount) * w, 64U),
            p.reserve<T>(w, 64U),
            p.reserve<T>(w, 64U),
            p.reserve<T>(w, 64U),
            p.reserve<T>(w, 64U),
        };
    };
    const auto pb = reserve_packed(__nv_bfloat16{});
    const auto pf = reserve_packed(float{});

    const std::size_t L = static_cast<std::size_t>(cfg_.depth);
    if (4U * L + 1U > static_cast<std::size_t>(kernels::Fp8WeightBatch::kMaxMats)) {
        throw std::runtime_error("Model depth exceeds Fp8WeightBatch capacity");
    }

    const bool g4_fp8_t =
        query_device_profile().is_g4 && (cfg_.width % 64) == 0 && (cfg_.ff % 64) == 0;
    const bool need_fp8_t = g4_fp8_t ||
        ((cfg_.width == 128) && (cfg_.heads == 4) && !cfg_.gated_attn && !cfg_.attn_res);
    const bool need_ff2_wt = need_fp8_t;

    struct Fp8BlkOffs {
        std::size_t qkv, qkv_t, ao, ao_t, ff0, ff0_t, ff2, ff2_t;
    };

    std::vector<Fp8BlkOffs> fp8_bo(L);
    for (std::size_t l = 0U; l < L; ++l) {
        fp8_bo[l].qkv = p.reserve<std::uint8_t>(3U * w * w, 64U);
        fp8_bo[l].qkv_t = need_fp8_t ? p.reserve<std::uint8_t>(w * 3U * w, 64U) : 0U;
        fp8_bo[l].ao = p.reserve<std::uint8_t>(w * w, 64U);
        fp8_bo[l].ao_t = need_fp8_t ? p.reserve<std::uint8_t>(w * w, 64U) : 0U;
        fp8_bo[l].ff0 = p.reserve<std::uint8_t>(f * w, 64U);
        fp8_bo[l].ff0_t = need_fp8_t ? p.reserve<std::uint8_t>(w * f, 64U) : 0U;
        fp8_bo[l].ff2 = p.reserve<std::uint8_t>(w * f, 64U);
        fp8_bo[l].ff2_t = need_ff2_wt ? p.reserve<std::uint8_t>(f * w, 64U) : 0U;
    }
    const std::size_t off_fp8_tile = p.reserve<std::uint8_t>(tile_mult * w * w, 64U);
    const std::size_t off_fp8_tile_t =
        need_fp8_t ? p.reserve<std::uint8_t>(tile_mult * w * w, 64U) : 0U;
    const std::size_t off_fp8_scales = p.reserve<float>(4U * L + 1U, 64U);

    arena_.allocate(p.total_bytes(256U));
    arena_.zero_async(nullptr);

    fp32_base_ = arena_.at<float>(off_fp32);
    bf16_base_ = arena_.at<__nv_bfloat16>(off_bf16);
    role_table_bf16_ = arena_.at<__nv_bfloat16>(off_role_bf16);
    role_table_fp32_ = arena_.at<float>(off_role_fp32);

    packed_bf16_.w_tile_all = arena_.at<__nv_bfloat16>(pb.tile);
    packed_bf16_.w_seat = arena_.at<__nv_bfloat16>(pb.seat);
    packed_bf16_.w_global = arena_.at<__nv_bfloat16>(pb.glob);
    packed_bf16_.w_kind = arena_.at<__nv_bfloat16>(pb.kind);
    packed_bf16_.w_scal_t = arena_.at<__nv_bfloat16>(pb.scal);
    packed_bf16_.kind_table = arena_.at<__nv_bfloat16>(pb.ktab);
    packed_bf16_.null_seat_proj = arena_.at<__nv_bfloat16>(pb.nseat);
    packed_bf16_.null_prim = arena_.at<__nv_bfloat16>(pb.nprim);
    packed_bf16_.w_count = arena_.at<__nv_bfloat16>(pb.wc);
    packed_bf16_.w_red = arena_.at<__nv_bfloat16>(pb.wr);

    packed_fp32_.w_tile_all = arena_.at<float>(pf.tile);
    packed_fp32_.w_seat = arena_.at<float>(pf.seat);
    packed_fp32_.w_global = arena_.at<float>(pf.glob);
    packed_fp32_.w_kind = arena_.at<float>(pf.kind);
    packed_fp32_.w_scal_t = arena_.at<float>(pf.scal);
    packed_fp32_.kind_table = arena_.at<float>(pf.ktab);
    packed_fp32_.null_seat_proj = arena_.at<float>(pf.nseat);
    packed_fp32_.null_prim = arena_.at<float>(pf.nprim);
    packed_fp32_.w_count = arena_.at<float>(pf.wc);
    packed_fp32_.w_red = arena_.at<float>(pf.wr);

    float* fp8_scales = arena_.at<float>(off_fp8_scales);
    fp8_.blocks.resize(L);
    fp8_batch_.count = 0;
    auto push_fp8_mat = [&](const __nv_bfloat16* src,
                            std::uint8_t* dst,
                            float* scale,
                            std::size_t numel,
                            std::uint8_t* dst_t = nullptr,
                            int rows = 0,
                            int cols = 0) {
        const int idx = fp8_batch_.count++;
        if (idx >= kernels::Fp8WeightBatch::kMaxMats) {
            throw std::runtime_error("Fp8WeightBatch capacity exceeded");
        }
        fp8_batch_.src[idx] = src;
        fp8_batch_.dst[idx] = dst;
        fp8_batch_.dst_t[idx] = dst_t;
        fp8_batch_.scale[idx] = scale;
        fp8_batch_.numel[idx] = numel;
        fp8_batch_.rows[idx] = rows;
        fp8_batch_.cols[idx] = cols;
    };
    for (std::size_t l = 0U; l < L; ++l) {
        const auto& bid = ids_.blocks[l];
        auto& fb = fp8_.blocks[l];
        fb.qkv_w = arena_.at<std::uint8_t>(fp8_bo[l].qkv);
        fb.qkv_wt = need_fp8_t ? arena_.at<std::uint8_t>(fp8_bo[l].qkv_t) : nullptr;
        fb.attn_out_w = arena_.at<std::uint8_t>(fp8_bo[l].ao);
        fb.attn_out_wt = need_fp8_t ? arena_.at<std::uint8_t>(fp8_bo[l].ao_t) : nullptr;
        fb.ff0_w = arena_.at<std::uint8_t>(fp8_bo[l].ff0);
        fb.ff0_wt = need_fp8_t ? arena_.at<std::uint8_t>(fp8_bo[l].ff0_t) : nullptr;
        fb.ff2_w = arena_.at<std::uint8_t>(fp8_bo[l].ff2);
        fb.ff2_wt = need_ff2_wt ? arena_.at<std::uint8_t>(fp8_bo[l].ff2_t) : nullptr;
        fb.s_qkv_w = fp8_scales + 4U * l + 0U;
        fb.s_attn_out_w = fp8_scales + 4U * l + 1U;
        fb.s_ff0_w = fp8_scales + 4U * l + 2U;
        fb.s_ff2_w = fp8_scales + 4U * l + 3U;
        push_fp8_mat(
            bf16(bid.qkv_w),
            fb.qkv_w,
            fb.s_qkv_w,
            3U * w * w,
            fb.qkv_wt,
            static_cast<int>(3U * w),
            static_cast<int>(w)
        );
        push_fp8_mat(
            bf16(bid.attn_out_w),
            fb.attn_out_w,
            fb.s_attn_out_w,
            w * w,
            fb.attn_out_wt,
            static_cast<int>(w),
            static_cast<int>(w)
        );
        push_fp8_mat(
            bf16(bid.ff0_w),
            fb.ff0_w,
            fb.s_ff0_w,
            f * w,
            fb.ff0_wt,
            static_cast<int>(f),
            static_cast<int>(w)
        );
        push_fp8_mat(
            bf16(bid.ff2_w),
            fb.ff2_w,
            fb.s_ff2_w,
            w * f,
            fb.ff2_wt,
            static_cast<int>(w),
            static_cast<int>(f)
        );
    }
    fp8_.w_tile_all = arena_.at<std::uint8_t>(off_fp8_tile);
    fp8_.w_tile_all_wt = need_fp8_t ? arena_.at<std::uint8_t>(off_fp8_tile_t) : nullptr;
    fp8_.s_w_tile_all = fp8_scales + 4U * L + 0U;
    push_fp8_mat(
        packed_bf16_.w_tile_all,
        fp8_.w_tile_all,
        fp8_.s_w_tile_all,
        tile_mult * w * w,
        fp8_.w_tile_all_wt,
        static_cast<int>(tile_mult * w),
        static_cast<int>(w)
    );
}

void PolicyParams::load_safetensors(
    const SafeTensorsFile& file,
    std::string_view prefix,
    cudaStream_t stream
) {
    std::vector<float> host_buf(padded_numel_, 0.0f);
    for (const ParamSpec& spec : specs_) {
        const std::string key = std::string(prefix) + spec.name;
        const StTensorInfo& info = file.info(key);
        if (info.dtype != StDtype::F32) {
            throw std::runtime_error("Expected F32 parameter tensor for " + key);
        }
        if (info.shape != spec.shape) {
            throw std::runtime_error("Shape mismatch for parameter tensor " + key);
        }
        const auto data = file.view<float>(key, StDtype::F32);
        std::memcpy(host_buf.data() + spec.offset_elems, data.data(), spec.numel * sizeof(float));
    }
    cuda_check(
        cudaMemcpyAsync(
            fp32_base_,
            host_buf.data(),
            padded_numel_ * sizeof(float),
            cudaMemcpyHostToDevice,
            stream
        ),
        "PolicyParams::load_safetensors H2D"
    );
    sync_bf16_and_derived(stream);
    sync_fp32_derived(stream);
    cuda_check(cudaStreamSynchronize(stream), "PolicyParams::load_safetensors sync");
}

void PolicyParams::sync_bf16_and_derived(cudaStream_t stream) {
    kernels::launch_fp32_to_bf16(fp32_base_, bf16_base_, padded_numel_, stream);
    kernels::launch_build_role_table_bf16(
        bf16(ids_.role_suit),
        bf16(ids_.role_rank),
        bf16(ids_.role_honor),
        bf16(ids_.role_seat),
        bf16(ids_.role_match),
        role_table_bf16_,
        cfg_.width,
        stream
    );
    const bool is_edit = (cfg_.scorer == ScorerKind::Edit);
    kernels::launch_pack_scorer_weights_bf16(
        bf16(ids_.desc_p0_w),
        bf16(ids_.desc_kind),
        bf16(ids_.desc_null_seat),
        bf16(ids_.desc_null_tile),
        is_edit ? bf16(ids_.edit0_w) : nullptr,
        is_edit,
        cfg_.width,
        packed_bf16_,
        stream
    );
    sync_fp8_weights(stream);
}

void PolicyParams::sync_fp8_weights(cudaStream_t stream) const {
    kernels::launch_quantize_fp8_weights_e4m3(fp8_batch_, stream);
}

void PolicyParams::sync_fp32_derived(cudaStream_t stream) {
    kernels::launch_build_role_table_fp32(
        fp32(ids_.role_suit),
        fp32(ids_.role_rank),
        fp32(ids_.role_honor),
        fp32(ids_.role_seat),
        fp32(ids_.role_match),
        role_table_fp32_,
        cfg_.width,
        stream
    );
    const bool is_edit = (cfg_.scorer == ScorerKind::Edit);
    kernels::launch_pack_scorer_weights_fp32(
        fp32(ids_.desc_p0_w),
        fp32(ids_.desc_kind),
        fp32(ids_.desc_null_seat),
        fp32(ids_.desc_null_tile),
        is_edit ? fp32(ids_.edit0_w) : nullptr,
        is_edit,
        cfg_.width,
        packed_fp32_,
        stream
    );
}

// Activation and parameter storage for one policy forward pass.

PolicyForwardWorkspace::PolicyForwardWorkspace(
    const ModelConfig& cfg,
    int max_batch,
    int max_cand_rows,
    bool enable_fp32
)
    : max_batch_(max_batch), max_cand_rows_(max_cand_rows) {
    const auto B = static_cast<std::size_t>(max_batch);
    const auto N = static_cast<std::size_t>(max_cand_rows);
    const auto S = static_cast<std::size_t>(kTokenCount);
    const auto W = static_cast<std::size_t>(cfg.width);
    const auto F = static_cast<std::size_t>(cfg.ff);
    const std::size_t tile_mult = (cfg.scorer == ScorerKind::Edit) ? 3U : 2U;

    auto plan_type = [&](auto tag, GpuArena& arena) {
        using T = decltype(tag);
        ArenaPlanner p;
        struct Offs {
            std::size_t xa, xb, ln, qkv, ao, h1, enc, ti, si, gi, ta, sp, gt, dh, dlh, po, pro, fln,
                fh1, fo, sln, sh1, cln, ch1, res_acc, fp8a, fp8sc, fp8isc, fp8am, fp8hist, fp8cur,
                fp8frz, fp8cam;
            std::array<std::size_t, 5> res_sum;
        };
        Offs o{};
        // Place the hottest rollout buffers (x_a, fp8_a, qkv, attn_o) contiguously at
        // the front of the arena so a single L2 AccessPolicyWindow pins them.
        o.xa = p.reserve<T>(B * S * W, 256U);
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            const std::size_t fp8_elems =
                std::max(B * S * W, B * static_cast<std::size_t>(kTileFaces) * W);
            o.fp8a = p.reserve<std::uint8_t>(fp8_elems, 256U);
        }
        o.qkv = p.reserve<T>(B * S * 3U * W, 256U);
        o.ao = p.reserve<T>(B * S * W, 256U);
        o.xb = p.reserve<T>(B * S * W);
        o.ln = p.reserve<T>(B * S * W);
        o.h1 = p.reserve<T>(B * S * F);
        o.enc = p.reserve<T>(B * S * W);
        o.ti = p.reserve<T>(B * static_cast<std::size_t>(kTileFaces) * W);
        o.si = p.reserve<T>(B * static_cast<std::size_t>(kSeatTokens) * W);
        o.gi = p.reserve<T>(B * 2U * W);
        o.ta = p.reserve<T>(B * static_cast<std::size_t>(kTileFaces) * tile_mult * W);
        o.sp = p.reserve<T>(B * static_cast<std::size_t>(kSeatTokens) * W);
        o.gt = p.reserve<T>(B * W);
        o.dh = p.reserve<T>(N * W);
        o.dlh = p.reserve<T>(N * W);
        o.po = p.reserve<T>(N * W);
        o.pro = p.reserve<T>(N * W);
        o.fln = p.reserve<T>(N * 2U * W);
        o.fh1 = p.reserve<T>(N * W);
        o.fo = p.reserve<T>(N * W);
        o.sln = p.reserve<T>(N * W);
        o.sh1 = p.reserve<T>(N * W);
        o.cln = p.reserve<T>(B * 2U * W);
        o.ch1 = p.reserve<T>(B * W);
        if (cfg.attn_res) {
            for (std::size_t i = 0U; i < o.res_sum.size(); ++i) {
                o.res_sum[i] = p.reserve<T>(B * S * W);
            }
            o.res_acc = p.reserve<T>(B * S * W);
        }
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            const std::size_t fp8_slots = static_cast<std::size_t>(fp8_e4m3_slots(cfg.depth));
            o.fp8sc = p.reserve<float>(fp8_slots, 64U);
            o.fp8isc = p.reserve<float>(fp8_slots, 64U);
            o.fp8am = p.reserve<std::uint32_t>(fp8_slots, 64U);
            o.fp8hist = p.reserve<float>(
                fp8_slots * static_cast<std::size_t>(kernels::kFp8AmaxHistLen),
                64U
            );
            o.fp8cur = p.reserve<std::uint32_t>(1U, 64U);
            o.fp8frz = p.reserve<std::uint32_t>(1U, 64U);
            o.fp8cam = p.reserve<float>(1U, 64U);
        }
        arena.allocate(p.total_bytes(256U));
        arena.zero_async(nullptr);
        return o;
    };

    const auto bo = plan_type(__nv_bfloat16{}, bf16_arena_);
    x_a = bf16_arena_.at<__nv_bfloat16>(bo.xa);
    x_b = bf16_arena_.at<__nv_bfloat16>(bo.xb);
    ln_buf = bf16_arena_.at<__nv_bfloat16>(bo.ln);
    qkv = bf16_arena_.at<__nv_bfloat16>(bo.qkv);
    attn_o = bf16_arena_.at<__nv_bfloat16>(bo.ao);
    ff_h1 = bf16_arena_.at<__nv_bfloat16>(bo.h1);
    encoded = bf16_arena_.at<__nv_bfloat16>(bo.enc);
    tiles_in = bf16_arena_.at<__nv_bfloat16>(bo.ti);
    seats_in = bf16_arena_.at<__nv_bfloat16>(bo.si);
    global_in = bf16_arena_.at<__nv_bfloat16>(bo.gi);
    tile_all = bf16_arena_.at<__nv_bfloat16>(bo.ta);
    seat_proj = bf16_arena_.at<__nv_bfloat16>(bo.sp);
    global_term = bf16_arena_.at<__nv_bfloat16>(bo.gt);
    desc_hid = bf16_arena_.at<__nv_bfloat16>(bo.dh);
    delta_hid = bf16_arena_.at<__nv_bfloat16>(bo.dlh);
    pub_out = bf16_arena_.at<__nv_bfloat16>(bo.po);
    priv_out = bf16_arena_.at<__nv_bfloat16>(bo.pro);
    fuse_ln = bf16_arena_.at<__nv_bfloat16>(bo.fln);
    fuse_h1 = bf16_arena_.at<__nv_bfloat16>(bo.fh1);
    fuse_out = bf16_arena_.at<__nv_bfloat16>(bo.fo);
    score_ln = bf16_arena_.at<__nv_bfloat16>(bo.sln);
    score_h1 = bf16_arena_.at<__nv_bfloat16>(bo.sh1);
    critic_ln = bf16_arena_.at<__nv_bfloat16>(bo.cln);
    critic_h1 = bf16_arena_.at<__nv_bfloat16>(bo.ch1);
    if (cfg.attn_res) {
        for (std::size_t i = 0U; i < res_summaries.size(); ++i) {
            res_summaries[i] = bf16_arena_.at<__nv_bfloat16>(bo.res_sum[i]);
        }
        res_seg_acc = bf16_arena_.at<__nv_bfloat16>(bo.res_acc);
    }
    fp8_a = bf16_arena_.at<std::uint8_t>(bo.fp8a);
    fp8_scales.scale = bf16_arena_.at<float>(bo.fp8sc);
    fp8_scales.inv_scale = bf16_arena_.at<float>(bo.fp8isc);
    fp8_scales.amax_cur = bf16_arena_.at<std::uint32_t>(bo.fp8am);
    fp8_scales.amax_hist = bf16_arena_.at<float>(bo.fp8hist);
    fp8_scales.hist_cursor = bf16_arena_.at<std::uint32_t>(bo.fp8cur);
    fp8_scales.freeze_flag = bf16_arena_.at<std::uint32_t>(bo.fp8frz);
    fp8_chunk_amax = bf16_arena_.at<float>(bo.fp8cam);
    fp8_scales.num_e4m3 = fp8_e4m3_slots(cfg.depth);
    fp8_scales.total_slots = fp8_e4m3_slots(cfg.depth);
    kernels::launch_fp8_init_delayed_scales(fp8_scales, nullptr);
    l2_persist_base = x_a;
    // Pin x_a + fp8_a on !is_g4; on G4 W>=512 pin active fp8_a chunk within L2 persist budget.
    l2_persist_bytes = bo.qkv - bo.xa;
    const auto& prof = query_device_profile();
    const auto window_cap = static_cast<std::size_t>(prof.max_window_bytes);
    if (prof.is_g4 && W >= 512U) {
        const std::size_t b_ch =
            std::min<std::size_t>(B, static_cast<std::size_t>(prof.enc_rollout_chunk_w512));
        std::size_t cap = std::min(
            bo.qkv - bo.fp8a,
            std::max(b_ch * S * W, B * static_cast<std::size_t>(kTileFaces) * W)
        );
        if (prof.max_persist_l2_bytes > 0U) {
            cap = std::min(cap, static_cast<std::size_t>(prof.max_persist_l2_bytes) / 2U);
        }
        if (window_cap > 0U) {
            cap = std::min(cap, window_cap);
        }
        l2_persist_base = fp8_a;
        l2_persist_bytes = cap;
    } else if (prof.is_g4 && window_cap > 0U && l2_persist_bytes > window_cap) {
        l2_persist_base = fp8_a;
        l2_persist_bytes = std::min(bo.qkv - bo.fp8a, window_cap);
    }

    if (enable_fp32) {
        const auto fo = plan_type(float{}, fp32_arena_);
        fx_a = fp32_arena_.at<float>(fo.xa);
        fx_b = fp32_arena_.at<float>(fo.xb);
        fln_buf = fp32_arena_.at<float>(fo.ln);
        fqkv = fp32_arena_.at<float>(fo.qkv);
        fattn_o = fp32_arena_.at<float>(fo.ao);
        fff_h1 = fp32_arena_.at<float>(fo.h1);
        fencoded = fp32_arena_.at<float>(fo.enc);
        ftiles_in = fp32_arena_.at<float>(fo.ti);
        fseats_in = fp32_arena_.at<float>(fo.si);
        fglobal_in = fp32_arena_.at<float>(fo.gi);
        ftile_all = fp32_arena_.at<float>(fo.ta);
        fseat_proj = fp32_arena_.at<float>(fo.sp);
        fglobal_term = fp32_arena_.at<float>(fo.gt);
        fdesc_hid = fp32_arena_.at<float>(fo.dh);
        fdelta_hid = fp32_arena_.at<float>(fo.dlh);
        fpub_out = fp32_arena_.at<float>(fo.po);
        fpriv_out = fp32_arena_.at<float>(fo.pro);
        ffuse_ln = fp32_arena_.at<float>(fo.fln);
        ffuse_h1 = fp32_arena_.at<float>(fo.fh1);
        ffuse_out = fp32_arena_.at<float>(fo.fo);
        fscore_ln = fp32_arena_.at<float>(fo.sln);
        fscore_h1 = fp32_arena_.at<float>(fo.sh1);
        fcritic_ln = fp32_arena_.at<float>(fo.cln);
        fcritic_h1 = fp32_arena_.at<float>(fo.ch1);
        if (cfg.attn_res) {
            for (std::size_t i = 0U; i < fres_summaries.size(); ++i) {
                fres_summaries[i] = fp32_arena_.at<float>(fo.res_sum[i]);
            }
            fres_seg_acc = fp32_arena_.at<float>(fo.res_acc);
        }
    }
}

void PolicyRunner::prepare_bf16(
    const ModelConfig& cfg,
    int batch,
    int cand_rows,
    cudaStream_t stream
) {
    const int W = cfg.width;
    const int F = cfg.ff;
    const bool run_fp8 = use_fp8_ && ((W % 16) == 0) && ((batch % 16) == 0) && ((F % 16) == 0);
    const int enc_chunks = detail::encoder_chunk_count(cfg, batch, run_fp8, false);
    const int bs_enc = (batch / enc_chunks) * kTokenCount;
    const int tile_cols = (cfg.scorer == ScorerKind::Edit) ? (3 * W) : (2 * W);
    auto prep = [&](int m, int n, int k, GemmEpilogue ep) {
        if (m > 0 && n > 0 && k > 0) {
            cublas_.prepare(GemmKey{m, n, k, GemmDtype::BF16, false, true, ep, false}, stream);
        }
    };
    auto prep_fp8 = [&](int m, int n, int k, GemmEpilogue ep) {
        if (m > 0 && n > 0 && k > 0) {
            cublas_.prepare(
                GemmKey{m, n, k, GemmDtype::FP8_E4M3_BF16, false, true, ep, false},
                stream
            );
        }
    };
    if (W == 128 && !cfg.attn_res) {
        kernels::prepare_embed_ln_kernels();
    } else {
        prep(bs_enc, W, kTokenWidth, GemmEpilogue::Bias);  // features
    }
    if (run_fp8) {
        const bool run_mxfp8_fused = (W == 128) && (F > 0) && ((F % 128) == 0) &&
            (cfg.heads == 4) && (cfg.head_dim() == 32) && !cfg.gated_attn && !cfg.attn_res &&
            kernels::mxfp8_fused_gemm_available();
        const bool run_qkv_fp8 = detail::should_use_qkv_fp8(cfg, run_fp8);
        if (run_mxfp8_fused) {
            kernels::prepare_mxfp8_gemm_kernels();
        } else {
            if (run_qkv_fp8) {
                cublas_.prepare(
                    GemmKey{
                        bs_enc,
                        3 * W,
                        W,
                        GemmDtype::FP8_E4M3_E4M3,
                        false,
                        true,
                        GemmEpilogue::Bias,
                        false
                    },
                    stream
                );
            } else {
                prep_fp8(bs_enc, 3 * W, W, GemmEpilogue::Default);
            }
            if (cfg.attn_res) {
                prep_fp8(bs_enc, W, W, GemmEpilogue::Bias);
            }
            prep_fp8(bs_enc, W, W, GemmEpilogue::Default);
            if (kernels::sm120a_ffn_fused_supported(bs_enc, W, F)) {
                kernels::prepare_mxfp8_ffn_sm120a_kernels();
            } else {
                cublas_.prepare(
                    GemmKey{
                        bs_enc,
                        F,
                        W,
                        GemmDtype::FP8_E4M3_E4M3,
                        false,
                        true,
                        GemmEpilogue::GeluBias,
                        false
                    },
                    stream
                );
            }
        }
        if (!(run_mxfp8_fused && F == 384)) {
            prep_fp8(bs_enc, W, F, GemmEpilogue::Default);  // ff.2 (bias fused into add_ln_fwd)
        }
        if (!(run_mxfp8_fused && (tile_cols % 128) == 0)) {
            prep_fp8(batch * kTileFaces, tile_cols, W, GemmEpilogue::Default);  // tile_all
        }
    } else {
        prep(bs_enc, 3 * W, W, GemmEpilogue::Bias);  // qkv
        prep(bs_enc, W, W, GemmEpilogue::Default);  // attn_out (bias fused into add_ln_fwd)
        prep(bs_enc, F, W, GemmEpilogue::GeluBias);  // ff.0
        prep(bs_enc, W, F, GemmEpilogue::Default);  // ff.2 (bias fused into add_ln_fwd)
        prep(batch * kTileFaces, tile_cols, W, GemmEpilogue::Default);  // tile_all
    }
    // Policy scorer and critic heads stay in BF16 for logit precision and
    // zero extra quantization overhead on ragged candidate rows.
    prep(batch * kSeatTokens, W, W, GemmEpilogue::Default);  // seat_proj
    prep(batch, W, 2 * W, GemmEpilogue::Bias);  // global_term
    if (W == 128) {
        kernels::prepare_scorer_mlp_kernels();
    }
    if (W != 128 || cfg.critic_classes > 1) {
        prep(batch, W, 2 * W, GemmEpilogue::GeluBias);  // critic.1
    }
    if (!(cfg.scorer == ScorerKind::Edit && W == 128)) {
        prep(cand_rows, W, W, GemmEpilogue::Bias);  // desc.proj.2, fuse.3
        prep(cand_rows, W, W, GemmEpilogue::Default);  // edit.2
        prep(cand_rows, W, 2 * W, GemmEpilogue::GeluBias);  // fuse.1
        prep(cand_rows, W, W, GemmEpilogue::GeluBias);  // score.1
    }
}

namespace kernels {

namespace {

__global__ __launch_bounds__(128) void copy_fp8_e4m3_scales_kernel(
    Fp8DelayedScaleState src,
    Fp8DelayedScaleState dst,
    int n_e4m3,
    bool freeze_dst
) {
    for (int i = static_cast<int>(threadIdx.x); i < n_e4m3; i += static_cast<int>(blockDim.x)) {
        dst.scale[i] = src.scale[i];
        dst.inv_scale[i] = src.inv_scale[i];
    }
    const int hist_n = n_e4m3 * kFp8AmaxHistLen;
    for (int i = static_cast<int>(threadIdx.x); i < hist_n; i += static_cast<int>(blockDim.x)) {
        dst.amax_hist[i] = src.amax_hist[i];
    }
    for (int i = static_cast<int>(threadIdx.x); i < dst.total_slots;
         i += static_cast<int>(blockDim.x)) {
        dst.amax_cur[i] = 0U;
    }
    if (threadIdx.x == 0U) {
        *dst.hist_cursor = *src.hist_cursor;
        if (dst.freeze_flag != nullptr) {
            *dst.freeze_flag = freeze_dst ? 1U : 0U;
        }
    }
}

}  // namespace

void launch_copy_fp8_e4m3_scales(
    const Fp8DelayedScaleState& src,
    const Fp8DelayedScaleState& dst,
    bool freeze_dst,
    cudaStream_t stream
) {
    if (src.num_e4m3 <= 0 || dst.num_e4m3 < src.num_e4m3 || src.scale == nullptr ||
        dst.scale == nullptr) {
        return;
    }
    copy_fp8_e4m3_scales_kernel<<<1U, 128U, 0, stream>>>(src, dst, src.num_e4m3, freeze_dst);
}

}  // namespace kernels

}  // namespace hydra3
