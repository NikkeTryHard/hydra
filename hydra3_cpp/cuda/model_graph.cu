#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/model.hpp"

namespace hydra3 {

namespace {

void download_bf16_as_f32(
    const __nv_bfloat16* dev,
    std::size_t n,
    std::vector<float>& dst,
    cudaStream_t stream
) {
    std::vector<__nv_bfloat16> tmp(n);
    cuda_check(
        cudaMemcpyAsync(tmp.data(), dev, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream),
        "download_bf16_as_f32 memcpy"
    );
    cuda_check(cudaStreamSynchronize(stream), "download_bf16_as_f32 sync");
    dst.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        dst[i] = __bfloat162float(tmp[i]);
    }
}

void download_f32(const float* dev, std::size_t n, std::vector<float>& dst, cudaStream_t stream) {
    dst.resize(n);
    cuda_check(
        cudaMemcpyAsync(dst.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost, stream),
        "download_f32 memcpy"
    );
    cuda_check(cudaStreamSynchronize(stream), "download_f32 sync");
}

}  // namespace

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
    ids_.critic3_w = add_param("critic.net.3.weight", {1U, w});
    ids_.critic3_b = add_param("critic.net.3.bias", {1U});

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
                fh1, fo, sln, sh1, cln, ch1;
        };
        Offs o{};
        o.xa = p.reserve<T>(B * S * W);
        o.xb = p.reserve<T>(B * S * W);
        o.ln = p.reserve<T>(B * S * W);
        o.qkv = p.reserve<T>(B * S * 3U * W);
        o.ao = p.reserve<T>(B * S * W);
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
    }
}

// Policy inference runner.

void PolicyRunner::prepare_bf16(
    const ModelConfig& cfg,
    int batch,
    int cand_rows,
    cudaStream_t stream
) {
    const int enc_chunks = (batch >= 768 && (batch % 2) == 0) ? 2 : 1;
    const int bs_enc = (batch / enc_chunks) * kTokenCount;
    const int W = cfg.width;
    const int F = cfg.ff;
    const int tile_cols = (cfg.scorer == ScorerKind::Edit) ? (3 * W) : (2 * W);
    auto prep = [&](int m, int n, int k, GemmEpilogue ep) {
        if (m > 0 && n > 0 && k > 0) {
            cublas_.prepare(GemmKey{m, n, k, GemmDtype::BF16, false, true, ep, false}, stream);
        }
    };
    prep(bs_enc, W, kTokenWidth, GemmEpilogue::Bias);  // features
    prep(bs_enc, 3 * W, W, GemmEpilogue::Bias);  // qkv
    prep(bs_enc, W, W, GemmEpilogue::Default);  // attn_out (bias fused into add_ln_fwd)
    prep(bs_enc, F, W, GemmEpilogue::GeluBias);  // ff.0
    prep(bs_enc, W, F, GemmEpilogue::Default);  // ff.2 (bias fused into add_ln_fwd)
    prep(batch * kTileFaces, tile_cols, W, GemmEpilogue::Default);  // tile_all
    prep(batch * kSeatTokens, W, W, GemmEpilogue::Default);  // seat_proj
    prep(batch, W, 2 * W, GemmEpilogue::Bias);  // global_term
    prep(batch, W, 2 * W, GemmEpilogue::GeluBias);  // critic.1
    prep(cand_rows, W, W, GemmEpilogue::Bias);  // desc.proj.2, fuse.3
    prep(cand_rows, W, W, GemmEpilogue::Default);  // edit.2
    prep(cand_rows, W, 2 * W, GemmEpilogue::GeluBias);  // fuse.1
    prep(cand_rows, W, W, GemmEpilogue::GeluBias);  // score.1
}

void PolicyRunner::forward_ragged_bf16(
    const PolicyParams& params,
    PolicyForwardWorkspace& ws,
    const __nv_bfloat16* tokens_bf16,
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
    if (batch > ws.max_batch() || cand_rows > ws.max_cand_rows()) {
        throw std::invalid_argument("PolicyRunner::forward_ragged_bf16 exceeds workspace capacity");
    }
    const ModelConfig& cfg = params.config();
    const PolicyParamIds& ids = params.ids();
    const int BS = batch * kTokenCount;
    const int W = cfg.width;
    const int F = cfg.ff;
    const bool is_edit = (cfg.scorer == ScorerKind::Edit);

    // Tile large batches across the whole four-layer encoder, so x_a, ln_buf, qkv,
    // ff_h1, and x_b stay resident in the 48 MiB L2 cache, with no DRAM round trips
    // across the four blocks.
    const int enc_chunks = (debug == nullptr && batch >= 768 && (batch % 2) == 0) ? 2 : 1;
    const int b_ch = batch / enc_chunks;
    const int bs_ch = b_ch * kTokenCount;
    __nv_bfloat16* ff_h1_buf = (F <= 3 * W) ? ws.qkv : ws.ff_h1;

    for (int c = 0; c < enc_chunks; ++c) {
        const std::size_t tok_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(kTokenWidth);
        const std::size_t row_off = static_cast<std::size_t>(c) * static_cast<std::size_t>(bs_ch) *
            static_cast<std::size_t>(W);

        // 1. Token embedding, role bias, and norm_in.
        cublas_.linear_bf16(
            bs_ch,
            W,
            kTokenWidth,
            tokens_bf16 + tok_off,
            params.bf16(ids.features_w),
            params.bf16(ids.features_b),
            ws.x_b,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
        kernels::launch_add_role_ln_fwd_bf16(
            ws.x_b,
            params.role_table_bf16(),
            params.bf16(ids.norm_in_w),
            params.bf16(ids.norm_in_b),
            nullptr,
            ws.x_a,
            nullptr,
            nullptr,
            b_ch,
            kTokenCount,
            W,
            stream
        );
        if (debug != nullptr) {
            download_bf16_as_f32(
                ws.x_a,
                static_cast<std::size_t>(BS) * static_cast<std::size_t>(W),
                debug->x_in,
                stream
            );
            debug->block_out.resize(static_cast<std::size_t>(cfg.depth));
        }

        // 2. Encoder residual blocks: pre-norm attention and a pre-norm FFN with a
        //    fused residual add and LayerNorm.
        kernels::launch_ln_fwd_bf16(
            ws.x_a,
            params.bf16(ids.blocks[0].norm_attn_w),
            params.bf16(ids.blocks[0].norm_attn_b),
            ws.ln_buf,
            nullptr,
            nullptr,
            bs_ch,
            W,
            stream
        );
        for (int l = 0; l < cfg.depth; ++l) {
            const auto& b = ids.blocks[static_cast<std::size_t>(l)];
            cublas_.linear_bf16(
                bs_ch,
                3 * W,
                W,
                ws.ln_buf,
                params.bf16(b.qkv_w),
                params.bf16(b.qkv_b),
                ws.qkv,
                GemmEpilogue::Bias,
                nullptr,
                stream
            );
            kernels::launch_attn_fwd_qkv_bf16(
                ws.qkv,
                ws.attn_o,
                nullptr,
                b_ch,
                kTokenCount,
                cfg.heads,
                cfg.head_dim(),
                stream
            );
            cublas_.linear_bf16(
                bs_ch,
                W,
                W,
                ws.attn_o,
                params.bf16(b.attn_out_w),
                nullptr,
                ws.x_b,
                GemmEpilogue::Default,
                nullptr,
                stream
            );
            // x_a receives x_a plus attn_out and attn_out_b, and ln_buf receives
            // norm_ff(x_a).
            kernels::launch_add_ln_fwd_bf16(
                ws.x_a,
                ws.x_b,
                ws.x_a,
                params.bf16(b.norm_ff_w),
                params.bf16(b.norm_ff_b),
                ws.ln_buf,
                nullptr,
                nullptr,
                bs_ch,
                W,
                stream,
                params.bf16(b.attn_out_b)
            );
            cublas_.linear_bf16(
                bs_ch,
                F,
                W,
                ws.ln_buf,
                params.bf16(b.ff0_w),
                params.bf16(b.ff0_b),
                ff_h1_buf,
                GemmEpilogue::GeluBias,
                nullptr,
                stream
            );
            cublas_.linear_bf16(
                bs_ch,
                W,
                F,
                ff_h1_buf,
                params.bf16(b.ff2_w),
                nullptr,
                ws.x_b,
                GemmEpilogue::Default,
                nullptr,
                stream
            );
            if (l + 1 < cfg.depth) {
                const auto& nb = ids.blocks[static_cast<std::size_t>(l + 1)];
                kernels::launch_add_ln_fwd_bf16(
                    ws.x_a,
                    ws.x_b,
                    ws.x_a,
                    params.bf16(nb.norm_attn_w),
                    params.bf16(nb.norm_attn_b),
                    ws.ln_buf,
                    nullptr,
                    nullptr,
                    bs_ch,
                    W,
                    stream,
                    params.bf16(b.ff2_b)
                );
            } else {
                kernels::launch_add_ln_fwd_bf16(
                    ws.x_a,
                    ws.x_b,
                    ws.x_a,
                    params.bf16(ids.norm_out_w),
                    params.bf16(ids.norm_out_b),
                    ws.encoded + row_off,
                    nullptr,
                    nullptr,
                    bs_ch,
                    W,
                    stream,
                    params.bf16(b.ff2_b)
                );
            }
            if (debug != nullptr) {
                download_bf16_as_f32(
                    ws.x_a,
                    static_cast<std::size_t>(BS) * static_cast<std::size_t>(W),
                    debug->block_out[static_cast<std::size_t>(l)],
                    stream
                );
            }
        }
    }
    if (debug != nullptr) {
        download_bf16_as_f32(
            ws.encoded,
            static_cast<std::size_t>(BS) * static_cast<std::size_t>(W),
            debug->encoded,
            stream
        );
    }

    // 3. Critic head. It only runs when the caller asks for values.
    if (out_values_f32 != nullptr) {
        kernels::launch_gather_pair_ln_fwd_bf16(
            ws.encoded,
            params.bf16(ids.critic_ln_w),
            params.bf16(ids.critic_ln_b),
            ws.critic_ln,
            nullptr,
            nullptr,
            batch,
            kTokenCount,
            kMatchToken,
            kSelfSeatToken,
            W,
            stream
        );
        cublas_.linear_bf16(
            batch,
            W,
            2 * W,
            ws.critic_ln,
            params.bf16(ids.critic1_w),
            params.bf16(ids.critic1_b),
            ws.critic_h1,
            GemmEpilogue::GeluBias,
            nullptr,
            stream
        );
        kernels::launch_dot1_bias_bf16(
            ws.critic_h1,
            params.bf16(ids.critic3_w),
            params.bf16(ids.critic3_b),
            out_values_f32,
            batch,
            W,
            stream
        );
    }

    if (cand_rows <= 0 || out_logits_f32 == nullptr) {
        return;
    }

    // 4. Factored descriptor and sparse private edit scorer.
    kernels::launch_extract_tiles_and_seats_bf16(
        ws.encoded,
        ws.tiles_in,
        ws.seats_in,
        batch,
        W,
        stream
    );
    kernels::launch_gather_pair_bf16(
        ws.encoded,
        ws.global_in,
        batch,
        kTokenCount,
        kMatchToken,
        kSelfSeatToken,
        W,
        stream
    );

    const auto& pk = params.packed_bf16();
    const int tile_cols = is_edit ? (3 * W) : (2 * W);
    cublas_.linear_bf16(
        batch * kTileFaces,
        tile_cols,
        W,
        ws.tiles_in,
        pk.w_tile_all,
        nullptr,
        ws.tile_all,
        GemmEpilogue::Default,
        nullptr,
        stream
    );
    cublas_.linear_bf16(
        batch * kSeatTokens,
        W,
        W,
        ws.seats_in,
        pk.w_seat,
        nullptr,
        ws.seat_proj,
        GemmEpilogue::Default,
        nullptr,
        stream
    );
    cublas_.linear_bf16(
        batch,
        W,
        2 * W,
        ws.global_in,
        pk.w_global,
        params.bf16(ids.desc_p0_b),
        ws.global_term,
        GemmEpilogue::Bias,
        nullptr,
        stream
    );

    kernels::launch_fused_desc_edit_fwd_bf16(
        desc_i8,
        offsets,
        legal_count,
        tokens_bf16,
        pk.kind_table,
        ws.seat_proj,
        pk.null_seat_proj,
        ws.tile_all,
        pk.null_prim,
        ws.global_term,
        pk.w_scal_t,
        pk.w_count,
        pk.w_red,
        is_edit ? params.bf16(ids.edit0_b) : nullptr,
        nullptr,
        ws.desc_hid,
        ws.delta_hid,
        is_edit,
        batch,
        W,
        stream
    );

    cublas_.linear_bf16(
        cand_rows,
        W,
        W,
        ws.desc_hid,
        params.bf16(ids.desc_p2_w),
        params.bf16(ids.desc_p2_b),
        ws.pub_out,
        GemmEpilogue::Bias,
        nullptr,
        stream
    );
    if (debug != nullptr) {
        download_bf16_as_f32(
            ws.pub_out,
            static_cast<std::size_t>(cand_rows) * static_cast<std::size_t>(W),
            debug->public_out,
            stream
        );
    }

    const __nv_bfloat16* rep = ws.pub_out;
    if (is_edit) {
        cublas_.linear_bf16(
            cand_rows,
            W,
            W,
            ws.delta_hid,
            params.bf16(ids.edit2_w),
            nullptr,
            ws.priv_out,
            GemmEpilogue::Default,
            nullptr,
            stream
        );
        kernels::launch_cat2_ln_fwd_bf16(
            ws.priv_out,
            ws.pub_out,
            params.bf16(ids.fuse_ln_w),
            params.bf16(ids.fuse_ln_b),
            ws.fuse_ln,
            nullptr,
            nullptr,
            cand_rows,
            W,
            stream
        );
        cublas_.linear_bf16(
            cand_rows,
            W,
            2 * W,
            ws.fuse_ln,
            params.bf16(ids.fuse1_w),
            params.bf16(ids.fuse1_b),
            ws.fuse_h1,
            GemmEpilogue::GeluBias,
            nullptr,
            stream
        );
        cublas_.linear_bf16(
            cand_rows,
            W,
            W,
            ws.fuse_h1,
            params.bf16(ids.fuse3_w),
            params.bf16(ids.fuse3_b),
            ws.fuse_out,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
        rep = ws.fuse_out;
        if (debug != nullptr) {
            download_bf16_as_f32(
                ws.priv_out,
                static_cast<std::size_t>(cand_rows) * static_cast<std::size_t>(W),
                debug->private_out,
                stream
            );
            download_bf16_as_f32(
                ws.fuse_out,
                static_cast<std::size_t>(cand_rows) * static_cast<std::size_t>(W),
                debug->fused_out,
                stream
            );
        }
    }

    // 5. Score head, producing FP32 ragged logits.
    kernels::launch_ln_fwd_bf16(
        rep,
        params.bf16(ids.score_ln_w),
        params.bf16(ids.score_ln_b),
        ws.score_ln,
        nullptr,
        nullptr,
        cand_rows,
        W,
        stream
    );
    cublas_.linear_bf16(
        cand_rows,
        W,
        W,
        ws.score_ln,
        params.bf16(ids.score1_w),
        params.bf16(ids.score1_b),
        ws.score_h1,
        GemmEpilogue::GeluBias,
        nullptr,
        stream
    );
    kernels::launch_dot1_bias_bf16(
        ws.score_h1,
        params.bf16(ids.score3_w),
        params.bf16(ids.score3_b),
        out_logits_f32,
        cand_rows,
        W,
        stream
    );
}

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

    cublas_.linear_fp32(
        BS,
        W,
        kTokenWidth,
        tokens_fp32,
        params.fp32(ids.features_w),
        params.fp32(ids.features_b),
        ws.fx_b,
        GemmEpilogue::Bias,
        nullptr,
        stream
    );
    kernels::launch_add_role_ln_fwd_fp32(
        ws.fx_b,
        params.role_table_fp32(),
        params.fp32(ids.norm_in_w),
        params.fp32(ids.norm_in_b),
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
        download_f32(
            ws.fx_a,
            static_cast<std::size_t>(BS) * static_cast<std::size_t>(W),
            debug->x_in,
            stream
        );
        debug->block_out.resize(static_cast<std::size_t>(cfg.depth));
    }

    kernels::launch_ln_fwd_fp32(
        ws.fx_a,
        params.fp32(ids.blocks[0].norm_attn_w),
        params.fp32(ids.blocks[0].norm_attn_b),
        ws.fln_buf,
        nullptr,
        nullptr,
        BS,
        W,
        stream
    );
    for (int l = 0; l < cfg.depth; ++l) {
        const auto& b = ids.blocks[static_cast<std::size_t>(l)];
        cublas_.linear_fp32(
            BS,
            3 * W,
            W,
            ws.fln_buf,
            params.fp32(b.qkv_w),
            params.fp32(b.qkv_b),
            ws.fqkv,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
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
        cublas_.linear_fp32(
            BS,
            W,
            W,
            ws.fattn_o,
            params.fp32(b.attn_out_w),
            params.fp32(b.attn_out_b),
            ws.fx_b,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
        kernels::launch_add_ln_fwd_fp32(
            ws.fx_a,
            ws.fx_b,
            ws.fx_a,
            params.fp32(b.norm_ff_w),
            params.fp32(b.norm_ff_b),
            ws.fln_buf,
            nullptr,
            nullptr,
            BS,
            W,
            stream
        );
        cublas_.linear_fp32(
            BS,
            F,
            W,
            ws.fln_buf,
            params.fp32(b.ff0_w),
            params.fp32(b.ff0_b),
            ws.fff_h1,
            GemmEpilogue::GeluBias,
            nullptr,
            stream
        );
        cublas_.linear_fp32(
            BS,
            W,
            F,
            ws.fff_h1,
            params.fp32(b.ff2_w),
            params.fp32(b.ff2_b),
            ws.fx_b,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
        if (l + 1 < cfg.depth) {
            const auto& nb = ids.blocks[static_cast<std::size_t>(l + 1)];
            kernels::launch_add_ln_fwd_fp32(
                ws.fx_a,
                ws.fx_b,
                ws.fx_a,
                params.fp32(nb.norm_attn_w),
                params.fp32(nb.norm_attn_b),
                ws.fln_buf,
                nullptr,
                nullptr,
                BS,
                W,
                stream
            );
        } else {
            kernels::launch_add_ln_fwd_fp32(
                ws.fx_a,
                ws.fx_b,
                ws.fx_a,
                params.fp32(ids.norm_out_w),
                params.fp32(ids.norm_out_b),
                ws.fencoded,
                nullptr,
                nullptr,
                BS,
                W,
                stream
            );
        }
        if (debug != nullptr) {
            download_f32(
                ws.fx_a,
                static_cast<std::size_t>(BS) * static_cast<std::size_t>(W),
                debug->block_out[static_cast<std::size_t>(l)],
                stream
            );
        }
    }
    if (debug != nullptr) {
        download_f32(
            ws.fencoded,
            static_cast<std::size_t>(BS) * static_cast<std::size_t>(W),
            debug->encoded,
            stream
        );
    }

    if (out_values_f32 != nullptr) {
        kernels::launch_gather_pair_ln_fwd_fp32(
            ws.fencoded,
            params.fp32(ids.critic_ln_w),
            params.fp32(ids.critic_ln_b),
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
        cublas_.linear_fp32(
            batch,
            W,
            2 * W,
            ws.fcritic_ln,
            params.fp32(ids.critic1_w),
            params.fp32(ids.critic1_b),
            ws.fcritic_h1,
            GemmEpilogue::GeluBias,
            nullptr,
            stream
        );
        kernels::launch_dot1_bias_fp32(
            ws.fcritic_h1,
            params.fp32(ids.critic3_w),
            params.fp32(ids.critic3_b),
            out_values_f32,
            batch,
            W,
            stream
        );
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
    cublas_.linear_fp32(
        batch * kTileFaces,
        tile_cols,
        W,
        ws.ftiles_in,
        pk.w_tile_all,
        nullptr,
        ws.ftile_all,
        GemmEpilogue::Default,
        nullptr,
        stream
    );
    cublas_.linear_fp32(
        batch * kSeatTokens,
        W,
        W,
        ws.fseats_in,
        pk.w_seat,
        nullptr,
        ws.fseat_proj,
        GemmEpilogue::Default,
        nullptr,
        stream
    );
    cublas_.linear_fp32(
        batch,
        W,
        2 * W,
        ws.fglobal_in,
        pk.w_global,
        params.fp32(ids.desc_p0_b),
        ws.fglobal_term,
        GemmEpilogue::Bias,
        nullptr,
        stream
    );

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
        is_edit ? params.fp32(ids.edit0_b) : nullptr,
        nullptr,
        ws.fdesc_hid,
        ws.fdelta_hid,
        is_edit,
        batch,
        W,
        stream
    );

    cublas_.linear_fp32(
        cand_rows,
        W,
        W,
        ws.fdesc_hid,
        params.fp32(ids.desc_p2_w),
        params.fp32(ids.desc_p2_b),
        ws.fpub_out,
        GemmEpilogue::Bias,
        nullptr,
        stream
    );
    if (debug != nullptr) {
        download_f32(
            ws.fpub_out,
            static_cast<std::size_t>(cand_rows) * static_cast<std::size_t>(W),
            debug->public_out,
            stream
        );
    }

    const float* rep = ws.fpub_out;
    if (is_edit) {
        cublas_.linear_fp32(
            cand_rows,
            W,
            W,
            ws.fdelta_hid,
            params.fp32(ids.edit2_w),
            nullptr,
            ws.fpriv_out,
            GemmEpilogue::Default,
            nullptr,
            stream
        );
        kernels::launch_cat2_ln_fwd_fp32(
            ws.fpriv_out,
            ws.fpub_out,
            params.fp32(ids.fuse_ln_w),
            params.fp32(ids.fuse_ln_b),
            ws.ffuse_ln,
            nullptr,
            nullptr,
            cand_rows,
            W,
            stream
        );
        cublas_.linear_fp32(
            cand_rows,
            W,
            2 * W,
            ws.ffuse_ln,
            params.fp32(ids.fuse1_w),
            params.fp32(ids.fuse1_b),
            ws.ffuse_h1,
            GemmEpilogue::GeluBias,
            nullptr,
            stream
        );
        cublas_.linear_fp32(
            cand_rows,
            W,
            W,
            ws.ffuse_h1,
            params.fp32(ids.fuse3_w),
            params.fp32(ids.fuse3_b),
            ws.ffuse_out,
            GemmEpilogue::Bias,
            nullptr,
            stream
        );
        rep = ws.ffuse_out;
        if (debug != nullptr) {
            download_f32(
                ws.fpriv_out,
                static_cast<std::size_t>(cand_rows) * static_cast<std::size_t>(W),
                debug->private_out,
                stream
            );
            download_f32(
                ws.ffuse_out,
                static_cast<std::size_t>(cand_rows) * static_cast<std::size_t>(W),
                debug->fused_out,
                stream
            );
        }
    }

    kernels::launch_ln_fwd_fp32(
        rep,
        params.fp32(ids.score_ln_w),
        params.fp32(ids.score_ln_b),
        ws.fscore_ln,
        nullptr,
        nullptr,
        cand_rows,
        W,
        stream
    );
    cublas_.linear_fp32(
        cand_rows,
        W,
        W,
        ws.fscore_ln,
        params.fp32(ids.score1_w),
        params.fp32(ids.score1_b),
        ws.fscore_h1,
        GemmEpilogue::GeluBias,
        nullptr,
        stream
    );
    kernels::launch_dot1_bias_fp32(
        ws.fscore_h1,
        params.fp32(ids.score3_w),
        params.fp32(ids.score3_b),
        out_logits_f32,
        cand_rows,
        W,
        stream
    );
}

// Rollout collector built on CUDA Graphs.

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
    tier_games_[0] = games_;
    tier_games_[1] = games_;
    tier_games_[2] = std::max((games_ * 7) / 8, 1);
    tier_games_[3] = std::max((games_ * 3) / 4, 1);
    tier_games_[4] = std::max(games_ / 2, 1);
    tier_games_[5] = std::max(games_ / 4, 1);
    tier_games_[6] = std::max(games_ / 8, 1);
    tier_games_[7] = std::max(games_ / 16, 1);
    // Tier 0 covers synchronized turn-0 opening discards (up to 14/game).
    // Once the lanes desynchronize after turn 32, the mean is about 7.8 to 8.5
    // actions per game. At 512 lanes or more, 10.5 actions per game (10,752 at
    // G = 1024, rounded up to a multiple of 256) is more than 11 standard
    // deviations above the mean.
    tier_acts_[0] = tier_games_[0] * max_turn_acts_per_game_;
    for (int t = 1; t < kGraphTiers; ++t) {
        const int tg = tier_games_[t];
        int ta = tg * max_turn_acts_per_game_;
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
    const std::size_t o_cur = p.reserve<std::uint32_t>(4U);  // dec, act, active, step_counter
    const std::size_t o_seed = p.reserve<std::uint64_t>(1U);
    const std::size_t o_log = p.reserve<float>(N);
    const std::size_t o_val = p.reserve<float>(G);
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
    turn_arch_.d_turn_active = cursors + 2;
    d_step_counter_ = cursors + 3;
    d_rng_seed_ = stage_arena_.at<std::uint64_t>(o_seed);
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
    const kernels::EpisodeAppendViews* archive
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

    const void* arch_ptr =
        (archive != nullptr) ? static_cast<const void*>(archive->tokens) : nullptr;
    if (graph_exec_[0] == nullptr || cap_batch_ != &batch || cap_params_ != params.bf16_base() ||
        cap_archive_ != arch_ptr || cap_greedy_ != greedy) {
        destroy_graph();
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
                (archive != nullptr) ? turn_values_ : nullptr,
                tier_arch.desc_i8,
                tier_arch.offsets,
                tier_arch.legal_count,
                tier_arch.turn_dec_map,
                views.ext_actions,
                (archive != nullptr) ? turn_chosen_ : nullptr,
                (archive != nullptr) ? turn_old_logp_ : nullptr,
                (archive != nullptr) ? turn_old_value_ : nullptr,
                d_rng_seed_,
                d_step_counter_,
                greedy,
                games_,
                stream
            );
            if (archive != nullptr) {
                kernels::launch_append_turn_to_archive(turn_src_, *archive, tg, ta, stream);
            }
            batch.step_cohort_async(views.ext_actions, stream);

            cuda_check(cudaStreamEndCapture(stream, &graph), "rollout end capture");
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
    }

    cuda_check(
        cudaMemcpyAsync(d_rng_seed_, &rng_seed, sizeof(rng_seed), cudaMemcpyHostToDevice, stream),
        "upload rollout rng seed"
    );
    cuda_check(
        cudaMemsetAsync(d_step_counter_, 0, sizeof(std::uint32_t), stream),
        "zero rollout step counter"
    );
    cuda_check(cudaStreamSynchronize(stream), "pre-rollout sync");

    const auto t0 = std::chrono::steady_clock::now();
    std::uint32_t h_active = static_cast<std::uint32_t>(games_);
    int turns = 0;
    constexpr int kChunk = 32;
    constexpr int kMaxTurns = 4096;

    while (h_active > 0U && turns < kMaxTurns) {
        // Active count is strictly non-increasing in kCohort mode, so shrinking tiers is exact.
        int tier = (turns == 0) ? 0 : 1;
        for (int t = kGraphTiers - 1; t >= 2; --t) {
            if (static_cast<int>(h_active) <= tier_games_[t]) {
                tier = t;
                break;
            }
        }
        const int chunk = (tier >= 5 || turns >= 768) ? 16 : kChunk;
        for (int r = 0; r < chunk; ++r) {
            cuda_check(cudaGraphLaunch(graph_exec_[tier], stream), "rollout graph launch");
        }
        turns += chunk;
        cuda_check(
            cudaMemcpyAsync(
                &h_active,
                turn_arch_.d_turn_active,
                sizeof(h_active),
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
        std::uint32_t h_dec = 0U;
        std::uint32_t h_act = 0U;
        cuda_check(
            cudaMemcpy(&h_dec, archive->d_dec_cursor, sizeof(h_dec), cudaMemcpyDeviceToHost),
            "read ep dec"
        );
        cuda_check(
            cudaMemcpy(&h_act, archive->d_act_cursor, sizeof(h_act), cudaMemcpyDeviceToHost),
            "read ep act"
        );
        stats.total_decisions = h_dec;
        stats.total_candidates = h_act;
    }
    return stats;
}

}  // namespace hydra3
