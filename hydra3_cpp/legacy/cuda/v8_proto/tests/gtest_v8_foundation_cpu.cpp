#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "../../../../cuda/detail/v8_ptx_guards.cuh"
#include "../../detail/token_pack.cuh"
#include "hydra3/config.hpp"
#include "hydra3/cublas_ctx.hpp"
#include "hydra3/kernels/fp8.cuh"
#include "hydra3/kernels/v8_arch_dispatch.cuh"
#include "hydra3/kernels/v8_attn.cuh"
#include "hydra3/kernels/v8_belief_cd1.cuh"
#include "hydra3/kernels/v8_ffn_moe.cuh"
#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/kernels/v8_search_mbgfn.cuh"

namespace {

std::uint16_t encode_f32_to_bf16(float value) noexcept {
    return hydra3::kernels::detail::token_pack_impl::f32_to_bf16_rn_host(value);
}

std::uint16_t encode_small_int_bf16(std::uint32_t value) noexcept {
    return hydra3::kernels::detail::token_pack_impl::kSmallIntBf16Lut[value & 15U];
}

std::uint16_t encode_hist_bf16(std::uint32_t k) noexcept {
    return hydra3::kernels::detail::token_pack_impl::h8_host(k);
}

TEST(V8FoundationCpu, CublasFastAccumDisabledAndFp8BatchCap) {
    static_assert(!hydra3::CublasLtContext::kFp8FastAccum);
    static_assert(!hydra3::CublasLtContext::fp8_fast_accum_enabled());
    static_assert(hydra3::kernels::Fp8WeightBatch::kMaxMats == 256);

    EXPECT_FALSE(hydra3::CublasLtContext::fp8_fast_accum_enabled());
    EXPECT_EQ(hydra3::kernels::Fp8WeightBatch::kMaxMats, 256);

    const hydra3::kernels::Fp8WeightBatch batch{};
    EXPECT_EQ(batch.count, 0);
}

TEST(V8FoundationCpu, ModelConfigExactParameterCountsAndValidation) {
    // Legacy v7 default remains bit-identical.
    const hydra3::ModelConfig v7_default{};
    EXPECT_FALSE(v7_default.is_v8_architecture());
    EXPECT_NO_THROW(v7_default.validate());
    EXPECT_EQ(v7_default.effective_kv_heads(), 4);
    EXPECT_EQ(v7_default.head_dim(), 32);
    EXPECT_EQ(v7_default.parameter_count(), 923650U);

    // Dense-93M standalone (no H9, no G3 prefix-exit).
    const hydra3::ModelConfig dense_standalone = hydra3::ModelConfig::v8_dense_93m(false, false);
    EXPECT_TRUE(dense_standalone.is_v8_architecture());
    EXPECT_NO_THROW(dense_standalone.validate());
    EXPECT_EQ(dense_standalone.effective_kv_heads(), 12);
    EXPECT_EQ(dense_standalone.head_dim(), 64);
    EXPECT_EQ(dense_standalone.parameter_count(false), 92055853U);
    EXPECT_EQ(dense_standalone.parameter_count(true), 93026896U);

    // Dense-93M Tier-1 Core (+G3 prefix exit at L4, no H9).
    const hydra3::ModelConfig dense_core = hydra3::ModelConfig::v8_dense_93m(false, true);
    EXPECT_NO_THROW(dense_core.validate());
    EXPECT_EQ(dense_core.prefix_exit_layer, 4);
    EXPECT_FALSE(dense_core.enable_h9_draft);
    EXPECT_EQ(dense_core.parameter_count(false), 92664109U);
    EXPECT_EQ(dense_core.parameter_count(true), 93635152U);

    // Dense-93M Superset (+gated H9 + G3 prefix exit).
    const hydra3::ModelConfig dense_superset = hydra3::ModelConfig::v8_dense_93m(true, true);
    EXPECT_NO_THROW(dense_superset.validate());
    EXPECT_EQ(dense_superset.parameter_count(false), 93357485U);
    EXPECT_EQ(dense_superset.parameter_count(true), 94328528U);

    // Leaf-38M exact parameter count.
    const hydra3::ModelConfig leaf = hydra3::ModelConfig::v8_leaf_38m();
    EXPECT_TRUE(leaf.is_v8_architecture());
    EXPECT_NO_THROW(leaf.validate());
    EXPECT_EQ(leaf.depth, 4);
    EXPECT_EQ(leaf.parameter_count(false), 37701325U);

    // Det-PhaseMoE-122M standalone / core / superset.
    const hydra3::ModelConfig moe_standalone =
        hydra3::ModelConfig::v8_det_phasemoe_122m(false, false);
    const hydra3::ModelConfig moe_core = hydra3::ModelConfig::v8_det_phasemoe_122m(false, true);
    const hydra3::ModelConfig moe_superset = hydra3::ModelConfig::v8_det_phasemoe_122m(true, true);
    EXPECT_NO_THROW(moe_standalone.validate());
    EXPECT_NO_THROW(moe_core.validate());
    EXPECT_NO_THROW(moe_superset.validate());
    EXPECT_EQ(moe_standalone.parameter_count(false), 120367405U);
    EXPECT_EQ(moe_core.parameter_count(false), 120975661U);
    EXPECT_EQ(moe_superset.parameter_count(false), 121669037U);

    // Invalid v8 configurations must be rejected.
    hydra3::ModelConfig bad_diff = dense_core;
    bad_diff.heads = 12;
    EXPECT_THROW(bad_diff.validate(), std::invalid_argument);

    hydra3::ModelConfig bad_kv = dense_core;
    bad_kv.kv_heads = 7;
    EXPECT_THROW(bad_kv.validate(), std::invalid_argument);

    hydra3::ModelConfig bad_moe = moe_core;
    bad_moe.moe_experts = -1;
    EXPECT_THROW(bad_moe.validate(), std::invalid_argument);
}

TEST(V8FoundationCpu, TokenPackV81104BytesLosslessRoundTrip) {
    namespace tp = hydra3::kernels::detail;
    static_assert(hydra3::kPackedTokenBytesV7 == 816U);
    static_assert(hydra3::kPackedTokenBytesV8 == 1104U);
    static_assert(hydra3::kPackedTokenUint4sV8 == 69U);
    static_assert(tp::kPackedTokenBytes == 816U);
    static_assert(tp::kPackedTokenBytesV8 == 1104U);
    static_assert(tp::kPackedTokenUint4sV8 == 69U);
    static_assert(tp::kPackedSeatExtV8Offset == 816U);
    static_assert(tp::kPackedMatchExtV8Offset == 1040U);

    constexpr std::size_t kCols = tp::kUnpackedTokenCols;
    std::array<std::uint16_t, tp::kUnpackedTokenElems> src{};

    // Populate all 34 tile rows (0..33) with valid headers + 4 copy records.
    for (std::size_t row = 0U; row < 34U; ++row) {
        std::uint16_t* r = src.data() + row * kCols;
        r[0] = encode_small_int_bf16(static_cast<std::uint32_t>(row % 5U));
        r[1] = encode_small_int_bf16(static_cast<std::uint32_t>(row & 1U));
        r[2] = encode_small_int_bf16(static_cast<std::uint32_t>((row >> 1U) & 1U));
        r[3] = encode_small_int_bf16(static_cast<std::uint32_t>((row >> 2U) & 1U));
        r[4] = encode_small_int_bf16(static_cast<std::uint32_t>((row + 2U) % 5U));
        for (std::size_t b = 5U; b <= 10U; ++b) {
            r[b] = encode_small_int_bf16(static_cast<std::uint32_t>((row + b) & 1U));
        }
        r[47] = encode_small_int_bf16(static_cast<std::uint32_t>((row % 3U) == 0U ? 1U : 0U));
        for (std::size_t c = 0U; c < 4U; ++c) {
            std::uint16_t* rec = r + 11U + c * 9U;
            const auto seed = static_cast<std::uint32_t>(row * 4U + c);
            rec[0] = encode_small_int_bf16(seed & 1U);
            rec[1] = encode_small_int_bf16(seed % 7U);
            rec[2] = encode_small_int_bf16((seed + 1U) % 7U);
            rec[3] = encode_small_int_bf16((seed + 2U) % 7U);
            rec[4] = encode_hist_bf16((seed * 13U) % 202U);
            rec[5] = encode_hist_bf16((seed * 29U + 7U) % 202U);
            rec[6] = encode_small_int_bf16((seed >> 1U) & 1U);
            rec[7] = encode_small_int_bf16((seed >> 2U) & 1U);
            rec[8] = encode_small_int_bf16(seed % 15U);
        }
    }

    // Populate Seat rows 34..37 across ALL 48 columns (explicitly testing cols 21..47).
    for (std::size_t s = 0U; s < 4U; ++s) {
        std::uint16_t* row = src.data() + (34U + s) * kCols;
        for (std::size_t col = 0U; col < kCols; ++col) {
            const float val = static_cast<float>(static_cast<int>(s * 50U + col) - 90) * 0.125f;
            row[col] = encode_f32_to_bf16(val);
        }
    }

    // Populate Match row 38 across ALL 48 columns (cols 16..27 rule12, 28..35 phase,
    // 36 B2_pub, 37..41 ext5 M-League flags, 42..47 spare).
    std::uint16_t* match_row = src.data() + 38U * kCols;
    for (std::size_t col = 0U; col < kCols; ++col) {
        const float val = static_cast<float>(col + 1U) * 0.0625f;
        match_row[col] = encode_f32_to_bf16(val);
    }
    match_row[36] = encode_f32_to_bf16(1.0f);  // B2_pub public observer bit

    std::array<std::uint8_t, tp::kPackedTokenBytesV8> packed{};
    packed.fill(0xA5U);
    tp::pack_token_block_bf16_to_1104b_host(src.data(), packed.data());

    // Alignment padding u16 at index 27 of each Seat extension must be zero.
    for (std::size_t s = 0U; s < 4U; ++s) {
        std::uint16_t pad = 0xFFFFU;
        const std::size_t off =
            tp::kPackedSeatExtV8Offset + (s * tp::kPackedSeatExtV8StrideU16 + 27U) * 2U;
        std::memcpy(&pad, packed.data() + off, sizeof(pad));
        EXPECT_EQ(pad, 0U) << "seat=" << s;
    }

    std::array<std::uint16_t, tp::kUnpackedTokenElems> dst{};
    dst.fill(0xBEEFU);
    tp::unpack_token_block_1104b_to_bf16_host(packed.data(), dst.data());

    for (std::size_t row = 0U; row < 39U; ++row) {
        for (std::size_t col = 0U; col < kCols; ++col) {
            const std::size_t idx = row * kCols + col;
            EXPECT_EQ(dst[idx], src[idx]) << "row=" << row << " col=" << col;
        }
    }

    // All-zero block round-trips to all-zero packed bytes and all-zero unpacked block.
    const std::array<std::uint16_t, tp::kUnpackedTokenElems> zeros{};
    tp::pack_token_block_bf16_to_1104b_host(zeros.data(), packed.data());
    for (std::size_t i = 0U; i < packed.size(); ++i) {
        EXPECT_EQ(packed[i], 0U) << "byte=" << i;
    }
    tp::unpack_token_block_1104b_to_bf16_host(packed.data(), dst.data());
    EXPECT_EQ(dst, zeros);
}

TEST(V8FoundationCpu, ArchDispatchCapsUe8m0ClampAndAlignment) {
    namespace v8 = hydra3::kernels::v8;

    // On pure host compilation, all device arch feature macros must evaluate to 0.
    EXPECT_EQ(HYDRA3_V8_SM90A, 0);
    EXPECT_EQ(HYDRA3_V8_SM120A, 0);
    EXPECT_EQ(HYDRA3_V8_HAS_PDL, 0);
    EXPECT_EQ(HYDRA3_V8_HAS_TMA_CTA, 0);

    // ACES H100 PCIe (cc 9.0, 114 SMs, 50 MB L2).
    const v8::V8DeviceCaps aces =
        v8::make_v8_device_caps(9, 0, 114, 50 * 1024 * 1024, v8::kV8Sm90aOptInSmemBytes);
    EXPECT_EQ(aces.arch, v8::V8Arch::Sm90a);
    EXPECT_EQ(aces.default_b_micro, 64);
    EXPECT_TRUE(aces.supports_cluster_2x1);
    EXPECT_TRUE(aces.supports_pdl);

    // RTX 5070 (cc 12.0, 48 SMs, 48 MB L2).
    const v8::V8DeviceCaps rtx5070 =
        v8::make_v8_device_caps(12, 0, 48, 48 * 1024 * 1024, v8::kV8Sm120aMaxCtaSmemBytes);
    EXPECT_EQ(rtx5070.arch, v8::V8Arch::Sm120a);
    EXPECT_EQ(rtx5070.default_b_micro, 64);
    EXPECT_FALSE(rtx5070.supports_cluster_2x1);
    EXPECT_TRUE(rtx5070.supports_pdl);

    // RTX PRO 6000 Blackwell (cc 12.0, 188 SMs, 128 MB L2).
    const v8::V8DeviceCaps pro6000 =
        v8::make_v8_device_caps(12, 0, 188, 128 * 1024 * 1024, v8::kV8Sm120aMaxCtaSmemBytes);
    EXPECT_EQ(pro6000.arch, v8::V8Arch::Sm120a);
    EXPECT_EQ(pro6000.default_b_micro, 128);
    EXPECT_FALSE(pro6000.supports_cluster_2x1);
    EXPECT_TRUE(pro6000.supports_pdl);

    // A100 fallback (cc 8.0).
    const v8::V8DeviceCaps a100 = v8::make_v8_device_caps(8, 0, 108, 40 * 1024 * 1024, 166912);
    EXPECT_EQ(a100.arch, v8::V8Arch::Fallback);
    EXPECT_FALSE(a100.supports_cluster_2x1);
    EXPECT_FALSE(a100.supports_pdl);

    // Alignment helpers for B_micro=64 (M=2496), B_micro=32 (M=1248), and MoE buckets.
    EXPECT_EQ(v8::ceil_align_int(2496, 128), 2560);
    EXPECT_EQ(v8::ceil_align_int(1248, 128), 1280);
    EXPECT_EQ(v8::ceil_align_int(2496, 64), 2496);
    EXPECT_EQ(v8::ceil_align_int(663, 128), 768);
    EXPECT_EQ(v8::ceil_align_int(0, 128), 0);

    // Strict UE8M0 [1, 253] clamp guarantees normal IEEE FP32 scale & inv_scale.
    static_assert(v8::kV8Ue8m0Min == 1U);
    static_assert(v8::kV8Ue8m0Max == 253U);
    static_assert(v8::kV8Ue8m0One == 127U);
    for (std::uint32_t e = v8::kV8Ue8m0Min; e <= v8::kV8Ue8m0Max; ++e) {
        const auto scale = std::bit_cast<float>(e << 23U);
        const auto inv_scale = std::bit_cast<float>((254U - e) << 23U);
        EXPECT_TRUE(std::isnormal(scale)) << "e=" << e;
        EXPECT_TRUE(std::isnormal(inv_scale)) << "e=" << e;
        EXPECT_FLOAT_EQ(scale * inv_scale, 1.0f) << "e=" << e;
    }
}

TEST(V8FoundationCpu, V8HeaderPodStructsEnumsAndDefaults) {
    namespace v8 = hydra3::kernels::v8;

    // Slice 1: v8_attn.cuh.
    static_assert(v8::kV8SeqLen == 39 && v8::kV8SeqPad == 48 && v8::kV8HeadDim == 64);
    static_assert(v8::kV8KvHeads == 12 && v8::kV8QHeads == 24 && v8::kV8GraphEdgeTypes == 16);
    const v8::SmolgenBiasFwdViews smol_fwd{};
    const v8::QkClipViews qk_clip{};
    EXPECT_EQ(smol_fwd.gen_out, nullptr);
    EXPECT_TRUE(qk_clip.qk_norm_enabled);
    EXPECT_EQ(qk_clip.kv_heads, 12);

    // Slice 2: v8_ffn_moe.cuh.
    static_assert(sizeof(v8::V8Fp8ElemType) == 1U);
    static_assert(sizeof(v8::V8Fp8ScaleGranularity) == 1U);
    const v8::Fp8GemmConfig gemm{};
    const v8::QuantDualConfig qdual{};
    const v8::DetPhaseMoEConfig moe{};
    EXPECT_FALSE(gemm.is_dx);
    EXPECT_EQ(gemm.split_k, 1);
    EXPECT_FALSE(qdual.transpose_col_out);
    EXPECT_EQ(moe.num_experts, 4);
    EXPECT_EQ(moe.shared_ff, 1024);
    EXPECT_EQ(moe.expert_ff, 512);

    // Slice 3: v8_belief_cd1.cuh.
    static_assert(v8::kCd1Zones == 4 && v8::kCd1Faces37 == 37 && v8::kCd1StateFloats == 148);
    const v8::Cd1FwdViews cd1_fwd{};
    const v8::Cd1SchurBwdConfig cd1_bwd{};
    EXPECT_EQ(cd1_fwd.box_cap_4x37_opt, nullptr);
    EXPECT_FLOAT_EQ(cd1_bwd.tikhonov_damp, 1.0e-6f);
    EXPECT_FALSE(cd1_bwd.fused_kl_mode);

    // Slice 4: v8_search_mbgfn.cuh.
    static_assert(v8::kMbgfnStructBlocks == 161 && v8::kMbgfnVocabSize == 199);
    static_assert(sizeof(v8::Particle48B) == 48U && alignof(v8::Particle48B) == 16U);
    static_assert(sizeof(v8::SwarPool16B) == 16U && alignof(v8::SwarPool16B) == 16U);
    static_assert(sizeof(v8::StructMask161) == 24U);
    const v8::ReMdmMhConfig remdm{};
    const v8::MbGfnStepConfig mbgfn{};
    EXPECT_FLOAT_EQ(remdm.remdm_prob, 0.75f);
    EXPECT_TRUE(mbgfn.riichi_factorized_pb);

    // Slice 5: v8_heads_opt.cuh.
    static_assert(sizeof(v8::V8RlClipMode) == 1U);
    const v8::CautiousAdamWConfig adamw{};
    const v8::MuonClipConfig muon{};
    const v8::HlGaussConfig hlg{};
    const v8::DeltaNetM2Config m2{};
    const v8::JackknifeRlConfig rl{};
    EXPECT_FLOAT_EQ(adamw.beta2, 0.95f);  // Stage-3 RL lock (H5).
    EXPECT_TRUE(muon.cautious_wd);
    EXPECT_EQ(hlg.num_bins, 31);
    EXPECT_EQ(m2.state_dim, 16);
    EXPECT_EQ(rl.clip_mode, v8::V8RlClipMode::DapoHard);
}

}  // namespace
