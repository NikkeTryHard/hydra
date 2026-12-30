#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gtest_v71_h100_common.cuh"
#include "hydra3/arena.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"

namespace {

namespace vk = hydra3::v71::kernels;
using namespace hydra3::v71::test_h100;

TEST(V71H100Opt, TailKernelsParity) {
    // 1. Scorer Edit Gather Fwd + Bwd (with BF16 outputs)
    constexpr int kB = 8;
    constexpr int kT = 39;
    constexpr int kW = 512;
    constexpr int kTw = 64;
    constexpr int kCandCap = 64;
    constexpr int kTotalCands = 48;
    const Sz n_tok = static_cast<Sz>(kB) * static_cast<Sz>(kT) * static_cast<Sz>(kTw);
    const Sz n_enc = static_cast<Sz>(kB) * static_cast<Sz>(kT) * static_cast<Sz>(kW);
    const Sz n_edit = static_cast<Sz>(kCandCap) * static_cast<Sz>(6 * kW);
    const Sz n_desc_out = static_cast<Sz>(kCandCap) * static_cast<Sz>(4 * kW);

    std::vector<std::uint32_t> h_off(kB);
    std::vector<std::uint8_t> h_lc(kB);
    std::vector<std::int8_t> h_desc(static_cast<Sz>(kCandCap) * 16U, 0);
    for (int b = 0; b < kB; ++b) {
        h_off[static_cast<Sz>(b)] = static_cast<std::uint32_t>(b * 6);
        h_lc[static_cast<Sz>(b)] = 6U;
    }
    for (int i = 0; i < kTotalCands; ++i) {
        const Sz base = static_cast<Sz>(i) * 16U;
        h_desc[base + 0U] = static_cast<std::int8_t>(i % 34);
        h_desc[base + 1U] = 1;
        h_desc[base + 2U] = static_cast<std::int8_t>(i % 13);
        h_desc[base + 3U] = static_cast<std::int8_t>((i + 3) % 34);
        h_desc[base + 7U] = static_cast<std::int8_t>((i + 7) % 34);
        h_desc[base + 8U] = static_cast<std::int8_t>((i % 2 == 0) ? ((i + 1) % 34) : -1);
        h_desc[base + 9U] = -1;
        h_desc[base + 10U] = -1;
    }

    DevBuf<float> d_tok(n_tok), d_enc(n_enc), d_kind(13U * kW), d_null(kW);
    DevBuf<std::int8_t> d_desc(static_cast<Sz>(kCandCap) * 16U);
    DevBuf<std::uint32_t> d_off(kB);
    DevBuf<std::uint8_t> d_lc(kB);
    DevBuf<float> d_edit_ref(n_edit), d_desc_ref(n_desc_out), d_edit_h(n_edit),
        d_desc_h(n_desc_out);
    DevBuf<Bf16> d_edit_b_ref(n_edit), d_desc_b_ref(n_desc_out), d_edit_b_h(n_edit),
        d_desc_b_h(n_desc_out);
    DevBuf<float> d_dedit(n_edit), d_ddesc(n_desc_out);
    DevBuf<float> d_denc_ref(n_enc), d_dkind_ref(13U * kW), d_dnull_ref(kW);
    DevBuf<float> d_denc_h(n_enc), d_dkind_h(13U * kW), d_dnull_h(kW);

    d_tok.upload(rand_f32(n_tok, 1101U, 0.0F, 4.0F));
    d_enc.upload(rand_f32(n_enc, 1102U, -1.0F, 1.0F));
    d_kind.upload(rand_f32(13U * kW, 1103U, -1.0F, 1.0F));
    d_null.upload(rand_f32(kW, 1104U, -1.0F, 1.0F));
    d_desc.upload(h_desc);
    d_off.upload(h_off);
    d_lc.upload(h_lc);
    d_dedit.upload(rand_f32(n_edit, 1105U, -0.5F, 0.5F));
    d_ddesc.upload(rand_f32(n_desc_out, 1106U, -0.5F, 0.5F));
    d_denc_ref.zero();
    d_dkind_ref.zero();
    d_dnull_ref.zero();
    d_denc_h.zero();
    d_dkind_h.zero();
    d_dnull_h.zero();
    d_edit_h.zero();
    d_desc_h.zero();
    d_edit_b_h.zero();
    d_desc_b_h.zero();

    const vk::ScorerEditV71Config scfg{kB, kTotalCands, kCandCap, kW, kTw, 18.0F, 1e-6F};
    vk::ScorerEditV71FwdViews sf_ref{
        d_tok.ptr,
        d_enc.ptr,
        d_desc.ptr,
        d_off.ptr,
        d_lc.ptr,
        d_kind.ptr,
        d_null.ptr,
        d_edit_ref.ptr,
        d_desc_ref.ptr,
        d_edit_b_ref.ptr,
        d_desc_b_ref.ptr
    };
    vk::launch_v71_scorer_edit_gather_fwd(scfg, sf_ref, nullptr);

    vk::ScorerEditV71FwdViews sf_h = sf_ref;
    sf_h.edit_in_out = d_edit_h.ptr;
    sf_h.desc_in_out = d_desc_h.ptr;
    sf_h.edit_in_bf16_out = d_edit_b_h.ptr;
    sf_h.desc_in_bf16_out = d_desc_b_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_scorer_edit_gather_fwd_h100(scfg, sf_h, nullptr));

    vk::ScorerEditV71BwdViews sb_ref{
        d_tok.ptr,
        d_enc.ptr,
        d_desc.ptr,
        d_off.ptr,
        d_lc.ptr,
        d_dedit.ptr,
        d_ddesc.ptr,
        d_denc_ref.ptr,
        d_dkind_ref.ptr,
        d_dnull_ref.ptr
    };
    vk::launch_v71_scorer_edit_gather_bwd(scfg, sb_ref, nullptr);

    vk::ScorerEditV71BwdViews sb_h = sb_ref;
    sb_h.d_enc_h = d_denc_h.ptr;
    sb_h.d_kind_emb = d_dkind_h.ptr;
    sb_h.d_null_tile = d_dnull_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_scorer_edit_gather_bwd_h100(scfg, sb_h, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "scorer gather sync");

    EXPECT_LE(max_abs_diff(d_edit_ref.download(), d_edit_h.download()), 1e-6F);
    EXPECT_LE(max_abs_diff(d_desc_ref.download(), d_desc_h.download()), 1e-6F);
    EXPECT_EQ(max_bf16_ulp_diff(d_edit_b_ref.download(), d_edit_b_h.download()), 0U);
    EXPECT_EQ(max_bf16_ulp_diff(d_desc_b_ref.download(), d_desc_b_h.download()), 0U);
    EXPECT_LE(max_abs_diff(d_denc_ref.download(), d_denc_h.download()), 1e-4F);
    EXPECT_LE(max_abs_diff(d_dkind_ref.download(), d_dkind_h.download()), 1e-4F);
    EXPECT_LE(max_abs_diff(d_dnull_ref.download(), d_dnull_h.download()), 1e-4F);

    // 2. BC Gather Payload Parity
    constexpr int kChunkDecs = 16;
    constexpr int kTokElems = kT * kTw;
    const Sz n_src_tok = static_cast<Sz>(kChunkDecs) * static_cast<Sz>(kTokElems);
    const Sz n_dst_tok = static_cast<Sz>(kB) * static_cast<Sz>(kTokElems);
    std::vector<std::uint32_t> h_row_idx{15U, 2U, 9U, 0U, 12U, 4U, 7U, 1U};
    std::vector<std::uint16_t> h_src_tok(n_src_tok);
    const auto h_src_tok_b = to_bf16(rand_f32(n_src_tok, 1201U, -3.0F, 3.0F));
    for (Sz i = 0U; i < n_src_tok; ++i) {
        h_src_tok[i] = __bfloat16_as_ushort(h_src_tok_b[i]);
    }
    std::vector<std::uint32_t> h_src_off(kChunkDecs);
    std::vector<std::uint8_t> h_src_lc(kChunkDecs);
    std::uint32_t cur_off = 0U;
    for (int i = 0; i < kChunkDecs; ++i) {
        h_src_off[static_cast<Sz>(i)] = cur_off;
        h_src_lc[static_cast<Sz>(i)] = static_cast<std::uint8_t>(2 + (i % 5));
        cur_off += h_src_lc[static_cast<Sz>(i)];
    }
    std::vector<std::int8_t> h_src_desc(static_cast<Sz>(cur_off) * 16U);
    for (Sz i = 0U; i < h_src_desc.size(); ++i) {
        h_src_desc[i] = static_cast<std::int8_t>((i * 7U + 3U) % 97U);
    }
    std::vector<std::uint8_t> h_src_b1(static_cast<Sz>(kChunkDecs) * 34U);
    for (Sz i = 0U; i < h_src_b1.size(); ++i) {
        h_src_b1[i] = static_cast<std::uint8_t>(i % 4U);
    }

    DevBuf<std::uint32_t> d_ridx(kB), d_soff(kChunkDecs), d_doff(kB), d_tot(1U), d_ov(1U);
    DevBuf<std::uint16_t> d_stok(n_src_tok);
    DevBuf<std::int8_t> d_sdesc(h_src_desc.size()), d_ddesc_ref(static_cast<Sz>(kCandCap) * 16U),
        d_ddesc_h(static_cast<Sz>(kCandCap) * 16U);
    DevBuf<std::uint8_t> d_slc(kChunkDecs), d_dlc(kB), d_sb1(h_src_b1.size()),
        d_db1_ref(static_cast<Sz>(kB) * 34U), d_db1_h(static_cast<Sz>(kB) * 34U);
    DevBuf<float> d_dtok_ref(n_dst_tok), d_dtok_h(n_dst_tok);
    d_ridx.upload(h_row_idx);
    d_stok.upload(h_src_tok);
    d_sdesc.upload(h_src_desc);
    d_soff.upload(h_src_off);
    d_slc.upload(h_src_lc);
    d_sb1.upload(h_src_b1);
    d_ddesc_ref.zero();
    d_ddesc_h.zero();
    d_db1_ref.zero();
    d_db1_h.zero();
    d_dtok_ref.zero();
    d_dtok_h.zero();
    d_tot.zero();
    d_ov.zero();

    const vk::BcV71GatherConfig gcfg{kB, kTokElems, kCandCap};
    vk::BcV71GatherViews gv_ref{};
    gv_ref.row_idx = d_ridx.ptr;
    gv_ref.src_tok = d_stok.ptr;
    gv_ref.src_desc = d_sdesc.ptr;
    gv_ref.src_off = d_soff.ptr;
    gv_ref.src_lc = d_slc.ptr;
    gv_ref.src_b1 = d_sb1.ptr;
    gv_ref.dst_tok_f32 = d_dtok_ref.ptr;
    gv_ref.dst_desc = d_ddesc_ref.ptr;
    gv_ref.dst_off = d_doff.ptr;
    gv_ref.dst_lc = d_dlc.ptr;
    gv_ref.dst_b1 = d_db1_ref.ptr;
    gv_ref.dst_total_cands = d_tot.ptr;
    gv_ref.dst_overflow_cnt = d_ov.ptr;
    vk::launch_v71_bc_gather_minibatch(gcfg, gv_ref, nullptr);

    vk::BcV71GatherViews gv_h = gv_ref;
    gv_h.dst_tok_f32 = d_dtok_h.ptr;
    gv_h.dst_desc = d_ddesc_h.ptr;
    gv_h.dst_b1 = d_db1_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_bc_gather_payload_h100(gcfg, gv_h, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "bc gather payload sync");

    EXPECT_EQ(d_dtok_ref.download(), d_dtok_h.download());
    EXPECT_EQ(d_ddesc_ref.download(), d_ddesc_h.download());
    EXPECT_EQ(d_db1_ref.download(), d_db1_h.download());

    // 3. Stem Roles & Bias Backward Accumulators (FP32 + Fused BF16)
    const auto h_dstem_f32 = rand_f32(n_enc, 1301U, -1.0F, 1.0F);
    const auto h_dstem_bf16 = to_bf16(h_dstem_f32);
    const auto h_dstem_bf16_f32 = from_bf16(h_dstem_bf16);

    std::vector<float> ref_roles_f32(static_cast<Sz>(kT) * static_cast<Sz>(kW), 0.0F);
    std::vector<float> ref_bias_f32(static_cast<Sz>(kW), 0.0F);
    std::vector<float> ref_roles_bf16(static_cast<Sz>(kT) * static_cast<Sz>(kW), 0.0F);
    std::vector<float> ref_bias_bf16(static_cast<Sz>(kW), 0.0F);
    for (int b = 0; b < kB; ++b) {
        for (int t = 0; t < kT; ++t) {
            for (int c = 0; c < kW; ++c) {
                const Sz idx =
                    (static_cast<Sz>(b * kT + t) * static_cast<Sz>(kW)) + static_cast<Sz>(c);
                const Sz ridx = static_cast<Sz>(t) * static_cast<Sz>(kW) + static_cast<Sz>(c);
                ref_roles_f32[ridx] += h_dstem_f32[idx];
                ref_bias_f32[static_cast<Sz>(c)] += h_dstem_f32[idx];
                ref_roles_bf16[ridx] += h_dstem_bf16_f32[idx];
                ref_bias_bf16[static_cast<Sz>(c)] += h_dstem_bf16_f32[idx];
            }
        }
    }

    DevBuf<float> d_stem_f32(n_enc), d_roles_f(static_cast<Sz>(kT) * static_cast<Sz>(kW)),
        d_bias_f(kW);
    DevBuf<Bf16> d_stem_b(n_enc);
    DevBuf<float> d_roles_b(static_cast<Sz>(kT) * static_cast<Sz>(kW)), d_bias_b(kW);
    d_stem_f32.upload(h_dstem_f32);
    d_stem_b.upload(h_dstem_bf16);
    d_roles_f.zero();
    d_bias_f.zero();
    d_roles_b.zero();
    d_bias_b.zero();

    EXPECT_TRUE(
        vk::try_launch_v71_roles_bwd_accum_h100(d_stem_f32.ptr, d_roles_f.ptr, kB, kT, kW, nullptr)
    );
    EXPECT_TRUE(
        vk::try_launch_v71_bias_bwd_accum_h100(d_stem_f32.ptr, d_bias_f.ptr, kB * kT, kW, nullptr)
    );
    EXPECT_TRUE(
        vk::try_launch_v71_roles_and_bias_bwd_accum_bf16_h100(
            d_stem_b.ptr,
            d_roles_b.ptr,
            d_bias_b.ptr,
            kB,
            kT,
            kW,
            nullptr
        )
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "roles/bias accum sync");

    EXPECT_LE(max_abs_diff(ref_roles_f32, d_roles_f.download()), 1e-4F);
    EXPECT_LE(max_abs_diff(ref_bias_f32, d_bias_f.download()), 1e-4F);
    EXPECT_LE(max_abs_diff(ref_roles_bf16, d_roles_b.download()), 1e-4F);
    EXPECT_LE(max_abs_diff(ref_bias_bf16, d_bias_b.download()), 1e-4F);
}

TEST(V71H100Opt, WaveH5SliceRolesAndCriticCompactParity) {
    constexpr int kB = 12;
    constexpr int kT = 39;
    constexpr int kW = 512;
    constexpr int kStartTok = 34;
    constexpr int kSliceCnt = 4;
    constexpr int kCritCap = 8;
    const Sz n_enc = static_cast<Sz>(kB) * static_cast<Sz>(kT) * static_cast<Sz>(kW);
    const Sz n_sl = static_cast<Sz>(kB) * static_cast<Sz>(kSliceCnt) * static_cast<Sz>(kW);
    const Sz n_roles = static_cast<Sz>(kT) * static_cast<Sz>(kW);
    const Sz n_cc = static_cast<Sz>(kCritCap) * static_cast<Sz>(kT) * static_cast<Sz>(kW);

    const auto h_enc = rand_f32(n_enc, 1501U, -1.5F, 1.5F);
    const auto h_dslice = rand_f32(n_sl, 1502U, -0.5F, 0.5F);
    const auto h_roles = rand_f32(n_roles, 1503U, -0.5F, 0.5F);
    const auto h_denc_init = rand_f32(n_enc, 1504U, -0.3F, 0.3F);

    // 1. Gather & scatter-add token slice + add_roles_f32
    std::vector<float> ref_sl(n_sl, 0.0F);
    std::vector<float> ref_denc = h_denc_init;
    std::vector<float> ref_roles_added = h_enc;
    for (int b = 0; b < kB; ++b) {
        for (int t = 0; t < kSliceCnt; ++t) {
            for (int c = 0; c < kW; ++c) {
                const Sz si =
                    (static_cast<Sz>(b) * kSliceCnt + static_cast<Sz>(t)) * kW + static_cast<Sz>(c);
                const Sz ei = (static_cast<Sz>(b) * kT + static_cast<Sz>(kStartTok + t)) * kW +
                    static_cast<Sz>(c);
                ref_sl[si] = h_enc[ei];
                ref_denc[ei] += h_dslice[si];
            }
        }
        for (int t = 0; t < kT; ++t) {
            for (int c = 0; c < kW; ++c) {
                const Sz ei =
                    (static_cast<Sz>(b) * kT + static_cast<Sz>(t)) * kW + static_cast<Sz>(c);
                const Sz ri = static_cast<Sz>(t) * kW + static_cast<Sz>(c);
                ref_roles_added[ei] += h_roles[ri];
            }
        }
    }

    DevBuf<float> d_enc(n_enc), d_sl(n_sl), d_dslice(n_sl), d_denc(n_enc), d_roles(n_roles);
    d_enc.upload(h_enc);
    d_dslice.upload(h_dslice);
    d_denc.upload(h_denc_init);
    d_roles.upload(h_roles);
    d_sl.zero();

    EXPECT_TRUE(
        vk::try_launch_v71_gather_token_slice_h100(
            d_enc.ptr,
            d_sl.ptr,
            kB,
            kStartTok,
            kSliceCnt,
            kW,
            nullptr
        )
    );
    EXPECT_TRUE(
        vk::try_launch_v71_scatter_add_token_slice_h100(
            d_dslice.ptr,
            d_denc.ptr,
            kB,
            kStartTok,
            kSliceCnt,
            kW,
            nullptr
        )
    );
    EXPECT_TRUE(vk::try_launch_v71_add_roles_f32_h100(d_enc.ptr, d_roles.ptr, kB, kT, kW, nullptr));

    // 2. Critic compaction gather/scatter (enc + val4/dval4) with padded 0xFFFFU entries
    const std::vector<std::uint16_t> h_idx{1U, 4U, 7U, 10U, 11U, 0xFFFFU, 0xFFFFU, 0xFFFFU};
    const auto h_vc = rand_f32(static_cast<Sz>(kCritCap) * 4U, 1505U, -2.0F, 2.0F);
    const auto h_dv_full = rand_f32(static_cast<Sz>(kB) * 4U, 1506U, -1.0F, 1.0F);
    const auto h_denc_cc = rand_f32(n_cc, 1507U, -0.4F, 0.4F);

    DevBuf<std::uint16_t> d_idx(kCritCap);
    DevBuf<float> d_enc_orig(n_enc), d_enc_cc(n_cc), d_denc_cc(n_cc), d_denc_sc(n_enc);
    DevBuf<float> d_vc(static_cast<Sz>(kCritCap) * 4U), d_vfull(static_cast<Sz>(kB) * 4U);
    DevBuf<float> d_dvfull(static_cast<Sz>(kB) * 4U), d_dvc(static_cast<Sz>(kCritCap) * 4U);
    d_idx.upload(h_idx);
    d_enc_orig.upload(h_enc);
    d_denc_cc.upload(h_denc_cc);
    d_denc_sc.upload(h_denc_init);
    d_vc.upload(h_vc);
    d_vfull.zero();
    d_dvfull.upload(h_dv_full);
    d_dvc.zero();

    EXPECT_TRUE(
        vk::try_launch_v71_critic_compact_gather_h100(
            {d_enc_orig.ptr, d_idx.ptr, d_enc_cc.ptr, kB, kCritCap, kT, kW},
            nullptr
        )
    );
    EXPECT_TRUE(
        vk::try_launch_v71_critic_compact_scatter_h100(
            {d_denc_cc.ptr, d_idx.ptr, d_denc_sc.ptr, kB, kCritCap, kT, kW},
            nullptr
        )
    );
    EXPECT_TRUE(
        vk::try_launch_v71_critic_compact_scatter_val4_h100(
            d_vc.ptr,
            d_idx.ptr,
            d_vfull.ptr,
            kCritCap,
            kB,
            nullptr
        )
    );
    EXPECT_TRUE(
        vk::try_launch_v71_critic_compact_gather_dval4_h100(
            d_dvfull.ptr,
            d_idx.ptr,
            d_dvc.ptr,
            kCritCap,
            kB,
            nullptr
        )
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "wave h5 tail sync");

    EXPECT_EQ(ref_sl, d_sl.download());
    EXPECT_LE(max_abs_diff(ref_denc, d_denc.download()), 1e-6F);
    EXPECT_LE(max_abs_diff(ref_roles_added, d_enc.download()), 1e-6F);

    const auto out_cc = d_enc_cc.download();
    const auto out_sc = d_denc_sc.download();
    const auto out_vf = d_vfull.download();
    const auto out_dvc = d_dvc.download();
    std::vector<float> ref_sc = h_denc_init;
    for (int i = 0; i < kCritCap; ++i) {
        const std::uint16_t src = h_idx[static_cast<Sz>(i)];
        for (int tc = 0; tc < kT * kW; ++tc) {
            const Sz ci = static_cast<Sz>(i) * static_cast<Sz>(kT * kW) + static_cast<Sz>(tc);
            if (src < static_cast<std::uint16_t>(kB)) {
                const Sz si = static_cast<Sz>(src) * static_cast<Sz>(kT * kW) + static_cast<Sz>(tc);
                EXPECT_FLOAT_EQ(out_cc[ci], h_enc[si]);
                ref_sc[si] += h_denc_cc[ci];
            } else {
                EXPECT_FLOAT_EQ(out_cc[ci], 0.0F);
            }
        }
        for (int j = 0; j < 4; ++j) {
            const Sz ci4 = static_cast<Sz>(i) * 4U + static_cast<Sz>(j);
            if (src < static_cast<std::uint16_t>(kB)) {
                const Sz si4 = static_cast<Sz>(src) * 4U + static_cast<Sz>(j);
                EXPECT_FLOAT_EQ(out_vf[si4], h_vc[ci4]);
                EXPECT_FLOAT_EQ(out_dvc[ci4], h_dv_full[si4]);
            } else {
                EXPECT_FLOAT_EQ(out_dvc[ci4], 0.0F);
            }
        }
    }
    EXPECT_LE(max_abs_diff(ref_sc, out_sc), 1e-6F);
}

TEST(V71H100Opt, BeliefBilinearBwdH100Parity) {
    for (int rank : {128, 196}) {
        constexpr int kB = 12;
        const Sz n_t = static_cast<Sz>(kB) * 34U * static_cast<Sz>(rank);
        const Sz n_s1 = static_cast<Sz>(kB) * 4U * static_cast<Sz>(rank);
        const Sz n_s2 = static_cast<Sz>(kB) * 3U * static_cast<Sz>(rank);
        const Sz n_l1 = static_cast<Sz>(kB) * 34U * 4U;
        const Sz n_l2 = static_cast<Sz>(kB) * 3U * 34U;
        const auto h_b1t = rand_f32(n_t, static_cast<std::uint32_t>(1800 + rank), -0.8F, 0.8F);
        const auto h_b1s = rand_f32(n_s1, static_cast<std::uint32_t>(1801 + rank), -0.8F, 0.8F);
        const auto h_b2t = rand_f32(n_t, static_cast<std::uint32_t>(1802 + rank), -0.8F, 0.8F);
        const auto h_b2s = rand_f32(n_s2, static_cast<std::uint32_t>(1803 + rank), -0.8F, 0.8F);
        const auto h_dl1 = rand_f32(n_l1, static_cast<std::uint32_t>(1804 + rank), -0.5F, 0.5F);
        const auto h_dl2 = rand_f32(n_l2, static_cast<std::uint32_t>(1805 + rank), -0.5F, 0.5F);
        const std::vector<float> h_b1b_init = {0.25F, -0.5F, 0.125F, 0.75F};
        const std::vector<float> h_b2b_init = {-0.375F};

        DevBuf<float> d_b1t(n_t), d_b1s(n_s1), d_b2t(n_t), d_b2s(n_s2), d_dl1(n_l1), d_dl2(n_l2);
        DevBuf<float> d_db1t(n_t), d_db1s(n_s1), d_db1b(4U), d_db2t(n_t), d_db2s(n_s2), d_db2b(1U);
        d_b1t.upload(h_b1t);
        d_b1s.upload(h_b1s);
        d_b2t.upload(h_b2t);
        d_b2s.upload(h_b2s);
        d_dl1.upload(h_dl1);
        d_dl2.upload(h_dl2);
        d_db1b.upload(h_b1b_init);
        d_db2b.upload(h_b2b_init);

        const vk::BeliefV71Config cfg{kB, rank};
        const vk::BeliefV71BwdViews v{
            .b1_tile = d_b1t.ptr,
            .b1_seat = d_b1s.ptr,
            .b2b_tile = d_b2t.ptr,
            .b2b_seat = d_b2s.ptr,
            .db1_logits = d_dl1.ptr,
            .db2b_logits = d_dl2.ptr,
            .db1_tile = d_db1t.ptr,
            .db1_seat = d_db1s.ptr,
            .db1_bias = d_db1b.ptr,
            .db2b_tile = d_db2t.ptr,
            .db2b_seat = d_db2s.ptr,
            .db2b_bias = d_db2b.ptr,
        };
        EXPECT_TRUE(vk::try_launch_v71_belief_bilinear_bwd_h100(cfg, v, nullptr));
        hydra3::cuda_check(cudaDeviceSynchronize(), "h6b belief bwd sync");

        const float inv_sr = 1.0F / std::sqrt(static_cast<float>(rank));
        std::vector<float> ref_db1t(n_t, 0.0F), ref_db1s(n_s1, 0.0F);
        std::vector<float> ref_db2t(n_t, 0.0F), ref_db2s(n_s2, 0.0F);
        std::vector<float> ref_db1b = h_b1b_init;
        std::vector<float> ref_db2b = h_b2b_init;
        for (Sz b = 0U; b < static_cast<Sz>(kB); ++b) {
            for (Sz t = 0U; t < 34U; ++t) {
                for (Sz s = 0U; s < 4U; ++s) {
                    const float dl = h_dl1[(b * 34U + t) * 4U + s];
                    ref_db1b[s] += dl;
                    const float g = dl * inv_sr;
                    for (Sz r = 0U; r < static_cast<Sz>(rank); ++r) {
                        ref_db1t[(b * 34U + t) * static_cast<Sz>(rank) + r] +=
                            g * h_b1s[(b * 4U + s) * static_cast<Sz>(rank) + r];
                        ref_db1s[(b * 4U + s) * static_cast<Sz>(rank) + r] +=
                            g * h_b1t[(b * 34U + t) * static_cast<Sz>(rank) + r];
                    }
                }
                for (Sz s = 0U; s < 3U; ++s) {
                    const float dl = h_dl2[(b * 3U + s) * 34U + t];
                    ref_db2b[0] += dl;
                    const float g = dl * inv_sr;
                    for (Sz r = 0U; r < static_cast<Sz>(rank); ++r) {
                        ref_db2t[(b * 34U + t) * static_cast<Sz>(rank) + r] +=
                            g * h_b2s[(b * 3U + s) * static_cast<Sz>(rank) + r];
                        ref_db2s[(b * 3U + s) * static_cast<Sz>(rank) + r] +=
                            g * h_b2t[(b * 34U + t) * static_cast<Sz>(rank) + r];
                    }
                }
            }
        }
        EXPECT_LE(max_abs_diff(ref_db1t, d_db1t.download()), 1e-4F);
        EXPECT_LE(max_abs_diff(ref_db1s, d_db1s.download()), 2e-4F);
        EXPECT_LE(max_abs_diff(ref_db1b, d_db1b.download()), 5e-4F);
        EXPECT_LE(max_abs_diff(ref_db2t, d_db2t.download()), 1e-4F);
        EXPECT_LE(max_abs_diff(ref_db2s, d_db2s.download()), 2e-4F);
        EXPECT_LE(max_abs_diff(ref_db2b, d_db2b.download()), 5e-4F);
    }
}

}  // namespace
