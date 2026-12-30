#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool verify_slot_pub_active_and_tail(
    const SearchSlotBank& ref_bk,
    const SearchSlotBank& got_bk,
    int ply,
    int k,
    const char* tag
) {
    constexpr int kCap = 192;

    if (ref_bk.n_active != got_bk.n_active ||
        std::memcmp(ref_bk.active.ptr, got_bk.active.ptr, static_cast<std::size_t>(kCap)) != 0 ||
        std::memcmp(ref_bk.latched.ptr, got_bk.latched.ptr, static_cast<std::size_t>(kCap)) != 0 ||
        std::memcmp(
            ref_bk.leaf_util.ptr,
            got_bk.leaf_util.ptr,
            static_cast<std::size_t>(kCap) * sizeof(float)
        ) != 0 ||
        std::memcmp(
            ref_bk.leaf_util4.ptr,
            got_bk.leaf_util4.ptr,
            static_cast<std::size_t>(kCap) * 4U * sizeof(float)
        ) != 0 ||
        std::memcmp(
            ref_bk.leaf_rank4.ptr,
            got_bk.leaf_rank4.ptr,
            static_cast<std::size_t>(kCap) * 4U * sizeof(float)
        ) != 0) {
        std::fprintf(
            stderr,
            "FAIL[TEST 32 %s ply=%d slot=%d]: active/latched/leaf_util mismatch\n",
            tag,
            ply,
            k
        );
        return false;
    }
    if (ref_bk.n_active <= 0) {
        return true;
    }
    const FlatPartBuffer& fr =
        *(ref_bk.cur_pub_buf != nullptr ? ref_bk.cur_pub_buf : &ref_bk.flat_pub);
    const FlatPartBuffer& fg =
        *(got_bk.cur_pub_buf != nullptr ? got_bk.cur_pub_buf : &got_bk.flat_pub);
    const auto& Lr = fr.layout;
    const auto& Lg = fg.layout;
    const u32* br = fr.flat_u32.ptr;
    const u32* bg = fg.flat_u32.ptr;
    const bool packed = Lg.packed_tok_pub;
    const bool has_ext = wire_has_tok_ext(Lg.wire_version);
    const bool has_cf = wire_has_cand_feat(Lg.wire_version);
    const std::size_t evu = static_cast<std::size_t>(Lg.max_events);

    // Map orig_lane -> pub_slot for ref and got, compare every active lane 0-bit.
    std::array<int, kCap> ref_pos{};
    std::array<int, kCap> got_pos{};
    ref_pos.fill(-1);
    got_pos.fill(-1);
    for (int i = 0; i < ref_bk.n_compacted; ++i) {
        const int orig = ref_bk.compact_mode ? ref_bk.active_orig_idx.ptr[i] : i;
        if (ref_bk.active.ptr[orig] != 0U) {
            ref_pos[static_cast<std::size_t>(orig)] = i;
        }
    }
    for (int i = 0; i < got_bk.n_compacted; ++i) {
        const int orig = got_bk.compact_mode ? got_bk.active_orig_idx.ptr[i] : i;
        if (got_bk.active.ptr[orig] != 0U) {
            got_pos[static_cast<std::size_t>(orig)] = i;
        }
    }
    for (int orig = 0; orig < ref_bk.n_lanes; ++orig) {
        const int rp = ref_pos[static_cast<std::size_t>(orig)];
        const int gp = got_pos[static_cast<std::size_t>(orig)];
        if ((rp >= 0) != (gp >= 0)) {
            std::fprintf(
                stderr,
                "FAIL[TEST 32 %s ply=%d slot=%d]: orig=%d active map mismatch (%d vs %d)\n",
                tag,
                ply,
                k,
                orig,
                rp,
                gp
            );
            return false;
        }
        if (rp < 0) {
            continue;
        }
        const auto ru = static_cast<std::size_t>(rp);
        const auto gu = static_cast<std::size_t>(gp);
        if (packed) {
            if (std::memcmp(
                    bg + Lg.maj_tok_meta_u16.start +
                        gu * static_cast<std::size_t>(kTokMetaU32Words),
                    br + Lr.maj_tok_meta_u16.start +
                        ru * static_cast<std::size_t>(kTokMetaU32Words),
                    static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                ) != 0 ||
                std::memcmp(
                    bg + Lg.maj_tok_tile_u32.start +
                        gu * static_cast<std::size_t>(kTokTileU32Words),
                    br + Lr.maj_tok_tile_u32.start +
                        ru * static_cast<std::size_t>(kTokTileU32Words),
                    static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                ) != 0) {
                std::fprintf(
                    stderr,
                    "FAIL[TEST 32 %s ply=%d slot=%d]: packed tok mismatch orig=%d\n",
                    tag,
                    ply,
                    k,
                    orig
                );
                return false;
            }
        } else if (
            std::memcmp(
                bg + Lg.maj_tok_u16.start + gu * 39U * 64U,
                br + Lr.maj_tok_u16.start + ru * 39U * 64U,
                39U * 128U * sizeof(u16)
            ) != 0
        ) {
            std::fprintf(
                stderr,
                "FAIL[TEST 32 %s ply=%d slot=%d]: tok_pub mismatch orig=%d\n",
                tag,
                ply,
                k,
                orig
            );
            return false;
        }
        if (has_ext &&
            std::memcmp(
                bg + Lg.maj_tok_ext_u16.start +
                    gu * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                br + Lr.maj_tok_ext_u16.start +
                    ru * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
            ) != 0) {
            std::fprintf(
                stderr,
                "FAIL[TEST 32 %s ply=%d slot=%d]: tok_ext mismatch orig=%d\n",
                tag,
                ply,
                k,
                orig
            );
            return false;
        }
        if (has_cf &&
            std::memcmp(
                bg + Lg.maj_cand_feat_u16.start +
                    gu * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                br + Lr.maj_cand_feat_u16.start +
                    ru * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
            ) != 0) {
            std::fprintf(
                stderr,
                "FAIL[TEST 32 %s ply=%d slot=%d]: cand_feat mismatch orig=%d\n",
                tag,
                ply,
                k,
                orig
            );
            return false;
        }
        if (std::memcmp(
                bg + Lg.maj_ev_u32.start + gu * evu,
                br + Lr.maj_ev_u32.start + ru * evu,
                evu * sizeof(u32)
            ) != 0 ||
            std::memcmp(
                bg + Lg.maj_desc_bk_i8.start + gu * 32U * 4U,
                br + Lr.maj_desc_bk_i8.start + ru * 32U * 4U,
                32U * 16U
            ) != 0 ||
            bg[Lg.meta_i32.start + gu] != br[Lr.meta_i32.start + ru] ||
            bg[Lg.meta_i32.start + static_cast<std::size_t>(Lg.b_maj) + gu] !=
                br[Lr.meta_i32.start + static_cast<std::size_t>(Lr.b_maj) + ru]) {
            std::fprintf(
                stderr,
                "FAIL[TEST 32 %s ply=%d slot=%d]: ev/desc/meta mismatch orig=%d\n",
                tag,
                ply,
                k,
                orig
            );
            return false;
        }
    }
    // Verify padded tail [got_bk.n_compacted .. Lg.b_maj) is strictly zeroed with lc == 1.
    for (int p = got_bk.n_compacted; p < Lg.b_maj; ++p) {
        const auto pu = static_cast<std::size_t>(p);
        const auto* el_p = reinterpret_cast<const i32*>(bg + Lg.meta_i32.start);
        const auto* lc_p = reinterpret_cast<const i32*>(
            bg + Lg.meta_i32.start + static_cast<std::size_t>(Lg.b_maj)
        );
        if (el_p[pu] != 0 || lc_p[pu] != 1) {
            std::fprintf(
                stderr,
                "FAIL[TEST 32 %s ply=%d slot=%d]: tail meta bad at p=%d (el=%d lc=%d)\n",
                tag,
                ply,
                k,
                p,
                el_p[pu],
                lc_p[pu]
            );
            return false;
        }
        if (packed) {
            for (int w = 0; w < kTokTileU32Words; ++w) {
                if (bg[Lg.maj_tok_tile_u32.start + pu * static_cast<std::size_t>(kTokTileU32Words) +
                       static_cast<std::size_t>(w)] != 0U) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 32 %s ply=%d slot=%d]: dirty tail tok_tile at p=%d\n",
                        tag,
                        ply,
                        k,
                        p
                    );
                    return false;
                }
            }
        } else {
            for (std::size_t w = 0U; w < 39U * 64U; ++w) {
                if (bg[Lg.maj_tok_u16.start + pu * 39U * 64U + w] != 0U) {
                    std::fprintf(
                        stderr,
                        "FAIL[TEST 32 %s ply=%d slot=%d]: dirty tail tok_pub at p=%d\n",
                        tag,
                        ply,
                        k,
                        p
                    );
                    return false;
                }
            }
        }
    }
    return true;
}

bool verify_coalesce_parity(
    BeliefSearchPool& sp,
    const int* sids,
    int n_sl,
    int dst_bucket,
    const char* tag
) {
    const FlatPartBuffer& got = sp.coalesce_slots_flat_pub_u32(sids, n_sl, dst_bucket);
    const FlatPartLayout L =
        compute_flat_part_layout(dst_bucket, 0, sp.wire_version(), sp.packed_tok_pub());
    std::vector<u32> ref(L.total_words, 0U);
    const bool packed = L.packed_tok_pub;
    const bool has_ext = wire_has_tok_ext(L.wire_version);
    const bool has_cf = wire_has_cand_feat(L.wire_version);
    const std::size_t evu = static_cast<std::size_t>(L.max_events);
    const auto dbu = static_cast<std::size_t>(dst_bucket);
    int off = 0;
    for (int k = 0; k < n_sl; ++k) {
        const auto& bk = sp.slot_bank(sids[k]);
        const int nr = (bk.n_active > 0) ? bk.n_compacted : 0;
        if (nr <= 0) {
            continue;
        }
        const FlatPartBuffer& sfb = *(bk.cur_pub_buf != nullptr ? bk.cur_pub_buf : &bk.flat_pub);
        const auto& Ls = sfb.layout;
        const u32* bs = sfb.flat_u32.ptr;
        const auto du = static_cast<std::size_t>(off);
        const auto nu = static_cast<std::size_t>(nr);
        if (packed) {
            std::memcpy(
                ref.data() + L.maj_tok_meta_u16.start +
                    du * static_cast<std::size_t>(kTokMetaU32Words),
                bs + Ls.maj_tok_meta_u16.start,
                nu * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
            );
            std::memcpy(
                ref.data() + L.maj_tok_tile_u32.start +
                    du * static_cast<std::size_t>(kTokTileU32Words),
                bs + Ls.maj_tok_tile_u32.start,
                nu * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
            );
        } else {
            std::memcpy(
                ref.data() + L.maj_tok_u16.start + du * 39U * 64U,
                bs + Ls.maj_tok_u16.start,
                nu * 39U * 128U * sizeof(u16)
            );
        }
        if (has_ext) {
            std::memcpy(
                ref.data() + L.maj_tok_ext_u16.start +
                    du * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                bs + Ls.maj_tok_ext_u16.start,
                nu * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
            );
        }
        if (has_cf) {
            std::memcpy(
                ref.data() + L.maj_cand_feat_u16.start +
                    du * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                bs + Ls.maj_cand_feat_u16.start,
                nu * static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
            );
        }
        std::memcpy(
            ref.data() + L.maj_ev_u32.start + du * evu,
            bs + Ls.maj_ev_u32.start,
            nu * evu * sizeof(u32)
        );
        std::memcpy(
            ref.data() + L.maj_desc_bk_i8.start + du * 32U * 4U,
            bs + Ls.maj_desc_bk_i8.start,
            nu * 32U * 16U
        );
        std::memcpy(ref.data() + L.meta_i32.start + du, bs + Ls.meta_i32.start, nu * 4U);
        const auto* src_lc = reinterpret_cast<const i32*>(
            bs + Ls.meta_i32.start + static_cast<std::size_t>(Ls.b_maj)
        );
        auto* dst_lc = reinterpret_cast<i32*>(ref.data() + L.meta_i32.start + dbu);
        for (int i = 0; i < nr; ++i) {
            dst_lc[du + static_cast<std::size_t>(i)] =
                std::max(src_lc[static_cast<std::size_t>(i)], 1);
        }
        off += nr;
    }
    auto* dst_lc = reinterpret_cast<i32*>(ref.data() + L.meta_i32.start + dbu);
    for (int i = off; i < dst_bucket; ++i) {
        dst_lc[static_cast<std::size_t>(i)] = 1;
    }
    if (got.layout.total_words != L.total_words ||
        std::memcmp(got.flat_u32.ptr, ref.data(), L.total_words * sizeof(u32)) != 0) {
        std::fprintf(stderr, "FAIL[TEST 32 %s]: coalesce_slots_flat_pub_u32 0-bit mismatch\n", tag);
        return false;
    }
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
