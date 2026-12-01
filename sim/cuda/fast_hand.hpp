// SWAR wait-mask evaluation on bit-packed hands, shared by the hot self-play
// kernel and the warp-cooperative observation encoder.
//
// A hand is four u32 words: three suit words (9 ranks x 3-bit counts in bits
// 0..26, suit tile sum in bits 27..31) and one honor word (7 honors x 3-bit
// counts in bits 0..20; higher bits are ignored here). `fast_can_win_mask`
// returns the 34-bit set of faces that complete a 13-tile (3n+1) hand and is
// bit-for-bit equal to `hand_can_win_all` for every hand that is not a
// thirteen-orphans candidate. Callers must route hands whose three suit words
// hold no rank 2..8 tile through the reference implementation, because the SWAR
// path does not model kokushi waits.
//
// The functions are host/device so the CPU parity harness can fuzz them
// against the reference on arbitrary hands.
#pragma once

#include "fast_state.hpp"

namespace h3sim::fast {

H3SIM_HD H3SIM_INLINE u32 table_ldg(const u32 *ptr) {
#ifdef __CUDA_ARCH__
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

H3SIM_HD H3SIM_INLINE bool ldg_hand_melds(const Tables &tables, int code) {
    const u32 c = static_cast<u32>(code);
    return ((table_ldg(tables.hand_bits + (c >> 5U)) >> (c & 31U)) & 1U) != 0U;
}
// Shared 37-face bit twiddles. Both the hot self-play kernel and the native
// round-reset kernel need them, so they live here rather than in either TU.
inline constexpr u64 kOrphanBitMask = (1ULL << 0) | (1ULL << 8) | (1ULL << 9) | (1ULL << 17) |
                                      (1ULL << 18) | (1ULL << 26) | (0x7FULL << 27);

H3SIM_HD H3SIM_INLINE u8 table_ldg_u8(const u8 *ptr) {
#ifdef __CUDA_ARCH__
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

H3SIM_HD H3SIM_INLINE u8 ldg_suit_flags(const Tables &tables, int code) {
    const u32 c = static_cast<u32>(code);
    return static_cast<u8>((table_ldg_u8(tables.suit_flags + (c >> 1U)) >> ((c & 1U) * 4U)) & 0xFU);
}

H3SIM_HD H3SIM_INLINE int fast_tile_type(int face) {
    return (face >= kTileTypes) ? ((face - kTileTypes) * 9 + 4) : face;
}

H3SIM_HD H3SIM_INLINE int fast_tile_group(int type) {
    // Exact floor(type / 9) for 0 <= type <= 33 on ALU Lite (avoids half-rate IMAD).
    return (type >= 9 ? 1 : 0) + (type >= 18 ? 1 : 0) + (type >= 27 ? 1 : 0);
}

H3SIM_HD H3SIM_INLINE bool fast_is_orphan(int type) {
    return ((kOrphanBitMask >> static_cast<u32>(type)) & 1ULL) != 0ULL;
}

H3SIM_HD H3SIM_INLINE void build_discard_mask37(u32 hm, u32 hp, u32 hs, u32 hz, u32 &d0, u32 &d1) {
    u32 bm = pack9_step3((hm | (hm >> 1U) | (hm >> 2U)) & 0x01249249U);
    u32 bp = pack9_step3((hp | (hp >> 1U) | (hp >> 2U)) & 0x01249249U);
    u32 bs = pack9_step3((hs | (hs >> 1U) | (hs >> 2U)) & 0x01249249U);
    const u32 bz = pack7_step3((hz | (hz >> 1U) | (hz >> 2U)) & 0x00049249U);
    const u32 cm = (((hz >> 21U) & 1U) & ((((hm >> 12U) & 7U) == 1U) ? 1U : 0U)) << 4U;
    const u32 cp = (((hz >> 22U) & 1U) & ((((hp >> 12U) & 7U) == 1U) ? 1U : 0U)) << 4U;
    const u32 cs = (((hz >> 23U) & 1U) & ((((hs >> 12U) & 7U) == 1U) ? 1U : 0U)) << 4U;
    bm &= ~cm;
    bp &= ~cp;
    bs &= ~cs;
    d0 = bm | (bp << 9U) | (bs << 18U) | ((bz & 0x1FU) << 27U);
    d1 = (bz >> 5U) | (((hz >> 21U) & 7U) << 2U);
}

H3SIM_HD H3SIM_INLINE void clear_type_from_mask37(int type, u32 &d0, u32 &d1) {
    d0 &= (type < 32) ? ~(1U << static_cast<u32>(type)) : ~0U;
    const u32 hi_bit = (type >= 32) ? (1U << static_cast<u32>(type - 32)) : 0U;
    const u32 red_bit = (type == 4) ? (1U << 2U)
                                    : ((type == 13) ? (1U << 3U) : ((type == 22) ? (1U << 4U) : 0U));
    d1 &= ~(hi_bit | red_bit);
}

H3SIM_HD H3SIM_INLINE void clear_face_from_mask37(int face, u32 &d0, u32 &d1) {
    d0 &= (face < 32) ? ~(1U << static_cast<u32>(face)) : ~0U;
    d1 &= (face >= 32) ? ~(1U << static_cast<u32>(face - 32)) : ~0U;
}

// Exact proof that no discard of a concealed 14-tile hand leaves it tenpai.
// Mirrors hand_discard_tenpai_all's group algebra, using the four suit-flag
// bits (complete, one-draw, discard-to-complete, discard-to-one-draw) and the
// per-count honor buckets. False means "cannot prove", so callers must fall
// back to the reference riichi check; true is never a false negative.
H3SIM_HD H3SIM_INLINE bool fast_prove_not_riichi(const Tables &tables, u32 hm, u32 hp, u32 hs,
                                                  u32 hz) {
    const u32 hb0 = hz & 0x00049249U;
    const u32 hb1 = (hz >> 1U) & 0x00049249U;
    const u32 hb2 = (hz >> 2U) & 0x00049249U;
    const int bad_h = popcnt32((hb0 & ~hb1) | hb2);
    const int h2 = popcnt32(hb1 & ~hb0);
    const int h3 = popcnt32(hb0 & hb1);
    const int h1 = popcnt32(hb0 & ~hb1 & ~hb2);
    const int h4 = popcnt32(hb2);

    const u32 suit_pairs = ((~hm & (hm >> 1U)) & 0x01249249U) |
                           (((~hp & (hp >> 1U)) & 0x01249249U) << 1U) |
                           (((~hs & (hs >> 1U)) & 0x01249249U) << 2U);
    const int pairs = h2 + popcnt32(suit_pairs);
    const u32 triplets = (((hm & (hm >> 1U)) | (hp & (hp >> 1U)) | (hs & (hs >> 1U))) &
                          0x01249249U) |
                         (hb0 & hb1);
    if (pairs >= 6 || (pairs == 5 && triplets != 0U)) { // chiitoitsu may be possible
        return false;
    }
    const int simple_sum =
            static_cast<int>((hm >> 27U) - (hm & 7U) - ((hm >> 24U) & 7U) + (hp >> 27U) -
                             (hp & 7U) - ((hp >> 24U) & 7U) + (hs >> 27U) - (hs & 7U) -
                             ((hs >> 24U) & 7U));
    if (simple_sum <= 1) { // kokushi may be possible
        return false;
    }

    const int rm = static_cast<int>(mod3_small(hm >> 27U));
    const int rp = static_cast<int>(mod3_small(hp >> 27U));
    const int rs = static_cast<int>(mod3_small(hs >> 27U));
    const int base_pairs = h2 + (rm == 2 ? 1 : 0) + (rp == 2 ? 1 : 0) + (rs == 2 ? 1 : 0);
    if (base_pairs >= 3) {
        return true;
    }

    bool vm = false;
    bool vp = false;
    bool vs = false;
    const bool km = fast_suit_melds_known(hm, vm);
    const bool kp = fast_suit_melds_known(hp, vp);
    const bool ks = fast_suit_melds_known(hs, vs);
    if (bad_h + ((km && !vm) ? 1 : 0) + ((kp && !vp) ? 1 : 0) + ((ks && !vs) ? 1 : 0) >= 3) {
        return true;
    }

    const u8 fm = ((hm >> 27U) == 0U) ? static_cast<u8>(kSuitComplete)
                                      : ldg_suit_flags(tables, suit_code_from_word(hm));
    const u8 fp = ((hp >> 27U) == 0U) ? static_cast<u8>(kSuitComplete)
                                      : ldg_suit_flags(tables, suit_code_from_word(hp));
    const u8 fs = ((hs >> 27U) == 0U) ? static_cast<u8>(kSuitComplete)
                                      : ldg_suit_flags(tables, suit_code_from_word(hs));
    const int incomp = bad_h + (((fm & kSuitComplete) == 0U) ? 1 : 0) +
                       (((fp & kSuitComplete) == 0U) ? 1 : 0) +
                       (((fs & kSuitComplete) == 0U) ? 1 : 0);
    if (incomp >= 3) {
        return true;
    }
    if (incomp == 0) {
        return false; // all ten groups complete: let the reference check it
    }

    // Incomplete group descriptors: f holds suit-flag bits, r the residue.
    // Honor singletons have {DC|D, 1}; honor quads have {DC, 1}.
    u8 fa = 0U, fb = 0U;
    int ra = 0, rb = 0;
    int na = 0;
    auto add_incomplete = [&](u8 f, int r, int n) {
        if (na == 0) {
            fa = f;
            ra = r;
            na = n;
        } else {
            fb = f;
            rb = r;
        }
    };
    if ((fm & kSuitComplete) == 0U) {
        add_incomplete(fm, rm, 1);
    }
    if ((fp & kSuitComplete) == 0U) {
        add_incomplete(fp, rp, 1);
    }
    if ((fs & kSuitComplete) == 0U) {
        add_incomplete(fs, rs, 1);
    }
    if (h1 != 0) {
        add_incomplete(static_cast<u8>(kSuitOneDraw | kSuitOneDiscardComplete), 1, h1);
    }
    if (h4 != 0) {
        add_incomplete(static_cast<u8>(kSuitOneDiscardComplete), 1, h4);
    }

    if (incomp == 1) {
        // Case A: discard and wait in the sole incomplete group.
        if ((fa & kSuitOneDiscardOneDraw) != 0U && base_pairs == 1) {
            return false;
        }
        // Case B1: discard from A, wait in a complete group. Complete suits
        // have residue 0; count-2 honors have residue 2 and the one-draw bit.
        if ((fa & kSuitOneDiscardComplete) != 0U) {
            const bool suit_wait = (((fm & kSuitComplete) != 0U && (fm & kSuitOneDraw) != 0U) ||
                                    ((fp & kSuitComplete) != 0U && (fp & kSuitOneDraw) != 0U) ||
                                    ((fs & kSuitComplete) != 0U && (fs & kSuitOneDraw) != 0U));
            if ((base_pairs == 1 && suit_wait) || (h2 != 0 && base_pairs == 2)) {
                return false;
            }
        }
        // Case B2: discard from a count-3 honor (complete after discard),
        // wait in A. A complete suit can never be complete after a discard.
        if (h3 != 0 && (fa & kSuitOneDraw) != 0U) {
            if ((ra == 0 && base_pairs == 0) || (ra == 2 && base_pairs == 1)) {
                return false;
            }
        }
        return true;
    }

    // incomp == 2: only a cross-group discard can leave the hand tenpai.
    const bool distinct = (na > 1) || (fb != 0U);
    auto case_b = [base_pairs](u8 fg, int rg, u8 fh, int rh) {
        if ((fg & kSuitOneDiscardComplete) == 0U || (fh & kSuitOneDraw) == 0U) {
            return false;
        }
        const int after_g = (rg + 2) % 3;
        const int pairs_after = base_pairs - ((rg == 2) ? 1 : 0) + ((after_g == 2) ? 1 : 0) -
                                ((rh == 2) ? 1 : 0) + ((rh == 1) ? 1 : 0);
        return pairs_after == 1;
    };
    if (distinct && (case_b(fa, ra, fb, rb) || case_b(fb, rb, fa, ra))) {
        return false;
    }
    return true;
}

// True when the suit words hold no rank 2..8 tile, i.e. the hand could be a
// thirteen-orphans shape and must use the reference wait evaluation.
H3SIM_HD H3SIM_INLINE bool fast_kokushi_candidate(u32 hm, u32 hp, u32 hs) {
    return ((hm | hp | hs) & 0x00FFFFF8U) == 0U;
}

H3SIM_HD H3SIM_INLINE u64 fast_can_win_slow(const Tables &tables, u32 hm, u32 hp, u32 hs, u32 hz,
                                            int base_heads, int bad_h, int pairs, u32 ok_mask) {
    // ok_mask bits: 0..2 = known[0..2], 3..5 = known_val[0..2]
    bool vm = ((ok_mask >> 3U) & 1U) != 0U;
    bool vp = ((ok_mask >> 4U) & 1U) != 0U;
    bool vs = ((ok_mask >> 5U) & 1U) != 0U;
    if ((ok_mask & 1U) == 0U) {
        vm = ldg_hand_melds(tables, suit_code_from_word(hm));
    }
    if ((ok_mask & 2U) == 0U) {
        vp = ldg_hand_melds(tables, suit_code_from_word(hp));
    }
    if ((ok_mask & 4U) == 0U) {
        vs = ldg_hand_melds(tables, suit_code_from_word(hs));
    }

    u64 out = 0ULL;
    const int bad_s = (!vm ? 1 : 0) + (!vp ? 1 : 0) + (!vs ? 1 : 0);
    if (bad_s + bad_h <= 1 && base_heads <= 2) {
        if (bad_h == 0) {
#ifdef __CUDA_ARCH__
#pragma unroll 1
#endif
            for (int s = 0; s < 3; ++s) {
                const bool other_ok = (s == 0) ? (vp && vs) : (s == 1) ? (vm && vs) : (vm && vp);
                if (!other_ok) {
                    continue;
                }
                const u32 w = (s == 0) ? hm : (s == 1) ? hp : hs;
                const u32 rem = mod3_small(w >> 27U);
                const u32 rem_next = (rem == 2U) ? 0U : (rem + 1U);
                if (rem_next == 1U) {
                    continue;
                }
                const int heads_after =
                        base_heads - (rem == 2U ? 1 : 0) + (rem_next == 2U ? 1 : 0);
                if (heads_after != 1) {
                    continue;
                }
                const int bc = suit_code_from_word(w);
                u32 p5 = 1U;
#ifdef __CUDA_ARCH__
#pragma unroll 1
#endif
                for (int r = 8; r >= 0; --r) {
                    if (((w >> static_cast<u32>(r * 3)) & 7U) < 4U &&
                        ldg_hand_melds(tables, bc + static_cast<int>(p5))) {
                        out |= 1ULL << static_cast<u32>(s * 9 + r);
                    }
                    p5 += p5 << 2U;
                }
            }
        }
        if (bad_s == 0) {
            const u32 hb0 = hz & 0x00049249U;
            const u32 hb1 = (hz >> 1U) & 0x00049249U;
            const u32 hb2 = (hz >> 2U) & 0x00049249U;
            if (bad_h == 1 && base_heads == 0) {
                const u32 single_h = hb0 & ~hb1 & ~hb2;
                if (single_h != 0U) {
                    out |= static_cast<u64>(pack7_step3(single_h)) << 27U;
                }
            } else if (bad_h == 0 && base_heads == 2) {
                out |= static_cast<u64>(pack7_step3(hb1 & ~hb0)) << 27U;
            }
        }
    }

    if (pairs == 6) {
        const u32 s_m = pack9_step3((hm & ~(hm >> 1U) & ~(hm >> 2U)) & 0x01249249U);
        const u32 s_p = pack9_step3((hp & ~(hp >> 1U) & ~(hp >> 2U)) & 0x01249249U);
        const u32 s_s = pack9_step3((hs & ~(hs >> 1U) & ~(hs >> 2U)) & 0x01249249U);
        const u32 s_z = pack7_step3((hz & ~(hz >> 1U) & ~(hz >> 2U)) & 0x00049249U);
        out |= static_cast<u64>(s_m) | (static_cast<u64>(s_p) << 9U) |
               (static_cast<u64>(s_s) << 18U) | (static_cast<u64>(s_z) << 27U);
    }

    return out;
}

H3SIM_HD H3SIM_INLINE u64 fast_can_win_mask(const Tables &tables, u32 hm, u32 hp, u32 hs, u32 hz) {
    const u32 hb0 = hz & 0x00049249U;
    const u32 hb1 = (hz >> 1U) & 0x00049249U;
    const u32 hb2 = (hz >> 2U) & 0x00049249U;
    const int bad_h = popcnt32((hb0 & ~hb1) | hb2);
    const int h_heads = popcnt32(hb1 & ~hb0);

    const u32 rm = mod3_small(hm >> 27U);
    const u32 rp = mod3_small(hp >> 27U);
    const u32 rs = mod3_small(hs >> 27U);
    const int base_heads = h_heads + (rm == 2U ? 1 : 0) + (rp == 2U ? 1 : 0) + (rs == 2U ? 1 : 0);

    bool vm = false;
    bool vp = false;
    bool vs = false;
    const bool km = fast_suit_melds_known(hm, vm);
    const bool kp = fast_suit_melds_known(hp, vp);
    const bool ks = fast_suit_melds_known(hs, vs);
    const int guar_bad =
            bad_h + ((km && !vm) ? 1 : 0) + ((kp && !vp) ? 1 : 0) + ((ks && !vs) ? 1 : 0);

    const u32 suit_pairs = ((~hm & (hm >> 1U)) & 0x01249249U) |
                           (((~hp & (hp >> 1U)) & 0x01249249U) << 1U) |
                           (((~hs & (hs >> 1U)) & 0x01249249U) << 2U);
    const int pairs = h_heads + popcnt32(suit_pairs);

    if ((guar_bad > 1 || base_heads > 2) && pairs < 6) {
        return 0ULL;
    }
    const u32 ok_mask = (km ? 1U : 0U) | (kp ? 2U : 0U) | (ks ? 4U : 0U) | (vm ? 8U : 0U) |
                        (vp ? 16U : 0U) | (vs ? 32U : 0U);
    return fast_can_win_slow(tables, hm, hp, hs, hz, base_heads, bad_h, pairs, ok_mask);
}

} // namespace h3sim::fast
