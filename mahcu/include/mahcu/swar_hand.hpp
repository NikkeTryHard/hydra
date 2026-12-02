// Device-safe SWAR hand evaluation shared by the reference hand queries and the
// fast CUDA kernels.
//
// A packed hand is four u32 words: three suit words (9 ranks x 3-bit folded
// counts in bits 0..26, suit tile sum in bits 27..31) and one honor word
// (7 honors x 3-bit counts in bits 0..20; higher bits are ignored). Red fives
// are folded into their type count before packing.
//
// Everything here is pure arithmetic over `Tables`, so it can be included by
// the host/device reference code (`hand.hpp`) without pulling any CUDA header
// or fast-batch layout into `mahcu/include`. The fast kernels include the same
// definitions through `fast_hand.hpp`, so the two paths cannot drift.
#pragma once

#include "mahcu/common.hpp"
#include "mahcu/tables.hpp"

namespace mahcu::swar {

MAHCU_HD MAHCU_INLINE u32 table_ldg(const u32 *ptr) {
#ifdef __CUDA_ARCH__
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

MAHCU_HD MAHCU_INLINE u8 table_ldg_u8(const u8 *ptr) {
#ifdef __CUDA_ARCH__
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

MAHCU_HD MAHCU_INLINE int popcnt32(u32 x) {
#ifdef __CUDA_ARCH__
    return __popc(x);
#else
    return __builtin_popcount(x);
#endif
}

// Fast `x % 3` for 0 <= x <= 15 via a 32-bit lookup constant (2 bits per value).
MAHCU_HD MAHCU_INLINE u32 mod3_small(u32 x) {
    return (0x24924924U >> (x * 2U)) & 3U;
}

// Pack bits at positions 0, 3, 6, 9, 12, 15, 18, 21, 24 into bits 0..8.
MAHCU_HD MAHCU_INLINE u32 pack9_step3(u32 x) {
    const u32 t = x | (x >> 2U) | (x >> 4U);
    return (t & 0x7U) | ((t >> 6U) & 0x38U) | ((t >> 12U) & 0x1C0U);
}

// Pack bits at positions 0, 3, 6, 9, 12, 15, 18 into bits 0..6.
MAHCU_HD MAHCU_INLINE u32 pack7_step3(u32 x) {
    const u32 t = x | (x >> 2U) | (x >> 4U);
    return (t & 0x7U) | ((t >> 6U) & 0x38U) | ((t >> 12U) & 0x40U);
}

MAHCU_HD MAHCU_INLINE int suit_code_from_word(u32 w) {
    int c = 0;
#ifdef __CUDA_ARCH__
#pragma unroll 1
#endif
    for (int r = 0; r < 9; ++r) {
        c = c * 5 + static_cast<int>((w >> static_cast<u32>(r * 3)) & 7U);
    }
    return c;
}

MAHCU_HD MAHCU_INLINE bool ldg_hand_melds(const Tables &tables, int code) {
    const u32 c = static_cast<u32>(code);
    return ((table_ldg(tables.hand_bits + (c >> 5U)) >> (c & 31U)) & 1U) != 0U;
}

MAHCU_HD MAHCU_INLINE u8 ldg_suit_flags(const Tables &tables, int code) {
    const u32 c = static_cast<u32>(code);
    return static_cast<u8>((table_ldg_u8(tables.suit_flags + (c >> 1U)) >> ((c & 1U) * 4U)) & 0xFU);
}

// Fast exact branchless check for trivial suit sizes (sum == 0, sum % 3 == 1,
// sum == 2, sum == 3). Returns true if `result` is known without probing `hand_bits`.
MAHCU_HD MAHCU_INLINE bool fast_suit_melds_known(u32 w, bool &result) {
    const u32 s = w >> 27U;
    const u32 b0 = w & 0x01249249U;
    const u32 b1 = (w >> 1U) & 0x01249249U;
    const bool is0 = (s == 0U);
    const bool rem1 = (mod3_small(s) == 1U);
    const bool is2 = (s == 2U);
    const bool is3 = (s == 3U);
    const bool ok2 = (~b0 & b1) != 0U;
    const bool ok3 = (((b0 & b1) | (b0 & (b0 >> 3U) & (b0 >> 6U))) != 0U);
    result = is0 || (is2 && ok2) || (is3 && ok3);
    return is0 || rem1 || is2 || is3;
}

// True when the suit words hold no rank 2..8 tile, i.e. the hand could be a
// thirteen-orphans shape and must use the reference wait evaluation.
MAHCU_HD MAHCU_INLINE bool fast_kokushi_candidate(u32 hm, u32 hp, u32 hs) {
    return ((hm | hp | hs) & 0x00FFFFF8U) == 0U;
}

// Fold a 37-face red-aware hand into the four packed words and its tile total.
// Red fives count toward their type, exactly like `hand_to_34`.
//
// Returns false when the counts are not a hand any deal can produce: a face
// outside 0..4, a red five outside 0..1, or a suit holding more than 14 tiles.
// The packed words are then meaningless, and every SWAR caller must fall back
// to the exact reference query instead of probing the tables with them. This is
// what keeps an illegal discard - which hands the engine a `-1` copy of a tile
// it never held - from turning into an out-of-range suit code.
MAHCU_HD MAHCU_INLINE bool pack_hand37(const i8 *hand37, u32 &hm, u32 &hp, u32 &hs, u32 &hz,
                                       int &tot) {
    u32 words[3] = {0U, 0U, 0U};
    int sum = 0;
    bool valid = true;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int g = 0; g < 3; ++g) {
        u32 w = 0U;
        int s = 0;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
        for (int r = 0; r < 9; ++r) {
            const int plain = static_cast<int>(hand37[g * 9 + r]);
            const int red = r == 4 ? static_cast<int>(hand37[34 + g]) : 0;
            // A red five of this suit doubles the same face.
            const int count = plain + red;
            valid = valid && plain >= 0 && plain <= 4 && red >= 0 && red <= 1 && count <= 4;
            // Never shift a negative (or too wide) count into the packed word.
            w |= static_cast<u32>(count >= 0 && count <= 7 ? count : 0) << static_cast<u32>(r * 3);
            s += count;
        }
        valid = valid && s >= 0 && s <= 14;
        // The 27-bit suit words carry their own tile count above bit 26.
        words[g] = w | (static_cast<u32>(s) << 27U);
        sum += s;
    }
    u32 wz = 0U;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int h = 0; h < 7; ++h) {
        const int count = static_cast<int>(hand37[27 + h]);
        valid = valid && count >= 0 && count <= 4;
        wz |= static_cast<u32>(count >= 0 && count <= 7 ? count : 0) << static_cast<u32>(h * 3);
        sum += count;
    }
    hm = words[0];
    hp = words[1];
    hs = words[2];
    hz = wz;
    tot = sum;
    return valid;
}

// `kUnroll` lets a caller with spare registers let the nine independent
// `hands_melds` probes of a suit pipeline instead of serialising them. The hot
// and observe kernels must stay at 48 registers, so they keep the default
// `#pragma unroll 1` form.
template <bool kUnroll = false>
MAHCU_HD MAHCU_INLINE u64 fast_can_win_slow(const Tables &tables, u32 hm, u32 hp, u32 hs, u32 hz,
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
#pragma unroll(kUnroll ? 3 : 1)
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
#pragma unroll(kUnroll ? 9 : 1)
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

template <bool kUnroll = false>
MAHCU_HD MAHCU_INLINE u64 fast_can_win_mask(const Tables &tables, u32 hm, u32 hp, u32 hs, u32 hz) {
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
    return fast_can_win_slow<kUnroll>(tables, hm, hp, hs, hz, base_heads, bad_h, pairs, ok_mask);
}

// Exact proof that no discard of a concealed 14-tile hand leaves it tenpai.
// Mirrors hand_discard_tenpai_all's group algebra, using the four suit-flag
// bits (complete, one-draw, discard-to-complete, discard-to-one-draw) and the
// per-count honor buckets. False means "cannot prove", so callers must fall
// back to the reference riichi check; true is never a false negative.
MAHCU_HD MAHCU_INLINE bool fast_prove_not_riichi(const Tables &tables, u32 hm, u32 hp, u32 hs,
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
    u8 fa = 0U;
    u8 fb = 0U;
    int ra = 0;
    int rb = 0;
    int na = 0;
    auto add_incomplete = [&](u8 f, int r, int n) {
        if (na == 0) {
            fa = f;
            ra = r;
            na = n;
            if (n > 1) {
                fb = f;
                rb = r;
            }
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
        // Case B1: discard from A (leaving it complete), wait in a complete
        // residue-2 group (a count-2 honor or a complete suit with one-draw,
        // which drops one pair to become residue 0). Discarding from A adds a
        // pair when ra == 0 (0 -> 2) and preserves pairs when ra == 1 (1 -> 0).
        if ((fa & kSuitOneDiscardComplete) != 0U) {
            const bool suit_wait = (((fm & kSuitComplete) != 0U && (fm & kSuitOneDraw) != 0U) ||
                                    ((fp & kSuitComplete) != 0U && (fp & kSuitOneDraw) != 0U) ||
                                    ((fs & kSuitComplete) != 0U && (fs & kSuitOneDraw) != 0U));
            if ((suit_wait || h2 != 0) &&
                ((ra == 0 && base_pairs == 1) || (ra == 1 && base_pairs == 2))) {
                return false;
            }
        }
        // Case B2: discard from a complete residue-0 group (a count-3 honor or
        // a complete suit that stays complete after a discard, e.g. 111m ->
        // 11m), wait in A. Discarding adds one pair (0 -> 2), so A must drop
        // one pair on draw (ra == 2 -> 0) and base_pairs must be 1.
        const bool suit_dc =
                (((fm & kSuitComplete) != 0U && (fm & kSuitOneDiscardComplete) != 0U) ||
                 ((fp & kSuitComplete) != 0U && (fp & kSuitOneDiscardComplete) != 0U) ||
                 ((fs & kSuitComplete) != 0U && (fs & kSuitOneDiscardComplete) != 0U));
        return (h3 == 0 && !suit_dc) || (fa & kSuitOneDraw) == 0U || ra != 2 || base_pairs != 1;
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
    return !(distinct && (case_b(fa, ra, fb, rb) || case_b(fb, rb, fa, ra)));
}

} // namespace mahcu::swar
