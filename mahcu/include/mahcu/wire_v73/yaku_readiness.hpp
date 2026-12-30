#pragma once

namespace mahcu {

// O(1) table-backed winning-hand shanten clamp for YakuDist16V73 (Wave-3 Audit #3, <100 cycles,
// STACK: 0): eliminates the disconnected-simples bad-tile bug where 14 disconnected simples gave
// tanyao=0 and open_yaku_readiness=1.0, while keeping raw compute_yaku_dist16_v73 backwards-compat.
MAHCU_HD MAHCU_V73_INLINE void clamp_yaku_dist_to_shanten_v73(
    YakuDist16V73& yd,
    const Tables& tables,
    const i8* hand37,
    const u16* melds,
    int meld_count,
    int base_sh
) noexcept {
    const int mc = clamp_int(meld_count, 0, kMaxMelds);
    const int tsets = clamp_int(4 - mc, 0, 4);
    int c0 = 0;
    int c1 = 0;
    int c2 = 0;
    int c3 = static_cast<int>(kSuitCodeCount);
    int t0 = 0;
    int t1 = 0;
    int t2 = 0;
    for (int f = 0; f < kTileTypes; ++f) {
        const int c = clamp_int(stage2b_detail::h37_face_cnt(hand37, f), 0, 4);
        if (c <= 0) {
            continue;
        }
        if (f < 9) {
            const int pw = c * pow5(f);
            c0 += pw;
            if (f >= 1 && f <= 7) {
                t0 += pw;
            }
        } else if (f < 18) {
            const int r = f - 9;
            const int pw = c * pow5(r);
            c1 += pw;
            if (r >= 1 && r <= 7) {
                t1 += pw;
            }
        } else if (f < 27) {
            const int r = f - 18;
            const int pw = c * pow5(r);
            c2 += pw;
            if (r >= 1 && r <= 7) {
                t2 += pw;
            }
        } else {
            c3 += c * pow5(f - 27 + 2);
        }
    }
    const auto dp0 = stage2b_detail::unpack_dp32(shanten_word(tables, c0));
    const auto dp1 = stage2b_detail::unpack_dp32(shanten_word(tables, c1));
    const auto dp2 = stage2b_detail::unpack_dp32(shanten_word(tables, c2));
    const auto dp3 = stage2b_detail::unpack_dp32(shanten_word(tables, c3));

    int eff_sh = base_sh;
    if (eff_sh < 0) {
        const auto dp01 = stage2b_detail::merge_dp32(dp0, dp1);
        const auto dp23 = stage2b_detail::merge_dp32(dp2, dp3);
        eff_sh = stage2b_detail::combine_dp32(dp01, dp23, tsets) - 1;
    }
    const u8 sh_floor = static_cast<u8>(clamp_int(eff_sh, 0, 6));

    auto raise_to = [](u8& field, u8 floor_v) noexcept {
        if (field < 6U && floor_v > field) {
            field = floor_v;
        }
    };

    // Exact O(1) Tanyao winning-hand distance via terminal-stripped suit codes (3 table lookups).
    if (yd.tanyao < 6U) {
        const auto dt0 = stage2b_detail::unpack_dp32(shanten_word(tables, t0));
        const auto dt1 = stage2b_detail::unpack_dp32(shanten_word(tables, t1));
        const auto dt2 = stage2b_detail::unpack_dp32(shanten_word(tables, t2));
        const int d_tan =
            stage2b_detail::combine_dp32(stage2b_detail::merge_dp32(dt0, dt1), dt2, tsets) - 1;
        raise_to(yd.tanyao, static_cast<u8>(clamp_int(d_tan, 0, 6)));
    }

    // Exact O(1) Honitsu & Chinitsu winning-hand distance across valid single-suit masks.
    if (yd.honitsu < 6U || yd.chinitsu < 6U) {
        const v73_detail::MeldSummaryV73 ms =
            v73_detail::summarize_melds_v73(melds, mc, 0, 0, nullptr, false);
        int best_hon = 6;
        int best_chi = 6;
        for (int s = 0; s < 3; ++s) {
            const u32 sbit = 1U << static_cast<u32>(s);
            if ((ms.suit_mask & ~sbit) != 0U) {
                continue;
            }
            const auto& dps = (s == 0) ? dp0 : ((s == 1) ? dp1 : dp2);
            const int dh = stage2b_detail::combine_dp32(dps, dp3, tsets) - 1;
            if (dh < best_hon) {
                best_hon = dh;
            }
            if (!ms.has_honor) {
                const int dc =
                    static_cast<int>((dps.w1 >> static_cast<u32>(tsets * 6)) & 0x3FU) - 1;
                if (dc < best_chi) {
                    best_chi = dc;
                }
            }
        }
        raise_to(yd.honitsu, static_cast<u8>(clamp_int(best_hon, 0, 6)));
        raise_to(yd.chinitsu, static_cast<u8>(clamp_int(best_chi, 0, 6)));
    }

    // Floor whole-hand bad-tile families by overall winning-hand shanten (preserving 6U).
    // Subset yaku (yakuhai, ittsu, sanshoku, iipeikou, sanankou, shousangen) remain untouched so
    // an already-locked Yakuhai Pon or Ittsu on a 3-shanten hand still reports open_yaku_readiness=1.
    raise_to(yd.chanta, sh_floor);
    raise_to(yd.junchan, sh_floor);
    raise_to(yd.honroutou, sh_floor);
}

MAHCU_HD MAHCU_V73_INLINE float open_yaku_readiness_v73(const YakuDist16V73& d) noexcept {
    u8 best = d.yakuhai;
    if (d.tanyao < best) {
        best = d.tanyao;
    }
    if (d.toitoi < best) {
        best = d.toitoi;
    }
    if (d.sanankou < best) {
        best = d.sanankou;
    }
    if (d.sanshoku < best) {
        best = d.sanshoku;
    }
    if (d.ittsu < best) {
        best = d.ittsu;
    }
    if (d.chanta < best) {
        best = d.chanta;
    }
    if (d.junchan < best) {
        best = d.junchan;
    }
    if (d.honroutou < best) {
        best = d.honroutou;
    }
    if (d.honitsu < best) {
        best = d.honitsu;
    }
    if (d.chinitsu < best) {
        best = d.chinitsu;
    }
    if (d.shousangen < best) {
        best = d.shousangen;
    }
    return v73_detail::dist_to_open_ready(best);
}

MAHCU_HD MAHCU_V73_INLINE float menzen_yaku_readiness_v73(const YakuDist16V73& d) noexcept {
    float r = open_yaku_readiness_v73(d);
    const float r_pf = v73_detail::dist_to_open_ready(d.pinfu);
    const float r_ii = v73_detail::dist_to_open_ready(d.iipeikou);
    const float r_ct = v73_detail::dist_to_open_ready(d.chiitoi);
    const float r_kk = v73_detail::dist_to_open_ready(d.kokushi_yakuman);
    if (r_pf > r) {
        r = r_pf;
    }
    if (r_ii > r) {
        r = r_ii;
    }
    if (r_ct > r) {
        r = r_ct;
    }
    if (r_kk > r) {
        r = r_kk;
    }
    return r;
}

MAHCU_HD MAHCU_V73_INLINE int locked_yaku_han_v73(
    const YakuDist16V73& d,
    bool is_concealed
) noexcept {
    int han = static_cast<int>(d.locked_yakuhai_han);
    if (d.tanyao == 0U) {
        han += 1;
    }
    if (d.chinitsu == 0U) {
        han += is_concealed ? 6 : 5;
    } else if (d.honitsu == 0U) {
        han += is_concealed ? 3 : 2;
    }
    if (d.toitoi == 0U) {
        han += 2;
    }
    if (d.sanankou == 0U) {
        han += 2;
    }
    if (d.honroutou == 0U) {
        han += 2;
    } else if (d.junchan == 0U) {
        han += is_concealed ? 3 : 2;
    } else if (d.chanta == 0U) {
        han += is_concealed ? 2 : 1;
    }
    if (d.sanshoku == 0U) {
        han += is_concealed ? 2 : 1;
    }
    if (d.ittsu == 0U) {
        han += is_concealed ? 2 : 1;
    }
    if (d.shousangen == 0U) {
        han += 2;
    }
    if (is_concealed) {
        if (d.pinfu == 0U) {
            han += 1;
        }
        if (d.iipeikou == 0U) {
            han += 1;
        }
        if (d.chiitoi == 0U && han < 2) {
            han = 2;
        }
    }
    return han;
}

MAHCU_HD MAHCU_V73_INLINE int best_likely_yaku_han_v73(
    const YakuDist16V73& d,
    bool is_concealed
) noexcept {
    const int locked = locked_yaku_han_v73(d, is_concealed);
    if (locked > 0) {
        return locked;
    }
    int best = 0;
    auto consider = [&](u8 dist, int h) noexcept {
        if (dist <= 2U && h > best) {
            best = h;
        }
    };
    consider(d.yakuhai, 1);
    consider(d.tanyao, 1);
    consider(d.toitoi, 2);
    consider(d.sanankou, 2);
    consider(d.sanshoku, is_concealed ? 2 : 1);
    consider(d.ittsu, is_concealed ? 2 : 1);
    consider(d.chanta, is_concealed ? 2 : 1);
    consider(d.junchan, is_concealed ? 3 : 2);
    consider(d.honroutou, 2);
    consider(d.honitsu, is_concealed ? 3 : 2);
    consider(d.chinitsu, is_concealed ? 6 : 5);
    consider(d.shousangen, 4);
    if (is_concealed) {
        consider(d.pinfu, 1);
        consider(d.iipeikou, 1);
        consider(d.chiitoi, 2);
    }
    return best;
}

}  // namespace mahcu
