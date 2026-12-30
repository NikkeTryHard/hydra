#pragma once

namespace mahcu {

namespace v72_detail {

MAHCU_HD inline bool is_green_face(int f) noexcept {
    // Ryuuiisou green tiles: 2s(19), 3s(20), 4s(21), 6s(23), 8s(25), Hatsu(32).
    return f == 19 || f == 20 || f == 21 || f == 23 || f == 25 || f == 32;
}

MAHCU_HD inline int permute_face_s3(int face, int perm_id) noexcept {
    if (face < 0 || face >= 27 || perm_id <= 0 || perm_id >= 6) {
        return face;
    }
    const int s = face / 9;
    const int r = face % 9;
    return kS3SuitPerm[perm_id][s] * 9 + r;
}

MAHCU_HD inline int permute_tile37_s3(int tile37, int perm_id) noexcept {
    if (perm_id <= 0 || perm_id >= 6) {
        return tile37;
    }
    if (tile37 >= 0 && tile37 < 27) {
        return permute_face_s3(tile37, perm_id);
    }
    if (tile37 >= 34 && tile37 <= 36) {
        return 34 + kS3SuitPerm[perm_id][tile37 - 34];
    }
    return tile37;
}

MAHCU_HD inline PublicEventV72 make_pub_event(
    u32 rel_seat,
    u32 kind,
    u32 tile37,
    u32 post_riichi,
    u32 turn_bucket,
    u32 meld_tile_lo
) noexcept {
    PublicEventV72 ev{};
    ev.rel_seat = rel_seat & 3U;
    ev.kind = kind & 15U;
    ev.tile37 = tile37 & 63U;
    ev.post_riichi = post_riichi & 1U;
    ev.turn_bucket = turn_bucket & 7U;
    ev.meld_tile_lo = meld_tile_lo & 63U;
    ev.reserved = 0U;
    return ev;
}

MAHCU_HD inline int dora_next_face(int ind_face) noexcept {
    if (ind_face < 0 || ind_face >= kTileTypes) {
        return 0;
    }
    if (ind_face < 27) {
        return (ind_face / 9) * 9 + ((ind_face % 9) + 1) % 9;
    }
    if (ind_face < 31) {
        return 27 + ((ind_face - 27 + 1) % 4);
    }
    return 31 + ((ind_face - 31 + 1) % 3);
}

MAHCU_HD inline float bf16_bits_to_float(u16 b) noexcept {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(static_cast<u32>(b) << 16U);
#else
    const u32 bits = static_cast<u32>(b) << 16U;
    float out = 0.0F;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

MAHCU_HD inline int popcnt64_v72(u64 x) noexcept {
#if defined(__CUDA_ARCH__)
    return __popcll(static_cast<unsigned long long>(x));
#else
    return __builtin_popcountll(static_cast<unsigned long long>(x));
#endif
}

MAHCU_HD inline int ceil100(int x) noexcept {
    return ((x + 99) / 100) * 100;
}

// Discrete Riichi Mahjong score thresholds grade in {0..13}.
// Written as an unrolled immediate comparison ladder so nvcc keeps STACK: 0 (no local array spill).
MAHCU_HD inline int ron_pass_grade(int req, bool is_dealer) noexcept {
    if (req <= 0) {
        return 0;
    }
    if (is_dealer) {
        if (req <= 1500) {
            return 1;
        }
        if (req <= 2900) {
            return 2;
        }
        if (req <= 4800) {
            return 3;
        }
        if (req <= 5800) {
            return 4;
        }
        if (req <= 7700) {
            return 5;
        }
        if (req <= 9600) {
            return 6;
        }
        if (req <= 12000) {
            return 7;
        }
        if (req <= 18000) {
            return 8;
        }
        if (req <= 24000) {
            return 9;
        }
        if (req <= 36000) {
            return 10;
        }
        if (req <= 48000) {
            return 11;
        }
        if (req <= 96000) {
            return 12;
        }
        return 13;
    }
    if (req <= 1000) {
        return 1;
    }
    if (req <= 2000) {
        return 2;
    }
    if (req <= 3200) {
        return 3;
    }
    if (req <= 3900) {
        return 4;
    }
    if (req <= 5200) {
        return 5;
    }
    if (req <= 6400) {
        return 6;
    }
    if (req <= 8000) {
        return 7;
    }
    if (req <= 12000) {
        return 8;
    }
    if (req <= 16000) {
        return 9;
    }
    if (req <= 24000) {
        return 10;
    }
    if (req <= 32000) {
        return 11;
    }
    if (req <= 64000) {
        return 12;
    }
    return 13;
}

MAHCU_HD inline int tsumo_net_swing(
    int basic_pts,
    bool is_dealer_w,
    bool is_dealer_o,
    int kyotaku,
    int honba
) noexcept {
    const int c1 = ceil100(basic_pts);
    const int c2 = ceil100(2 * basic_pts);
    const int base = is_dealer_w ? (4 * c2) : (is_dealer_o ? (2 * c2 + 2 * c1) : (c2 + 3 * c1));
    return base + kyotaku * 1000 + 400 * honba;
}

MAHCU_HD inline int tsumo_pass_grade(
    int gap,
    bool is_dealer_w,
    bool is_dealer_o,
    int kyotaku,
    int honba
) noexcept {
    if (gap <= 0) {
        return 0;
    }
    const int need = gap - kyotaku * 1000 - 400 * honba;
    if (is_dealer_w) {
        if (need <= 2000)
            return 1;
        if (need <= 4000)
            return 2;
        if (need <= 6400)
            return 3;
        if (need <= 8000)
            return 4;
        if (need <= 10400)
            return 5;
        if (need <= 12800)
            return 6;
        if (need <= 16000)
            return 7;
        if (need <= 24000)
            return 8;
        if (need <= 32000)
            return 9;
        if (need <= 48000)
            return 10;
        if (need <= 64000)
            return 11;
        if (need <= 128000)
            return 12;
        return 13;
    }
    if (is_dealer_o) {
        if (need <= 1600)
            return 1;
        if (need <= 3000)
            return 2;
        if (need <= 4800)
            return 3;
        if (need <= 6000)
            return 4;
        if (need <= 7800)
            return 5;
        if (need <= 9600)
            return 6;
        if (need <= 12000)
            return 7;
        if (need <= 18000)
            return 8;
        if (need <= 24000)
            return 9;
        if (need <= 36000)
            return 10;
        if (need <= 48000)
            return 11;
        if (need <= 96000)
            return 12;
        return 13;
    }
    if (need <= 1400)
        return 1;
    if (need <= 2500)
        return 2;
    if (need <= 4000)
        return 3;
    if (need <= 5000)
        return 4;
    if (need <= 6500)
        return 5;
    if (need <= 8000)
        return 6;
    if (need <= 10000)
        return 7;
    if (need <= 15000)
        return 8;
    if (need <= 20000)
        return 9;
    if (need <= 30000)
        return 10;
    if (need <= 40000)
        return 11;
    if (need <= 80000)
        return 12;
    return 13;
}

struct ScoreLadderGrades {
    int by_direct_ron = 0;
    int by_other_ron = 0;
    int by_tsumo = 0;
    int passed_by_ron = 0;
    int passed_by_tsumo = 0;
};

MAHCU_HD inline ScoreLadderGrades compute_score_ladder(
    const i32 score[kPlayers],
    const i8 init_wind[kPlayers],
    int dealer,
    int kyotaku,
    int honba,
    int hero,
    int op
) noexcept {
    ScoreLadderGrades g{};
    const int s_hero = static_cast<int>(score[hero]) * 100;
    const int s_op = static_cast<int>(score[op]) * 100;
    const bool d_hero = (hero == dealer);
    const bool d_op = (op == dealer);

    const int tb_ho = (init_wind[hero] < init_wind[op]) ? 0 : 100;
    const int gap_ho = s_op - s_hero + tb_ho;
    if (gap_ho > 0) {
        const int rem_dir = gap_ho - kyotaku * 1000 - 2 * honba * 300;
        const int req_dir = (rem_dir > 0) ? ((rem_dir + 1) / 2) : 1;
        g.by_direct_ron = ron_pass_grade(req_dir, d_hero);

        const int rem_oth = gap_ho - kyotaku * 1000 - honba * 300;
        const int req_oth = (rem_oth > 0) ? rem_oth : 1;
        g.by_other_ron = ron_pass_grade(req_oth, d_hero);

        g.by_tsumo = tsumo_pass_grade(gap_ho, d_hero, d_op, kyotaku, honba);
    }

    const int tb_oh = (init_wind[op] < init_wind[hero]) ? 0 : 100;
    const int gap_oh = s_hero - s_op + tb_oh;
    if (gap_oh > 0) {
        const int rem_oth_oh = gap_oh - kyotaku * 1000 - honba * 300;
        const int req_oth_oh = (rem_oth_oh > 0) ? rem_oth_oh : 1;
        g.passed_by_ron = ron_pass_grade(req_oth_oh, d_op);
        g.passed_by_tsumo = tsumo_pass_grade(gap_oh, d_op, d_hero, kyotaku, honba);
    }
    return g;
}

MAHCU_HD inline int seat_rank_exact(
    const i32 score[kPlayers],
    const i8 init_wind[kPlayers],
    int seat
) noexcept {
    int r = 0;
    const i32 s_me = score[seat];
    const i8 w_me = init_wind[seat];
    for (int q = 0; q < kPlayers; ++q) {
        if (q == seat) {
            continue;
        }
        const i32 s_q = score[q];
        const i8 w_q = init_wind[q];
        if (s_q > s_me || (s_q == s_me && (w_q < w_me || (w_q == w_me && q < seat)))) {
            ++r;
        }
    }
    return r;
}

// Zero-stack exact equivalent of `config.enable_pao && pao_info(state, actor, config).active`
// operating strictly on a player's 4 meld words (shared by CPU, CUDA State, and CUDA FastBatch).
MAHCU_HD inline bool v72_pao_active_from_melds(
    const u16* melds,
    int meld_count,
    const RuleConfig& config
) noexcept {
    if (!config.enable_pao) {
        return false;
    }
    u32 dragon_mask = 0U;
    u32 wind_mask = 0U;
    int last_dragon_slot = -1;
    int last_wind_slot = -1;
    int kan_count = 0;
    int last_kan_slot = -1;
    for (int slot = 0; slot < kMaxMelds; ++slot) {
        if (slot >= meld_count) {
            break;
        }
        const u16 meld = melds[slot];
        if (meld_is_empty(meld)) {
            continue;
        }
        const int target = meld_target_type(meld);
        if (target >= 31 && target <= 33) {
            dragon_mask |= 1U << static_cast<u32>(target - 31);
            last_dragon_slot = slot;
        } else if (target >= 27 && target <= 30) {
            wind_mask |= 1U << static_cast<u32>(target - 27);
            last_wind_slot = slot;
        }
        if (meld_is_kan(meld)) {
            ++kan_count;
            last_kan_slot = slot;
        }
    }
    const bool big_three_dragons = (dragon_mask == 7U);
    const bool big_four_winds = (wind_mask == 15U);
    const bool four_kans = config.enable_suukantsu_pao && (kan_count == kMaxMelds);
    int last_index = -1;
    if (big_three_dragons) {
        last_index = last_dragon_slot;
    } else if (big_four_winds) {
        last_index = last_wind_slot;
    } else if (four_kans) {
        last_index = last_kan_slot;
    }
    if (last_index < 0) {
        return false;
    }
    const u16 confirming = melds[last_index];
    const int act = meld_action(confirming);
    const int src = meld_src(confirming);
    return act == kActionPon || act == kActionPonRed || act == kActionOpenKan ||
        (is_self_kan_action(act) && src != 0);
}

// Zero-stack 34-bit Kokushi wait mask from SWAR-packed 13-tile concealed hand words.
MAHCU_HD inline u64 v72_kokushi_wait_mask(u32 hm, u32 hp, u32 hs, u32 hz) noexcept {
    if (!swar::fast_kokushi_candidate(hm, hp, hs)) {
        return 0ULL;
    }
    int present = 0;
    int pairs = 0;
    int total = 0;
    int missing_face = -1;
    auto acc = [&](u32 c, int face) {
        total += static_cast<int>(c);
        if (c > 0U) {
            ++present;
            if (c == 2U) {
                ++pairs;
            }
        } else {
            missing_face = face;
        }
    };
    acc(hm & 7U, 0);
    acc((hm >> 24U) & 7U, 8);
    acc(hp & 7U, 9);
    acc((hp >> 24U) & 7U, 17);
    acc(hs & 7U, 18);
    acc((hs >> 24U) & 7U, 26);
    acc(hz & 7U, 27);
    acc((hz >> 3U) & 7U, 28);
    acc((hz >> 6U) & 7U, 29);
    acc((hz >> 9U) & 7U, 30);
    acc((hz >> 12U) & 7U, 31);
    acc((hz >> 15U) & 7U, 32);
    acc((hz >> 18U) & 7U, 33);
    if (total != 13) {
        return 0ULL;
    }
    if (present == 13) {
        return (1ULL << 0U) | (1ULL << 8U) | (1ULL << 9U) | (1ULL << 17U) | (1ULL << 18U) |
            (1ULL << 26U) | (0x7FULL << 27U);
    }
    if (present == 12 && pairs == 1 && missing_face >= 0) {
        return 1ULL << static_cast<u32>(missing_face);
    }
    return 0ULL;
}

// Exact 34-bit structural wait mask for a (3n+1)-tile red-aware hand (standard + chiitoi + kokushi).
MAHCU_HD inline u64 v72_wait_mask_13(
    const Tables& tables,
    const i8 hand37_13[kTileTypesWithRed],
    int meld_count
) noexcept {
    u32 hm = 0U;
    u32 hp = 0U;
    u32 hs = 0U;
    u32 hz = 0U;
    int tot = 0;
    if (!swar::pack_hand37(hand37_13, hm, hp, hs, hz, tot)) {
        return 0ULL;
    }
    if (tot != 1 && tot != 4 && tot != 7 && tot != 10 && tot != 13) {
        return 0ULL;
    }
    u64 wm = swar::fast_can_win_mask(tables, hm, hp, hs, hz);
    if (meld_count == 0) {
        wm |= v72_kokushi_wait_mask(hm, hp, hs, hz);
    }
    return wm;
}

// Adds a player's melds (Chi=+1 each, Pon=+3, Open/Added/Closed Kan=+4) into face34[34].
MAHCU_HD inline void v72_add_melds_face34(
    const u16* melds,
    int meld_count,
    int face34[kTileTypes]
) noexcept {
    for (int m = 0; m < kMaxMelds; ++m) {
        if (m >= meld_count) {
            break;
        }
        const u16 mw = melds[m];
        if (meld_is_empty(mw)) {
            continue;
        }
        const int tf = meld_target_type(mw);
        if (meld_is_chi(mw)) {
            const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
            ++face34[lo];
            ++face34[lo + 1];
            ++face34[lo + 2];
        } else if (tf >= 0 && tf < kTileTypes) {
            face34[tf] += meld_is_kan(mw) ? 4 : 3;
        }
    }
}

}  // namespace v72_detail

}  // namespace mahcu
