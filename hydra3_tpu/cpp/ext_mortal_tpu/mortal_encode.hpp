#pragma once

namespace hydra3::tpu_ext {
namespace detail {
inline bool eval_rule_based_agari(
    const State& st,
    const ExtractedState& e,
    const Tables* tables
) noexcept;

inline void apply_agari_guard_mask_if_needed(
    const State& st,
    const ExtractedState& e,
    const Tables& tables,
    u8* out_mask46
) noexcept;

template <typename Writer>
inline void encode_mortal_single_writer(
    const State& st,
    const Tables& tables,
    MortalThreadCache& cache,
    Writer& w,
    u8* out_mask46,
    bool at_kan_select,
    bool riichi_step2,
    bool apply_agari_guard_mask = false
) noexcept {
    ObsScratch& sm = cache.obs_scratch;
    extract_mortal_state(st, &tables, at_kan_select, false, sm, out_mask46);
    compute_discard_features(tables, sm);

    w.zero_all();
    emit_base_obs(st, sm, at_kan_select, w);
    run_sp_tables(sm.ext, tables, cache, w);

    if (riichi_step2) {
        const u64 rm = sm.ext.riichi_discard_aka_mask;
        for (int f = 0; f < 34; ++f) {
            const bool ok = (((rm >> static_cast<u32>(f)) & 1ULL) != 0ULL) ||
                (f == 4 && ((rm >> 34U) & 1ULL) != 0ULL) ||
                (f == 13 && ((rm >> 35U) & 1ULL) != 0ULL) ||
                (f == 22 && ((rm >> 36U) & 1ULL) != 0ULL);
            w.assign(874, f, ok ? 1.0F : 0.0F);
        }
        w.fill(878, 1.0F);
        w.fill(879, 0.0F);
        w.fill(885, 0.0F);
        w.fill(886, 0.0F);
        w.fill(887, 0.0F);
        w.fill(888, 0.0F);
        std::memset(out_mask46, 0, kMortalActSpace);
        for (int t = 0; t < 37; ++t) {
            if (((rm >> static_cast<u32>(t)) & 1ULL) != 0ULL) {
                out_mask46[t] = 1U;
            }
        }
    } else if (apply_agari_guard_mask && !at_kan_select) {
        apply_agari_guard_mask_if_needed(st, sm.ext, tables, out_mask46);
    }
    w.flush();
}

template <bool kNlc>
inline void encode_mortal_single_impl(
    const State& st,
    const Tables& tables,
    MortalThreadCache& cache,
    float* out_obs,
    u8* out_mask46,
    bool at_kan_select,
    bool riichi_step2,
    bool apply_agari_guard_mask = false
) noexcept {
    ObsWriter<kNlc> w{out_obs};
    encode_mortal_single_writer(
        st,
        tables,
        cache,
        w,
        out_mask46,
        at_kan_select,
        riichi_step2,
        apply_agari_guard_mask
    );
}

inline void encode_mortal_single_packed_impl(
    const State& st,
    const Tables& tables,
    MortalThreadCache& cache,
    u32* out_bin,
    float* out_cont,
    u8* out_mask46,
    bool at_kan_select,
    bool riichi_step2,
    bool apply_agari_guard_mask = false
) noexcept {
    ObsWriterPacked w{};
    w.out_bin = out_bin;
    w.out_cont = out_cont;
    encode_mortal_single_writer(
        st,
        tables,
        cache,
        w,
        out_mask46,
        at_kan_select,
        riichi_step2,
        apply_agari_guard_mask
    );
}

// Exact official Mortal 0308 rule_based_agari_guard (libriichi agent_helper.rs:272-368).
// Works identically with tables != nullptr (yaku_evaluate) OR tables == nullptr (cached MahCu yaku).
inline bool eval_rule_based_agari(
    const State& st,
    const ExtractedState& e,
    const Tables* tables
) noexcept {
    const bool is_all_last = (e.round_idx >= 7);
    const bool is_oya = (e.oya_rel == 0U);
    if (!is_all_last || is_oya || e.rank < 3U) {
        return true;
    }
    if (e.bakaze == 29U) {
        if (e.kyoku < 3U) {
            return true;
        }
    } else {
        if (e.scores_rel[0] < 30000 && e.scores_rel[1] < 30000 && e.scores_rel[2] < 30000 &&
            e.scores_rel[3] < 30000) {
            return true;
        }
    }

    const bool is_ron = ((e.flags & kMfCanRon) != 0U) && ((e.flags & kMfCanTsumo) == 0U);
    const int win_t37 =
        is_ron ? static_cast<int>(e.last_kawa_tile) : static_cast<int>(e.last_self_tsumo);
    const int win_f = (win_t37 >= 0) ? to_tile_type(win_t37) : 0;

    u8 full_cnt[34];
    u8 seen_copy[34];
    i8 dora_buf[34];
    for (int f = 0; f < 34; ++f) {
        full_cnt[f] =
            static_cast<u8>(swar_cnt(e.hm, e.hp, e.hs, e.hz, f) + ((is_ron && f == win_f) ? 1 : 0));
        seen_copy[f] = e.tiles_seen[f];
        dora_buf[f] = static_cast<i8>(e.dora_factor[f]);
    }
    for (int k = 0; k < static_cast<int>(e.n_ankans) && k < 4; ++k) {
        full_cnt[e.ankan_tiles[k]] = static_cast<u8>(full_cnt[e.ankan_tiles[k]] + 4U);
    }

    int opt_ura_fan = 0;
    if ((e.flags2 & kMf2RiichiAcc) != 0U) {
        int left_ura = static_cast<int>(e.n_dora_ind);
        for (int want = 4; want >= 1 && left_ura > 0; --want) {
            for (int f = 0; f < 34 && left_ura > 0; ++f) {
                if (static_cast<int>(full_cnt[f]) != want) {
                    continue;
                }
                const int ind_f = dora_prev(f);
                while (left_ura > 0 && seen_copy[ind_f] < 4U) {
                    ++seen_copy[ind_f];
                    ++dora_buf[f];
                    opt_ura_fan += want;
                    --left_ura;
                }
            }
        }
    }

    int fan = 0;
    int fu = 0;
    bool is_yak = false;
    if (tables != nullptr) {
        u32 hm = e.hm;
        u32 hp = e.hp;
        u32 hs = e.hs;
        u32 hz = e.hz;
        if (!is_ron && win_t37 >= 0) {
            swar_sub_t37(hm, hp, hs, hz, win_t37);
        }
        i8 h37_buf[37];
        swar_to_h37(hm, hp, hs, hz, h37_buf);
        const int mc = static_cast<int>((e.hz >> 24U) & 7U);
        const YakuValue yv = yaku_evaluate(
            *tables,
            h37_buf,
            e.melds,
            mc,
            win_t37,
            (e.flags2 & kMf2RiichiAcc) != 0U,
            is_ron,
            static_cast<int>(e.bakaze) - 27,
            static_cast<int>(e.jikaze) - 27,
            dora_buf,
            true,
            nullptr,
            false
        );
        fan = yv.fan;
        fu = yv.fu;
        is_yak = (fu == 0 && yv.has_yaku);
    } else {
        const int self = static_cast<int>(e.self_seat);
        const bool has_yaku = st.players.has_yaku[self][kWinCurrentTile];
        fu = static_cast<int>(st.players.fu[self][kWinCurrentTile]);
        fan = static_cast<int>(st.players.fan[self][kWinCurrentTile]);
        is_yak = (fu == 0 && has_yaku);
        if (!is_yak && (e.flags2 & kMf2RiichiAcc) != 0U) {
            int actual_ura_fan = 0;
            for (int d = 0; d < static_cast<int>(e.n_dora_ind) && d < kMaxDoraIndicators; ++d) {
                const int ui = static_cast<int>(st.round.ura_dora_indicators[d]);
                if (ui >= 0 && ui < 37) {
                    actual_ura_fan += static_cast<int>(full_cnt[dora_next(to_tile_type(ui))]);
                }
            }
            fan = fan - actual_ura_fan + opt_ura_fan;
        }
    }

    if (!is_yak) {
        if ((e.flags2 & kMf2IsIppatsu) != 0U && (e.flags2 & kMf2RiichiAcc) != 0U) {
            ++fan;
        }
        if ((e.flags2 & kMf2CanWRiichi) != 0U && (e.flags2 & kMf2RiichiAcc) != 0U) {
            ++fan;
        }
        if (is_ron) {
            if ((e.flags3 & kMf3RobbingKan) != 0U) {
                ++fan;
            } else if ((e.flags2 & kMf2IsHaitei) != 0U) {
                ++fan;
            }
        } else {
            if ((e.flags2 & kMf2CanAfterKan) != 0U) {
                ++fan;
            } else if ((e.flags2 & kMf2IsHaitei) != 0U) {
                ++fan;
            }
        }
    }

    MortalPoint mp = is_yak ? point_from_base(false, 8000 * ((fan > 0) ? fan : 1))
                            : point_calc(false, (fu > 0) ? fu : 30, (fan > 0) ? fan : 1);
    if ((e.flags3 & kMf3FirstTurnTenhou) != 0U && !is_ron) {
        mp = point_from_base(false, 8000);
    }

    i32 sc0 = e.scores_rel[0];
    i32 sc1 = e.scores_rel[1];
    i32 sc2 = e.scores_rel[2];
    i32 sc3 = e.scores_rel[3];
    const int kyo = static_cast<int>(e.kyotaku) * 1000;
    const int hnb = static_cast<int>(e.honba);
    if (is_ron) {
        const int tgt = static_cast<int>(e.target_rel & 3U);
        const int delta = mp.ron + hnb * 300;
        sc0 += mp.ron + kyo + hnb * 300;
        if (tgt == 0) {
            sc0 -= delta;
        } else if (tgt == 1) {
            sc1 -= delta;
        } else if (tgt == 2) {
            sc2 -= delta;
        } else {
            sc3 -= delta;
        }
    } else {
        const int oya = static_cast<int>(e.oya_rel);
        sc0 += mp.tsumo_total + kyo + hnb * 300;
        sc1 -= ((oya == 1) ? mp.tsumo_oya : mp.tsumo_ko) + hnb * 100;
        sc2 -= ((oya == 2) ? mp.tsumo_oya : mp.tsumo_ko) + hnb * 100;
        sc3 -= ((oya == 3) ? mp.tsumo_oya : mp.tsumo_ko) + hnb * 100;
    }
    if (sc0 < 30000 && sc1 < 30000 && sc2 < 30000 && sc3 < 30000) {
        return true;
    }
    int new_rk = 0;
    if (sc1 > sc0 || (sc1 == sc0 && e.init_wind_rel[1] < e.init_wind_rel[0])) {
        ++new_rk;
    }
    if (sc2 > sc0 || (sc2 == sc0 && e.init_wind_rel[2] < e.init_wind_rel[0])) {
        ++new_rk;
    }
    if (sc3 > sc0 || (sc3 == sc0 && e.init_wind_rel[3] < e.init_wind_rel[0])) {
        ++new_rk;
    }
    return new_rk < 3;
}

inline void apply_agari_guard_mask_if_needed(
    const State& st,
    const ExtractedState& e,
    const Tables& tables,
    u8* out_mask46
) noexcept {
    if (out_mask46[43] == 0U || e.round_idx < 7U || e.oya_rel == 0U || e.rank < 3U) {
        return;
    }
    if (!eval_rule_based_agari(st, e, &tables)) {
        bool has_alt = false;
        for (int k = 0; k < kMortalActSpace; ++k) {
            if (k != 43 && out_mask46[k] != 0U) {
                has_alt = true;
                break;
            }
        }
        if (has_alt) {
            out_mask46[43] = 0U;
        }
    }
}

inline u64 compute_riichi_discard_mask(const ExtractedState& e, const Tables* tables) noexcept {
    u64 rii_d = 0ULL;
    const int len_div3 = static_cast<int>(e.len_div3);
    if (tables != nullptr) {
        ShantenBase6 sb{};
        shanten_base_init(*tables, e.hm, e.hp, e.hs, e.hz, len_div3, sb);
        for (int t = 0; t < 37; ++t) {
            if (((e.discard_cand_aka_mask >> static_cast<u32>(t)) & 1ULL) == 0ULL) {
                continue;
            }
            const int f = to_tile_type(t);
            const int c = swar_cnt(e.hm, e.hp, e.hs, e.hz, f);
            if (c > 0 && shanten_inc_1tile(*tables, sb, f, c, -1, len_div3) <= 0) {
                rii_d |= (1ULL << static_cast<u32>(t));
            }
        }
    } else {
        for (int t = 0; t < 37; ++t) {
            if (((e.discard_cand_aka_mask >> static_cast<u32>(t)) & 1ULL) == 0ULL) {
                continue;
            }
            const int f = to_tile_type(t);
            if (swar_cnt(e.hm, e.hp, e.hs, e.hz, f) <= 0) {
                continue;
            }
            u32 tm = e.hm;
            u32 tp = e.hp;
            u32 ts = e.hs;
            u32 tz = e.hz;
            swar_add(tm, tp, ts, tz, f, -1);
            if (is_tenpai_no_tables(tm, tp, ts, tz, len_div3)) {
                rii_d |= (1ULL << static_cast<u32>(t));
            }
        }
    }
    return rii_d;
}
}  // namespace detail
}  // namespace hydra3::tpu_ext
