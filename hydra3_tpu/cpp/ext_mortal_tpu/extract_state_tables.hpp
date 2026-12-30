#pragma once

namespace hydra3::tpu_ext {
namespace detail {
inline void extract_mortal_state(
    const State& st,
    const Tables* tables,
    bool at_kan_select,
    bool enable_quick_eval,
    ObsScratch& sm,
    u8* out_mask46
) noexcept {
    reset_obs_scratch(sm);
    const int self = static_cast<int>(st.current_player) & 3;
    const int dealer = static_cast<int>(st.round.dealer) & 3;
    const int last_p = static_cast<int>(st.round.last_player);
    const int last_draw = static_cast<int>(st.round.last_draw);
    const int target = static_cast<int>(st.round.target);
    const int next_ix = static_cast<int>(st.round.next_deck_ix);
    const int last_ix = static_cast<int>(st.round.last_deck_ix);
    const int n_kan_doras = static_cast<int>(static_cast<u32>(st.round.n_kan_doras) & 7U);
    const int n_dora =
        (1 + n_kan_doras <= kMaxDoraIndicators) ? (1 + n_kan_doras) : kMaxDoraIndicators;

    ExtractedState& e = sm.ext;
    e.self_seat = static_cast<u8>(self);
    e.oya_rel = static_cast<u8>((dealer - self + 4) & 3);
    e.target_rel = (last_p >= 0) ? static_cast<u8>((last_p - self + 4) & 3) : 0U;
    e.round_idx = static_cast<u8>(st.round.round);
    e.kyoku = static_cast<u8>(st.round.round & 3);
    e.bakaze = static_cast<u8>(27 + (static_cast<int>(st.round.round) / 4));
    e.jikaze = static_cast<u8>(27 + static_cast<int>(st.round.seat_wind[self]));
    e.honba = static_cast<u8>(clamp_int(static_cast<int>(st.round.honba), 0, 255));
    e.kyotaku = static_cast<u8>(clamp_int(static_cast<int>(st.round.kyotaku), 0, 255));
    e.tiles_left = static_cast<u8>(clamp_int(next_ix - last_ix + 1, 0, 70));
    e.n_dora_ind = static_cast<u8>(n_dora);
    e.last_self_tsumo = static_cast<i8>((target < 0) ? last_draw : -1);
    e.last_kawa_tile = static_cast<i8>(target);

    pack_player_swar_hand(st, self, e.hm, e.hp, e.hs, e.hz);
    const int mc_self = static_cast<int>((e.hz >> 24U) & 7U);
    e.len_div3 = static_cast<u8>((mc_self <= 4) ? (4 - mc_self) : 0);
    for (int m = 0; m < kMaxMelds; ++m) {
        e.melds[m] = st.players.melds[self][m];
    }

    pack_action_mask87(st.legal_action_mask, e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2);
    pack_action_mask87(
        st.players.legal_action_mask[self],
        e.mahcu_pmask0,
        e.mahcu_pmask1,
        e.mahcu_pmask2
    );

    for (int rel = 0; rel < 4; ++rel) {
        const int abs_p = (self + rel) & 3;
        e.scores_rel[rel] = st.round.score[abs_p] * 100;
        e.init_wind_rel[rel] = static_cast<u8>(st.round.init_wind[abs_p] & 3);
    }
    int rk = 0;
    for (int rel = 1; rel < 4; ++rel) {
        if (e.scores_rel[rel] > e.scores_rel[0] ||
            (e.scores_rel[rel] == e.scores_rel[0] && e.init_wind_rel[rel] < e.init_wind_rel[0])) {
            ++rk;
        }
    }
    e.rank = static_cast<u8>(rk);

    for (int d = 0; d < 5; ++d) {
        e.dora_ind[d] = 0xFFU;
    }
    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(st.round.dora_indicators[d]);
        if (di >= 0 && di < 37) {
            e.dora_ind[d] = static_cast<u8>(di);
            ++sm.dora_f_final[dora_next(to_tile_type(di))];
        }
    }
    std::memcpy(e.dora_factor, sm.dora_f_final, 34U);

    u64 self_cw = 0ULL;
    for (int f = 0; f < 34; ++f) {
        if (st.players.can_win[self][f]) {
            self_cw |= (1ULL << static_cast<u32>(f));
        }
    }

    u8 self_real_disc = 0U;
    replay_history_into_scratch(st, self, target, n_dora, self_cw, sm, self_real_disc);

    u32 h3n1_m = e.hm;
    u32 h3n1_p = e.hp;
    u32 h3n1_s = e.hs;
    u32 h3n1_z = e.hz;
    if (e.last_self_tsumo >= 0) {
        swar_sub_t37(h3n1_m, h3n1_p, h3n1_s, h3n1_z, static_cast<int>(e.last_self_tsumo));
    }
    int self_hand_dora = std::popcount((e.hz >> 21U) & 7U);
    sm.akas_seen |= static_cast<u8>((e.hz >> 21U) & 7U);
    u64 w_mask = 0ULL;
    for (int f = 0; f < 34; ++f) {
        const int hc = swar_cnt(e.hm, e.hp, e.hs, e.hz, f);
        sm.tiles_seen[f] =
            static_cast<u8>(clamp_int(static_cast<int>(sm.tiles_seen[f]) + hc, 0, 4));
        if (self_cw != 0ULL && ((self_cw >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
            const int h3c = swar_cnt(h3n1_m, h3n1_p, h3n1_s, h3n1_z, f);
            const int s3n1 = clamp_int(static_cast<int>(sm.seen_at_3n1[f]) + h3c, 0, 4);
            sm.seen_at_3n1[f] = static_cast<u8>(s3n1);
            if (s3n1 < 4) {
                w_mask |= (1ULL << static_cast<u32>(f));
            }
        }
        self_hand_dora += hc * static_cast<int>(sm.dora_f_final[f]);
        e.tiles_seen[f] = sm.tiles_seen[f];
    }
    e.akas_seen_mask = sm.akas_seen;

    e.n_ankans = 0U;
    for (int rel = 0; rel < 4; ++rel) {
        int d_own = (rel == 0) ? self_hand_dora : 0;
        for (int m = 0; m < static_cast<int>(sm.fuuro_cnt[rel]); ++m) {
            const FuuroSlot& fs = sm.fuuro[rel][m];
            for (int k = 0; k < static_cast<int>(fs.n_tiles); ++k) {
                d_own += static_cast<int>(sm.dora_f_final[fs.tiles[k]]);
            }
            if (fs.has_aka != 0U) {
                ++d_own;
            }
        }
        u64 am = sm.ankan_mask[rel];
        while (am != 0ULL) {
            const int af = std::countr_zero(am);
            am &= (am - 1ULL);
            d_own += 4 * static_cast<int>(sm.dora_f_final[af]) + (is_five_type(af) ? 1 : 0);
            if (rel == 0 && e.n_ankans < 4U) {
                e.ankan_tiles[e.n_ankans++] = static_cast<u8>(af);
            }
        }
        sm.doras_owned[rel] = static_cast<u8>(d_own);
    }
    const bool is_menzen = st.players.is_hand_concealed[self];
    e.num_doras_in_fuuro = (is_menzen && e.n_ankans == 0U)
        ? 0U
        : static_cast<u8>(
              (static_cast<int>(sm.doras_owned[0]) > self_hand_dora)
                  ? (static_cast<int>(sm.doras_owned[0]) - self_hand_dora)
                  : 0
          );

    e.waits_mask = w_mask;

    const bool rii_acc = st.players.riichi[self];
    const bool rii_decl = rii_acc || st.players.riichi_declared[self];
    const bool mahcu_fur = st.players.furiten_by_discard[self] || st.players.furiten_by_pass[self];
    const bool at_fur =
        mahcu_fur || (sm.self_same_cycle_fur != 0U) || ((self_cw & e.discarded_mask) != 0ULL);

    const u32 pm0 = e.mahcu_pmask0;
    const u32 pm1 = e.mahcu_pmask1;
    const u32 pm2 = e.mahcu_pmask2;
    const u32 em0 = e.mahcu_emask0;
    const u32 em1 = e.mahcu_emask1;
    const u32 em2 = e.mahcu_emask2;
    u64 disc_aka = 0ULL;
    for (int t = 0; t < 37; ++t) {
        if (pmask_bit(em0, em1, em2, t)) {
            disc_aka |= (1ULL << static_cast<u32>(t));
        }
    }
    if (pmask_bit(em0, em1, em2, kActionTsumogiri) && e.last_self_tsumo >= 0) {
        disc_aka |= (1ULL << static_cast<u32>(e.last_self_tsumo));
    }
    for (int s = 0; s < 3; ++s) {
        const int f5 = s * 9 + 4;
        if (((e.hz >> static_cast<u32>(21 + s)) & 1U) != 0U &&
            swar_cnt(e.hm, e.hp, e.hs, e.hz, f5) == 1) {
            disc_aka &= ~(1ULL << static_cast<u32>(f5));
        }
    }
    const bool can_disc = (disc_aka != 0ULL);
    const bool can_rii = pmask_bit(em0, em1, em2, kActionRiichi);
    const bool can_tsumo = pmask_bit(em0, em1, em2, kActionTsumo);
    const bool can_ron = pmask_bit(em0, em1, em2, kActionRon);
    const bool can_chi_l =
        pmask_bit(pm0, pm1, pm2, kActionChiL) || pmask_bit(pm0, pm1, pm2, kActionChiLRed);
    const bool can_chi_m =
        pmask_bit(pm0, pm1, pm2, kActionChiM) || pmask_bit(pm0, pm1, pm2, kActionChiMRed);
    const bool can_chi_r =
        pmask_bit(pm0, pm1, pm2, kActionChiR) || pmask_bit(pm0, pm1, pm2, kActionChiRRed);
    const bool can_pon =
        pmask_bit(pm0, pm1, pm2, kActionPon) || pmask_bit(pm0, pm1, pm2, kActionPonRed);
    const bool can_dmk = pmask_bit(pm0, pm1, pm2, kActionOpenKan);
    const bool can_pass = can_chi_l || can_chi_m || can_chi_r || can_pon || can_dmk || can_ron;
    u64 kan_m = 0ULL;
    bool has_ankan = false;
    bool has_kakan = false;
    for (int f = 0; f < 34; ++f) {
        if (pmask_bit(em0, em1, em2, 37 + f)) {
            kan_m |= (1ULL << static_cast<u32>(f));
            if (((sm.pon_mask[self] >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                has_kakan = true;
            } else {
                has_ankan = true;
            }
        }
    }
    const bool can_ryu = can_disc && pmask_bit(em0, em1, em2, kActionKyuushu);
    const bool is_non_dec = pmask_bit(em0, em1, em2, kActionDummy) ||
        (!can_disc && pmask_bit(em0, em1, em2, kActionKyuushu));

    e.discard_cand_aka_mask = disc_aka;
    e.kan_cand_mask = kan_m;
    e.flags = static_cast<u8>(
        (can_disc ? kMfCanDiscard : 0U) | (can_rii ? kMfCanRiichi : 0U) |
        (can_tsumo ? kMfCanTsumo : 0U) | (can_ron ? kMfCanRon : 0U) |
        (can_dmk ? kMfCanDaiminkan : 0U) | (has_ankan ? kMfCanAnkan : 0U) |
        (has_kakan ? kMfCanKakan : 0U) | (can_ryu ? kMfCanRyukyoku : 0U)
    );
    const bool no_calls_or_kans =
        (sm.fuuro_cnt[0] == 0U && sm.fuuro_cnt[1] == 0U && sm.fuuro_cnt[2] == 0U &&
         sm.fuuro_cnt[3] == 0U && sm.ankan_mask[0] == 0ULL && sm.ankan_mask[1] == 0ULL &&
         sm.ankan_mask[2] == 0ULL && sm.ankan_mask[3] == 0ULL);
    const bool is_first_unint = (self_real_disc == 0U && no_calls_or_kans);
    e.flags2 = static_cast<u8>(
        (is_menzen ? kMf2IsMenzen : 0U) | (rii_acc ? kMf2RiichiAcc : 0U) |
        (rii_decl ? kMf2RiichiDecl : 0U) | (at_fur ? kMf2AtFuriten : 0U) |
        ((st.players.double_riichi[self] || is_first_unint) ? kMf2CanWRiichi : 0U) |
        (st.players.ippatsu[self] ? kMf2IsIppatsu : 0U) | (st.round.is_haitei ? kMf2IsHaitei : 0U) |
        (st.round.can_after_kan ? kMf2CanAfterKan : 0U)
    );
    const bool quick_bypass = enable_quick_eval && !at_kan_select && can_disc && !can_rii &&
        !can_tsumo && !has_ankan && !has_kakan && !can_ryu && (std::popcount(disc_aka) == 1);
    const bool robbing_kan =
        (st.round.kan_declared || st.round.can_robbing_kan) && (st.round.target >= 0);
    e.flags3 = static_cast<u8>(
        (robbing_kan ? kMf3RobbingKan : 0U) | (is_first_unint ? kMf3FirstTurnTenhou : 0U) |
        (quick_bypass ? kMf3QuickBypass : 0U) | (is_non_dec ? kMf3NonDecision : 0U) |
        (can_pass ? kMf3CanPass : 0U)
    );
    if (is_non_dec) {
        e.quick_mahcu_action =
            pmask_bit(em0, em1, em2, kActionDummy) ? kActionDummy : kActionKyuushu;
    } else if (quick_bypass) {
        const int only_t = std::countr_zero(disc_aka);
        e.quick_mahcu_action = decode_mortal_to_mahcu_single(e, only_t);
    }

    if (tables != nullptr) {
        int st_sh = 0;
        if (can_disc && e.last_self_tsumo < 0) {
            st_sh = shanten_swar(*tables, e.hm, e.hp, e.hs, e.hz, static_cast<int>(e.len_div3));
        } else {
            st_sh =
                shanten_swar(*tables, h3n1_m, h3n1_p, h3n1_s, h3n1_z, static_cast<int>(e.len_div3));
        }
        e.shanten = static_cast<i8>((st_sh < 0) ? 0 : st_sh);
    }

    if (out_mask46 != nullptr) {
        std::memset(out_mask46, 0, kMortalActSpace);
        if (at_kan_select) {
            for (int f = 0; f < 34; ++f) {
                if (((kan_m >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                    out_mask46[f] = 1U;
                }
            }
        } else {
            for (int t = 0; t < 37; ++t) {
                if (((disc_aka >> static_cast<u32>(t)) & 1ULL) != 0ULL) {
                    out_mask46[t] = 1U;
                }
            }
            if (can_rii) {
                out_mask46[37] = 1U;
            }
            if (can_chi_l) {
                out_mask46[38] = 1U;
            }
            if (can_chi_m) {
                out_mask46[39] = 1U;
            }
            if (can_chi_r) {
                out_mask46[40] = 1U;
            }
            if (can_pon) {
                out_mask46[41] = 1U;
            }
            if (can_dmk || has_ankan || has_kakan) {
                out_mask46[42] = 1U;
            }
            if (can_tsumo || can_ron) {
                out_mask46[43] = 1U;
            }
            if (can_ryu) {
                out_mask46[44] = 1U;
            }
            if (can_pass) {
                out_mask46[45] = 1U;
            }
        }
    }
}

inline void compute_discard_features(const Tables& tables, ObsScratch& sm) noexcept {
    ExtractedState& e = sm.ext;
    const bool can_disc = (e.flags & kMfCanDiscard) != 0U;
    const int len_div3 = static_cast<int>(e.len_div3);

    bool any_next = false;
    if (can_disc) {
        ShantenBase6 sb{};
        shanten_base_init(tables, e.hm, e.hp, e.hs, e.hz, len_div3, sb);
        for (int f = 0; f < 34; ++f) {
            const int c = swar_cnt(e.hm, e.hp, e.hs, e.hz, f);
            if (c <= 0) {
                continue;
            }
            const int sh_d = shanten_inc_1tile(tables, sb, f, c, -1, len_div3);
            sm.sh_after_disc[f] = static_cast<u8>((sh_d < 0) ? 0 : sh_d);
            const bool has_cand =
                (((e.discard_cand_aka_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) ||
                (f == 4 && ((e.discard_cand_aka_mask >> 34U) & 1ULL) != 0ULL) ||
                (f == 13 && ((e.discard_cand_aka_mask >> 35U) & 1ULL) != 0ULL) ||
                (f == 22 && ((e.discard_cand_aka_mask >> 36U) & 1ULL) != 0ULL);
            if (has_cand) {
                if (sh_d == static_cast<int>(e.shanten)) {
                    sm.keep_sh_mask[f] = 1U;
                } else if (sh_d < static_cast<int>(e.shanten)) {
                    sm.next_sh_mask[f] = 1U;
                    any_next = true;
                }
            }
        }
    }

    int rt_sh = static_cast<int>(e.shanten);
    if (can_disc) {
        if (e.shanten > 0) {
            if (any_next) {
                rt_sh = static_cast<int>(e.shanten) - 1;
            }
        } else if (e.last_self_tsumo >= 0) {
            const int lf = to_tile_type(static_cast<int>(e.last_self_tsumo));
            if (((e.waits_mask >> static_cast<u32>(lf)) & 1ULL) != 0ULL) {
                rt_sh = -1;
            }
        } else {
            rt_sh = shanten_swar(tables, e.hm, e.hp, e.hs, e.hz, len_div3);
        }
    }
    e.real_time_shanten = static_cast<i8>(rt_sh);

    u64 rii_d = 0ULL;
    if ((e.flags & kMfCanRiichi) != 0U) {
        for (int t = 0; t < 37; ++t) {
            if (((e.discard_cand_aka_mask >> static_cast<u32>(t)) & 1ULL) != 0ULL) {
                if (sm.sh_after_disc[to_tile_type(t)] == 0U) {
                    rii_d |= (1ULL << static_cast<u32>(t));
                }
            }
        }
    }
    e.riichi_discard_aka_mask = rii_d;

    if (!can_disc || e.shanten > 1 || e.tiles_left == 0U || rt_sh < 0) {
        return;
    }
    if ((e.flags2 & kMf2RiichiAcc) != 0U) {
        if ((e.flags2 & kMf2AtFuriten) == 0U && e.last_self_tsumo >= 0) {
            sm.uncond_tp_mask[to_tile_type(static_cast<int>(e.last_self_tsumo))] = 1U;
        }
        return;
    }

    u64 live_mask = 0ULL;
    u64 cd_mask = 0ULL;
    for (int f = 0; f < 34; ++f) {
        if (sm.tiles_seen[f] < 4U) {
            live_mask |= (1ULL << static_cast<u32>(f));
        }
        if (sm.sh_after_disc[f] == 0U && (sm.keep_sh_mask[f] != 0U || sm.next_sh_mask[f] != 0U)) {
            cd_mask |= (1ULL << static_cast<u32>(f));
        }
    }
    const int mc = static_cast<int>((e.hz >> 24U) & 7U);
    i8 h37_tmp[37];
    const i8 zero_dora[34] = {};
    while (cd_mask != 0ULL) {
        const int d = std::countr_zero(cd_mask);
        cd_mask &= (cd_mask - 1ULL);
        u32 tm = e.hm;
        u32 tp = e.hp;
        u32 ts = e.hs;
        u32 tz = e.hz;
        swar_add(tm, tp, ts, tz, d, -1);
        ShantenBase6 sb_d{};
        shanten_base_init(tables, tm, tp, ts, tz, len_div3, sb_d);
        u64 win_mask = 0ULL;
        for (int w = 0; w < 34; ++w) {
            const int cw = swar_cnt(tm, tp, ts, tz, w);
            if (cw < 4 && shanten_inc_1tile(tables, sb_d, w, cw, 1, len_div3) == -1) {
                win_mask |= (1ULL << static_cast<u32>(w));
            }
        }
        const bool fur = ((win_mask & (e.discarded_mask | (1ULL << static_cast<u32>(d)))) != 0ULL);
        u64 live_waits = fur ? 0ULL : (win_mask & live_mask);
        if (live_waits != 0ULL) {
            swar_to_h37(tm, tp, ts, tz, h37_tmp);
            while (live_waits != 0ULL) {
                const int w = std::countr_zero(live_waits);
                live_waits &= (live_waits - 1ULL);
                const YakuValue yv = yaku_evaluate(
                    tables,
                    h37_tmp,
                    e.melds,
                    mc,
                    w,
                    false,
                    true,
                    static_cast<int>(e.bakaze) - 27,
                    static_cast<int>(e.jikaze) - 27,
                    zero_dora,
                    false,
                    nullptr,
                    false
                );
                if (yv.has_yaku) {
                    sm.uncond_tp_mask[d] = 1U;
                    break;
                }
            }
        }
    }
}

template <typename Writer>
inline void emit_kawa_channels(const ObsScratch& sm, Writer& w) noexcept {
    const float* exp_lut = kawa_exp_decay_lut();
    int max_kl = 0;
    for (int r = 0; r < 4; ++r) {
        if (static_cast<int>(sm.kawa_len[r]) > max_kl) {
            max_kl = static_cast<int>(sm.kawa_len[r]);
        }
    }
    auto emit_self_slot = [&](int ch_base, const KawaEntry& ke) noexcept {
        if ((ke.flags & 1U) == 0U) {
            return;
        }
        for (int k = 0; k < static_cast<int>(ke.n_kan) && k < 4; ++k) {
            w.assign(ch_base + 0, static_cast<int>(ke.kan[k]), 1.0F);
        }
        w.assign(ch_base + 1, to_tile_type(static_cast<int>(ke.t37)), 1.0F);
        if ((ke.flags & 2U) != 0U) {
            w.fill(ch_base + 2, 1.0F);
        }
        if ((ke.flags & 4U) != 0U) {
            w.fill(ch_base + 3, 1.0F);
        }
    };
    const int kl0 = static_cast<int>(sm.kawa_len[0]);
    for (int i = 0; i < 6 && i < kl0; ++i) {
        emit_self_slot(35 + i * 4, sm.kawa[0][i]);
    }
    for (int i = 0; i < 18 && i < kl0; ++i) {
        emit_self_slot(59 + i * 4, sm.kawa[0][kl0 - 1 - i]);
    }
    for (int turn = 0; turn < kl0; ++turn) {
        const KawaEntry& ke = sm.kawa[0][turn];
        if ((ke.flags & 1U) != 0U) {
            const int d = max_kl - 1 - turn;
            const float v = (static_cast<unsigned>(d) < 32U)
                ? exp_lut[d]
                : std::exp(-0.2F * static_cast<float>(d));
            w.assign(131, to_tile_type(static_cast<int>(ke.t37)), v);
        }
    }

    auto emit_opp_slot = [&](int ch_base, const KawaEntry& ke) noexcept {
        if ((ke.flags & 1U) == 0U) {
            return;
        }
        if (ke.cp0 != 0xFFU) {
            w.assign(ch_base + 0, static_cast<int>(ke.cp0), 1.0F);
        }
        if (ke.cp1 != 0xFFU) {
            w.assign(ch_base + 1, static_cast<int>(ke.cp1), 1.0F);
        }
        for (int k = 0; k < static_cast<int>(ke.n_kan) && k < 4; ++k) {
            w.assign(ch_base + 2, static_cast<int>(ke.kan[k]), 1.0F);
        }
        w.assign(ch_base + 3, to_tile_type(static_cast<int>(ke.t37)), 1.0F);
        if ((ke.flags & 2U) != 0U) {
            w.fill(ch_base + 4, 1.0F);
        }
        if ((ke.flags & 4U) != 0U) {
            w.fill(ch_base + 5, 1.0F);
        }
        if ((ke.flags & 8U) != 0U) {
            w.fill(ch_base + 6, 1.0F);
        }
        if ((ke.flags & 16U) != 0U) {
            w.fill(ch_base + 7, 1.0F);
        }
    };
    for (int rel = 1; rel <= 3; ++rel) {
        const int base_r = 132 + (rel - 1) * 195;
        const int kl = static_cast<int>(sm.kawa_len[rel]);
        for (int i = 0; i < 6 && i < kl; ++i) {
            emit_opp_slot(base_r + i * 8, sm.kawa[rel][i]);
        }
        for (int i = 0; i < 18 && i < kl; ++i) {
            emit_opp_slot(base_r + 48 + i * 8, sm.kawa[rel][kl - 1 - i]);
        }
        for (int turn = 0; turn < kl; ++turn) {
            const KawaEntry& ke = sm.kawa[rel][turn];
            if ((ke.flags & 1U) != 0U) {
                const int d = max_kl - 1 - turn;
                const float v = (static_cast<unsigned>(d) < 32U)
                    ? exp_lut[d]
                    : std::exp(-0.2F * static_cast<float>(d));
                const int f = to_tile_type(static_cast<int>(ke.t37));
                w.assign(base_r + 192, f, v);
                if ((ke.flags & 8U) != 0U) {
                    w.assign(base_r + 193, f, v);
                }
                if ((ke.flags & 16U) != 0U) {
                    w.assign(base_r + 194, f, v);
                }
            }
        }
    }
}
}  // namespace detail
}  // namespace hydra3::tpu_ext
