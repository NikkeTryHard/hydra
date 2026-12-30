#pragma once

#include "mortal_obs_types.cuh"

namespace hydra3::ext::mortal_detail {
namespace {

__device__ __forceinline__ void mortal_obs_build_state(
    const MortalEncodeBaseArgs& a,
    int g,
    u8* mask,
    MortalObsSmem& sm
) noexcept {
    const fast::ColdMeta& cm = a.batch.cold[g];
    const u32 f0 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags0)];
    const u32 f1 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
    const u32 rp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
    const int self = static_cast<int>((f1 >> 8U) & 3U);
    const int dealer = static_cast<int>((f1 >> 10U) & 3U);
    const int last_p = static_cast<int>((f1 >> 12U) & 7U) - 1;
    const int last_draw = static_cast<int>((f1 >> 15U) & 63U) - 1;
    const int target = static_cast<int>((f1 >> 21U) & 63U) - 1;
    const int next_ix = static_cast<int>(static_cast<i8>(rp & 0xFFU));
    const int last_ix = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
    const int round_step = static_cast<int>((rp >> 16U) & 0xFFU);
    const int n_kan_doras = static_cast<int>((rp >> 24U) & 7U);
    const int n_dora =
        (1 + n_kan_doras <= kMaxDoraIndicators) ? (1 + n_kan_doras) : kMaxDoraIndicators;

    MortalExtractedState& e = sm.ext;
    e = MortalExtractedState{};
    e.self_seat = static_cast<u8>(self);
    e.oya_rel = static_cast<u8>((dealer - self + 4) & 3);
    e.target_rel = (last_p >= 0) ? static_cast<u8>((last_p - self + 4) & 3) : 0U;
    e.round_idx = static_cast<u8>(cm.round);
    e.kyoku = static_cast<u8>(cm.round & 3);
    e.bakaze = static_cast<u8>(27 + (cm.round / 4));
    e.jikaze = static_cast<u8>(27 + cm.seat_wind[self]);
    e.honba = static_cast<u8>(cm.honba < 0 ? 0 : (cm.honba > 255 ? 255 : cm.honba));
    e.kyotaku = static_cast<u8>(cm.kyotaku < 0 ? 0 : (cm.kyotaku > 255 ? 255 : cm.kyotaku));
    e.tiles_left = static_cast<u8>(clamp_int(next_ix - last_ix + 1, 0, 70));
    e.n_dora_ind = static_cast<u8>(n_dora);
    e.last_self_tsumo = static_cast<i8>((target < 0) ? last_draw : -1);
    e.last_kawa_tile = static_cast<i8>(target);

    e.hm = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + self)];
    e.hp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + self)];
    e.hs = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + self)];
    e.hz = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + self)];
    const int mc_self = static_cast<int>((e.hz >> 24U) & 7U);
    e.len_div3 = static_cast<u8>((mc_self <= 4) ? (4 - mc_self) : 0);
    for (int m = 0; m < kMaxMelds; ++m) {
        e.melds[m] = a.batch.melds[fast::aosoa_idx(g, 16, self * 4 + m)];
    }

    e.mahcu_emask0 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask0)];
    e.mahcu_emask1 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask1)];
    e.mahcu_emask2 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask2)];
    e.mahcu_pmask0 = a.batch.pmask[fast::aosoa_idx(g, 12, self * 3 + 0)];
    e.mahcu_pmask1 = a.batch.pmask[fast::aosoa_idx(g, 12, self * 3 + 1)];
    e.mahcu_pmask2 = a.batch.pmask[fast::aosoa_idx(g, 12, self * 3 + 2)];

    for (int rel = 0; rel < 4; ++rel) {
        const int abs_p = (self + rel) & 3;
        e.scores_rel[rel] = cm.score[abs_p] * 100;
        e.init_wind_rel[rel] = static_cast<u8>(cm.init_wind[abs_p] & 3);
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
        const int di = static_cast<int>(cm.dora_indicators[d]);
        if (di >= 0 && di < 37) {
            e.dora_ind[d] = static_cast<u8>(di);
            ++sm.dora_f_final[mortal_dora_next(to_tile_type(di))];
        }
    }
    for (int f = 0; f < 34; ++f) {
        e.dora_factor[f] = sm.dora_f_final[f];
    }

    // Start-of-round kawa None padding (update.rs:820-825)
    for (int rel = 0; rel < static_cast<int>(e.oya_rel); ++rel) {
        KawaEntry ne{};
        sm.kawa[rel][sm.kawa_len[rel]++] = ne;
    }

    // Reveal initial dora indicator
    sm.akas_seen = 0U;
    int dora_rev = 0;
    auto reveal_next_dora = [&]() {
        if (dora_rev < n_dora && e.dora_ind[dora_rev] < 37U) {
            const int di = static_cast<int>(e.dora_ind[dora_rev++]);
            const int df = to_tile_type(di);
            ++sm.tiles_seen[df];
            if (di >= 34) {
                sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(di - 34));
            }
            ++sm.dora_f_cur[mortal_dora_next(df)];
        }
    };
    reveal_next_dora();

    // Pre-compute self's current 3n+1 can_win mask from mahcu for same-cycle furiten replay
    const u32 hi_mw = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHiMasksAndYaku)];
    const u64 self_cw =
        static_cast<u64>(
            a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kCanWinLo0 + self)]
        ) |
        (static_cast<u64>((hi_mw >> static_cast<u32>(self * 2)) & 3U) << 32U);

    for (int r = 0; r < 4; ++r) {
        sm.int_kan_n[r] = 0U;
        for (int k = 0; k < 4; ++k)
            sm.int_kan[r][k] = 0U;
        sm.int_cp[r][0] = 0xFFU;
        sm.int_cp[r][1] = 0xFFU;
        sm.rii_pending[r] = 0U;
    }
    bool pend_kan_dora = false;
    int last_disc_abs = -1;
    int last_disc_t37 = -1;
    int self_last_disc_step = -1;
    u8 self_real_disc = 0U;
    for (int f = 0; f < 34; ++f) {
        sm.seen_at_3n1[f] = sm.tiles_seen[f];
    }
    sm.self_same_cycle_fur = 0U;

    const int steps = (round_step < kActionHistoryLength) ? round_step : kActionHistoryLength;
    for (int stp = 0; stp < steps; ++stp) {
        const u16 hw = a.batch.history[fast::aosoa_idx(g, kActionHistoryLength, stp)];
        const int p = static_cast<int>((hw >> 9U) & 3U);
        const int act = static_cast<int>(hw & 0x7FU);
        const int tg = static_cast<int>((hw >> 7U) & 3U) - 1;
        const int rel = (p - self + 4) & 3;

        if (act == kActionRiichi) {
            sm.rii_pending[p] = 1U;
            sm.riichi_decl_flag[rel] = 1U;
        } else if (act >= 0 && act < kTileTypesWithRed) {
            const int f = to_tile_type(act);
            const bool is_aka = (act >= 34);
            const bool is_ted = (tg == 0);
            const bool is_rii = (sm.rii_pending[p] != 0U);
            const bool is_dora = (sm.dora_f_cur[f] > 0U);
            sm.rii_pending[p] = 0U;

            if (sm.kawa_len[rel] < 32U) {
                KawaEntry ke{};
                ke.t37 = static_cast<u8>(act);
                ke.flags = static_cast<u8>(
                    1U | (is_aka ? 2U : 0U) | (is_dora ? 4U : 0U) | (is_ted ? 8U : 0U) |
                    (is_rii ? 16U : 0U)
                );
                ke.cp0 = sm.int_cp[rel][0];
                ke.cp1 = sm.int_cp[rel][1];
                ke.n_kan = sm.int_kan_n[rel];
                for (int k = 0; k < static_cast<int>(ke.n_kan) && k < 4; ++k) {
                    ke.kan[k] = sm.int_kan[rel][k];
                }
                sm.kawa[rel][sm.kawa_len[rel]++] = ke;
            }
            sm.int_cp[rel][0] = 0xFFU;
            sm.int_cp[rel][1] = 0xFFU;
            sm.int_kan_n[rel] = 0U;

            ++sm.kawa_ov_cnt[rel][f];
            if (is_aka) {
                sm.kawa_ov_aka[rel] |= static_cast<u8>(1U << static_cast<u32>(act - 34));
                sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(act - 34));
            }
            ++sm.tiles_seen[f];
            if (is_ted) {
                sm.last_ted[rel][0] = static_cast<u8>(act);
                sm.last_ted[rel][1] = is_dora ? 1U : 0U;
            }
            if (is_rii) {
                sm.rii_sute[rel][0] = static_cast<u8>(act);
                sm.rii_sute[rel][1] = is_dora ? 1U : 0U;
            }
            if (pend_kan_dora) {
                reveal_next_dora();
                pend_kan_dora = false;
            }
            last_disc_abs = p;
            last_disc_t37 = act;
            if (p == self) {
                ++self_real_disc;
                e.discarded_mask |= (1ULL << static_cast<u32>(f));
                self_last_disc_step = stp;
                for (int t = 0; t < 34; ++t) {
                    sm.seen_at_3n1[t] = sm.tiles_seen[t];
                }
            }
        } else if (
            act == kActionPon || act == kActionPonRed || act == kActionOpenKan || is_chi_action(act)
        ) {
            const int tgt_f = (last_disc_t37 >= 0) ? to_tile_type(last_disc_t37) : 0;
            const bool tgt_aka = (last_disc_t37 >= 34);
            if ((act == kActionPon || act == kActionPonRed || act == kActionOpenKan) &&
                last_disc_abs >= 0) {
                int idx = (last_disc_abs + 1) & 3;
                while (idx != p) {
                    const int r_pad = (idx - self + 4) & 3;
                    if (sm.kawa_len[r_pad] < 32U) {
                        KawaEntry ne{};
                        sm.kawa[r_pad][sm.kawa_len[r_pad]++] = ne;
                    }
                    idx = (idx + 1) & 3;
                }
            }
            FuuroSlot fs{};
            if (is_chi_action(act)) {
                const int ci = chi_index(act);
                const int lo = tgt_f - ci;
                const bool red =
                    (act == kActionChiLRed || act == kActionChiMRed || act == kActionChiRRed);
                fs.n_tiles = 3U;
                fs.tiles[0] = static_cast<u8>(lo);
                fs.tiles[1] = static_cast<u8>(lo + 1);
                fs.tiles[2] = static_cast<u8>(lo + 2);
                fs.has_aka = (tgt_aka || red) ? 1U : 0U;
                u8 c0 = 0xFFU, c1 = 0xFFU;
                for (int k = 0; k < 3; ++k) {
                    const int tf = lo + k;
                    if (tf == tgt_f)
                        continue;
                    ++sm.tiles_seen[tf];
                    if (c0 == 0xFFU)
                        c0 = static_cast<u8>(tf);
                    else
                        c1 = static_cast<u8>(tf);
                }
                if (red && lo <= 26) {
                    sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(lo / 9));
                }
                sm.int_cp[rel][0] = (c0 < c1) ? c0 : c1;
                sm.int_cp[rel][1] = (c0 < c1) ? c1 : c0;
            } else if (act == kActionPon || act == kActionPonRed) {
                const bool red = (act == kActionPonRed);
                fs.n_tiles = 3U;
                fs.tiles[0] = static_cast<u8>(tgt_f);
                fs.tiles[1] = static_cast<u8>(tgt_f);
                fs.tiles[2] = static_cast<u8>(tgt_f);
                fs.has_aka = (tgt_aka || red) ? 1U : 0U;
                sm.tiles_seen[tgt_f] = static_cast<u8>(sm.tiles_seen[tgt_f] + 2U);
                if (red && is_five_type(tgt_f)) {
                    sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                }
                sm.int_cp[rel][0] = static_cast<u8>(tgt_f);
                sm.int_cp[rel][1] = static_cast<u8>(tgt_f);
                sm.pon_mask[p] |= (1ULL << static_cast<u32>(tgt_f));
                sm.pon_slot[rel][tgt_f] = sm.fuuro_cnt[rel];
            } else {
                fs.n_tiles = 4U;
                for (int k = 0; k < 4; ++k)
                    fs.tiles[k] = static_cast<u8>(tgt_f);
                fs.has_aka = is_five_type(tgt_f) ? 1U : 0U;
                sm.tiles_seen[tgt_f] = static_cast<u8>(sm.tiles_seen[tgt_f] + 3U);
                if (is_five_type(tgt_f)) {
                    sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                }
                if (sm.int_kan_n[rel] < 4U) {
                    sm.int_kan[rel][sm.int_kan_n[rel]++] = static_cast<u8>(tgt_f);
                }
                if (pend_kan_dora) {
                    reveal_next_dora();
                }
                pend_kan_dora = true;
            }
            if (sm.fuuro_cnt[rel] < 4U) {
                sm.fuuro[rel][sm.fuuro_cnt[rel]++] = fs;
            }
            if (p == self && act == kActionOpenKan) {
                self_last_disc_step = stp;
                for (int t = 0; t < 34; ++t) {
                    sm.seen_at_3n1[t] = sm.tiles_seen[t];
                }
            }
        } else if (is_self_kan_action(act)) {
            const int kf = act - kTileTypesWithRed;
            const bool is_kakan = ((sm.pon_mask[p] >> static_cast<u32>(kf)) & 1ULL) != 0ULL;
            if (sm.int_kan_n[rel] < 4U) {
                sm.int_kan[rel][sm.int_kan_n[rel]++] = static_cast<u8>(kf);
            }
            if (pend_kan_dora) {
                reveal_next_dora();
                pend_kan_dora = false;
            }
            if (is_kakan) {
                const u8 ps = sm.pon_slot[rel][kf];
                if (ps < 4U) {
                    sm.fuuro[rel][ps].tiles[3] = static_cast<u8>(kf);
                    sm.fuuro[rel][ps].n_tiles = 4U;
                    if (is_five_type(kf)) {
                        sm.fuuro[rel][ps].has_aka = 1U;
                        sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(kf / 9));
                    }
                }
                ++sm.tiles_seen[kf];
                pend_kan_dora = true;
            } else {
                sm.ankan_mask[rel] |= (1ULL << static_cast<u32>(kf));
                sm.tiles_seen[kf] = static_cast<u8>(sm.tiles_seen[kf] + 4U);
                if (is_five_type(kf)) {
                    sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(kf / 9));
                }
                reveal_next_dora();
            }
            if (p == self) {
                self_last_disc_step = stp;
                for (int t = 0; t < 34; ++t) {
                    sm.seen_at_3n1[t] = sm.tiles_seen[t];
                }
            }
        }
    }
    // Reveal any remaining dora indicators (e.g. if history hit cap or pending resolved)
    while (dora_rev < n_dora) {
        reveal_next_dora();
    }
    // Check same-cycle opponent discards BEFORE the current offered discard (if any)
    const int fur_end = (target >= 0 && steps > 0) ? (steps - 1) : steps;
    for (int stp = self_last_disc_step + 1; stp < fur_end; ++stp) {
        const u16 hw = a.batch.history[fast::aosoa_idx(g, kActionHistoryLength, stp)];
        const int p = static_cast<int>((hw >> 9U) & 3U);
        const int act = static_cast<int>(hw & 0x7FU);
        if (p != self && act >= 0 && act < kTileTypesWithRed) {
            const int f = to_tile_type(act);
            if (((self_cw >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                sm.self_same_cycle_fur = 1U;
            }
        }
    }

    // Add self's current concealed hand to tiles_seen & akas_seen (and 3n+1 hand to seen_at_3n1)
    u32 h3n1_m = e.hm, h3n1_p = e.hp, h3n1_s = e.hs, h3n1_z = e.hz;
    if (e.last_self_tsumo >= 0) {
        mortal_swar_sub_t37(h3n1_m, h3n1_p, h3n1_s, h3n1_z, static_cast<int>(e.last_self_tsumo));
    }
    int self_hand_dora = __popc((e.hz >> 21U) & 7U);
    sm.akas_seen |= static_cast<u8>((e.hz >> 21U) & 7U);
    for (int f = 0; f < 34; ++f) {
        const int hc = mortal_swar_cnt(e.hm, e.hp, e.hs, e.hz, f);
        sm.tiles_seen[f] =
            static_cast<u8>(clamp_int(static_cast<int>(sm.tiles_seen[f]) + hc, 0, 4));
        const int h3c = mortal_swar_cnt(h3n1_m, h3n1_p, h3n1_s, h3n1_z, f);
        sm.seen_at_3n1[f] =
            static_cast<u8>(clamp_int(static_cast<int>(sm.seen_at_3n1[f]) + h3c, 0, 4));
        self_hand_dora += hc * static_cast<int>(sm.dora_f_final[f]);
        e.tiles_seen[f] = sm.tiles_seen[f];
    }
    e.akas_seen_mask = sm.akas_seen;

    // Compute doras_owned[0..3] & self ankan list
    e.n_ankans = 0U;
    for (int rel = 0; rel < 4; ++rel) {
        int d_own = (rel == 0) ? self_hand_dora : 0;
        for (int m = 0; m < static_cast<int>(sm.fuuro_cnt[rel]); ++m) {
            const FuuroSlot& fs = sm.fuuro[rel][m];
            for (int k = 0; k < static_cast<int>(fs.n_tiles); ++k) {
                d_own += static_cast<int>(sm.dora_f_final[fs.tiles[k]]);
            }
            if (fs.has_aka != 0U)
                ++d_own;
        }
        u64 am = sm.ankan_mask[rel];
        while (am != 0ULL) {
            const int af = __ffsll(static_cast<long long>(am)) - 1;
            am &= (am - 1ULL);
            d_own += 4 * static_cast<int>(sm.dora_f_final[af]) + (is_five_type(af) ? 1 : 0);
            if (rel == 0 && e.n_ankans < 4U) {
                e.ankan_tiles[e.n_ankans++] = static_cast<u8>(af);
            }
        }
        sm.doras_owned[rel] = static_cast<u8>(d_own);
    }
    const bool is_menzen = ((f0 >> static_cast<u32>(24 + self)) & 1U) != 0U;
    e.num_doras_in_fuuro = (is_menzen && e.n_ankans == 0U)
        ? 0U
        : static_cast<u8>(
              (static_cast<int>(sm.doras_owned[0]) > self_hand_dora)
                  ? (static_cast<int>(sm.doras_owned[0]) - self_hand_dora)
                  : 0
          );

    // Self waits (karaten-excluded using seen_at_3n1!) & furiten
    u64 w_mask = 0ULL;
    for (int f = 0; f < 34; ++f) {
        if (((self_cw >> static_cast<u32>(f)) & 1ULL) != 0ULL && sm.seen_at_3n1[f] < 4U) {
            w_mask |= (1ULL << static_cast<u32>(f));
        }
    }
    e.waits_mask = w_mask;

    const bool rii_acc = ((f0 >> static_cast<u32>(self)) & 1U) != 0U;
    const bool rii_decl = rii_acc || (((f0 >> static_cast<u32>(4 + self)) & 1U) != 0U);
    const bool mahcu_fur = (((f0 >> static_cast<u32>(16 + self)) & 1U) != 0U) ||
        (((f0 >> static_cast<u32>(20 + self)) & 1U) != 0U);
    const bool at_fur =
        mahcu_fur || (sm.self_same_cycle_fur != 0U) || ((self_cw & e.discarded_mask) != 0ULL);

    // Action cans (read players.legal_action_mask[self] for call overlap fidelity!)
    const u32 pm0 = e.mahcu_pmask0, pm1 = e.mahcu_pmask1, pm2 = e.mahcu_pmask2;
    const u32 em0 = e.mahcu_emask0, em1 = e.mahcu_emask1, em2 = e.mahcu_emask2;
    u64 disc_aka = 0ULL;
    for (int t = 0; t < 37; ++t) {
        if (pmask_bit(em0, em1, em2, t)) {
            disc_aka |= (1ULL << static_cast<u32>(t));
        }
    }
    if (pmask_bit(em0, em1, em2, kActionTsumogiri) && e.last_self_tsumo >= 0) {
        disc_aka |= (1ULL << static_cast<u32>(e.last_self_tsumo));
    }
    // Note: libriichi black-5 bit is cleared if holding only 1 copy which is aka!
    for (int s = 0; s < 3; ++s) {
        const int f5 = s * 9 + 4;
        if (((e.hz >> static_cast<u32>(21 + s)) & 1U) != 0U &&
            mortal_swar_cnt(e.hm, e.hp, e.hs, e.hz, f5) == 1) {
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
    bool has_ankan = false, has_kakan = false;
    for (int f = 0; f < 34; ++f) {
        if (pmask_bit(em0, em1, em2, 37 + f)) {
            kan_m |= (1ULL << static_cast<u32>(f));
            if (((sm.pon_mask[self] >> static_cast<u32>(f)) & 1ULL) != 0ULL)
                has_kakan = true;
            else
                has_ankan = true;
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
    // ES-06: track real self discards (ignoring start-of-round None kawa padding for S/W/N!)
    const bool no_calls_or_kans =
        (sm.fuuro_cnt[0] == 0U && sm.fuuro_cnt[1] == 0U && sm.fuuro_cnt[2] == 0U &&
         sm.fuuro_cnt[3] == 0U && sm.ankan_mask[0] == 0ULL && sm.ankan_mask[1] == 0ULL &&
         sm.ankan_mask[2] == 0ULL && sm.ankan_mask[3] == 0ULL);
    const bool is_first_unint = (self_real_disc == 0U && no_calls_or_kans);
    e.flags2 = static_cast<u8>(
        (is_menzen ? kMf2IsMenzen : 0U) | (rii_acc ? kMf2RiichiAcc : 0U) |
        (rii_decl ? kMf2RiichiDecl : 0U) | (at_fur ? kMf2AtFuriten : 0U) |
        ((((f0 >> static_cast<u32>(8 + self)) & 1U) != 0U || is_first_unint) ? kMf2CanWRiichi
                                                                             : 0U) |
        ((((f0 >> static_cast<u32>(12 + self)) & 1U) != 0U) ? kMf2IsIppatsu : 0U) |
        ((((f1 >> 30U) & 1U) != 0U) ? kMf2IsHaitei : 0U) |
        ((((f1 >> 29U) & 1U) != 0U) ? kMf2CanAfterKan : 0U)
    );
    const bool quick_bypass = a.enable_quick_eval && !a.at_kan_select && can_disc && !can_rii &&
        !can_tsumo && !has_ankan && !has_kakan && !can_ryu && (__popcll(disc_aka) == 1);
    // kFlags1 bit 28 = kan_declared; kRoundPack bit 31 = can_robbing_kan.
    const bool robbing_kan = ((((f1 >> 28U) | (rp >> 31U)) & 1U) != 0U) && (target >= 0);
    e.flags3 = static_cast<u8>(
        (robbing_kan ? kMf3RobbingKan : 0U) | (is_first_unint ? kMf3FirstTurnTenhou : 0U) |
        (quick_bypass ? kMf3QuickBypass : 0U) | (is_non_dec ? kMf3NonDecision : 0U) |
        (can_pass ? kMf3CanPass : 0U)
    );
    if (is_non_dec) {
        e.quick_mahcu_action =
            pmask_bit(em0, em1, em2, kActionDummy) ? kActionDummy : kActionKyuushu;
    } else if (quick_bypass) {
        const int only_t = __ffsll(static_cast<long long>(disc_aka)) - 1;
        e.quick_mahcu_action = decode_mortal_to_mahcu_single(e, only_t);
    }

    // Exact libriichi state.shanten (3n+1 pre-tsumo after draw, 3n+2 after chi/pon, clamped >= 0)
    int st_sh = 0;
    if (can_disc && e.last_self_tsumo < 0) {
        st_sh = mortal_shanten_swar(a.tables, e.hm, e.hp, e.hs, e.hz, static_cast<int>(e.len_div3));
    } else {
        st_sh = mortal_shanten_swar(
            a.tables,
            h3n1_m,
            h3n1_p,
            h3n1_s,
            h3n1_z,
            static_cast<int>(e.len_div3)
        );
    }
    e.shanten = static_cast<i8>((st_sh < 0) ? 0 : st_sh);

    // Legal mask46
    if (a.at_kan_select) {
        for (int f = 0; f < 34; ++f) {
            if (((kan_m >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                mask[f] = 1U;
            }
        }
    } else {
        for (int t = 0; t < 37; ++t) {
            if (((disc_aka >> static_cast<u32>(t)) & 1ULL) != 0ULL) {
                mask[t] = 1U;
            }
        }
        if (can_rii)
            mask[37] = 1U;
        if (can_chi_l)
            mask[38] = 1U;
        if (can_chi_m)
            mask[39] = 1U;
        if (can_chi_r)
            mask[40] = 1U;
        if (can_pon)
            mask[41] = 1U;
        if (can_dmk || has_ankan || has_kakan)
            mask[42] = 1U;
        if (can_tsumo || can_ron)
            mask[43] = 1U;
        if (can_ryu)
            mask[44] = 1U;
        if (can_pass)
            mask[45] = 1U;
    }
}

}  // namespace
}  // namespace hydra3::ext::mortal_detail
