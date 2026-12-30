// Shared public token-extension scratch initialization and lane-0 history scan.
#pragma once

#include <cuda_runtime.h>

#include "common_detail.cuh"
#include "public_scratch_detail.cuh"

namespace mahcu::cuda_detail {

__device__ __forceinline__ void init_v73_public_scratch(
    u16* dst,
    const PacketV73Views& views,
    int game,
    int lane,
    V73PubWarpScratch& ws
) noexcept {
    auto* const dst_u4 = reinterpret_cast<uint4*>(dst);
    const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
    for (int idx = lane; idx < kV73TokExtU4; idx += 32) {
        dst_u4[idx] = z4;
    }
    for (int f = lane; f < kTileTypes; f += 32) {
        ws.seen_u32[f] = 0U;
        ws.omote_dora[f] = 0;
        ws.hero_hand[f] = 0U;
    }
    if (lane < 3) {
        ws.passed_mask[lane] = 0ULL;
        ws.genbutsu_full[lane] = 0ULL;
        ws.opp_flush_sig[lane] = 0U;
        ws.opp_n_suits[lane] = 0U;
        ws.opp_target_suit_mask[lane] = 0U;
        ws.opp_has_honor_meld[lane] = 0U;
    }
    if (lane < kPlayers) {
        ws.own_disc_mask[lane] = 0ULL;
        ws.post_riichi_disc[lane] = 0ULL;
        ws.riichi_disc_slot[lane] = -1;
        ws.first_pr_slot[lane] = 255U;
        ws.open_mc[lane] = 0U;
        ws.seen_call[lane] = 0U;
        ws.streak_done[lane] = 0U;
        ws.pc_tsumo_streak[lane] = 0U;
        ws.seat_pr_push[lane] = 0U;
        ws.seat_pc_ted[lane] = 0U;
        ws.seat_opened_fwd[lane] = 0U;
        ws.ev_m_idx[lane] = 0U;
        for (int s = 0; s < 4; ++s) {
            ws.suit_disc_cnt[lane][s] = 0U;
        }
    }
    if (lane == 0) {
        ws.dora_mask = 0ULL;
        ws.hero_held_mask = 0ULL;
        ws.pub_red_mask = 0U;
        ws.active_opp_danger_mask = 0U;
        ws.ev_len_v73 = 0;
        const bool pv = (views.tok_v72_pub_bf16 != nullptr) &&
            (views.tok_v72_pub_bf16
                 [static_cast<std::size_t>(game) * static_cast<std::size_t>(kTokenFloatsV72) +
                  static_cast<std::size_t>(38 * kTokenWidthV72 + 63)] != 0U);
        ws.public_view = pv ? 1U : 0U;
    }
}

template <bool kFromFast>
__device__ __forceinline__ void v73_public_history_lane0(
    fast::DeviceBatch batch,
    const State* states,
    const PacketV73Config& cfg,
    int game,
    const i32* event_lens_opt,
    V73PubWarpScratch& ws
) noexcept {
    u64 dm_loc = 0ULL;
    for (int d = 0; d < ws.n_dora; ++d) {
        const int di = static_cast<int>(ws.dora[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            const int dif = to_tile_type(di);
            ws.seen_u32[dif] += 1U;
            if (cfg.rules.use_red_fives && is_red_tile(di) && dif < 27) {
                ws.pub_red_mask |= 1U << static_cast<u32>(dif / 9);
            }
            const int df = v72_detail::dora_next_face(dif);
            dm_loc |= 1ULL << static_cast<u32>(df);
            ws.omote_dora[df] = static_cast<i8>(ws.omote_dora[df] + 1);
        }
    }
    ws.dora_mask = dm_loc;

    for (int p = 0; p < kPlayers; ++p) {
        ws.r_idx[p] = ws.dc[p];
    }
    u32 passed_done = 0U;
    u64 seen_discs = 0ULL;
    const int actor = ws.actor;
    const bool claim_disc_win =
        (ws.target >= 0 && ws.kan_declared == 0U && ws.last_player >= 0 &&
         ws.last_player < kPlayers);
    const int claim_last_p = claim_disc_win ? ws.last_player : -1;
    const int claim_dist_actor = claim_disc_win ? ((actor - claim_last_p) & 3) : 0;
    bool found_hist_riichi = false;
    for (int stp = ws.rstep - 1; stp >= 0; --stp) {
        int a = 0;
        int act = 0;
        int tg = -1;
        load_hist_entry_v73<kFromFast>(batch, states, game, stp, a, act, tg);
        if (a < 0 || a >= kPlayers) {
            continue;
        }
        const bool is_disc = (act >= 0 && act < kTileTypesWithRed) || act == kActionTsumogiri;
        const bool is_call =
            (act >= kActionPon && act <= kActionChiRRed) || is_self_kan_action(act);
        if (is_disc) {
            int tile = -1;
            bool is_tsumo = (tg == 1 || act == kActionTsumogiri);
            if (ws.r_idx[a] > 0U) {
                const u8 slot = static_cast<u8>(ws.r_idx[a] - 1U);
                ws.r_idx[a] = slot;
                if (static_cast<int>(slot) < kMaxRiverTiles) {
                    const u16 rv = ws.river[a][slot];
                    tile = river_tile(rv);
                    if (tile >= 0) {
                        is_tsumo = river_is_tsumogiri(rv);
                    }
                }
            }
            if (tile < 0 && act >= 0 && act < kTileTypesWithRed) {
                tile = act;
            }
            const bool is_live_claim_disc =
                claim_disc_win && (stp == ws.rstep - 1) && (a == claim_last_p);
            if (a != actor) {
                const int o_a = (a - actor + 3) & 3;
                passed_done |= 1U << static_cast<u32>(o_a);
            }
            if (tile >= 0 && tile < kTileTypesWithRed) {
                const int face = to_tile_type(tile);
                const u64 fbit = 1ULL << static_cast<u32>(face);
#pragma unroll
                for (int o = 0; o < 3; ++o) {
                    if (((passed_done >> static_cast<u32>(o)) & 1U) == 0U) {
                        if (is_live_claim_disc) {
                            const int op = (actor + 1 + o) & 3;
                            const int dist_op = (op - claim_last_p) & 3;
                            if (dist_op > 0 && dist_op < claim_dist_actor) {
                                ws.passed_mask[o] |= fbit;
                            }
                        } else {
                            ws.passed_mask[o] |= fbit;
                        }
                    }
                }
                if (!is_live_claim_disc) {
                    seen_discs |= fbit;
                }
                if (ws.seen_call[a] == 0U) {
                    if (is_tsumo) {
                        if (ws.streak_done[a] == 0U) {
                            ws.pc_tsumo_streak[a] = static_cast<u8>(ws.pc_tsumo_streak[a] + 1U);
                        }
                    } else {
                        ws.streak_done[a] = 1U;
                    }
                }
            }
        } else if (is_call) {
            if (a != actor) {
                const int o_a = (a - actor + 3) & 3;
                passed_done |= 1U << static_cast<u32>(o_a);
            }
            ws.seen_call[a] = 1U;
            ws.streak_done[a] = 1U;
        } else if (act == kActionRiichi) {
            if (ws.post_riichi_disc[a] == 0ULL) {
                ws.post_riichi_disc[a] = seen_discs;
            }
            found_hist_riichi = true;
#pragma unroll
            for (int q = 0; q < kPlayers; ++q) {
                ws.first_pr_slot[q] = static_cast<u8>(ws.r_idx[q] + ((q == a) ? 1U : 0U));
            }
        }
    }
    if (!found_hist_riichi) {
        int best_rt = 255;
        int best_off = kPlayers;
        for (int off = 0; off < kPlayers; ++off) {
            const int p = (ws.dealer + off) & 3;
            const int dcp = static_cast<int>(ws.dc[p]);
            for (int s = 0; s < dcp && s < kMaxRiverTiles; ++s) {
                if (river_is_riichi(ws.river[p][s])) {
                    if (s < best_rt) {
                        best_rt = s;
                        best_off = off;
                    }
                    break;
                }
            }
        }
        if (best_rt < 255) {
            for (int off = 0; off < kPlayers; ++off) {
                const int p = (ws.dealer + off) & 3;
                ws.first_pr_slot[p] = static_cast<u8>((off > best_off) ? best_rt : (best_rt + 1));
            }
        }
    }

    // Forward pass: count seat_post_call_ted AND (when event_lens_opt == nullptr) ev_len_v73.
    const int ev_cap = (cfg.max_events > 1) ? cfg.max_events : kV73MaxEvents;
    int n_ev = 0;
    const bool count_ev = (event_lens_opt == nullptr);
    if (!count_ev) {
        n_ev = clamp_int(event_lens_opt[game], 0, kV73MaxEvents);
    }
    if (ws.rstep > 0) {
        int dora_emitted = 1;
        bool pending_kan_dora = false;
        if (count_ev && ws.n_dora > 0 && ws.dora[0] >= 0 && ws.dora[0] < kTileTypesWithRed) {
            ++n_ev;
        }
        for (int stp = 0; stp < ws.rstep; ++stp) {
            int a = 0;
            int act = 0;
            int tg = -1;
            load_hist_entry_v73<kFromFast>(batch, states, game, stp, a, act, tg);
            if (a < 0 || a >= kPlayers) {
                continue;
            }
            if (act >= kActionPon && act <= kActionChiRRed) {
                ws.seat_opened_fwd[a] = 1U;
            } else if (
                ws.seat_opened_fwd[a] != 0U && act >= 0 && act < kTileTypesWithRed && tg != 1
            ) {
                ws.seat_pc_ted[a] = static_cast<u8>(ws.seat_pc_ted[a] + 1U);
            }
            if (count_ev) {
                if (act >= 0 && act < kTileTypesWithRed) {
                    ++n_ev;
                    if (pending_kan_dora && dora_emitted < ws.n_dora) {
                        const int di = static_cast<int>(ws.dora[dora_emitted++]);
                        if (di >= 0 && di < kTileTypesWithRed) {
                            ++n_ev;
                        }
                        pending_kan_dora = false;
                    }
                } else if (act == kActionRiichi) {
                    ++n_ev;
                } else if (
                    is_self_kan_action(act) || (act >= kActionPon && act <= kActionChiRRed)
                ) {
                    u32 kd = kPubEvPon;
                    bool is_kakan_upgrade = false;
                    if (is_self_kan_action(act)) {
                        const int kf = act - kTileTypesWithRed;
                        const int mc_a = static_cast<int>(ws.mc[a]);
                        const int mi = static_cast<int>(ws.ev_m_idx[a]);
                        const int lim = min_i32_dev(mi, mc_a);
                        for (int sm = 0; sm < lim && sm < kMaxMelds; ++sm) {
                            const u16 prev_mw = ws.melds[a][sm];
                            if (meld_is_added_kan(prev_mw) && meld_target_type(prev_mw) == kf) {
                                is_kakan_upgrade = true;
                                kd = kPubEvKakan;
                                break;
                            }
                        }
                    }
                    if (!is_kakan_upgrade) {
                        const int mi = static_cast<int>(ws.ev_m_idx[a]);
                        if (mi < static_cast<int>(ws.mc[a]) && mi < kMaxMelds) {
                            const u16 mw = ws.melds[a][mi];
                            ws.ev_m_idx[a] = static_cast<u8>(mi + 1);
                            if (!meld_is_empty(mw)) {
                                if (meld_is_chi(mw)) {
                                    kd = kPubEvChi;
                                } else if (meld_is_closed_kan(mw)) {
                                    kd = kPubEvAnkan;
                                } else if (meld_is_added_kan(mw)) {
                                    kd = (act == kActionPon || act == kActionPonRed) ? kPubEvPon
                                                                                     : kPubEvKakan;
                                } else if (meld_is_kan(mw)) {
                                    kd = kPubEvDaiminkan;
                                }
                            }
                        } else if (is_self_kan_action(act)) {
                            kd = kPubEvAnkan;
                        } else if (act == kActionOpenKan) {
                            kd = kPubEvDaiminkan;
                        } else if (is_chi_action(act)) {
                            kd = kPubEvChi;
                        }
                    }
                    ++n_ev;
                    if (kd == kPubEvAnkan) {
                        if (dora_emitted < ws.n_dora) {
                            const int di = static_cast<int>(ws.dora[dora_emitted++]);
                            if (di >= 0 && di < kTileTypesWithRed) {
                                ++n_ev;
                            }
                        }
                    } else if (kd == kPubEvKakan || kd == kPubEvDaiminkan) {
                        pending_kan_dora = true;
                    }
                }
            }
        }
        if (count_ev) {
            while (dora_emitted < ws.n_dora) {
                const int di = static_cast<int>(ws.dora[dora_emitted++]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    ++n_ev;
                }
            }
            ws.ev_len_v73 = min_i32_dev(n_ev, ev_cap);
        } else {
            ws.ev_len_v73 = n_ev;
        }
    } else if (count_ev) {
        for (int d = 0; d < ws.n_dora; ++d) {
            const int di = static_cast<int>(ws.dora[d]);
            if (di >= 0 && di < kTileTypesWithRed) {
                ++n_ev;
            }
        }
        for (int p = 0; p < kPlayers; ++p) {
            const int dcp = static_cast<int>(ws.dc[p]);
            for (int s = 0; s < dcp && s < kMaxRiverTiles; ++s) {
                const u16 rv = ws.river[p][s];
                if (river_tile(rv) >= 0) {
                    n_ev += river_is_riichi(rv) ? 2 : 1;
                }
            }
            const int mcp = static_cast<int>(ws.mc[p]);
            for (int m = 0; m < mcp && m < kMaxMelds; ++m) {
                if (!meld_is_empty(ws.melds[p][m])) {
                    ++n_ev;
                }
            }
        }
        ws.ev_len_v73 = min_i32_dev(n_ev, ev_cap);
    } else {
        ws.ev_len_v73 = n_ev;
    }
}

}  // namespace mahcu::cuda_detail
