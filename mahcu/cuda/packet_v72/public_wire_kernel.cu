// Zero-spill warp-cooperative v7.2 [39, 128] public wire extend kernel.
#include <cuda_runtime.h>

#include "common_detail.cuh"
#include "launch_detail.hpp"
#include "public_scratch_detail.cuh"

namespace mahcu::cuda_detail {
namespace {

template <bool kFromFast>
__global__ void
__launch_bounds__(kV72BlockThreads, kV72PubExtendMinBlocks) v72_wire_extend_public_kernel(
    fast::DeviceBatch batch,
    const State* __restrict__ states,
    PacketV72Config cfg,
    PacketV72PublicViews views
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int game = static_cast<int>(blockIdx.x) * kV72WarpsPerBlock + warp_in_blk;
    if (game >= cfg.games) {
        return;
    }

    __shared__ PubWarpScratch s_all[kV72WarpsPerBlock];
    PubWarpScratch& ws = s_all[warp_in_blk];

    // 1. Copy base v7.1 [39, 64] -> v7.2 [39, 128] cols 0..63 & zero cols 64..127 using ALL 32 lanes!
    const u16* src71 = views.tok_v71_bf16 + static_cast<std::size_t>(game) * kTokenFloatsV71;
    u16* dst72 = views.out_tok72_bf16 + static_cast<std::size_t>(game) * kTokenFloatsV72;
    const auto* src71_u4 = reinterpret_cast<const uint4*>(src71);
    auto* dst72_u4 = reinterpret_cast<uint4*>(dst72);
    const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
    constexpr int kPubU4 = kTokenWidthV72 / 8;  // 16
    for (int idx = lane; idx < kTokenCountV72 * kPubU4; idx += 32) {
        const int row = idx / kPubU4;
        const int c4 = idx - row * kPubU4;
        dst72_u4[idx] = (c4 < 8) ? src71_u4[row * 8 + c4] : z4;
    }

    // 2. Load minimal public state into warp SMEM.
    if constexpr (kFromFast) {
        for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
            ws.river[i / kMaxRiverTiles][i % kMaxRiverTiles] =
                batch.river[fast::aosoa_idx(game, 96, i)];
        }
        if (lane < kPlayers * kMaxMelds) {
            ws.melds[lane >> 2][lane & 3] = batch.melds[fast::aosoa_idx(game, 16, lane)];
        }
        if (lane == 0) {
            const u32 f0 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags0)];
            const u32 f1 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags1)];
            const u32 rp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kRoundPack)];
            const u32 dm = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kDiscAndMeta)];
            const fast::ColdMeta& cm = batch.cold[game];
            ws.actor = static_cast<int>((f1 >> 8U) & 3U);
            ws.dealer = static_cast<int>((f1 >> 10U) & 3U);
            ws.last_player = static_cast<int>((f1 >> 12U) & 7U) - 1;
            ws.target = static_cast<int>((f1 >> 21U) & 0x3FU) - 1;
            ws.kan_declared = static_cast<u8>((f1 >> 28U) & 1U);
            ws.can_after_kan = static_cast<u8>((f1 >> 29U) & 1U);
            ws.round = static_cast<int>(cm.round);
            ws.round_limit = static_cast<u8>(cm.round_limit >= 0 ? cm.round_limit : 0);
            ws.active_nonpub =
                (src71[38 * kTokenWidthV71 + 63] == 0U && (((rp >> 28U) & 3U) == 0U)) ? 1U : 0U;
            ws.kyotaku = static_cast<int>(cm.kyotaku);
            ws.honba = cm.honba;
            const int nd = static_cast<int>(static_cast<i8>(rp & 0xFFU));
            const int ld = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
            ws.wall_rem = clamp_int(nd - ld + 1, 0, 70);
            ws.n_dora = clamp_int(1 + static_cast<int>((rp >> 24U) & 7U), 1, kMaxDoraIndicators);
            ws.round_step =
                clamp_int(static_cast<int>((rp >> 16U) & 0xFFU), 0, kActionHistoryLength);
            u64 dmask = 0ULL;
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                ws.dora[d] = cm.dora_indicators[d];
                if (d < ws.n_dora && ws.dora[d] >= 0 && ws.dora[d] < kTileTypesWithRed) {
                    dmask |= 1ULL << static_cast<u32>(
                                 v72_detail::dora_next_face(to_tile_type(ws.dora[d]))
                             );
                }
            }
            ws.dora_mask = dmask;
            for (int p = 0; p < kPlayers; ++p) {
                const u32 hz = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + p)];
                ws.score[p] = cm.score[p];
                ws.init_wind[p] = cm.init_wind[p];
                ws.seat_wind[p] = cm.seat_wind[p];
                ws.dc[p] = static_cast<u8>((dm >> static_cast<u32>(p * 5)) & 31U);
                ws.mc[p] = static_cast<u8>((hz >> 24U) & 7U);
                ws.n_kan[p] = static_cast<u8>((hz >> 27U) & 7U);
                ws.riichi[p] = static_cast<u8>((f0 >> static_cast<u32>(p)) & 1U);
                ws.concealed[p] = static_cast<u8>((f0 >> static_cast<u32>(24 + p)) & 1U);
            }
        }
    } else {
        const State& st = states[game];
        for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
            ws.river[i / kMaxRiverTiles][i % kMaxRiverTiles] =
                st.players.river[i / kMaxRiverTiles][i % kMaxRiverTiles];
        }
        if (lane < kPlayers * kMaxMelds) {
            ws.melds[lane >> 2][lane & 3] = st.players.melds[lane >> 2][lane & 3];
        }
        if (lane == 0) {
            ws.actor = static_cast<int>(st.current_player);
            ws.dealer = static_cast<int>(st.round.dealer);
            ws.last_player = static_cast<int>(st.round.last_player);
            ws.target = static_cast<int>(st.round.target);
            ws.kan_declared = st.round.kan_declared ? 1U : 0U;
            ws.can_after_kan = st.round.can_after_kan ? 1U : 0U;
            ws.round = static_cast<int>(st.round.round);
            ws.round_limit = static_cast<u8>(st.round.round_limit >= 0 ? st.round.round_limit : 0);
            ws.active_nonpub =
                (src71[38 * kTokenWidthV71 + 63] == 0U && st.terminated == 0 && st.truncated == 0)
                ? 1U
                : 0U;
            ws.kyotaku = static_cast<int>(st.round.kyotaku);
            ws.honba = st.round.honba;
            ws.wall_rem = clamp_int(
                static_cast<int>(st.round.next_deck_ix) - static_cast<int>(st.round.last_deck_ix) +
                    1,
                0,
                70
            );
            ws.n_dora =
                clamp_int(1 + static_cast<int>(st.round.n_kan_doras), 1, kMaxDoraIndicators);
            ws.round_step =
                clamp_int(static_cast<int>(st.round.round_step), 0, kActionHistoryLength);
            u64 dmask = 0ULL;
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                ws.dora[d] = st.round.dora_indicators[d];
                if (d < ws.n_dora && ws.dora[d] >= 0 && ws.dora[d] < kTileTypesWithRed) {
                    dmask |= 1ULL << static_cast<u32>(
                                 v72_detail::dora_next_face(to_tile_type(ws.dora[d]))
                             );
                }
            }
            ws.dora_mask = dmask;
            for (int p = 0; p < kPlayers; ++p) {
                ws.score[p] = st.round.score[p];
                ws.init_wind[p] = st.round.init_wind[p];
                ws.seat_wind[p] = st.round.seat_wind[p];
                ws.dc[p] = static_cast<u8>(st.players.discard_counts[p]);
                ws.mc[p] = static_cast<u8>(st.players.meld_counts[p]);
                ws.n_kan[p] = static_cast<u8>(st.players.n_kan[p]);
                ws.riichi[p] = st.players.riichi[p] ? 1U : 0U;
                ws.concealed[p] = st.players.is_hand_concealed[p] ? 1U : 0U;
            }
        }
    }

    // Zero river analytics & load seen[0..33] + hero_is_tenpai_now from v7.1 base in parallel!
    const u16 bf_sh0 = f2bf(1.0F);
    bool lane_hero_tp = false;
    for (int f = lane; f < kTileTypes; f += 32) {
        const u16* r71 = src71 + f * kTokenWidthV71;
        ws.seen[f] =
            static_cast<u8>(static_cast<int>(v72_detail::bf16_bits_to_float(r71[4]) * 4.0F + 0.5F));
        if (r71[16] != 0U || r71[18] == bf_sh0) {
            lane_hero_tp = true;
        }
        for (int o = 0; o < 3; ++o) {
            ws.opp_disc_cnt[o][f] = 0U;
            ws.opp_first_slot[o][f] = -1;
            ws.opp_pr_ted[o][f] = 0U;
            ws.opp_pr_tsumo[o][f] = 0U;
            ws.opp_red5[o][f] = 0U;
            ws.opp_pc_disc[o][f] = 0U;
            ws.uncalled_cnt[o][f] = 0U;
            ws.uncalled_min_age[o][f] = 255U;
        }
    }
    const u32 hero_tp_ballot = __ballot_sync(0xFFFFFFFFU, lane_hero_tp);
    if (lane == 0) {
        ws.hero_is_tenpai_now = (hero_tp_ballot != 0U) ? 1U : 0U;
    }
    if (lane < 3) {
        ws.opp_riichi_decl[lane] = -1;
        ws.passed_mask[lane] = 0ULL;
        ws.early_soto[lane] = 0ULL;
    }
    if (lane < kPlayers) {
        ws.own_disc_mask[lane] = 0ULL;
        ws.post_riichi_disc[lane] = 0ULL;
        ws.pf_ted_mask[lane] = 0ULL;
        ws.riichi_disc_slot[lane] = -1;
        ws.riichi_step[lane] = -1;
        ws.first_pr_slot[lane] = 255U;
        ws.open_mc[lane] = 0U;
        ws.seen_call[lane] = 0U;
        ws.streak_done[lane] = 0U;
        ws.pc_tsumo_streak[lane] = 0U;
        ws.has_pf_ted[lane] = 0U;
        for (int s = 0; s < 4; ++s) {
            ws.suit_disc_cnt[lane][s] = 0U;
        }
    }
    __syncwarp();

    // 3a. Single backward scan of action_history[0..round_step-1] on lane 0 (SMEM arrays -> STACK: 0!).
    // Computes exact per-seat causal first_pr_slot[0..3] (B-2a: captures same-turn ippatsu pushes and
    // Pon/Chi-desynchronized rivers) alongside passed_mask, riichi_step, post_riichi_disc, and pf_ted.
    if (lane == 0) {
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
        for (int stp = ws.round_step - 1; stp >= 0; --stp) {
            int a = 0;
            int act = 0;
            int tg = -1;
            if constexpr (kFromFast) {
                const u16 w = batch.history[fast::aosoa_idx(game, kActionHistoryLength, stp)];
                a = static_cast<int>((w >> 9U) & 3U);
                act = static_cast<int>(w & 0x7FU);
                tg = static_cast<int>((w >> 7U) & 3U) - 1;
            } else {
                const State& st = states[game];
                a = static_cast<int>(st.round.action_history[0][stp]);
                act = static_cast<int>(st.round.action_history[1][stp]) & 0x7F;
                tg = static_cast<int>(st.round.action_history[2][stp]);
            }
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
                    claim_disc_win && (stp == ws.round_step - 1) && (a == claim_last_p);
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
                                ws.pc_tsumo_streak[a] += 1U;
                            }
                        } else {
                            ws.streak_done[a] = 1U;
                            ws.has_pf_ted[a] = 1U;
                            ws.pf_ted_mask[a] |= fbit;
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
                if (ws.riichi_step[a] < 0) {
                    ws.riichi_step[a] = static_cast<i16>(stp);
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
                    ws.first_pr_slot[p] =
                        static_cast<u8>((off > best_off) ? best_rt : (best_rt + 1));
                }
            }
        }
    }
    __syncwarp();

    // 3b. Scan all 4 players' per-player river stats + open_mc in PARALLEL on lanes 0..3!
    if (lane < kPlayers) {
        const int rel = lane;
        const int p = (ws.actor + rel) & 3;
        const int dcp = static_cast<int>(ws.dc[p]);
        const int mcp = static_cast<int>(ws.mc[p]);
        const int fpr = static_cast<int>(ws.first_pr_slot[p]);
        int omc = 0;
        for (int m = 0; m < mcp && m < kMaxMelds; ++m) {
            const u16 mw = ws.melds[p][m];
            if (!meld_is_empty(mw) && !meld_is_closed_kan(mw)) {
                ++omc;
            }
        }
        ws.open_mc[p] = static_cast<u8>(omc);
        int last_ted = -1;
        int pr_push = 0;
        int red_disc = 0;
        u64 own_m = 0ULL;
        u64 esoto = 0ULL;
        int sc0 = 0;
        int sc1 = 0;
        int sc2 = 0;
        int sc3 = 0;
        for (int s = 0; s < dcp && s < kMaxRiverTiles; ++s) {
            const u16 rv = ws.river[p][s];
            const int tile = river_tile(rv);
            if (tile < 0) {
                continue;
            }
            const int f = to_tile_type(tile);
            const bool tsumo = river_is_tsumogiri(rv);
            const bool rii = river_is_riichi(rv);
            const bool red = is_red_tile(tile);
            own_m |= 1ULL << static_cast<u32>(f);
            if (f < 9) {
                ++sc0;
            } else if (f < 18) {
                ++sc1;
            } else if (f < 27) {
                ++sc2;
            } else {
                ++sc3;
            }
            if (rii) {
                ws.riichi_disc_slot[p] = static_cast<i8>(s);
            }
            if (!tsumo) {
                last_ted = s;
            }
            if (red) {
                ++red_disc;
            }
            if (s >= fpr && !tsumo) {
                ++pr_push;
            }
            if (rel >= 1) {
                const int o = rel - 1;
                ws.opp_disc_cnt[o][f] += 1U;
                if (ws.opp_first_slot[o][f] < 0) {
                    ws.opp_first_slot[o][f] = static_cast<i8>(s);
                }
                if (s < 6 && f < 27 && (ws.riichi[p] != 0U || omc >= 2)) {
                    const int rd = f % 9;
                    const int base = f - rd;
                    if (rd == 2) {
                        esoto |= (3ULL << static_cast<u32>(base));
                    } else if (rd == 3) {
                        esoto |= (7ULL << static_cast<u32>(base));
                    } else if (rd == 5) {
                        esoto |= (7ULL << static_cast<u32>(base + 6));
                    } else if (rd == 6) {
                        esoto |= (3ULL << static_cast<u32>(base + 7));
                    }
                }
                if (s >= fpr) {
                    if (tsumo) {
                        ws.opp_pr_tsumo[o][f] += 1U;
                    } else {
                        ws.opp_pr_ted[o][f] += 1U;
                    }
                }
                if (red) {
                    ws.opp_red5[o][f] = 1U;
                }
                if (rii) {
                    ws.opp_riichi_decl[o] = static_cast<i8>(f);
                }
                if (mcp > 0 && s + 4 >= dcp) {
                    ws.opp_pc_disc[o][f] = 1U;
                }
            }
        }
        ws.own_disc_mask[p] = own_m;
        ws.suit_disc_cnt[p][0] = static_cast<u8>(sc0);
        ws.suit_disc_cnt[p][1] = static_cast<u8>(sc1);
        ws.suit_disc_cnt[p][2] = static_cast<u8>(sc2);
        ws.suit_disc_cnt[p][3] = static_cast<u8>(sc3);
        if (rel >= 1) {
            ws.early_soto[rel - 1] = esoto;
        }
        const int ts = (last_ted < 0) ? dcp : (dcp - 1 - last_ted);
        ws.ts_streak[p] = static_cast<u8>(ts);
        ws.pc_streak[p] = (mcp > 0) ? static_cast<u8>(ts) : 0U;
        ws.pr_push[p] = static_cast<u8>(pr_push);
        ws.red5_disc[p] = static_cast<u8>(red_disc);
    }

    // 3c. Compute strictly public Uncalled-Tile Exposure in PARALLEL across all 3 opponents (lanes 0..2)!
    if (lane < 3) {
        const int o = lane;
        const int op = (ws.actor + 1 + o) & 3;
        if (ws.riichi[op] == 0U) {
            for (int p = 0; p < kPlayers; ++p) {
                if (p == op) {
                    continue;
                }
                const bool is_shimo = (op == ((p + 1) & 3));
                const int dcp = static_cast<int>(ws.dc[p]);
                for (int s = 0; s < dcp && s < kMaxRiverTiles; ++s) {
                    const u16 rv = ws.river[p][s];
                    const int tile = river_tile(rv);
                    if (tile < 0 || river_is_called_away(rv)) {
                        continue;
                    }
                    const int f = to_tile_type(tile);
                    ws.uncalled_cnt[o][f] += (is_shimo && f < 27) ? 2U : 1U;
                    const u8 age = static_cast<u8>(dcp - 1 - s);
                    if (age < ws.uncalled_min_age[o][f]) {
                        ws.uncalled_min_age[o][f] = age;
                    }
                }
            }
        }
    }

    if (views.out_events_u32 != nullptr) {
        const int ev_cap = (cfg.max_events > 1) ? cfg.max_events : kMaxEventsV72;
        u32* ev_dst = views.out_events_u32 +
            static_cast<std::size_t>(game) * static_cast<std::size_t>(ev_cap);
        for (int i = lane; i < ev_cap; i += 32) {
            ev_dst[i] = 0U;
        }
        __syncwarp();
        if (lane == 0) {
            int n_ev = 0;
            // Preserves initial dora indicator at slot 0 and keeps the most recent (ev_cap - 1)
            // chronological events whenever a round exceeds ev_cap events (never dropping late melds).
            auto push = [&](u32 rs, u32 kd, u32 t37, u32 pr, u32 tb, u32 lo) {
                const u32 packed = (rs & 3U) | ((kd & 15U) << 2U) | ((t37 & 63U) << 6U) |
                    ((pr & 1U) << 12U) | ((tb & 7U) << 13U) | ((lo & 63U) << 16U);
                if (n_ev < ev_cap) {
                    ev_dst[n_ev++] = packed;
                } else {
                    for (int k = 1; k + 1 < ev_cap; ++k) {
                        ev_dst[k] = ev_dst[k + 1];
                    }
                    ev_dst[ev_cap - 1] = packed;
                }
            };
            if (ws.round_step > 0) {
                if (ws.n_dora > 0 && ws.dora[0] >= 0 && ws.dora[0] < kTileTypesWithRed) {
                    push(0U, kPubEvDoraReveal, static_cast<u32>(ws.dora[0]), 0U, 0U, 0U);
                }
                int dora_emitted = 1;
                for (int p = 0; p < kPlayers; ++p) {
                    ws.ev_m_idx[p] = 0U;
                }
                u32 any_rii = 0U;
                int disc_cnt = 0;
                bool pending_kan_dora = false;
                auto load_hist = [&](int stp, int& p_out, int& act_out, int& tg_out) {
                    if constexpr (kFromFast) {
                        const u16 w =
                            batch.history[fast::aosoa_idx(game, kActionHistoryLength, stp)];
                        p_out = static_cast<int>((w >> 9U) & 3U);
                        act_out = static_cast<int>(w & 0x7FU);
                        tg_out = static_cast<int>((w >> 7U) & 3U) - 1;
                    } else {
                        const State& st = states[game];
                        p_out = static_cast<int>(st.round.action_history[0][stp]) & 3;
                        act_out = static_cast<int>(st.round.action_history[1][stp]) & 0x7F;
                        tg_out = static_cast<int>(st.round.action_history[2][stp]);
                    }
                };
                for (int stp = 0; stp < ws.round_step; ++stp) {
                    int p = 0;
                    int act = 0;
                    int tg = -1;
                    load_hist(stp, p, act, tg);
                    const u32 rel = static_cast<u32>((p - ws.actor + kPlayers) & 3);
                    const u32 tb = static_cast<u32>(clamp_int(disc_cnt / 12, 0, 7));
                    if (act >= 0 && act < kTileTypesWithRed) {
                        const u32 kd = (tg == 1) ? kPubEvDiscTsumo : kPubEvDiscTed;
                        push(rel, kd, static_cast<u32>(act), any_rii, tb, 0U);
                        ++disc_cnt;
                        if (pending_kan_dora && dora_emitted < ws.n_dora) {
                            const int di = static_cast<int>(ws.dora[dora_emitted++]);
                            if (di >= 0 && di < kTileTypesWithRed) {
                                push(0U, kPubEvDoraReveal, static_cast<u32>(di), any_rii, tb, 0U);
                            }
                            pending_kan_dora = false;
                        }
                    } else if (act == kActionRiichi) {
                        u32 decl_t = 0U;
                        if (stp + 1 < ws.round_step) {
                            int np = 0;
                            int nact = 0;
                            int ntg = -1;
                            load_hist(stp + 1, np, nact, ntg);
                            if (np == p && nact >= 0 && nact < kTileTypesWithRed) {
                                decl_t = static_cast<u32>(nact);
                            }
                        }
                        push(rel, kPubEvRiichi, decl_t, any_rii, tb, 0U);
                        any_rii = 1U;
                    } else if (
                        is_self_kan_action(act) || (act >= kActionPon && act <= kActionChiRRed)
                    ) {
                        u32 kd = kPubEvPon;
                        u32 t37 = 0U;
                        u32 lo = 0U;
                        bool is_kakan_upgrade = false;
                        if (is_self_kan_action(act)) {
                            const int kf = act - kTileTypesWithRed;
                            const int mc = static_cast<int>(ws.mc[p]);
                            const int mi = static_cast<int>(ws.ev_m_idx[p]);
                            const int scan_lim = (mi < mc) ? mi : mc;
                            for (int sm = 0; sm < scan_lim && sm < kMaxMelds; ++sm) {
                                const u16 prev_mw = ws.melds[p][sm];
                                if (meld_is_added_kan(prev_mw) && meld_target_type(prev_mw) == kf) {
                                    is_kakan_upgrade = true;
                                    kd = kPubEvKakan;
                                    t37 = static_cast<u32>(kf);
                                    lo = static_cast<u32>(kf);
                                    break;
                                }
                            }
                        }
                        if (!is_kakan_upgrade) {
                            const int mi = static_cast<int>(ws.ev_m_idx[p]);
                            if (mi < static_cast<int>(ws.mc[p]) && mi < kMaxMelds) {
                                const u16 mw = ws.melds[p][mi];
                                ws.ev_m_idx[p] = static_cast<u8>(mi + 1);
                                if (!meld_is_empty(mw)) {
                                    const int tf = meld_target_type(mw);
                                    t37 = static_cast<u32>(meld_target_tile(mw));
                                    lo = static_cast<u32>(tf);
                                    if (meld_is_chi(mw)) {
                                        kd = kPubEvChi;
                                        lo = static_cast<u32>(
                                            clamp_int(tf - chi_index(meld_action(mw)), 0, 33)
                                        );
                                    } else if (meld_is_closed_kan(mw)) {
                                        kd = kPubEvAnkan;
                                    } else if (meld_is_added_kan(mw)) {
                                        kd = (act == kActionPon || act == kActionPonRed)
                                            ? kPubEvPon
                                            : kPubEvKakan;
                                    } else if (meld_is_kan(mw)) {
                                        kd = kPubEvDaiminkan;
                                    }
                                }
                            } else if (is_self_kan_action(act)) {
                                kd = kPubEvAnkan;
                                t37 = static_cast<u32>(act - kTileTypesWithRed);
                                lo = t37;
                            } else if (act == kActionOpenKan) {
                                kd = kPubEvDaiminkan;
                            } else if (is_chi_action(act)) {
                                kd = kPubEvChi;
                            }
                        }
                        push(rel, kd, t37, any_rii, tb, lo);
                        if (kd == kPubEvAnkan) {
                            if (dora_emitted < ws.n_dora) {
                                const int di = static_cast<int>(ws.dora[dora_emitted++]);
                                if (di >= 0 && di < kTileTypesWithRed) {
                                    push(
                                        0U,
                                        kPubEvDoraReveal,
                                        static_cast<u32>(di),
                                        any_rii,
                                        tb,
                                        0U
                                    );
                                }
                            }
                        } else if (kd == kPubEvKakan || kd == kPubEvDaiminkan) {
                            pending_kan_dora = true;
                        }
                    }
                }
                while (dora_emitted < ws.n_dora) {
                    const int di = static_cast<int>(ws.dora[dora_emitted++]);
                    if (di >= 0 && di < kTileTypesWithRed) {
                        const u32 tb = static_cast<u32>(clamp_int(disc_cnt / 12, 0, 7));
                        push(0U, kPubEvDoraReveal, static_cast<u32>(di), any_rii, tb, 0U);
                    }
                }
            } else {
                // Fallback for synthetic test States constructed without action_history.
                for (int d = 0; d < ws.n_dora; ++d) {
                    const int di = static_cast<int>(ws.dora[d]);
                    if (di >= 0 && di < kTileTypesWithRed) {
                        push(0U, kPubEvDoraReveal, static_cast<u32>(di), 0U, 0U, 0U);
                    }
                }
                int max_dc = 0;
                for (int p = 0; p < kPlayers; ++p) {
                    if (static_cast<int>(ws.dc[p]) > max_dc) {
                        max_dc = static_cast<int>(ws.dc[p]);
                    }
                }
                u32 any_rii = 0U;
                for (int s = 0; s < max_dc && s < kMaxRiverTiles; ++s) {
                    const u32 tb = static_cast<u32>(clamp_int(s / 3, 0, 7));
                    for (int off = 0; off < kPlayers; ++off) {
                        const int p = (ws.dealer + off) & 3;
                        if (s >= static_cast<int>(ws.dc[p])) {
                            continue;
                        }
                        const u16 rv = ws.river[p][s];
                        const int tile = river_tile(rv);
                        if (tile < 0) {
                            continue;
                        }
                        const u32 rel = static_cast<u32>((p - ws.actor + kPlayers) & 3);
                        if (river_is_riichi(rv)) {
                            push(rel, kPubEvRiichi, static_cast<u32>(tile), any_rii, tb, 0U);
                            any_rii = 1U;
                        }
                        const u32 kd = river_is_tsumogiri(rv) ? kPubEvDiscTsumo : kPubEvDiscTed;
                        push(rel, kd, static_cast<u32>(tile), any_rii, tb, 0U);
                    }
                }
                for (int off = 0; off < kPlayers; ++off) {
                    const int p = (ws.dealer + off) & 3;
                    const u32 rel = static_cast<u32>((p - ws.actor + kPlayers) & 3);
                    const int mcp = static_cast<int>(ws.mc[p]);
                    for (int m = 0; m < mcp && m < kMaxMelds; ++m) {
                        const u16 mw = ws.melds[p][m];
                        if (meld_is_empty(mw)) {
                            continue;
                        }
                        const int tf = meld_target_type(mw);
                        const u32 t37 = static_cast<u32>(meld_target_tile(mw));
                        u32 kd = kPubEvPon;
                        u32 lo = static_cast<u32>(tf);
                        if (meld_is_chi(mw)) {
                            kd = kPubEvChi;
                            lo =
                                static_cast<u32>(clamp_int(tf - chi_index(meld_action(mw)), 0, 33));
                        } else if (meld_is_closed_kan(mw)) {
                            kd = kPubEvAnkan;
                        } else if (meld_is_added_kan(mw)) {
                            kd = kPubEvKakan;
                        } else if (meld_is_kan(mw)) {
                            kd = kPubEvDaiminkan;
                        }
                        push(rel, kd, t37, any_rii, 7U, lo);
                    }
                }
            }
            if (views.out_event_lens != nullptr) {
                views.out_event_lens[game] = n_ev;
            }
        }
    }
    __syncwarp();

    // Finalize post-call mask & genbutsu_full on lanes 0..3 before tile/seat/match stores.
    if (lane < kPlayers) {
        if (ws.open_mc[lane] == 0U) {
            ws.pc_tsumo_streak[lane] = 0U;
            ws.has_pf_ted[lane] = 0U;
            ws.pf_ted_mask[lane] = 0ULL;
        }
    }
    if (lane < 3) {
        const int op = (ws.actor + 1 + lane) & 3;
        ws.genbutsu_full[lane] = ws.own_disc_mask[op] |
            ((ws.riichi[op] != 0U) ? ws.post_riichi_disc[op] : 0ULL) | ws.passed_mask[lane];
    }
    __syncwarp();

    // 4. Populate tile rows 0..33 cols 64..111 via 6 packed 16-byte uint4 stores!
    // Emit r4[0..1], r4[2..3], r4[4], r4[5] sequentially to keep peak live regs well below 64 (STACK: 0!).
    for (int f = lane; f < kTileTypes; f += 32) {
        auto* r4 = reinterpret_cast<uint4*>(dst72 + f * kTokenWidthV72 + 64);
        {
            const u16 c64_0 = f2bf(static_cast<float>(ws.opp_disc_cnt[0][f]) * 0.25F);
            const u16 c64_1 = f2bf(static_cast<float>(ws.opp_disc_cnt[1][f]) * 0.25F);
            const u16 c64_2 = f2bf(static_cast<float>(ws.opp_disc_cnt[2][f]) * 0.25F);
            const int fs0 = static_cast<int>(ws.opp_first_slot[0][f]);
            const int fs1 = static_cast<int>(ws.opp_first_slot[1][f]);
            const int fs2 = static_cast<int>(ws.opp_first_slot[2][f]);
            const u16 c67_0 =
                f2bf(fs0 >= 0 ? clamp01(1.0F - __fdiv_rn(static_cast<float>(fs0), 18.0F)) : 0.0F);
            const u16 c67_1 =
                f2bf(fs1 >= 0 ? clamp01(1.0F - __fdiv_rn(static_cast<float>(fs1), 18.0F)) : 0.0F);
            const u16 c67_2 =
                f2bf(fs2 >= 0 ? clamp01(1.0F - __fdiv_rn(static_cast<float>(fs2), 18.0F)) : 0.0F);
            const u16 c70_0 = f2bf(clamp01(static_cast<float>(ws.opp_pr_ted[0][f]) * 0.25F));
            const u16 c70_1 = f2bf(clamp01(static_cast<float>(ws.opp_pr_tsumo[0][f]) * 0.25F));
            r4[0] = make_uint4(
                pack2(c64_0, c64_1),
                pack2(c64_2, c67_0),
                pack2(c67_1, c67_2),
                pack2(c70_0, c70_1)
            );
        }
        {
            const u16 c70_2 = f2bf(clamp01(static_cast<float>(ws.opp_pr_ted[1][f]) * 0.25F));
            const u16 c70_3 = f2bf(clamp01(static_cast<float>(ws.opp_pr_tsumo[1][f]) * 0.25F));
            const u16 c70_4 = f2bf(clamp01(static_cast<float>(ws.opp_pr_ted[2][f]) * 0.25F));
            const u16 c70_5 = f2bf(clamp01(static_cast<float>(ws.opp_pr_tsumo[2][f]) * 0.25F));
            const u16 c76_0 = f2bf(ws.opp_red5[0][f] != 0U ? 1.0F : 0.0F);
            const u16 c76_1 = f2bf(ws.opp_red5[1][f] != 0U ? 1.0F : 0.0F);
            const u16 c76_2 = f2bf(ws.opp_red5[2][f] != 0U ? 1.0F : 0.0F);
            const u16 c79_0 = f2bf(clamp01(static_cast<float>(ws.uncalled_cnt[0][f]) * 0.25F));
            r4[1] = make_uint4(
                pack2(c70_2, c70_3),
                pack2(c70_4, c70_5),
                pack2(c76_0, c76_1),
                pack2(c76_2, c79_0)
            );
        }
        {
            auto outer_matagi = [&](int o, u16& out_o, u16& out_m) {
                const int rf = static_cast<int>(ws.opp_riichi_decl[o]);
                float is_outer = 0.0F;
                float is_matagi = 0.0F;
                if (rf >= 0 && rf < 27 && f < 27 && (rf / 9) == (f / 9)) {
                    const int rr = rf % 9;
                    const int fr = f % 9;
                    const int diff = fr - rr;
                    if ((rr <= 4 && fr < rr) || (rr >= 4 && fr > rr)) {
                        is_outer = 1.0F;
                    }
                    if (diff == -2 || diff == -1 || diff == 1 || diff == 2) {
                        is_matagi = 1.0F;
                    }
                }
                out_o = f2bf(is_outer);
                out_m = f2bf(is_matagi);
            };
            const u8 ma0 = ws.uncalled_min_age[0][f];
            const u8 ma1 = ws.uncalled_min_age[1][f];
            const u8 ma2 = ws.uncalled_min_age[2][f];
            const u16 c79_1 = f2bf(
                ma0 == 255U ? 0.0F : clamp01(1.0F - __fdiv_rn(static_cast<float>(ma0), 18.0F))
            );
            const u16 c79_2 = f2bf(clamp01(static_cast<float>(ws.uncalled_cnt[1][f]) * 0.25F));
            const u16 c79_3 = f2bf(
                ma1 == 255U ? 0.0F : clamp01(1.0F - __fdiv_rn(static_cast<float>(ma1), 18.0F))
            );
            const u16 c79_4 = f2bf(clamp01(static_cast<float>(ws.uncalled_cnt[2][f]) * 0.25F));
            const u16 c79_5 = f2bf(
                ma2 == 255U ? 0.0F : clamp01(1.0F - __fdiv_rn(static_cast<float>(ma2), 18.0F))
            );
            u16 c85_0 = 0U;
            u16 c85_1 = 0U;
            u16 c85_2 = 0U;
            u16 c85_3 = 0U;
            u16 c85_4 = 0U;
            u16 c85_5 = 0U;
            outer_matagi(0, c85_0, c85_1);
            outer_matagi(1, c85_2, c85_3);
            r4[2] = make_uint4(
                pack2(c79_1, c79_2),
                pack2(c79_3, c79_4),
                pack2(c79_5, c85_0),
                pack2(c85_1, c85_2)
            );
            outer_matagi(2, c85_4, c85_5);
            const u16 c91_0 = f2bf(ws.opp_pc_disc[0][f] != 0U ? 1.0F : 0.0F);
            const u16 c91_1 = f2bf(ws.opp_pc_disc[1][f] != 0U ? 1.0F : 0.0F);
            const u16 c91_2 = f2bf(ws.opp_pc_disc[2][f] != 0U ? 1.0F : 0.0F);
            const u16 c94 = f2bf(
                (ws.opp_pc_disc[0][f] | ws.opp_pc_disc[1][f] | ws.opp_pc_disc[2][f]) ? 1.0F : 0.0F
            );
            const u16 c95 = f2bf(v72_detail::is_green_face(f) ? 1.0F : 0.0F);
            r4[3] = make_uint4(
                pack2(c85_3, c85_4),
                pack2(c85_5, c91_0),
                pack2(c91_1, c91_2),
                pack2(c94, c95)
            );
        }

        const u64 fbit = 1ULL << static_cast<u32>(f);
        {
            const u16 c96 = f2bf((ws.passed_mask[0] & fbit) != 0ULL ? 1.0F : 0.0F);
            const u16 c97 = f2bf((ws.passed_mask[1] & fbit) != 0ULL ? 1.0F : 0.0F);
            const u16 c98 = f2bf((ws.passed_mask[2] & fbit) != 0ULL ? 1.0F : 0.0F);
            float adj_kabe = 0.0F;
            float no_chance = 0.0F;
            float one_chance = 0.0F;
            float pf_danger = 0.0F;
            if (f < 27) {
                const int r = f % 9;
                int n_sh = 0;
                int sum_sc = 0;
                if (r >= 2) {
                    ++n_sh;
                    const u8 s1 = ws.seen[f - 2];
                    const u8 s2 = ws.seen[f - 1];
                    sum_sc += (s1 >= 4U || s2 >= 4U) ? 2 : ((s1 >= 3U || s2 >= 3U) ? 1 : 0);
                }
                if (r <= 6) {
                    ++n_sh;
                    const u8 s1 = ws.seen[f + 1];
                    const u8 s2 = ws.seen[f + 2];
                    sum_sc += (s1 >= 4U || s2 >= 4U) ? 2 : ((s1 >= 3U || s2 >= 3U) ? 1 : 0);
                }
                adj_kabe = __fdiv_rn(static_cast<float>(sum_sc), static_cast<float>(2 * n_sh));
                if (r <= 2 || r >= 6) {
                    int k_min = 4;
                    if (r >= 2) {
                        const int s_lo = static_cast<int>(ws.seen[f - 2]);
                        const int s_hi = static_cast<int>(ws.seen[f - 1]);
                        const int b = (s_lo > s_hi) ? s_lo : s_hi;
                        if (b < k_min) {
                            k_min = b;
                        }
                    }
                    if (r >= 1 && r <= 7) {
                        const int s_lo = static_cast<int>(ws.seen[f - 1]);
                        const int s_hi = static_cast<int>(ws.seen[f + 1]);
                        const int b = (s_lo > s_hi) ? s_lo : s_hi;
                        if (b < k_min) {
                            k_min = b;
                        }
                    }
                    if (r <= 6) {
                        const int s_lo = static_cast<int>(ws.seen[f + 1]);
                        const int s_hi = static_cast<int>(ws.seen[f + 2]);
                        const int b = (s_lo > s_hi) ? s_lo : s_hi;
                        if (b < k_min) {
                            k_min = b;
                        }
                    }
                    no_chance = (k_min >= 4) ? 1.0F : 0.0F;
                    one_chance = (k_min == 3) ? 1.0F : 0.0F;
                }
                u64 adj_m = 0ULL;
                if (r >= 2) {
                    adj_m |= 1ULL << static_cast<u32>(f - 2);
                }
                if (r >= 1) {
                    adj_m |= 1ULL << static_cast<u32>(f - 1);
                }
                if (r <= 7) {
                    adj_m |= 1ULL << static_cast<u32>(f + 1);
                }
                if (r <= 6) {
                    adj_m |= 1ULL << static_cast<u32>(f + 2);
                }
                int pf_cnt = 0;
                const int a_loc = ws.actor;
#pragma unroll
                for (int o = 0; o < 3; ++o) {
                    const int op = (a_loc + 1 + o) & 3;
                    if (ws.open_mc[op] > 0U && (ws.pf_ted_mask[op] & adj_m) != 0ULL) {
                        ++pf_cnt;
                    }
                }
                pf_danger = __fdiv_rn(static_cast<float>(pf_cnt), 3.0F);
            } else {
                const u8 sf = ws.seen[f];
                adj_kabe = (sf >= 3U) ? 1.0F : ((sf == 2U) ? 0.5F : 0.0F);
            }
            const u64 soto = ws.early_soto[0] | ws.early_soto[1] | ws.early_soto[2];
            r4[4] = make_uint4(
                pack2(c96, c97),
                pack2(c98, f2bf(adj_kabe)),
                pack2(f2bf(no_chance), f2bf(one_chance)),
                pack2(f2bf((soto & fbit) != 0ULL ? 1.0F : 0.0F), f2bf(pf_danger))
            );
        }

        {
            const u16* r71 = src71 + f * kTokenWidthV71;
            const u16 sh0_b = f2bf(1.0F);
            const u16 sh1_b = f2bf(__fdiv_rn(6.0F, 7.0F));
            float v104 = 0.0F;
            if (r71[16] != 0U && ws.seen[f] < 4U) {
                v104 = 1.0F;
            } else if (r71[24] != 0U) {
                if (r71[18] == sh0_b) {
                    v104 = 1.0F;
                } else if (r71[18] == sh1_b) {
                    v104 = 0.5F;
                }
            }
            const u16 c104 = f2bf(v104);
            const u16 c105 = r71[22];
            const u16 c106 = f2bf(clamp01(v72_detail::bf16_bits_to_float(r71[24])));

            float dora_prox = 0.0F;
            const u64 dm = ws.dora_mask;
            if ((dm & fbit) != 0ULL) {
                dora_prox = 1.0F;
            } else if (f < 27) {
                const int r = f % 9;
                const bool lo = (r > 0) && ((dm & (1ULL << static_cast<u32>(f - 1))) != 0ULL);
                const bool hi = (r < 8) && ((dm & (1ULL << static_cast<u32>(f + 1))) != 0ULL);
                if (lo || hi) {
                    dora_prox = 0.5F;
                }
            }
            const u16 c107 = f2bf(dora_prox);

            float max_suji_d = 0.0F;
            const int a_loc = ws.actor;
#pragma unroll
            for (int o = 0; o < 3; ++o) {
                const int op = (a_loc + 1 + o) & 3;
                if (ws.riichi[op] == 0U && ws.open_mc[op] < 2U) {
                    continue;
                }
                const u64 gm = ws.genbutsu_full[o];
                float d = 0.0F;
                if ((gm & fbit) != 0ULL) {
                    d = 0.0F;
                } else if (f >= 27) {
                    const int sf = static_cast<int>(ws.seen[f]);
                    d = (sf >= 4) ? 0.0F : ((sf == 3) ? 0.15F : ((sf == 2) ? 0.5F : 1.0F));
                } else {
                    const int r = f % 9;
                    const int b = f - r;
                    if (r <= 2) {
                        d = ((gm >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL ? 0.25F : 1.0F;
                    } else if (r >= 6) {
                        d = ((gm >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL ? 0.25F : 1.0F;
                    } else {
                        const bool lo = ((gm >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL;
                        const bool hi = ((gm >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL;
                        d = (lo && hi) ? 0.25F : ((lo || hi) ? 0.5F : 1.0F);
                    }
                }
                if (d > max_suji_d) {
                    max_suji_d = d;
                }
            }
            r4[5] =
                make_uint4(pack2(c104, c105), pack2(c106, c107), pack2(f2bf(max_suji_d), 0U), 0U);
        }
    }

    const int actor = ws.actor;
    const int next_draw_seat =
        (ws.target >= 0 && ws.last_player >= 0) ? ((ws.last_player + 1) & 3) : ((actor + 1) & 3);
    const int hero_draws_left = (ws.wall_rem + 3 - ((actor - next_draw_seat) & 3)) / 4;
    const float hero_draws_norm = clamp01(__fdiv_rn(static_cast<float>(hero_draws_left), 18.0F));

    // 5a. Seat rows 34..37 melds + open-yaku signals (lanes 0..3).
    if (lane < kPlayers) {
        const int rel = lane;
        const int p = (actor + rel) & 3;
        const int rw = (ws.round / 4) & 3;
        const int sw = static_cast<int>(ws.seat_wind[p]);
        const int mcp = static_cast<int>(ws.mc[p]);
        const int omc = static_cast<int>(ws.open_mc[p]);
        u16* r = dst72 + (kTileTypes + rel) * kTokenWidthV72;
        r[61] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.ts_streak[p]), 18.0F)));
        r[62] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.pc_streak[p]), 18.0F)));
        r[63] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.pr_push[p]), 6.0F)));
        r[64] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.red5_disc[p]), 3.0F)));

        int yak_melds = 0;
        int dw_yak_han = 0;
        bool tan_ok = true;
        int smask = 0;
        bool has_honor_meld = false;
        int n_chi = 0;
        int n_pon_kan = 0;
        int chi_pos_sum = 0;
        for (int m = 0; m < kMaxMelds; ++m) {
            const int c0 = 65 + m * 6;
            if (m >= mcp || meld_is_empty(ws.melds[p][m])) {
                continue;
            }
            const u16 mw = ws.melds[p][m];
            const int tf = meld_target_type(mw);
            const bool is_chi_m = meld_is_chi(mw);
            const float kv = is_chi_m
                ? 0.25F
                : (meld_is_pon(mw) ? 0.50F : (meld_is_closed_kan(mw) ? 0.75F : 1.0F));
            const int suit = (tf < 27) ? (tf / 9) : 3;
            const int rank = (tf < 27) ? (tf % 9) : (tf - 27);
            const bool out_m = meld_has_outside(mw);
            r[c0 + 0] = f2bf(kv);
            r[c0 + 1] = f2bf(__fdiv_rn(static_cast<float>(suit), 3.0F));
            r[c0 + 2] = f2bf(static_cast<float>(rank) * 0.125F);
            r[c0 + 3] = f2bf(meld_contains_red(mw) ? 1.0F : 0.0F);
            r[c0 + 4] = f2bf(__fdiv_rn(static_cast<float>(meld_src(mw)), 3.0F));
            r[c0 + 5] = f2bf(out_m ? 1.0F : 0.0F);
            if (out_m) {
                tan_ok = false;
            }
            if (suit < 3) {
                smask |= (1 << suit);
            } else {
                has_honor_meld = true;
            }
            if (is_chi_m) {
                ++n_chi;
                chi_pos_sum += chi_index(meld_action(mw)) + 1;
            } else {
                ++n_pon_kan;
            }
            if (tf >= 31 || (tf >= 27 && ((tf - 27) == rw || (tf - 27) == sw))) {
                ++yak_melds;
            }
            if (tf >= 31 && tf <= 33) {
                ++dw_yak_han;
            } else if (tf >= 27 && tf < 31) {
                if ((tf - 27) == rw) {
                    ++dw_yak_han;
                }
                if ((tf - 27) == sw) {
                    ++dw_yak_han;
                }
            }
        }
        const int n_suits = ((smask & 1) != 0) + ((smask & 2) != 0) + ((smask & 4) != 0);
        r[89] = f2bf(clamp01(static_cast<float>(yak_melds) * 0.25F));
        r[90] = f2bf((mcp > 0 && tan_ok) ? 1.0F : 0.0F);
        r[91] = f2bf((mcp > 0 && n_suits == 1) ? 1.0F : 0.0F);
        r[92] = f2bf((mcp > 0 && n_suits == 1 && yak_melds == 0 && !tan_ok) ? 1.0F : 0.0F);
        r[93] = f2bf(clamp01(static_cast<float>(mcp) * 0.25F));
        r[94] = f2bf(ws.riichi[p] != 0U ? 1.0F : 0.0F);
        r[95] = f2bf(ws.concealed[p] != 0U ? 1.0F : 0.0F);

        const int dcp = static_cast<int>(ws.dc[p]);
        const int s0 = static_cast<int>(ws.suit_disc_cnt[p][0]);
        const int s1 = static_cast<int>(ws.suit_disc_cnt[p][1]);
        const int s2 = static_cast<int>(ws.suit_disc_cnt[p][2]);
        const int suited_discs = s0 + s1 + s2;
        float other_suit_ratio = 0.0F;
        if (dcp > 0 && n_suits <= 1) {
            int keep_cnt = 0;
            if (n_suits == 1) {
                keep_cnt = ((smask & 1) != 0) ? s0 : (((smask & 2) != 0) ? s1 : s2);
            } else {
                keep_cnt = min(s0, min(s1, s2));
            }
            other_suit_ratio =
                __fdiv_rn(static_cast<float>(suited_discs - keep_cnt), static_cast<float>(dcp));
        }
        const float chinitsu_sig =
            ((omc >= 2 && n_suits == 1 && !has_honor_meld) ||
             (omc >= 1 && n_suits == 1 && !has_honor_meld && other_suit_ratio >= 0.70F))
            ? 1.0F
            : 0.0F;
        const float honitsu_sig =
            ((omc >= 2 && n_suits == 1 && has_honor_meld) ||
             (omc >= 1 && has_honor_meld && n_suits <= 1 && other_suit_ratio >= 0.65F))
            ? 1.0F
            : 0.0F;
        const float toitoi_sig =
            (omc >= 1 && n_chi == 0 && (omc >= 2 || n_pon_kan >= 1)) ? 1.0F : 0.0F;
        const float pc_tsumo_norm =
            omc > 0 ? clamp01(__fdiv_rn(static_cast<float>(ws.pc_tsumo_streak[p]), 12.0F)) : 0.0F;
        const float dw_yak_norm = clamp01(static_cast<float>(dw_yak_han) * 0.25F);

        if (rel == 0) {
            r[101] = f2bf(pc_tsumo_norm);
            r[102] = f2bf(dw_yak_norm);
            r[103] = f2bf(chinitsu_sig);
            r[104] = f2bf(honitsu_sig);
            r[105] = f2bf(toitoi_sig);
        } else {
            r[105] = f2bf(pc_tsumo_norm);
            r[106] = f2bf(dw_yak_norm);
            r[107] = f2bf(chinitsu_sig);
            r[108] = f2bf(honitsu_sig);
            r[109] = f2bf(toitoi_sig);
            r[110] = f2bf(
                n_chi > 0
                    ? __fdiv_rn(static_cast<float>(chi_pos_sum), 3.0F * static_cast<float>(n_chi))
                    : 0.0F
            );
            r[111] = f2bf((omc > 0 && ws.has_pf_ted[p] != 0U) ? 1.0F : 0.0F);
        }
    }
    // 5b. Hero cols 96..100,106..107 (lane 4) & Opp ScoreLadder + Riichi/Genbutsu cols 96..104 (lanes 5..7).
    if (lane == 4) {
        u16* r = dst72 + 34 * kTokenWidthV72;
        const int hrk = v72_detail::seat_rank_exact(ws.score, ws.init_wind, actor);
        float gap_ahead = 0.0F;
        float gap_behind = 0.0F;
#pragma unroll
        for (int q = 0; q < kPlayers; ++q) {
            const int qr = v72_detail::seat_rank_exact(ws.score, ws.init_wind, q);
            if (hrk > 0 && qr == hrk - 1) {
                gap_ahead =
                    clamp01(__fdiv_rn(static_cast<float>(ws.score[q] - ws.score[actor]), 300.0F));
            }
            if (hrk < 3 && qr == hrk + 1) {
                gap_behind =
                    clamp01(__fdiv_rn(static_cast<float>(ws.score[actor] - ws.score[q]), 300.0F));
            }
        }
        const float hero_live_w =
            clamp01(v72_detail::bf16_bits_to_float(src71[38 * kTokenWidthV71 + 55]));
        const bool hero_fur = (src71[34 * kTokenWidthV71 + 53] != 0U) ||
            (src71[34 * kTokenWidthV71 + 54] != 0U) || (src71[34 * kTokenWidthV71 + 55] != 0U);
        r[96] = f2bf(hero_draws_norm);
        r[97] = f2bf(__fdiv_rn(static_cast<float>(hrk), 3.0F));
        r[98] = f2bf(gap_ahead);
        r[99] = f2bf(gap_behind);
        r[100] = f2bf(hero_live_w);
        r[106] = f2bf(ws.hero_is_tenpai_now != 0U ? 1.0F : 0.0F);
        r[107] = f2bf(hero_fur ? 1.0F : 0.0F);
    }
    if (lane >= 5 && lane < 8) {
        const int o = lane - 5;
        const int p = (actor + 1 + o) & 3;
        u16* r = dst72 + (35 + o) * kTokenWidthV72;
        const auto sl = v72_detail::compute_score_ladder(
            ws.score,
            ws.init_wind,
            ws.dealer,
            ws.kyotaku,
            static_cast<int>(ws.honba),
            actor,
            p
        );
        r[96] = f2bf(__fdiv_rn(static_cast<float>(sl.by_direct_ron), 13.0F));
        r[97] = f2bf(__fdiv_rn(static_cast<float>(sl.by_other_ron), 13.0F));
        r[98] = f2bf(__fdiv_rn(static_cast<float>(sl.by_tsumo), 13.0F));
        r[99] = f2bf(__fdiv_rn(static_cast<float>(sl.passed_by_ron), 13.0F));
        r[100] = f2bf(__fdiv_rn(static_cast<float>(sl.passed_by_tsumo), 13.0F));

        const int rslot = static_cast<int>(ws.riichi_disc_slot[p]);
        const bool r_ok = (ws.riichi[p] != 0U) && rslot >= 0;
        r[101] = f2bf(r_ok ? clamp01(__fdiv_rn(static_cast<float>(rslot + 1), 18.0F)) : 0.0F);
        r[102] = f2bf(r_ok ? (river_is_tsumogiri(ws.river[p][rslot]) ? -1.0F : 1.0F) : 0.0F);
        const int rstp = static_cast<int>(ws.riichi_step[p]);
        r[103] = f2bf(
            (ws.riichi[p] != 0U && rstp >= 0)
                ? clamp01(__fdiv_rn(static_cast<float>(ws.round_step - rstp), 72.0F))
                : 0.0F
        );
        const int gcnt = v72_detail::popcnt64_v72(ws.genbutsu_full[o] & 0x3FFFFFFFFULL);
        r[104] = f2bf(__fdiv_rn(static_cast<float>(gcnt), 34.0F));
    }
    // 5c. Match row 38 cols 64..111 (lane 8, direct inline rule vector -> zero local stack arrays!).
    if (lane == 8) {
        u16* r = dst72 + 38 * kTokenWidthV72;
        r[64] = f2bf(cfg.meta.rule_meta.is_tenhou ? 1.0F : 0.0F);
        r[65] = f2bf(cfg.rules.enable_kiriage_mangan ? 1.0F : 0.0F);
        r[66] = f2bf(cfg.rules.enable_triple_ron_abort ? 1.0F : 0.0F);
        r[67] = f2bf(cfg.rules.enable_single_double_yakuman ? 1.0F : 0.0F);
        r[68] = f2bf(cfg.meta.rule_meta.raw_score_weight);
        r[69] = f2bf(cfg.meta.rule_meta.uma_norm[0]);
        r[70] = f2bf(cfg.meta.rule_meta.uma_norm[1]);
        r[71] = f2bf(cfg.meta.rule_meta.uma_norm[2]);
        r[72] = f2bf(cfg.meta.rule_meta.uma_norm[3]);
        r[73] = f2bf(cfg.meta.rule_meta.lobby_skill_tier);
        r[74] = f2bf(cfg.meta.rule_meta.era_year_norm);
        r[75] = f2bf(cfg.meta.rule_meta.human_vs_selfplay);
        r[76] = f2bf(cfg.rules.allow_double_ron ? 1.0F : 0.0F);
        r[77] = f2bf(cfg.rules.enable_tobi ? 1.0F : 0.0F);
        r[78] = f2bf(cfg.rules.enable_west_round ? 1.0F : 0.0F);
        r[79] = f2bf(cfg.rules.enable_agariyame ? 1.0F : 0.0F);
        r[80] = f2bf(cfg.rules.enable_special_abortive_draw ? 1.0F : 0.0F);
        const int lid = clamp_int(cfg.meta.lambda_id, 0, kLambdaChoicesV72 - 1);
        for (int i = 0; i < kLambdaChoicesV72; ++i) {
            r[81 + i] = 0U;
        }
        r[81 + lid] = f2bf(1.0F);
        r[86] = f2bf(fminf(1.5F, fmaxf(0.0F, __fdiv_rn(cfg.meta.lambda_val, 12.0F))));
        r[87] = f2bf(cfg.meta.rule_meta.era_year_norm);
        r[88] = f2bf(cfg.meta.rule_meta.lobby_skill_tier);
        r[89] = f2bf(__fdiv_rn(static_cast<float>(ws.wall_rem), 70.0F));
        r[90] = f2bf(clamp01(static_cast<float>(ws.kyotaku) * 0.125F));

        i32 sc0 = 0;
        i32 sc1 = 0;
        i32 sc2 = 0;
        i32 sc3 = 0;
        int dealer_rank = 0;
        int n_open_callers = 0;
        int total_kans = 0;
#pragma unroll
        for (int p = 0; p < kPlayers; ++p) {
            const int rk = v72_detail::seat_rank_exact(ws.score, ws.init_wind, p);
            if (rk == 0) {
                sc0 = ws.score[p];
            } else if (rk == 1) {
                sc1 = ws.score[p];
            } else if (rk == 2) {
                sc2 = ws.score[p];
            } else {
                sc3 = ws.score[p];
            }
            if (p == ws.dealer) {
                dealer_rank = rk;
            }
            if (ws.open_mc[p] > 0U) {
                ++n_open_callers;
            }
            total_kans += static_cast<int>(ws.n_kan[p]);
        }
        int max_opp_omc = 0;
        int opp_rii_cnt = 0;
        int min_opp_rt_slot = 999;
#pragma unroll
        for (int o = 0; o < 3; ++o) {
            const int op = (actor + 1 + o) & 3;
            const int om = static_cast<int>(ws.open_mc[op]);
            if (om > max_opp_omc) {
                max_opp_omc = om;
            }
            if (ws.riichi[op] != 0U) {
                ++opp_rii_cnt;
                const int rs = static_cast<int>(ws.riichi_disc_slot[op]);
                if (rs >= 0 && rs < min_opp_rt_slot) {
                    min_opp_rt_slot = rs;
                }
            }
        }
        const int r_idx = ws.round;
        r[96] = f2bf(hero_draws_norm);
        r[97] = f2bf((cfg.rules.enable_west_round && r_idx >= 7 && sc0 < 300) ? 1.0F : 0.0F);
        r[98] = f2bf((cfg.rules.enable_agariyame && r_idx >= 7 && dealer_rank == 0) ? 1.0F : 0.0F);
        r[99] = f2bf(static_cast<float>(n_open_callers) * 0.25F);
        r[100] = f2bf(clamp01(static_cast<float>(max_opp_omc) * 0.25F));
        r[101] = f2bf(__fdiv_rn(static_cast<float>(opp_rii_cnt), 3.0F));
        r[102] = f2bf(opp_rii_cnt > 0 ? 1.0F : 0.0F);
        r[103] = f2bf(
            min_opp_rt_slot < 999
                ? clamp01(__fdiv_rn(static_cast<float>(min_opp_rt_slot + 1), 18.0F))
                : 0.0F
        );
        r[104] = f2bf((ws.kan_declared != 0U || ws.can_after_kan != 0U) ? 1.0F : 0.0F);
        r[105] = f2bf(clamp01(static_cast<float>(total_kans) * 0.25F));
        r[106] = f2bf(fminf(2.0F, fmaxf(0.0F, __fdiv_rn(static_cast<float>(sc0 - sc3), 300.0F))));
        r[107] = f2bf(r_idx >= 7 ? 1.0F : 0.0F);
        r[108] = f2bf(r_idx >= 4 ? 1.0F : 0.0F);
        r[109] = f2bf((r_idx >= 7 && (sc2 - sc3) <= 80) ? 1.0F : 0.0F);
        r[110] = f2bf((r_idx >= 7 && (sc0 - sc1) <= 80) ? 1.0F : 0.0F);
    }
}

}  // namespace

void launch_v72_wire_extend_public_state(
    const State* states,
    const PacketV72Config& cfg,
    const PacketV72PublicViews& views,
    unsigned int blocks,
    cudaStream_t stream
) {
    v72_wire_extend_public_kernel<false>
        <<<blocks, kV72BlockThreads, 0, stream>>>(fast::DeviceBatch{}, states, cfg, views);
}

void launch_v72_wire_extend_public_fast(
    const fast::DeviceBatch& batch,
    const PacketV72Config& cfg,
    const PacketV72PublicViews& views,
    unsigned int blocks,
    cudaStream_t stream
) {
    v72_wire_extend_public_kernel<true>
        <<<blocks, kV72BlockThreads, 0, stream>>>(batch, nullptr, cfg, views);
}

}  // namespace mahcu::cuda_detail
