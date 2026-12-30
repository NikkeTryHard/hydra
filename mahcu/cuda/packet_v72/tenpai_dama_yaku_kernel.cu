// Stage-2B offered-win, dama-yaku, ryukyoku, and claim-lookahead kernel.
#include <cuda_runtime.h>

#include "claim_lookahead_detail.cuh"
#include "common_detail.cuh"
#include "launch_detail.hpp"
#include "stage2b_detail.cuh"
#include "tenpai_detail.cuh"

namespace mahcu::cuda_detail {
namespace {

// Gated 1-warp/game Stage 2B / 2B+ kernel (wire_version=6, cols 112..127, 4 warps/CTA, STACK: 0):
//   - Ryukyoku tenpai-vs-noten swing (Match[38] 118..125, Seat[35..37] 112..114)
//   - Offered-win value/post-rank/CertBottom/CertTop (Seat[34] 112..115, Match[38] 112..116)
//   - 1-wave 32-lane parallel per-discard / 13-tile-claim Dama-vs-Riichi yaku & utility
//   - 32-lane parallel 13-tile post-call Pon/Chi lookahead (Seat[34] 116..127, Tile 123..125)
// Whole-warp early-exit eliminates inter-game warp divergence when public_view, terminal, or
// none of win/tenpai/claim.
template <bool kFromFast>
__global__ void __launch_bounds__(kV72Stage2BThreads, 2) v72_tenpai_dama_yaku_kernel(
    fast::DeviceBatch batch,
    const State* __restrict__ states,
    PacketV72Config cfg,
    PacketV72PublicViews views
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int game = static_cast<int>(blockIdx.x) * kV72Stage2BWarps + warp_in_blk;
    if (game >= cfg.games || views.tok_v71_bf16 == nullptr || views.out_tok72_bf16 == nullptr) {
        return;
    }

    __shared__ alignas(16) unsigned char
        raw_smem[static_cast<std::size_t>(kV72Stage2BWarps) * sizeof(Stage2BWarpScratch)];
    auto& ws = *reinterpret_cast<Stage2BWarpScratch*>(
        raw_smem + static_cast<std::size_t>(warp_in_blk) * sizeof(Stage2BWarpScratch)
    );

    const u16* const src71 = views.tok_v71_bf16 + static_cast<std::size_t>(game) * kTokenFloatsV71;
    u16* const dst72 = views.out_tok72_bf16 + static_cast<std::size_t>(game) * kTokenFloatsV72;

    if (lane == 0) {
        init_v72_stage2b_lane0<kFromFast>(batch, states, cfg, game, src71, dst72, ws);
    }
    __syncwarp();
    if (ws.has_work == 0U) {
        return;
    }

    const u32 fl_init = ws.flags;
    u64 tenpai_disc_mask = 0ULL;
    u64 own_wait_mask = 0ULL;
    if ((fl_init & kS2bFlagCheckTenpai) != 0U) {
        u32 td_lo = 0U;
        u32 td_hi = 0U;
        u32 ow_lo = 0U;
        u32 ow_hi = 0U;
        for (int pass = 0; pass < 2; ++pass) {
            const int f = pass * 32 + lane;
            bool is_td = false;
            bool is_ow = false;
            if (f < kTileTypes) {
                const u16* const r71 = src71 + f * kTokenWidthV71;
                is_td = (r71[23] != 0U);
                is_ow = (r71[16] != 0U);
            }
            const u32 tb = __ballot_sync(kV72FullWarpMask, is_td);
            const u32 ob = __ballot_sync(kV72FullWarpMask, is_ow);
            if (pass == 0) {
                td_lo = tb;
                ow_lo = ob;
            } else {
                td_hi = tb & 3U;
                ow_hi = ob & 3U;
            }
        }
        tenpai_disc_mask = static_cast<u64>(td_lo) | (static_cast<u64>(td_hi) << 32U);
        own_wait_mask = static_cast<u64>(ow_lo) | (static_cast<u64>(ow_hi) << 32U);
    }

    const bool need_win = (fl_init & kS2bFlagNeedWin) != 0U;
    const bool need_dama = (tenpai_disc_mask != 0ULL) || (own_wait_mask != 0ULL);
    const bool need_claim = (fl_init & kS2bFlagNeedClaim) != 0U;
    if (!need_win && !need_dama && !need_claim) {
        return;
    }

    // Cooperatively load live_or_unseen[0..33], unseen_total, melds[0..3], and hero hand headers.
    int u_sum = 0;
    for (int f = lane; f < kTileTypes; f += 32) {
        const int sf = static_cast<int>(
            v72_detail::bf16_bits_to_float(src71[f * kTokenWidthV71 + 4]) * 4.0F + 0.5F
        );
        const int lv = stage2b_clamp_i32(4 - sf, 0, 4);
        ws.live_or_unseen[f] = lv;
        u_sum += lv;
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        u_sum += __shfl_xor_sync(kV72FullWarpMask, u_sum, off);
    }

    const int actor = ws.actor;
    if constexpr (kFromFast) {
        if (lane < kMaxMelds) {
            ws.melds[lane] = batch.melds[fast::aosoa_idx(game, 16, actor * kMaxMelds + lane)];
        }
        if (lane == 0) {
            ws.unseen_total = u_sum;
            ws.hm = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandM0 + actor)];
            ws.hp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandP0 + actor)];
            ws.hs = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandS0 + actor)];
            ws.hz = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + actor)];
            ws.actor_mc = static_cast<int>((ws.hz >> 24U) & 7U);
            if (((ws.f0 >> static_cast<u32>(24 + actor)) & 1U) != 0U) {
                ws.flags |= kS2bFlagActorConcealed;
            }
            ws.actor_sw = static_cast<int>(batch.cold[game].seat_wind[actor]) & 3;
        }
    } else {
        const State& st_g = states[game];
        if (lane < kMaxMelds) {
            ws.melds[lane] = st_g.players.melds[actor][lane];
        }
        if (lane == 0) {
            ws.unseen_total = u_sum;
            ws.actor_mc = static_cast<int>(st_g.players.meld_counts[actor]);
            if (st_g.players.is_hand_concealed[actor] != 0) {
                ws.flags |= kS2bFlagActorConcealed;
            }
            ws.actor_sw = static_cast<int>(st_g.round.seat_wind[actor]) & 3;
        }
    }
    __syncwarp();

    const int actor_mc = ws.actor_mc;
    const int actor_sw = ws.actor_sw;
    const int round_idx = ws.round_idx;
    const u32 fl = ws.flags;
    const bool actor_concealed = (fl & kS2bFlagActorConcealed) != 0U;
    const bool actor_rii = (fl & kS2bFlagActorRii) != 0U;

    if (need_win) {
        if constexpr (kFromFast) {
            const u32 hm = ws.hm;
            const u32 hp = ws.hp;
            const u32 hs = ws.hs;
            const u32 hz = ws.hz;
            for (int f = lane; f < kTileTypes; f += 32) {
                const u32 word = (f < 9) ? hm : ((f < 18) ? hp : ((f < 27) ? hs : hz));
                const int sh_b = (f < 27) ? ((f % 9) * 3) : ((f - 27) * 3);
                ws.u.win.hero_full_face34[f] =
                    static_cast<int>((word >> static_cast<u32>(sh_b)) & 7U);
            }
        } else {
            const State& st_g = states[game];
            for (int f = lane; f < kTileTypes; f += 32) {
                ws.u.win.hero_full_face34[f] = static_cast<int>(st_g.players.hand[actor][f]);
            }
        }
        __syncwarp();

        if (lane == 0) {
            int* const hero_full = ws.u.win.hero_full_face34;
            OfferedWinV72In ow_in{};
            int target_t = -1;
            int nd = 0;
            int ld = 0;
            int total_melds = 0;
            int round_limit = 7;
            int num_omote_dora = 0;
            int obs_ura_k = 0;
            const bool can_tsumo = (fl & kS2bFlagCanTsumo) != 0U;
            const bool can_ron = (fl & kS2bFlagCanRon) != 0U;

            if constexpr (kFromFast) {
                const u32 f0 = ws.f0;
                const u32 f1 = ws.f1;
                const u32 rp = ws.rp;
                target_t = static_cast<int>((f1 >> 21U) & 0x3FU) - 1;
                nd = static_cast<int>(static_cast<i8>(rp & 0xFFU));
                ld = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
#pragma unroll
                for (int p = 0; p < kPlayers; ++p) {
                    const u32 hz_p =
                        batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + p)];
                    total_melds += static_cast<int>((hz_p >> 24U) & 7U);
                }
                v72_detail::v72_add_melds_face34(ws.melds, actor_mc, hero_full);
                const int win_face =
                    (target_t >= 0 && target_t < kTileTypesWithRed) ? to_tile_type(target_t) : -1;
                if (!can_tsumo && win_face >= 0 && win_face < kTileTypes) {
                    ++hero_full[win_face];
                }

                const fast::ColdMeta& cm = batch.cold[game];
                round_limit = static_cast<int>(cm.round_limit);
                for (int d = 0; d < kMaxDoraIndicators; ++d) {
                    const int di = static_cast<int>(cm.dora_indicators[d]);
                    if (di >= 0 && di < kTileTypesWithRed) {
                        ++num_omote_dora;
                        if (actor_rii && cfg.rules.enable_ura_dora) {
                            const int ui = static_cast<int>(cm.ura_dora_indicators[d]);
                            if (ui >= 0 && ui < kTileTypesWithRed) {
                                const int df = v72_detail::dora_next_face(to_tile_type(ui));
                                obs_ura_k += hero_full[df];
                            }
                        }
                    }
                }
#pragma unroll
                for (int p = 0; p < kPlayers; ++p) {
                    ow_in.scores_pts[p] = static_cast<std::int32_t>(cm.score[p]) * 100;
                    ow_in.init_wind[p] = static_cast<std::uint8_t>(cm.init_wind[p] & 3);
                }
                ow_in.dealer = static_cast<int>((f1 >> 10U) & 3U);
                ow_in.honba = static_cast<int>(cm.honba);
                ow_in.kyotaku = static_cast<int>(cm.kyotaku);
                ow_in.ron_target_seat = static_cast<int>((f1 >> 12U) & 7U) - 1;
                ow_in.fan_raw = static_cast<int>(cm.fan[actor][kWinCurrentTile]);
                ow_in.fu_raw = static_cast<int>(cm.fu[actor][kWinCurrentTile]);
                ow_in.actor_ippatsu = ((f0 >> static_cast<u32>(12 + actor)) & 1U) != 0U;
                ow_in.actor_double_riichi = ((f0 >> static_cast<u32>(8 + actor)) & 1U) != 0U;
                ow_in.after_kan = ((f1 >> 29U) & 1U) != 0U;
                ow_in.robbing_kan = ((f1 >> 28U) & 1U) != 0U;
                ow_in.is_haitei = ((f1 >> 30U) & 1U) != 0U;
            } else {
                const State& st_g = states[game];
                target_t = static_cast<int>(st_g.round.target);
                nd = static_cast<int>(st_g.round.next_deck_ix);
                ld = static_cast<int>(st_g.round.last_deck_ix);
#pragma unroll
                for (int p = 0; p < kPlayers; ++p) {
                    total_melds += static_cast<int>(st_g.players.meld_counts[p]);
                }
                v72_detail::v72_add_melds_face34(ws.melds, actor_mc, hero_full);
                const int win_face =
                    (target_t >= 0 && target_t < kTileTypesWithRed) ? to_tile_type(target_t) : -1;
                if (!can_tsumo && win_face >= 0 && win_face < kTileTypes) {
                    ++hero_full[win_face];
                }

                round_limit = static_cast<int>(st_g.round.round_limit);
                for (int d = 0; d < kMaxDoraIndicators; ++d) {
                    const int di = static_cast<int>(st_g.round.dora_indicators[d]);
                    if (di >= 0 && di < kTileTypesWithRed) {
                        ++num_omote_dora;
                        if (actor_rii && cfg.rules.enable_ura_dora) {
                            const int ui = static_cast<int>(st_g.round.ura_dora_indicators[d]);
                            if (ui >= 0 && ui < kTileTypesWithRed) {
                                const int df = v72_detail::dora_next_face(to_tile_type(ui));
                                obs_ura_k += hero_full[df];
                            }
                        }
                    }
                }
#pragma unroll
                for (int p = 0; p < kPlayers; ++p) {
                    ow_in.scores_pts[p] = static_cast<std::int32_t>(st_g.round.score[p]) * 100;
                    ow_in.init_wind[p] = static_cast<std::uint8_t>(st_g.round.init_wind[p] & 3);
                }
                ow_in.dealer = static_cast<int>(st_g.round.dealer);
                ow_in.honba = static_cast<int>(st_g.round.honba);
                ow_in.kyotaku = static_cast<int>(st_g.round.kyotaku);
                ow_in.ron_target_seat = static_cast<int>(st_g.round.last_player);
                ow_in.fan_raw = static_cast<int>(st_g.players.fan[actor][kWinCurrentTile]);
                ow_in.fu_raw = static_cast<int>(st_g.players.fu[actor][kWinCurrentTile]);
                ow_in.actor_ippatsu = (st_g.players.ippatsu[actor] != 0);
                ow_in.actor_double_riichi = (st_g.players.double_riichi[actor] != 0);
                ow_in.after_kan = (st_g.round.can_after_kan != 0);
                ow_in.robbing_kan = (st_g.round.kan_declared != 0);
                ow_in.is_haitei = (st_g.round.is_haitei != 0);
            }

            ow_in.actor = actor;
            ow_in.round_num = round_idx;
            ow_in.live_wall = stage2b_clamp_i32(nd - ld + 1, 0, 70);
            ow_in.can_ron = can_ron;
            ow_in.can_tsumo = can_tsumo;
            ow_in.obs_ura_k = obs_ura_k;
            ow_in.actor_riichi = actor_rii;
            ow_in.pure_first_turn = ((kFirstDrawIndex - nd) <= kPlayers) && (total_melds == 0);
            ow_in.pao_active = v72_detail::v72_pao_active_from_melds(ws.melds, actor_mc, cfg.rules);
            ow_in.num_ura_slots = cfg.rules.enable_ura_dora ? num_omote_dora : 0;
            ow_in.cert_rules =
                agari_cert_rules_from_rule_config(cfg.rules, round_limit, kTargetScore * 100);

            const OfferedWinV72Out ow =
                compute_v72_offered_win_features(ow_in, ws.live_or_unseen, hero_full);
            u16* const r34 = dst72 + 34 * kTokenWidthV72;
            u16* const r38 = dst72 + 38 * kTokenWidthV72;
            r34[112] = f2bf(ow.seat34_112_han_norm);
            r34[113] = f2bf(ow.seat34_113_pts_norm);
            r34[114] = f2bf(ow.seat34_114_post_rank);
            r34[115] = f2bf(ow.seat34_115_rank_gain);
            r38[112] = f2bf(ow.match38_112_ends_game);
            r38[113] = f2bf(ow.match38_113_escapes_4th);
            r38[114] = f2bf(ow.match38_114_is_cert_bottom);
            r38[115] = f2bf(ow.match38_115_wins_1st);
            r38[116] = f2bf(ow.match38_116_still_4th_ends);
        }
        // Warp barrier before subsequent dama/claim phases reuse ws.u.
        __syncwarp();
    }

    const bool run_claim = need_claim && (actor_mc >= 0 && actor_mc < kMaxMelds);
    if (need_dama || run_claim) {
        for (int f = lane; f < kTileTypes; f += 32) {
            ws.omote_dora[f] = 0;
        }
        if constexpr (kFromFast) {
            const u32 hm = ws.hm;
            const u32 hp = ws.hp;
            const u32 hs = ws.hs;
            const u32 hz = ws.hz;
            for (int f = lane; f < kTileTypes; f += 32) {
                const u32 word = (f < 9) ? hm : ((f < 18) ? hp : ((f < 27) ? hs : hz));
                const int sh_b = (f < 27) ? ((f % 9) * 3) : ((f - 27) * 3);
                ws.base_h37[f] = static_cast<i8>((word >> static_cast<u32>(sh_b)) & 7U);
            }
            __syncwarp();
            if (lane == 0) {
                const fast::ColdMeta& cm = batch.cold[game];
                for (int d = 0; d < kMaxDoraIndicators; ++d) {
                    const int di = static_cast<int>(cm.dora_indicators[d]);
                    if (di >= 0 && di < kTileTypesWithRed) {
                        const int df = v72_detail::dora_next_face(to_tile_type(di));
                        ws.omote_dora[df] = static_cast<i8>(ws.omote_dora[df] + 1);
                    }
                }
                const i8 rm = static_cast<i8>((hz >> 21U) & 1U);
                const i8 rp5 = static_cast<i8>((hz >> 22U) & 1U);
                const i8 rs = static_cast<i8>((hz >> 23U) & 1U);
                ws.base_h37[34] = rm;
                ws.base_h37[35] = rp5;
                ws.base_h37[36] = rs;
                if (rm != 0 && ws.base_h37[4] > 0) {
                    ws.base_h37[4] = static_cast<i8>(ws.base_h37[4] - 1);
                }
                if (rp5 != 0 && ws.base_h37[13] > 0) {
                    ws.base_h37[13] = static_cast<i8>(ws.base_h37[13] - 1);
                }
                if (rs != 0 && ws.base_h37[22] > 0) {
                    ws.base_h37[22] = static_cast<i8>(ws.base_h37[22] - 1);
                }
            }
        } else {
            const State& st_g = states[game];
            for (int f = lane; f < kTileTypesWithRed; f += 32) {
                ws.base_h37[f] = st_g.players.hand_with_red[actor][f];
            }
            __syncwarp();
            if (lane == 0) {
                for (int d = 0; d < kMaxDoraIndicators; ++d) {
                    const int di = static_cast<int>(st_g.round.dora_indicators[d]);
                    if (di >= 0 && di < kTileTypesWithRed) {
                        const int df = v72_detail::dora_next_face(to_tile_type(di));
                        ws.omote_dora[df] = static_cast<i8>(ws.omote_dora[df] + 1);
                    }
                }
            }
        }
        __syncwarp();

        const int round_wind = (round_idx / 4) & 3;
        if (need_dama) {
            if (lane == 0) {
                DamaScoreCtxV72& sctx = ws.sctx;
                sctx = DamaScoreCtxV72{};
                int nd_d = 0;
                int ld_d = 0;
                int rl_d = 7;
                if constexpr (kFromFast) {
                    const fast::ColdMeta& cm = batch.cold[game];
#pragma unroll
                    for (int p = 0; p < kPlayers; ++p) {
                        sctx.scores_pts[p] = static_cast<std::int32_t>(cm.score[p]) * 100;
                        sctx.init_wind[p] = static_cast<std::uint8_t>(cm.init_wind[p] & 3);
                    }
                    sctx.dealer = static_cast<int>((ws.f1 >> 10U) & 3U);
                    sctx.honba = static_cast<int>(cm.honba);
                    sctx.kyotaku = static_cast<int>(cm.kyotaku);
                    nd_d = static_cast<int>(static_cast<i8>(ws.rp & 0xFFU));
                    ld_d = static_cast<int>(static_cast<i8>((ws.rp >> 8U) & 0xFFU));
                    rl_d = static_cast<int>(cm.round_limit);
                } else {
                    const State& st_g = states[game];
#pragma unroll
                    for (int p = 0; p < kPlayers; ++p) {
                        sctx.scores_pts[p] = static_cast<std::int32_t>(st_g.round.score[p]) * 100;
                        sctx.init_wind[p] = static_cast<std::uint8_t>(st_g.round.init_wind[p] & 3);
                    }
                    sctx.dealer = static_cast<int>(st_g.round.dealer);
                    sctx.honba = static_cast<int>(st_g.round.honba);
                    sctx.kyotaku = static_cast<int>(st_g.round.kyotaku);
                    nd_d = static_cast<int>(st_g.round.next_deck_ix);
                    ld_d = static_cast<int>(st_g.round.last_deck_ix);
                    rl_d = static_cast<int>(st_g.round.round_limit);
                }
                sctx.actor = actor;
                sctx.round_num = round_idx;
                sctx.live_wall = stage2b_clamp_i32(nd_d - ld_d + 1, 0, 70);
                sctx.unseen_total = ws.unseen_total;
                sctx.cert_rules =
                    agari_cert_rules_from_rule_config(cfg.rules, rl_d, kTargetScore * 100);
            }
            __syncwarp();

            const bool is_disc_tenpai = (tenpai_disc_mask != 0ULL);
            const u64 active_mask = is_disc_tenpai ? tenpai_disc_mask : own_wait_mask;
            const int n_active = __popcll(static_cast<unsigned long long>(active_mask));
            float lane_best_dama_han = 0.0F;
            i8* const lh = ws.u.dama.lane_h37[lane];

            for (int k = lane; k < n_active; k += 32) {
                const int f = stage2b_select_bit64(active_mask, k);
                const i8* eval_h37 = ws.base_h37;
                u64 wm = 1ULL << static_cast<u32>(f);
                if (is_disc_tenpai) {
                    const int rm_idx = (is_five_type(f) && ws.base_h37[f] <= 0) ? to_red(f) : f;
                    if (ws.base_h37[rm_idx] <= 0) {
                        continue;
                    }
                    for (int t = 0; t < kTileTypesWithRed; ++t) {
                        lh[t] = ws.base_h37[t];
                    }
                    lh[rm_idx] = static_cast<i8>(lh[rm_idx] - 1);
                    eval_h37 = lh;
                    wm = v72_detail::v72_wait_mask_13(cfg.tables, lh, actor_mc);
                }
                const DamaWaitV72Out dw = compute_v72_dama_yaku_for_waits(
                    cfg.tables,
                    eval_h37,
                    ws.melds,
                    actor_mc,
                    actor_concealed,
                    wm,
                    ws.live_or_unseen,
                    round_wind,
                    actor_sw,
                    ws.omote_dora,
                    cfg.rules.use_red_fives,
                    cfg.rules.enable_single_double_yakuman,
                    &ws.sctx,
                    !is_disc_tenpai
                );
                u16* const rw = dst72 + f * kTokenWidthV72;
                rw[112] = f2bf(dw.dama_yaku_live_frac);
                rw[113] = f2bf(dw.dama_han_live_avg);
                rw[114] = f2bf(dw.riichi_han_live_avg);
                rw[115] = f2bf(dw.dama_ron_avg_rank_gain);
                rw[116] = f2bf(dw.dama_tsumo_avg_rank_gain);
                rw[117] = f2bf(dw.riichi_minus_dama_rank_gain);
                rw[118] = f2bf(dw.dama_win_ends_game_frac);
                rw[119] = f2bf(dw.dama_win_still_4th_ends_frac);
                rw[120] = f2bf(dw.riichi_stick_rank_risk);
                rw[121] = f2bf(dw.hit_within_1_draw);
                rw[122] = f2bf(dw.hit_within_3_draws);
                if (dw.dama_han_live_avg > lane_best_dama_han) {
                    lane_best_dama_han = dw.dama_han_live_avg;
                }
            }
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                const float ov = __shfl_xor_sync(kV72FullWarpMask, lane_best_dama_han, off);
                if (ov > lane_best_dama_han) {
                    lane_best_dama_han = ov;
                }
            }
            if (lane == 0) {
                dst72[38 * kTokenWidthV72 + 117] = f2bf(lane_best_dama_han);
            }
            // Warp barrier before run_claim reuses ws.u.
            __syncwarp();
        }

        if (run_claim) {
            compute_v72_claim_lookahead_warp(cfg, ws, dst72, round_wind, lane);
        }
    }
}

}  // namespace

void launch_v72_tenpai_dama_yaku_state(
    const State* states,
    const PacketV72Config& cfg,
    const PacketV72PublicViews& views,
    unsigned int blocks,
    cudaStream_t stream
) {
    v72_tenpai_dama_yaku_kernel<false>
        <<<blocks, kV72Stage2BThreads, 0, stream>>>(fast::DeviceBatch{}, states, cfg, views);
}

void launch_v72_tenpai_dama_yaku_fast(
    const fast::DeviceBatch& batch,
    const PacketV72Config& cfg,
    const PacketV72PublicViews& views,
    unsigned int blocks,
    cudaStream_t stream
) {
    v72_tenpai_dama_yaku_kernel<true>
        <<<blocks, kV72Stage2BThreads, 0, stream>>>(batch, nullptr, cfg, views);
}

}  // namespace mahcu::cuda_detail
