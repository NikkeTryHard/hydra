// Zero-spill warp-cooperative v7.3 candidate-feature kernel.
#include "cand_helpers_detail.cuh"
#include "cand_types_detail.cuh"
#include "common_detail.cuh"
#include "danger_fallback_detail.cuh"
#include "hero_seen_detail.cuh"
#include "launch_detail.hpp"
#include "shanten_detail.cuh"
#include "tenpai_eval_detail.cuh"

namespace mahcu::cuda_detail {
namespace {

template <bool kFromFast, bool kHasPrecomputed>
__global__ void __launch_bounds__(kV73HeavyThreads, kV73CandMinBlocks) v73_cand_feat_kernel(
    fast::DeviceBatch batch,
    const State* MAHCU_RESTRICT states,
    PacketV73Config cfg,
    PacketV73Views views,
    const ShantenOutV71* MAHCU_RESTRICT shanten_opt
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int game = static_cast<int>(blockIdx.x) * kV73HeavyWarps + warp_in_blk;
    if (game >= cfg.games) {
        return;
    }

    const bool compact = (views.offsets != nullptr && views.legal_count != nullptr);
    const std::size_t base_row_init = compact
        ? static_cast<std::size_t>(views.offsets[game])
        : (static_cast<std::size_t>(game) * static_cast<std::size_t>(kNumActionsV71));
    const int n_rows_init = compact ? static_cast<int>(views.legal_count[game]) : kNumActionsV71;

    if (views.out_cand_feat_bf16 != nullptr && n_rows_init > 0) {
        auto* const cf_u4 = reinterpret_cast<uint4*>(
            views.out_cand_feat_bf16 + base_row_init * static_cast<std::size_t>(kV73CandFeatCols)
        );
        const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
        const int tot_u4 = n_rows_init * 2;
        for (int idx = lane; idx < tot_u4; idx += 32) {
            cf_u4[idx] = z4;
        }
    }
    if (views.desc_i8 == nullptr || n_rows_init <= 0 || !cfg.tables.valid() ||
        (views.out_cand_feat_bf16 == nullptr && views.out_tok_ext_bf16 == nullptr)) {
        return;
    }

    using ScratchT = V73CandWarpScratch<kHasPrecomputed>;
    __shared__ alignas(
        16
    ) unsigned char raw_smem[static_cast<std::size_t>(kV73HeavyWarps) * sizeof(ScratchT)];
    auto& ws = *reinterpret_cast<ScratchT*>(
        raw_smem + static_cast<std::size_t>(warp_in_blk) * sizeof(ScratchT)
    );

    if (lane == 0) {
        ws.base_row = base_row_init;
        ws.n_rows = n_rows_init;
        const bool pv = (views.tok_v72_pub_bf16 != nullptr) &&
            (views.tok_v72_pub_bf16
                 [static_cast<std::size_t>(game) * static_cast<std::size_t>(kTokenFloatsV72) +
                  static_cast<std::size_t>(38 * kTokenWidthV72 + 63)] != 0U);
        bool act_ok = !pv;
        if constexpr (kFromFast) {
            (void)states;
            const u32 rp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kRoundPack)];
            if (((rp >> 28U) & 3U) != 0U) {
                act_ok = false;
            }
            if (act_ok) {
                const u32 f0 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags0)];
                const u32 f1 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags1)];
                const u32 m0 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kEnvMask0)];
                const u32 m1 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kEnvMask1)];
                const u32 m2 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kEnvMask2)];
                const fast::ColdMeta& cm = batch.cold[game];
                const int act = static_cast<int>((f1 >> 8U) & 3U);
                const u32 hz =
                    batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + act)];
                ws.actor = act;
                ws.dealer = static_cast<int>((f1 >> 10U) & 3U);
                ws.last_player = static_cast<int>((f1 >> 12U) & 7U) - 1;
                ws.last_draw = static_cast<int>((f1 >> 15U) & 0x3FU) - 1;
                ws.target = static_cast<int>((f1 >> 21U) & 0x3FU) - 1;
                ws.kan_declared = static_cast<u8>((f1 >> 28U) & 1U);
                ws.after_kan = static_cast<u8>((f1 >> 29U) & 1U);
                ws.is_haitei = static_cast<u8>((f1 >> 30U) & 1U);
                ws.round_idx = static_cast<int>(cm.round);
                ws.rlim = static_cast<int>(cm.round_limit);
                ws.actor_sw = static_cast<int>(cm.seat_wind[act]) & 3;
                ws.actor_mc = clamp_int(static_cast<int>((hz >> 24U) & 7U), 0, kMaxMelds);
                ws.actor_concealed = ((f0 >> static_cast<u32>(24 + act)) & 1U) != 0U ? 1U : 0U;
                ws.actor_riichi = ((f0 >> static_cast<u32>(act)) & 1U) != 0U ? 1U : 0U;
                ws.perm_pass_fur =
                    ((((f0 >> static_cast<u32>(20 + act)) & 1U) != 0U) && ws.actor_riichi != 0U)
                    ? 1U
                    : 0U;
                ws.actor_double_riichi = ((f0 >> static_cast<u32>(8 + act)) & 1U) != 0U ? 1U : 0U;
                ws.actor_ippatsu = ((f0 >> static_cast<u32>(12 + act)) & 1U) != 0U ? 1U : 0U;
                ws.riichi_legal =
                    ((m2 >> static_cast<u32>(kActionRiichi - 64)) & 1U) != 0U ? 1U : 0U;
                ws.can_tsumo = ((m2 >> static_cast<u32>(kActionTsumo - 64)) & 1U) != 0U ? 1U : 0U;
                ws.can_ron = ((m2 >> static_cast<u32>(kActionRon - 64)) & 1U) != 0U ? 1U : 0U;
                ws.fan_raw = static_cast<int>(cm.fan[act][kWinCurrentTile]);
                ws.fu_raw = static_cast<int>(cm.fu[act][kWinCurrentTile]);
                ws.nd = static_cast<int>(static_cast<i8>(rp & 0xFFU));
                const int ld = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
                ws.wall_rem = clamp_int(ws.nd - ld + 1, 0, 70);
                ws.is_discard_node = (ws.target < 0 && ws.kan_declared == 0U) ? 1U : 0U;
                const bool disc_m = (m0 != 0U) || ((m1 & 0x1FU) != 0U) ||
                    ((m2 & (1U << static_cast<u32>(kActionTsumogiri - 64))) != 0U);
                ws.is_sh_discard_node = disc_m ? 1U : 0U;
                int tm = 0;
                for (int p = 0; p < kPlayers; ++p) {
                    const u32 hzp =
                        batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + p)];
                    tm += static_cast<int>((hzp >> 24U) & 7U);
                    ws.sctx.scores_pts[p] = static_cast<std::int32_t>(cm.score[p]) * 100;
                    ws.sctx.init_wind[p] = static_cast<std::uint8_t>(cm.init_wind[p] & 3);
                }
                ws.total_melds = tm;
                ws.sctx.honba = static_cast<int>(cm.honba);
                ws.sctx.kyotaku = static_cast<int>(cm.kyotaku);
            }
        } else {
            (void)batch;
            const State& st = states[game];
            if (st.terminated != 0 || st.truncated != 0) {
                act_ok = false;
            }
            if (act_ok) {
                const int act = clamp_int(static_cast<int>(st.current_player), 0, kPlayers - 1);
                ws.actor = act;
                ws.dealer = clamp_int(static_cast<int>(st.round.dealer), 0, kPlayers - 1);
                ws.last_player = static_cast<int>(st.round.last_player);
                ws.last_draw = static_cast<int>(st.round.last_draw);
                ws.target = static_cast<int>(st.round.target);
                ws.kan_declared = st.round.kan_declared ? 1U : 0U;
                ws.after_kan = st.round.can_after_kan ? 1U : 0U;
                ws.is_haitei = st.round.is_haitei ? 1U : 0U;
                ws.round_idx = static_cast<int>(st.round.round);
                ws.rlim = static_cast<int>(st.round.round_limit);
                ws.actor_sw = static_cast<int>(st.round.seat_wind[act]) & 3;
                ws.actor_mc =
                    clamp_int(static_cast<int>(st.players.meld_counts[act]), 0, kMaxMelds);
                ws.actor_concealed = st.players.is_hand_concealed[act] ? 1U : 0U;
                ws.actor_riichi = st.players.riichi[act] ? 1U : 0U;
                ws.perm_pass_fur =
                    (st.players.furiten_by_pass[act] != 0 && ws.actor_riichi != 0U) ? 1U : 0U;
                ws.actor_double_riichi = st.players.double_riichi[act] ? 1U : 0U;
                ws.actor_ippatsu = st.players.ippatsu[act] ? 1U : 0U;
                ws.riichi_legal = (st.legal_action_mask[kActionRiichi] != 0U) ? 1U : 0U;
                ws.can_tsumo = (st.legal_action_mask[kActionTsumo] != 0U) ? 1U : 0U;
                ws.can_ron = (st.legal_action_mask[kActionRon] != 0U) ? 1U : 0U;
                ws.fan_raw = static_cast<int>(st.players.fan[act][kWinCurrentTile]);
                ws.fu_raw = static_cast<int>(st.players.fu[act][kWinCurrentTile]);
                ws.nd = static_cast<int>(st.round.next_deck_ix);
                ws.wall_rem = clamp_int(ws.nd - static_cast<int>(st.round.last_deck_ix) + 1, 0, 70);
                ws.is_discard_node = (ws.target < 0 && ws.kan_declared == 0U) ? 1U : 0U;
                bool disc_m = (st.legal_action_mask[kActionTsumogiri] != 0U);
                for (int t = 0; t < kTileTypesWithRed && !disc_m; ++t) {
                    if (st.legal_action_mask[t] != 0U) {
                        disc_m = true;
                    }
                }
                ws.is_sh_discard_node = disc_m ? 1U : 0U;
                int tm = 0;
                for (int p = 0; p < kPlayers; ++p) {
                    tm += static_cast<int>(st.players.meld_counts[p]);
                    ws.sctx.scores_pts[p] = static_cast<std::int32_t>(st.round.score[p]) * 100;
                    ws.sctx.init_wind[p] = static_cast<std::uint8_t>(st.round.init_wind[p] & 3);
                }
                ws.total_melds = tm;
                ws.sctx.honba = static_cast<int>(st.round.honba);
                ws.sctx.kyotaku = static_cast<int>(st.round.kyotaku);
            }
        }
        ws.active_nonpub = act_ok ? 1U : 0U;
    }
    __syncwarp();
    if (ws.active_nonpub == 0U) {
        return;
    }

    if constexpr (kFromFast) {
        const int act_f = ws.actor;
        if (lane < kMaxMelds) {
            ws.cur_melds[lane] = batch.melds[fast::aosoa_idx(game, 16, act_f * kMaxMelds + lane)];
        }
        const u32 hm = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandM0 + act_f)];
        const u32 hp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandP0 + act_f)];
        const u32 hs = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandS0 + act_f)];
        const u32 hz = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + act_f)];
        for (int f = lane; f < kTileTypes; f += 32) {
            const u32 word = (f < 9) ? hm : ((f < 18) ? hp : ((f < 27) ? hs : hz));
            const int sh_b = (f < 27) ? ((f % 9) * 3) : ((f - 27) * 3);
            ws.base_h37[f] = static_cast<i8>((word >> static_cast<u32>(sh_b)) & 7U);
        }
        __syncwarp();
        if (lane == 0) {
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
        const State& st = states[game];
        const int act_s = ws.actor;
        if (lane < kMaxMelds) {
            ws.cur_melds[lane] = st.players.melds[act_s][lane];
        }
        for (int f = lane; f < kTileTypesWithRed; f += 32) {
            ws.base_h37[f] = st.players.hand_with_red[act_s][f];
        }
    }
    __syncwarp();

    load_hero_seen_and_dora_warp<kFromFast>(
        batch,
        states,
        game,
        ws.actor,
        ws.base_h37,
        ws.u.seen_u32,
        ws.live_or_unseen,
        ws.omote_dora,
        ws.unseen_total,
        ws.own_disc_mask_actor,
        ws.n_opp_threat,
        lane
    );

    if constexpr (kHasPrecomputed) {
        const u16* const ext_g = views.out_tok_ext_bf16 +
            static_cast<std::size_t>(game) * static_cast<std::size_t>(kV73TokExtFloats);
        for (int f = lane; f < kTileTypes; f += 32) {
            ws.max_danger_1meld[f] = snap_tile_danger_bf16(ext_g[f * kV73TokExtCols + 3]);
        }
        __syncwarp();
    } else {
        if (views.out_tok_ext_bf16 != nullptr) {
            const u16* const ext_g = views.out_tok_ext_bf16 +
                static_cast<std::size_t>(game) * static_cast<std::size_t>(kV73TokExtFloats);
            for (int f = lane; f < kTileTypes; f += 32) {
                ws.max_danger_1meld[f] = snap_tile_danger_bf16(ext_g[f * kV73TokExtCols + 3]);
            }
            __syncwarp();
        } else {
            compute_max_danger_fallback_warp<kFromFast>(
                batch,
                states,
                game,
                ws.actor,
                ws.target,
                ws.last_player,
                ws.kan_declared,
                ws.live_or_unseen,
                ws.u.danger_tmp,
                ws.max_danger_1meld,
                lane
            );
        }
        if (shanten_opt == nullptr) {
            compute_shanten_v73_warp(
                cfg.tables,
                ws.base_h37,
                ws.live_or_unseen,
                ws.own_disc_mask_actor,
                ws.actor_mc,
                ws.is_sh_discard_node != 0U,
                ws.u.sh_tmp,
                ws.sh_holder.sh,
                lane
            );
        }
    }

    const ShantenOutV71* const sh_ptr = [&]() noexcept -> const ShantenOutV71* {
        if constexpr (kHasPrecomputed) {
            return shanten_opt + game;
        } else {
            return (shanten_opt != nullptr) ? (shanten_opt + game) : &ws.sh_holder.sh;
        }
    }();

    // Hoist per-game constants + Ryukyoku (only if wall_rem <= 12) on lane 0,
    // and OfferedWinV72Out on lane 1 in parallel.
    if (lane == 0) {
        const int act0 = ws.actor;
        const AgariCertRuleParams cert_rules =
            agari_cert_rules_from_rule_config(cfg.rules, ws.rlim, kTargetScore * 100);
        const int next_draw_seat =
            (ws.target >= 0 && ws.last_player >= 0) ? ((ws.last_player + 1) & 3) : ((act0 + 1) & 3);
        ws.sctx.actor = act0;
        ws.sctx.dealer = ws.dealer;
        ws.sctx.round_num = ws.round_idx;
        ws.sctx.live_wall = ws.wall_rem;
        ws.sctx.unseen_total = ws.unseen_total;
        ws.sctx.cert_rules = cert_rules;
        ws.iw_pack = agari_pack_init_wind(ws.sctx.init_wind);
        ws.pre_rank = agari_compute_rank(
            ws.sctx.scores_pts[0],
            ws.sctx.scores_pts[1],
            ws.sctx.scores_pts[2],
            ws.sctx.scores_pts[3],
            ws.iw_pack,
            act0 & 3
        );
        ws.round_wind = (ws.round_idx / 4) & 3;
        ws.base_sh = (ws.is_discard_node != 0U) ? static_cast<int>(sh_ptr->min_d_sh)
                                                : static_cast<int>(sh_ptr->full_sh);
        ws.base_uk = static_cast<int>(sh_ptr->max_best_ukeire);
        ws.hero_draws_left = (ws.wall_rem + 3 - ((act0 - next_draw_seat) & 3)) / 4;
        ws.riichi_tenpai_mask = sh_ptr->riichi_tenpai_mask;
        ws.can_rii_eventually =
            (ws.wall_rem >= kMinLiveDrawsForRiichi && ws.sctx.scores_pts[act0 & 3] >= 1000) ? 1U
                                                                                            : 0U;
        const auto base_ms = v73_detail::summarize_melds_v73(
            ws.cur_melds,
            ws.actor_mc,
            ws.round_wind,
            ws.actor_sw,
            ws.omote_dora,
            cfg.rules.use_red_fives
        );
        ws.base_dora =
            v73_detail::count_hand_omote_dora(ws.base_h37, ws.omote_dora) + base_ms.meld_omote_dora;
        ws.base_aka =
            v73_detail::count_hand_aka(ws.base_h37, cfg.rules.use_red_fives) + base_ms.meld_aka;
        ws.cl.suit_mask = static_cast<u8>(base_ms.suit_mask);
        ws.cl.has_honor = base_ms.has_honor ? 1U : 0U;

        if (ws.wall_rem <= 12) {
            compute_ryukyoku_2v2_v73(ws.sctx, ws.iw_pack, ws.pre_rank, ws.ry_tp_2v2, ws.ry_nt_2v2);
        } else {
            ws.ry_tp_2v2 = 0.0F;
            ws.ry_nt_2v2 = 0.0F;
        }
        ws.any_claim = 0U;
        ws.best_claim_exp = 0.0F;
        ws.best_claim_han = 0.0F;
        ws.best_claim_da = 0.0F;
    }
    if (lane == 1) {
        if (ws.can_ron != 0U || ws.can_tsumo != 0U) {
            for (int f = 0; f < kTileTypes; ++f) {
                ws.u.hero_full[f] = stage2b_detail::h37_face_cnt(ws.base_h37, f);
            }
            v72_detail::v72_add_melds_face34(ws.cur_melds, ws.actor_mc, ws.u.hero_full);
            const int win_face =
                (ws.target >= 0 && ws.target < kTileTypesWithRed) ? to_tile_type(ws.target) : -1;
            if (ws.can_tsumo == 0U && win_face >= 0 && win_face < kTileTypes) {
                ++ws.u.hero_full[win_face];
            }
            int num_omote_dora = 0;
            int obs_ura_k = 0;
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                int di = -1;
                int ui = -1;
                if constexpr (kFromFast) {
                    di = static_cast<int>(batch.cold[game].dora_indicators[d]);
                    ui = static_cast<int>(batch.cold[game].ura_dora_indicators[d]);
                } else {
                    di = static_cast<int>(states[game].round.dora_indicators[d]);
                    ui = static_cast<int>(states[game].round.ura_dora_indicators[d]);
                }
                if (di >= 0 && di < kTileTypesWithRed) {
                    ++num_omote_dora;
                    if (ws.actor_riichi != 0U && cfg.rules.enable_ura_dora && ui >= 0 &&
                        ui < kTileTypesWithRed) {
                        obs_ura_k += ws.u.hero_full[v72_detail::dora_next_face(to_tile_type(ui))];
                    }
                }
            }
            OfferedWinV72In ow_in{};
            for (int p = 0; p < kPlayers; ++p) {
                ow_in.scores_pts[p] = ws.sctx.scores_pts[p];
                ow_in.init_wind[p] = ws.sctx.init_wind[p];
            }
            ow_in.actor = ws.actor;
            ow_in.dealer = ws.dealer;
            ow_in.round_num = ws.round_idx;
            ow_in.honba = ws.sctx.honba;
            ow_in.kyotaku = ws.sctx.kyotaku;
            ow_in.live_wall = ws.wall_rem;
            ow_in.can_ron = (ws.can_ron != 0U);
            ow_in.can_tsumo = (ws.can_tsumo != 0U);
            ow_in.ron_target_seat = ws.last_player;
            ow_in.fan_raw = ws.fan_raw;
            ow_in.fu_raw = ws.fu_raw;
            ow_in.obs_ura_k = obs_ura_k;
            ow_in.actor_riichi = (ws.actor_riichi != 0U);
            ow_in.actor_ippatsu = (ws.actor_ippatsu != 0U);
            ow_in.actor_double_riichi = (ws.actor_double_riichi != 0U);
            ow_in.after_kan = (ws.after_kan != 0U);
            ow_in.robbing_kan = (ws.kan_declared != 0U);
            ow_in.is_haitei = (ws.is_haitei != 0U);
            ow_in.pure_first_turn =
                ((kFirstDrawIndex - ws.nd) <= kPlayers) && (ws.total_melds == 0);
            ow_in.pao_active =
                v72_detail::v72_pao_active_from_melds(ws.cur_melds, ws.actor_mc, cfg.rules);
            ow_in.num_ura_slots = cfg.rules.enable_ura_dora ? num_omote_dora : 0;
            ow_in.cert_rules =
                agari_cert_rules_from_rule_config(cfg.rules, ws.rlim, kTargetScore * 100);
            const OfferedWinV72Out ow =
                compute_v72_offered_win_features(ow_in, ws.live_or_unseen, ws.u.hero_full);
            ws.ow_han_norm = ow.seat34_112_han_norm;
            ws.ow_pts_norm = ow.seat34_113_pts_norm;
            if (ow.match38_114_is_cert_bottom > 0.5F) {
                ws.ow_rev_tier = -1.0F;
            } else if (ow.match38_115_wins_1st > 0.5F) {
                ws.ow_rev_tier = 1.0F;
            } else {
                ws.ow_rev_tier = ow.seat34_115_rank_gain;
            }
        } else {
            ws.ow_han_norm = 0.0F;
            ws.ow_pts_norm = 0.0F;
            ws.ow_rev_tier = 0.0F;
        }
    }
    __syncwarp();

    // Phase 1: Scan all legal rows, emit O(1) Ron/Tsumo/Kyuushu immediately, deduplicate unique
    // non-tenpai discard faces (<=14) and tenpai rm_idx (<=14), and collect claim/kan rows.
    u64 disc_nt_mask = 0ULL;
    u64 disc_tp_mask = 0ULL;
    bool local_has_disc = false;
    bool local_has_pass = false;
    int n_claims = 0;
    const bool emit_cf = (views.out_cand_feat_bf16 != nullptr);
    for (int base_k = 0; base_k < ws.n_rows; base_k += 32) {
        const int k = base_k + lane;
        bool is_claim_row = false;
        if (k < ws.n_rows) {
            const std::size_t row_idx = ws.base_row + static_cast<std::size_t>(k);
            const i8* const drow = views.desc_i8 + row_idx * 16U;
            const int raw_act = static_cast<int>(drow[0]);
            if (raw_act >= 0 && raw_act < kNumActionsV71) {
                const int d_kind = static_cast<int>(drow[1]);
                const int d_pri = static_cast<int>(drow[3]);
                const int d_red = static_cast<int>(drow[4]);

                if (raw_act == kActionRon || raw_act == kActionTsumo ||
                    d_kind == token_wire_detail::kKindRon ||
                    d_kind == token_wire_detail::kKindTsumo) {
                    if (emit_cf) {
                        int post_dora = ws.base_dora;
                        int post_aka = ws.base_aka;
                        if (raw_act == kActionRon && ws.target >= 0 &&
                            ws.target < kTileTypesWithRed) {
                            post_dora += static_cast<int>(ws.omote_dora[to_tile_type(ws.target)]);
                            if (cfg.rules.use_red_fives && is_red_tile(ws.target)) {
                                ++post_aka;
                            }
                        }
                        store_cand_feat_row_u4(
                            views.out_cand_feat_bf16,
                            row_idx,
                            8.0F / 7.0F,
                            v72_clamp_f32(static_cast<float>(ws.base_sh + 1) * 0.5F, -1.0F, 1.5F),
                            0.0F,
                            0.0F,
                            1.0F,
                            ws.ow_han_norm,
                            v72_clamp_f32(static_cast<float>(post_dora) * 0.125F, 0.0F, 1.5F),
                            v72_clamp_f32(static_cast<float>(post_aka) * (1.0F / 3.0F), 0.0F, 1.0F),
                            ws.ow_pts_norm,
                            0.0F,
                            0.0F,
                            1.0F,
                            (ws.actor_concealed != 0U) ? 1.0F : 0.0F,
                            ws.ow_rev_tier,
                            0.0F,
                            0.0F
                        );
                    }
                } else if (
                    raw_act == kActionKyuushu ||
                    d_kind == token_wire_detail::kKindAbortNineTerminals
                ) {
                    if (emit_cf) {
                        store_cand_feat_row_u4(
                            views.out_cand_feat_bf16,
                            row_idx,
                            v72_clamp_f32(
                                stage2b_detail::fdiv_rn(static_cast<float>(7 - ws.base_sh), 7.0F),
                                0.0F,
                                8.0F / 7.0F
                            ),
                            0.0F,
                            0.0F,
                            0.0F,
                            0.0F,
                            0.0F,
                            0.0F,
                            0.0F,
                            0.0F,
                            0.0F,
                            0.0F,
                            1.0F,
                            1.0F,
                            0.0F,
                            0.0F,
                            0.0F
                        );
                    }
                } else if (raw_act == kActionPass || d_kind == token_wire_detail::kKindPass) {
                    if (emit_cf) {
                        local_has_pass = true;
                    }
                } else {
                    const bool is_rii_act = is_fused_riichi_action(raw_act) ||
                        d_kind == token_wire_detail::kKindRiichiDiscard;
                    const bool is_disc_act = is_discard_action(raw_act) ||
                        raw_act == kActionTsumogiri || is_rii_act ||
                        d_kind == token_wire_detail::kKindDiscard ||
                        d_kind == token_wire_detail::kKindTsumogiri;
                    if (is_disc_act) {
                        if (emit_cf) {
                            local_has_disc = true;
                            int df_r = 0;
                            bool dr_r = false;
                            int rm_r = -1;
                            bool can_rm_r = false;
                            resolve_disc_action_v73(
                                raw_act,
                                d_pri,
                                d_red,
                                ws.last_draw,
                                ws.base_h37,
                                df_r,
                                dr_r,
                                rm_r,
                                can_rm_r
                            );
                            if (can_rm_r) {
                                if (static_cast<int>(sh_ptr->d_min[df_r]) <= 0) {
                                    disc_tp_mask |= 1ULL << static_cast<u32>(rm_r);
                                } else {
                                    disc_nt_mask |= 1ULL << static_cast<u32>(df_r);
                                }
                            }
                        }
                    } else {
                        const bool is_claim_call =
                            (raw_act == kActionPon || raw_act == kActionPonRed ||
                             raw_act == kActionOpenKan || is_chi_action(raw_act));
                        const bool is_sk = is_self_kan_action(raw_act);
                        if (is_claim_call || (emit_cf && is_sk)) {
                            is_claim_row = true;
                        }
                    }
                }
            }
        }
        const u32 cl_mask = __ballot_sync(kFullWarpMask, is_claim_row);
        if (cl_mask != 0U) {
            const int off_in_wave = __popc(cl_mask & ((1U << static_cast<u32>(lane)) - 1U));
            if (is_claim_row) {
                const int idx = n_claims + off_in_wave;
                if (idx < 32) {
                    ws.claim_rows[idx] = static_cast<u8>(k);
                }
            }
            n_claims += __popc(cl_mask);
        }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        disc_nt_mask |= __shfl_xor_sync(kFullWarpMask, disc_nt_mask, off);
        disc_tp_mask |= __shfl_xor_sync(kFullWarpMask, disc_tp_mask, off);
    }
    const bool any_disc = (__ballot_sync(kFullWarpMask, local_has_disc) != 0U);
    const bool has_pass = (__ballot_sync(kFullWarpMask, local_has_pass) != 0U);
    if (n_claims > 32) {
        n_claims = 32;
    }
    __syncwarp();

    // Phase 2: Unified stage loop (stage 0 = all discards + pass; stages 1..n_claims = claims/kans).
    // Funneling all stages through one single compute_yaku_dist16_v73 and one single 2-pass
    // eval_tenpai_slot_v73 keeps peak registers <=128 and STACK: 0 across sm_90a and sm_120.
    const int n_disc_nt = __popcll(static_cast<unsigned long long>(disc_nt_mask));
    const int n_disc_tp = __popcll(static_cast<unsigned long long>(disc_tp_mask));
    for (int stage = 0; stage <= n_claims; ++stage) {
        bool stage_active = false;
        int n_nt = 0;
        int n_tp = 0;
        const i8* job_base_h37 = ws.base_h37;
        const u16* job_melds = ws.cur_melds;
        int job_mc = ws.actor_mc;
        bool job_conc = (ws.actor_concealed != 0U);
        int job_tsets = clamp_int(4 - ws.actor_mc, 0, 4);

        if (stage == 0) {
            if (any_disc || has_pass) {
                stage_active = true;
                const bool pass_is_tp = has_pass && (ws.base_sh <= 0);
                const bool pass_is_nt = has_pass && (ws.base_sh > 0);
                n_nt = n_disc_nt + (pass_is_nt ? 1 : 0);
                n_tp = n_disc_tp + (pass_is_tp ? 1 : 0);
                if (n_nt > 0) {
                    precompute_clamp_base_warp(
                        cfg.tables,
                        ws.base_h37,
                        job_tsets,
                        false,
                        ws.cl,
                        lane
                    );
                }
            }
        } else {
            if (stage == 1) {
                for (int f = lane; f < kTileTypes; f += 32) {
                    ws.best_claim_exp_by_d[f] = 0.0F;
                }
                __syncwarp();
            }
            if (lane == 0) {
                const int k_row = static_cast<int>(ws.claim_rows[stage - 1]);
                const std::size_t row_idx = ws.base_row + static_cast<std::size_t>(k_row);
                const int act_c = static_cast<int>(views.desc_i8[row_idx * 16U]);
                ws.cl.row_k = k_row;
                ws.cl.act_id = act_c;
                ws.cl.valid = 0U;
                for (int m = 0; m < kMaxMelds; ++m) {
                    ws.cl.claim_melds[m] = (m < ws.actor_mc) ? ws.cur_melds[m] : kEmptyMeld;
                }

                const bool is_pon = (act_c == kActionPon || act_c == kActionPonRed);
                const bool is_chi = is_chi_action(act_c);
                const bool is_open_kan = (act_c == kActionOpenKan);
                const bool is_self_kan = is_self_kan_action(act_c);

                int rm1 = -1;
                int cnt1 = 0;
                int rm2 = -1;
                int cnt2 = 0;
                int post_mc = ws.actor_mc;
                bool post_conc = false;
                bool needs_discard = false;
                bool is_red_call = false;
                int kan_disc_danger_face = -1;
                u64 forbid = 0ULL;
                bool ok = true;

                const int tgt = ws.target;
                const int tgt_face = (tgt >= 0 && tgt < kTileTypesWithRed) ? to_tile_type(tgt) : -1;
                const int hero = ws.actor & 3;
                const int pon_src =
                    (ws.last_player >= 0 && ws.last_player < kPlayers && ws.last_player != hero)
                    ? ((ws.last_player - hero + kPlayers) & 3)
                    : 1;

                if (is_pon) {
                    if (tgt_face < 0 || ws.actor_mc >= kMaxMelds) {
                        ok = false;
                    } else if (act_c == kActionPon) {
                        rm1 = tgt_face;
                        cnt1 = 2;
                    } else if (!is_five_type(tgt_face)) {
                        ok = false;
                    } else {
                        rm1 = tgt_face;
                        cnt1 = 1;
                        rm2 = to_red(tgt_face);
                        cnt2 = 1;
                    }
                    if (ok) {
                        post_mc = ws.actor_mc + 1;
                        ws.cl.claim_melds[ws.actor_mc] = meld_make(act_c, tgt, pon_src);
                        needs_discard = true;
                        forbid = 1ULL << static_cast<u32>(tgt_face);
                        is_red_call = (act_c == kActionPonRed) || is_red_tile(tgt);
                    }
                } else if (is_chi) {
                    const int cidx = chi_index(act_c);
                    const int rank = (tgt_face >= 0) ? (tgt_face % 9) : -1;
                    const int lo_rank = rank - cidx;
                    if (tgt_face < 0 || tgt_face >= 27 || ws.actor_mc >= kMaxMelds || cidx < 0 ||
                        lo_rank < 0 || lo_rank > 6) {
                        ok = false;
                    } else {
                        const int base_f = tgt_face - cidx;
                        const int f1 = (cidx == 0) ? (base_f + 1) : base_f;
                        const int f2 = (cidx == 2) ? (base_f + 1) : (base_f + 2);
                        if (is_red_chi_action(act_c)) {
                            rm1 = hand_has_red_of(ws.base_h37, f1) ? to_red(f1) : f1;
                            rm2 = hand_has_red_of(ws.base_h37, f2) ? to_red(f2) : f2;
                        } else {
                            rm1 = f1;
                            rm2 = f2;
                        }
                        cnt1 = 1;
                        cnt2 = 1;
                        post_mc = ws.actor_mc + 1;
                        ws.cl.claim_melds[ws.actor_mc] = meld_make(act_c, tgt, kPlayers - 1);
                        needs_discard = true;
                        forbid = 1ULL << static_cast<u32>(tgt_face);
                        const int prohib = meld_prohibitive_tile_type_after_chi(act_c, tgt);
                        if (prohib >= 0 && prohib < kTileTypes) {
                            forbid |= 1ULL << static_cast<u32>(prohib);
                        }
                        is_red_call = is_red_chi_action(act_c) || is_red_tile(tgt);
                    }
                } else if (is_open_kan) {
                    if (tgt_face < 0 || ws.actor_mc >= kMaxMelds) {
                        ok = false;
                    } else {
                        if (is_five_type(tgt_face) && !is_red_tile(tgt) &&
                            ws.base_h37[to_red(tgt_face)] > 0) {
                            rm1 = tgt_face;
                            cnt1 = 2;
                            rm2 = to_red(tgt_face);
                            cnt2 = 1;
                        } else {
                            rm1 = tgt_face;
                            cnt1 = 3;
                        }
                        post_mc = ws.actor_mc + 1;
                        ws.cl.claim_melds[ws.actor_mc] = meld_make(kActionOpenKan, tgt, pon_src);
                        needs_discard = false;
                        is_red_call = cfg.rules.use_red_fives && is_five_type(tgt_face) &&
                            (is_red_tile(tgt) || (rm2 >= kTileTypes));
                    }
                } else if (is_self_kan) {
                    const int kf = act_c - kTileTypesWithRed;
                    if (kf < 0 || kf >= kTileTypes) {
                        ok = false;
                    } else {
                        int pon_slot = -1;
                        for (int m = 0; m < ws.actor_mc && m < kMaxMelds; ++m) {
                            if (meld_is_pon(ws.cur_melds[m]) &&
                                meld_target_type(ws.cur_melds[m]) == kf) {
                                pon_slot = m;
                                break;
                            }
                        }
                        if (pon_slot >= 0) {
                            const int rm_k =
                                (is_five_type(kf) && ws.base_h37[kf] <= 0) ? to_red(kf) : kf;
                            rm1 = rm_k;
                            cnt1 = 1;
                            post_mc = ws.actor_mc;
                            post_conc = false;
                            const int old_src = meld_src(ws.cur_melds[pon_slot]);
                            const bool red_k =
                                is_red_tile(rm_k) || meld_contains_red(ws.cur_melds[pon_slot]);
                            ws.cl.claim_melds[pon_slot] = meld_make(
                                act_c,
                                (red_k && is_five_type(kf)) ? to_red(kf) : kf,
                                old_src
                            );
                            needs_discard = false;
                            kan_disc_danger_face = kf;
                            is_red_call = cfg.rules.use_red_fives && is_five_type(kf) && red_k;
                        } else if (ws.actor_mc >= kMaxMelds) {
                            ok = false;
                        } else {
                            const bool has_r = is_five_type(kf) && ws.base_h37[to_red(kf)] > 0;
                            if (has_r) {
                                rm1 = kf;
                                cnt1 = 3;
                                rm2 = to_red(kf);
                                cnt2 = 1;
                            } else {
                                rm1 = kf;
                                cnt1 = 4;
                            }
                            post_mc = ws.actor_mc + 1;
                            post_conc = (ws.actor_concealed != 0U);
                            ws.cl.claim_melds[ws.actor_mc] =
                                meld_make(act_c, has_r ? to_red(kf) : kf, 0);
                            needs_discard = false;
                            is_red_call = cfg.rules.use_red_fives && has_r;
                        }
                    }
                } else {
                    ok = false;
                }

                if (ok &&
                    (rm1 < 0 || rm1 >= kTileTypesWithRed ||
                     static_cast<int>(ws.base_h37[rm1]) < cnt1)) {
                    ok = false;
                }
                if (ok && cnt2 > 0 &&
                    (rm2 < 0 || rm2 >= kTileTypesWithRed ||
                     static_cast<int>(ws.base_h37[rm2]) < cnt2)) {
                    ok = false;
                }

                if (ok) {
                    ws.cl.rm1 = static_cast<i8>(rm1);
                    ws.cl.cnt1 = static_cast<i8>(cnt1);
                    ws.cl.rm2 = static_cast<i8>(rm2);
                    ws.cl.cnt2 = static_cast<i8>(cnt2);
                    ws.cl.post_mc = static_cast<u8>(post_mc);
                    ws.cl.post_conc = post_conc ? 1U : 0U;
                    ws.cl.needs_discard = needs_discard ? 1U : 0U;
                    ws.cl.is_red_call = is_red_call ? 1U : 0U;
                    ws.cl.kan_disc_danger_face = static_cast<i8>(kan_disc_danger_face);
                    ws.cl.forbid = forbid;
                    const auto ms_post = v73_detail::summarize_melds_v73(
                        ws.cl.claim_melds,
                        post_mc,
                        ws.round_wind,
                        ws.actor_sw,
                        ws.omote_dora,
                        cfg.rules.use_red_fives
                    );
                    ws.cl.suit_mask = static_cast<u8>(ms_post.suit_mask);
                    ws.cl.has_honor = ms_post.has_honor ? 1U : 0U;
                    ws.cl.meld_omote_dora = ms_post.meld_omote_dora;
                    ws.cl.meld_aka = ms_post.meld_aka;
                    ws.cl.valid = 1U;
                }
            }
            __syncwarp();

            if (ws.cl.valid != 0U) {
                const int rm1_v = static_cast<int>(ws.cl.rm1);
                const int cnt1_v = static_cast<int>(ws.cl.cnt1);
                const int rm2_v = static_cast<int>(ws.cl.rm2);
                const int cnt2_v = static_cast<int>(ws.cl.cnt2);
                for (int t = lane; t < kTileTypesWithRed; t += 32) {
                    i8 v = ws.base_h37[t];
                    if (t == rm1_v) {
                        v = static_cast<i8>(v - cnt1_v);
                    }
                    if (cnt2_v > 0 && t == rm2_v) {
                        v = static_cast<i8>(v - cnt2_v);
                    }
                    ws.cl.slot_h37[t] = v;
                }
                __syncwarp();

                job_base_h37 = ws.cl.slot_h37;
                job_melds = ws.cl.claim_melds;
                job_mc = static_cast<int>(ws.cl.post_mc);
                job_conc = (ws.cl.post_conc != 0U);
                job_tsets = clamp_int(4 - job_mc, 0, 4);

                precompute_clamp_base_warp(
                    cfg.tables,
                    ws.cl.slot_h37,
                    job_tsets,
                    true,
                    ws.cl,
                    lane
                );

                if (ws.cl.needs_discard != 0U) {
                    // Pass 1: 32-lane parallel minimum post-call shanten across legal discards.
                    const u64 forb = ws.cl.forbid;
                    int sh_d0 = 99;
                    int sh_d1 = 99;
                    for (int pass = 0; pass < 2; ++pass) {
                        const int d = pass * 32 + lane;
                        int sh_d = 99;
                        if (d < kTileTypes && (((forb >> static_cast<u32>(d)) & 1ULL) == 0ULL) &&
                            stage2b_detail::h37_face_cnt(ws.cl.slot_h37, d) > 0) {
                            const int gd = (d >= 27) ? 3 : (d / 9);
                            const int sub_r = (gd == 3) ? (d - 27 + 2) : (d - gd * 9);
                            const auto dg = stage2b_detail::unpack_dp32(
                                shanten_word(cfg.tables, ws.cl.bc[gd] - pow5(sub_r))
                            );
                            sh_d = stage2b_detail::combine_dp32(dg, ws.cl.bm_no[gd], job_tsets) - 1;
                        }
                        if (pass == 0) {
                            sh_d0 = sh_d;
                        } else {
                            sh_d1 = sh_d;
                        }
                    }
                    int min_post_sh = (sh_d0 < sh_d1) ? sh_d0 : sh_d1;
#pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) {
                        const int ov = __shfl_xor_sync(kFullWarpMask, min_post_sh, off);
                        if (ov < min_post_sh) {
                            min_post_sh = ov;
                        }
                    }
                    u64 m_mask = 0ULL;
                    if (min_post_sh < 99) {
                        const u32 m_lo = __ballot_sync(kFullWarpMask, sh_d0 == min_post_sh);
                        const u32 m_hi = __ballot_sync(
                                             kFullWarpMask,
                                             (lane + 32 < kTileTypes) && (sh_d1 == min_post_sh)
                                         ) &
                            3U;
                        m_mask = static_cast<u64>(m_lo) | (static_cast<u64>(m_hi) << 32U);
                    }
                    if (lane == 0) {
                        ws.cl.post_sh = min_post_sh;
                        ws.cl.min_sh_mask = m_mask;
                    }
                    __syncwarp();

                    if (ws.cl.post_sh < 99 && ws.cl.min_sh_mask != 0ULL) {
                        stage_active = true;
                        const int n_min =
                            __popcll(static_cast<unsigned long long>(ws.cl.min_sh_mask));
                        if (ws.cl.post_sh > 0) {
                            // Pass 2a: s_plus cache + 32-lane parallel ukeire per min-sh discard.
                            auto& uke = ws.u.work.sub.uke;
                            for (int u = lane; u < kTileTypes; u += 32) {
                                if (ws.live_or_unseen[u] > 0 &&
                                    stage2b_detail::h37_face_cnt(ws.cl.slot_h37, u) < 4) {
                                    const int gu = (u >= 27) ? 3 : (u / 9);
                                    const int ur = (gu == 3) ? (u - 27 + 2) : (u - gu * 9);
                                    uke.s_plus[u] =
                                        shanten_word(cfg.tables, ws.cl.bc[gu] + pow5(ur));
                                } else {
                                    uke.s_plus[u] = 0U;
                                }
                            }
                            __syncwarp();

                            u64 d_rem = ws.cl.min_sh_mask;
                            while (d_rem != 0ULL) {
                                const int d = __ffsll(static_cast<long long>(d_rem)) - 1;
                                d_rem &= (d_rem - 1ULL);
                                const int d_rm =
                                    (is_five_type(d) && ws.cl.slot_h37[d] <= 0) ? to_red(d) : d;
                                if (ws.cl.slot_h37[d_rm] > 0) {
                                    const int gd = (d >= 27) ? 3 : (d / 9);
                                    const int sub_r = (gd == 3) ? (d - 27 + 2) : (d - gd * 9);
                                    if (lane < 4) {
                                        const int c_val = (lane == gd)
                                            ? (ws.cl.bc[lane] - pow5(sub_r))
                                            : ws.cl.bc[lane];
                                        uke.dc[lane] = c_val;
                                        uke.dd[lane] = (lane == gd)
                                            ? stage2b_detail::unpack_dp32(
                                                  shanten_word(cfg.tables, c_val)
                                              )
                                            : ws.cl.bd[lane];
                                    }
                                    __syncwarp();
                                    if (lane == 0) {
                                        uke.dd01 = (gd < 2)
                                            ? stage2b_detail::merge_dp32(uke.dd[0], uke.dd[1])
                                            : ws.cl.bd01;
                                    } else if (lane == 1) {
                                        uke.dd23 = (gd >= 2)
                                            ? stage2b_detail::merge_dp32(uke.dd[2], uke.dd[3])
                                            : ws.cl.bd23;
                                    }
                                    __syncwarp();
                                    if (lane < 4) {
                                        if (lane == 0) {
                                            uke.dm_no[0] =
                                                stage2b_detail::merge_dp32(uke.dd[1], uke.dd23);
                                        } else if (lane == 1) {
                                            uke.dm_no[1] =
                                                stage2b_detail::merge_dp32(uke.dd[0], uke.dd23);
                                        } else if (lane == 2) {
                                            uke.dm_no[2] =
                                                stage2b_detail::merge_dp32(uke.dd01, uke.dd[3]);
                                        } else {
                                            uke.dm_no[3] =
                                                stage2b_detail::merge_dp32(uke.dd01, uke.dd[2]);
                                        }
                                    }
                                    __syncwarp();

                                    int d_uk_sum = 0;
                                    for (int u = lane; u < kTileTypes; u += 32) {
                                        const int lu = ws.live_or_unseen[u];
                                        const int cnt_after =
                                            stage2b_detail::h37_face_cnt(ws.cl.slot_h37, u) -
                                            (u == d ? 1 : 0);
                                        if (lu <= 0 || cnt_after >= 4) {
                                            continue;
                                        }
                                        const int gu = (u >= 27) ? 3 : (u / 9);
                                        stage2b_detail::Stage2BShDp32 ug{};
                                        if (u == d) {
                                            ug = ws.cl.bd[gd];
                                        } else if (gu != gd) {
                                            ug = stage2b_detail::unpack_dp32(uke.s_plus[u]);
                                        } else {
                                            const int ur = (gu == 3) ? (u - 27 + 2) : (u - gu * 9);
                                            ug = stage2b_detail::unpack_dp32(
                                                shanten_word(cfg.tables, uke.dc[gu] + pow5(ur))
                                            );
                                        }
                                        const int nsh = stage2b_detail::combine_dp32(
                                                            ug,
                                                            uke.dm_no[gu],
                                                            job_tsets
                                                        ) -
                                            1;
                                        if (nsh < ws.cl.post_sh) {
                                            d_uk_sum += lu;
                                        }
                                    }
#pragma unroll
                                    for (int off = 16; off >= 1; off >>= 1) {
                                        d_uk_sum += __shfl_xor_sync(kFullWarpMask, d_uk_sum, off);
                                    }
                                    if (lane == 0) {
                                        ws.cl.d_uk[d] = static_cast<u16>(d_uk_sum);
                                    }
                                    // Hopper ITS WAR barrier before next d overwrites uke.dc/dd/dm_no.
                                    __syncwarp();
                                }
                            }
                            n_nt = n_min;
                        } else {
                            n_tp = n_min;
                        }
                    }
                } else {
                    // OpenKan / Ankan / Kakan: no discard before draw.
                    if (lane == 0) {
                        ws.cl.post_sh =
                            stage2b_detail::combine_dp32(ws.cl.bd01, ws.cl.bd23, job_tsets) - 1;
                    }
                    __syncwarp();
                    if (ws.cl.post_sh < 99) {
                        stage_active = true;
                        if (ws.cl.post_sh > 0) {
                            int p_uk_sum = 0;
                            for (int u = lane; u < kTileTypes; u += 32) {
                                const int lu = ws.live_or_unseen[u];
                                if (lu <= 0 ||
                                    stage2b_detail::h37_face_cnt(ws.cl.slot_h37, u) >= 4) {
                                    continue;
                                }
                                const int gu = (u >= 27) ? 3 : (u / 9);
                                const int ur = (gu == 3) ? (u - 27 + 2) : (u - gu * 9);
                                const auto ug = stage2b_detail::unpack_dp32(
                                    shanten_word(cfg.tables, ws.cl.bc[gu] + pow5(ur))
                                );
                                const int nsh =
                                    stage2b_detail::combine_dp32(ug, ws.cl.bm_no[gu], job_tsets) -
                                    1;
                                if (nsh < ws.cl.post_sh) {
                                    p_uk_sum += lu;
                                }
                            }
#pragma unroll
                            for (int off = 16; off >= 1; off >>= 1) {
                                p_uk_sum += __shfl_xor_sync(kFullWarpMask, p_uk_sum, off);
                            }
                            if (lane == 0) {
                                ws.cl.post_uk = p_uk_sum;
                            }
                            __syncwarp();
                            n_nt = 1;
                        } else {
                            n_tp = 1;
                        }
                    }
                }
            }
        }

        // Single unified Non-Tenpai Job Evaluator (1 call site of compute_yaku_dist16_v73 + O(1) clamp).
        if (stage_active && n_nt > 0) {
            for (int base_j = 0; base_j < n_nt; base_j += 16) {
                const int batch_n = min_i32_dev(16, n_nt - base_j);
                if (lane < batch_n) {
                    const int j = base_j + lane;
                    int rm_face = -1;
                    int rm_idx = -1;
                    int j_post_sh = 0;
                    int dst_slot = 34;
                    bool job_ok = true;
                    if (stage == 0) {
                        if (j < n_disc_nt) {
                            const int df_j = select_bit64_v73(disc_nt_mask, j);
                            rm_face = df_j;
                            rm_idx = (is_five_type(df_j) && ws.base_h37[df_j] <= 0) ? to_red(df_j)
                                                                                    : df_j;
                            j_post_sh = static_cast<int>(sh_ptr->d_min[df_j]);
                            dst_slot = df_j;
                        } else {
                            j_post_sh = ws.base_sh;
                            dst_slot = 34;
                        }
                    } else if (ws.cl.needs_discard != 0U) {
                        const int dj = select_bit64_v73(ws.cl.min_sh_mask, j);
                        rm_face = dj;
                        rm_idx = (is_five_type(dj) && ws.cl.slot_h37[dj] <= 0) ? to_red(dj) : dj;
                        job_ok = (ws.cl.slot_h37[rm_idx] > 0);
                        j_post_sh = ws.cl.post_sh;
                        dst_slot = dj;
                    } else {
                        j_post_sh = ws.cl.post_sh;
                        dst_slot = 34;
                    }

                    if (job_ok) {
                        i8* const lh = ws.u.work.h37[lane];
                        for (int t = 0; t < kTileTypesWithRed; ++t) {
                            lh[t] = job_base_h37[t];
                        }
                        if (rm_idx >= 0) {
                            lh[rm_idx] = static_cast<i8>(lh[rm_idx] - 1);
                        }
                        YakuDist16V73 yd = compute_yaku_dist16_v73(
                            lh,
                            job_melds,
                            job_mc,
                            job_conc,
                            ws.live_or_unseen,
                            ws.round_wind,
                            ws.actor_sw
                        );
                        clamp_yaku_dist_fast_v73(
                            yd,
                            cfg.tables,
                            ws.cl,
                            rm_face,
                            j_post_sh,
                            job_tsets
                        );
                        const float yr = job_conc ? v73_detail::max_f32(
                                                        menzen_yaku_readiness_v73(yd),
                                                        (ws.can_rii_eventually != 0U) ? 0.5F : 0.0F
                                                    )
                                                  : open_yaku_readiness_v73(yd);
                        ws.u.work.nt_yr[dst_slot] = yr;
                        ws.u.work.nt_ly[dst_slot] =
                            static_cast<u8>(best_likely_yaku_han_v73(yd, job_conc));
                    }
                }
                // Barrier before next chunk overwrites h37[0..15] and before consumer reads nt_yr/nt_ly.
                __syncwarp();
            }
        }

        // Single unified Tenpai Job Evaluator (1 call site of v72_wait_mask_13 + 2-pass yaku_evaluate).
        if (stage_active && n_tp > 0) {
            if (stage == 0) {
                for (int ti = lane; ti < 40; ti += 32) {
                    ws.u.work.tp_rm_to_slot[ti] = 0xFFU;
                }
                __syncwarp();
            }
            if (lane < n_tp && lane < 16) {
                int rm_idx = -1;
                int d_face = -1;
                bool is_fur = false;
                bool job_ok = true;
                i8* const lh = ws.u.work.h37[lane];
                for (int t = 0; t < kTileTypesWithRed; ++t) {
                    lh[t] = job_base_h37[t];
                }
                if (stage == 0) {
                    if (lane < n_disc_tp) {
                        rm_idx = select_bit64_v73(disc_tp_mask, lane);
                        d_face = to_tile_type(rm_idx);
                        ws.u.work.tp_rm_to_slot[rm_idx] = static_cast<u8>(lane);
                        lh[rm_idx] = static_cast<i8>(lh[rm_idx] - 1);
                        is_fur = (((sh_ptr->disc_tenpai_furiten_mask >> static_cast<u32>(d_face)) &
                                   1ULL) != 0ULL) ||
                            (ws.perm_pass_fur != 0U);
                    } else {
                        ws.u.work.tp_rm_to_slot[37] = static_cast<u8>(lane);
                    }
                } else if (ws.cl.needs_discard != 0U) {
                    d_face = select_bit64_v73(ws.cl.min_sh_mask, lane);
                    rm_idx = (is_five_type(d_face) && ws.cl.slot_h37[d_face] <= 0) ? to_red(d_face)
                                                                                   : d_face;
                    job_ok = (ws.cl.slot_h37[rm_idx] > 0);
                    if (job_ok) {
                        lh[rm_idx] = static_cast<i8>(lh[rm_idx] - 1);
                    }
                }

                if (job_ok) {
                    const u64 wm = v72_detail::v72_wait_mask_13(cfg.tables, lh, job_mc);
                    if (stage == 0 && lane >= n_disc_tp) {
                        is_fur =
                            ((wm & ws.own_disc_mask_actor) != 0ULL) || (ws.perm_pass_fur != 0U);
                    } else if (stage > 0) {
                        const u64 riv_after = ws.own_disc_mask_actor |
                            ((ws.cl.needs_discard != 0U) ? (1ULL << static_cast<u32>(d_face))
                                                         : 0ULL);
                        is_fur = ((wm & riv_after) != 0ULL) || (ws.perm_pass_fur != 0U);
                    }
                    eval_tenpai_slot_v73(
                        cfg,
                        ws,
                        lh,
                        job_melds,
                        job_mc,
                        job_conc,
                        wm,
                        is_fur,
                        ws.u.work.sub.ev_slot[lane]
                    );
                }
            }
            __syncwarp();
        }

        // Emit stage outputs.
        if (stage_active) {
            const bool kiriage = ws.sctx.cert_rules.kiriage_mangan;
            const bool hero_is_dlr = ((ws.sctx.actor & 3) == (ws.sctx.dealer & 3));
            if (stage == 0) {
                for (int k = lane; k < ws.n_rows; k += 32) {
                    const std::size_t row_idx = ws.base_row + static_cast<std::size_t>(k);
                    const i8* const drow = views.desc_i8 + row_idx * 16U;
                    const int raw_act = static_cast<int>(drow[0]);
                    if (raw_act < 0 || raw_act >= kNumActionsV71) {
                        continue;
                    }
                    const int d_kind = static_cast<int>(drow[1]);
                    const int d_pri = static_cast<int>(drow[3]);
                    const int d_red = static_cast<int>(drow[4]);

                    if (raw_act == kActionPass || d_kind == token_wire_detail::kKindPass) {
                        const int post_sh = ws.base_sh;
                        const int post_uk = ws.base_uk;
                        const int post_dora = ws.base_dora;
                        const int post_aka = ws.base_aka;
                        float c4 = 0.0F;
                        float c5 = 0.0F;
                        float c8 = 0.0F;
                        float c9 = 0.0F;
                        float c10 = 0.0F;
                        float c13 = 0.0F;
                        if (post_sh <= 0) {
                            const u8 pslot = ws.u.work.tp_rm_to_slot[37];
                            const TenpaiResV73 res =
                                (pslot < 16U) ? ws.u.work.sub.ev_slot[pslot].res : TenpaiResV73{};
                            const bool rii = (ws.actor_riichi != 0U);
                            c4 = rii ? 1.0F : res.dama_yaku_live_frac;
                            c5 = rii ? res.riichi_han_live_avg : res.dama_han_live_avg;
                            const float epts = rii ? res.riichi_exp_win_pts : res.dama_exp_win_pts;
                            c8 = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
                            c9 = v72_clamp_f32(
                                static_cast<float>(res.n_waits) * (1.0F / 9.0F),
                                0.0F,
                                1.0F
                            );
                            c10 = (res.is_fur != 0U) ? 1.0F : 0.0F;
                            c13 = (ws.wall_rem <= 12)
                                ? ws.ry_tp_2v2
                                : (rii ? res.riichi_ron_rank_gain : res.dama_ron_rank_gain);
                        } else {
                            const float yr = ws.u.work.nt_yr[34];
                            c4 = yr;
                            int est_bp = 0;
                            if (yr > 0.0F) {
                                const int ly = static_cast<int>(ws.u.work.nt_ly[34]);
                                const int est_han = (ly > 0 ? ly : 1) + post_dora + post_aka;
                                c5 =
                                    v72_clamp_f32(static_cast<float>(est_han) * 0.125F, 0.0F, 1.5F);
                                est_bp = yaku_score(est_han, 30, kiriage);
                                const float epts = static_cast<float>(v73_detail::win_pts_from_bp(
                                    est_bp,
                                    hero_is_dlr,
                                    ws.sctx.honba,
                                    ws.sctx.kyotaku
                                ));
                                c8 = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
                            }
                            c13 = (ws.wall_rem <= 12)
                                ? ws.ry_nt_2v2
                                : est_rank_swing_v73(ws.sctx, ws.iw_pack, ws.pre_rank, est_bp);
                        }
                        store_cand_feat_row_u4(
                            views.out_cand_feat_bf16,
                            row_idx,
                            v72_clamp_f32(
                                stage2b_detail::fdiv_rn(static_cast<float>(7 - post_sh), 7.0F),
                                0.0F,
                                8.0F / 7.0F
                            ),
                            0.0F,
                            v72_clamp_f32(static_cast<float>(post_uk) * (1.0F / 32.0F), 0.0F, 2.0F),
                            0.0F,
                            c4,
                            c5,
                            v72_clamp_f32(static_cast<float>(post_dora) * 0.125F, 0.0F, 1.5F),
                            v72_clamp_f32(static_cast<float>(post_aka) * (1.0F / 3.0F), 0.0F, 1.0F),
                            c8,
                            c9,
                            c10,
                            1.0F,
                            (ws.actor_concealed != 0U) ? 1.0F : 0.0F,
                            c13,
                            0.0F,
                            0.0F
                        );
                        continue;
                    }

                    const bool is_rii_act = is_fused_riichi_action(raw_act) ||
                        d_kind == token_wire_detail::kKindRiichiDiscard;
                    const bool is_disc_act = is_discard_action(raw_act) ||
                        raw_act == kActionTsumogiri || is_rii_act ||
                        d_kind == token_wire_detail::kKindDiscard ||
                        d_kind == token_wire_detail::kKindTsumogiri;
                    if (!is_disc_act) {
                        continue;
                    }

                    int df_e = 0;
                    bool disc_red = false;
                    int rm_idx = -1;
                    bool can_rm = false;
                    resolve_disc_action_v73(
                        raw_act,
                        d_pri,
                        d_red,
                        ws.last_draw,
                        ws.base_h37,
                        df_e,
                        disc_red,
                        rm_idx,
                        can_rm
                    );

                    const int post_dora =
                        max_i32_dev(0, ws.base_dora - static_cast<int>(ws.omote_dora[df_e]));
                    const int post_aka = max_i32_dev(
                        0,
                        ws.base_aka - ((cfg.rules.use_red_fives && disc_red) ? 1 : 0)
                    );
                    const int post_sh = static_cast<int>(sh_ptr->d_min[df_e]);
                    const int post_uk = static_cast<int>(sh_ptr->ukeire_live[df_e]);
                    const float c11 = v72_clamp_f32(1.0F - ws.max_danger_1meld[df_e], 0.0F, 1.0F);
                    float c4 = 0.0F;
                    float c5 = 0.0F;
                    float c8 = 0.0F;
                    float c9 = 0.0F;
                    float c10 = 0.0F;
                    float c13 = 0.0F;
                    float c15 = 0.0F;

                    if (post_sh <= 0) {
                        const bool fur_d =
                            (((sh_ptr->disc_tenpai_furiten_mask >> static_cast<u32>(df_e)) &
                              1ULL) != 0ULL) ||
                            (ws.perm_pass_fur != 0U);
                        TenpaiResV73 res{};
                        if (can_rm) {
                            const u8 tslot = ws.u.work.tp_rm_to_slot[rm_idx];
                            if (tslot < 16U) {
                                res = ws.u.work.sub.ev_slot[tslot].res;
                            }
                        }
                        const bool eff_rii = is_rii_act || (ws.actor_riichi != 0U);
                        c4 = eff_rii ? 1.0F : res.dama_yaku_live_frac;
                        c5 = eff_rii ? res.riichi_han_live_avg : res.dama_han_live_avg;
                        if (eff_rii && c5 <= 0.0F) {
                            c5 = v72_clamp_f32(
                                static_cast<float>(1 + post_dora + post_aka) * 0.125F,
                                0.0F,
                                1.5F
                            );
                        }
                        const float epts = eff_rii ? res.riichi_exp_win_pts : res.dama_exp_win_pts;
                        c8 = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
                        c9 = v72_clamp_f32(
                            static_cast<float>(res.n_waits) * (1.0F / 9.0F),
                            0.0F,
                            1.0F
                        );
                        c10 = fur_d ? 1.0F : 0.0F;
                        c13 = (ws.wall_rem <= 12)
                            ? ws.ry_tp_2v2
                            : (eff_rii ? res.riichi_ron_rank_gain : res.dama_ron_rank_gain);
                        if (is_rii_act) {
                            c15 = res.delta_ev_rii_minus_dama;
                        } else if (
                            ws.actor_concealed != 0U && ws.actor_riichi == 0U &&
                            ws.riichi_legal != 0U &&
                            ((ws.riichi_tenpai_mask >> static_cast<u32>(df_e)) & 1ULL) != 0ULL
                        ) {
                            c15 = -res.delta_ev_rii_minus_dama;
                        }
                    } else {
                        const float yr = can_rm
                            ? ws.u.work.nt_yr[df_e]
                            : ((ws.actor_concealed != 0U && ws.can_rii_eventually != 0U) ? 0.5F
                                                                                         : 0.0F);
                        c4 = yr;
                        int est_bp = 0;
                        if (yr > 0.0F) {
                            const int ly = can_rm ? static_cast<int>(ws.u.work.nt_ly[df_e]) : 0;
                            const int est_han = (ly > 0 ? ly : 1) + post_dora + post_aka;
                            c5 = v72_clamp_f32(static_cast<float>(est_han) * 0.125F, 0.0F, 1.5F);
                            est_bp = yaku_score(est_han, 30, kiriage);
                            const float epts = static_cast<float>(v73_detail::win_pts_from_bp(
                                est_bp,
                                hero_is_dlr,
                                ws.sctx.honba,
                                ws.sctx.kyotaku
                            ));
                            c8 = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
                        }
                        c13 = (ws.wall_rem <= 12)
                            ? ws.ry_nt_2v2
                            : est_rank_swing_v73(ws.sctx, ws.iw_pack, ws.pre_rank, est_bp);
                    }

                    store_cand_feat_row_u4(
                        views.out_cand_feat_bf16,
                        row_idx,
                        v72_clamp_f32(
                            stage2b_detail::fdiv_rn(static_cast<float>(7 - post_sh), 7.0F),
                            0.0F,
                            8.0F / 7.0F
                        ),
                        v72_clamp_f32(static_cast<float>(ws.base_sh - post_sh) * 0.5F, -1.0F, 1.5F),
                        v72_clamp_f32(static_cast<float>(post_uk) * (1.0F / 32.0F), 0.0F, 2.0F),
                        v72_clamp_f32(
                            static_cast<float>(post_uk - ws.base_uk) * (1.0F / 32.0F),
                            -2.0F,
                            2.0F
                        ),
                        c4,
                        c5,
                        v72_clamp_f32(static_cast<float>(post_dora) * 0.125F, 0.0F, 1.5F),
                        v72_clamp_f32(static_cast<float>(post_aka) * (1.0F / 3.0F), 0.0F, 1.0F),
                        c8,
                        c9,
                        c10,
                        c11,
                        (ws.actor_concealed != 0U) ? 1.0F : 0.0F,
                        c13,
                        disc_red ? -1.0F : 0.0F,
                        c15
                    );
                }
            } else if (lane == 0) {
                // Stage >= 1: finalize single Claim/Kan row on lane 0 with S_3-invariant key + tie avg.
                const int post_sh = ws.cl.post_sh;
                int best_d = -1;
                int best_d_rm = -1;
                int best_slot = -1;
                u64 best_mask = 0ULL;
                int tie_cnt = 0;
                int post_uk = 0;
                const int n_min = (ws.cl.needs_discard != 0U)
                    ? __popcll(static_cast<unsigned long long>(ws.cl.min_sh_mask))
                    : 0;

                if (ws.cl.needs_discard != 0U) {
                    const bool prefer_yaku = !(post_sh <= 0 && ws.wall_rem <= 12);
                    CallDiscardKeyV73 best_key{};
                    for (int ci = 0; ci < n_min; ++ci) {
                        const int d = select_bit64_v73(ws.cl.min_sh_mask, ci);
                        const int d_rm =
                            (is_five_type(d) && ws.cl.slot_h37[d] <= 0) ? to_red(d) : d;
                        if (ws.cl.slot_h37[d_rm] <= 0) {
                            continue;
                        }
                        const int drop_dora_aka = static_cast<int>(ws.omote_dora[d]) +
                            ((cfg.rules.use_red_fives && d_rm >= kTileTypes) ? 1 : 0);
                        int d_uk = 0;
                        float d_yr = 0.0F;
                        float d_han = 0.0F;
                        bool d_fur = false;
                        if (post_sh <= 0) {
                            if (ci >= 16) {
                                continue;
                            }
                            const TenpaiResV73& tr = ws.u.work.sub.ev_slot[ci].res;
                            d_uk = static_cast<int>(tr.live_waits_total);
                            d_yr = tr.dama_yaku_live_frac;
                            d_han = tr.dama_han_live_avg;
                            d_fur = (tr.is_fur != 0U);
                        } else {
                            d_uk = static_cast<int>(ws.cl.d_uk[d]);
                            d_yr = ws.u.work.nt_yr[d];
                            if (d_yr > 0.0F) {
                                const int d_ly = static_cast<int>(ws.u.work.nt_ly[d]);
                                d_han = static_cast<float>((d_ly > 0 ? d_ly : 1) - drop_dora_aka);
                            }
                        }
                        const int d_tier = prefer_yaku
                            ? ((d_yr > 0.0F) ? ((post_sh <= 0 && d_fur) ? 1 : 2) : 0)
                            : 0;
                        const CallDiscardKeyV73 cand_key{
                            d_tier,
                            d_uk,
                            d_yr,
                            d_han,
                            -drop_dora_aka,
                            v72_clamp_f32(1.0F - ws.max_danger_1meld[d], 0.0F, 1.0F),
                        };
                        const S3Cmp cmp = (best_mask == 0ULL)
                            ? S3Cmp::kBetter
                            : compare_call_discard_v73(cand_key, best_key);
                        if (cmp == S3Cmp::kBetter) {
                            best_key = cand_key;
                            best_mask = 1ULL << static_cast<u32>(d);
                            best_d = d;
                            best_d_rm = d_rm;
                            best_slot = ci;
                            tie_cnt = 1;
                        } else if (cmp == S3Cmp::kTie) {
                            best_mask |= 1ULL << static_cast<u32>(d);
                            ++tie_cnt;
                        }
                    }
                    post_uk = (best_key.ukeire > 0) ? best_key.ukeire : 0;
                } else {
                    best_slot = 0;
                    post_uk = (post_sh <= 0)
                        ? static_cast<int>(ws.u.work.sub.ev_slot[0].res.live_waits_total)
                        : ws.cl.post_uk;
                }

                const int call_dora =
                    v73_detail::count_hand_omote_dora(ws.cl.slot_h37, ws.omote_dora) +
                    ws.cl.meld_omote_dora;
                const int call_aka =
                    v73_detail::count_hand_aka(ws.cl.slot_h37, cfg.rules.use_red_fives) +
                    ws.cl.meld_aka;
                const int post_dora =
                    call_dora - ((best_d >= 0) ? static_cast<int>(ws.omote_dora[best_d]) : 0);
                const int post_aka =
                    call_aka - ((cfg.rules.use_red_fives && best_d_rm >= kTileTypes) ? 1 : 0);

                const int safe_f = (ws.cl.needs_discard != 0U)
                    ? best_d
                    : static_cast<int>(ws.cl.kan_disc_danger_face);
                const float c11 = (safe_f >= 0 && safe_f < kTileTypes)
                    ? v72_clamp_f32(1.0F - ws.max_danger_1meld[safe_f], 0.0F, 1.0F)
                    : 1.0F;

                float c4 = 0.0F;
                float c5 = 0.0F;
                float c6 = s3_avg_dora_c6(post_dora, 1);
                float c7 = s3_avg_aka_c7(post_aka, 1);
                float c8 = 0.0F;
                float c9 = 0.0F;
                float c10 = 0.0F;
                float c13 = 0.0F;
                if (post_sh <= 0) {
                    if (ws.cl.needs_discard != 0U && tie_cnt > 1) {
                        CallTieAvgAccV73 acc{};
                        for (int ci = 0; ci < n_min && ci < 16; ++ci) {
                            const int d = select_bit64_v73(ws.cl.min_sh_mask, ci);
                            if (((best_mask >> static_cast<u32>(d)) & 1ULL) == 0ULL) {
                                continue;
                            }
                            const int d_rm =
                                (is_five_type(d) && ws.cl.slot_h37[d] <= 0) ? to_red(d) : d;
                            const TenpaiResV73& res = ws.u.work.sub.ev_slot[ci].res;
                            const int pd = call_dora - static_cast<int>(ws.omote_dora[d]);
                            const int pa = call_aka -
                                ((cfg.rules.use_red_fives && d_rm >= kTileTypes) ? 1 : 0);
                            const float c8_d =
                                v72_clamp_f32(res.dama_exp_win_pts * (1.0F / 16000.0F), 0.0F, 3.0F);
                            const float c9_d = v72_clamp_f32(
                                static_cast<float>(res.n_waits) * (1.0F / 9.0F),
                                0.0F,
                                1.0F
                            );
                            const float c13_d =
                                (ws.wall_rem <= 12) ? ws.ry_tp_2v2 : res.dama_ron_rank_gain;
                            acc.add(
                                pd,
                                pa,
                                res.dama_yaku_live_frac,
                                res.dama_han_live_avg,
                                c8_d,
                                c9_d,
                                res.is_fur != 0U,
                                c13_d
                            );
                        }
                        acc.finalize(c4, c5, c6, c7, c8, c9, c10, c13);
                    } else {
                        TenpaiResV73 res{};
                        if (best_slot >= 0) {
                            res = ws.u.work.sub.ev_slot[best_slot].res;
                        }
                        const bool eff_rii = (ws.cl.post_conc != 0U) && (ws.actor_riichi != 0U);
                        c4 = eff_rii ? 1.0F : res.dama_yaku_live_frac;
                        c5 = eff_rii ? res.riichi_han_live_avg : res.dama_han_live_avg;
                        const float epts = eff_rii ? res.riichi_exp_win_pts : res.dama_exp_win_pts;
                        c8 = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
                        c9 = v72_clamp_f32(
                            static_cast<float>(res.n_waits) * (1.0F / 9.0F),
                            0.0F,
                            1.0F
                        );
                        c10 = (res.is_fur != 0U) ? 1.0F : 0.0F;
                        c13 = (ws.wall_rem <= 12)
                            ? ws.ry_tp_2v2
                            : (eff_rii ? res.riichi_ron_rank_gain : res.dama_ron_rank_gain);
                    }
                } else {
                    if (ws.cl.needs_discard != 0U && tie_cnt > 1) {
                        int sum_dora = 0;
                        int sum_aka = 0;
                        u64 bm = best_mask;
                        while (bm != 0ULL) {
                            const int d = __ffsll(static_cast<long long>(bm)) - 1;
                            bm &= (bm - 1ULL);
                            const int d_rm =
                                (is_five_type(d) && ws.cl.slot_h37[d] <= 0) ? to_red(d) : d;
                            sum_dora += call_dora - static_cast<int>(ws.omote_dora[d]);
                            sum_aka += call_aka -
                                ((cfg.rules.use_red_fives && d_rm >= kTileTypes) ? 1 : 0);
                        }
                        c6 = s3_avg_dora_c6(sum_dora, tie_cnt);
                        c7 = s3_avg_aka_c7(sum_aka, tie_cnt);
                    }
                    const int nt_idx = (ws.cl.needs_discard != 0U) ? best_d : 34;
                    const float yr = (nt_idx >= 0) ? ws.u.work.nt_yr[nt_idx] : 0.0F;
                    c4 = yr;
                    int est_bp = 0;
                    if (yr > 0.0F) {
                        const int ly =
                            (nt_idx >= 0) ? static_cast<int>(ws.u.work.nt_ly[nt_idx]) : 0;
                        const int est_han = (ly > 0 ? ly : 1) + post_dora + post_aka;
                        c5 = v72_clamp_f32(static_cast<float>(est_han) * 0.125F, 0.0F, 1.5F);
                        est_bp = yaku_score(est_han, 30, kiriage);
                        const float epts = static_cast<float>(v73_detail::win_pts_from_bp(
                            est_bp,
                            hero_is_dlr,
                            ws.sctx.honba,
                            ws.sctx.kyotaku
                        ));
                        c8 = v72_clamp_f32(epts * (1.0F / 16000.0F), 0.0F, 3.0F);
                    }
                    c13 = (ws.wall_rem <= 12)
                        ? ws.ry_nt_2v2
                        : est_rank_swing_v73(ws.sctx, ws.iw_pack, ws.pre_rank, est_bp);
                }

                if (emit_cf) {
                    const std::size_t row_idx = ws.base_row + static_cast<std::size_t>(ws.cl.row_k);
                    store_cand_feat_row_u4(
                        views.out_cand_feat_bf16,
                        row_idx,
                        v72_clamp_f32(
                            stage2b_detail::fdiv_rn(static_cast<float>(7 - post_sh), 7.0F),
                            0.0F,
                            8.0F / 7.0F
                        ),
                        v72_clamp_f32(static_cast<float>(ws.base_sh - post_sh) * 0.5F, -1.0F, 1.5F),
                        v72_clamp_f32(static_cast<float>(post_uk) * (1.0F / 32.0F), 0.0F, 2.0F),
                        v72_clamp_f32(
                            static_cast<float>(post_uk - ws.base_uk) * (1.0F / 32.0F),
                            -2.0F,
                            2.0F
                        ),
                        c4,
                        c5,
                        c6,
                        c7,
                        c8,
                        c9,
                        c10,
                        c11,
                        (ws.cl.post_conc != 0U) ? 1.0F : 0.0F,
                        c13,
                        (ws.cl.is_red_call != 0U) ? 1.0F : 0.0F,
                        0.0F
                    );
                }

                const int act_c = ws.cl.act_id;
                const bool is_claim_call =
                    (act_c == kActionPon || act_c == kActionPonRed || act_c == kActionOpenKan ||
                     is_chi_action(act_c));
                if (is_claim_call) {
                    ws.any_claim = 1U;
                    if (c8 > ws.best_claim_exp) {
                        ws.best_claim_exp = c8;
                    }
                    if (c5 > ws.best_claim_han) {
                        ws.best_claim_han = c5;
                    }
                    const float da =
                        clampf_v73(static_cast<float>(post_dora + post_aka) * 0.125F, 0.0F, 2.0F);
                    if (da > ws.best_claim_da) {
                        ws.best_claim_da = da;
                    }
                    u64 bm = best_mask;
                    while (bm != 0ULL) {
                        const int bd = __ffsll(static_cast<long long>(bm)) - 1;
                        bm &= (bm - 1ULL);
                        if (bd >= 0 && bd < kTileTypes && c8 > ws.best_claim_exp_by_d[bd]) {
                            ws.best_claim_exp_by_d[bd] = c8;
                        }
                    }
                }
            }
        }
        // Hopper ITS WAR barrier before next stage overwrites ws.cl / ws.u.work,
        // and RAW barrier before Phase 3 reads ws.any_claim / ws.best_claim_*.
        __syncwarp();
    }

    if (views.out_tok_ext_bf16 != nullptr && ws.any_claim != 0U) {
        u16* const ext_g = views.out_tok_ext_bf16 +
            static_cast<std::size_t>(game) * static_cast<std::size_t>(kV73TokExtFloats);
        for (int f = lane; f < kTileTypes; f += 32) {
            const float ce = ws.best_claim_exp_by_d[f];
            if (ce > 0.0F) {
                ext_g[f * kV73TokExtCols + 15] = f2bf(ce);
            }
        }
        if (lane == 0) {
            u16* const r38 = ext_g + 38 * kV73TokExtCols;
            r38[6] = f2bf(ws.best_claim_exp);
            r38[7] = f2bf(ws.best_claim_han);
            r38[8] = f2bf(ws.best_claim_da);
        }
    }
}

}  // namespace

void launch_v73_cand_feat_impl(
    bool from_fast,
    bool has_precomputed,
    const fast::DeviceBatch& batch,
    const State* states,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    const ShantenOutV71* shanten_opt,
    unsigned int blocks,
    cudaStream_t stream
) {
    if (from_fast) {
        if (has_precomputed) {
            v73_cand_feat_kernel<true, true>
                <<<blocks, kV73HeavyThreads, 0, stream>>>(batch, nullptr, cfg, views, shanten_opt);
        } else {
            v73_cand_feat_kernel<true, false>
                <<<blocks, kV73HeavyThreads, 0, stream>>>(batch, nullptr, cfg, views, shanten_opt);
        }
    } else {
        if (has_precomputed) {
            v73_cand_feat_kernel<false, true><<<blocks, kV73HeavyThreads, 0, stream>>>(
                fast::DeviceBatch{},
                states,
                cfg,
                views,
                shanten_opt
            );
        } else {
            v73_cand_feat_kernel<false, false><<<blocks, kV73HeavyThreads, 0, stream>>>(
                fast::DeviceBatch{},
                states,
                cfg,
                views,
                shanten_opt
            );
        }
    }
}

}  // namespace mahcu::cuda_detail
