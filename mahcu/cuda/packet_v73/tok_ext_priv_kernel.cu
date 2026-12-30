// Zero-spill warp-cooperative v7.3 privileged token-extension kernel.
#include "common_detail.cuh"
#include "hero_seen_detail.cuh"
#include "launch_detail.hpp"
#include "priv_scratch_detail.cuh"
#include "shanten_detail.cuh"

namespace mahcu::cuda_detail {
namespace {

// Kernel 3: Warp-cooperative hand-private tok_ext [B, 39, 16] encoder (4 warps/CTA, STACK: 0).
// Emits:
//   - Seat[34] cols 0..15 & Match[38] cols 4..5 (clamped hero_yd via clamp_yaku_dist_to_shanten_v73)
//   - On 13-tile claim turns: single offered target tile delta=+1 into tok_ext[target_face, 7..14]
//   - On 14-tile discard turns: all held faces in parallel across 32 lanes into tok_ext[f, 7..14]
//     + tenpai discards into tok_ext[f, 0..2] & Match[38] cols 0..1.
template <bool kFromFast>
__global__ void __launch_bounds__(kV73HeavyThreads, 2) v73_tok_ext_priv_kernel(
    fast::DeviceBatch batch,
    const State* MAHCU_RESTRICT states,
    PacketV73Config cfg,
    PacketV73Views views,
    const ShantenOutV71* MAHCU_RESTRICT shanten_opt
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int game = static_cast<int>(blockIdx.x) * kV73HeavyWarps + warp_in_blk;
    if (game >= cfg.games || views.out_tok_ext_bf16 == nullptr) {
        return;
    }

    __shared__ alignas(
        16
    ) unsigned char raw_smem[static_cast<std::size_t>(kV73HeavyWarps) * sizeof(V73PrivWarpScratch)];
    auto& ws = *reinterpret_cast<V73PrivWarpScratch*>(
        raw_smem + static_cast<std::size_t>(warp_in_blk) * sizeof(V73PrivWarpScratch)
    );

    if (lane == 0) {
        const bool pv = (views.tok_v72_pub_bf16 != nullptr) &&
            (views.tok_v72_pub_bf16
                 [static_cast<std::size_t>(game) * static_cast<std::size_t>(kTokenFloatsV72) +
                  static_cast<std::size_t>(38 * kTokenWidthV72 + 63)] != 0U);
        bool act_ok = !pv;
        if constexpr (kFromFast) {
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
                ws.target = static_cast<int>((f1 >> 21U) & 0x3FU) - 1;
                ws.kan_declared = static_cast<u8>((f1 >> 28U) & 1U);
                ws.round_idx = static_cast<int>(cm.round);
                ws.rlim = static_cast<int>(cm.round_limit);
                ws.actor_sw = static_cast<int>(cm.seat_wind[act]) & 3;
                ws.actor_mc = clamp_int(static_cast<int>((hz >> 24U) & 7U), 0, kMaxMelds);
                ws.actor_concealed = ((f0 >> static_cast<u32>(24 + act)) & 1U) != 0U ? 1U : 0U;
                ws.actor_riichi = ((f0 >> static_cast<u32>(act)) & 1U) != 0U ? 1U : 0U;
                const int nd = static_cast<int>(static_cast<i8>(rp & 0xFFU));
                const int ld = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
                ws.wall_rem = clamp_int(nd - ld + 1, 0, 70);
                ws.is_discard_node = (ws.target < 0 && ws.kan_declared == 0U) ? 1U : 0U;
                const bool disc_m = (m0 != 0U) || ((m1 & 0x1FU) != 0U) ||
                    ((m2 & (1U << static_cast<u32>(kActionTsumogiri - 64))) != 0U);
                ws.is_sh_discard_node = disc_m ? 1U : 0U;
                for (int p = 0; p < kPlayers; ++p) {
                    ws.sctx.scores_pts[p] = static_cast<std::int32_t>(cm.score[p]) * 100;
                    ws.sctx.init_wind[p] = static_cast<std::uint8_t>(cm.init_wind[p] & 3);
                }
                ws.sctx.honba = static_cast<int>(cm.honba);
                ws.sctx.kyotaku = static_cast<int>(cm.kyotaku);
            }
        } else {
            const State& st = states[game];
            if (st.terminated != 0 || st.truncated != 0) {
                act_ok = false;
            }
            if (act_ok) {
                const int act = clamp_int(static_cast<int>(st.current_player), 0, kPlayers - 1);
                ws.actor = act;
                ws.dealer = clamp_int(static_cast<int>(st.round.dealer), 0, kPlayers - 1);
                ws.last_player = static_cast<int>(st.round.last_player);
                ws.target = static_cast<int>(st.round.target);
                ws.kan_declared = st.round.kan_declared ? 1U : 0U;
                ws.round_idx = static_cast<int>(st.round.round);
                ws.rlim = static_cast<int>(st.round.round_limit);
                ws.actor_sw = static_cast<int>(st.round.seat_wind[act]) & 3;
                ws.actor_mc =
                    clamp_int(static_cast<int>(st.players.meld_counts[act]), 0, kMaxMelds);
                ws.actor_concealed = st.players.is_hand_concealed[act] ? 1U : 0U;
                ws.actor_riichi = st.players.riichi[act] ? 1U : 0U;
                ws.wall_rem = clamp_int(
                    static_cast<int>(st.round.next_deck_ix) -
                        static_cast<int>(st.round.last_deck_ix) + 1,
                    0,
                    70
                );
                ws.is_discard_node = (ws.target < 0 && ws.kan_declared == 0U) ? 1U : 0U;
                bool disc_m = (st.legal_action_mask[kActionTsumogiri] != 0U);
                for (int t = 0; t < kTileTypesWithRed && !disc_m; ++t) {
                    if (st.legal_action_mask[t] != 0U) {
                        disc_m = true;
                    }
                }
                ws.is_sh_discard_node = disc_m ? 1U : 0U;
                for (int p = 0; p < kPlayers; ++p) {
                    ws.sctx.scores_pts[p] = static_cast<std::int32_t>(st.round.score[p]) * 100;
                    ws.sctx.init_wind[p] = static_cast<std::uint8_t>(st.round.init_wind[p] & 3);
                }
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

    const int actor = ws.actor;
    if constexpr (kFromFast) {
        if (lane < kMaxMelds) {
            ws.cur_melds[lane] = batch.melds[fast::aosoa_idx(game, 16, actor * kMaxMelds + lane)];
        }
        const u32 hm = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandM0 + actor)];
        const u32 hp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandP0 + actor)];
        const u32 hs = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandS0 + actor)];
        const u32 hz = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + actor)];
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
        if (lane < kMaxMelds) {
            ws.cur_melds[lane] = st.players.melds[actor][lane];
        }
        for (int f = lane; f < kTileTypesWithRed; f += 32) {
            ws.base_h37[f] = st.players.hand_with_red[actor][f];
        }
    }
    __syncwarp();

    load_hero_seen_and_dora_warp<kFromFast>(
        batch,
        states,
        game,
        actor,
        ws.base_h37,
        ws.u.seen_u32,
        ws.live_or_unseen,
        ws.omote_dora,
        ws.unseen_total,
        ws.own_disc_mask_actor,
        ws.n_opp_threat,
        lane
    );

    if (shanten_opt == nullptr) {
        compute_shanten_v73_warp(
            cfg.tables,
            ws.base_h37,
            ws.live_or_unseen,
            ws.own_disc_mask_actor,
            ws.actor_mc,
            ws.is_sh_discard_node != 0U,
            ws.u.sh_tmp,
            ws.sh,
            lane
        );
    }
    const ShantenOutV71& sh_ref = (shanten_opt != nullptr) ? shanten_opt[game] : ws.sh;

    const int round_wind = (ws.round_idx / 4) & 3;
    const bool actor_conc = (ws.actor_concealed != 0U);
    const bool actor_rii = (ws.actor_riichi != 0U);
    const bool is_disc = (ws.is_discard_node != 0U);
    u16* const dst = views.out_tok_ext_bf16 +
        static_cast<std::size_t>(game) * static_cast<std::size_t>(kV73TokExtFloats);

    if (lane == 0) {
        const int next_draw_seat = (ws.target >= 0 && ws.last_player >= 0)
            ? ((ws.last_player + 1) & 3)
            : ((actor + 1) & 3);
        ws.hero_draws_left = (ws.wall_rem + 3 - ((actor - next_draw_seat) & 3)) / 4;
        ws.sctx.actor = actor;
        ws.sctx.dealer = ws.dealer;
        ws.sctx.round_num = ws.round_idx;
        ws.sctx.live_wall = ws.wall_rem;
        ws.sctx.unseen_total = ws.unseen_total;
        ws.sctx.cert_rules =
            agari_cert_rules_from_rule_config(cfg.rules, ws.rlim, kTargetScore * 100);

        const auto ms_h = v73_detail::summarize_melds_v73(
            ws.cur_melds,
            ws.actor_mc,
            round_wind,
            ws.actor_sw,
            ws.omote_dora,
            cfg.rules.use_red_fives
        );
        const int hd =
            v73_detail::count_hand_omote_dora(ws.base_h37, ws.omote_dora) + ms_h.meld_omote_dora;
        const int ha =
            v73_detail::count_hand_aka(ws.base_h37, cfg.rules.use_red_fives) + ms_h.meld_aka;
        ws.hero_dora = hd;
        ws.hero_aka = ha;

        YakuDist16V73 hero_yd = compute_yaku_dist16_v73(
            ws.base_h37,
            ws.cur_melds,
            ws.actor_mc,
            actor_conc,
            ws.live_or_unseen,
            round_wind,
            ws.actor_sw
        );
        if (cfg.tables.valid()) {
            const int bsh =
                is_disc ? static_cast<int>(sh_ref.min_d_sh) : static_cast<int>(sh_ref.full_sh);
            clamp_yaku_dist_to_shanten_v73(
                hero_yd,
                cfg.tables,
                ws.base_h37,
                ws.cur_melds,
                ws.actor_mc,
                bsh > 0 ? bsh : 0
            );
        }
        u16* const r34 = dst + 34 * kV73TokExtCols;
        r34[0] = f2bf(d6_norm(hero_yd.yakuhai));
        r34[1] = f2bf(d6_norm(hero_yd.tanyao));
        r34[2] = f2bf(d6_norm(hero_yd.pinfu));
        r34[3] = f2bf(d6_norm(hero_yd.iipeikou));
        r34[4] = f2bf(d6_norm(hero_yd.toitoi));
        r34[5] = f2bf(d6_norm(hero_yd.sanankou));
        r34[6] = f2bf(d6_norm(hero_yd.sanshoku));
        r34[7] = f2bf(d6_norm(hero_yd.ittsu));
        r34[8] = f2bf(d6_norm(hero_yd.chanta));
        r34[9] = f2bf(d6_norm(hero_yd.junchan));
        r34[10] = f2bf(d6_norm(hero_yd.honroutou));
        r34[11] = f2bf(d6_norm(hero_yd.honitsu));
        r34[12] = f2bf(d6_norm(hero_yd.chinitsu));
        r34[13] = f2bf(d6_norm(hero_yd.chiitoi));
        r34[14] = f2bf(d6_norm(hero_yd.shousangen));
        r34[15] = f2bf(d6_norm(hero_yd.kokushi_yakuman));

        u16* const r38 = dst + 38 * kV73TokExtCols;
        r38[4] = f2bf(clampf_v73(static_cast<float>(hd + ha) * 0.125F, 0.0F, 2.0F));
        r38[5] = f2bf(open_yaku_readiness_v73(hero_yd));
    }
    __syncwarp();

    if (!is_disc) {
        // 13-tile claim turn: single offered target tile delta=+1 into tok_ext[target_face, 7..14].
        if (lane == 0 && ws.target >= 0 && ws.target < kTileTypesWithRed) {
            const int tgt = ws.target;
            const int tf = to_tile_type(tgt);
            i8* const lh = ws.u.lane.h37[0];
            for (int t = 0; t < kTileTypesWithRed; ++t) {
                lh[t] = ws.base_h37[t];
            }
            if (stage2b_detail::h37_face_cnt(lh, tf) < 4) {
                lh[tgt] = static_cast<i8>(lh[tgt] + 1);
                YakuDist16V73 yd_t = compute_yaku_dist16_v73(
                    lh,
                    ws.cur_melds,
                    ws.actor_mc,
                    actor_conc,
                    ws.live_or_unseen,
                    round_wind,
                    ws.actor_sw
                );
                if (cfg.tables.valid()) {
                    clamp_yaku_dist_to_shanten_v73(
                        yd_t,
                        cfg.tables,
                        lh,
                        ws.cur_melds,
                        ws.actor_mc,
                        -1
                    );
                }
                const int d_hon =
                    min_i32_dev(static_cast<int>(yd_t.honitsu), static_cast<int>(yd_t.chinitsu));
                const int d_ss =
                    min_i32_dev(static_cast<int>(yd_t.sanshoku), static_cast<int>(yd_t.ittsu));
                const int d_ch = min_i32_dev(
                    static_cast<int>(yd_t.chanta),
                    min_i32_dev(static_cast<int>(yd_t.junchan), static_cast<int>(yd_t.honroutou))
                );
                const int d_pf =
                    min_i32_dev(static_cast<int>(yd_t.pinfu), static_cast<int>(yd_t.iipeikou));
                const int post_dora_t = ws.hero_dora + static_cast<int>(ws.omote_dora[tf]);
                const int post_aka_t =
                    ws.hero_aka + ((cfg.rules.use_red_fives && is_red_tile(tgt)) ? 1 : 0);
                const int est_h_t =
                    post_dora_t + post_aka_t + best_likely_yaku_han_v73(yd_t, actor_conc);
                u16* const rt = dst + tf * kV73TokExtCols;
                rt[7] = f2bf(d4_norm(static_cast<int>(yd_t.tanyao)));
                rt[8] = f2bf(d4_norm(d_hon));
                rt[9] = f2bf(d4_norm(static_cast<int>(yd_t.toitoi)));
                rt[10] = f2bf(d4_norm(d_ss));
                rt[11] = f2bf(d4_norm(d_ch));
                rt[12] = f2bf(actor_conc ? d4_norm(d_pf) : 0.0F);
                rt[13] = f2bf(open_yaku_readiness_v73(yd_t));
                rt[14] = f2bf(clampf_v73(static_cast<float>(est_h_t) * 0.125F, 0.0F, 1.5F));
            }
        }
        return;
    }

    // 14-tile discard turn: evaluate all held faces in parallel across 32 lanes.
    bool lane_has_ev = false;
    float lane_best_ev = -2.0F;
    float lane_min_ev = 2.0F;
    i8* const lh = ws.u.lane.h37[lane];
    for (int f = lane; f < kTileTypes; f += 32) {
        if (stage2b_detail::h37_face_cnt(ws.base_h37, f) <= 0) {
            continue;
        }
        const int rm_idx = (is_five_type(f) && ws.base_h37[f] <= 0) ? to_red(f) : f;
        if (ws.base_h37[rm_idx] <= 0) {
            continue;
        }
        for (int t = 0; t < kTileTypesWithRed; ++t) {
            lh[t] = ws.base_h37[t];
        }
        lh[rm_idx] = static_cast<i8>(lh[rm_idx] - 1);

        YakuDist16V73 yd = compute_yaku_dist16_v73(
            lh,
            ws.cur_melds,
            ws.actor_mc,
            actor_conc,
            ws.live_or_unseen,
            round_wind,
            ws.actor_sw
        );
        if (cfg.tables.valid()) {
            const int post_sh_f = static_cast<int>(sh_ref.d_min[f]);
            clamp_yaku_dist_to_shanten_v73(
                yd,
                cfg.tables,
                lh,
                ws.cur_melds,
                ws.actor_mc,
                post_sh_f > 0 ? post_sh_f : 0
            );
        }
        const int d_hon = min_i32_dev(static_cast<int>(yd.honitsu), static_cast<int>(yd.chinitsu));
        const int d_ss = min_i32_dev(static_cast<int>(yd.sanshoku), static_cast<int>(yd.ittsu));
        const int d_ch = min_i32_dev(
            static_cast<int>(yd.chanta),
            min_i32_dev(static_cast<int>(yd.junchan), static_cast<int>(yd.honroutou))
        );
        const int d_pf = min_i32_dev(static_cast<int>(yd.pinfu), static_cast<int>(yd.iipeikou));
        const int post_dora_f = max_i32_dev(0, ws.hero_dora - static_cast<int>(ws.omote_dora[f]));
        const int post_aka_f = max_i32_dev(
            0,
            ws.hero_aka - ((cfg.rules.use_red_fives && is_red_tile(rm_idx)) ? 1 : 0)
        );
        const int est_h_f = post_dora_f + post_aka_f + best_likely_yaku_han_v73(yd, actor_conc);

        u16* const rf = dst + f * kV73TokExtCols;
        rf[7] = f2bf(d4_norm(static_cast<int>(yd.tanyao)));
        rf[8] = f2bf(d4_norm(d_hon));
        rf[9] = f2bf(d4_norm(static_cast<int>(yd.toitoi)));
        rf[10] = f2bf(d4_norm(d_ss));
        rf[11] = f2bf(d4_norm(d_ch));
        rf[12] = f2bf(actor_conc ? d4_norm(d_pf) : 0.0F);
        rf[13] = f2bf(open_yaku_readiness_v73(yd));
        rf[14] = f2bf(clampf_v73(static_cast<float>(est_h_f) * 0.125F, 0.0F, 1.5F));

        if (actor_conc && !actor_rii && cfg.tables.valid() &&
            ((sh_ref.riichi_tenpai_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
            const u64 wm = v72_detail::v72_wait_mask_13(cfg.tables, lh, ws.actor_mc);
            const bool fur_d =
                (((sh_ref.disc_tenpai_furiten_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL);
            const DamaRiichiEvV73Out ev = compute_v73_dama_riichi_ev(
                cfg.tables,
                lh,
                ws.cur_melds,
                ws.actor_mc,
                true,
                wm,
                ws.live_or_unseen,
                round_wind,
                ws.actor_sw,
                ws.omote_dora,
                cfg.rules.use_red_fives,
                cfg.rules.enable_single_double_yakuman,
                ws.sctx,
                ws.hero_draws_left,
                fur_d,
                ws.n_opp_threat
            );
            rf[0] = f2bf(ev.delta_ev_rii_minus_dama);
            rf[1] = f2bf(ev.p_win_d);
            rf[2] = f2bf(ev.p_win_r);
            if (!lane_has_ev || ev.delta_ev_rii_minus_dama > lane_best_ev) {
                lane_best_ev = ev.delta_ev_rii_minus_dama;
            }
            if (!lane_has_ev || ev.delta_ev_rii_minus_dama < lane_min_ev) {
                lane_min_ev = ev.delta_ev_rii_minus_dama;
            }
            lane_has_ev = true;
        }
    }

    const u32 any_ev_mask = __ballot_sync(kFullWarpMask, lane_has_ev);
    if (any_ev_mask != 0U) {
        float b_ev = lane_has_ev ? lane_best_ev : -2.0F;
        float m_ev = lane_has_ev ? lane_min_ev : 2.0F;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            b_ev = fmaxf(b_ev, __shfl_xor_sync(kFullWarpMask, b_ev, off));
            m_ev = fminf(m_ev, __shfl_xor_sync(kFullWarpMask, m_ev, off));
        }
        if (lane == 0) {
            u16* const r38 = dst + 38 * kV73TokExtCols;
            r38[0] = f2bf(b_ev);
            r38[1] = f2bf((m_ev < -0.02F) ? 1.0F : 0.0F);
        }
    }
}

}  // namespace

void launch_v73_tok_ext_priv_impl(
    bool from_fast,
    const fast::DeviceBatch& batch,
    const State* states,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    const ShantenOutV71* shanten_opt,
    unsigned int blocks,
    cudaStream_t stream
) {
    if (from_fast) {
        v73_tok_ext_priv_kernel<true>
            <<<blocks, kV73HeavyThreads, 0, stream>>>(batch, nullptr, cfg, views, shanten_opt);
    } else {
        v73_tok_ext_priv_kernel<false><<<blocks, kV73HeavyThreads, 0, stream>>>(
            fast::DeviceBatch{},
            states,
            cfg,
            views,
            shanten_opt
        );
    }
}

}  // namespace mahcu::cuda_detail
