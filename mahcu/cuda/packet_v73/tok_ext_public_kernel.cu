// Zero-spill warp-cooperative v7.3 public token-extension kernel.
#include "common_detail.cuh"
#include "launch_detail.hpp"
#include "public_scratch_detail.cuh"
#include "public_tok_ext_detail.cuh"

namespace mahcu::cuda_detail {
namespace {

template <bool kFromFast>
__global__ void __launch_bounds__(kV73LightThreads, 4) v73_tok_ext_public_kernel(
    fast::DeviceBatch batch,
    const State* MAHCU_RESTRICT states,
    PacketV73Config cfg,
    PacketV73Views views,
    const i32* MAHCU_RESTRICT event_lens_opt
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int game = static_cast<int>(blockIdx.x) * kV73LightWarps + warp_in_blk;
    if (game >= cfg.games || views.out_tok_ext_bf16 == nullptr) {
        return;
    }

    __shared__ alignas(
        16
    ) unsigned char raw_smem[static_cast<std::size_t>(kV73LightWarps) * sizeof(V73PubWarpScratch)];
    auto& ws = *reinterpret_cast<V73PubWarpScratch*>(
        raw_smem + static_cast<std::size_t>(warp_in_blk) * sizeof(V73PubWarpScratch)
    );

    u16* const dst = views.out_tok_ext_bf16 +
        static_cast<std::size_t>(game) * static_cast<std::size_t>(kV73TokExtFloats);
    init_v73_public_scratch(dst, views, game, lane, ws);
    __syncwarp();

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
            ws.round = static_cast<int>(cm.round);
            ws.rlim = static_cast<int>(cm.round_limit);
            ws.active = (((rp >> 28U) & 3U) == 0U) ? 1U : 0U;
            ws.kyotaku = static_cast<int>(cm.kyotaku);
            ws.honba = cm.honba;
            ws.n_dora = clamp_int(1 + static_cast<int>((rp >> 24U) & 7U), 1, kMaxDoraIndicators);
            ws.rstep = clamp_int(static_cast<int>((rp >> 16U) & 0xFFU), 0, kActionHistoryLength);
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                ws.dora[d] = cm.dora_indicators[d];
            }
            for (int p = 0; p < kPlayers; ++p) {
                const u32 hz = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + p)];
                ws.score[p] = cm.score[p];
                ws.init_wind[p] = cm.init_wind[p];
                ws.seat_wind[p] = cm.seat_wind[p];
                ws.dc[p] = static_cast<u8>((dm >> static_cast<u32>(p * 5)) & 31U);
                ws.mc[p] = static_cast<u8>((hz >> 24U) & 7U);
                ws.riichi[p] = static_cast<u8>((f0 >> static_cast<u32>(p)) & 1U);
            }
        }
        __syncwarp();
        if (ws.public_view == 0U) {
            const int act_p = ws.actor;
            const u32 hm = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandM0 + act_p)];
            const u32 hp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandP0 + act_p)];
            const u32 hs = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandS0 + act_p)];
            const u32 hz = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + act_p)];
            for (int f = lane; f < kTileTypes; f += 32) {
                const u32 word = (f < 9) ? hm : ((f < 18) ? hp : ((f < 27) ? hs : hz));
                const int sh_b = (f < 27) ? ((f % 9) * 3) : ((f - 27) * 3);
                ws.hero_hand[f] = static_cast<u8>((word >> static_cast<u32>(sh_b)) & 7U);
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
            ws.actor = clamp_int(static_cast<int>(st.current_player), 0, kPlayers - 1);
            ws.dealer = clamp_int(static_cast<int>(st.round.dealer), 0, kPlayers - 1);
            ws.last_player = static_cast<int>(st.round.last_player);
            ws.target = static_cast<int>(st.round.target);
            ws.kan_declared = st.round.kan_declared ? 1U : 0U;
            ws.round = static_cast<int>(st.round.round);
            ws.rlim = static_cast<int>(st.round.round_limit);
            ws.active = (st.terminated == 0 && st.truncated == 0) ? 1U : 0U;
            ws.kyotaku = static_cast<int>(st.round.kyotaku);
            ws.honba = st.round.honba;
            ws.n_dora =
                clamp_int(1 + static_cast<int>(st.round.n_kan_doras), 1, kMaxDoraIndicators);
            ws.rstep = clamp_int(static_cast<int>(st.round.round_step), 0, kActionHistoryLength);
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                ws.dora[d] = st.round.dora_indicators[d];
            }
            for (int p = 0; p < kPlayers; ++p) {
                ws.score[p] = st.round.score[p];
                ws.init_wind[p] = st.round.init_wind[p];
                ws.seat_wind[p] = st.round.seat_wind[p];
                ws.dc[p] = static_cast<u8>(st.players.discard_counts[p]);
                ws.mc[p] = static_cast<u8>(st.players.meld_counts[p]);
                ws.riichi[p] = st.players.riichi[p] ? 1U : 0U;
            }
        }
        __syncwarp();
        if (ws.public_view == 0U) {
            const int act_p = ws.actor;
            for (int f = lane; f < kTileTypes; f += 32) {
                ws.hero_hand[f] =
                    static_cast<u8>(clamp_int(static_cast<int>(st.players.hand[act_p][f]), 0, 4));
            }
        }
    }
    __syncwarp();

    // Lane 0: dora indicators + backward action_history scan + forward post-call tedashi & ev_len.
    if (lane == 0) {
        v73_public_history_lane0<kFromFast>(batch, states, cfg, game, event_lens_opt, ws);
    }
    __syncwarp();

    // Lanes 0..3: per-player rivers & melds in parallel.
    if (lane < kPlayers) {
        const int p = lane;
        const int mcp = static_cast<int>(ws.mc[p]);
        int omc = 0;
        for (int m = 0; m < mcp && m < kMaxMelds; ++m) {
            const u16 mw = ws.melds[p][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            if (!meld_is_closed_kan(mw)) {
                ++omc;
            }
            const int tf = meld_target_type(mw);
            if (meld_is_chi(mw)) {
                const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                atomicAdd(&ws.seen_u32[lo], 1U);
                atomicAdd(&ws.seen_u32[lo + 1], 1U);
                atomicAdd(&ws.seen_u32[lo + 2], 1U);
            } else if (tf >= 0 && tf < kTileTypes) {
                atomicAdd(&ws.seen_u32[tf], meld_is_kan(mw) ? 4U : 3U);
            }
            if (cfg.rules.use_red_fives && meld_contains_red(mw) && tf >= 0 && tf < 27) {
                atomicOr(&ws.pub_red_mask, 1U << static_cast<u32>(tf / 9));
            }
        }
        ws.open_mc[p] = static_cast<u8>(omc);
        if (omc == 0) {
            ws.pc_tsumo_streak[p] = 0U;
        }
        const int dcp = static_cast<int>(ws.dc[p]);
        const int fpr = static_cast<int>(ws.first_pr_slot[p]);
        u64 own_m = 0ULL;
        int sc0 = 0;
        int sc1 = 0;
        int sc2 = 0;
        int sc3 = 0;
        int pr_push = 0;
        for (int s = 0; s < dcp && s < kMaxRiverTiles; ++s) {
            const u16 rv = ws.river[p][s];
            const int tile = river_tile(rv);
            if (tile < 0) {
                continue;
            }
            const int f = to_tile_type(tile);
            if (rv != kEmptyRiver && !river_is_called_away(rv) && tile < kTileTypesWithRed) {
                atomicAdd(&ws.seen_u32[f], 1U);
                if (cfg.rules.use_red_fives && is_red_tile(tile) && f < 27) {
                    atomicOr(&ws.pub_red_mask, 1U << static_cast<u32>(f / 9));
                }
            }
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
            if (river_is_riichi(rv)) {
                ws.riichi_disc_slot[p] = static_cast<i8>(s);
            }
            if (s >= fpr && !river_is_tsumogiri(rv)) {
                ++pr_push;
            }
        }
        ws.own_disc_mask[p] = own_m;
        ws.suit_disc_cnt[p][0] = static_cast<u8>(sc0);
        ws.suit_disc_cnt[p][1] = static_cast<u8>(sc1);
        ws.suit_disc_cnt[p][2] = static_cast<u8>(sc2);
        ws.suit_disc_cnt[p][3] = static_cast<u8>(sc3);
        ws.seat_pr_push[p] = static_cast<u8>(pr_push);
    }
    __syncwarp();

    // Finalize seen[0..33] and hero_held_mask across all 32 lanes.
    u32 held_lo = 0U;
    u32 held_hi = 0U;
    for (int pass = 0; pass < 2; ++pass) {
        const int f = pass * 32 + lane;
        bool is_held = false;
        if (f < kTileTypes) {
            const int hc = (ws.public_view == 0U) ? static_cast<int>(ws.hero_hand[f]) : 0;
            const int sv = clamp_int(static_cast<int>(ws.seen_u32[f]) + hc, 0, 4);
            ws.seen[f] = static_cast<u8>(sv);
            is_held = (ws.public_view == 0U && ws.active != 0U && hc > 0);
        }
        const u32 hb = __ballot_sync(kFullWarpMask, is_held);
        if (pass == 0) {
            held_lo = hb;
        } else {
            held_hi = hb & 3U;
        }
    }
    if (lane == 0) {
        ws.hero_held_mask = static_cast<u64>(held_lo) | (static_cast<u64>(held_hi) << 32U);
    }
    __syncwarp();

    // Lanes 0..2: opponent seat tok_ext rows 35..37 (cols 0..15) + Trap #4 target suit bitmask.
    const int actor = ws.actor;
    const int round_wind = (ws.round / 4) & 3;
    if (lane < 3) {
        const int o = lane;
        const int op = (actor + 1 + o) & 3;
        const u64 gm_o = ws.own_disc_mask[op] |
            ((ws.riichi[op] != 0U) ? ws.post_riichi_disc[op] : 0ULL) | ws.passed_mask[o];
        ws.genbutsu_full[o] = gm_o;
        const auto sl = v72_detail::compute_score_ladder(
            ws.score,
            ws.init_wind,
            ws.dealer,
            ws.kyotaku,
            static_cast<int>(ws.honba),
            actor,
            op
        );
        ws.sl_opp[o] = sl;

        const int mc_op = clamp_int(static_cast<int>(ws.mc[op]), 0, kMaxMelds);
        const int p_sw = static_cast<int>(ws.seat_wind[op]) & 3;
        const auto ms_op = v73_detail::summarize_melds_v73(
            ws.melds[op],
            mc_op,
            round_wind,
            p_sw,
            ws.omote_dora,
            cfg.rules.use_red_fives
        );
        const int omc = static_cast<int>(ws.open_mc[op]);
        const bool is_rii = (ws.riichi[op] != 0U);
        const bool is_1m = (!is_rii && omc == 1);
        if (is_rii || omc >= 1) {
            atomicOr(&ws.active_opp_danger_mask, 1U << static_cast<u32>(o));
        }
        const int n_suits = __popc(ms_op.suit_mask & 7U);
        ws.opp_n_suits[o] = static_cast<u8>(n_suits);
        ws.opp_has_honor_meld[o] = ms_op.has_honor ? 1U : 0U;

        const int dcp = static_cast<int>(ws.dc[op]);
        const int sd0 = static_cast<int>(ws.suit_disc_cnt[op][0]);
        const int sd1 = static_cast<int>(ws.suit_disc_cnt[op][1]);
        const int sd2 = static_cast<int>(ws.suit_disc_cnt[op][2]);
        const int suited_discs = sd0 + sd1 + sd2;
        float other_suit_ratio = 0.0F;
        u8 tmask = 0U;
        if (n_suits == 1) {
            tmask = static_cast<u8>(ms_op.suit_mask & 7U);
            const int ts_cnt =
                ((ms_op.suit_mask & 1U) != 0U) ? sd0 : (((ms_op.suit_mask & 2U) != 0U) ? sd1 : sd2);
            if (dcp > 0) {
                other_suit_ratio =
                    __fdiv_rn(static_cast<float>(suited_discs - ts_cnt), static_cast<float>(dcp));
            }
        } else if (n_suits == 0) {
            // Option S3-C Trap #4: mark ALL suits tied for minimum discard count symmetrically.
            const int min_sd = min_i32_dev(sd0, min_i32_dev(sd1, sd2));
            tmask = static_cast<u8>(
                ((sd0 == min_sd) ? 1U : 0U) | ((sd1 == min_sd) ? 2U : 0U) |
                ((sd2 == min_sd) ? 4U : 0U)
            );
            if (dcp > 0) {
                other_suit_ratio =
                    __fdiv_rn(static_cast<float>(suited_discs - min_sd), static_cast<float>(dcp));
            }
        }
        ws.opp_target_suit_mask[o] = tmask;
        const bool flush_s = (omc >= 1 && n_suits <= 1 && (omc >= 2 || other_suit_ratio >= 0.65F));
        ws.opp_flush_sig[o] = flush_s ? 1U : 0U;
        const bool tanyao_s = (omc >= 1 && !ms_op.any_outside && ms_op.yakuhai_han == 0);
        const bool yakuhai_s = (omc >= 1 && ms_op.yakuhai_han >= 1);

        int min_open_han = 0;
        if (omc >= 1) {
            const int y_floor = (flush_s && !ms_op.has_honor && n_suits == 1)
                ? 5
                : (flush_s ? 2 : ((ms_op.yakuhai_han == 0) ? 1 : 0));
            min_open_han = ms_op.meld_omote_dora + ms_op.meld_aka + ms_op.yakuhai_han + y_floor;
        } else if (is_rii) {
            min_open_han = 1 + ms_op.meld_omote_dora + ms_op.meld_aka;
        }
        const float opp_speed = is_rii
            ? 1.0F
            : ((omc >= 1)
                   ? clampf_v73(
                         0.22F * static_cast<float>(omc) + 0.03F * static_cast<float>(dcp) +
                             (ws.pc_tsumo_streak[op] >= 2U ? 0.10F : 0.0F),
                         0.0F,
                         0.95F
                     )
                   : clampf_v73(0.035F * static_cast<float>(max_i32_dev(0, dcp - 4)), 0.0F, 0.65F));

        float gh_norm = 0.0F;
        float sh_norm = 0.0F;
        if (ws.hero_held_mask != 0ULL) {
            int gh_cnt = 0;
            int sh_cnt = 0;
            u64 hm = ws.hero_held_mask;
            while (hm != 0ULL) {
                const int hf = __ffsll(static_cast<long long>(hm)) - 1;
                hm &= hm - 1ULL;
                const int hc = static_cast<int>(ws.hero_hand[hf]);
                const u64 fbit = 1ULL << static_cast<u32>(hf);
                if ((gm_o & fbit) != 0ULL) {
                    gh_cnt += hc;
                    sh_cnt += hc;
                } else if (
                    v73_detail::tile_danger_1opp(hf, gm_o, static_cast<int>(ws.seen[hf])) <= 0.25F
                ) {
                    sh_cnt += hc;
                }
            }
            gh_norm = clamp01(__fdiv_rn(static_cast<float>(gh_cnt), 14.0F));
            sh_norm = clamp01(__fdiv_rn(static_cast<float>(sh_cnt), 14.0F));
        }

        const int rslot = static_cast<int>(ws.riichi_disc_slot[op]);
        u16* const r = dst + (35 + o) * kV73TokExtCols;
        r[0] = f2bf(is_1m ? 1.0F : 0.0F);
        r[1] = f2bf((is_rii || omc >= 1) ? 1.0F : 0.0F);
        r[2] = f2bf(clampf_v73(
            static_cast<float>(ms_op.meld_omote_dora + ms_op.meld_aka) * 0.125F,
            0.0F,
            1.5F
        ));
        r[3] = f2bf(clampf_v73(static_cast<float>(min_open_han) * 0.125F, 0.0F, 1.5F));
        r[4] = f2bf(opp_speed);
        r[5] = f2bf(gh_norm);
        r[6] = f2bf(sh_norm);
        r[7] = f2bf(flush_s ? 1.0F : 0.0F);
        r[8] = f2bf(tanyao_s ? 1.0F : 0.0F);
        r[9] = f2bf(yakuhai_s ? 1.0F : 0.0F);
        r[10] = f2bf((is_rii && rslot >= 0 && rslot < 6) ? 1.0F : 0.0F);
        r[11] = f2bf((is_rii && rslot >= 12) ? 1.0F : 0.0F);
        r[12] = f2bf(
            (op == ws.dealer && (is_rii || omc >= 1 || ws.seat_pr_push[op] >= 1U)) ? 1.0F : 0.0F
        );
        r[13] = f2bf((sl.passed_by_ron >= 7 || sl.passed_by_tsumo >= 7) ? 1.0F : 0.0F);
        r[14] = f2bf((sl.passed_by_ron >= 8 || sl.passed_by_tsumo >= 8) ? 1.0F : 0.0F);
        r[15] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.seat_pc_ted[op]), 6.0F)));
    }
    __syncwarp();

    // Tile rows 0..33 public 1-meld + Riichi danger columns (cols 3..6) across all 32 lanes.
    const u32 active_mask = ws.active_opp_danger_mask;
    if (active_mask != 0U) {
        const u64 dm = ws.dora_mask;
        const u32 prm = ws.pub_red_mask;
        for (int f = lane; f < kTileTypes; f += 32) {
            const u64 fbit = 1ULL << static_cast<u32>(f);
            const u32 suit_bit = (f < 27) ? (1U << static_cast<u32>(f / 9)) : 0U;
            const int sf = static_cast<int>(ws.seen[f]);
            float max_d1 = 0.0F;
            float sum_d1 = 0.0F;
            float flush_d1 = 0.0F;
            u32 om = active_mask;
            while (om != 0U) {
                const int o = __ffs(static_cast<int>(om)) - 1;
                om &= om - 1U;
                const int op = (actor + 1 + o) & 3;
                const float d_o = v73_detail::tile_danger_1opp(f, ws.genbutsu_full[o], sf);
                if (d_o > max_d1) {
                    max_d1 = d_o;
                }
                sum_d1 += d_o;
                if (ws.open_mc[op] >= 1U && ws.opp_flush_sig[o] != 0U && d_o > 0.0F) {
                    const u32 tmask = static_cast<u32>(ws.opp_target_suit_mask[o]);
                    if (ws.opp_n_suits[o] == 1U) {
                        if ((f < 27 && ((tmask & suit_bit) != 0U)) ||
                            (f >= 27 && ws.opp_has_honor_meld[o] != 0U)) {
                            if (d_o > flush_d1) {
                                flush_d1 = d_o;
                            }
                        }
                    } else if (ws.opp_n_suits[o] == 0U && ws.opp_has_honor_meld[o] != 0U) {
                        if (f >= 27 || (f < 27 && ((tmask & suit_bit) != 0U))) {
                            const float fd = 0.75F * d_o;
                            if (fd > flush_d1) {
                                flush_d1 = fd;
                            }
                        }
                    }
                }
            }
            if (max_d1 <= 0.0F) {
                continue;
            }
            float dora_prox = 0.0F;
            if ((dm & fbit) != 0ULL) {
                dora_prox = 1.0F;
            } else if (f < 27) {
                const int rank_f = f % 9;
                const bool lo = (rank_f > 0) && ((dm & (1ULL << static_cast<u32>(f - 1))) != 0ULL);
                const bool hi = (rank_f < 8) && ((dm & (1ULL << static_cast<u32>(f + 1))) != 0ULL);
                if (lo || hi) {
                    dora_prox = 0.5F;
                }
            }
            if (cfg.rules.use_red_fives && is_five_type(f) &&
                ((prm >> static_cast<u32>(f / 9)) & 1U) == 0U && dora_prox < 0.5F) {
                dora_prox = 0.5F;
            }
            u16* const r = dst + f * kV73TokExtCols;
            r[3] = f2bf(max_d1);
            r[4] = f2bf(clamp01(__fdiv_rn(sum_d1, 3.0F)));
            r[5] = f2bf(flush_d1);
            r[6] = f2bf(clamp01(max_d1 * dora_prox));
        }
    }

    // Match row 38 public summary & reversal grades (cols 2, 3, 9..15) on lane 0.
    if (lane == 0) {
        int n_1m_or_r = 0;
        bool any_1m = false;
#pragma unroll
        for (int o = 0; o < 3; ++o) {
            const int op = (actor + 1 + o) & 3;
            const bool is_r = (ws.riichi[op] != 0U);
            const int omc = static_cast<int>(ws.open_mc[op]);
            if (is_r || omc >= 1) {
                ++n_1m_or_r;
            }
            if (!is_r && omc == 1) {
                any_1m = true;
            }
        }
        int seat_r0 = 0;
        int seat_r1 = 0;
        int seat_r2 = 0;
        int seat_r3 = 0;
        int hero_rank = 0;
#pragma unroll
        for (int p = 0; p < kPlayers; ++p) {
            const int rk = v72_detail::seat_rank_exact(ws.score, ws.init_wind, p);
            if (rk == 0) {
                seat_r0 = p;
            } else if (rk == 1) {
                seat_r1 = p;
            } else if (rk == 2) {
                seat_r2 = p;
            } else {
                seat_r3 = p;
            }
            if (p == actor) {
                hero_rank = rk;
            }
        }
        auto min_pass_grade = [&](int tgt_seat) noexcept -> int {
            const int o = (tgt_seat - actor + 3) & 3;
            const auto& sl = ws.sl_opp[o];
            return min_i32_dev(sl.by_other_ron, sl.by_tsumo);
        };
        const int ahead_seat = (hero_rank == 1) ? seat_r0 : ((hero_rank == 2) ? seat_r1 : seat_r2);
        const int g_ahead = (hero_rank > 0) ? min_pass_grade(ahead_seat) : 0;
        const int g_first = (hero_rank > 0) ? min_pass_grade(seat_r0) : 0;
        const int g_escape4 = (hero_rank == 3) ? min_pass_grade(seat_r2) : 0;
        const int actor_pts = static_cast<int>(ws.score[actor]) * 100;
        const int s4_pts = static_cast<int>(ws.score[seat_r3]) * 100;

        u16* const r38 = dst + 38 * kV73TokExtCols;
        r38[2] = f2bf(clamp01(__fdiv_rn(static_cast<float>(n_1m_or_r), 3.0F)));
        r38[3] = f2bf(any_1m ? 1.0F : 0.0F);
        r38[9] = f2bf(clamp01(__fdiv_rn(static_cast<float>(g_ahead), 13.0F)));
        r38[10] = f2bf(clamp01(__fdiv_rn(static_cast<float>(g_first), 13.0F)));
        r38[11] = f2bf(clamp01(__fdiv_rn(static_cast<float>(g_escape4), 13.0F)));
        r38[12] = f2bf(
            (hero_rank < 3) ? clampf_v73(
                                  __fdiv_rn(static_cast<float>(actor_pts - s4_pts), 16000.0F),
                                  0.0F,
                                  3.0F
                              )
                            : 0.0F
        );
        r38[13] = f2bf((ws.round >= ws.rlim && hero_rank == 0) ? 1.0F : 0.0F);
        r38[14] = f2bf(
            (ws.round >= ws.rlim && hero_rank < 3 && (actor_pts - s4_pts) <= 12000) ? 1.0F : 0.0F
        );
        r38[15] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.ev_len_v73), 96.0F)));
    }
}

}  // namespace

void launch_v73_tok_ext_public_impl(
    bool from_fast,
    const fast::DeviceBatch& batch,
    const State* states,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    const i32* event_lens_opt,
    unsigned int blocks,
    cudaStream_t stream
) {
    if (from_fast) {
        v73_tok_ext_public_kernel<true>
            <<<blocks, kV73LightThreads, 0, stream>>>(batch, nullptr, cfg, views, event_lens_opt);
    } else {
        v73_tok_ext_public_kernel<false><<<blocks, kV73LightThreads, 0, stream>>>(
            fast::DeviceBatch{},
            states,
            cfg,
            views,
            event_lens_opt
        );
    }
}

}  // namespace mahcu::cuda_detail
