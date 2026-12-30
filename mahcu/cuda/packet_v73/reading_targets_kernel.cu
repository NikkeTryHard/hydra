// Warp-cooperative v7.3 dense ReadingTarget auxiliary-target kernel.
#include "common_detail.cuh"
#include "launch_detail.hpp"
#include "reading_scratch_detail.cuh"

namespace mahcu::cuda_detail {
namespace {

// Kernel 5: Dense ReadingTarget ground truth extractor ([B, 3, 8] opp-seat + [B, 34, 3] tile).
// Exact channel match to `hydra3_tpu/hydra3_tpu/rl_loss.py:1147-1208` and `mahcu_tpu_wire.hpp`:
//   - opp[o, 0]     = tenpai (0/1)
//   - opp[o, 1..4]  = 4-class one-hot of clamp(opp_shanten, 0, 3)
//   - opp[o, 5]     = dama_tenpai (tenpai && !riichi && concealed)
//   - opp[o, 6]     = clamp01((opp_dora + opp_red) / 8.0)
//   - opp[o, 7]     = !furiten ? clamp01(opp_wait_live / 32.0) : 0.0
//   - tile[f, 0]    = any_nf ? clamp01(max_dora_wait / 8.0) : 0.0
//   - tile[f, 1]    = any_riichi_wait (0/1)
//   - tile[f, 2]    = any_dama_wait (0/1)
template <bool kFromFast>
__global__ void __launch_bounds__(kV73LightThreads, 4) v73_reading_targets_kernel(
    fast::DeviceBatch batch,
    const State* MAHCU_RESTRICT states,
    PacketV73Config cfg,
    PacketV73Views views,
    bool fact_a
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int game = static_cast<int>(blockIdx.x) * kV73LightWarps + warp_in_blk;
    if (game >= cfg.games ||
        (views.out_reading_opp_f32 == nullptr && views.out_reading_tile_f32 == nullptr)) {
        return;
    }

    __shared__ alignas(16) unsigned char
        raw_smem[static_cast<std::size_t>(kV73LightWarps) * sizeof(V73ReadingWarpScratch)];
    auto& ws = *reinterpret_cast<V73ReadingWarpScratch*>(
        raw_smem + static_cast<std::size_t>(warp_in_blk) * sizeof(V73ReadingWarpScratch)
    );

    for (int f = lane; f < kTileTypes; f += 32) {
        ws.wall_bag[f] = 0U;
        ws.unseen_bag[f] = 0U;
        ws.dora_mult[f] = 0U;
    }
    __syncwarp();

    if constexpr (kFromFast) {
        (void)states;
        if (lane < kPlayers * kMaxMelds) {
            ws.melds[lane >> 2][lane & 3] = batch.melds[fast::aosoa_idx(game, 16, lane)];
        }
        if (lane < kPlayers) {
            const int p = lane;
            const u32 hm = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandM0 + p)];
            const u32 hp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandP0 + p)];
            const u32 hs = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandS0 + p)];
            const u32 hz = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + p)];
            for (int r = 0; r < 9; ++r) {
                ws.hand[p][r] = static_cast<u8>((hm >> static_cast<u32>(r * 3)) & 7U);
                ws.hand[p][9 + r] = static_cast<u8>((hp >> static_cast<u32>(r * 3)) & 7U);
                ws.hand[p][18 + r] = static_cast<u8>((hs >> static_cast<u32>(r * 3)) & 7U);
            }
            for (int h = 0; h < 7; ++h) {
                ws.hand[p][27 + h] = static_cast<u8>((hz >> static_cast<u32>(h * 3)) & 7U);
            }
            ws.hand_red_mask[p] = static_cast<u8>((hz >> 21U) & 7U);
            ws.mc[p] = static_cast<u8>((hz >> 24U) & 7U);
            u64 cw = fast::fast_can_win_mask(cfg.tables, hm, hp, hs, hz);
            if (ws.mc[p] == 0U) {
                cw |= v72_detail::v72_kokushi_wait_mask(hm, hp, hs, hz);
            }
            ws.cw[p] = cw;
        }
        if (lane == 0) {
            const u32 f0 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags0)];
            const u32 f1 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags1)];
            const u32 rp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kRoundPack)];
            ws.actor = static_cast<int>((f1 >> 8U) & 3U);
            for (int p = 0; p < kPlayers; ++p) {
                ws.furiten[p] =
                    (((f0 >> static_cast<u32>(16 + p)) | (f0 >> static_cast<u32>(20 + p))) & 1U)
                    ? 1U
                    : 0U;
                ws.riichi[p] = static_cast<u8>((f0 >> static_cast<u32>(p)) & 1U);
                ws.concealed[p] = static_cast<u8>((f0 >> static_cast<u32>(24 + p)) & 1U);
            }
            const int nd = static_cast<int>(static_cast<i8>(rp & 0xFFU));
            const int ld = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
            const int n_kan_doras = static_cast<int>((rp >> 24U) & 7U);
            const int n_dora = revealed_omote_dora_count(n_kan_doras, cfg.rules.enable_kan_dora);
            int total_kans = 0;
            for (int p = 0; p < kPlayers; ++p) {
                const u32 hz_p =
                    batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + p)];
                total_kans += static_cast<int>((hz_p >> 27U) & 7U);
            }
            if (total_kans > kMaxKansPerRound) {
                total_kans = kMaxKansPerRound;
            }
            const int wall_rem = clamp_int(nd - ld + 1, 0, 70);
            const u8* const dk = batch.deck + fast::deck_idx(game, 0);
            const int raw_hi = (dk[kDeckPerSeatFlagOff] != 0U) ? kFirstDrawIndex : nd;
            const int hi_ix = (raw_hi < kPhysicalTiles) ? raw_hi : (kPhysicalTiles - 1);
            int live_left = wall_rem;
            for (int ix = hi_ix; ix >= 0; --ix) {
                if (!deck_slot_is_unseen(
                        ix,
                        hi_ix,
                        n_kan_doras,
                        total_kans,
                        cfg.rules.enable_kan_dora
                    )) {
                    continue;
                }
                const int tile = static_cast<int>(dk[ix]);
                if (tile >= 0 && tile < kTileTypesWithRed) {
                    const int tf = to_tile_type(tile);
                    ws.unseen_bag[tf] = static_cast<u8>(ws.unseen_bag[tf] + 1U);
                    if (ix >= ld && live_left > 0) {
                        ws.wall_bag[tf] = static_cast<u8>(ws.wall_bag[tf] + 1U);
                        --live_left;
                    }
                }
            }
            const fast::ColdMeta& cm = batch.cold[game];
            for (int d = 0; d < n_dora; ++d) {
                const int di = static_cast<int>(cm.dora_indicators[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    const int df = v72_detail::dora_next_face(to_tile_type(di));
                    ws.dora_mult[df] = static_cast<u8>(ws.dora_mult[df] + 1U);
                }
            }
        }
    } else {
        (void)batch;
        const State& st = states[game];
        if (lane < kPlayers * kMaxMelds) {
            ws.melds[lane >> 2][lane & 3] = st.players.melds[lane >> 2][lane & 3];
        }
        if (lane < kPlayers) {
            const int p = lane;
            u32 hm = 0U;
            u32 hp = 0U;
            u32 hs = 0U;
            u32 hz = 0U;
            u32 sm = 0U;
            u32 sp = 0U;
            u32 ss = 0U;
            for (int r = 0; r < 9; ++r) {
                const u32 cm_v = static_cast<u32>(st.players.hand[p][r]);
                const u32 cp_v = static_cast<u32>(st.players.hand[p][9 + r]);
                const u32 cs_v = static_cast<u32>(st.players.hand[p][18 + r]);
                ws.hand[p][r] = static_cast<u8>(cm_v);
                ws.hand[p][9 + r] = static_cast<u8>(cp_v);
                ws.hand[p][18 + r] = static_cast<u8>(cs_v);
                hm |= cm_v << static_cast<u32>(r * 3);
                hp |= cp_v << static_cast<u32>(r * 3);
                hs |= cs_v << static_cast<u32>(r * 3);
                sm += cm_v;
                sp += cp_v;
                ss += cs_v;
            }
            for (int h = 0; h < 7; ++h) {
                const u32 cz_v = static_cast<u32>(st.players.hand[p][27 + h]);
                ws.hand[p][27 + h] = static_cast<u8>(cz_v);
                hz |= cz_v << static_cast<u32>(h * 3);
            }
            ws.hand_red_mask[p] = static_cast<u8>(
                ((st.players.hand_with_red[p][34] > 0) ? 1U : 0U) |
                ((st.players.hand_with_red[p][35] > 0) ? 2U : 0U) |
                ((st.players.hand_with_red[p][36] > 0) ? 4U : 0U)
            );
            ws.mc[p] = static_cast<u8>(st.players.meld_counts[p]);
            ws.furiten[p] = is_furiten(st.players, p) ? 1U : 0U;
            ws.riichi[p] = st.players.riichi[p] ? 1U : 0U;
            ws.concealed[p] = st.players.is_hand_concealed[p] ? 1U : 0U;
            const u32 hm_p = hm | (sm << 27U);
            const u32 hp_p = hp | (sp << 27U);
            const u32 hs_p = hs | (ss << 27U);
            u64 cw = fast::fast_can_win_mask(cfg.tables, hm_p, hp_p, hs_p, hz);
            if (ws.mc[p] == 0U) {
                cw |= v72_detail::v72_kokushi_wait_mask(hm_p, hp_p, hs_p, hz);
            }
            ws.cw[p] = cw;
        }
        if (lane == 0) {
            ws.actor = clamp_int(static_cast<int>(st.current_player), 0, kPlayers - 1);
            const int ld = static_cast<int>(st.round.last_deck_ix);
            const int nd = static_cast<int>(st.round.next_deck_ix);
            const int n_kan_doras = static_cast<int>(st.round.n_kan_doras);
            const int n_dora = revealed_omote_dora_count(n_kan_doras, cfg.rules.enable_kan_dora);
            int total_kans = 0;
            for (int p = 0; p < kPlayers; ++p) {
                total_kans += static_cast<int>(st.players.n_kan[p]);
            }
            if (total_kans > kMaxKansPerRound) {
                total_kans = kMaxKansPerRound;
            }
            const int wall_rem = clamp_int(nd - ld + 1, 0, 70);
            const int raw_hi = (st.round.per_seat_queues != 0U) ? kFirstDrawIndex : nd;
            const int hi_ix = (raw_hi < kPhysicalTiles) ? raw_hi : (kPhysicalTiles - 1);
            int live_left = wall_rem;
            for (int ix = hi_ix; ix >= 0; --ix) {
                if (!deck_slot_is_unseen(
                        ix,
                        hi_ix,
                        n_kan_doras,
                        total_kans,
                        cfg.rules.enable_kan_dora
                    )) {
                    continue;
                }
                const int tile = static_cast<int>(st.round.deck[ix]);
                if (tile >= 0 && tile < kTileTypesWithRed) {
                    const int tf = to_tile_type(tile);
                    ws.unseen_bag[tf] = static_cast<u8>(ws.unseen_bag[tf] + 1U);
                    if (ix >= ld && live_left > 0) {
                        ws.wall_bag[tf] = static_cast<u8>(ws.wall_bag[tf] + 1U);
                        --live_left;
                    }
                }
            }
            for (int d = 0; d < n_dora; ++d) {
                const int di = static_cast<int>(st.round.dora_indicators[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    const int df = v72_detail::dora_next_face(to_tile_type(di));
                    ws.dora_mult[df] = static_cast<u8>(ws.dora_mult[df] + 1U);
                }
            }
        }
    }
    __syncwarp();

    const int actor = ws.actor;
    if (lane < 3) {
        const int o = lane;
        const int op = (actor + 1 + o) & 3;
        const int opp_sh =
            opp_shanten_v73_dev(cfg.tables, ws.hand[op], static_cast<int>(ws.mc[op]));
        int opp_dora = 0;
        int wait_live = 0;
        const u64 wm = ws.cw[op];
        for (int f = 0; f < kTileTypes; ++f) {
            opp_dora += static_cast<int>(ws.hand[op][f]) * static_cast<int>(ws.dora_mult[f]);
            if (((wm >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                wait_live += static_cast<int>(fact_a ? ws.unseen_bag[f] : ws.wall_bag[f]);
            }
        }
        int red_cnt = __popc(static_cast<u32>(ws.hand_red_mask[op]) & 7U);
        const int op_mc = static_cast<int>(ws.mc[op]);
        for (int m = 0; m < op_mc && m < kMaxMelds; ++m) {
            const u16 mw = ws.melds[op][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            const int tf = meld_target_type(mw);
            if (meld_is_chi(mw)) {
                const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                opp_dora += static_cast<int>(ws.dora_mult[lo]) +
                    static_cast<int>(ws.dora_mult[lo + 1]) + static_cast<int>(ws.dora_mult[lo + 2]);
            } else if (tf >= 0 && tf < kTileTypes) {
                opp_dora += (meld_is_kan(mw) ? 4 : 3) * static_cast<int>(ws.dora_mult[tf]);
            }
            if (cfg.rules.use_red_fives && meld_contains_red(mw)) {
                ++red_cnt;
            }
        }
        ws.opp_sh[o] = static_cast<i8>(opp_sh);
        ws.opp_dora[o] = static_cast<u8>(opp_dora);
        ws.opp_red[o] = static_cast<u8>(red_cnt);
        ws.opp_wait_live[o] = static_cast<u16>(wait_live);

        if (views.out_reading_opp_f32 != nullptr) {
            float* const dst_o = views.out_reading_opp_f32 +
                (static_cast<std::size_t>(game) * 3U + static_cast<std::size_t>(o)) *
                    static_cast<std::size_t>(kV73ReadingOppCols);
            const bool tenpai = (wm != 0ULL);
            const bool fur = (ws.furiten[op] != 0U);
            // Direct comparisons avoid a CUDA 12.9 ptxas sm_90a VIMNMX.RELU+FSEL predicate
            // inversion bug that inverted (clamp_int(opp_sh, 0, 3) == 3).
            dst_o[0] = tenpai ? 1.0F : 0.0F;
            dst_o[1] = (opp_sh <= 0) ? 1.0F : 0.0F;
            dst_o[2] = (opp_sh == 1) ? 1.0F : 0.0F;
            dst_o[3] = (opp_sh == 2) ? 1.0F : 0.0F;
            dst_o[4] = (opp_sh >= 3) ? 1.0F : 0.0F;
            dst_o[5] = (tenpai && ws.riichi[op] == 0U && ws.concealed[op] != 0U) ? 1.0F : 0.0F;
            dst_o[6] = clamp01(static_cast<float>(opp_dora + red_cnt) * 0.125F);
            dst_o[7] = !fur ? clamp01(static_cast<float>(wait_live) * (1.0F / 32.0F)) : 0.0F;
        }
    }
    __syncwarp();

    if (views.out_reading_tile_f32 != nullptr) {
        const int o0 = (actor + 1) & 3;
        const int o1 = (actor + 2) & 3;
        const int o2 = (actor + 3) & 3;
        const int dr0 = static_cast<int>(ws.opp_dora[0]) + static_cast<int>(ws.opp_red[0]);
        const int dr1 = static_cast<int>(ws.opp_dora[1]) + static_cast<int>(ws.opp_red[1]);
        const int dr2 = static_cast<int>(ws.opp_dora[2]) + static_cast<int>(ws.opp_red[2]);
        float* const dst_t = views.out_reading_tile_f32 +
            static_cast<std::size_t>(game) * static_cast<std::size_t>(kTileTypes) *
                static_cast<std::size_t>(kV73ReadingTileCols);
        for (int f = lane; f < kTileTypes; f += 32) {
            const u64 fb = 1ULL << static_cast<u32>(f);
            const bool bw0 = (ws.cw[o0] & fb) != 0ULL;
            const bool bw1 = (ws.cw[o1] & fb) != 0ULL;
            const bool bw2 = (ws.cw[o2] & fb) != 0ULL;
            const bool nf0 = bw0 && (ws.furiten[o0] == 0U);
            const bool nf1 = bw1 && (ws.furiten[o1] == 0U);
            const bool nf2 = bw2 && (ws.furiten[o2] == 0U);
            int max_dw = 0;
            if (nf0 && dr0 > max_dw) {
                max_dw = dr0;
            }
            if (nf1 && dr1 > max_dw) {
                max_dw = dr1;
            }
            if (nf2 && dr2 > max_dw) {
                max_dw = dr2;
            }
            const bool any_rii_w = (bw0 && ws.riichi[o0] != 0U) || (bw1 && ws.riichi[o1] != 0U) ||
                (bw2 && ws.riichi[o2] != 0U);
            const bool any_dama_w = (bw0 && ws.riichi[o0] == 0U && ws.concealed[o0] != 0U) ||
                (bw1 && ws.riichi[o1] == 0U && ws.concealed[o1] != 0U) ||
                (bw2 && ws.riichi[o2] == 0U && ws.concealed[o2] != 0U);
            dst_t[f * kV73ReadingTileCols + 0] =
                (nf0 || nf1 || nf2) ? clamp01(static_cast<float>(max_dw) * 0.125F) : 0.0F;
            dst_t[f * kV73ReadingTileCols + 1] = any_rii_w ? 1.0F : 0.0F;
            dst_t[f * kV73ReadingTileCols + 2] = any_dama_w ? 1.0F : 0.0F;
        }
    }
}

}  // namespace

void launch_v73_reading_targets_impl(
    bool from_fast,
    const fast::DeviceBatch& batch,
    const State* states,
    const PacketV73Config& cfg,
    const PacketV73Views& views,
    bool fact_a,
    unsigned int blocks,
    cudaStream_t stream
) {
    if (from_fast) {
        v73_reading_targets_kernel<true>
            <<<blocks, kV73LightThreads, 0, stream>>>(batch, nullptr, cfg, views, fact_a);
    } else {
        v73_reading_targets_kernel<false><<<blocks, kV73LightThreads, 0, stream>>>(
            fast::DeviceBatch{},
            states,
            cfg,
            views,
            fact_a
        );
    }
}

}  // namespace mahcu::cuda_detail
