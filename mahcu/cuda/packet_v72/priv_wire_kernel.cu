// Zero-spill warp-cooperative v7.2 privileged wire extend kernel.
#include "launch_detail.hpp"
#include "opp_shanten_detail.cuh"
#include "priv_scratch_detail.cuh"

namespace mahcu::cuda_detail {
namespace {

template <bool kFromFast>
__global__ void __launch_bounds__(kV72BlockThreads, 4) v72_wire_extend_priv_kernel(
    fast::DeviceBatch batch,
    const State* __restrict__ states,
    Tables tables,
    PacketV72Config cfg,
    PacketV72PrivViews views
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int game = static_cast<int>(blockIdx.x) * kV72WarpsPerBlock + warp_in_blk;
    if (game >= cfg.games) {
        return;
    }

    __shared__ PrivWarpScratch s_all[kV72WarpsPerBlock];
    PrivWarpScratch& ws = s_all[warp_in_blk];

    // 1. Copy public [39, 128] -> priv [39, 144] cols 0..127 & zero cols 128..143 using ALL 32 lanes!
    u16* dst144 = nullptr;
    if (views.out_priv72_bf16 != nullptr) {
        const u16* src128 = views.tok_v72_bf16 + static_cast<std::size_t>(game) * kTokenFloatsV72;
        dst144 = views.out_priv72_bf16 + static_cast<std::size_t>(game) * kPrivTokenFloatsV72;
        const auto* src128_u4 = reinterpret_cast<const uint4*>(src128);
        auto* dst144_u4 = reinterpret_cast<uint4*>(dst144);
        const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
        constexpr int kPubU4 = kTokenWidthV72 / 8;  // 16
        constexpr int kPrivU4 = kPrivTokenWidthV72 / 8;  // 18
        for (int idx = lane; idx < kTokenCountV72 * kPrivU4; idx += 32) {
            const int row = idx / kPrivU4;
            const int c4 = idx % kPrivU4;
            dst144_u4[idx] = (c4 < kPubU4) ? src128_u4[row * kPubU4 + c4] : z4;
        }
    }

    // 2. Load hidden hands, unordered live wall bag, ura-dora, furiten, and exact waits.
    for (int f = lane; f < kTileTypes; f += 32) {
        ws.wall_bag[f] = 0U;
        ws.unseen_bag[f] = 0U;
        ws.dora_mult[f] = 0U;
        ws.ura_mult[f] = 0U;
    }
    __syncwarp();

    if constexpr (kFromFast) {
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
            u64 cw = fast::fast_can_win_mask(tables, hm, hp, hs, hz);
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
            ws.wall_rem = clamp_int(nd - ld + 1, 0, 70);
            int wred = 0;
            u8 wrm = 0U;
            u8 urm = 0U;
            int urem = 0;
            const u8* dk = batch.deck + fast::deck_idx(game, 0);
            const int raw_hi = (dk[kDeckPerSeatFlagOff] != 0U) ? kFirstDrawIndex : nd;
            const int hi_ix = (raw_hi < kPhysicalTiles) ? raw_hi : (kPhysicalTiles - 1);
            int live_left = ws.wall_rem;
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
                    ws.unseen_bag[to_tile_type(tile)] += 1U;
                    ++urem;
                    if (is_red_tile(tile)) {
                        urm |= static_cast<u8>(1U << static_cast<u32>(tile - 34));
                    }
                    if (ix >= ld && live_left > 0) {
                        ws.wall_bag[to_tile_type(tile)] += 1U;
                        if (is_red_tile(tile)) {
                            ++wred;
                            wrm |= static_cast<u8>(1U << static_cast<u32>(tile - 34));
                        }
                        --live_left;
                    }
                }
            }
            ws.wall_red5 = wred;
            ws.wall_red_mask = wrm;
            ws.unseen_red_mask = urm;
            ws.unseen_rem = urem;
            const fast::ColdMeta& cm = batch.cold[game];
            for (int d = 0; d < n_dora; ++d) {
                const int di = static_cast<int>(cm.dora_indicators[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    ws.dora_mult[v72_detail::dora_next_face(to_tile_type(di))] += 1U;
                }
                if (!cfg.privq_factorization_a) {
                    const int ui = static_cast<int>(cm.ura_dora_indicators[d]);
                    if (ui >= 0 && ui < kTileTypesWithRed) {
                        ws.ura_mult[v72_detail::dora_next_face(to_tile_type(ui))] += 1U;
                    }
                }
            }
        }
    } else {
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
                const u32 cm = static_cast<u32>(st.players.hand[p][r]);
                const u32 cp = static_cast<u32>(st.players.hand[p][9 + r]);
                const u32 cs = static_cast<u32>(st.players.hand[p][18 + r]);
                ws.hand[p][r] = static_cast<u8>(cm);
                ws.hand[p][9 + r] = static_cast<u8>(cp);
                ws.hand[p][18 + r] = static_cast<u8>(cs);
                hm |= cm << static_cast<u32>(r * 3);
                hp |= cp << static_cast<u32>(r * 3);
                hs |= cs << static_cast<u32>(r * 3);
                sm += cm;
                sp += cp;
                ss += cs;
            }
            for (int h = 0; h < 7; ++h) {
                const u32 cz = static_cast<u32>(st.players.hand[p][27 + h]);
                ws.hand[p][27 + h] = static_cast<u8>(cz);
                hz |= cz << static_cast<u32>(h * 3);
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
            u64 cw = fast::fast_can_win_mask(tables, hm_p, hp_p, hs_p, hz);
            if (ws.mc[p] == 0U) {
                cw |= v72_detail::v72_kokushi_wait_mask(hm_p, hp_p, hs_p, hz);
            }
            ws.cw[p] = cw;
        }
        if (lane == 0) {
            ws.actor = static_cast<int>(st.current_player);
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
            ws.wall_rem = clamp_int(nd - ld + 1, 0, 70);
            int wred = 0;
            u8 wrm = 0U;
            u8 urm = 0U;
            int urem = 0;
            const int raw_hi = (st.round.per_seat_queues != 0U) ? kFirstDrawIndex : nd;
            const int hi_ix = (raw_hi < kPhysicalTiles) ? raw_hi : (kPhysicalTiles - 1);
            int live_left = ws.wall_rem;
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
                    ws.unseen_bag[to_tile_type(tile)] += 1U;
                    ++urem;
                    if (is_red_tile(tile)) {
                        urm |= static_cast<u8>(1U << static_cast<u32>(tile - 34));
                    }
                    if (ix >= ld && live_left > 0) {
                        ws.wall_bag[to_tile_type(tile)] += 1U;
                        if (is_red_tile(tile)) {
                            ++wred;
                            wrm |= static_cast<u8>(1U << static_cast<u32>(tile - 34));
                        }
                        --live_left;
                    }
                }
            }
            ws.wall_red5 = wred;
            ws.wall_red_mask = wrm;
            ws.unseen_red_mask = urm;
            ws.unseen_rem = urem;
            for (int d = 0; d < n_dora; ++d) {
                const int di = static_cast<int>(st.round.dora_indicators[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    ws.dora_mult[v72_detail::dora_next_face(to_tile_type(di))] += 1U;
                }
                if (!cfg.privq_factorization_a) {
                    const int ui = static_cast<int>(st.round.ura_dora_indicators[d]);
                    if (ui >= 0 && ui < kTileTypesWithRed) {
                        ws.ura_mult[v72_detail::dora_next_face(to_tile_type(ui))] += 1U;
                    }
                }
            }
        }
    }
    __syncwarp();

    const int actor = ws.actor;
    if (dst144 != nullptr) {
        constexpr int kP = kTokenWidthV72;
        const bool fact_a = cfg.privq_factorization_a;
        // 3a. Per-opponent summary stats in parallel (lanes 0..2) + hero deal-in (lane 3).
        if (lane < 3) {
            const int o = lane;
            const int op = (actor + 1 + o) & 3;
            const int opp_sh = opp_shanten_dev(tables, ws.hand[op], static_cast<int>(ws.mc[op]));
            int opp_dora = 0;
            int ura_cnt = 0;
            int wait_live = 0;
            int deal_in_nf = 0;
            const u64 wm = ws.cw[op];
            const bool fur = ws.furiten[op] != 0U;
            for (int f = 0; f < kTileTypes; ++f) {
                opp_dora += static_cast<int>(ws.hand[op][f]) * static_cast<int>(ws.dora_mult[f]);
                if (!fact_a) {
                    ura_cnt += static_cast<int>(ws.hand[op][f]) * static_cast<int>(ws.ura_mult[f]);
                }
                if (((wm >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                    wait_live += static_cast<int>(fact_a ? ws.unseen_bag[f] : ws.wall_bag[f]);
                    if (!fur) {
                        deal_in_nf += static_cast<int>(ws.hand[actor][f]);
                    }
                }
            }
            int red_cnt = __popc(static_cast<u32>(ws.hand_red_mask[op]) & 7U);
            const int op_mc = static_cast<int>(ws.mc[op]);
            const bool use_red = cfg.rules.use_red_fives;
            for (int m = 0; m < op_mc && m < kMaxMelds; ++m) {
                const u16 mw = ws.melds[op][m];
                if (meld_is_empty(mw)) {
                    continue;
                }
                const int tf = meld_target_type(mw);
                if (meld_is_chi(mw)) {
                    const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                    opp_dora += static_cast<int>(ws.dora_mult[lo]) +
                        static_cast<int>(ws.dora_mult[lo + 1]) +
                        static_cast<int>(ws.dora_mult[lo + 2]);
                    if (!fact_a) {
                        ura_cnt += static_cast<int>(ws.ura_mult[lo]) +
                            static_cast<int>(ws.ura_mult[lo + 1]) +
                            static_cast<int>(ws.ura_mult[lo + 2]);
                    }
                } else if (tf >= 0 && tf < kTileTypes) {
                    const int mult = meld_is_kan(mw) ? 4 : 3;
                    opp_dora += mult * static_cast<int>(ws.dora_mult[tf]);
                    if (!fact_a) {
                        ura_cnt += mult * static_cast<int>(ws.ura_mult[tf]);
                    }
                }
                if (use_red && meld_contains_red(mw)) {
                    ++red_cnt;
                }
            }
            ws.opp_sh[o] = static_cast<i8>(opp_sh);
            ws.opp_dora[o] = static_cast<u8>(opp_dora);
            ws.opp_red[o] = static_cast<u8>(red_cnt);
            ws.opp_ura[o] = static_cast<u8>(ura_cnt);
            ws.opp_wait_live[o] = static_cast<u16>(wait_live);
            ws.opp_deal_in_nf[o] = static_cast<u8>(deal_in_nf);
        }
        if (lane == 3) {
            const int o0 = (actor + 1) & 3;
            const int o1 = (actor + 2) & 3;
            const int o2 = (actor + 3) & 3;
            const u64 any_w_mask = ws.cw[o0] | ws.cw[o1] | ws.cw[o2];
            const u64 any_nf_mask = ((ws.furiten[o0] == 0U) ? ws.cw[o0] : 0ULL) |
                ((ws.furiten[o1] == 0U) ? ws.cw[o1] : 0ULL) |
                ((ws.furiten[o2] == 0U) ? ws.cw[o2] : 0ULL);
            int hdi = 0;
            int hdi_nf = 0;
            for (int f = 0; f < kTileTypes; ++f) {
                const u64 fb = 1ULL << static_cast<u32>(f);
                if ((any_w_mask & fb) != 0ULL) {
                    hdi += static_cast<int>(ws.hand[actor][f]);
                }
                if ((any_nf_mask & fb) != 0ULL) {
                    hdi_nf += static_cast<int>(ws.hand[actor][f]);
                }
            }
            ws.hero_deal_in = hdi;
            ws.hero_nf_deal_in = hdi_nf;
            ws.total_opp_tenpai = (ws.cw[o0] != 0ULL ? 1 : 0) + (ws.cw[o1] != 0ULL ? 1 : 0) +
                (ws.cw[o2] != 0ULL ? 1 : 0);
        }
        __syncwarp();

        // 3b. Tile rows 0..33 cols 128..143 via TWO packed 16-byte uint4 stores!
        const int o0 = (actor + 1) & 3;
        const int o1 = (actor + 2) & 3;
        const int o2 = (actor + 3) & 3;
        const int dr0 = static_cast<int>(ws.opp_dora[0]) + static_cast<int>(ws.opp_red[0]);
        const int dr1 = static_cast<int>(ws.opp_dora[1]) + static_cast<int>(ws.opp_red[1]);
        const int dr2 = static_cast<int>(ws.opp_dora[2]) + static_cast<int>(ws.opp_red[2]);
        for (int f = lane; f < kTileTypes; f += 32) {
            const u64 fb = 1ULL << static_cast<u32>(f);
            const u16 h0 = f2bf(static_cast<float>(ws.hand[o0][f]) * 0.25F);
            const u16 h1 = f2bf(static_cast<float>(ws.hand[o1][f]) * 0.25F);
            const u16 h2 = f2bf(static_cast<float>(ws.hand[o2][f]) * 0.25F);
            const u8 bag_f = fact_a ? ws.unseen_bag[f] : ws.wall_bag[f];
            const u16 wb = f2bf(static_cast<float>(bag_f) * 0.25F);
            const bool bw0 = (ws.cw[o0] & fb) != 0ULL;
            const bool bw1 = (ws.cw[o1] & fb) != 0ULL;
            const bool bw2 = (ws.cw[o2] & fb) != 0ULL;
            const u16 w0 = f2bf(bw0 ? 1.0F : 0.0F);
            const u16 w1 = f2bf(bw1 ? 1.0F : 0.0F);
            const u16 w2 = f2bf(bw2 ? 1.0F : 0.0F);
            const u16 ur =
                fact_a ? static_cast<u16>(0U) : f2bf(static_cast<float>(ws.ura_mult[f]) * 0.25F);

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

            auto* r4 = reinterpret_cast<uint4*>(dst144 + f * kPrivTokenWidthV72 + kP);
            r4[0] = make_uint4(pack2(h0, h1), pack2(h2, wb), pack2(w0, w1), pack2(w2, ur));
            r4[1] = make_uint4(
                pack2(f2bf(nf0 ? 1.0F : 0.0F), f2bf(nf1 ? 1.0F : 0.0F)),
                pack2(f2bf(nf2 ? 1.0F : 0.0F), f2bf((nf0 || nf1 || nf2) ? 1.0F : 0.0F)),
                pack2(
                    f2bf(clamp01(static_cast<float>(max_dw) * 0.125F)),
                    f2bf(any_rii_w ? 1.0F : 0.0F)
                ),
                pack2(f2bf(any_dama_w ? 1.0F : 0.0F), 0U)
            );
        }

        // 4. Opponent seat rows 35..37 cols 128..143 (lanes 0..2 in parallel!).
        if (lane < 3) {
            const int o = lane;
            const int op = (actor + 1 + o) & 3;
            u16* r = dst144 + (35 + o) * kPrivTokenWidthV72;
            const int opp_sh = static_cast<int>(ws.opp_sh[o]);
            const int wait_live = static_cast<int>(ws.opp_wait_live[o]);
            const bool tenpai = ws.cw[op] != 0ULL;
            const bool fur = ws.furiten[op] != 0U;
            const int red_cnt = static_cast<int>(ws.opp_red[o]);
            const int opp_dora = static_cast<int>(ws.opp_dora[o]);
            const int ura_cnt = static_cast<int>(ws.opp_ura[o]);
            r[kP + 0] = f2bf(clamp01(__fdiv_rn(static_cast<float>(opp_sh), 7.0F)));
            r[kP + 1] = f2bf(clamp01(static_cast<float>(wait_live) * (1.0F / 32.0F)));
            r[kP + 2] = f2bf(tenpai ? 1.0F : 0.0F);
            r[kP + 3] = f2bf(fur ? 1.0F : 0.0F);
            r[kP + 4] = f2bf(clamp01(__fdiv_rn(static_cast<float>(red_cnt), 3.0F)));
            r[kP + 5] = f2bf(clamp01(static_cast<float>(opp_dora) * 0.125F));
            r[kP + 6] =
                fact_a ? static_cast<u16>(0U) : f2bf(clamp01(static_cast<float>(ura_cnt) * 0.125F));
            r[kP + 7] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.hero_deal_in), 14.0F)));
            r[kP + 8] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.opp_deal_in_nf[o]), 14.0F)));
            r[kP + 9] = f2bf(opp_sh == 1 ? 1.0F : 0.0F);
            r[kP + 10] =
                f2bf((tenpai && ws.riichi[op] == 0U && ws.concealed[op] != 0U) ? 1.0F : 0.0F);
            r[kP + 11] = f2bf(clamp01(static_cast<float>(opp_dora + red_cnt) * 0.125F));
            r[kP + 12] = !fur ? f2bf(clamp01(static_cast<float>(wait_live) * (1.0F / 32.0F))) : 0U;
        }

        // 5. Hero seat row 34 & Match row 38 cols 128..143 on lane 3.
        if (lane == 3) {
            u16* r34 = dst144 + 34 * kPrivTokenWidthV72;
            u16* r38 = dst144 + 38 * kPrivTokenWidthV72;
            const int red5_cnt =
                fact_a ? __popc(static_cast<u32>(ws.unseen_red_mask) & 7U) : ws.wall_red5;
            int n_ii = 0;
            int n_dama = 0;
            bool any_ft = false;
            int sum_dr = 0;
            int max_dr = 0;
            int min_sh = 14;
            int sum_wl = 0;
            int sum_r5 = 0;
#pragma unroll
            for (int o = 0; o < 3; ++o) {
                const int op = (actor + 1 + o) & 3;
                const int sh = static_cast<int>(ws.opp_sh[o]);
                const bool tp = ws.cw[op] != 0ULL;
                const int dr = static_cast<int>(ws.opp_dora[o]) + static_cast<int>(ws.opp_red[o]);
                if (sh == 1) {
                    ++n_ii;
                }
                if (tp && ws.riichi[op] == 0U && ws.concealed[op] != 0U) {
                    ++n_dama;
                }
                if (tp && ws.furiten[op] != 0U) {
                    any_ft = true;
                }
                sum_dr += dr;
                if (dr > max_dr) {
                    max_dr = dr;
                }
                if (sh < min_sh) {
                    min_sh = sh;
                }
                sum_wl += static_cast<int>(ws.opp_wait_live[o]);
                sum_r5 += static_cast<int>(ws.opp_red[o]);
            }
            r34[kP + 0] = f2bf(clamp01(__fdiv_rn(static_cast<float>(ws.hero_deal_in), 14.0F)));
            r34[kP + 4] = f2bf(__fdiv_rn(static_cast<float>(ws.total_opp_tenpai), 3.0F));
            r34[kP + 8] = f2bf(ws.hero_nf_deal_in > 0 ? 1.0F : 0.0F);
            r34[kP + 9] = f2bf(__fdiv_rn(static_cast<float>(n_ii), 3.0F));
            r34[kP + 10] = f2bf(clamp01(static_cast<float>(sum_dr) * 0.125F));
            r34[kP + 11] = f2bf(clamp01(__fdiv_rn(static_cast<float>(max_dr), 6.0F)));
            r34[kP + 12] = f2bf(__fdiv_rn(static_cast<float>(n_dama), 3.0F));
            r34[kP + 13] = f2bf(any_ft ? 1.0F : 0.0F);

            r38[kP + 0] = f2bf(clamp01(__fdiv_rn(static_cast<float>(red5_cnt), 3.0F)));
            r38[kP + 1] = f2bf(__fdiv_rn(static_cast<float>(ws.total_opp_tenpai), 3.0F));
            r38[kP + 2] = f2bf(__fdiv_rn(static_cast<float>(ws.wall_rem), 70.0F));
            r38[kP + 8] = f2bf(clamp01(__fdiv_rn(static_cast<float>(min_sh), 7.0F)));
            r38[kP + 9] = f2bf(clamp01(static_cast<float>(sum_wl) * (1.0F / 32.0F)));
            r38[kP + 10] = f2bf(clamp01(__fdiv_rn(static_cast<float>(sum_r5), 3.0F)));
            r38[kP + 11] = f2bf(__fdiv_rn(static_cast<float>(n_dama), 3.0F));
            r38[kP + 12] = f2bf(__fdiv_rn(static_cast<float>(n_ii), 3.0F));
            r38[kP + 13] = f2bf(any_ft ? 1.0F : 0.0F);
        }
    }

    // 6. Optional unified [4, 37] B1_CD1 exact hidden ownership targets {Opp1, Opp2, Opp3, Wall}.
    if (views.out_b1_cd1_4x37 != nullptr) {
        float* b1 = views.out_b1_cd1_4x37 + static_cast<std::size_t>(game) * 4U * 37U;
        float* cs = (views.out_b1_col_sums_37 != nullptr)
            ? (views.out_b1_col_sums_37 + static_cast<std::size_t>(game) * 37U)
            : nullptr;
        for (int f37 = lane; f37 < 37; f37 += 32) {
            float col_tot = 0.0F;
            for (int z = 0; z < 4; ++z) {
                float cnt = 0.0F;
                if (f37 < 34) {
                    const int is_five = (f37 == 4) ? 0 : ((f37 == 13) ? 1 : ((f37 == 22) ? 2 : -1));
                    if (z < 3) {
                        const int op = (actor + 1 + z) & 3;
                        int raw = static_cast<int>(ws.hand[op][f37]);
                        if (is_five >= 0 &&
                            ((ws.hand_red_mask[op] >> static_cast<u32>(is_five)) & 1U)) {
                            raw = (raw > 0) ? (raw - 1) : 0;
                        }
                        cnt = static_cast<float>(raw);
                    } else {
                        // Unified unseen wall + unseen dead wall (matches search & B-Net!)
                        int raw = static_cast<int>(ws.unseen_bag[f37]);
                        if (is_five >= 0 &&
                            ((ws.unseen_red_mask >> static_cast<u32>(is_five)) & 1U)) {
                            raw = (raw > 0) ? (raw - 1) : 0;
                        }
                        cnt = static_cast<float>(raw);
                    }
                } else {
                    const u32 rb = static_cast<u32>(f37 - 34);
                    if (z < 3) {
                        const int op = (actor + 1 + z) & 3;
                        cnt = ((ws.hand_red_mask[op] >> rb) & 1U) ? 1.0F : 0.0F;
                    } else {
                        cnt = ((ws.unseen_red_mask >> rb) & 1U) ? 1.0F : 0.0F;
                    }
                }
                b1[z * 37 + f37] = cnt;
                col_tot += cnt;
            }
            if (cs != nullptr) {
                cs[f37] = col_tot;
            }
        }
        if (views.out_b1_row_sums_4 != nullptr && lane < 4) {
            float rs = 0.0F;
            if (lane < 3) {
                const int op = (actor + 1 + lane) & 3;
                for (int f = 0; f < kTileTypes; ++f) {
                    rs += static_cast<float>(ws.hand[op][f]);
                }
            } else {
                rs = static_cast<float>(ws.unseen_rem);
            }
            views.out_b1_row_sums_4[static_cast<std::size_t>(game) * 4U + lane] = rs;
        }
    }
}

}  // namespace

void launch_v72_wire_extend_priv_impl(
    bool from_fast,
    const fast::DeviceBatch& batch,
    const State* states,
    Tables tables,
    const PacketV72Config& cfg,
    const PacketV72PrivViews& views,
    unsigned int blocks,
    cudaStream_t stream
) {
    if (from_fast) {
        v72_wire_extend_priv_kernel<true>
            <<<blocks, kV72BlockThreads, 0, stream>>>(batch, nullptr, tables, cfg, views);
    } else {
        v72_wire_extend_priv_kernel<false><<<blocks, kV72BlockThreads, 0, stream>>>(
            fast::DeviceBatch{},
            states,
            tables,
            cfg,
            views
        );
    }
}

}  // namespace mahcu::cuda_detail
