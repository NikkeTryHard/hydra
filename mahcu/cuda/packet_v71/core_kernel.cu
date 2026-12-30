// Zero-spill warp-cooperative v7.1 token and fused-Riichi descriptor kernel.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "../fast_state.hpp"
#include "../game_view.hpp"
#include "core_desc_detail.cuh"
#include "core_encode_detail.cuh"
#include "core_types_detail.cuh"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/token_wire_v71.hpp"

namespace mahcu::cuda_detail {
namespace {

template <typename Loader, bool kCompact>
__global__ __launch_bounds__(kCoreBlockThreads, 4) void packet_v71_core_kernel(
    Loader loader,
    const ShantenOutV71* MAHCU_RESTRICT shanten_in,
    CompactArchiveViews archive,
    PacketV71DenseViews dense,
    RuleConfig rules,
    const u8* MAHCU_RESTRICT public_view_mask,
    int games
) {
    using namespace token_wire_detail;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int game = static_cast<int>(blockIdx.x) * kCoreWarpsPerBlock + warp;
    if (game >= games) {
        return;
    }
    __shared__ alignas(16) unsigned char raw_smem[kCoreWarpsPerBlock * sizeof(CoreWarpScratch)];
    auto& ws = *reinterpret_cast<CoreWarpScratch*>(
        raw_smem + static_cast<std::size_t>(warp) * sizeof(CoreWarpScratch)
    );
    auto& p1 = ws.u.p1;
    auto& k = ws.k;

    // Phase 0: load GameView + action history + can_after_kan.
    loader.load(game, p1, lane);
    __syncwarp();

    if constexpr (kCompact) {
        if (p1.view.terminated != 0U || p1.view.truncated != 0U) {
            if (lane == 0 && archive.turn_dec_map != nullptr) {
                archive.turn_dec_map[game] = -1;
            }
            return;
        }
    }

    // Phase 1a: decode 16 melds, zero discard_pos and per-face/seat accumulators.
    auto& post = p1.u_post.post;
    for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
        post.discard_pos[i] = 0U;
    }
    for (int i = lane; i < kPlayers * kTileTypes; i += 32) {
        k.last_disc_slot[i / kTileTypes][i % kTileTypes] = 0xFFU;
        k.last_ted_slot[i / kTileTypes][i % kTileTypes] = 0xFFU;
    }
    for (int f = lane; f < kTileTypes; f += 32) {
        k.hand[f] = static_cast<u8>(p1.view.hand[f]);
        k.dora_mult[f] = 0U;
        k.dora_ind_cnt[f] = 0U;
        k.meld_cnt_packed[f] = 0U;
        k.meld_face_flags[f] = 0U;
        k.meld_max_call_pos[f] = 0U;
    }
    bool lane_kakan = false;
    if (lane < kPlayers * kMaxMelds) {
        post.crea_pos[lane] = 0U;
        post.kakan_pos[lane] = 0U;
        post.meld_called_drawn[lane] = 0U;
        const u16 w = p1.view.melds[lane];
        if (w == kEmptyMeld) {
            post.meld_flags[lane] = 1U;  // empty
            post.meld_act[lane] = 0U;
            post.meld_target[lane] = -1;
            post.meld_src[lane] = 0U;
            post.meld_low[lane] = 0;
            post.meld_chi_idx[lane] = -1;
        } else {
            const int act = static_cast<int>(w & 0x7FU);
            const int tgt = static_cast<int>((w >> 7U) & 0x3FU);
            const int src = static_cast<int>((w >> 13U) & 3U);
            const bool tred = ((w >> 15U) & 1U) != 0U;
            const bool chi = act >= kActionChiL && act <= kActionChiRRed;
            const bool pon = act == kActionPon || act == kActionPonRed;
            const bool okan = act == kActionOpenKan;
            const bool skan = act >= kTileTypesWithRed && act < kActionTsumogiri;
            const bool ankan = skan && src == 0;
            const bool kakan = skan && src != 0;
            const int cidx = (act == kActionChiL || act == kActionChiLRed) ? 0
                : (act == kActionChiM || act == kActionChiMRed)            ? 1
                : (act == kActionChiR || act == kActionChiRRed)            ? 2
                                                                           : -1;
            const bool cred = tred || act == kActionPonRed || act == kActionChiLRed ||
                act == kActionChiMRed || act == kActionChiRRed ||
                ((okan || skan) && is_five_face(tgt));
            post.meld_flags[lane] = static_cast<u8>(
                (chi ? 2U : 0U) | (pon ? 4U : 0U) | (okan ? 8U : 0U) | (ankan ? 16U : 0U) |
                (kakan ? 32U : 0U) | (cred ? 64U : 0U) | (tred ? 128U : 0U)
            );
            post.meld_act[lane] = static_cast<u8>(act);
            post.meld_target[lane] = static_cast<i8>(tgt);
            post.meld_src[lane] = static_cast<u8>(src);
            post.meld_low[lane] = static_cast<i8>(tgt - cidx);
            post.meld_chi_idx[lane] = static_cast<i8>(cidx);
            lane_kakan = kakan;
        }
    }
    if (lane < kPlayers) {
        k.score[lane] = p1.view.score[lane];
        k.init_wind[lane] = p1.view.init_wind[lane];
        k.seat_wind[lane] = p1.view.seat_wind[lane];
        k.meld_counts[lane] = p1.view.meld_counts[lane];
        k.n_kan[lane] = p1.view.n_kan[lane];
        k.discard_counts[lane] = p1.view.discard_counts[lane];
        k.last_public[lane] = 0U;
        k.last_call[lane] = 0U;
        k.ankan_cnt[lane] = 0U;
        k.doras_owned[lane] = 0U;
        k.aka_owned[lane] = 0U;
        k.tedashi_cnt[lane] = 0U;
        k.riichi_disc_slot[lane] = -1;
        k.riichi_decl_face[lane] = -1;
        k.last_tedashi_face[lane] = -1;
        k.seat_flags[lane] = 8U;  // nagashi_intact = true initially
        k.own_disc_mask[lane] = 0ULL;
        post.riichi_disc_pos[lane] = 0U;
        post.river_pub_red[lane] = 0U;
        k.suit_disc_cnt[lane][0] = 0U;
        k.suit_disc_cnt[lane][1] = 0U;
        k.suit_disc_cnt[lane][2] = 0U;
        k.suit_disc_cnt[lane][3] = 0U;
    }
    const u32 kakan_mask = __ballot_sync(fast::kFullWarp, lane_kakan);
    __syncwarp();

    // Phase 1b: 32-lane ballot history scan (zero local arrays!).
    const u32 lt_mask = (1U << static_cast<u32>(lane)) - 1U;
    int db0 = 0, db1 = 0, db2 = 0, db3 = 0;
    int cb0 = 0, cb1 = 0, cb2 = 0, cb3 = 0;
    int cur_step = 0;
    for (int base = 0; base < kActionHistoryLength; base += 32) {
        const int step = base + lane;
        const u16 h = (step < kActionHistoryLength) ? p1.u_hist.hist[step] : 0U;
        if (__ballot_sync(fast::kFullWarp, h != 0U) == 0U) {
            continue;
        }
        const int pl = fast::view_hist_player(h);
        const int act = fast::view_hist_action(h);
        const bool valid = pl >= 0 && pl < kPlayers;
        const bool is_disc = valid && act >= 0 && act < kTileTypesWithRed;
        const bool is_chi = valid && act >= kActionChiL && act <= kActionChiRRed;
        const bool is_pon = valid && (act == kActionPon || act == kActionPonRed);
        const bool is_okan = valid && act == kActionOpenKan;
        const bool is_skan = valid && act >= kTileTypesWithRed && act < kActionTsumogiri;
        bool is_kak_step = false;
        if (kakan_mask != 0U) {
            u32 km = kakan_mask;
            while (km != 0U) {
                const int m = __ffs(static_cast<int>(km)) - 1;
                km &= km - 1U;
                const bool hit =
                    valid && (pl == (m >> 2)) && (act == static_cast<int>(post.meld_act[m]));
                const u32 hm = __ballot_sync(fast::kFullWarp, hit);
                if (hit) {
                    is_kak_step = true;
                }
                if (hm != 0U && lane == 0) {
                    post.kakan_pos[m] = static_cast<u8>(base + (31 - __clz(hm)) + 1);
                }
            }
        }
        const bool is_crea = is_chi || is_pon || is_okan || (is_skan && !is_kak_step);
        const bool is_call = is_chi || is_pon || is_okan || is_skan;
        const u32 mv = __ballot_sync(fast::kFullWarp, valid);
        if (mv != 0U) {
            cur_step = base + (31 - __clz(mv)) + 1;
        }
        const u32 p0 = __ballot_sync(fast::kFullWarp, valid && ((pl & 1) != 0));
        const u32 p1b = __ballot_sync(fast::kFullWarp, valid && ((pl & 2) != 0));
        const u32 md = __ballot_sync(fast::kFullWarp, is_disc);
        const u32 mc = __ballot_sync(fast::kFullWarp, is_crea);
        const u32 mcall = __ballot_sync(fast::kFullWarp, is_call);
        auto scan_seat = [&](int s, u32 mp, int& db, int& cb) {
            if (mp == 0U) {
                return;
            }
            const u32 sd = mp & md;
            const u32 sc = mp & mc;
            const u32 sl = mp & mcall;
            if (lane == 0) {
                k.last_public[s] = static_cast<u8>(base + (31 - __clz(mp)) + 1);
                if (sl != 0U) {
                    k.last_call[s] = static_cast<u8>(base + (31 - __clz(sl)) + 1);
                }
            }
            if ((sd & (1U << static_cast<u32>(lane))) != 0U) {
                const int slot = db + __popc(sd & lt_mask);
                if (slot < kMaxRiverTiles) {
                    post.discard_pos[s * kMaxRiverTiles + slot] = static_cast<u8>(step + 1);
                }
            }
            if ((sc & (1U << static_cast<u32>(lane))) != 0U) {
                const int slot = cb + __popc(sc & lt_mask);
                if (slot < kMaxMelds) {
                    post.crea_pos[s * kMaxMelds + slot] = static_cast<u8>(step + 1);
                }
            }
            db += __popc(sd);
            cb += __popc(sc);
        };
        scan_seat(0, mv & ~p1b & ~p0, db0, cb0);
        scan_seat(1, mv & ~p1b & p0, db1, cb1);
        scan_seat(2, mv & p1b & ~p0, db2, cb2);
        scan_seat(3, mv & p1b & p0, db3, cb3);
    }
    __syncwarp();

    // Phase 1c: resolve meld calls (kakan matched by 34-face!), dora, river & genbutsu.
    for (int f = lane; f < kTileTypes; f += 32) {
        p1.u_hist.pub_cnt[f] = 0U;
    }
    __syncwarp();
    if (lane == 0) {
        const bool pub_v = (public_view_mask != nullptr && public_view_mask[game] != 0U);
        const bool active = p1.view.terminated == 0U && p1.view.truncated == 0U;
        const bool is_disc = active &&
            (p1.view.legal[0] != 0U || (p1.view.legal[1] & 0x1FU) != 0U ||
             (p1.view.legal[2] & (1U << static_cast<u32>(kActionTsumogiri - 64))) != 0U);
        const bool holds_draw = active &&
            (is_disc || ((p1.view.legal[2] & (1U << static_cast<u32>(kActionTsumo - 64))) != 0U));
        const int ld = static_cast<int>(p1.view.last_draw);
        const bool dpres = !pub_v && holds_draw && ld >= 0 && ld < kTileTypesWithRed;
        const int lp = static_cast<int>(p1.view.last_player);
        bool off_drawn = false;
        if (lp >= 0 && lp < kPlayers) {
            const int dcnt_lp = static_cast<int>(p1.view.discard_counts[lp]);
            if (dcnt_lp > 0) {
                const int rix = clamp_int(dcnt_lp - 1, 0, kMaxRiverTiles - 1);
                const u16 e = p1.view.river[lp * kMaxRiverTiles + rix];
                off_drawn = e != kEmptyRiver && ((e & kRiverTsumogiriBit) != 0U);
            }
        }
        k.honba = p1.view.honba;
        k.next_deck_ix = p1.view.next_deck_ix;
        k.legal[0] = p1.view.legal[0];
        k.legal[1] = p1.view.legal[1];
        k.legal[2] = p1.view.legal[2];
        k.pon_lo = p1.view.pon_lo;
        k.pon_hi = p1.view.pon_hi;
        k.flags0 = p1.view.flags0;
        k.cur = p1.view.cur;
        k.dealer = p1.view.dealer;
        k.last_draw = p1.view.last_draw;
        k.last_player = p1.view.last_player;
        k.target = p1.view.target;
        k.round = p1.view.round;
        k.round_limit = p1.view.round_limit;
        k.kyotaku = p1.view.kyotaku;
        k.last_deck_ix = p1.view.last_deck_ix;
        k.drawn_face = dpres ? static_cast<i8>(tile_face(ld)) : static_cast<i8>(-1);
        // Keep real actor red mask for descriptors; token/dora paths mask on `!pub_v`.
        k.own_red_mask = static_cast<u8>(
            (p1.view.red[0] > 0U ? 1U : 0U) | (p1.view.red[1] > 0U ? 2U : 0U) |
            (p1.view.red[2] > 0U ? 4U : 0U)
        );
        k.pub_red_mask = 0U;
        k.cur_step = static_cast<u8>(cur_step);
        k.dora_count = 0U;
        k.flags = static_cast<u8>(
            (active ? kKfActive : 0U) | (is_disc ? kKfDiscard : 0U) | (dpres ? kKfDrawnPres : 0U) |
            ((dpres && ld >= kTileTypes) ? kKfDrawnRed : 0U) |
            (p1.view.kan_declared != 0U ? kKfKanDecl : 0U) | (off_drawn ? kKfOffDrawn : 0U) |
            (p1.can_after_kan != 0U ? kKfAfterKan : 0U) | (pub_v ? kKfPubView : 0U)
        );
        const bool any_call = ((p1.view.legal[1] >> 5U) != 0U) ||
            ((p1.view.legal[2] & 0x0FF87FU) != 0U);  // self_kan(37..70) | pon/okan/chi(75..83)
        k.rule_bits = static_cast<u8>(
            (rules.enable_kiriage_mangan ? 1U : 0U) | (rules.enable_west_round ? 2U : 0U) |
            (rules.enable_tobi ? 4U : 0U) | (rules.enable_agariyame ? 8U : 0U) |
            (any_call ? 16U : 0U)
        );
        // Open dora indicators (at most 5).
        for (int i = 0; i < kMaxDoraIndicators; ++i) {
            const int ind = static_cast<int>(p1.view.dora[i]);
            if (ind >= 0) {
                ++k.dora_count;
                const int iface = tile_face(ind);
                ++k.dora_ind_cnt[iface];
                ++p1.u_hist.pub_cnt[iface];
                ++k.dora_mult[dora_of_indicator(iface)];
                if (is_red_tile_id(ind)) {
                    k.pub_red_mask |= static_cast<u8>(1U << static_cast<u32>(iface / 9));
                }
            }
        }
    }
    __syncwarp();

    // Resolve each meld's called-tile river match (16 lanes in parallel).
    if (lane < kPlayers * kMaxMelds) {
        const u8 mf = post.meld_flags[lane];
        if ((mf & 1U) == 0U) {
            const bool kakan = (mf & 32U) != 0U;
            const u8 call_p =
                (kakan && post.kakan_pos[lane] > 0U) ? post.kakan_pos[lane] : post.crea_pos[lane];
            post.meld_call[lane] = call_p;
            const bool ankan = (mf & 16U) != 0U;
            if (!ankan) {
                const int seat = lane >> 2;
                const int src = static_cast<int>(post.meld_src[lane]);
                const int src_abs = (seat + src) & 3;
                const bool chi = (mf & 2U) != 0U;
                const bool pon = (mf & 4U) != 0U;
                const bool okan = (mf & 8U) != 0U;
                const bool tred = (mf & 128U) != 0U;
                const int mt = static_cast<int>(post.meld_target[lane]);
                const int target_tile = tred ? red_tile(mt) : mt;
                const int exp_t = chi ? (3 + static_cast<int>(post.meld_chi_idx[lane]))
                                      : ((pon || kakan) ? 1 : (okan ? 2 : 0));
                int best_slot = -1;
                int best_pos = 0;
                const int dcnt = static_cast<int>(k.discard_counts[src_abs]);
                for (int rs = 0; rs < dcnt && rs < kMaxRiverTiles; ++rs) {
                    const u16 e = p1.view.river[src_abs * kMaxRiverTiles + rs];
                    if (e == kEmptyRiver || (e & kRiverGrayBit) == 0U) {
                        continue;
                    }
                    const int rt = static_cast<int>(e & kRiverTileMask);
                    const int rtype = static_cast<int>((e >> kRiverMeldTypeShift) & 7U);
                    const int pos =
                        static_cast<int>(post.discard_pos[src_abs * kMaxRiverTiles + rs]);
                    const bool ok = kakan ? (tile_face(rt) == mt) : (rt == target_tile);
                    if (ok && rtype == exp_t && pos > 0 &&
                        (call_p == 0U || pos < static_cast<int>(call_p)) && pos > best_pos) {
                        best_pos = pos;
                        best_slot = rs;
                    }
                }
                if (best_slot >= 0) {
                    const u16 e = p1.view.river[src_abs * kMaxRiverTiles + best_slot];
                    post.meld_called_drawn[lane] = ((e & kRiverTsumogiriBit) != 0U) ? 1U : 0U;
                }
            }
        }
    }
    __syncwarp();

    // River scan per seat (4 lanes) + genbutsu (4 lanes) — BEFORE skipping gray tiles!
    if (lane < kPlayers) {
        const int seat = lane;
        const int dcnt = static_cast<int>(k.discard_counts[seat]);
        u64 own_m = 0ULL;
        u8 pred_mask = 0U;
        for (int s = 0; s < dcnt && s < kMaxRiverTiles; ++s) {
            const u16 e = p1.view.river[seat * kMaxRiverTiles + s];
            if (e == kEmptyRiver) {
                continue;
            }
            const int tile = static_cast<int>(e & kRiverTileMask);
            const int f = tile_face(tile);
            if (f < 0 || f >= kTileTypes) {
                continue;
            }
            const bool rii = (e & kRiverRiichiBit) != 0U;
            const bool gray = (e & kRiverGrayBit) != 0U;
            const bool ts = (e & kRiverTsumogiriBit) != 0U;
            own_m |= 1ULL << static_cast<u32>(f);
            k.last_disc_slot[seat][f] = static_cast<u8>(s);
            if (!ts) {
                ++k.tedashi_cnt[seat];
                k.last_ted_slot[seat][f] = static_cast<u8>(s);
                k.last_tedashi_face[seat] = static_cast<i8>(f);
            }
            ++k.suit_disc_cnt[seat][f >= 27 ? 3 : f / 9];
            if (rii) {
                k.riichi_disc_slot[seat] = static_cast<i8>(s);
                post.riichi_disc_pos[seat] = post.discard_pos[seat * kMaxRiverTiles + s];
                k.riichi_decl_face[seat] = static_cast<i8>(f);
                if (gray) {
                    k.seat_flags[seat] |= 1U;
                }
            }
            if (gray || !is_terminal_or_honor(f)) {
                k.seat_flags[seat] &= static_cast<u8>(~8U);
            }
            if (s == dcnt - 1) {
                if (!ts) {
                    k.seat_flags[seat] |= 2U;
                }
                if (k.dora_mult[f] > 0U || is_red_tile_id(tile)) {
                    k.seat_flags[seat] |= 4U;
                }
            }
            if (!gray) {
                atomicAdd(&p1.u_hist.pub_cnt[f], 1U);
                if (is_red_tile_id(tile)) {
                    pred_mask |= static_cast<u8>(1U << static_cast<u32>(f / 9));
                }
            }
        }
        k.own_disc_mask[seat] = own_m;
        post.river_pub_red[seat] = pred_mask;
    }
    __syncwarp();

    // Post-riichi genbutsu + meld aggregation (lane 0 for 16 melds & rank order — < 60 ops!).
    if (lane < kPlayers) {
        const int opp = lane;
        u64 g = k.own_disc_mask[opp];
        const bool r_or_d =
            (((k.flags0 >> static_cast<u32>(opp)) | (k.flags0 >> static_cast<u32>(4 + opp))) &
             1U) != 0U;
        const int rpos = static_cast<int>(post.riichi_disc_pos[opp]);
        if (r_or_d && rpos > 0) {
            for (int p = 0; p < kPlayers; ++p) {
                const int dcnt = static_cast<int>(k.discard_counts[p]);
                for (int s = 0; s < dcnt && s < kMaxRiverTiles; ++s) {
                    if (static_cast<int>(post.discard_pos[p * kMaxRiverTiles + s]) > rpos) {
                        const u16 e = p1.view.river[p * kMaxRiverTiles + s];
                        if (e != kEmptyRiver) {
                            const int f = tile_face(static_cast<int>(e & kRiverTileMask));
                            if (f >= 0 && f < kTileTypes) {
                                g |= 1ULL << static_cast<u32>(f);
                            }
                        }
                    }
                }
            }
        }
        k.genbutsu[opp] = g;
    }
    if (lane == 0) {
        for (int p = 0; p < kPlayers; ++p) {
            k.pub_red_mask |= post.river_pub_red[p];
        }
        const int rw = (static_cast<int>(k.round) / 4) % 4;
        for (int seat = 0; seat < kPlayers; ++seat) {
            int open_cnt = 0;
            bool all_simple = true;
            u32 suit_m = 0U;
            for (int slot = 0; slot < kMaxMelds; ++slot) {
                const int idx = seat * 4 + slot;
                const u8 mf = post.meld_flags[idx];
                if ((mf & 1U) != 0U) {
                    continue;
                }
                const bool chi = (mf & 2U) != 0U;
                const bool pon = (mf & 4U) != 0U;
                const bool okan = (mf & 8U) != 0U;
                const bool ankan = (mf & 16U) != 0U;
                const bool kakan = (mf & 32U) != 0U;
                const bool cred = (mf & 64U) != 0U;
                const bool tred = (mf & 128U) != 0U;
                const int mt = static_cast<int>(post.meld_target[idx]);
                const int mlow = static_cast<int>(post.meld_low[idx]);
                const int cidx = static_cast<int>(post.meld_chi_idx[idx]);
                const int cnt = (chi || pon) ? 3 : 4;
                const int src_abs =
                    ankan ? kAbsentSeat : ((seat + static_cast<int>(post.meld_src[idx])) & 3);
                const u8 call_p = post.meld_call[idx];
                const bool c_drawn = post.meld_called_drawn[idx] != 0U;
                k.ankan_cnt[seat] += ankan ? 1U : 0U;
                open_cnt += ankan ? 0 : 1;
                if (!chi && mt >= 27) {
                    const int w = mt - 27;
                    if (mt >= 31 || w == rw || w == static_cast<int>(k.seat_wind[seat])) {
                        k.seat_flags[seat] |= 32U;
                    }
                }
                for (int ts = 0; ts < cnt; ++ts) {
                    const int f = chi ? (mlow + ts) : mt;
                    if (f < 0 || f >= kTileTypes) {
                        continue;
                    }
                    ++p1.u_hist.pub_cnt[f];
                    k.meld_cnt_packed[f] =
                        static_cast<u16>(k.meld_cnt_packed[f] + (1U << static_cast<u32>(seat * 3)));
                    k.doras_owned[seat] = static_cast<u8>(k.doras_owned[seat] + k.dora_mult[f]);
                    const bool rslot = chi ? is_five_face(f) : (ankan || tred ? ts == 0 : ts == 1);
                    if (cred && rslot) {
                        if (f < 27) {
                            k.pub_red_mask |= static_cast<u8>(1U << static_cast<u32>(f / 9));
                        }
                        ++k.doras_owned[seat];
                        ++k.aka_owned[seat];
                    }
                    u16 ff = static_cast<u16>(chi ? 1U : (pon ? 2U : ((okan || kakan) ? 4U : 8U)));
                    const bool is_called = chi ? (ts == cidx) : (!ankan && ts == 0);
                    if (is_called) {
                        ff |= 16U;
                        if (c_drawn) {
                            ff |= 32U;
                        }
                        if (src_abs < kPlayers) {
                            ff |= static_cast<u16>(1U << static_cast<u32>(6 + src_abs));
                        }
                    }
                    k.meld_face_flags[f] |= ff;
                    if (call_p > k.meld_max_call_pos[f]) {
                        k.meld_max_call_pos[f] = call_p;
                    }
                    if (!ankan) {
                        all_simple = all_simple && is_tanyao_tile(f);
                        if (f < 27) {
                            suit_m |= 1U << static_cast<u32>(f / 9);
                        }
                    }
                }
            }
            if (open_cnt > 0 && all_simple) {
                k.seat_flags[seat] |= 16U;
            }
            if (open_cnt > 0 && suit_m != 0U && (suit_m & (suit_m - 1U)) == 0U) {
                k.seat_flags[seat] |= 64U;
            }
        }
        // Rank order (Kamicha init_wind tie-break).
        for (int i = 0; i < kPlayers; ++i) {
            k.order[i] = static_cast<u8>(i);
        }
        for (int i = 1; i < kPlayers; ++i) {
            const u8 key = k.order[i];
            int j = i - 1;
            while (j >= 0) {
                const u8 pr = k.order[j];
                const bool bef = k.score[key] > k.score[pr] ||
                    (k.score[key] == k.score[pr] && k.init_wind[key] < k.init_wind[pr]);
                if (!bef) {
                    break;
                }
                k.order[j + 1] = pr;
                --j;
            }
            k.order[j + 1] = key;
        }
        for (int r = 0; r < kPlayers; ++r) {
            k.rank_of[k.order[r]] = static_cast<u8>(r + 1);
        }
    }
    __syncwarp();

    // Finalize tiles_seen, doras_seen, actor doras_owned, genbutsu_in_hand.
    const bool pub_v = (k.flags & kKfPubView) != 0U;
    int d_seen_part = 0;
    int a_dora_part = 0;
    int gh0 = 0, gh1 = 0, gh2 = 0, gh3 = 0;
    for (int f = lane; f < kTileTypes; f += 32) {
        const int hc = pub_v ? 0 : static_cast<int>(k.hand[f]);
        const int seen = hc + static_cast<int>(p1.u_hist.pub_cnt[f]);
        const int cl = seen > 4 ? 4 : seen;
        k.tiles_seen[f] = static_cast<u8>(cl);
        d_seen_part += cl * static_cast<int>(k.dora_mult[f]);
        a_dora_part += hc * static_cast<int>(k.dora_mult[f]);
        const u64 bit = 1ULL << static_cast<u32>(f);
        gh0 += (k.genbutsu[0] & bit) != 0ULL ? hc : 0;
        gh1 += (k.genbutsu[1] & bit) != 0ULL ? hc : 0;
        gh2 += (k.genbutsu[2] & bit) != 0ULL ? hc : 0;
        gh3 += (k.genbutsu[3] & bit) != 0ULL ? hc : 0;
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        d_seen_part += __shfl_xor_sync(fast::kFullWarp, d_seen_part, off);
        a_dora_part += __shfl_xor_sync(fast::kFullWarp, a_dora_part, off);
        gh0 += __shfl_xor_sync(fast::kFullWarp, gh0, off);
        gh1 += __shfl_xor_sync(fast::kFullWarp, gh1, off);
        gh2 += __shfl_xor_sync(fast::kFullWarp, gh2, off);
        gh3 += __shfl_xor_sync(fast::kFullWarp, gh3, off);
    }
    if (lane == 0) {
        const u32 own_rm = pub_v ? 0U : static_cast<u32>(k.own_red_mask);
        const int r_seen = __popc(own_rm | static_cast<u32>(k.pub_red_mask));
        const int r_own = __popc(own_rm);
        k.doras_seen = static_cast<u8>(d_seen_part + r_seen);
        k.doras_owned[k.cur] =
            static_cast<u8>(static_cast<int>(k.doras_owned[k.cur]) + a_dora_part + r_own);
        k.aka_owned[k.cur] = static_cast<u8>(static_cast<int>(k.aka_owned[k.cur]) + r_own);
        k.genbutsu_in_hand[0] = static_cast<u8>(gh0);
        k.genbutsu_in_hand[1] = static_cast<u8>(gh1);
        k.genbutsu_in_hand[2] = static_cast<u8>(gh2);
        k.genbutsu_in_hand[3] = static_cast<u8>(gh3);
    }
    __syncwarp();  // Phase 1 finished; union switches to Phase 2!

    const ShantenOutV71& sh = shanten_in[game];
    // Build v7.1 legal action bitmask (128 bits: 0..86 without 72 + fused 87..124).
    const bool active = (k.flags & kKfActive) != 0U;
    const bool expand_rii = active && kept_legal_v71(k, kActionRiichi);
    const u32 m0 = k.legal[0];
    const u32 m1 = k.legal[1];
    const u32 m2 = (k.legal[2] & 0x7FFFFFU) & ~(1U << static_cast<u32>(kActionRiichi - 64));
    u32 r0 = 0U;  // fused 87..118 (t37 = 0..31)
    u32 r1 = 0U;  // fused 119..124 (t37 = 32..36, 124=tsumo)
    if (expand_rii) {
        const int t0 = lane;
        const bool ok0 = kept_legal_v71(k, t0) &&
            ((sh.riichi_tenpai_mask >> static_cast<u32>(tile_face(t0))) & 1ULL) != 0ULL;
        r0 = __ballot_sync(fast::kFullWarp, ok0);
        bool ok1 = false;
        if (lane < 5) {
            const int t37 = 32 + lane;
            ok1 = kept_legal_v71(k, t37) &&
                ((sh.riichi_tenpai_mask >> static_cast<u32>(tile_face(t37))) & 1ULL) != 0ULL;
        } else if (lane == 5) {
            const int ld = static_cast<int>(k.last_draw);
            ok1 = kept_legal_v71(k, kActionTsumogiri) && ld >= 0 && ld < kTileTypesWithRed &&
                ((sh.riichi_tenpai_mask >> static_cast<u32>(tile_face(ld))) & 1ULL) != 0ULL;
        }
        r1 = __ballot_sync(fast::kFullWarp, ok1);
    }
    if (lane == 0 && !pub_v && ((r0 | r1) != 0U)) {
        k.rule_bits |= 32U;
    }
    __syncwarp();

    if constexpr (kCompact) {
        if (lane == 0) {
            const u32 lcnt =
                static_cast<u32>(__popc(m0) + __popc(m1) + __popc(m2) + __popc(r0) + __popc(r1));
            const u32 dec_idx = atomicAdd(archive.d_dec_cursor, 1U);
            const u32 act_off = atomicAdd(archive.d_act_cursor, lcnt);
            if (archive.d_turn_active != nullptr) {
                atomicAdd(archive.d_turn_active, 1U);
            }
            ws.u.p2.comp_dec_idx = dec_idx;
            ws.u.p2.comp_act_off = act_off;
            ws.u.p2.comp_legal_cnt = lcnt;
            if (archive.turn_dec_map != nullptr) {
                archive.turn_dec_map[game] =
                    (dec_idx < archive.cap_dec && act_off + lcnt <= archive.cap_act)
                    ? static_cast<std::int32_t>(dec_idx)
                    : -1;
            }
            if (dec_idx < archive.cap_dec && act_off + lcnt <= archive.cap_act) {
                archive.offsets[dec_idx] = act_off;
                archive.legal_count[dec_idx] = static_cast<u8>(lcnt);
                if (archive.slot != nullptr) {
                    archive.slot[dec_idx] = static_cast<u16>(game);
                }
                if (archive.seat != nullptr) {
                    archive.seat[dec_idx] = static_cast<u8>(k.cur);
                }
                if (archive.round_id != nullptr) {
                    archive.round_id[dec_idx] = static_cast<u8>(k.round);
                }
                if (archive.step_flags != nullptr) {
                    const u8 rstart = (k.cur_step == 0U) ? 1U : 0U;
                    const u8 rdecl =
                        (((k.flags0 >> static_cast<u32>(4 + k.cur)) & 1U) != 0U) ? 2U : 0U;
                    const u32 r_any = (k.flags0 | (k.flags0 >> 4U)) & 0xFU;
                    const u8 opp_r = ((r_any & ~(1U << static_cast<u32>(k.cur))) != 0U) ? 4U : 0U;
                    archive.step_flags[dec_idx] = static_cast<u8>(rstart | rdecl | opp_r);
                }
            }
        }
        __syncwarp();
        if (ws.u.p2.comp_dec_idx >= archive.cap_dec ||
            ws.u.p2.comp_act_off + ws.u.p2.comp_legal_cnt > archive.cap_act) {
            return;
        }
    }

    // Phase 2: 8x33 SMEM staging for [39, 64] BF16 token writeout (312 x uint4).
    auto* tok_dst = reinterpret_cast<uint4*>(
        (kCompact ? archive.tokens : dense.tokens_bf16) +
        static_cast<std::size_t>(kCompact ? ws.u.p2.comp_dec_idx : static_cast<u32>(game)) *
            static_cast<std::size_t>(kTokenFloatsV71)
    );
#pragma unroll 1
    for (int base = 0; base < 32; base += 8) {
        const int r = lane >> 2;
        const int q = lane & 3;
        encode_tile_quarter(k, sh, base + r, q, reinterpret_cast<u16*>(ws.u.p2.tok_u32[r]));
        __syncwarp();
        for (int i = lane; i < 64; i += 32) {
            const int row = i >> 3;
            const int c = (i & 7) * 4;
            __stcs(
                &tok_dst[base * 8 + i],
                make_uint4(
                    ws.u.p2.tok_u32[row][c + 0],
                    ws.u.p2.tok_u32[row][c + 1],
                    ws.u.p2.tok_u32[row][c + 2],
                    ws.u.p2.tok_u32[row][c + 3]
                )
            );
        }
        __syncwarp();
    }
    if (lane < 8) {
        const int r = lane >> 2;
        encode_tile_quarter(k, sh, 32 + r, lane & 3, reinterpret_cast<u16*>(ws.u.p2.tok_u32[r]));
    } else if (lane < 24) {
        const int t = lane - 8;
        const int rel = t >> 2;
        encode_seat_quarter(k, rel, t & 3, reinterpret_cast<u16*>(ws.u.p2.tok_u32[2 + rel]));
    } else if (lane < 28) {
        encode_match_quarter(k, sh, lane - 24, reinterpret_cast<u16*>(ws.u.p2.tok_u32[6]));
    }
    __syncwarp();
    for (int i = lane; i < 56; i += 32) {
        const int row = i >> 3;
        const int c = (i & 7) * 4;
        __stcs(
            &tok_dst[256 + i],
            make_uint4(
                ws.u.p2.tok_u32[row][c + 0],
                ws.u.p2.tok_u32[row][c + 1],
                ws.u.p2.tok_u32[row][c + 2],
                ws.u.p2.tok_u32[row][c + 3]
            )
        );
    }
    __syncwarp();

    // Phase 3: v7.1 action descriptors (compact CSR or dense [125, 16] i8).
    if constexpr (kCompact) {
        auto* sh_leg = reinterpret_cast<u8*>(ws.u.p2.tok_u32);
        const u32 c0 = static_cast<u32>(__popc(m0));
        const u32 c1 = static_cast<u32>(__popc(m1));
        const u32 c2 = static_cast<u32>(__popc(m2));
        const u32 c3 = static_cast<u32>(__popc(r0));
        if (((m0 >> static_cast<u32>(lane)) & 1U) != 0U) {
            sh_leg[__popc(m0 & lt_mask)] = static_cast<u8>(lane);
        }
        if (((m1 >> static_cast<u32>(lane)) & 1U) != 0U) {
            sh_leg[c0 + static_cast<u32>(__popc(m1 & lt_mask))] = static_cast<u8>(32 + lane);
        }
        if (lane < (kMaxActions - 64) && (((m2 >> static_cast<u32>(lane)) & 1U) != 0U)) {
            sh_leg[c0 + c1 + static_cast<u32>(__popc(m2 & lt_mask))] = static_cast<u8>(64 + lane);
        }
        if (((r0 >> static_cast<u32>(lane)) & 1U) != 0U) {
            sh_leg[c0 + c1 + c2 + static_cast<u32>(__popc(r0 & lt_mask))] =
                static_cast<u8>(kActionRiichiDiscardFirst + lane);
        }
        if (lane < 6 && (((r1 >> static_cast<u32>(lane)) & 1U) != 0U)) {
            sh_leg[c0 + c1 + c2 + c3 + static_cast<u32>(__popc(r1 & lt_mask))] =
                static_cast<u8>(kActionRiichiDiscardFirst + 32 + lane);
        }
        __syncwarp();
        auto* dst_u4 = reinterpret_cast<uint4*>(
            archive.desc_i8 + static_cast<std::size_t>(ws.u.p2.comp_act_off) * 16U
        );
        u64 touched = (1ULL << 34U) | (1ULL << 38U);
        for (u32 idx = static_cast<u32>(lane); idx < ws.u.p2.comp_legal_cnt; idx += 32U) {
            dst_u4[idx] = encode_v71_desc_u4(k, static_cast<int>(sh_leg[idx]), touched);
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            touched |= __shfl_xor_sync(fast::kFullWarp, touched, off);
        }
        if (lane == 0 && archive.max_readout != nullptr) {
            archive.max_readout[ws.u.p2.comp_dec_idx] = static_cast<u8>(__popcll(touched));
        }
    } else if (dense.desc_i8 != nullptr) {
        auto* dst_u4 = reinterpret_cast<uint4*>(
            dense.desc_i8 +
            static_cast<std::size_t>(game) * static_cast<std::size_t>(kActionDescriptorIntsV71)
        );
        const uint4 ill = make_uint4(0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU);
        u64 dummy = 0ULL;
        for (int act = lane; act < kNumActionsV71; act += 32) {
            bool leg = false;
            if (act < 32) {
                leg = ((m0 >> static_cast<u32>(act)) & 1U) != 0U;
            } else if (act < 64) {
                leg = ((m1 >> static_cast<u32>(act - 32)) & 1U) != 0U;
            } else if (act < kMaxActions) {
                leg = ((m2 >> static_cast<u32>(act - 64)) & 1U) != 0U;
            } else if (act < kActionRiichiDiscardFirst + 32) {
                leg = ((r0 >> static_cast<u32>(act - kActionRiichiDiscardFirst)) & 1U) != 0U;
            } else {
                leg = ((r1 >> static_cast<u32>(act - kActionRiichiDiscardFirst - 32)) & 1U) != 0U;
            }
            dst_u4[act] = leg ? encode_v71_desc_u4(k, act, dummy) : ill;
        }
    }
}

}  // namespace

void launch_packet_v71_core_compact_fast(
    const fast::DeviceBatch& batch,
    const ShantenOutV71* shanten_in,
    const CompactArchiveViews& archive,
    const RuleConfig& rules,
    const u8* public_view_mask,
    void* stream
) {
    const unsigned int blocks = (static_cast<unsigned int>(batch.games) +
                                 static_cast<unsigned int>(kCoreWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kCoreWarpsPerBlock);
    if (blocks == 0U) {
        return;
    }
    packet_v71_core_kernel<CoreFastLoader, true>
        <<<blocks, kCoreBlockThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            CoreFastLoader{batch},
            shanten_in,
            archive,
            PacketV71DenseViews{},
            rules,
            public_view_mask,
            batch.games
        );
}

void launch_packet_v71_core_dense_fast(
    const fast::DeviceBatch& batch,
    const ShantenOutV71* shanten_in,
    const PacketV71DenseViews& views,
    const RuleConfig& rules,
    void* stream
) {
    const unsigned int blocks = (static_cast<unsigned int>(batch.games) +
                                 static_cast<unsigned int>(kCoreWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kCoreWarpsPerBlock);
    if (blocks == 0U) {
        return;
    }
    packet_v71_core_kernel<CoreFastLoader, false>
        <<<blocks, kCoreBlockThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            CoreFastLoader{batch},
            shanten_in,
            CompactArchiveViews{},
            views,
            rules,
            views.public_view_mask,
            batch.games
        );
}

void launch_packet_v71_core_dense_state(
    const State* states,
    int games,
    const ShantenOutV71* shanten_in,
    const PacketV71DenseViews& views,
    const RuleConfig& rules,
    void* stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(games) + static_cast<unsigned int>(kCoreWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kCoreWarpsPerBlock);
    if (blocks == 0U) {
        return;
    }
    packet_v71_core_kernel<CoreStateLoader, false>
        <<<blocks, kCoreBlockThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            CoreStateLoader{states},
            shanten_in,
            CompactArchiveViews{},
            views,
            rules,
            views.public_view_mask,
            games
        );
}

}  // namespace mahcu::cuda_detail
