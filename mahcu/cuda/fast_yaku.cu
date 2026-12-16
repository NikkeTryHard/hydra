// Native zero-spill commit for the discard that needs the yaku look-ahead.
//
// The hot kernel cannot judge yaku in registers, so every discard where an
// opponent could ron the tile or the next seat could tsumo the next tile hands
// this transition to a native kernel instead of replaying the reference cold
// kernel, which would mean a full State unpack, one call to discard() and draw(),
// and a repack.
//
// This kernel reproduces discard<true>() followed by either draw() or the claim
// window's `claims_open_to()` exactly, including the ron/PON/side-CHI claim
// legality, the furiten-by-pass update, and the multi-ron nearest-seat rule,
// so a claim is no longer bounced to the cold path. Only the shapes the SWAR
// wait mask cannot model (thirteen orphans, riichi next seat, wall/kan
// transitions) fall back to `kColdFullStep`.
//
// The state it produces is bit-for-bit the reference sequence:
//   - the river/history/hand/can_win/furiten/ippatsu/nagashi fields,
//   - the lazy yaku look-ahead slots the reference stores in `ColdMeta`,
//   - `yaku_stale` plus the (discard, next-draw) faces, so an unpack with
//     `materialize_yaku` reproduces the full non-lazy judgement for every seat
//     exactly like the hot inline path does,
//   - the next decision's `mask_after_draw` row (or the claim rows plus
//     `kClaimPassBit` on the winning claimant), its env mask and the claim
//     scratch words the hot kernel continues from.
// The `hand37`, `melds` and dora rows live in shared memory, so the yaku judge
// never allocates local storage and the kernel keeps a zero-byte stack frame.
#include <cuda_runtime.h>

#include "fast_hand.hpp"
#include "fast_sh_hand.hpp"
#include "fast_state.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/evaluate.hpp"
#include "packet.hpp"

namespace mahcu::fast {

namespace {

constexpr unsigned int kYakuBlockThreads = kShHandThreads;
// 37 faces plus padding keeps each row 8-byte aligned in shared memory.
constexpr int kHand37Slots = 40;

// Shared footprint: 4 KB of transposed hand words, 4.35 KB of dora rows,
// 2.5 KB of the judged hand and 0.5 KB of melds. 8 blocks fit in the 100 KB
// carveout, giving 16 resident warps per SM.
struct YakuShared {
    u32 h[16][kYakuBlockThreads];
    i8 dora[kYakuBlockThreads][2][kTileTypes];
    i8 hand37[kYakuBlockThreads][kHand37Slots];
    u16 melds[kYakuBlockThreads][kMaxMelds];
};

constexpr int kTsumoBit = kActionTsumo - 64;
// Action-bit space of the env mask (`m2`), i.e. action - 64.
constexpr u32 kEnvRonBit = 1U << (kActionRon - 64);
constexpr u32 kEnvPonKanWord =
    (1U << (kActionPon - 64)) | (1U << (kActionPonRed - 64)) | (1U << (kActionOpenKan - 64));
constexpr u32 kEnvChiWord = (1U << (kActionChiL - 64)) * ((1U << 6U) - 1U);

// Expand the packed count words into the reference 37-face red-aware hand,
// hand_with_red.
__device__ __forceinline__ void expand_hand37(i8* out, u32 hm, u32 hp, u32 hs, u32 hz) {
#pragma unroll
    for (int r = 0; r < 9; ++r) {
        const u32 shift = static_cast<u32>(r * 3);
        out[r] = static_cast<i8>((hm >> shift) & 7U);
        out[9 + r] = static_cast<i8>((hp >> shift) & 7U);
        out[18 + r] = static_cast<i8>((hs >> shift) & 7U);
    }
#pragma unroll
    for (int h = 0; h < 7; ++h) {
        out[27 + h] = static_cast<i8>((hz >> static_cast<u32>(h * 3)) & 7U);
    }
    const i8 red_m = static_cast<i8>((hz >> 21U) & 1U);
    const i8 red_p = static_cast<i8>((hz >> 22U) & 1U);
    const i8 red_s = static_cast<i8>((hz >> 23U) & 1U);
    out[34] = red_m;
    out[35] = red_p;
    out[36] = red_s;
    out[4] = static_cast<i8>(out[4] - red_m);
    out[13] = static_cast<i8>(out[13] - red_p);
    out[22] = static_cast<i8>(out[22] - red_s);
}

// One `judge_hand` call with the hand, melds and dora rows staged in shared
// memory. `dora` points into `sh.dora[tid]` and is already selected for the
// seat's riichi state.
__device__ __forceinline__ YakuValue judge_shared(
    const Tables& tables,
    YakuShared& sh,
    int tid,
    const DeviceBatch& batch,
    int lane,
    int player,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    int n_meld,
    int last_tile,
    bool riichi,
    bool is_ron,
    int prevalent_wind,
    int seat_wind,
    const i8* dora,
    bool use_red_fives,
    bool enable_single_double_yakuman
) {
    i8* const hand37 = sh.hand37[tid];
    expand_hand37(hand37, hm, hp, hs, hz);
    u16* const staged = sh.melds[tid];
#pragma unroll
    for (int m = 0; m < kMaxMelds; ++m) {
        // Meld words live one AoSoA field apart, not one element apart.
        staged[m] = batch.melds[aosoa_idx(lane, 16, player * kMaxMelds + m)];
    }
    return yaku_evaluate(
        tables,
        hand37,
        staged,
        n_meld,
        last_tile,
        riichi,
        is_ron,
        prevalent_wind,
        seat_wind,
        dora,
        use_red_fives,
        nullptr,
        enable_single_double_yakuman
    );
}

__device__ __forceinline__ bool cw_has_type(u32 lo, u32 hi2, int type) {
    if (type < 32) {
        return ((lo >> static_cast<u32>(type)) & 1U) != 0U;
    }
    return ((hi2 >> static_cast<u32>(type - 32)) & 1U) != 0U;
}

// Writes one 96-bit legal row in action-bit space. Claim-only rows shift the
// result of get_claim left by 10, because action 74 is bit 10 of the third word.
__device__ __forceinline__ void write_mask_row(
    const DeviceBatch& batch,
    int lane,
    int player,
    u32 m0,
    u32 m1,
    u32 m2
) {
    u32* const row = batch.pmask + aosoa_idx(lane, 12, player * 3);
    row[0] = m0;
    row[32] = m1;
    row[64] = m2;
}

__device__ __forceinline__ int claim_priority_of(u32 c) {
    if ((c & kClaimRonBit) != 0U) {
        return 3;
    }
    if ((c & kClaimOpenKanBit) != 0U) {
        return 2;
    }
    if ((c & (kClaimPonBit | kClaimPonRedBit)) != 0U) {
        return 1;
    }
    if ((c & kClaimChiBits) != 0U) {
        return 0;
    }
    return -1;
}

// `next_meld_player`: RON, then OPEN_KAN, then PON, then CHI, ties broken by the
// nearest seat after the discarder (the multi-ron rule).
__device__ __forceinline__ int next_meld_with_ron(u32 claim_lo, u32 claim_hi, int discarded) {
    int best_p = 0;
    int best_prio = -1;
#pragma unroll
    for (int p = 0; p < kPlayers; ++p) {
        const int pr = claim_priority_of(get_claim(claim_lo, claim_hi, p));
        if (pr > best_prio) {
            best_prio = pr;
            best_p = p;
        }
    }
    int ron_count = 0;
#pragma unroll
    for (int p = 0; p < kPlayers; ++p) {
        ron_count += ((get_claim(claim_lo, claim_hi, p) & kClaimRonBit) != 0U) ? 1 : 0;
    }
    if (ron_count > 1) {
        int best_distance = 1 << 30;
#pragma unroll
        for (int p = 0; p < kPlayers; ++p) {
            if ((get_claim(claim_lo, claim_hi, p) & kClaimRonBit) == 0U) {
                continue;
            }
            const int distance = (p - discarded + kPlayers) % kPlayers;
            if (distance < best_distance) {
                best_distance = distance;
                best_p = p;
            }
        }
    }
    return best_p;
}

// `claims_open_to`: the subset of a claimant's row it may answer now. RON
// outranks every call; PON/OPEN_KAN wait for another player's RON; CHI also
// waits for PON. A RON row collapses to RON + PASS.
__device__ __forceinline__ u32 open_claims_with_ron(u32 claim_lo, u32 claim_hi, int player) {
    u32 other_ron = 0U;
    u32 other_pon = 0U;
#pragma unroll
    for (int p = 0; p < kPlayers; ++p) {
        if (p == player) {
            continue;
        }
        const u32 row = get_claim(claim_lo, claim_hi, p);
        other_ron |= row & kClaimRonBit;
        other_pon |= row & kClaimPonKanBits;
    }
    u32 out = get_claim(claim_lo, claim_hi, player);
    if (other_ron != 0U) {
        out &= ~kClaimPonKanBits;
    }
    if ((other_ron | other_pon) != 0U) {
        out &= ~kClaimChiBits;
    }
    if ((out & kClaimRonBit) != 0U) {
        out &= kClaimRonBit | kClaimPassBit;
    }
    return out;
}

template <bool kPerSeat>
__global__ __launch_bounds__(
    kYakuBlockThreads
) void fast_yaku_discard_kernel(DeviceBatch batch, Tables tables, EngineConfig config) {
    __shared__ YakuShared sh;
    const int tid = static_cast<int>(threadIdx.x);
    const u32 count = *batch.yaku_count;
    const u32 chunk = (count + gridDim.x - 1U) / gridDim.x;
    const u32 start = blockIdx.x * chunk;
    const u32 end = (start + chunk < count) ? (start + chunk) : count;
    const bool use_red = config.rules.use_red_fives;
    const bool allow_special = config.rules.enable_special_abortive_draw;
    const bool single_double_ym = config.rules.enable_single_double_yakuman;

    for (u32 idx = start + static_cast<u32>(tid); idx < end;
         idx += static_cast<u32>(kYakuBlockThreads)) {
        const int lane = batch.yaku_queue[idx];
        auto hidx = [lane](int f) -> u32 {
            return aosoa_idx(lane, kHotWords, f);
        };
        u32* const hot = batch.hot;

        u32 dmeta = hot[hidx(kDiscAndMeta)];
        if (((dmeta >> 29U) & 7U) != kColdYakuDiscard) {
            continue;
        }
        // A bail-out moves the lane into the shared cold queue; this kernel's
        // queue never holds it, so the reference cold step must see it there.
        auto bounce = [&]() {
            hot[hidx(kDiscAndMeta)] = (dmeta & ~(7U << 29U)) | (kColdFullStep << 29U);
            const u32 pos = atomicAdd(batch.cold_count, 1U);
            batch.cold_queue[pos] = lane;
        };

        const u32 cold_act = hot[hidx(kColdAction)];
        const int action = static_cast<int>(cold_act & 0xFFU) - 1;
        u32 flags0 = hot[hidx(kFlags0)];
        u32 flags1 = hot[hidx(kFlags1)];
        u32 rpack = hot[hidx(kRoundPack)];
        const u32 hi_entry = hot[hidx(kHiMasksAndYaku)];
        const int cur = static_cast<int>((flags1 >> 8U) & 3U);
        const int N = static_cast<int>(static_cast<i8>(rpack & 0xFFU));
        const int L = static_cast<int>(static_cast<i8>((rpack >> 8U) & 0xFFU));
        const u32 round_step = (rpack >> 16U) & 0xFFU;
        const bool is_tsumogiri = (action == kActionTsumogiri);
        const int last_draw = static_cast<int>((flags1 >> 15U) & 0x3FU) - 1;
        const int tile = is_tsumogiri ? last_draw : action;
        const u32 dcnt_cur = (dmeta >> static_cast<u32>(cur * 5)) & 0x1FU;
        const u32 riichi_bits = flags0 & 0xFU;
        const int left = (cur + 1) & 3;
        ColdMeta& cm = batch.cold[lane];

#pragma unroll
        for (int f = 0; f < 16; ++f) {
            sh.h[f][tid] = hot[hidx(kHandM0 + f)];
        }
        const u32 total_n_kan = ((sh.h[12][tid] >> 27U) & 7U) + ((sh.h[13][tid] >> 27U) & 7U) +
            ((sh.h[14][tid] >> 27U) & 7U) + ((sh.h[15][tid] >> 27U) & 7U);
        const u32 total_melds = ((sh.h[12][tid] >> 24U) & 7U) + ((sh.h[13][tid] >> 24U) & 7U) +
            ((sh.h[14][tid] >> 24U) & 7U) + ((sh.h[15][tid] >> 24U) & 7U);

        // Envelope: everything the hot kernel already excluded, plus the
        // conditions only this transition can see (riichi next seat, wall
        // advance, pending kan dora, transient round flags).
        const bool outside = (tile < 0) || (tile >= kTileTypesWithRed) || (N < L) ||
            ((flags1 >> 30U) & 1U) != 0U || ((flags1 >> 29U) & 1U) != 0U ||
            ((flags1 >> 28U) & 1U) != 0U || ((flags1 >> 27U) & 1U) != 0U ||
            ((flags1 >> 31U) & 1U) != 0U || ((flags0 >> 4U) & 0xFU) != 0U ||
            ((flags1 >> 4U) & 0xFU) != 0U || ((rpack >> 24U) & 7U) < total_n_kan ||
            (rpack & ((1U << 27U) | (1U << 28U) | (1U << 29U))) != 0U ||
            round_step >= static_cast<u32>(kActionHistoryLength - 1) ||
            dcnt_cur >= static_cast<u32>(kMaxRiverTiles) ||
            ((riichi_bits >> static_cast<u32>(left)) & 1U) != 0U;
        if (outside) {
            bounce();
            continue;
        }

        // Hand update: the discarder's own 13-tile hand, and the thirteen
        // orphans shape (which the SWAR wait mask cannot model).
        sh_sub_face(sh.h, cur, tid, tile, 1);
        const u32 chm = sh.h[cur][tid];
        const u32 chp = sh.h[4 + cur][tid];
        const u32 chs = sh.h[8 + cur][tid];
        const u32 chz = sh.h[12 + cur][tid];
        // A hand with a meld can never be thirteen orphans, so the SWAR mask
        // is exact there even when every suit tile is a terminal.
        if (((chz >> 24U) & 7U) == 0U && fast_kokushi_candidate(chm, chp, chs)) {
            bounce();
            continue;
        }
        const u64 cw_cur = fast_can_win_mask(tables, chm, chp, chs, chz);

        const int ttype = fast_tile_type(tile);
        const int tgroup = fast_tile_group(ttype);
        const int trank = ttype - tgroup * 9;
        const u32 ttype_bit = 1U << static_cast<u32>(ttype & 31);
        int next_tile = 0;
        if constexpr (kPerSeat) {
            const u8* const dk_peek = batch.deck + deck_idx(lane, 0);
            const int dealer_peek = static_cast<int>((flags1 >> 10U) & 3U);
            const int next_ix =
                peek_seat_draw_ix(dk_peek, dk_peek + kDeckSeatCntOff, dealer_peek, left);
            next_tile = static_cast<int>(dk_peek[next_ix]);
        } else {
            next_tile = static_cast<int>(__ldg(batch.deck + deck_idx(lane, N)));
        }
        const int ntype = fast_tile_type(next_tile);

        // Wait masks read from the entry image, before any field is rewritten:
        // every seat but the discarder waits on the discarded type, and the
        // next seat waits on the tile it is about to draw.
        u32 ron_waits = 0U;
#pragma unroll
        for (int p = 0; p < kPlayers; ++p) {
            if (p == cur) {
                continue;
            }
            const u32 hi2 = (hi_entry >> static_cast<u32>(p * 2)) & 3U;
            if (cw_has_type(hot[hidx(kCanWinLo0 + p)], hi2, ttype)) {
                ron_waits |= 1U << static_cast<u32>(p);
            }
        }
        const bool can_tsumo = cw_has_type(
            hot[hidx(kCanWinLo0 + left)],
            (hi_entry >> static_cast<u32>(left * 2)) & 3U,
            ntype
        );

        // Dora rows: slot 0 is the plain indicator set, slot 1 folds the ura
        // indicators in, which is exactly `select_dora` for a riichi seat.
        i8* const dora0 = sh.dora[tid][0];
        i8* const dora1 = sh.dora[tid][1];
#pragma unroll
        for (int t = 0; t < kTileTypes; ++t) {
            dora0[t] = 0;
            dora1[t] = 0;
        }
#pragma unroll
        for (int i = 0; i < kMaxDoraIndicators; ++i) {
            const int ind = static_cast<int>(cm.dora_indicators[i]);
            if (ind >= 0) {
                dora0[dora_of_indicator(to_tile_type(ind))] += 1;
            }
            const int ura = static_cast<int>(cm.ura_dora_indicators[i]);
            if (ura >= 0 && config.rules.enable_ura_dora) {
                dora1[dora_of_indicator(to_tile_type(ura))] += 1;
            }
        }
#pragma unroll
        for (int t = 0; t < kTileTypes; ++t) {
            dora1[t] = static_cast<i8>(dora1[t] + dora0[t]);
        }
        const int prevalent_wind = static_cast<int>(cm.round) / kPlayers;

// Lazy yaku look-ahead: the reference `discard<true>()` rewrites all
// eight slots, judges the ron for every seat waiting on the discarded
// type, and the tsumo for the next seat on the tile it will draw.
#pragma unroll
        for (int p = 0; p < kPlayers; ++p) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                cm.has_yaku[p][c] = 0U;
                cm.fan[p][c] = 0;
                cm.fu[p][c] = 0;
            }
        }
        u32 ron_bits = 0U;
#pragma unroll 1
        for (int p = 0; p < kPlayers; ++p) {
            if (((ron_waits >> static_cast<u32>(p)) & 1U) == 0U) {
                continue;
            }
            const bool riichi_p = ((riichi_bits >> static_cast<u32>(p)) & 1U) != 0U;
            const int n_meld = static_cast<int>((sh.h[12 + p][tid] >> 24U) & 7U);
            const YakuValue v = judge_shared(
                tables,
                sh,
                tid,
                batch,
                lane,
                p,
                sh.h[p][tid],
                sh.h[4 + p][tid],
                sh.h[8 + p][tid],
                sh.h[12 + p][tid],
                n_meld,
                tile,
                riichi_p,
                true,
                prevalent_wind,
                static_cast<int>(cm.seat_wind[p]),
                riichi_p ? dora1 : dora0,
                use_red,
                single_double_ym
            );
            cm.has_yaku[p][0] = v.has_yaku ? 1U : 0U;
            cm.fan[p][0] = v.fan;
            cm.fu[p][0] = v.fu;
            const bool furiten =
                (((flags0 >> static_cast<u32>(16 + p)) | (flags0 >> static_cast<u32>(20 + p))) &
                 1U) != 0U;
            // `mask_after_discard_no_chi`: ron needs yaku (the abortive haitei
            // case cannot occur here) and a non-furiten seat.
            if (v.has_yaku && !furiten) {
                ron_bits |= 1U << static_cast<u32>(p);
            }
        }

        bool tsumo_yaku = false;
        if (can_tsumo) {
            const bool riichi_l = ((riichi_bits >> static_cast<u32>(left)) & 1U) != 0U;
            const int n_meld = static_cast<int>((sh.h[12 + left][tid] >> 24U) & 7U);
            const YakuValue v = judge_shared(
                tables,
                sh,
                tid,
                batch,
                lane,
                left,
                sh.h[left][tid],
                sh.h[4 + left][tid],
                sh.h[8 + left][tid],
                sh.h[12 + left][tid],
                n_meld,
                next_tile,
                riichi_l,
                false,
                prevalent_wind,
                static_cast<int>(cm.seat_wind[left]),
                riichi_l ? dora1 : dora0,
                use_red,
                single_double_ym
            );
            tsumo_yaku = v.has_yaku;
            cm.has_yaku[left][1] = v.has_yaku ? 1U : 0U;
            cm.fan[left][1] = v.fan;
            cm.fu[left][1] = v.fu;
        }

        // Claim rows for the discard: ron for every legal waiter, pon/open-kan
        // for any non-riichi seat holding two or more copies, chi only for the
        // next seat. This mirrors `mask_after_discard_no_chi` + `mask_for_chi`.
        const bool kan_ok = total_n_kan < static_cast<u32>(kMaxKansPerRound);
        u32 new_clo = 0U;
        u32 new_chi = 0U;
#pragma unroll 1
        for (int p = 0; p < kPlayers; ++p) {
            if (p == cur) {
                continue;
            }
            u32 c = (ron_bits >> static_cast<u32>(p)) & 1U;
            const bool riichi_p = ((riichi_bits >> static_cast<u32>(p)) & 1U) != 0U;
            if (!riichi_p) {
                const u32 folded = (sh.h[tgroup * 4 + p][tid] >> static_cast<u32>(trank * 3)) & 7U;
                if (folded >= 2U) {
                    u32 blk = folded;
                    u32 red = 0U;
                    if (tgroup < 3 && trank == 4) {
                        red = (sh.h[12 + p][tid] >> static_cast<u32>(21 + tgroup)) & 1U;
                        blk = folded - red;
                    }
                    if (blk >= 2U) {
                        c |= kClaimPonBit;
                    }
                    if (red != 0U && blk >= 1U) {
                        c |= kClaimPonRedBit;
                    }
                    // `hand_can_open_kan`: exactly three black copies, or two
                    // black plus the red copy. A four-of-a-kind is not open.
                    if (kan_ok && (folded == 3U || (red != 0U && blk == 3U))) {
                        c |= kClaimOpenKanBit;
                    }
                }
                if (p == left && tgroup < 3) {
                    c |= compute_chi_claims(sh.h, left, tid, tgroup, trank);
                }
            }
            if (c != 0U) {
                set_claim(new_clo, new_chi, p, c);
            }
        }

// A seat that completes the hand but was not offered the ron becomes
// furiten by pass. The reference sets this in `discard()`.
#pragma unroll
        for (int p = 0; p < kPlayers; ++p) {
            if (p == cur) {
                continue;
            }
            const bool completed = ((ron_waits >> static_cast<u32>(p)) & 1U) != 0U;
            const bool offered = ((ron_bits >> static_cast<u32>(p)) & 1U) != 0U;
            if (completed && !offered) {
                flags0 |= 1U << static_cast<u32>(20 + p);
            }
        }

        const bool has_claim = (new_clo | new_chi) != 0U;
        const bool haitei_new = (N == L);

        // Four-wind abortive draw: check BEFORE `if (!has_claim)` because the
        // reference (`rules.hpp:420-429`) suppresses Pon/Chi/OpenKan claims
        // (keeping Ron only) whenever all four seats' first discards are the
        // same wind. `dmeta` still holds pre-discard counts, so `cur`'s own
        // discard counts as `> 0`.
        if (allow_special && N >= kFirstDrawIndex - kPlayers && total_melds == 0U) {
            const bool all_disc = (cur == 0 || (dmeta & 0x1FU) > 0U) &&
                (cur == 1 || ((dmeta >> 5U) & 0x1FU) > 0U) &&
                (cur == 2 || ((dmeta >> 10U) & 0x1FU) > 0U) &&
                (cur == 3 || ((dmeta >> 15U) & 0x1FU) > 0U);
            if (all_disc) {
                u32 fr = hot[hidx(kFirstRiver)];
                if (dcnt_cur == 0U) {
                    const u32 shift = static_cast<u32>(cur * 8);
                    fr = (fr & ~(0xFFU << shift)) | (static_cast<u32>(tile) << shift);
                }
                const u32 f0 = fr & 0xFFU;
                if (f0 >= 27U && f0 < 31U && (((fr >> 8U) & 0xFFU) == f0) &&
                    (((fr >> 16U) & 0xFFU) == f0) && (((fr >> 24U) & 0xFFU) == f0)) {
                    bounce();
                    continue;
                }
            }
        }

        const bool concealed = ((flags0 >> static_cast<u32>(24 + left)) & 1U) != 0U;
        u32 lm = sh.h[left][tid];
        u32 lp = sh.h[4 + left][tid];
        u32 ls = sh.h[8 + left][tid];
        u32 lz = sh.h[12 + left][tid];

        // `promote_next_draw_yaku` runs in the reference `draw()` only, so a
        // claim window keeps the look-ahead tsumo in the next-draw slot.
        if (!has_claim) {
            cm.has_yaku[left][0] = cm.has_yaku[left][1];
            cm.fan[left][0] = cm.fan[left][1];
            cm.fu[left][0] = cm.fu[left][1];
        }

        u32 d0 = 0U;
        u32 d1 = 0U;
        u32 m2 = 0U;
        u32 env0 = 0U;
        u32 env1 = 0U;
        u32 env2 = 0U;
        int next_meld = 0;

        if (!has_claim) {
            // The next seat's draw becomes the new decision; its hand, wait set
            // and legal row are `draw()` + `mask_after_draw`.
            sh_add_face(sh.h, left, tid, next_tile, 1);
            lm = sh.h[left][tid];
            lp = sh.h[4 + left][tid];
            ls = sh.h[8 + left][tid];
            lz = sh.h[12 + left][tid];

            // Riichi after the draw needs `hand_can_riichi` on the 14-tile
            // hand; prove it cannot be tenpai after any discard, else defer.
            if (!haitei_new && (N - L) >= kMinLiveDrawsForRiichi && concealed &&
                ((dmeta >> static_cast<u32>(20 + left)) & 1U) != 0U) {
                if (!fast_prove_not_riichi(tables, lm, lp, ls, lz)) {
                    bounce();
                    continue;
                }
            }

            build_discard_mask37(lm, lp, ls, lz, d0, d1);
            if (next_tile >= kTileTypes || sh_face_count(sh.h, left, tid, next_tile) < 2U) {
                clear_face_from_mask37(next_tile, d0, d1);
            }
            m2 = 1U << static_cast<u32>(kActionTsumogiri - 64);
            if (!haitei_new && kan_ok) {
                u64 kan34 = static_cast<u64>(pack9_step3((lm >> 2U) & 0x01249249U)) |
                    (static_cast<u64>(pack9_step3((lp >> 2U) & 0x01249249U)) << 9U) |
                    (static_cast<u64>(pack9_step3((ls >> 2U) & 0x01249249U)) << 18U) |
                    (static_cast<u64>(pack7_step3((lz >> 2U) & 0x00049249U)) << 27U);
                if (((dmeta >> static_cast<u32>(24 + left)) & 1U) != 0U) {
                    const int mcnt = static_cast<int>((lz >> 24U) & 7U);
#pragma unroll 1
                    for (int s = 0; s < mcnt; ++s) {
                        const u16 meld = batch.melds[aosoa_idx(lane, 16, left * kMaxMelds + s)];
                        if (meld_is_pon(meld)) {
                            const int mt = meld_target_type(meld);
                            const int mg = fast_tile_group(mt);
                            const int mi = mt - mg * 9;
                            const u32 mw =
                                (mg == 0) ? lm : ((mg == 1) ? lp : ((mg == 2) ? ls : lz));
                            if (((mw >> static_cast<u32>(mi * 3)) & 7U) == 1U) {
                                kan34 |= 1ULL << static_cast<u32>(mt);
                            }
                        }
                    }
                }
                d1 |= static_cast<u32>(kan34 << 5U);
                m2 |= static_cast<u32>(kan34 >> 27U);
            }
            if (can_tsumo && (concealed || haitei_new || tsumo_yaku)) {
                m2 |= 1U << static_cast<u32>(kTsumoBit);
            }
            if (allow_special && total_melds == 0U && N >= kFirstDrawIndex - kPlayers + 1) {
                const int okinds = ((lm & 7U) != 0U ? 1 : 0) + (((lm >> 24U) & 7U) != 0U ? 1 : 0) +
                    ((lp & 7U) != 0U ? 1 : 0) + (((lp >> 24U) & 7U) != 0U ? 1 : 0) +
                    ((ls & 7U) != 0U ? 1 : 0) + (((ls >> 24U) & 7U) != 0U ? 1 : 0) +
                    popcnt32(pack7_step3((lz | (lz >> 1U) | (lz >> 2U)) & 0x00049249U));
                if (okinds >= 9) {
                    m2 |= 1U << static_cast<u32>(kActionKyuushu - 64);
                }
            }

            // `claims_open_to` for the new decision: only the other seats'
            // stale rows can narrow the fresh draw row, and that row never
            // carries a ron.
            u32 other_ron = 0U;
            u32 other_pon = 0U;
#pragma unroll
            for (int p = 0; p < kPlayers; ++p) {
                if (p == left) {
                    continue;
                }
                const u32 pm2 = batch.pmask[aosoa_idx(lane, 12, p * 3 + 2)];
                other_ron |= pm2 & kEnvRonBit;
                other_pon |= pm2 & kEnvPonKanWord;
            }
            env0 = d0;
            env1 = d1;
            env2 = m2;
            if (other_ron != 0U) {
                env2 &= ~kEnvPonKanWord;
            }
            if ((other_ron | other_pon) != 0U) {
                env2 &= ~kEnvChiWord;
            }
        } else {
            next_meld = next_meld_with_ron(new_clo, new_chi, cur);
            const u32 nm_row = get_claim(new_clo, new_chi, next_meld) | kClaimPassBit;
            set_claim(new_clo, new_chi, next_meld, nm_row);
            env2 = open_claims_with_ron(new_clo, new_chi, next_meld) << 10U;
        }

        // Commit point: nothing below this line may branch back to the cold path.
        batch.river[aosoa_idx(lane, 96, cur * kMaxRiverTiles + static_cast<int>(dcnt_cur))] =
            river_pack_discard(tile, is_tsumogiri, false);
        batch.history[aosoa_idx(lane, kActionHistoryLength, static_cast<int>(round_step))] =
            pack_history_entry(cur, tile, is_tsumogiri ? 1 : 0);
        if (dcnt_cur == 0U) {
            const u32 shift = static_cast<u32>(cur * 8);
            hot[hidx(kFirstRiver)] =
                (hot[hidx(kFirstRiver)] & ~(0xFFU << shift)) | (static_cast<u32>(tile) << shift);
        }

        hot[hidx(kHandM0 + cur)] = chm;
        hot[hidx(kHandP0 + cur)] = chp;
        hot[hidx(kHandS0 + cur)] = chs;
        hot[hidx(kHandZ0 + cur)] = chz;
        if (!has_claim) {
            hot[hidx(kHandM0 + left)] = lm;
            hot[hidx(kHandP0 + left)] = lp;
            hot[hidx(kHandS0 + left)] = ls;
            hot[hidx(kHandZ0 + left)] = lz;
        }

        hot[hidx(kCanWinLo0 + cur)] = static_cast<u32>(cw_cur);
        u32 hi_yaku = (hi_entry & ~(3U << static_cast<u32>(cur * 2))) |
            ((static_cast<u32>(cw_cur >> 32U) & 3U) << static_cast<u32>(cur * 2));

        u32 rm_lo = hot[hidx(kRiverMaskLo0 + cur)];
        u32 rm_hi = (hi_yaku >> static_cast<u32>(8 + cur * 2)) & 3U;
        rm_lo |= (ttype < 32) ? ttype_bit : 0U;
        rm_hi |= (ttype >= 32) ? ttype_bit : 0U;
        hot[hidx(kRiverMaskLo0 + cur)] = rm_lo;
        hi_yaku = (hi_yaku & ~(3U << static_cast<u32>(8 + cur * 2))) |
            (rm_hi << static_cast<u32>(8 + cur * 2));

        // furiten_by_discard follows the updated river; ippatsu ends.
        const u64 rmask = static_cast<u64>(rm_lo) | (static_cast<u64>(rm_hi) << 32U);
        const u32 fur_bit = 1U << static_cast<u32>(16 + cur);
        flags0 = (flags0 & ~fur_bit) | (((cw_cur & rmask) != 0ULL) ? fur_bit : 0U);
        flags0 &= ~(1U << static_cast<u32>(12 + cur));
        if (!has_claim) {
            // `draw()` clears furiten by pass for the new drawer, which the
            // envelope guarantees is not in riichi.
            flags0 &= ~(1U << static_cast<u32>(20 + left));
        }

        flags1 = (flags1 & ~(0x7U << 12U)) | (static_cast<u32>(cur + 1) << 12U);
        flags1 &= ~((1U << 27U) | (1U << 29U) | (1U << 31U));
        if (!is_terminal_or_honor(ttype)) {
            flags1 &= ~(1U << static_cast<u32>(cur));
        }
        if (has_claim) {
            flags1 = (flags1 & ~(0x3U << 8U)) | (static_cast<u32>(next_meld) << 8U);
            flags1 = (flags1 & ~(0x3FU << 21U)) | (static_cast<u32>(tile + 1) << 21U);
            flags1 &= ~(0x3FU << 15U);
        } else {
            flags1 = (flags1 & ~(0x3U << 8U)) | (static_cast<u32>(left) << 8U);
            flags1 = (flags1 & ~(0x3FU << 21U));
            flags1 = (flags1 & ~(0x3FU << 15U)) | (static_cast<u32>(next_tile + 1) << 15U);
            if (haitei_new) {
                flags1 |= 1U << 30U;
            } else {
                flags1 &= ~(1U << 30U);
            }
        }

        dmeta = (dmeta & ~(7U << 29U)) | (1U << 28U);
        dmeta = (dmeta & ~(0x1FU << static_cast<u32>(cur * 5))) |
            ((dcnt_cur + 1U) << static_cast<u32>(cur * 5));
        hot[hidx(kDiscAndMeta)] = dmeta;

        if (!has_claim) {
            // Only `draw()` moves the wall pointer; a claim window keeps it.
            rpack = (rpack & ~0xFFU) | static_cast<u32>(static_cast<u8>(static_cast<i8>(N - 1)));
            if constexpr (kPerSeat) {
                u8* const dk_draw = batch.deck + deck_idx(lane, 0);
                const int dealer_draw = static_cast<int>((flags1 >> 10U) & 3U);
                const int draw_ix =
                    peek_seat_draw_ix(dk_draw, dk_draw + kDeckSeatCntOff, dealer_draw, left);
                dk_draw[draw_ix] = kDrawnDeckSentinel;
                dk_draw[kDeckSeatCntOff + left] =
                    static_cast<u8>(dk_draw[kDeckSeatCntOff + left] + 1U);
            }
        }
        rpack = (rpack & ~(0xFFU << 16U)) | (((round_step + 1U) & 0xFFU) << 16U);
        hot[hidx(kRoundPack)] = rpack;

        hi_yaku = (hi_yaku & 0xFFFFU) | (static_cast<u32>(tile & 0xFF) << 16U) |
            (static_cast<u32>(next_tile & 0xFF) << 24U);
        hot[hidx(kHiMasksAndYaku)] = hi_yaku;
        hot[hidx(kFlags0)] = flags0;
        hot[hidx(kFlags1)] = flags1;
        hot[hidx(kEnvMask0)] = env0;
        hot[hidx(kEnvMask1)] = env1;
        hot[hidx(kEnvMask2)] = env2;
        if (has_claim) {
            hot[hidx(kClaimLo)] = new_clo;
            hot[hidx(kClaimHi)] = new_chi;
#pragma unroll 1
            for (int p = 0; p < kPlayers; ++p) {
                write_mask_row(batch, lane, p, 0U, 0U, get_claim(new_clo, new_chi, p) << 10U);
            }
        } else {
            hot[hidx(kClaimLo)] = 0U;
            hot[hidx(kClaimHi)] = 0U;
            write_mask_row(batch, lane, left, d0, d1, m2);
        }

        u32 tenpai_bits = (cold_act >> 16U) & 0xFU;
        tenpai_bits = (tenpai_bits & ~(1U << static_cast<u32>(cur))) |
            ((cw_cur != 0ULL) ? (1U << static_cast<u32>(cur)) : 0U);
        hot[hidx(kColdAction)] = 0x100U | (tenpai_bits << 16U);
        hot[hidx(kStepCount)] += 1U;
        hot[hidx(kDecDone)] += 1U;

// The step zeroes the rewards in the reference; the pack convention is
// "flagged zero plus zeroed metadata".
#pragma unroll
        for (int p = 0; p < kPlayers; ++p) {
            cm.rewards[p] = 0.0F;
        }
    }
}

}  // namespace

void launch_fast_yaku_discard(
    DeviceBatch batch,
    Tables tables,
    const EngineConfig& config,
    cudaStream_t stream
) {
    const unsigned int max_yaku_blocks = 8U * query_device_sm_count();
    const unsigned int games_u = static_cast<unsigned int>(batch.games);
    const unsigned int by_games = (games_u + kYakuBlockThreads - 1U) / kYakuBlockThreads;
    const unsigned int blocks = (by_games < max_yaku_blocks) ? by_games : max_yaku_blocks;
    if (blocks == 0U) {
        return;
    }
    if (config.per_seat_draw_queues) {
        fast_yaku_discard_kernel<true><<<blocks, kYakuBlockThreads, 0, stream>>>(
            batch, tables, config
        );
    } else {
        fast_yaku_discard_kernel<false><<<blocks, kYakuBlockThreads, 0, stream>>>(
            batch, tables, config
        );
    }
}

}  // namespace mahcu::fast
