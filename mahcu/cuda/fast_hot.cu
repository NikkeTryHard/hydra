// Hot-path CUDA kernel that keeps each game in registers and its packed hand in
// shared memory.
//
// Design for the RTX 5070 (sm_120, 48 SMs, 64K registers per SM, 100 KB of shared
// memory per SM):
// - The 16 packed hand words per game (four groups by four players) live in
//   bank-conflict-free transposed shared memory, sh_h[16][64], which is 4 KB per
//   block. For a per-thread player p and group g, thread t always hits bank
//   t mod 32, so there are no bank conflicts even under full warp divergence.
// - Direct shared-memory indexing by group and player eliminates four-way branch
//   trees, keeps the SASS compact enough to avoid L0 instruction-cache stalls,
//   and holds register usage at 48 registers with no local spills. That allows 20
//   blocks per SM, or 40 warps per SM, for 83.3% theoretical occupancy, with two
//   warps per block and a minimal tail inside each block.
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

#include "fast_hand.hpp"
#include "fast_launch.hpp"
#include "fast_sh_hand.hpp"
#include "fast_state.hpp"

namespace mahcu::fast {

namespace {

constexpr unsigned int kHotBlockThreads = kShHandThreads;
// Packed into the existing `init_flags` kernel argument (zero extra params):
// bit 0 = init_rng, bit 1 = enable_special_abortive_draw, bit 2 = enable_nagashi_mangan,
// bit 3 = per_seat_draw_queues, bit 4 = enable_kan_dora, bit 5 = enable_ura_dora,
// bit 6 = use_red_fives.
constexpr int kHotFlagInitRng = 1 << 0;
constexpr int kHotFlagSpecialAbort = 1 << 1;
constexpr int kHotFlagNagashi = 1 << 2;
inline constexpr u32 kHotFlagPerSeatQueues = 1U << 3U;
constexpr int kHotFlagKanDora = 1 << 4;
constexpr int kHotFlagUraDora = 1 << 5;
constexpr int kHotFlagRedFives = 1 << 6;

int pack_hot_init_flags(bool init_rng, const RuleConfig& rules, bool per_seat_draw_queues = false) {
    return (init_rng ? kHotFlagInitRng : 0) |
        (rules.enable_special_abortive_draw ? kHotFlagSpecialAbort : 0) |
        (rules.enable_nagashi_mangan ? kHotFlagNagashi : 0) |
        (per_seat_draw_queues ? static_cast<int>(kHotFlagPerSeatQueues) : 0) |
        (rules.enable_kan_dora ? kHotFlagKanDora : 0) |
        (rules.enable_ura_dora ? kHotFlagUraDora : 0) |
        (rules.use_red_fives ? kHotFlagRedFives : 0);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
// Hopper sm_90a reaches 48+ regs right at 20 blocks/SM; 16 blocks/SM gives
// 64 regs/thr with zero local spills (32 warps/SM, 1,824 resident blocks on H100).
constexpr int kHotMinBlocksPerSm = 16;
#else
// Blackwell sm_120a keeps 20 blocks/SM (48 regs/thr, 40 warps/SM, STACK: 0).
constexpr int kHotMinBlocksPerSm = 20;
#endif

// On the hot path (no Ron claims), at most one seat can hold Pon/OpenKan (only
// 3 copies of the discarded tile remain) and find_next_meld dispatches Pon/Kan
// strictly before Chi, so the active claimant's open row is its full claim row.
__device__ __forceinline__ u32 open_claims_no_ron(u32 claim_lo, u32 claim_hi, int player) {
    return get_claim(claim_lo, claim_hi, player);
}

template <bool kPerSeat>
__device__ __forceinline__ int hot_peek_draw_tile(
    const DeviceBatch& batch,
    int lane,
    int next_deck_ix,
    int last_deck_ix,
    u32 flags1,
    int draw_p
) {
    const u8* const dk = batch.deck + deck_idx(lane, 0);
    if constexpr (!kPerSeat) {
        return static_cast<int>(__ldg(dk + next_deck_ix));
    } else {
        const int dealer = static_cast<int>((flags1 >> 10U) & 3U);
        const int ix = peek_seat_draw_ix(dk, dk + kDeckSeatCntOff, dealer, draw_p, last_deck_ix);
        return static_cast<int>(dk[ix]);
    }
}

template <bool kPerSeat>
__device__ __forceinline__ void hot_commit_seat_draw(
    const DeviceBatch& batch,
    int lane,
    int last_deck_ix,
    u32 flags1,
    int draw_p
) {
    if constexpr (kPerSeat) {
        u8* const dk = batch.deck + deck_idx(lane, 0);
        const int dealer = static_cast<int>((flags1 >> 10U) & 3U);
        const int ix = peek_seat_draw_ix(dk, dk + kDeckSeatCntOff, dealer, draw_p, last_deck_ix);
        dk[ix] = kDrawnDeckSentinel;
        dk[kDeckSeatCntOff + draw_p] = static_cast<u8>(dk[kDeckSeatCntOff + draw_p] + 1U);
    }
}

__device__ __forceinline__ void write_pmask_row(
    const DeviceBatch& batch,
    int lane,
    int p,
    u32 m0,
    u32 m1,
    u32 m2
) {
    u32* const row = batch.pmask + aosoa_idx(lane, 12, p * 3);
    row[0] = m0;
    row[32] = m1;
    row[64] = m2;
}

// `kExternalAction` selects the externally driven one-step variant used by
// `CudaBatch::step`: one supplied action per lane, no policy RNG, and every
// rare transition forwarded to the cold kernel with the same action so the
// reference rules decide it. The `<false, false, false>` instantiation is the
// default self-play kernel and keeps its 48-register, zero-spill code generation;
// `kPerSeat == true` uses 16 blocks/SM (64 regs/thr, STACK: 0) for CRN forks/search.
template <bool kExternalAction, bool kCohort = false, bool kPerSeat = false>
__global__
__launch_bounds__(kHotBlockThreads, kPerSeat ? 16 : kHotMinBlocksPerSm) void self_play_hot_kernel(
    DeviceBatch batch,
    Tables tables,
    int target_decisions,
    int burst_limit,
    u64 base_seed,
    int init_flags,
    const i32* MAHCU_RESTRICT ext_actions
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane32 = tid & 31;
    const int lane = static_cast<int>(blockIdx.x * kHotBlockThreads) + tid;
    const bool in_bounds = (lane < batch.games);
    const u32 warp_id = static_cast<u32>(lane) >> 5U;

    __shared__ u32 sh_h[16][kHotBlockThreads];

    u32* const hot_lane =
        batch.hot + (((warp_id * static_cast<u32>(kHotWords)) << 5U) | static_cast<u32>(lane32));
    auto hot_at = [hot_lane](int f) -> u32& {
        return hot_lane[static_cast<u32>(f) << 5U];
    };

    bool rel_mode = false;
    if constexpr (kExternalAction) {
        rel_mode = true;
    } else {
        rel_mode = (target_decisions < 0);
    }
    const int init_rng = init_flags & kHotFlagInitRng;
    const u32 init_dec = (!in_bounds) ? 0U : ((init_rng != 0) ? 0U : hot_at(kDecDone));
    bool active_lane = in_bounds && (rel_mode || static_cast<int>(init_dec) < target_decisions);
    if constexpr (kCohort) {
        if (active_lane && (((hot_at(kRoundPack) >> 28U) & 3U) != 0U)) {
            active_lane = false;
        }
    }
    if (__ballot_sync(0xFFFFFFFFU, active_lane) == 0U) {
        return;
    }
    bool needs_cold = false;
    bool needs_reset = false;
    bool still_unfinished = false;
    bool needs_kan = false;
    bool needs_yaku = false;
    if (active_lane) {
#pragma unroll 1
        for (int f = 0; f < 16; ++f) {
            sh_h[f][tid] = hot_at(kHandM0 + f);
        }

        const u32 hi_init = hot_at(kHiMasksAndYaku);
        // Packed loop control/metadata in one u32:
        // bits 0..7   = steps done (0..255)
        // bits 8..15  = max_steps (clamped to 255)
        // bits 16..19 = tenpai_bits[0..3] (cached in kColdAction bits 16..19)
        // bits 20..22 = cold_mode (0..3)
        // bit  23     = can_kan (total_n_kan < 4, loop-invariant on hot path)
        // bits 24..30 = (cold_action + 1) & 0x7F (0..87)
        // bit  31     = kan_dora_pending (n_kan_doras < total_n_kan, loop-invariant)
        const int rem_target = target_decisions - static_cast<int>(init_dec);
        int max_steps =
            rel_mode ? burst_limit : ((rem_target < burst_limit) ? rem_target : burst_limit);
        if (max_steps > 255) {
            max_steps = 255;
        }
        if constexpr (kExternalAction) {
            max_steps = 1;
        }
        const u32 init_ca = hot_at(kColdAction);
        u32 hi_yaku = hi_init;

        u32 m0 = hot_at(kEnvMask0);
        u32 m1 = hot_at(kEnvMask1);
        u32 m2 = hot_at(kEnvMask2);
        u32 flags0 = hot_at(kFlags0);
        u32 flags1 = hot_at(kFlags1);
        u32 rpack = hot_at(kRoundPack);
        u32 dmeta = hot_at(kDiscAndMeta);

        const u32 total_n_kan = ((sh_h[12][tid] >> 27U) & 7U) + ((sh_h[13][tid] >> 27U) & 7U) +
            ((sh_h[14][tid] >> 27U) & 7U) + ((sh_h[15][tid] >> 27U) & 7U);
        const u32 init_kan_flags =
            ((total_n_kan < static_cast<u32>(kMaxKansPerRound)) ? (1U << 23U) : 0U) |
            ((((rpack >> 24U) & 7U) < total_n_kan) ? (1U << 31U) : 0U);
        u32 ctrl = (static_cast<u32>(max_steps) << 8U) | (init_ca & 0x000F0000U) | init_kan_flags;

        WallRng rng;
        if constexpr (kExternalAction) {
            (void)rng;  // External actions never read or advance the policy RNG.
        } else {
            if (init_rng != 0) {
                rng.state = lane_seed(base_seed, lane) ^ 0xC0FFEE123456789ULL;
            } else {
                rng.state =
                    static_cast<u64>(hot_at(kRngLo)) | (static_cast<u64>(hot_at(kRngHi)) << 32U);
            }
        }

        auto cw_has_bit = [&](int p, int tile_type) -> bool {
            if (((ctrl >> static_cast<u32>(16 + p)) & 1U) == 0U) {
                return false;
            }
            const u64 cw = static_cast<u64>(hot_at(kCanWinLo0 + p)) |
                (static_cast<u64>((hi_yaku >> static_cast<u32>(p * 2)) & 3U) << 32U);
            return ((cw >> static_cast<u32>(tile_type)) & 1ULL) != 0ULL;
        };
        auto set_cw = [&](int p, u64 mask) {
            const u32 tbit = 1U << static_cast<u32>(16 + p);
            const bool was_tenpai = (ctrl & tbit) != 0U;
            const bool is_tenpai = (mask != 0ULL);
            if (was_tenpai || is_tenpai) {
                hot_at(kCanWinLo0 + p) = static_cast<u32>(mask);
                const u32 hi = static_cast<u32>(mask >> 32U) & 3U;
                const u32 sh = static_cast<u32>(p * 2);
                hi_yaku = (hi_yaku & ~(3U << sh)) | (hi << sh);
                if (is_tenpai) {
                    ctrl |= tbit;
                } else {
                    ctrl &= ~tbit;
                }
            }
        };
        auto set_cold = [&](u32 mode, int act) {
            ctrl =
                (ctrl & 0x808FFFFFU) | (mode << 20U) | (static_cast<u32>((act + 1) & 0x7F) << 24U);
        };

        while ((ctrl & 0xFFU) < ((ctrl >> 8U) & 0xFFU)) {
            if (((rpack >> 28U) & 3U) != 0U) {
                // In cohort mode, terminated/truncated lanes stay idle without
                // restarting or consuming the caller's action.
                if constexpr (kCohort) {
                    break;
                }
                // A finished game that still needs a decision is reset by the
                // reset kernel with the exact `reset_with_seed` replay, so the next
                // burst steps the fresh game; the bounded one-step variant keeps
                // the cold reset-then-act sequence because it must apply the
                // supplied action afterwards.
                if constexpr (!kExternalAction) {
                    if (((rpack >> 28U) & 1U) != 0U && ((rpack >> 29U) & 1U) == 0U && !rel_mode) {
                        set_cold(kColdNewGameReset, -1);
                        break;
                    }
                }
                set_cold(kColdResetOnly, -1);
                break;
            }

            int action;
            if constexpr (kExternalAction) {
                action = ext_actions[lane];
                // Terminated/truncated lanes broke out above and reach the cold
                // kernel, which resets the round first and applies this action after.
                const bool in_range = (action >= 0) && (action < kMaxActions);
                const u32 mask_w = (action < 32) ? m0 : ((action < 64) ? m1 : m2);
                const bool is_legal =
                    in_range && (((mask_w >> static_cast<u32>(action & 31)) & 1U) != 0U);
                if (!is_legal) {
                    // Illegal actions still have rules-visible consequences (the
                    // 3/-1 penalty), so the reference cold path applies them.
                    set_cold(kColdFullStep, -1);
                    break;
                }
            } else {
                action = choose_action_bitmask(m0, m1, m2, rng);
            }

            const bool is_discard = (action < kTileTypesWithRed) || (action == kActionTsumogiri);
            const bool is_pon = (action == kActionPon) || (action == kActionPonRed);
            const bool is_chi = (action >= kActionChiL) && (action <= kActionChiRRed);
            const bool is_pass = (action == kActionPass);

            if (!is_discard && !is_pon && !is_chi && !is_pass) {
                const bool is_kan =
                    ((action >= kTileTypesWithRed && action < kActionTsumogiri) ||
                     action == kActionOpenKan);
                const bool can_kan_now = ((ctrl >> 23U) & 1U) != 0U;
                const int next_kan = static_cast<int>(static_cast<i8>(rpack & 0xFFU));
                const int last_kan = static_cast<int>(static_cast<i8>((rpack >> 8U) & 0xFFU));
                if (is_kan && can_kan_now && (((flags0 >> 4U) & 0xFU) == 0U) &&
                    (((rpack >> 16U) & 0xFFU) < static_cast<u32>(kActionHistoryLength - 1)) &&
                    (((flags1 >> 30U) & 1U) == 0U) && next_kan >= last_kan) {
                    set_cold(kColdKan, action);
                } else {
                    set_cold(kColdFullStep, action);
                }
                break;
            }

            const bool can_kan = ((ctrl >> 23U) & 1U) != 0U;
            const bool kan_dora_pending = (ctrl >> 31U) != 0U;
            const int next_deck_ix = static_cast<int>(static_cast<i8>(rpack & 0xFFU));
            const int last_deck_ix = static_cast<int>(static_cast<i8>((rpack >> 8U) & 0xFFU));
            const u32 round_step = (rpack >> 16U) & 0xFFU;

            if (((flags0 >> 4U) & 0xFU) != 0U ||
                round_step >= static_cast<u32>(kActionHistoryLength - 1)) {
                set_cold(kColdFullStep, action);
                break;
            }
            const bool after_kan = ((flags1 >> 29U) & 1U) != 0U;
            if ((kan_dora_pending || after_kan) &&
                (!can_kan || next_deck_ix < last_deck_ix || ((flags1 >> 30U) & 1U) != 0U)) {
                set_cold(kColdFullStep, action);
                break;
            }
            if (next_deck_ix < last_deck_ix) {
                const int cur_h = static_cast<int>((flags1 >> 8U) & 3U);
                const u32 dcnt_h = (dmeta >> static_cast<u32>(cur_h * 5)) & 0x1FU;
                const bool haitei_discard =
                    (action < kTileTypesWithRed) || (action == kActionTsumogiri);
                if (!haitei_discard || ((flags1 >> 30U) & 1U) == 0U ||
                    dcnt_h >= static_cast<u32>(kMaxRiverTiles)) {
                    set_cold(kColdFullStep, action);
                    break;
                }
                const int tile_h = (action == kActionTsumogiri)
                    ? (static_cast<int>((flags1 >> 15U) & 0x3FU) - 1)
                    : action;
                const int ttype_h = fast_tile_type(tile_h);
                bool ron_possible = false;
                for (int p = 0; p < 4; ++p) {
                    if (p != cur_h && cw_has_bit(p, ttype_h)) {
                        const bool opp_fur = (((flags0 >> static_cast<u32>(16 + p)) |
                                               (flags0 >> static_cast<u32>(20 + p))) &
                                              1U) != 0U;
                        if (!opp_fur) {
                            ron_possible = true;
                        }
                    }
                }
                const u32 rem_nag = (flags1 & 0xFU) &
                    ~((!fast_is_orphan(ttype_h)) ? (1U << static_cast<u32>(cur_h)) : 0U);
                if (ron_possible || (((init_flags & kHotFlagNagashi) != 0) && rem_nag != 0U)) {
                    set_cold(kColdFullStep, action);
                    break;
                }
                sh_sub_face(sh_h, cur_h, tid, tile_h, 1);
                const bool kok_h =
                    (((sh_h[cur_h][tid] | sh_h[4 + cur_h][tid] | sh_h[8 + cur_h][tid]) &
                      0x00FFFFF8U) == 0U) &&
                    (((sh_h[12 + cur_h][tid] >> 24U) & 7U) == 0U);
                const u64 cw_post = kok_h ? 0ULL
                                          : fast_can_win_mask(
                                                tables,
                                                sh_h[cur_h][tid],
                                                sh_h[4 + cur_h][tid],
                                                sh_h[8 + cur_h][tid],
                                                sh_h[12 + cur_h][tid]
                                            );
                sh_add_face(sh_h, cur_h, tid, tile_h, 1);
                if (kok_h) {
                    set_cold(kColdFullStep, action);
                    break;
                }
                const u32 old_tb = (ctrl >> 16U) & 0xFU;
                const u32 new_tb = (old_tb & ~(1U << static_cast<u32>(cur_h))) |
                    ((cw_post != 0ULL) ? (1U << static_cast<u32>(cur_h)) : 0U);
                ctrl = (ctrl & ~0x000F0000U) | (new_tb << 16U);
                set_cold(kColdWallEmpty, action);
                break;
            }
            if (((flags1 >> 30U) & 1U) != 0U) {
                set_cold(kColdFullStep, action);
                break;
            }

            const int cur = static_cast<int>((flags1 >> 8U) & 3U);
            bool run_draw = false;
            int drawn_tile = -1;

            if (is_discard) {
                const u32 dcnt = (dmeta >> static_cast<u32>(cur * 5)) & 0x1FU;
                if (dcnt >= static_cast<u32>(kMaxRiverTiles)) {
                    set_cold(kColdFullStep, action);
                    break;
                }
                const bool is_tsumogiri = (action == kActionTsumogiri);
                const int last_draw = static_cast<int>((flags1 >> 15U) & 0x3FU) - 1;
                const int tile = is_tsumogiri ? last_draw : action;
                const int ttype = fast_tile_type(tile);

                // Issue global loads early so L2 latency hides behind SWAR hand/win ALU.
                const int left = (cur + 1) & 3;
                const int next_tile = hot_peek_draw_tile<kPerSeat>(
                    batch,
                    lane,
                    next_deck_ix,
                    last_deck_ix,
                    flags1,
                    left
                );
                u32 rm_lo = hot_at(kRiverMaskLo0 + cur);

                // Tentatively subtract from shared hand and compute win mask + kokushi guard.
                sh_sub_face(sh_h, cur, tid, tile, 1);
                const u32 hm_a = sh_h[cur][tid];
                const u32 hp_a = sh_h[4 + cur][tid];
                const u32 hs_a = sh_h[8 + cur][tid];
                const u32 hz_a = sh_h[12 + cur][tid];
                const bool kok_cand =
                    (((hm_a | hp_a | hs_a) & 0x00FFFFF8U) == 0U) && (((hz_a >> 24U) & 7U) == 0U);
                const u64 cw_cur =
                    kok_cand ? 0ULL : fast_can_win_mask(tables, hm_a, hp_a, hs_a, hz_a);

                u32 fur_pass_mask = 0U;
                bool yaku_hit = false;
                if ((ctrl & 0x000F0000U) != 0U) {
                    const int ntype = fast_tile_type(next_tile);
                    yaku_hit = cw_has_bit(left, ntype);
                    for (int p = 0; p < 4; ++p) {
                        if (p != cur && cw_has_bit(p, ttype)) {
                            const bool opp_fur = (((flags0 >> static_cast<u32>(16 + p)) |
                                                   (flags0 >> static_cast<u32>(20 + p))) &
                                                  1U) != 0U;
                            if (!opp_fur) {
                                yaku_hit = true;
                            } else {
                                fur_pass_mask |= 1U << static_cast<u32>(20 + p);
                            }
                        }
                    }
                }
                bool four_wind_disc = false;
                if (((init_flags & kHotFlagSpecialAbort) != 0) && dcnt == 0U && ttype >= 27 &&
                    ttype < 31 && next_deck_ix >= kFirstDrawIndex - kPlayers) {
                    const u32 total_melds_d = ((sh_h[12][tid] >> 24U) & 7U) +
                        ((sh_h[13][tid] >> 24U) & 7U) + ((sh_h[14][tid] >> 24U) & 7U) +
                        ((sh_h[15][tid] >> 24U) & 7U);
                    if (total_melds_d == 0U) {
                        const u32 dcnt_now = dmeta | (1U << static_cast<u32>(cur * 5));
                        const bool all_disc_now = ((dcnt_now & 0x1FU) > 0U) &&
                            (((dcnt_now >> 5U) & 0x1FU) > 0U) &&
                            (((dcnt_now >> 10U) & 0x1FU) > 0U) &&
                            (((dcnt_now >> 15U) & 0x1FU) > 0U);
                        if (all_disc_now) {
                            const u32 sh_w = static_cast<u32>(cur * 8);
                            const u32 fr_now = (hot_at(kFirstRiver) & ~(0xFFU << sh_w)) |
                                (static_cast<u32>(tile) << sh_w);
                            const u32 f0 = fr_now & 0xFFU;
                            four_wind_disc = (f0 >= 27U && f0 < 31U) &&
                                (((fr_now >> 8U) & 0xFFU) == f0) &&
                                (((fr_now >> 16U) & 0xFFU) == f0) &&
                                (((fr_now >> 24U) & 0xFFU) == f0);
                        }
                    }
                }
                if (four_wind_disc) {
                    sh_add_face(sh_h, cur, tid, tile, 1);
                    set_cold(kColdFullStep, action);
                    break;
                }
                if (yaku_hit || kok_cand) {
                    sh_add_face(sh_h, cur, tid, tile, 1);
                    // The yaku look-ahead and the next draw's tsumo legality are
                    // the only work the hot kernel cannot do in registers; the
                    // native yaku kernel commits this discard without ever
                    // unpacking a State.
                    set_cold(
                        (!kok_cand && !after_kan && !kan_dora_pending) ? kColdYakuDiscard
                                                                       : kColdFullStep,
                        action
                    );
                    break;
                }
                if (after_kan || kan_dora_pending) {
                    if (kan_dora_pending) {
                        const u32 nkd = (rpack >> 24U) & 7U;
                        const u32 k = nkd + 1U;
                        rpack = (rpack & ~(7U << 24U)) | (k << 24U);
                        if (((init_flags & kHotFlagKanDora) != 0) &&
                            k < static_cast<u32>(kMaxDoraIndicators)) {
                            const int dora_ix = kFirstDoraIndicatorIndex - 2 * static_cast<int>(k);
                            batch.cold[lane].dora_indicators[k] =
                                static_cast<i8>(__ldg(batch.deck + deck_idx(lane, dora_ix)));
                            if ((init_flags & kHotFlagUraDora) != 0) {
                                batch.cold[lane].ura_dora_indicators[k] = static_cast<i8>(
                                    __ldg(batch.deck + deck_idx(lane, dora_ix - 1))
                                );
                            }
                        }
                        ctrl &= ~(1U << 31U);
                    }
                    flags1 &= ~(1U << 29U);
                }
                flags0 |= fur_pass_mask;

                batch.history[aosoa_idx(lane, kActionHistoryLength, static_cast<int>(round_step))] =
                    pack_history_entry(cur, tile, is_tsumogiri ? 1 : 0);
                rpack = (rpack & ~(0xFFU << 16U)) | ((round_step + 1U) << 16U);

                batch.river[aosoa_idx(lane, 96, cur * kMaxRiverTiles + static_cast<int>(dcnt))] =
                    river_pack_discard(tile, is_tsumogiri, false);
                if (dcnt == 0U) {
                    const u32 sh = static_cast<u32>(cur * 8);
                    u32 fr = hot_at(kFirstRiver);
                    fr = (fr & ~(0xFFU << sh)) | (static_cast<u32>(tile) << sh);
                    hot_at(kFirstRiver) = fr;
                }
                dmeta = (dmeta & ~(0x1FU << static_cast<u32>(cur * 5))) |
                    ((dcnt + 1U) << static_cast<u32>(cur * 5));

                flags1 &= ~((!fast_is_orphan(ttype)) ? (1U << static_cast<u32>(cur)) : 0U);
                dmeta |= (1U << 28U);
                hi_yaku = (hi_yaku & 0xFFFFU) | (static_cast<u32>(tile & 0xFF) << 16U) |
                    (static_cast<u32>(next_tile & 0xFF) << 24U);

                set_cw(cur, cw_cur);

                u32 rm_hi = (hi_yaku >> static_cast<u32>(8 + cur * 2)) & 3U;
                rm_lo |= (ttype < 32) ? (1U << static_cast<u32>(ttype)) : 0U;
                rm_hi |= (ttype >= 32) ? (1U << static_cast<u32>(ttype - 32)) : 0U;
                hot_at(kRiverMaskLo0 + cur) = rm_lo;
                hi_yaku = (hi_yaku & ~(3U << static_cast<u32>(8 + cur * 2))) |
                    (rm_hi << static_cast<u32>(8 + cur * 2));
                const u64 rmask = static_cast<u64>(rm_lo) | (static_cast<u64>(rm_hi) << 32U);
                const u32 fur_bit = 1U << static_cast<u32>(16 + cur);
                flags0 = (flags0 & ~fur_bit) | (((cw_cur & rmask) != 0ULL) ? fur_bit : 0U);
                flags0 &= ~(1U << static_cast<u32>(12 + cur));

                const int tgroup = fast_tile_group(ttype);
                const int tidx = ttype - tgroup * 9;
                const bool is_five = (tgroup < 3 && tidx == 4);
                u32 new_clo = 0U;
                u32 new_chi = 0U;
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    if (p == cur || ((flags0 >> static_cast<u32>(p)) & 1U) != 0U) {
                        continue;
                    }
                    u32 c = 0U;
                    const u32 folded =
                        (sh_h[tgroup * 4 + p][tid] >> static_cast<u32>(tidx * 3)) & 7U;
                    if (folded >= 2U) {
                        if (is_five && ((init_flags & kHotFlagRedFives) != 0)) {
                            const u32 hr =
                                (sh_h[12 + p][tid] >> static_cast<u32>(21 + tgroup)) & 1U;
                            const u32 blk = folded - hr;
                            if (blk >= 2U) {
                                c |= kClaimPonBit;
                            }
                            if (blk >= 1U && hr != 0U) {
                                c |= kClaimPonRedBit;
                            }
                        } else {
                            c |= kClaimPonBit;
                        }
                        if (can_kan && folded == 3U) {
                            c |= kClaimOpenKanBit;
                        }
                    }
                    if (p == left && tgroup < 3) {
                        u32 chi_c = compute_chi_claims(sh_h, p, tid, tgroup, tidx);
                        if ((init_flags & kHotFlagRedFives) == 0) {
                            chi_c &= ~0x2A0U;
                        }
                        c |= chi_c;
                    }
                    if (c != 0U) {
                        set_claim(new_clo, new_chi, p, c);
                    }
                }

                flags1 &= ~(0x3FU << 15U);
                flags1 = (flags1 & ~(0x7U << 12U)) | (static_cast<u32>(cur + 1) << 12U);

                if ((new_clo | new_chi) != 0U) {
                    int next_meld = 0;
                    (void)find_next_meld(new_clo, new_chi, next_meld);
                    const u32 nm_row = get_claim(new_clo, new_chi, next_meld) | kClaimPassBit;
                    set_claim(new_clo, new_chi, next_meld, nm_row);
                    hot_at(kClaimLo) = new_clo;
                    hot_at(kClaimHi) = new_chi;
#pragma unroll 1
                    for (int p = 0; p < 4; ++p) {
                        write_pmask_row(
                            batch,
                            lane,
                            p,
                            0U,
                            0U,
                            get_claim(new_clo, new_chi, p) << 10U
                        );
                    }
                    flags1 = (flags1 & ~(3U << 8U)) | (static_cast<u32>(next_meld) << 8U);
                    flags1 = (flags1 & ~(0x3FU << 21U)) | (static_cast<u32>(tile + 1) << 21U);
                    flags1 &= ~(1U << 27U);
                    m0 = 0U;
                    m1 = 0U;
                    m2 = open_claims_no_ron(new_clo, new_chi, next_meld) << 10U;
                    ++ctrl;
                    continue;
                }

                flags1 = (flags1 & ~(3U << 8U)) | (static_cast<u32>(left) << 8U);
                flags1 &= ~(0x3FU << 21U);
                flags1 |= (1U << 27U);
                drawn_tile = next_tile;
                run_draw = true;
            } else if (is_pon || is_chi) {
                const int last = static_cast<int>((flags1 >> 12U) & 7U) - 1;
                const int target = static_cast<int>((flags1 >> 21U) & 0x3FU) - 1;
                const int ttype = fast_tile_type(target);
                const int src = is_pon ? ((last - cur + 4) & 3) : (kPlayers - 1);

                batch.history[aosoa_idx(lane, kActionHistoryLength, static_cast<int>(round_step))] =
                    pack_history_entry(cur, action, -1);
                rpack = (rpack & ~(0xFFU << 16U)) | ((round_step + 1U) << 16U);

                const u32 hz_cur = sh_h[12 + cur][tid];
                const int slot = static_cast<int>((hz_cur >> 24U) & 7U);
                if (slot < kMaxMelds) {
                    batch.melds[aosoa_idx(lane, 16, cur * kMaxMelds + slot)] =
                        meld_make(action, target, src);
                }
                sh_h[12 + cur][tid] = hz_cur + (1U << 24U);

                if (is_pon) {
                    if (action == kActionPonRed) {
                        sh_sub_face(sh_h, cur, tid, ttype, 1);
                        sh_sub_face(sh_h, cur, tid, to_red(ttype), 1);
                    } else {
                        sh_sub_face(sh_h, cur, tid, ttype, 2);
                    }
                    dmeta |= (1U << static_cast<u32>(24 + cur));
                } else {
                    const int start = ttype - chi_index(action);
                    const bool red_chi = is_red_chi_action(action);
#pragma unroll 1
                    for (int off = 0; off < 3; ++off) {
                        const int face = start + off;
                        if (face == ttype) {
                            continue;
                        }
                        const bool take_red = red_chi && is_five_type(face) &&
                            (((sh_h[12 + cur][tid] >>
                               static_cast<u32>(21 + fast_tile_group(face))) &
                              1U) != 0U);
                        sh_sub_face(sh_h, cur, tid, take_red ? to_red(face) : face, 1);
                    }
                }

                flags0 &= ~(1U << static_cast<u32>(24 + cur));
                flags0 &= ~(1U << static_cast<u32>(20 + cur));
                flags0 &= ~(0xFU << 12U);
                flags1 &= ~(1U << static_cast<u32>(last));

                const u32 last_dcnt = (dmeta >> static_cast<u32>(last * 5)) & 0x1FU;
                if (last_dcnt > 0U) {
                    const u32 ridx = aosoa_idx(
                        lane,
                        96,
                        last * kMaxRiverTiles + static_cast<int>(last_dcnt - 1U)
                    );
                    batch.river[ridx] = river_mark_claimed(batch.river[ridx], action, src);
                }

                build_discard_mask37(
                    sh_h[cur][tid],
                    sh_h[4 + cur][tid],
                    sh_h[8 + cur][tid],
                    sh_h[12 + cur][tid],
                    m0,
                    m1
                );
                if (is_chi) {
                    const int prohib = meld_prohibitive_tile_type_after_chi(action, target);
                    if (prohib >= 0) {
                        clear_type_from_mask37(prohib, m0, m1);
                    }
                }
                clear_type_from_mask37(ttype, m0, m1);
                m2 = 0U;
                hot_at(kClaimLo) = 0U;
                hot_at(kClaimHi) = 0U;
                u32* const pm_base = batch.pmask + aosoa_idx(lane, 12, 0);
#pragma unroll 1
                for (int f = 0; f < 12; ++f) {
                    pm_base[static_cast<u32>(f) << 5U] = 0U;
                }
                write_pmask_row(batch, lane, cur, m0, m1, 0U);
                flags1 &= ~(0x3FU << 21U);
                flags1 &= ~(1U << 27U);
                ++ctrl;
                continue;
            } else {
                u32 claim_lo = hot_at(kClaimLo);
                u32 claim_hi = hot_at(kClaimHi);
                const bool post_ron = ((flags1 >> 4U) & 0xFU) != 0U;
                const bool kan_decl = ((flags1 >> 28U) & 1U) != 0U;
                const bool any_ron_claim =
                    (((claim_lo & 0x00010001U) | (claim_hi & 0x00010001U)) != 0U);
                if (post_ron || kan_decl || any_ron_claim || !can_kan) {
                    set_cold(kColdFullStep, action);
                    break;
                }
                const u32 open = open_claims_no_ron(claim_lo, claim_hi, cur);
                const u32 rem_row = get_claim(claim_lo, claim_hi, cur) & ~open;
                set_claim(claim_lo, claim_hi, cur, rem_row);
                write_pmask_row(batch, lane, cur, 0U, 0U, rem_row << 10U);

                int next_meld = 0;
                if (find_next_meld(claim_lo, claim_hi, next_meld)) {
                    const u32 nm_row = get_claim(claim_lo, claim_hi, next_meld) | kClaimPassBit;
                    set_claim(claim_lo, claim_hi, next_meld, nm_row);
                    hot_at(kClaimLo) = claim_lo;
                    hot_at(kClaimHi) = claim_hi;
                    write_pmask_row(batch, lane, next_meld, 0U, 0U, nm_row << 10U);
                    flags1 = (flags1 & ~(3U << 8U)) | (static_cast<u32>(next_meld) << 8U);
                    m0 = 0U;
                    m1 = 0U;
                    m2 = open_claims_no_ron(claim_lo, claim_hi, next_meld) << 10U;
                    ++ctrl;
                    continue;
                }

                hot_at(kClaimLo) = claim_lo;
                hot_at(kClaimHi) = claim_hi;
                const int last = static_cast<int>((flags1 >> 12U) & 7U) - 1;
                const int next_p = (last + 1) & 3;
                flags1 = (flags1 & ~(3U << 8U)) | (static_cast<u32>(next_p) << 8U);
                flags1 &= ~(0x3FU << 21U);
                flags1 |= (1U << 27U);
                run_draw = true;
            }

            if (run_draw) {
                const int draw_p = static_cast<int>((flags1 >> 8U) & 3U);
                const u32 riichi_bits = flags0 & 0xFU;
                const bool is_riichi = ((riichi_bits >> static_cast<u32>(draw_p)) & 1U) != 0U;
                const bool drawing_haitei = (next_deck_ix == last_deck_ix);
                const int new_tile = (drawn_tile >= 0) ? drawn_tile
                                                       : hot_peek_draw_tile<kPerSeat>(
                                                             batch,
                                                             lane,
                                                             next_deck_ix,
                                                             last_deck_ix,
                                                             flags1,
                                                             draw_p
                                                         );
                const int new_type = fast_tile_type(new_tile);
                const bool can_tsumo = cw_has_bit(draw_p, new_type);

                const u32 total_melds = ((sh_h[12][tid] >> 24U) & 7U) +
                    ((sh_h[13][tid] >> 24U) & 7U) + ((sh_h[14][tid] >> 24U) & 7U) +
                    ((sh_h[15][tid] >> 24U) & 7U);
                const bool allow_special = (init_flags & kHotFlagSpecialAbort) != 0;
                bool four_wind = false;
                if (allow_special && next_deck_ix >= kFirstDrawIndex - kPlayers &&
                    total_melds == 0U) {
                    const bool all_disc = ((dmeta & 0x1FU) > 0U) &&
                        (((dmeta >> 5U) & 0x1FU) > 0U) && (((dmeta >> 10U) & 0x1FU) > 0U) &&
                        (((dmeta >> 15U) & 0x1FU) > 0U);
                    if (all_disc) {
                        const u32 fr = hot_at(kFirstRiver);
                        const u32 f0 = fr & 0xFFU;
                        four_wind = (f0 >= 27U && f0 < 31U) && (((fr >> 8U) & 0xFFU) == f0) &&
                            (((fr >> 16U) & 0xFFU) == f0) && (((fr >> 24U) & 0xFFU) == f0);
                    }
                }

                if ((allow_special && riichi_bits == 0xFU) || can_tsumo || four_wind) {
                    set_cold(kColdAdvanceOnly, -1);
                    break;
                }

                if (is_riichi) {
                    if (!drawing_haitei && sh_folded_count(sh_h, draw_p, tid, new_type) == 3U &&
                        can_kan) {
                        set_cold(kColdAdvanceOnly, -1);
                        break;
                    }
                    sh_add_face(sh_h, draw_p, tid, new_tile, 1);
                    if (drawing_haitei) {
                        flags1 |= 1U << 30U;
                    }
                    rpack = (rpack & ~0xFFU) | static_cast<u32>(static_cast<u8>(next_deck_ix - 1));
                    flags1 = (flags1 & ~(0x3FU << 15U)) | (static_cast<u32>(new_tile + 1) << 15U);
                    flags1 &= ~(1U << 27U);
                    m0 = 0U;
                    m1 = 0U;
                    m2 = 1U << (kActionTsumogiri - 64);
                    write_pmask_row(batch, lane, draw_p, 0U, 0U, m2);
                    hot_commit_seat_draw<kPerSeat>(batch, lane, last_deck_ix, flags1, draw_p);
                    ++ctrl;
                    continue;
                }

                sh_add_face(sh_h, draw_p, tid, new_tile, 1);
                const u32 hm = sh_h[draw_p][tid];
                const u32 hp = sh_h[4 + draw_p][tid];
                const u32 hs = sh_h[8 + draw_p][tid];
                const u32 hz = sh_h[12 + draw_p][tid];

                const bool concealed = ((flags0 >> static_cast<u32>(24 + draw_p)) & 1U) != 0U;
                const bool afford = ((dmeta >> static_cast<u32>(20 + draw_p)) & 1U) != 0U;
                if (concealed && afford &&
                    (next_deck_ix - last_deck_ix >= kMinLiveDrawsForRiichi)) {
                    if (!fast_prove_not_riichi(tables, hm, hp, hs, hz)) {
                        sh_sub_face(sh_h, draw_p, tid, new_tile, 1);
                        set_cold(kColdAdvanceOnly, -1);
                        break;
                    }
                }

                u32 nm0 = 0U;
                u32 nm1 = 0U;
                u32 nm2 = 1U << (kActionTsumogiri - 64);
                build_discard_mask37(hm, hp, hs, hz, nm0, nm1);
                if (new_tile >= kTileTypes || sh_face_count(sh_h, draw_p, tid, new_tile) < 2U) {
                    clear_face_from_mask37(new_tile, nm0, nm1);
                }

                if (can_kan && !drawing_haitei) {
                    const u32 km = pack9_step3((hm >> 2U) & 0x01249249U);
                    const u32 kp = pack9_step3((hp >> 2U) & 0x01249249U);
                    const u32 ks = pack9_step3((hs >> 2U) & 0x01249249U);
                    const u32 kz = pack7_step3((hz >> 2U) & 0x00049249U);
                    u64 kan34 = static_cast<u64>(km) | (static_cast<u64>(kp) << 9U) |
                        (static_cast<u64>(ks) << 18U) | (static_cast<u64>(kz) << 27U);
                    if (((dmeta >> static_cast<u32>(24 + draw_p)) & 1U) != 0U) {
                        const int mcnt = static_cast<int>((hz >> 24U) & 7U);
#pragma unroll 1
                        for (int s = 0; s < mcnt; ++s) {
                            const u16 meld =
                                batch.melds[aosoa_idx(lane, 16, draw_p * kMaxMelds + s)];
                            if (meld_is_pon(meld)) {
                                const int mt = meld_target_type(meld);
                                if (sh_folded_count(sh_h, draw_p, tid, mt) == 1U) {
                                    kan34 |= 1ULL << static_cast<u32>(mt);
                                }
                            }
                        }
                    }
                    nm1 |= static_cast<u32>(kan34 << 5U);
                    nm2 |= static_cast<u32>(kan34 >> 27U);
                }

                if (allow_special && next_deck_ix >= kFirstDrawIndex - kPlayers + 1 &&
                    total_melds == 0U) {
                    const int okinds = ((hm & 7U) != 0U ? 1 : 0) +
                        (((hm >> 24U) & 7U) != 0U ? 1 : 0) + ((hp & 7U) != 0U ? 1 : 0) +
                        (((hp >> 24U) & 7U) != 0U ? 1 : 0) + ((hs & 7U) != 0U ? 1 : 0) +
                        (((hs >> 24U) & 7U) != 0U ? 1 : 0) +
                        popcnt32(pack7_step3((hz | (hz >> 1U) | (hz >> 2U)) & 0x00049249U));
                    if (okinds >= 9) {
                        nm2 |= 1U << (kActionKyuushu - 64);
                    }
                }

                flags0 &= ~(1U << static_cast<u32>(20 + draw_p));
                rpack = (rpack & ~0xFFU) | static_cast<u32>(static_cast<u8>(next_deck_ix - 1));
                flags1 = (flags1 & ~(0x3FU << 15U)) | (static_cast<u32>(new_tile + 1) << 15U);
                flags1 &= ~(1U << 27U);
                if (drawing_haitei) {
                    flags1 |= 1U << 30U;
                }
                m0 = nm0;
                m1 = nm1;
                m2 = nm2;
                write_pmask_row(batch, lane, draw_p, m0, m1, m2);
                hot_commit_seat_draw<kPerSeat>(batch, lane, last_deck_ix, flags1, draw_p);
                ++ctrl;
            }
        }

        const u32 cold_mode = (ctrl >> 20U) & 7U;
        const u32 cold_act_p1 = (ctrl >> 24U) & 0x7FU;
        const u32 steps = ctrl & 0xFFU;
        const u32 base_dec = (init_rng != 0) ? 0U : hot_at(kDecDone);
        const u32 dec_done = base_dec + steps;

        dmeta = (dmeta & ~(7U << 29U)) | (cold_mode << 29U);

#pragma unroll 1
        for (int f = 0; f < 16; ++f) {
            hot_at(kHandM0 + f) = sh_h[f][tid];
        }
        hot_at(kHiMasksAndYaku) = hi_yaku;

        hot_at(kEnvMask0) = m0;
        hot_at(kEnvMask1) = m1;
        hot_at(kEnvMask2) = m2;
        hot_at(kFlags0) = flags0;
        hot_at(kFlags1) = flags1;
        hot_at(kRoundPack) = rpack;
        hot_at(kDiscAndMeta) = dmeta;
        if constexpr (!kExternalAction) {
            hot_at(kRngLo) = static_cast<u32>(rng.state);
            hot_at(kRngHi) = static_cast<u32>(rng.state >> 32U);
        }
        const u32 step_delta = steps + (cold_mode == kColdAdvanceOnly ? 1U : 0U);
        if (step_delta != 0U) {
            hot_at(kStepCount) = hot_at(kStepCount) + step_delta;
        }
        hot_at(kDecDone) = dec_done;
        const u32 prev_ca = hot_at(kColdAction);
        const u32 rew_zero_bit = (step_delta != 0U) ? 0x100U : (prev_ca & 0x100U);
        hot_at(kColdAction) = cold_act_p1 | rew_zero_bit | (ctrl & 0x000F0000U);

        needs_kan = (cold_mode == kColdKan);
        needs_reset = (cold_mode == kColdWallEmpty) || (cold_mode == kColdNewGameReset);
        // The yaku commit owns its own queue: it is the most common cold mode, and
        // a dedicated queue lets the commit kernel overlap the reset branch
        // instead of scanning entries another kernel will handle.
        const bool yaku_mode = (cold_mode == kColdYakuDiscard);
        needs_yaku = yaku_mode;
        needs_cold = (cold_mode != kColdNone) && !needs_reset && !needs_kan && !yaku_mode;
        if constexpr (kCohort) {
            // Count warps that still have at least one non-terminated game.
            still_unfinished = (((rpack >> 28U) & 3U) == 0U);
        } else if constexpr (kExternalAction) {
            // A one-step call is done after this decision; nothing is left pending.
            still_unfinished = false;
        } else {
            // Every cold mode except the new-game reset finishes the pending
            // decision itself; that one only re-deals, so the lane is still owed a
            // decision and must keep its warp in the unfinished count.
            still_unfinished = !rel_mode &&
                ((static_cast<int>(dec_done) +
                  ((cold_mode != kColdNone && cold_mode != kColdNewGameReset) ? 1 : 0)) <
                 target_decisions);
        }
    }  // if (active_lane)

    const u32 cmask = __ballot_sync(0xFFFFFFFFU, needs_cold);
    if (cmask != 0U) {
        u32 base = 0U;
        const int leader = __ffs(static_cast<int>(cmask)) - 1;
        if (lane32 == leader) {
            base = atomicAdd(batch.cold_count, static_cast<u32>(__popc(cmask)));
        }
        base = __shfl_sync(0xFFFFFFFFU, base, leader);
        if (needs_cold) {
            const u32 lt = (1U << static_cast<u32>(lane32)) - 1U;
            batch.cold_queue[base + static_cast<u32>(__popc(cmask & lt))] = lane;
        }
    }
    const u32 rmask = __ballot_sync(0xFFFFFFFFU, needs_reset);
    if (rmask != 0U) {
        u32 base = 0U;
        const int leader = __ffs(static_cast<int>(rmask)) - 1;
        if (lane32 == leader) {
            base = atomicAdd(batch.reset_count, static_cast<u32>(__popc(rmask)));
        }
        base = __shfl_sync(0xFFFFFFFFU, base, leader);
        if (needs_reset) {
            const u32 lt = (1U << static_cast<u32>(lane32)) - 1U;
            batch.reset_queue[base + static_cast<u32>(__popc(rmask & lt))] = lane;
        }
    }
    const u32 kmask = __ballot_sync(0xFFFFFFFFU, needs_kan);
    if (kmask != 0U) {
        u32 base = 0U;
        const int leader = __ffs(static_cast<int>(kmask)) - 1;
        if (lane32 == leader) {
            base = atomicAdd(batch.kan_count, static_cast<u32>(__popc(kmask)));
        }
        base = __shfl_sync(0xFFFFFFFFU, base, leader);
        if (needs_kan) {
            const u32 lt = (1U << static_cast<u32>(lane32)) - 1U;
            batch.kan_queue[base + static_cast<u32>(__popc(kmask & lt))] = lane;
        }
    }
    const u32 ymask = __ballot_sync(0xFFFFFFFFU, needs_yaku);
    if (ymask != 0U) {
        u32 base = 0U;
        const int leader = __ffs(static_cast<int>(ymask)) - 1;
        if (lane32 == leader) {
            base = atomicAdd(batch.yaku_count, static_cast<u32>(__popc(ymask)));
        }
        base = __shfl_sync(0xFFFFFFFFU, base, leader);
        if (needs_yaku) {
            const u32 lt = (1U << static_cast<u32>(lane32)) - 1U;
            batch.yaku_queue[base + static_cast<u32>(__popc(ymask & lt))] = lane;
        }
    }
    if (__ballot_sync(0xFFFFFFFFU, still_unfinished) != 0U && lane32 == 0) {
        atomicAdd(batch.unfinished, 1U);
    }
}

template <typename Fn>
void configure_cuda_attr_once_per_device(
    std::atomic<std::uint64_t>& dev_mask,
    Fn&& configure
) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        return;
    }
    const bool trackable = (dev < 64);
    const std::uint64_t bit =
        trackable ? (std::uint64_t{1} << static_cast<unsigned int>(dev)) : 0ULL;
    if (trackable && (dev_mask.load(std::memory_order_acquire) & bit) != 0ULL) {
        return;
    }
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const bool swapped = (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
    const cudaError_t err = configure();
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
    }
    if (swapped) {
        (void)cudaThreadExchangeStreamCaptureMode(&mode);
    }
    if (trackable) {
        dev_mask.fetch_or(bit, std::memory_order_release);
    }
}

}  // namespace

void launch_fast_hot_burst_with_rules(
    DeviceBatch batch,
    Tables tables,
    int target_decisions,
    int burst_limit,
    u64 base_seed,
    bool init_rng,
    const RuleConfig& rules,
    cudaStream_t stream,
    bool per_seat_draw_queues
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        const cudaError_t e0 = cudaFuncSetAttribute(
            self_play_hot_kernel<false, false, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        const cudaError_t e1 = cudaFuncSetAttribute(
            self_play_hot_kernel<false, false, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        return (e0 != cudaSuccess) ? e0 : e1;
    });
    const unsigned int blocks =
        (static_cast<unsigned int>(batch.games) + kHotBlockThreads - 1U) / kHotBlockThreads;
    const int flags = pack_hot_init_flags(init_rng, rules, per_seat_draw_queues);
    if (per_seat_draw_queues) {
        self_play_hot_kernel<false, false, true><<<blocks, kHotBlockThreads, 0, stream>>>(
            batch,
            tables,
            target_decisions,
            burst_limit,
            base_seed,
            flags,
            nullptr
        );
    } else {
        self_play_hot_kernel<false, false, false><<<blocks, kHotBlockThreads, 0, stream>>>(
            batch,
            tables,
            target_decisions,
            burst_limit,
            base_seed,
            flags,
            nullptr
        );
    }
}

void launch_fast_hot_burst(
    DeviceBatch batch,
    Tables tables,
    int target_decisions,
    int burst_limit,
    u64 base_seed,
    bool init_rng,
    cudaStream_t stream
) {
    launch_fast_hot_burst_with_rules(
        batch,
        tables,
        target_decisions,
        burst_limit,
        base_seed,
        init_rng,
        RuleConfig{},
        stream,
        false
    );
}

void launch_fast_hot_external_step_with_rules(
    DeviceBatch batch,
    Tables tables,
    const i32* actions,
    const RuleConfig& rules,
    cudaStream_t stream,
    bool per_seat_draw_queues
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        const cudaError_t e0 = cudaFuncSetAttribute(
            self_play_hot_kernel<true, false, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        const cudaError_t e1 = cudaFuncSetAttribute(
            self_play_hot_kernel<true, false, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        return (e0 != cudaSuccess) ? e0 : e1;
    });
    const unsigned int blocks =
        (static_cast<unsigned int>(batch.games) + kHotBlockThreads - 1U) / kHotBlockThreads;
    if (blocks == 0U) {
        return;
    }
    // Relative target (-1) with a burst of one: exactly one supplied action.
    const int flags = pack_hot_init_flags(false, rules, per_seat_draw_queues);
    if (per_seat_draw_queues) {
        self_play_hot_kernel<true, false, true>
            <<<blocks, kHotBlockThreads, 0, stream>>>(batch, tables, -1, 1, 0ULL, flags, actions);
    } else {
        self_play_hot_kernel<true, false, false>
            <<<blocks, kHotBlockThreads, 0, stream>>>(batch, tables, -1, 1, 0ULL, flags, actions);
    }
}

void launch_fast_hot_external_step(
    DeviceBatch batch,
    Tables tables,
    const i32* actions,
    cudaStream_t stream
) {
    launch_fast_hot_external_step_with_rules(batch, tables, actions, RuleConfig{}, stream, false);
}

void launch_fast_hot_cohort_step_with_rules(
    DeviceBatch batch,
    Tables tables,
    const i32* actions,
    const RuleConfig& rules,
    cudaStream_t stream,
    bool per_seat_draw_queues
) {
    static std::atomic<std::uint64_t> configured_mask{0ULL};
    configure_cuda_attr_once_per_device(configured_mask, []() noexcept {
        const cudaError_t e0 = cudaFuncSetAttribute(
            self_play_hot_kernel<true, true, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        const cudaError_t e1 = cudaFuncSetAttribute(
            self_play_hot_kernel<true, true, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        );
        return (e0 != cudaSuccess) ? e0 : e1;
    });
    const unsigned int blocks =
        (static_cast<unsigned int>(batch.games) + kHotBlockThreads - 1U) / kHotBlockThreads;
    if (blocks == 0U) {
        return;
    }
    const int flags = pack_hot_init_flags(false, rules, per_seat_draw_queues);
    if (per_seat_draw_queues) {
        self_play_hot_kernel<true, true, true>
            <<<blocks, kHotBlockThreads, 0, stream>>>(batch, tables, -1, 1, 0ULL, flags, actions);
    } else {
        self_play_hot_kernel<true, true, false>
            <<<blocks, kHotBlockThreads, 0, stream>>>(batch, tables, -1, 1, 0ULL, flags, actions);
    }
}

void launch_fast_hot_cohort_step(
    DeviceBatch batch,
    Tables tables,
    const i32* actions,
    cudaStream_t stream
) {
    launch_fast_hot_cohort_step_with_rules(batch, tables, actions, RuleConfig{}, stream);
}

}  // namespace mahcu::fast
