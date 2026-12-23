// Native zero-spill kan and rinshan transition. The hot kernel routes ordinary
// kan actions here; every bail-out re-queues the lane for the exact reference
// cold path. The commit below reproduces rules.hpp kan(), draw_rinshan() and
// draw_replacement() for the subset of states admitted by the hot kernel.
#include <cuda_runtime.h>

#include "fast_hand.hpp"
#include "fast_launch.hpp"

namespace mahcu::fast {
namespace {

constexpr unsigned int kKanBlockThreads = 64;
constexpr u32 kKanRuleKokushiAnkan = 1U << 0U;
constexpr u32 kKanRuleKanDora = 1U << 1U;
constexpr u32 kKanRuleUraDora = 1U << 2U;
constexpr u32 kKanRuleRedFives = 1U << 3U;

__device__ __forceinline__ u32 kan_face_count(int type, u32 hm, u32 hp, u32 hs, u32 hz) {
    const int g = fast_tile_group(type);
    const int idx = type - g * 9;
    const u32 w = (g == 0) ? hm : ((g == 1) ? hp : ((g == 2) ? hs : hz));
    u32 count = (w >> static_cast<u32>(idx * 3)) & 7U;
    if (is_five_type(type)) {
        count -= (hz >> static_cast<u32>(21 + g)) & 1U;
    }
    return count;
}

__device__ __forceinline__ void kan_add_face(
    u32& hm,
    u32& hp,
    u32& hs,
    u32& hz,
    int face,
    int amount
) {
    const int type = fast_tile_type(face);
    const int g = fast_tile_group(type);
    const int idx = type - g * 9;
    const u32 amt = static_cast<u32>(amount);
    const u32 delta = (amt << static_cast<u32>(idx * 3)) + ((g < 3) ? (amt << 27U) : 0U);
    if (g == 0) {
        hm += delta;
    } else if (g == 1) {
        hp += delta;
    } else if (g == 2) {
        hs += delta;
    } else {
        hz += delta;
    }
    if (face >= kTileTypes) {
        hz |= 1U << static_cast<u32>(21 + g);
    }
}

__device__ __forceinline__ void kan_sub_face(
    u32& hm,
    u32& hp,
    u32& hs,
    u32& hz,
    int face,
    int amount
) {
    const int type = fast_tile_type(face);
    const int g = fast_tile_group(type);
    const int idx = type - g * 9;
    const u32 amt = static_cast<u32>(amount);
    const u32 delta = (amt << static_cast<u32>(idx * 3)) + ((g < 3) ? (amt << 27U) : 0U);
    if (g == 0) {
        hm -= delta;
    } else if (g == 1) {
        hp -= delta;
    } else if (g == 2) {
        hs -= delta;
    } else {
        hz -= delta;
    }
    if (face >= kTileTypes) {
        hz &= ~(1U << static_cast<u32>(21 + g));
    }
}

__global__ __launch_bounds__(
    kKanBlockThreads,
    16
) void fast_kan_kernel(DeviceBatch batch, Tables tables, u32 rule_flags) {
    const bool enable_kokushi_ankan_chankan = (rule_flags & kKanRuleKokushiAnkan) != 0U;
    const bool enable_kan_dora = (rule_flags & kKanRuleKanDora) != 0U;
    const bool enable_ura_dora = (rule_flags & kKanRuleUraDora) != 0U;
    const bool use_red_fives = (rule_flags & kKanRuleRedFives) != 0U;
    const int tid = static_cast<int>(threadIdx.x);
    const u32 count = *batch.kan_count;
    const u32 chunk = (count + gridDim.x - 1U) / gridDim.x;
    const u32 start = blockIdx.x * chunk;
    const u32 end = (start + chunk < count) ? (start + chunk) : count;
    for (u32 idx = start + static_cast<u32>(tid); idx < end;
         idx += static_cast<u32>(kKanBlockThreads)) {
        const int lane = batch.kan_queue[idx];
        auto hidx = [lane](int f) -> u32 {
            return aosoa_idx(lane, kHotWords, f);
        };
        u32* const hot = batch.hot;
        ColdMeta& cm = batch.cold[lane];

        auto bounce_to_cold = [&]() {
            const u32 dm = hot[hidx(kDiscAndMeta)];
            hot[hidx(kDiscAndMeta)] = (dm & ~(7U << 29U)) | (kColdFullStep << 29U);
            const u32 pos = atomicAdd(batch.cold_count, 1U);
            batch.cold_queue[pos] = lane;
        };

        const u32 cold_act = hot[hidx(kColdAction)];
        const int action = static_cast<int>(cold_act & 0xFFU) - 1;
        u32 flags0 = hot[hidx(kFlags0)];
        u32 flags1 = hot[hidx(kFlags1)];
        u32 rpack = hot[hidx(kRoundPack)];
        u32 dmeta = hot[hidx(kDiscAndMeta)];
        const u32 hi_yaku = hot[hidx(kHiMasksAndYaku)];

        const int cur = static_cast<int>((flags1 >> 8U) & 3U);
        const int next_deck_ix = static_cast<int>(static_cast<i8>(rpack & 0xFFU));
        const int last_deck_ix = static_cast<int>(static_cast<i8>((rpack >> 8U) & 0xFFU));
        const u32 round_step = (rpack >> 16U) & 0xFFU;
        u32 n_kan_doras = (rpack >> 24U) & 7U;

        u32 hm = hot[hidx(kHandM0 + cur)];
        u32 hp = hot[hidx(kHandP0 + cur)];
        u32 hs = hot[hidx(kHandS0 + cur)];
        u32 hz = hot[hidx(kHandZ0 + cur)];
        const u32 total_n_kan = ((hot[hidx(kHandZ0)] >> 27U) & 7U) +
            ((hot[hidx(kHandZ1)] >> 27U) & 7U) + ((hot[hidx(kHandZ2)] >> 27U) & 7U) +
            ((hot[hidx(kHandZ3)] >> 27U) & 7U);

        if (((flags0 >> static_cast<u32>(cur)) & 1U) != 0U ||
            total_n_kan >= static_cast<u32>(kMaxKansPerRound)) {
            bounce_to_cold();
            continue;
        }

        const bool is_open_kan = (action == kActionOpenKan);
        int self_type = -1;
        int pon_slot = -1;
        if (!is_open_kan) {
            self_type = action - kTileTypesWithRed;
            if (((dmeta >> static_cast<u32>(24 + cur)) & 1U) != 0U) {
#pragma unroll 1
                for (int s = 0; s < kMaxMelds; ++s) {
                    const u16 mv = batch.melds[aosoa_idx(lane, 16, cur * kMaxMelds + s)];
                    if (meld_is_pon(mv) && meld_target_type(mv) == self_type) {
                        pon_slot = s;
                        break;
                    }
                }
            }
        }
        const bool is_added_kan = (!is_open_kan && pon_slot >= 0);
        const bool is_closed_kan = (!is_open_kan && !is_added_kan);

        if (is_added_kan ||
            (is_closed_kan && enable_kokushi_ankan_chankan && is_terminal_or_honor(self_type))) {
            bool robbed = false;
#pragma unroll 1
            for (int p = 0; p < kPlayers; ++p) {
                if (p == cur) {
                    continue;
                }
                if (is_closed_kan && (((hot[hidx(kHandZ0 + p)] >> 24U) & 7U) != 0U)) {
                    continue;
                }
                const u64 cw = static_cast<u64>(hot[hidx(kCanWinLo0 + p)]) |
                    (static_cast<u64>((hi_yaku >> static_cast<u32>(p * 2)) & 3U) << 32U);
                const bool furiten =
                    (((flags0 >> static_cast<u32>(16 + p)) | (flags0 >> static_cast<u32>(20 + p))) &
                     1U) != 0U;
                if (!furiten && ((cw >> static_cast<u32>(self_type)) & 1ULL) != 0ULL) {
                    robbed = true;
                    break;
                }
            }
            if (robbed) {
                bounce_to_cold();
                continue;
            }
        }

        int tile_for_yaku = -1;
        u32 hm_new = hm;
        u32 hp_new = hp;
        u32 hs_new = hs;
        u32 hz_new = hz;
        const int old_mcnt = static_cast<int>((hz >> 24U) & 7U);
        int pon_src = 0;

        if (is_closed_kan) {
            const int g = fast_tile_group(self_type);
            const bool has_red = use_red_fives && (((hz >> static_cast<u32>(21 + g)) & 1U) != 0U);
            tile_for_yaku = (is_five_type(self_type) && has_red &&
                             kan_face_count(self_type, hm, hp, hs, hz) == 0U)
                ? to_red(self_type)
                : self_type;
            if (is_five_type(self_type) && has_red) {
                kan_sub_face(hm_new, hp_new, hs_new, hz_new, to_red(self_type), 1);
                kan_sub_face(hm_new, hp_new, hs_new, hz_new, self_type, 3);
            } else {
                kan_sub_face(hm_new, hp_new, hs_new, hz_new, self_type, 4);
            }
            hz_new += 1U << 24U;
        } else if (is_added_kan) {
            const u16 pon_meld = batch.melds[aosoa_idx(lane, 16, cur * kMaxMelds + pon_slot)];
            pon_src = meld_src(pon_meld);
            const bool has_red = use_red_fives &&
                (((hz >> static_cast<u32>(21 + fast_tile_group(self_type))) & 1U) != 0U);
            const bool sub_red = is_five_type(self_type) && has_red &&
                kan_face_count(self_type, hm, hp, hs, hz) == 0U;
            tile_for_yaku = sub_red ? to_red(self_type) : self_type;
            kan_sub_face(
                hm_new,
                hp_new,
                hs_new,
                hz_new,
                sub_red ? to_red(self_type) : self_type,
                1
            );
        } else {
            const int target = static_cast<int>((flags1 >> 21U) & 0x3FU) - 1;
            const int ttype = fast_tile_type(target);
            tile_for_yaku = target;
            const int g = fast_tile_group(ttype);
            const bool has_red = use_red_fives && (((hz >> static_cast<u32>(21 + g)) & 1U) != 0U);
            if (is_five_type(ttype) && !is_red_tile(target) && has_red) {
                kan_sub_face(hm_new, hp_new, hs_new, hz_new, ttype, 2);
                kan_sub_face(hm_new, hp_new, hs_new, hz_new, to_red(ttype), 1);
            } else {
                kan_sub_face(hm_new, hp_new, hs_new, hz_new, ttype, 3);
            }
            hz_new += 1U << 24U;
        }

        // No thirteen-orphans guard is needed here: every kan appends a meld,
        // and the kokushi shape requires thirteen closed tiles. The SWAR wait
        // mask is therefore the whole answer, and it is exact for the ten or
        // fewer concealed tiles this path can reach.
        const u64 cw_new = fast_can_win_mask(tables, hm_new, hp_new, hs_new, hz_new);

        const int rinshan_tile = static_cast<int>(
            __ldg(batch.deck + deck_idx(lane, kRinshanIndex + static_cast<int>(total_n_kan)))
        );
        const int rinshan_type = fast_tile_type(rinshan_tile);
        if (((cw_new >> static_cast<u32>(rinshan_type)) & 1ULL) != 0ULL) {
            bounce_to_cold();
            continue;
        }

        u32 hm_r = hm_new;
        u32 hp_r = hp_new;
        u32 hs_r = hs_new;
        u32 hz_r = hz_new;
        kan_add_face(hm_r, hp_r, hs_r, hz_r, rinshan_tile, 1);

        const int new_last_deck_ix = last_deck_ix + 1;
        const int live_draws_left = next_deck_ix - new_last_deck_ix + 1;
        const bool new_concealed =
            !is_open_kan && (((flags0 >> static_cast<u32>(24 + cur)) & 1U) != 0U);
        const bool afford = ((dmeta >> static_cast<u32>(20 + cur)) & 1U) != 0U;
        if (new_concealed && afford && live_draws_left >= kMinLiveDrawsForRiichi &&
            !fast_prove_not_riichi(tables, hm_r, hp_r, hs_r, hz_r)) {
            bounce_to_cold();
            continue;
        }

        // All bail-outs passed: commit the kan, dora flips, and replacement draw.
        auto flip_kan_dora = [&]() {
            n_kan_doras += 1U;
            if (enable_kan_dora && n_kan_doras < static_cast<u32>(kMaxDoraIndicators)) {
                const int dora_ix = kFirstDoraIndicatorIndex - 2 * static_cast<int>(n_kan_doras);
                cm.dora_indicators[n_kan_doras] =
                    static_cast<i8>(__ldg(batch.deck + deck_idx(lane, dora_ix)));
                if (enable_ura_dora) {
                    cm.ura_dora_indicators[n_kan_doras] =
                        static_cast<i8>(__ldg(batch.deck + deck_idx(lane, dora_ix - 1)));
                }
            }
        };
        if (n_kan_doras < total_n_kan) {
            flip_kan_dora();
        }
        if (is_closed_kan) {
            flip_kan_dora();
        }
        batch.history[aosoa_idx(lane, kActionHistoryLength, static_cast<int>(round_step))] =
            pack_history_entry(cur, action, -1);

        if (is_closed_kan) {
            batch.melds[aosoa_idx(lane, 16, cur * kMaxMelds + old_mcnt)] =
                meld_make(action, self_type, 0);
        } else if (is_added_kan) {
            batch.melds[aosoa_idx(lane, 16, cur * kMaxMelds + pon_slot)] =
                meld_make(action, self_type, pon_src);
            bool has_pon = false;
#pragma unroll 1
            for (int s = 0; s < old_mcnt; ++s) {
                const u16 mv = batch.melds[aosoa_idx(lane, 16, cur * kMaxMelds + s)];
                if (meld_is_pon(mv)) {
                    has_pon = true;
                }
            }
            if (has_pon) {
                dmeta |= 1U << static_cast<u32>(24 + cur);
            } else {
                dmeta &= ~(1U << static_cast<u32>(24 + cur));
            }
            flags1 = (flags1 & ~(7U << 12U)) | (static_cast<u32>(cur + 1) << 12U);
        } else {
            const int last = static_cast<int>((flags1 >> 12U) & 7U) - 1;
            const int src = (last - cur + kPlayers) & 3;
            const int target = static_cast<int>((flags1 >> 21U) & 0x3FU) - 1;
            batch.melds[aosoa_idx(lane, 16, cur * kMaxMelds + old_mcnt)] =
                meld_make(kActionOpenKan, target, src);
            const u32 last_dcnt = (dmeta >> static_cast<u32>(last * 5)) & 0x1FU;
            if (last_dcnt > 0U) {
                const u32 ridx =
                    aosoa_idx(lane, 96, last * kMaxRiverTiles + static_cast<int>(last_dcnt - 1U));
                batch.river[ridx] = river_mark_claimed(batch.river[ridx], kActionOpenKan, src);
            }
            flags0 &= ~(1U << static_cast<u32>(24 + cur));
            flags0 &= ~(1U << static_cast<u32>(20 + cur));
            flags1 &= ~(1U << static_cast<u32>(last));
        }

        hz_r += 1U << 27U;
        hot[hidx(kHandM0 + cur)] = hm_r;
        hot[hidx(kHandP0 + cur)] = hp_r;
        hot[hidx(kHandS0 + cur)] = hs_r;
        hot[hidx(kHandZ0 + cur)] = hz_r;

        hot[hidx(kCanWinLo0 + cur)] = static_cast<u32>(cw_new);
        u32 hi_new = (hi_yaku & ~(3U << static_cast<u32>(cur * 2))) |
            (((static_cast<u32>(cw_new >> 32U) & 3U) << static_cast<u32>(cur * 2)));
        const u32 old_tb = (cold_act >> 16U) & 0xFU;
        const u32 new_tb = (old_tb & ~(1U << static_cast<u32>(cur))) |
            ((cw_new != 0ULL) ? (1U << static_cast<u32>(cur)) : 0U);
        hi_new = (hi_new & 0xFFFFU) | (static_cast<u32>(tile_for_yaku & 0xFF) << 16U) |
            (static_cast<u32>(rinshan_tile & 0xFF) << 24U);
        hot[hidx(kHiMasksAndYaku)] = hi_new;

        flags0 &= ~(0xFU << 12U);
        flags1 &= ~((0x3FU << 15U) | (0x3FU << 21U) | (1U << 27U) | (1U << 28U) | (1U << 30U));
        flags1 |= (static_cast<u32>(rinshan_tile + 1) << 15U) | (1U << 29U);
        hot[hidx(kFlags0)] = flags0;
        hot[hidx(kFlags1)] = flags1;

        rpack =
            (rpack & ~(0xFFU << 8U) |
             (static_cast<u32>(static_cast<u8>(static_cast<i8>(new_last_deck_ix))) << 8U));
        rpack = (rpack & ~((0xFFU << 16U) | (7U << 24U))) | (((round_step + 1U) & 0xFFU) << 16U) |
            (n_kan_doras << 24U);
        hot[hidx(kRoundPack)] = rpack;

        u32 m0 = 0U;
        u32 m1 = 0U;
        build_discard_mask37(hm_r, hp_r, hs_r, hz_r, m0, m1);
        if (rinshan_tile >= kTileTypes ||
            kan_face_count(fast_tile_type(rinshan_tile), hm_r, hp_r, hs_r, hz_r) < 2U) {
            clear_face_from_mask37(rinshan_tile, m0, m1);
        }
        u32 m2 = 1U << static_cast<u32>(kActionTsumogiri - 64);
        if (total_n_kan + 1U < static_cast<u32>(kMaxKansPerRound) &&
            next_deck_ix >= new_last_deck_ix) {
            const u64 kan34 = static_cast<u64>(pack9_step3((hm_r >> 2U) & 0x01249249U)) |
                (static_cast<u64>(pack9_step3((hp_r >> 2U) & 0x01249249U)) << 9U) |
                (static_cast<u64>(pack9_step3((hs_r >> 2U) & 0x01249249U)) << 18U) |
                (static_cast<u64>(pack7_step3((hz_r >> 2U) & 0x00049249U)) << 27U);
            u64 added34 = 0ULL;
            if (((dmeta >> static_cast<u32>(24 + cur)) & 1U) != 0U) {
#pragma unroll 1
                for (int s = 0; s < old_mcnt; ++s) {
                    const u16 mv = batch.melds[aosoa_idx(lane, 16, cur * kMaxMelds + s)];
                    if (meld_is_pon(mv)) {
                        const int mt = meld_target_type(mv);
                        const int mg = fast_tile_group(mt);
                        const int mi = mt - mg * 9;
                        const u32 mw =
                            (mg == 0) ? hm_r : ((mg == 1) ? hp_r : ((mg == 2) ? hs_r : hz_r));
                        if (((mw >> static_cast<u32>(mi * 3)) & 7U) == 1U) {
                            added34 |= 1ULL << static_cast<u32>(mt);
                        }
                    }
                }
            }
            const u64 all_kan = kan34 | added34;
            m1 |= static_cast<u32>(all_kan << 5U);
            m2 |= static_cast<u32>(all_kan >> 27U);
        }

        hot[hidx(kClaimLo)] = 0U;
        hot[hidx(kClaimHi)] = 0U;
        u32* const pm = batch.pmask + aosoa_idx(lane, 12, 0);
#pragma unroll 1
        for (int f = 0; f < 12; ++f) {
            pm[static_cast<u32>(f) << 5U] = 0U;
        }
        u32* const pm_cur = batch.pmask + aosoa_idx(lane, 12, cur * 3);
        pm_cur[0] = m0;
        pm_cur[32] = m1;
        pm_cur[64] = m2;
        hot[hidx(kEnvMask0)] = m0;
        hot[hidx(kEnvMask1)] = m1;
        hot[hidx(kEnvMask2)] = m2;
        hot[hidx(kDiscAndMeta)] = (dmeta & ~(7U << 29U)) | (1U << 28U);

#pragma unroll
        for (int p = 0; p < kPlayers; ++p) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                cm.has_yaku[p][c] = 0U;
                cm.fan[p][c] = 0;
                cm.fu[p][c] = 0;
            }
        }

        hot[hidx(kStepCount)] += 1U;
        hot[hidx(kDecDone)] += 1U;
        hot[hidx(kColdAction)] = 0x100U | (new_tb << 16U);
    }
}

}  // namespace

void launch_fast_kan_with_rules(
    DeviceBatch batch,
    Tables tables,
    const RuleConfig& rules,
    cudaStream_t stream
) {
    const unsigned int max_kan_blocks = 16U * query_device_sm_count();
    const unsigned int games_u = static_cast<unsigned int>(batch.games);
    const unsigned int blocks = (games_u < max_kan_blocks) ? games_u : max_kan_blocks;
    if (blocks == 0U) {
        return;
    }
    const u32 rule_flags = (rules.enable_kokushi_ankan_chankan ? kKanRuleKokushiAnkan : 0U) |
        (rules.enable_kan_dora ? kKanRuleKanDora : 0U) |
        (rules.enable_ura_dora ? kKanRuleUraDora : 0U) |
        (rules.use_red_fives ? kKanRuleRedFives : 0U);
    fast_kan_kernel<<<blocks, kKanBlockThreads, 0, stream>>>(batch, tables, rule_flags);
}

void launch_fast_kan(DeviceBatch batch, Tables tables, cudaStream_t stream) {
    launch_fast_kan_with_rules(batch, tables, RuleConfig{}, stream);
}

}  // namespace mahcu::fast
