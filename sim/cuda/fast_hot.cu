// Register-resident + shared-memory-hand hot fast-path CUDA kernel for h3sim.
//
// Design for RTX 5070 (sm_120, 48 SMs, 64K regs/SM, 100 KB smem/SM):
// - The 16 packed hand words per game (`4 suits/honors x 4 players`) live in
//   bank-conflict-free transposed shared memory `sh_h[16][64]` (4 KB/block):
//   for any per-thread player `p` and group `g`, thread `t` hits bank
//   `((g*4 + p) * 64 + t) % 32 == t % 32` (zero bank conflicts even under
//   full warp divergence).
// - Direct `sh_h[group*4 + p][tid]` indexing eliminates 4-way branch trees,
//   keeps SASS compact to avoid L0 I-cache (`no_instruction`) stalls, and holds
//   register usage to 48 regs with zero local spills (20 blocks/SM = 40 warps/SM
//   = 83.3% theoretical occupancy, 2 warps/block for minimal intra-block tail).
#include "fast_state.hpp"

#include <cuda_runtime.h>

namespace h3sim::fast {
namespace {

constexpr unsigned int kHotBlockThreads = 64;
constexpr u64 kOrphanBitMask = (1ULL << 0) | (1ULL << 8) | (1ULL << 9) | (1ULL << 17) |
                               (1ULL << 18) | (1ULL << 26) | (0x7FULL << 27);

__device__ __forceinline__ int fast_tile_type(int face) {
    return (face >= kTileTypes) ? ((face - kTileTypes) * 9 + 4) : face;
}

__device__ __forceinline__ int fast_tile_group(int type) {
    // Exact floor(type / 9) for 0 <= type <= 33 on ALU Lite (avoids half-rate IMAD).
    return (type >= 9 ? 1 : 0) + (type >= 18 ? 1 : 0) + (type >= 27 ? 1 : 0);
}

__device__ __forceinline__ bool fast_is_orphan(int type) {
    return ((kOrphanBitMask >> static_cast<u32>(type)) & 1ULL) != 0ULL;
}

__device__ __forceinline__ u32 sh_folded_count(const u32 sh_h[16][kHotBlockThreads], int p,
                                               int tid, int type) {
    const int g = fast_tile_group(type);
    const int idx = type - g * 9;
    return (sh_h[g * 4 + p][tid] >> static_cast<u32>(idx * 3)) & 7U;
}

__device__ __forceinline__ u32 sh_face_count(const u32 sh_h[16][kHotBlockThreads], int p, int tid,
                                             int face) {
    if (face >= kTileTypes) {
        return (sh_h[12 + p][tid] >> static_cast<u32>(21 + (face - kTileTypes))) & 1U;
    }
    const u32 folded = sh_folded_count(sh_h, p, tid, face);
    if (face == 4 || face == 13 || face == 22) {
        const int s = fast_tile_group(face);
        return folded - ((sh_h[12 + p][tid] >> static_cast<u32>(21 + s)) & 1U);
    }
    return folded;
}

__device__ __forceinline__ void sh_add_face(u32 sh_h[16][kHotBlockThreads], int p, int tid,
                                            int face, int amount) {
    const int type = fast_tile_type(face);
    const int g = fast_tile_group(type);
    const int idx = type - g * 9;
    const u32 amt = static_cast<u32>(amount);
    const u32 delta = (amt << static_cast<u32>(idx * 3)) + ((g < 3) ? (amt << 27U) : 0U);
    sh_h[g * 4 + p][tid] += delta;
    if (face >= kTileTypes) {
        sh_h[12 + p][tid] |= 1U << static_cast<u32>(21 + (face - kTileTypes));
    }
}

__device__ __forceinline__ void sh_sub_face(u32 sh_h[16][kHotBlockThreads], int p, int tid,
                                            int face, int amount) {
    const int type = fast_tile_type(face);
    const int g = fast_tile_group(type);
    const int idx = type - g * 9;
    const u32 amt = static_cast<u32>(amount);
    const u32 delta = (amt << static_cast<u32>(idx * 3)) + ((g < 3) ? (amt << 27U) : 0U);
    sh_h[g * 4 + p][tid] -= delta;
    if (face >= kTileTypes) {
        sh_h[12 + p][tid] &= ~(1U << static_cast<u32>(21 + (face - kTileTypes)));
    }
}

__device__ __forceinline__ bool ldg_hand_melds(const Tables &tables, int code) {
    const u32 c = static_cast<u32>(code);
    return ((__ldg(tables.hand_bits + (c >> 5U)) >> (c & 31U)) & 1U) != 0U;
}

__device__ __forceinline__ u8 ldg_suit_flags(const Tables &tables, int code) {
    const u32 c = static_cast<u32>(code);
    return static_cast<u8>((__ldg(tables.suit_flags + (c >> 2U)) >> ((c & 3U) * 2U)) & 3U);
}

__device__ __forceinline__ void build_discard_mask37(u32 hm, u32 hp, u32 hs, u32 hz, u32 &d0,
                                                     u32 &d1) {
    u32 bm = pack9_step3((hm | (hm >> 1U) | (hm >> 2U)) & 0x01249249U);
    u32 bp = pack9_step3((hp | (hp >> 1U) | (hp >> 2U)) & 0x01249249U);
    u32 bs = pack9_step3((hs | (hs >> 1U) | (hs >> 2U)) & 0x01249249U);
    const u32 bz = pack7_step3((hz | (hz >> 1U) | (hz >> 2U)) & 0x00049249U);
    const u32 cm = (((hz >> 21U) & 1U) & ((((hm >> 12U) & 7U) == 1U) ? 1U : 0U)) << 4U;
    const u32 cp = (((hz >> 22U) & 1U) & ((((hp >> 12U) & 7U) == 1U) ? 1U : 0U)) << 4U;
    const u32 cs = (((hz >> 23U) & 1U) & ((((hs >> 12U) & 7U) == 1U) ? 1U : 0U)) << 4U;
    bm &= ~cm;
    bp &= ~cp;
    bs &= ~cs;
    d0 = bm | (bp << 9U) | (bs << 18U) | ((bz & 0x1FU) << 27U);
    d1 = (bz >> 5U) | (((hz >> 21U) & 7U) << 2U);
}

__device__ __forceinline__ void clear_type_from_mask37(int type, u32 &d0, u32 &d1) {
    d0 &= (type < 32) ? ~(1U << static_cast<u32>(type)) : ~0U;
    const u32 hi_bit = (type >= 32) ? (1U << static_cast<u32>(type - 32)) : 0U;
    const u32 red_bit = (type == 4) ? (1U << 2U)
                                    : ((type == 13) ? (1U << 3U) : ((type == 22) ? (1U << 4U) : 0U));
    d1 &= ~(hi_bit | red_bit);
}

__device__ __forceinline__ void clear_face_from_mask37(int face, u32 &d0, u32 &d1) {
    d0 &= (face < 32) ? ~(1U << static_cast<u32>(face)) : ~0U;
    d1 &= (face >= 32) ? ~(1U << static_cast<u32>(face - 32)) : ~0U;
}

__device__ __forceinline__ u64 fast_can_win_slow(const Tables &tables, u32 hm, u32 hp, u32 hs, u32 hz,
                                                 int base_heads, int bad_h, int pairs, u32 ok_mask) {
    // ok_mask bits: 0..2 = known[0..2], 3..5 = known_val[0..2]
    bool vm = ((ok_mask >> 3U) & 1U) != 0U;
    bool vp = ((ok_mask >> 4U) & 1U) != 0U;
    bool vs = ((ok_mask >> 5U) & 1U) != 0U;
    if ((ok_mask & 1U) == 0U) {
        vm = ldg_hand_melds(tables, suit_code_from_word(hm));
    }
    if ((ok_mask & 2U) == 0U) {
        vp = ldg_hand_melds(tables, suit_code_from_word(hp));
    }
    if ((ok_mask & 4U) == 0U) {
        vs = ldg_hand_melds(tables, suit_code_from_word(hs));
    }

    u64 out = 0ULL;
    const int bad_s = (!vm ? 1 : 0) + (!vp ? 1 : 0) + (!vs ? 1 : 0);
    if (bad_s + bad_h <= 1 && base_heads <= 2) {
        if (bad_h == 0) {
            #pragma unroll 1
            for (int s = 0; s < 3; ++s) {
                const bool other_ok = (s == 0) ? (vp && vs) : (s == 1) ? (vm && vs) : (vm && vp);
                if (!other_ok) {
                    continue;
                }
                const u32 w = (s == 0) ? hm : (s == 1) ? hp : hs;
                const u32 rem = mod3_small(w >> 27U);
                const u32 rem_next = (rem == 2U) ? 0U : (rem + 1U);
                if (rem_next == 1U) {
                    continue;
                }
                const int heads_after =
                        base_heads - (rem == 2U ? 1 : 0) + (rem_next == 2U ? 1 : 0);
                if (heads_after != 1) {
                    continue;
                }
                const int bc = suit_code_from_word(w);
                u32 p5 = 1U;
                #pragma unroll 1
                for (int r = 8; r >= 0; --r) {
                    if (((w >> static_cast<u32>(r * 3)) & 7U) < 4U &&
                        ldg_hand_melds(tables, bc + static_cast<int>(p5))) {
                        out |= 1ULL << static_cast<u32>(s * 9 + r);
                    }
                    p5 += p5 << 2U;
                }
            }
        }
        if (bad_s == 0) {
            const u32 hb0 = hz & 0x00049249U;
            const u32 hb1 = (hz >> 1U) & 0x00049249U;
            const u32 hb2 = (hz >> 2U) & 0x00049249U;
            if (bad_h == 1 && base_heads == 0) {
                const u32 single_h = hb0 & ~hb1 & ~hb2;
                if (single_h != 0U) {
                    out |= static_cast<u64>(pack7_step3(single_h)) << 27U;
                }
            } else if (bad_h == 0 && base_heads == 2) {
                out |= static_cast<u64>(pack7_step3(hb1 & ~hb0)) << 27U;
            }
        }
    }

    if (pairs == 6) {
        const u32 s_m = pack9_step3((hm & ~(hm >> 1U) & ~(hm >> 2U)) & 0x01249249U);
        const u32 s_p = pack9_step3((hp & ~(hp >> 1U) & ~(hp >> 2U)) & 0x01249249U);
        const u32 s_s = pack9_step3((hs & ~(hs >> 1U) & ~(hs >> 2U)) & 0x01249249U);
        const u32 s_z = pack7_step3((hz & ~(hz >> 1U) & ~(hz >> 2U)) & 0x00049249U);
        out |= static_cast<u64>(s_m) | (static_cast<u64>(s_p) << 9U) |
               (static_cast<u64>(s_s) << 18U) | (static_cast<u64>(s_z) << 27U);
    }

    return out;
}

__device__ __forceinline__ u64 fast_can_win_mask(const Tables &tables, u32 hm, u32 hp, u32 hs,
                                                 u32 hz) {
    const u32 hb0 = hz & 0x00049249U;
    const u32 hb1 = (hz >> 1U) & 0x00049249U;
    const u32 hb2 = (hz >> 2U) & 0x00049249U;
    const int bad_h = popcnt32((hb0 & ~hb1) | hb2);
    const int h_heads = popcnt32(hb1 & ~hb0);

    const u32 rm = mod3_small(hm >> 27U);
    const u32 rp = mod3_small(hp >> 27U);
    const u32 rs = mod3_small(hs >> 27U);
    const int base_heads = h_heads + (rm == 2U ? 1 : 0) + (rp == 2U ? 1 : 0) + (rs == 2U ? 1 : 0);

    bool vm = false;
    bool vp = false;
    bool vs = false;
    const bool km = fast_suit_melds_known(hm, vm);
    const bool kp = fast_suit_melds_known(hp, vp);
    const bool ks = fast_suit_melds_known(hs, vs);
    const int guar_bad =
            bad_h + ((km && !vm) ? 1 : 0) + ((kp && !vp) ? 1 : 0) + ((ks && !vs) ? 1 : 0);

    const u32 suit_pairs = ((~hm & (hm >> 1U)) & 0x01249249U) |
                           (((~hp & (hp >> 1U)) & 0x01249249U) << 1U) |
                           (((~hs & (hs >> 1U)) & 0x01249249U) << 2U);
    const int pairs = h_heads + popcnt32(suit_pairs);

    if ((guar_bad > 1 || base_heads > 2) && pairs < 6) {
        return 0ULL;
    }
    const u32 ok_mask = (km ? 1U : 0U) | (kp ? 2U : 0U) | (ks ? 4U : 0U) | (vm ? 8U : 0U) |
                        (vp ? 16U : 0U) | (vs ? 32U : 0U);
    return fast_can_win_slow(tables, hm, hp, hs, hz, base_heads, bad_h, pairs, ok_mask);
}

__device__ __forceinline__ bool fast_prove_not_riichi(const Tables &tables, u32 hm, u32 hp, u32 hs,
                                                      u32 hz) {
    const u32 hb0 = hz & 0x00049249U;
    const u32 hb1 = (hz >> 1U) & 0x00049249U;
    const u32 hb2 = (hz >> 2U) & 0x00049249U;
    const int bad_h = popcnt32((hb0 & ~hb1) | hb2);
    const int h_pairs = popcnt32(hb1 & ~hb0);

    const u32 suit_pairs = ((~hm & (hm >> 1U)) & 0x01249249U) |
                           (((~hp & (hp >> 1U)) & 0x01249249U) << 1U) |
                           (((~hs & (hs >> 1U)) & 0x01249249U) << 2U);
    const int pairs = h_pairs + popcnt32(suit_pairs);
    if (pairs >= 5) {
        return false;
    }

    const int simple_sum =
            static_cast<int>((hm >> 27U) - (hm & 7U) - ((hm >> 24U) & 7U) + (hp >> 27U) -
                             (hp & 7U) - ((hp >> 24U) & 7U) + (hs >> 27U) - (hs & 7U) -
                             ((hs >> 24U) & 7U));
    if (simple_sum <= 1) {
        return false;
    }

    const int base_pairs = h_pairs + (mod3_small(hm >> 27U) == 2U ? 1 : 0) +
                           (mod3_small(hp >> 27U) == 2U ? 1 : 0) +
                           (mod3_small(hs >> 27U) == 2U ? 1 : 0);
    if (base_pairs >= 3) {
        return true;
    }

    bool vm = false;
    bool vp = false;
    bool vs = false;
    const bool km = fast_suit_melds_known(hm, vm);
    const bool kp = fast_suit_melds_known(hp, vp);
    const bool ks = fast_suit_melds_known(hs, vs);
    int incomp = bad_h + ((km && !vm) ? 1 : 0) + ((kp && !vp) ? 1 : 0) + ((ks && !vs) ? 1 : 0);
    if (incomp >= 3) {
        return true;
    }
    if (!km && (ldg_suit_flags(tables, suit_code_from_word(hm)) & kSuitComplete) == 0U) {
        ++incomp;
    }
    if (!kp && (ldg_suit_flags(tables, suit_code_from_word(hp)) & kSuitComplete) == 0U) {
        ++incomp;
    }
    if (!ks && (ldg_suit_flags(tables, suit_code_from_word(hs)) & kSuitComplete) == 0U) {
        ++incomp;
    }
    return incomp >= 3;
}

__device__ __forceinline__ bool chi_has_legal_discard(const u32 sh_h[16][kHotBlockThreads], int p,
                                                      int tid, int suit, int rank, int idx) {
    const u32 other_sum = ((suit != 0) ? (sh_h[p][tid] >> 27U) : 0U) +
                          ((suit != 1) ? (sh_h[4 + p][tid] >> 27U) : 0U) +
                          ((suit != 2) ? (sh_h[8 + p][tid] >> 27U) : 0U) +
                          (sh_h[12 + p][tid] & 0x001FFFFFU);
    if (other_sum != 0U) {
        return true;
    }
    u32 w = sh_h[suit * 4 + p][tid];
    const int start = rank - idx;
    for (int off = 0; off < 3; ++off) {
        const int r = start + off;
        if (r != rank) {
            w -= (1U << static_cast<u32>(r * 3)) + (1U << 27U);
        }
    }
    u32 bits = pack9_step3((w | (w >> 1U) | (w >> 2U)) & 0x01249249U);
    bits &= ~(1U << static_cast<u32>(rank));
    if (idx == 0 && rank != 6) {
        bits &= ~(1U << static_cast<u32>(rank + 3));
    } else if (idx == 2 && rank != 2) {
        bits &= ~(1U << static_cast<u32>(rank - 3));
    }
    return bits != 0U;
}

__device__ __forceinline__ u32 compute_chi_claims(const u32 sh_h[16][kHotBlockThreads], int p,
                                                  int tid, int suit, int rank) {
    const u32 w = sh_h[suit * 4 + p][tid];
    const u32 has_red = (sh_h[12 + p][tid] >> static_cast<u32>(21 + suit)) & 1U;

    u32 mask = 0U;
    #pragma unroll 1
    for (int idx = 0; idx < 3; ++idx) {
        const int start = rank - idx;
        if (start < 0 || start > 6) {
            continue;
        }
        const int r1 = (idx == 0) ? (rank + 1) : (rank - 1);
        const int r2 = (idx == 2) ? (rank - 2) : ((idx == 1) ? (rank + 1) : (rank + 2));
        const u32 f1 = (w >> static_cast<u32>(r1 * 3)) & 7U;
        const u32 f2 = (w >> static_cast<u32>(r2 * 3)) & 7U;
        if (f1 == 0U || f2 == 0U) {
            continue;
        }
        const u32 b1 = f1 - ((r1 == 4) ? has_red : 0U);
        const u32 b2 = f2 - ((r2 == 4) ? has_red : 0U);
        const bool blk = (b1 > 0U && b2 > 0U);
        const bool red = (has_red != 0U) && (r1 == 4 || r2 == 4);
        if ((blk || red) && chi_has_legal_discard(sh_h, p, tid, suit, rank, idx)) {
            const u32 bit_base = static_cast<u32>(4 + idx * 2);
            mask |= (blk ? (1U << bit_base) : 0U) | (red ? (1U << (bit_base + 1U)) : 0U);
        }
    }
    return mask;
}

__device__ __forceinline__ int claim_priority(u32 c) {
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

__device__ __forceinline__ bool find_next_meld(u32 claim_lo, u32 claim_hi, int &best_p) {
    int best_prio = -1;
    best_p = 0;
    for (int p = 0; p < 4; ++p) {
        const int pr = claim_priority(get_claim(claim_lo, claim_hi, p));
        if (pr > best_prio) {
            best_prio = pr;
            best_p = p;
        }
    }
    return best_prio >= 0;
}

// On the hot path (no Ron claims), at most one seat can hold Pon/OpenKan (only
// 3 copies of the discarded tile remain) and find_next_meld dispatches Pon/Kan
// strictly before Chi, so the active claimant's open row is its full claim row.
__device__ __forceinline__ u32 open_claims_no_ron(u32 claim_lo, u32 claim_hi, int player) {
    return get_claim(claim_lo, claim_hi, player);
}

__device__ __forceinline__ void write_pmask_row(const DeviceBatch &batch, int lane, int p, u32 m0,
                                                u32 m1, u32 m2) {
    u32 *const row = batch.pmask + aosoa_idx(lane, 12, p * 3);
    row[0] = m0;
    row[32] = m1;
    row[64] = m2;
}

__global__ __launch_bounds__(kHotBlockThreads, 20) void self_play_hot_kernel(
        DeviceBatch batch, Tables tables, int target_decisions, int burst_limit, u64 base_seed,
        int init_rng) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane32 = tid & 31;
    const int lane = static_cast<int>(blockIdx.x * kHotBlockThreads) + tid;
    const bool in_bounds = (lane < batch.games);
    const u32 warp_id = static_cast<u32>(lane) >> 5U;

    __shared__ u32 sh_h[16][kHotBlockThreads];

    u32 *const hot_lane = batch.hot + (((warp_id * static_cast<u32>(kHotWords)) << 5U) |
                                       static_cast<u32>(lane32));
    auto hot_at = [hot_lane](int f) -> u32 & { return hot_lane[static_cast<u32>(f) << 5U]; };

    const u32 init_dec =
            (!in_bounds) ? static_cast<u32>(target_decisions)
                         : ((init_rng != 0) ? 0U : hot_at(kDecDone));
    const bool active_lane = in_bounds && (static_cast<int>(init_dec) < target_decisions);
    if (__ballot_sync(0xFFFFFFFFU, active_lane) == 0U) {
        return;
    }
    bool needs_cold = false;
    bool still_unfinished = false;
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
    int max_steps = (rem_target < burst_limit) ? rem_target : burst_limit;
    if (max_steps > 255) {
        max_steps = 255;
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
    if (init_rng != 0) {
        rng.state = lane_seed(base_seed, lane) ^ 0xC0FFEE123456789ULL;
    } else {
        rng.state = static_cast<u64>(hot_at(kRngLo)) | (static_cast<u64>(hot_at(kRngHi)) << 32U);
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
        ctrl = (ctrl & 0x808FFFFFU) | (mode << 20U) | (static_cast<u32>((act + 1) & 0x7F) << 24U);
    };

    while ((ctrl & 0xFFU) < ((ctrl >> 8U) & 0xFFU)) {
        if (((rpack >> 28U) & 3U) != 0U) {
            set_cold(kColdResetOnly, -1);
            break;
        }

        const int action = choose_action_bitmask(m0, m1, m2, rng);

        const bool is_discard = (action < kTileTypesWithRed) || (action == kActionTsumogiri);
        const bool is_pon = (action == kActionPon) || (action == kActionPonRed);
        const bool is_chi = (action >= kActionChiL) && (action <= kActionChiRRed);
        const bool is_pass = (action == kActionPass);

        if (!is_discard && !is_pon && !is_chi && !is_pass) {
            set_cold(kColdFullStep, action);
            break;
        }

        const bool can_kan = ((ctrl >> 23U) & 1U) != 0U;
        const bool kan_dora_pending = (ctrl >> 31U) != 0U;
        const int next_deck_ix = static_cast<int>(static_cast<i8>(rpack & 0xFFU));
        const int last_deck_ix = static_cast<int>(static_cast<i8>((rpack >> 8U) & 0xFFU));
        const u32 round_step = (rpack >> 16U) & 0xFFU;

        if (((flags0 >> 4U) & 0xFU) != 0U || kan_dora_pending ||
            ((flags1 >> 29U) & 3U) != 0U || next_deck_ix <= last_deck_ix ||
            round_step >= static_cast<u32>(kActionHistoryLength - 1)) {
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
            const int next_tile =
                    static_cast<int>(__ldg(batch.deck + aosoa_idx(lane, kPhysicalTiles, next_deck_ix)));
            u32 rm_lo = hot_at(kRiverMaskLo0 + cur);

            // Tentatively subtract from shared hand and compute win mask + kokushi guard.
            sh_sub_face(sh_h, cur, tid, tile, 1);
            const u32 hm_a = sh_h[cur][tid];
            const u32 hp_a = sh_h[4 + cur][tid];
            const u32 hs_a = sh_h[8 + cur][tid];
            const u32 hz_a = sh_h[12 + cur][tid];
            const bool kok_cand = (((hm_a | hp_a | hs_a) & 0x00FFFFF8U) == 0U) &&
                                  (((hz_a >> 24U) & 7U) == 0U);
            const u64 cw_cur = kok_cand ? 0ULL : fast_can_win_mask(tables, hm_a, hp_a, hs_a, hz_a);

            const int left = (cur + 1) & 3;
            bool yaku_hit = false;
            if ((ctrl & 0x000F0000U) != 0U) {
                const int ntype = fast_tile_type(next_tile);
                yaku_hit = cw_has_bit(left, ntype);
                for (int p = 0; p < 4; ++p) {
                    if (p != cur && cw_has_bit(p, ttype)) {
                        yaku_hit = true;
                    }
                }
            }
            if (yaku_hit || kok_cand) {
                sh_add_face(sh_h, cur, tid, tile, 1);
                set_cold(kColdFullStep, action);
                break;
            }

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
                const u32 folded = (sh_h[tgroup * 4 + p][tid] >> static_cast<u32>(tidx * 3)) & 7U;
                if (folded >= 2U) {
                    if (is_five) {
                        const u32 hr = (sh_h[12 + p][tid] >> static_cast<u32>(21 + tgroup)) & 1U;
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
                    c |= compute_chi_claims(sh_h, p, tid, tgroup, tidx);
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
                    write_pmask_row(batch, lane, p, 0U, 0U, get_claim(new_clo, new_chi, p) << 10U);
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
                    const bool take_red =
                            red_chi && is_five_type(face) &&
                            (((sh_h[12 + cur][tid] >> static_cast<u32>(21 + fast_tile_group(face))) &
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
                const u32 ridx =
                        aosoa_idx(lane, 96, last * kMaxRiverTiles + static_cast<int>(last_dcnt - 1U));
                batch.river[ridx] = river_mark_claimed(batch.river[ridx], action, src);
            }

            build_discard_mask37(sh_h[cur][tid], sh_h[4 + cur][tid], sh_h[8 + cur][tid],
                                 sh_h[12 + cur][tid], m0, m1);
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
            u32 *const pm_base = batch.pmask + aosoa_idx(lane, 12, 0);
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
            const int new_tile =
                    (drawn_tile >= 0)
                            ? drawn_tile
                            : static_cast<int>(
                                      __ldg(batch.deck + aosoa_idx(lane, kPhysicalTiles, next_deck_ix)));
            const int new_type = fast_tile_type(new_tile);
            const bool can_tsumo = cw_has_bit(draw_p, new_type);

            const u32 total_melds = ((sh_h[12][tid] >> 24U) & 7U) + ((sh_h[13][tid] >> 24U) & 7U) +
                                    ((sh_h[14][tid] >> 24U) & 7U) + ((sh_h[15][tid] >> 24U) & 7U);
            bool four_wind = false;
            if (next_deck_ix >= kFirstDrawIndex - kPlayers && total_melds == 0U) {
                const bool all_disc = ((dmeta & 0x1FU) > 0U) && (((dmeta >> 5U) & 0x1FU) > 0U) &&
                                      (((dmeta >> 10U) & 0x1FU) > 0U) &&
                                      (((dmeta >> 15U) & 0x1FU) > 0U);
                if (all_disc) {
                    const u32 fr = hot_at(kFirstRiver);
                    const u32 f0 = fr & 0xFFU;
                    four_wind = (f0 >= 27U && f0 < 31U) && (((fr >> 8U) & 0xFFU) == f0) &&
                                (((fr >> 16U) & 0xFFU) == f0) && (((fr >> 24U) & 0xFFU) == f0);
                }
            }

            if (riichi_bits == 0xFU || can_tsumo || four_wind) {
                set_cold(kColdAdvanceOnly, -1);
                break;
            }

            if (is_riichi) {
                if (sh_folded_count(sh_h, draw_p, tid, new_type) == 3U && can_kan) {
                    set_cold(kColdAdvanceOnly, -1);
                    break;
                }
                sh_add_face(sh_h, draw_p, tid, new_tile, 1);
                rpack = (rpack & ~0xFFU) | static_cast<u32>(static_cast<u8>(next_deck_ix - 1));
                flags1 = (flags1 & ~(0x3FU << 15U)) | (static_cast<u32>(new_tile + 1) << 15U);
                flags1 &= ~(1U << 27U);
                m0 = 0U;
                m1 = 0U;
                m2 = 1U << (kActionTsumogiri - 64);
                write_pmask_row(batch, lane, draw_p, 0U, 0U, m2);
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
            if (concealed && afford && (next_deck_ix - last_deck_ix >= kMinLiveDrawsForRiichi)) {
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

            if (can_kan) {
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
                        const u16 meld = batch.melds[aosoa_idx(lane, 16, draw_p * kMaxMelds + s)];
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

            if (next_deck_ix >= kFirstDrawIndex - kPlayers + 1 && total_melds == 0U) {
                const int okinds = ((hm & 7U) != 0U ? 1 : 0) + (((hm >> 24U) & 7U) != 0U ? 1 : 0) +
                                   ((hp & 7U) != 0U ? 1 : 0) + (((hp >> 24U) & 7U) != 0U ? 1 : 0) +
                                   ((hs & 7U) != 0U ? 1 : 0) + (((hs >> 24U) & 7U) != 0U ? 1 : 0) +
                                   popcnt32(pack7_step3((hz | (hz >> 1U) | (hz >> 2U)) & 0x00049249U));
                if (okinds >= 9) {
                    nm2 |= 1U << (kActionKyuushu - 64);
                }
            }

            flags0 &= ~(1U << static_cast<u32>(20 + draw_p));
            rpack = (rpack & ~0xFFU) | static_cast<u32>(static_cast<u8>(next_deck_ix - 1));
            flags1 = (flags1 & ~(0x3FU << 15U)) | (static_cast<u32>(new_tile + 1) << 15U);
            flags1 &= ~(1U << 27U);
            m0 = nm0;
            m1 = nm1;
            m2 = nm2;
            write_pmask_row(batch, lane, draw_p, m0, m1, m2);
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
    hot_at(kRngLo) = static_cast<u32>(rng.state);
    hot_at(kRngHi) = static_cast<u32>(rng.state >> 32U);
    const u32 step_delta = steps + (cold_mode == kColdAdvanceOnly ? 1U : 0U);
    if (step_delta != 0U) {
        hot_at(kStepCount) = hot_at(kStepCount) + step_delta;
    }
    hot_at(kDecDone) = dec_done;
    const u32 prev_ca = hot_at(kColdAction);
    const u32 rew_zero_bit = (step_delta != 0U) ? 0x100U : (prev_ca & 0x100U);
    hot_at(kColdAction) = cold_act_p1 | rew_zero_bit | (ctrl & 0x000F0000U);

    needs_cold = (cold_mode != kColdNone);
    still_unfinished =
            (static_cast<int>(dec_done) + (needs_cold ? 1 : 0)) < target_decisions;
        } // if (active_lane)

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
        if (__ballot_sync(0xFFFFFFFFU, still_unfinished) != 0U && lane32 == 0) {
            atomicAdd(batch.unfinished, 1U);
        }
}

} // namespace

void launch_fast_hot_burst(DeviceBatch batch, Tables tables, int target_decisions, int burst_limit,
                           u64 base_seed, bool init_rng, cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        (void)cudaFuncSetAttribute(self_play_hot_kernel,
                                   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        configured = true;
    }
    const unsigned int blocks =
            (static_cast<unsigned int>(batch.games) + kHotBlockThreads - 1U) / kHotBlockThreads;
    self_play_hot_kernel<<<blocks, kHotBlockThreads, 0, stream>>>(
            batch, tables, target_decisions, burst_limit, base_seed, init_rng ? 1 : 0);
}

} // namespace h3sim::fast
