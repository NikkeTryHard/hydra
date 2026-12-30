#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "mortal_sp_args.cuh"
#include "mortal_sp_cache.cuh"
#include "mortal_sp_common.cuh"
#include "mortal_sp_decide.cuh"
#include "mortal_sp_hopper_frames.cuh"
#include "mortal_sp_hopper_math.cuh"
#include "mortal_sp_search.cuh"

namespace hydra3::ext::mortal_detail {
namespace {

// Stage 1 (1 warp/lane): fallback, probability tables, root candidates, ukeire, & per-slot task
// emission (zero FP32 atomics, 1-suit incremental shanten)!
__global__ void __launch_bounds__(32, 8) mortal_sp_prep_kernel(SpPrepArgs a) {
    const int slot = static_cast<int>(blockIdx.x);
    if (slot >= a.active_count)
        return;
    const int lane = static_cast<int>(threadIdx.x);
    const MortalExtractedState& e = a.ext[slot];
    SpSlotState& ss = a.slots[slot];
    if (lane == 0) {
        ss.active_sp = 0U;
        ss.n_cands = 0U;
        ss.n_hi_tasks = 0U;
        ss.cand_task_off[0] = 0U;
    }
    if ((e.flags3 & (kMf3QuickBypass | kMf3NonDecision)) != 0U)
        return;

    float* obs =
        a.obs_nchw + static_cast<std::size_t>(slot) * static_cast<std::size_t>(kInCh * kLen);
    auto fill_ch = [&](int ch, float v) {
        float* row = obs + static_cast<std::size_t>(ch) * kLen;
        row[lane] = v;
        if (lane < 2)
            row[32 + lane] = v;
    };

    const bool can_disc_orig = (e.flags & kMfCanDiscard) != 0U;
    int tsumos_left = 0;
    bool calc_haitei = false;
    if (can_disc_orig) {
        tsumos_left = static_cast<int>(e.tiles_left) / 4;
        calc_haitei = (static_cast<int>(e.tiles_left) % 4 == 0);
    } else {
        const int off = 4 - static_cast<int>(e.target_rel);
        const int rem =
            (static_cast<int>(e.tiles_left) > off) ? (static_cast<int>(e.tiles_left) - off) : 0;
        tsumos_left = rem / 4;
        calc_haitei = (rem % 4 == 0);
    }
    if (tsumos_left > kMaxSpTurns)
        tsumos_left = kMaxSpTurns;

    __shared__ i8 s_h37[37];
    __shared__ i8 s_dora34[34];

    if (e.tiles_left < 4U || e.real_time_shanten < 0 || tsumos_left < 1) {
        float fallback_ev = 0.0F;
        if (lane == 0 && ((e.flags & (kMfCanTsumo | kMfCanRon)) != 0U)) {
            const bool is_ron = ((e.flags & kMfCanRon) != 0U) && ((e.flags & kMfCanTsumo) == 0U);
            const bool is_oya = (e.oya_rel == 0U);
            if (!is_ron && ((e.flags3 & kMf3FirstTurnTenhou) != 0U)) {
                const MortalPoint mp = mortal_point_from_base(is_oya, 8000);
                fallback_ev = static_cast<float>(mp.tsumo_total);
            } else {
                const int wt = is_ron ? static_cast<int>(e.last_kawa_tile)
                                      : static_cast<int>(e.last_self_tsumo);
                u32 hm = e.hm, hp = e.hp, hs = e.hs, hz = e.hz;
                if (!is_ron && wt >= 0) {
                    mortal_swar_sub_t37(hm, hp, hs, hz, wt);
                }
                for (int f = 0; f < 34; ++f) {
                    s_h37[f] = static_cast<i8>(mortal_swar_cnt(hm, hp, hs, hz, f));
                    s_dora34[f] = static_cast<i8>(e.dora_factor[f]);
                }
                const int r0 = static_cast<int>((hz >> 21U) & 1U);
                const int r1 = static_cast<int>((hz >> 22U) & 1U);
                const int r2 = static_cast<int>((hz >> 23U) & 1U);
                s_h37[34] = static_cast<i8>(r0);
                s_h37[35] = static_cast<i8>(r1);
                s_h37[36] = static_cast<i8>(r2);
                s_h37[4] = static_cast<i8>(s_h37[4] - r0);
                s_h37[13] = static_cast<i8>(s_h37[13] - r1);
                s_h37[22] = static_cast<i8>(s_h37[22] - r2);
                const YakuValue yv = yaku_evaluate(
                    a.tables,
                    s_h37,
                    e.melds,
                    static_cast<int>((hz >> 24U) & 7U),
                    wt,
                    (e.flags2 & kMf2RiichiAcc) != 0U,
                    is_ron,
                    static_cast<int>(e.bakaze) - 27,
                    static_cast<int>(e.jikaze) - 27,
                    s_dora34,
                    true,
                    nullptr,
                    false
                );
                const bool is_yak = (yv.has_yaku && yv.fu == 0);
                int sit_fan = 0;
                if (!is_yak && yv.fu > 0) {
                    if ((e.flags2 & kMf2IsIppatsu) != 0U && (e.flags2 & kMf2RiichiAcc) != 0U)
                        ++sit_fan;
                    if ((e.flags2 & kMf2CanWRiichi) != 0U && (e.flags2 & kMf2RiichiAcc) != 0U)
                        ++sit_fan;
                    if (is_ron) {
                        if ((e.flags3 & kMf3RobbingKan) != 0U)
                            ++sit_fan;
                        else if ((e.flags2 & kMf2IsHaitei) != 0U)
                            ++sit_fan;
                    } else {
                        if ((e.flags2 & kMf2CanAfterKan) != 0U)
                            ++sit_fan;
                        else if ((e.flags2 & kMf2IsHaitei) != 0U)
                            ++sit_fan;
                    }
                }
                if (yv.has_yaku || sit_fan > 0) {
                    const int fan = yv.fan + sit_fan;
                    const MortalPoint mp = is_yak
                        ? mortal_point_from_base(is_oya, 8000 * ((fan > 0) ? fan : 1))
                        : mortal_point_calc(is_oya, yv.fu, (fan > 0) ? fan : 1);
                    fallback_ev = static_cast<float>(mp.tsumo_total);
                }
            }
        }
        fallback_ev = __shfl_sync(kFullMask, fallback_ev, 0);
        if (fallback_ev > 0.0F) {
            fill_ch(889, fminf(fallback_ev, 100000.0F) * 1.0e-5F);
            fill_ch(890, fminf(fallback_ev, 30000.0F) / 30000.0F);
        }
        return;
    }

    const bool rii_disc_rewrite = can_disc_orig && ((e.flags2 & kMf2RiichiAcc) != 0U);
    const bool sp_can_disc = can_disc_orig && !rii_disc_rewrite;
    const int cur_sh = static_cast<int>(e.real_time_shanten);
    const int len_div3 = static_cast<int>(e.len_div3);

    __shared__ u8 s_init_wall[34];
    __shared__ MortalShantenBase s_shbase;
    const int w0 = (e.tiles_seen[lane] < 4U) ? (4 - static_cast<int>(e.tiles_seen[lane])) : 0;
    s_init_wall[lane] = static_cast<u8>(w0);
    ss.init_wall[lane] = static_cast<u8>(w0);
    ss.dora34[lane] = static_cast<i8>(e.dora_factor[lane]);
    int w1 = 0;
    if (lane < 2) {
        const int f2 = 32 + lane;
        w1 = (e.tiles_seen[f2] < 4U) ? (4 - static_cast<int>(e.tiles_seen[f2])) : 0;
        s_init_wall[f2] = static_cast<u8>(w1);
        ss.init_wall[f2] = static_cast<u8>(w1);
        ss.dora34[f2] = static_cast<i8>(e.dora_factor[f2]);
    }
    int n_left = w0 + w1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        n_left += __shfl_xor_sync(kFullMask, n_left, off);
    }
    if (lane == 0) {
        u32 hm = e.hm, hp = e.hp, hs = e.hs, hz = e.hz;
        if (rii_disc_rewrite && e.last_self_tsumo >= 0) {
            mortal_swar_sub_t37(hm, hp, hs, hz, static_cast<int>(e.last_self_tsumo));
        }
        ss.cur_hm = hm;
        ss.cur_hp = hp;
        ss.cur_hs = hs;
        ss.cur_hz = hz;
        ss.init_aka_wall = static_cast<u8>((~e.akas_seen_mask) & 7U);
        ss.n_left = static_cast<u8>(n_left);
        ss.T = static_cast<u8>(tsumos_left);
        ss.calc_haitei = calc_haitei ? 1U : 0U;
        ss.is_oya = (e.oya_rel == 0U) ? 1U : 0U;
        const bool pref_r = (e.scores_rel[0] >= 1000);
        ss.assume_riichi = (((e.flags2 & kMf2IsMenzen) != 0U) && pref_r) ? 1U : 0U;
        ss.calc_w_riichi = (sp_can_disc && ((e.flags2 & kMf2CanWRiichi) != 0U)) ? 1U : 0U;
        ss.can_disc_orig = can_disc_orig ? 1U : 0U;
        ss.sp_can_disc = sp_can_disc ? 1U : 0U;
        ss.cur_sh = static_cast<u8>(cur_sh);
    }
    __syncwarp();
    if (n_left <= 0)
        return;

    const int T = tsumos_left;
    if (lane < T) {
        const float denom = static_cast<float>(n_left - lane);
        for (int c = 1; c <= 4; ++c) {
            ss.tsumo_p[c - 1][lane] = (denom > 0.0F) ? (static_cast<float>(c) / denom) : 0.0F;
        }
    }
    for (int k = lane; k <= n_left && k < 124; k += 32) {
        float acc = 1.0F;
        ss.not_tsumo_p[k][0] = 1.0F;
        for (int j = 0; j + 1 < T; ++j) {
            const int num = n_left - k - j;
            const int den = n_left - j;
            if (num > 0 && den > 0) {
                acc *= static_cast<float>(num) / static_cast<float>(den);
                ss.not_tsumo_p[k][j + 1] = acc;
            } else {
                acc = 0.0F;
                ss.not_tsumo_p[k][j + 1] = 0.0F;
            }
        }
    }
    __syncwarp();

    auto compute_req =
        [&](u32 hm, u32 hp, u32 hs, u32 hz, int sh_base, u64& mask_out, int& cnt_out) {
            mortal_shanten_base_init_warp(a.tables, hm, hp, hs, hz, len_div3, lane, s_shbase);
            bool ok0 = false;
            int c0 = 0;
            if (s_init_wall[lane] > 0U) {
                const int hc0 = mortal_swar_cnt(hm, hp, hs, hz, lane);
                if (hc0 < 4 &&
                    mortal_shanten_inc_1tile(a.tables, s_shbase, lane, hc0, 1, len_div3) <
                        sh_base) {
                    ok0 = true;
                    c0 = static_cast<int>(s_init_wall[lane]);
                }
            }
            const u32 mlo = __ballot_sync(kFullMask, ok0);
            bool ok1 = false;
            int c1 = 0;
            if (lane < 2 && s_init_wall[32 + lane] > 0U) {
                const int hc1 = mortal_swar_cnt(hm, hp, hs, hz, 32 + lane);
                if (hc1 < 4 &&
                    mortal_shanten_inc_1tile(a.tables, s_shbase, 32 + lane, hc1, 1, len_div3) <
                        sh_base) {
                    ok1 = true;
                    c1 = static_cast<int>(s_init_wall[32 + lane]);
                }
            }
            const u32 mhi = __ballot_sync(kFullMask, ok1) & 3U;
            int tot_c = c0 + c1;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                tot_c += __shfl_xor_sync(kFullMask, tot_c, off);
            }
            mask_out = static_cast<u64>(mlo) | (static_cast<u64>(mhi) << 32U);
            cnt_out = tot_c;
        };

    const u32 cur_hm = ss.cur_hm;
    const u32 cur_hp = ss.cur_hp;
    const u32 cur_hs = ss.cur_hs;
    const u32 cur_hz = ss.cur_hz;
    SpTask* const slot_tasks_hi = a.tasks_hi + static_cast<std::size_t>(slot) * kMaxHiTasksPerSlot;
    SpTask* const slot_tasks_lo = a.tasks_lo + static_cast<std::size_t>(slot) * kMaxCandsPerSlot;
    int local_hi_t = 0;

    auto emit_cand_tasks_lane0 = [&](int ci, u32 dm, u32 dp, u32 ds, u32 dz, u64 rmask, int rcnt) {
        if (cur_sh > 3)
            return;
        if (cur_sh < 3) {
            if (cur_sh == 2 && a.lo_sh2_slots != nullptr && T < 2) {
                return;
            }
            SpTask& tk = slot_tasks_lo[ci];
            tk.slot = static_cast<u16>(slot);
            tk.cand_idx = static_cast<u8>(ci);
            tk.sh = static_cast<u8>(cur_sh);
            tk.task_kind = 0U;
            tk.draw_cnt = 0U;
            tk.sum_req = static_cast<u8>(rcnt);
            tk.pad0 = 0U;
            tk.dm = dm;
            tk.dp = dp;
            tk.ds = ds;
            tk.dz = dz;
            tk.drawn_key = 0xFFFFFFFFU;
            return;
        }
        if (a.lo_sh2_slots != nullptr && T < 3) {
            return;
        }
        // Depth-1 split for cur_sh == 3 into per-slot ascending-f array (zero FP32 atomicAdd!).
        ss.cand_task_off[ci] = static_cast<u16>(local_hi_t);
        const u8 init_aka = ss.init_aka_wall;
        auto push_d2 = [&](int t37, int cnt) {
            if (local_hi_t >= kMaxHiTasksPerSlot) {
                return;
            }
            u32 nhm = dm, nhp = dp, nhs = ds, nhz = dz;
            mortal_swar_add_t37(nhm, nhp, nhs, nhz, t37);
            SpTask& tk = slot_tasks_hi[local_hi_t++];
            tk.slot = static_cast<u16>(slot);
            tk.cand_idx = static_cast<u8>(ci);
            tk.sh = 2U;
            tk.task_kind = 1U;
            tk.draw_cnt = static_cast<u8>(cnt);
            tk.sum_req = static_cast<u8>(rcnt);
            tk.pad0 = 0U;
            tk.dm = nhm;
            tk.dp = nhp;
            tk.ds = nhs;
            tk.dz = nhz;
            tk.drawn_key = insert_drawn_sorted(0xFFFFFFFFU, static_cast<u8>(t37));
        };
        for (int f = 0; f < 34; ++f) {
            if (((rmask >> static_cast<u32>(f)) & 1ULL) == 0ULL)
                continue;
            const int cnt = static_cast<int>(s_init_wall[f]);
            if (cnt <= 0)
                continue;
            const int suit5 = (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
            if (suit5 >= 0 && ((init_aka >> static_cast<u32>(suit5)) & 1U) != 0U) {
                if (cnt >= 2) {
                    push_d2(f, cnt - 1);
                }
                push_d2(34 + suit5, 1);
            } else {
                push_d2(f, cnt);
            }
        }
        ss.cand_task_off[ci + 1] = static_cast<u16>(local_hi_t);
    };

    int nc = 0;
    if (sp_can_disc) {
        mortal_shanten_base_init_warp(
            a.tables,
            cur_hm,
            cur_hp,
            cur_hs,
            cur_hz,
            len_div3,
            lane,
            s_shbase
        );
        auto eval_cand_face = [&](int f, bool& ok_out, bool& sd_out) {
            ok_out = false;
            sd_out = false;
            const int cnt = mortal_swar_cnt(cur_hm, cur_hp, cur_hs, cur_hz, f);
            if (cnt <= 0) {
                return;
            }
            const int sh_a = mortal_shanten_inc_1tile(a.tables, s_shbase, f, cnt, -1, len_div3);
            const bool sdown = (sh_a > cur_sh);
            if (cur_sh <= 3 && sdown) {
                return;
            }
            ok_out = true;
            sd_out = sdown;
        };
        bool ok0 = false;
        bool sd0 = false;
        eval_cand_face(lane, ok0, sd0);
        const u32 ok_lo = __ballot_sync(kFullMask, ok0);
        const u32 sd_lo = __ballot_sync(kFullMask, sd0);
        bool ok1 = false;
        bool sd1 = false;
        if (lane < 2) {
            eval_cand_face(32 + lane, ok1, sd1);
        }
        const u32 ok_hi = __ballot_sync(kFullMask, ok1) & 3U;
        const u32 sd_hi = __ballot_sync(kFullMask, sd1) & 3U;
        if (lane == 0) {
            u64 ok_mask = static_cast<u64>(ok_lo) | (static_cast<u64>(ok_hi) << 32U);
            const u64 sd_mask = static_cast<u64>(sd_lo) | (static_cast<u64>(sd_hi) << 32U);
            while (ok_mask != 0ULL && nc < kMaxCandsPerSlot) {
                const int f = __ffsll(static_cast<long long>(ok_mask)) - 1;
                ok_mask &= (ok_mask - 1ULL);
                const int cnt = mortal_swar_cnt(cur_hm, cur_hp, cur_hs, cur_hz, f);
                const int suit5 = (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
                int t37 = f;
                if (suit5 >= 0 && cnt == 1 &&
                    (((cur_hz >> static_cast<u32>(21 + suit5)) & 1U) != 0U)) {
                    t37 = 34 + suit5;
                }
                SpCandSummary& cs = ss.cands[nc];
                cs.t37 = static_cast<u8>(t37);
                cs.shanten_down = (((sd_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) ? 1U : 0U;
                cs.n_req_tiles = 0U;
                cs.req_face_mask = 0ULL;
                ++nc;
            }
            ss.n_cands = static_cast<u8>(nc);
        }
        nc = __shfl_sync(kFullMask, nc, 0);
        for (int ci = 0; ci < nc; ++ci) {
            if (lane < kMaxSpTurns) {
                ss.cands[ci].tp[lane] = 0.0F;
                ss.cands[ci].wp[lane] = 0.0F;
                ss.cands[ci].ev[lane] = 0.0F;
            }
            const int t37 = static_cast<int>(ss.cands[ci].t37);
            u32 dm = cur_hm, dp = cur_hp, ds = cur_hs, dz = cur_hz;
            mortal_swar_sub_t37(dm, dp, ds, dz, t37);
            const int sh_a = cur_sh + static_cast<int>(ss.cands[ci].shanten_down);
            u64 rmask = 0ULL;
            int rcnt = 0;
            compute_req(dm, dp, ds, dz, sh_a, rmask, rcnt);
            if (lane == 0) {
                ss.cands[ci].req_face_mask = rmask;
                ss.cands[ci].n_req_tiles = static_cast<u8>(rcnt);
                emit_cand_tasks_lane0(ci, dm, dp, ds, dz, rmask, rcnt);
            }
            __syncwarp();
        }
    } else {
        nc = 1;
        if (lane == 0) {
            SpCandSummary& cs = ss.cands[0];
            cs.t37 = rii_disc_rewrite ? static_cast<u8>(e.last_self_tsumo) : 37U;
            cs.shanten_down = 0U;
            cs.n_req_tiles = 0U;
            cs.req_face_mask = 0ULL;
            ss.n_cands = 1U;
        }
        if (lane < kMaxSpTurns) {
            ss.cands[0].tp[lane] = 0.0F;
            ss.cands[0].wp[lane] = 0.0F;
            ss.cands[0].ev[lane] = 0.0F;
        }
        __syncwarp();
        u64 rmask = 0ULL;
        int rcnt = 0;
        compute_req(cur_hm, cur_hp, cur_hs, cur_hz, cur_sh, rmask, rcnt);
        if (lane == 0) {
            ss.cands[0].req_face_mask = rmask;
            ss.cands[0].n_req_tiles = static_cast<u8>(rcnt);
            emit_cand_tasks_lane0(0, cur_hm, cur_hp, cur_hs, cur_hz, rmask, rcnt);
        }
        __syncwarp();
    }
    if (lane == 0 && nc > 0) {
        ss.active_sp = 1U;
        if (cur_sh < 3) {
            if (cur_sh == 2 && a.lo_sh2_slots != nullptr) {
                if (T >= 2) {
                    const u32 pos = atomicAdd(a.d_cnt_lo_sh2_slots, 1U);
                    a.lo_sh2_slots[pos] = static_cast<u16>(slot);
                }
            } else if (cur_sh == 1 && a.lo_sh1_slots != nullptr) {
                const u32 pos = atomicAdd(a.d_cnt_lo_sh1_slots, 1U);
                a.lo_sh1_slots[pos] = static_cast<u16>(slot);
            } else {
                const u32 pos = atomicAdd(a.d_cnt_lo_slots, 1U);
                a.lo_slots[pos] = static_cast<u16>(slot);
            }
        } else if (cur_sh == 3 && local_hi_t > 0) {
            if (a.lo_sh2_slots == nullptr || T >= 3) {
                ss.n_hi_tasks = static_cast<u16>(local_hi_t);
                const u32 pos = atomicAdd(a.d_cnt_hi_slots, 1U);
                a.hi_slots[pos] = static_cast<u16>(slot);
            }
        }
    }
}

// Stage 2A (1 warp): builds cand-major round-robin work list for a micro-wave of slots so cand 0
// warms the L2-resident 128K cache for cand 1..13 (eliminates multi-candidate thundering herd!).
__global__ void __launch_bounds__(32, 1) mortal_sp_build_wave_kernel(SpBuildWaveArgs a) {
    const int lane = static_cast<int>(threadIdx.x);
    u32 tot = 0U;
    for (int ci = 0; ci < kMaxCandsPerSlot; ++ci) {
        for (int w = 0; w < a.wave_count; ++w) {
            const int slot = static_cast<int>(a.wave_slots[a.wave_begin + w]);
            const SpSlotState& ss = a.slots[slot];
            if (ci >= static_cast<int>(ss.n_cands)) {
                continue;
            }
            if (a.is_hi_wave != 0) {
                const int beg = static_cast<int>(ss.cand_task_off[ci]);
                const int end = static_cast<int>(ss.cand_task_off[ci + 1]);
                const int cnt = end - beg;
                for (int k = lane; k < cnt; k += 32) {
                    a.wave_task_idx[tot + static_cast<u32>(k)] =
                        (static_cast<u32>(w) << 12U) | static_cast<u32>(beg + k);
                }
                tot += static_cast<u32>(cnt);
            } else {
                if (lane == 0) {
                    a.wave_task_idx[tot] = (static_cast<u32>(w) << 12U) | static_cast<u32>(ci);
                }
                ++tot;
            }
        }
    }
    if (lane == 0) {
        *a.d_wave_total = tot;
        *a.d_work_cursor = 0U;
    }
}

}  // namespace

void launch_mortal_sp_prep(const SpPrepArgs& a, unsigned int grid, cudaStream_t stream) {
    mortal_sp_prep_kernel<<<grid, 32U, 0U, stream>>>(a);
}

void launch_mortal_sp_build_wave(const SpBuildWaveArgs& a, cudaStream_t stream) {
    mortal_sp_build_wave_kernel<<<1U, 32U, 0U, stream>>>(a);
}

}  // namespace hydra3::ext::mortal_detail
