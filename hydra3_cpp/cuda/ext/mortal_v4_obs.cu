// 100% GPU Mortal v4 (`0308`) observation encoder (channels 0..888 + mask46),
// quick-eval/agari_guard post-decoder, and Pass-2 Riichi / kan_select bridge.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "ext/mortal_v4_common.cuh"
#include "mahcu/action.hpp"
#include "mahcu/river.hpp"

namespace hydra3::ext::mortal_detail {
namespace {

using namespace mahcu;

void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
    }
}

struct KawaEntry {
    u8 t37;
    u8 flags;  // bit0=present, bit1=aka, bit2=dora_at_disc, bit3=tedashi, bit4=riichi
    u8 cp0;  // 0xFF if none
    u8 cp1;  // 0xFF if none
    u8 kan[4];
    u8 n_kan;
    u8 pad[3];
};

struct FuuroSlot {
    u8 tiles[4];
    u8 n_tiles;
    u8 has_aka;
};

struct MortalObsSmem {
    KawaEntry kawa[4][32];
    u8 kawa_len[4];
    u8 kawa_ov_cnt[4][34];
    u8 kawa_ov_aka[4];
    FuuroSlot fuuro[4][4];
    u8 fuuro_cnt[4];
    u8 pon_slot[4][34];
    u64 ankan_mask[4];
    u64 pon_mask[4];
    u8 tiles_seen[34];
    u8 seen_at_3n1[34];
    u8 dora_f_cur[34];
    u8 dora_f_final[34];
    u8 last_ted[4][2];  // {t37, is_dora}
    u8 rii_sute[4][2];  // {t37, is_dora}
    u8 doras_owned[4];
    u8 riichi_decl_flag[4];
    u8 akas_seen;
    u8 self_same_cycle_fur;
    u8 keep_sh_mask[34];
    u8 next_sh_mask[34];
    u8 uncond_tp_mask[34];
    u8 sh_after_disc[34];
    i8 h37_tmp[37];
    i8 zero_dora[34];
    u8 int_kan[4][4];
    u8 int_kan_n[4];
    u8 int_cp[4][2];
    u8 rii_pending[4];
    u8 di_cnt[34];
    MortalExtractedState ext;
};

__device__ __forceinline__ void obs_fill(float* base, int ch, float v, int tid, int nthr) noexcept {
    float* row = base + static_cast<std::size_t>(ch) * kLen;
    for (int l = tid; l < kLen; l += nthr) {
        row[l] = v;
    }
}

__device__ __forceinline__ void obs_assign(float* base, int ch, int col, float v) noexcept {
    if (col >= 0 && col < kLen) {
        base[static_cast<std::size_t>(ch) * kLen + static_cast<std::size_t>(col)] = v;
    }
}

__device__ __forceinline__ void swar_to_h37(u32 hm, u32 hp, u32 hs, u32 hz, i8* out37) noexcept {
#pragma unroll
    for (int f = 0; f < 34; ++f) {
        out37[f] = static_cast<i8>(mortal_swar_cnt(hm, hp, hs, hz, f));
    }
    const int r0 = static_cast<int>((hz >> 21U) & 1U);
    const int r1 = static_cast<int>((hz >> 22U) & 1U);
    const int r2 = static_cast<int>((hz >> 23U) & 1U);
    out37[34] = static_cast<i8>(r0);
    out37[35] = static_cast<i8>(r1);
    out37[36] = static_cast<i8>(r2);
    out37[4] = static_cast<i8>(out37[4] - r0);
    out37[13] = static_cast<i8>(out37[13] - r1);
    out37[22] = static_cast<i8>(out37[22] - r2);
}

__device__ __forceinline__ bool pmask_bit(u32 m0, u32 m1, u32 m2, int bit) noexcept {
    if (bit < 32)
        return ((m0 >> static_cast<u32>(bit)) & 1U) != 0U;
    if (bit < 64)
        return ((m1 >> static_cast<u32>(bit - 32)) & 1U) != 0U;
    return ((m2 >> static_cast<u32>(bit - 64)) & 1U) != 0U;
}

__device__ __forceinline__ int decode_mortal_to_mahcu_single(
    const MortalExtractedState& e,
    int m_act
) noexcept {
    if (m_act >= 0 && m_act < 37) {
        if (m_act == static_cast<int>(e.last_self_tsumo) &&
            pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionTsumogiri)) {
            return kActionTsumogiri;
        }
        if (pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, m_act)) {
            return m_act;
        }
        return pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionTsumogiri)
            ? kActionTsumogiri
            : m_act;
    }
    if (m_act == 38) {
        return pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionChiLRed)
            ? kActionChiLRed
            : (pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionChiL)
                   ? kActionChiL
                   : kActionPass);
    }
    if (m_act == 39) {
        return pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionChiMRed)
            ? kActionChiMRed
            : (pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionChiM)
                   ? kActionChiM
                   : kActionPass);
    }
    if (m_act == 40) {
        return pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionChiRRed)
            ? kActionChiRRed
            : (pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionChiR)
                   ? kActionChiR
                   : kActionPass);
    }
    if (m_act == 41) {
        return pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionPonRed)
            ? kActionPonRed
            : (pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionPon) ? kActionPon
                                                                                     : kActionPass);
    }
    if (m_act == 42) {
        if ((e.flags & kMfCanDaiminkan) != 0U) {
            return pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionOpenKan)
                ? kActionOpenKan
                : kActionPass;
        }
        // Single ankan/kakan tile
        const u64 km = e.kan_cand_mask;
        if (km != 0ULL) {
            return 37 + __ffsll(static_cast<long long>(km)) - 1;
        }
        return kActionPass;
    }
    if (m_act == 43) {
        return ((e.flags & kMfCanTsumo) != 0U) ? kActionTsumo : kActionRon;
    }
    if (m_act == 44) {
        return kActionKyuushu;
    }
    return kActionPass;
}

__device__ bool eval_rule_based_agari(
    const MortalExtractedState& e,
    const Tables& tables,
    i8* h37_buf,
    i8* dora_buf,
    u8* full_cnt,
    u8* seen_copy
) noexcept {
    // libriichi agent_helper.rs:272-368
    const bool is_all_last = (e.round_idx >= 7);
    const bool is_oya = (e.oya_rel == 0);
    if (!is_all_last || is_oya || e.rank < 3) {
        return true;
    }
    if (e.bakaze == 29) {  // West round
        if (e.kyoku < 3) {
            return true;
        }
    } else {  // South 4
        if (e.scores_rel[0] < 30000 && e.scores_rel[1] < 30000 && e.scores_rel[2] < 30000 &&
            e.scores_rel[3] < 30000) {
            return true;
        }
    }

    const bool is_ron = ((e.flags & kMfCanRon) != 0U) && ((e.flags & kMfCanTsumo) == 0U);
    const int win_t37 =
        is_ron ? static_cast<int>(e.last_kawa_tile) : static_cast<int>(e.last_self_tsumo);
    const int win_f = (win_t37 >= 0) ? to_tile_type(win_t37) : 0;

    u32 hm = e.hm, hp = e.hp, hs = e.hs, hz = e.hz;
    if (!is_ron && win_t37 >= 0) {
        mortal_swar_sub_t37(hm, hp, hs, hz, win_t37);
    }
    swar_to_h37(hm, hp, hs, hz, h37_buf);

    for (int f = 0; f < 34; ++f) {
        dora_buf[f] = static_cast<i8>(e.dora_factor[f]);
    }
    // Optimistic ura-dora assignment if riichi_accepted[0]
    if ((e.flags2 & kMf2RiichiAcc) != 0U) {
        for (int f = 0; f < 34; ++f) {
            full_cnt[f] = static_cast<u8>(
                mortal_swar_cnt(e.hm, e.hp, e.hs, e.hz, f) + ((is_ron && f == win_f) ? 1 : 0)
            );
            seen_copy[f] = e.tiles_seen[f];
        }
        for (int k = 0; k < static_cast<int>(e.n_ankans) && k < 4; ++k) {
            full_cnt[e.ankan_tiles[k]] = static_cast<u8>(full_cnt[e.ankan_tiles[k]] + 4U);
        }
        int left_ura = static_cast<int>(e.n_dora_ind);
        for (int want = 4; want >= 1 && left_ura > 0; --want) {
            for (int f = 0; f < 34 && left_ura > 0; ++f) {
                if (static_cast<int>(full_cnt[f]) != want)
                    continue;
                const int ind_f = mortal_dora_prev(f);
                while (left_ura > 0 && seen_copy[ind_f] < 4U) {
                    ++seen_copy[ind_f];
                    ++dora_buf[f];
                    --left_ura;
                }
            }
        }
    }

    const int mc = static_cast<int>((e.hz >> 24U) & 7U);
    YakuValue yv = yaku_evaluate(
        tables,
        h37_buf,
        e.melds,
        mc,
        win_t37,
        (e.flags2 & kMf2RiichiAcc) != 0U,
        is_ron,
        static_cast<int>(e.bakaze) - 27,
        static_cast<int>(e.jikaze) - 27,
        dora_buf,
        true,
        nullptr,
        false
    );
    int fan = yv.fan;
    int fu = yv.fu;
    const bool is_yak = (fu == 0 && yv.has_yaku);
    if (!is_yak) {
        if ((e.flags2 & kMf2IsIppatsu) != 0U && (e.flags2 & kMf2RiichiAcc) != 0U)
            ++fan;
        if ((e.flags2 & kMf2CanWRiichi) != 0U && (e.flags2 & kMf2RiichiAcc) != 0U)
            ++fan;
        if (is_ron) {
            if ((e.flags3 & kMf3RobbingKan) != 0U)
                ++fan;
            else if ((e.flags2 & kMf2IsHaitei) != 0U)
                ++fan;
        } else {
            if ((e.flags2 & kMf2CanAfterKan) != 0U)
                ++fan;
            else if ((e.flags2 & kMf2IsHaitei) != 0U)
                ++fan;
        }
    }
    MortalPoint mp = is_yak ? mortal_point_from_base(false, 8000 * ((fan > 0) ? fan : 1))
                            : mortal_point_calc(false, (fu > 0) ? fu : 30, (fan > 0) ? fan : 1);
    if ((e.flags3 & kMf3FirstTurnTenhou) != 0U && !is_ron) {
        mp = mortal_point_from_base(false, 8000);
    }

    i32 sc0 = e.scores_rel[0];
    i32 sc1 = e.scores_rel[1];
    i32 sc2 = e.scores_rel[2];
    i32 sc3 = e.scores_rel[3];
    const int kyo = static_cast<int>(e.kyotaku) * 1000;
    const int hnb = static_cast<int>(e.honba);
    if (is_ron) {
        const int tgt = static_cast<int>(e.target_rel & 3U);
        const int delta = mp.ron + hnb * 300;
        sc0 += mp.ron + kyo + hnb * 300;
        if (tgt == 0)
            sc0 -= delta;
        else if (tgt == 1)
            sc1 -= delta;
        else if (tgt == 2)
            sc2 -= delta;
        else
            sc3 -= delta;
    } else {
        const int oya = static_cast<int>(e.oya_rel);
        sc0 += mp.tsumo_total + kyo + hnb * 300;
        sc1 -= ((oya == 1) ? mp.tsumo_oya : mp.tsumo_ko) + hnb * 100;
        sc2 -= ((oya == 2) ? mp.tsumo_oya : mp.tsumo_ko) + hnb * 100;
        sc3 -= ((oya == 3) ? mp.tsumo_oya : mp.tsumo_ko) + hnb * 100;
    }
    if (sc0 < 30000 && sc1 < 30000 && sc2 < 30000 && sc3 < 30000) {
        return true;
    }
    int new_rk = 0;
    if (sc1 > sc0 || (sc1 == sc0 && e.init_wind_rel[1] < e.init_wind_rel[0]))
        ++new_rk;
    if (sc2 > sc0 || (sc2 == sc0 && e.init_wind_rel[2] < e.init_wind_rel[0]))
        ++new_rk;
    if (sc3 > sc0 || (sc3 == sc0 && e.init_wind_rel[3] < e.init_wind_rel[0]))
        ++new_rk;
    return new_rk < 3;
}

struct CompactActiveArgs {
    fast::DeviceBatch batch;
    const u8* lane_mask;
    int* active_lanes;
    u32* active_count;
};

// Deterministic 1-CTA ascending-order lane compaction (STACK: 0, <1.5 us for <=4096 lanes).
__global__ void __launch_bounds__(256, 1) mortal_compact_active_kernel(CompactActiveArgs a) {
    constexpr u32 kFull = 0xFFFFFFFFU;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const u32 lt_mask = (1U << static_cast<u32>(lane)) - 1U;
    __shared__ u32 s_wcnt[8];
    __shared__ u32 s_base;
    if (tid == 0) {
        s_base = 0U;
    }
    __syncthreads();

    for (int base = 0; base < a.batch.games; base += 256) {
        const int g = base + tid;
        bool ok = false;
        if (g < a.batch.games) {
            const u32 rp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
            ok = (((rp >> 28U) & 1U) == 0U) && (a.lane_mask == nullptr || a.lane_mask[g] != 0U);
        }
        const u32 m = __ballot_sync(kFull, ok);
        if (lane == 0) {
            s_wcnt[warp] = static_cast<u32>(__popc(m));
        }
        __syncthreads();
        if (tid == 0) {
            u32 run = s_base;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const u32 c = s_wcnt[w];
                s_wcnt[w] = run;
                run += c;
            }
            s_base = run;
        }
        __syncthreads();
        if (ok) {
            const u32 slot = s_wcnt[warp] + static_cast<u32>(__popc(m & lt_mask));
            a.active_lanes[slot] = g;
        }
        __syncthreads();
    }
    if (tid == 0) {
        *a.active_count = s_base;
    }
}

// 1 block (64 threads) per active lane -> encodes channels 0..888 + mask46 + MortalExtractedState!
__global__ void __launch_bounds__(64, 4) mortal_encode_base_kernel(MortalEncodeBaseArgs a) {
    const int slot = static_cast<int>(blockIdx.x);
    if (slot >= a.active_count)
        return;
    const int tid = static_cast<int>(threadIdx.x);
    const int g = a.active_lanes[slot];

    __shared__ MortalObsSmem sm;
    float* obs =
        a.obs_nchw + static_cast<std::size_t>(slot) * static_cast<std::size_t>(kInCh * kLen);
    u8* mask = a.mask46 + static_cast<std::size_t>(slot) * static_cast<std::size_t>(kActSpace);

    // 1. Cooperative zeroing of mask[46] and SMEM (obs[1012*34] is zeroed via float4 AFTER
    //    skip_obs early-exit so quick-bypass lanes avoid 137.6 KB of wasted DRAM writes!)
    if (tid < kActSpace) {
        mask[tid] = 0U;
    }
    if (tid < 34) {
        sm.tiles_seen[tid] = 0U;
        sm.seen_at_3n1[tid] = 0U;
        sm.dora_f_cur[tid] = 0U;
        sm.dora_f_final[tid] = 0U;
        sm.keep_sh_mask[tid] = 0U;
        sm.next_sh_mask[tid] = 0U;
        sm.uncond_tp_mask[tid] = 0U;
        sm.sh_after_disc[tid] = 15U;
        sm.zero_dora[tid] = 0;
        for (int p = 0; p < 4; ++p) {
            sm.kawa_ov_cnt[p][tid] = 0U;
            sm.pon_slot[p][tid] = 0xFFU;
        }
    }
    if (tid < 4) {
        sm.kawa_len[tid] = 0U;
        sm.kawa_ov_aka[tid] = 0U;
        sm.fuuro_cnt[tid] = 0U;
        sm.ankan_mask[tid] = 0ULL;
        sm.pon_mask[tid] = 0ULL;
        sm.doras_owned[tid] = 0U;
        sm.riichi_decl_flag[tid] = 0U;
        sm.last_ted[tid][0] = 0xFFU;
        sm.last_ted[tid][1] = 0U;
        sm.rii_sute[tid][0] = 0xFFU;
        sm.rii_sute[tid][1] = 0U;
    }
    __syncthreads();

    // 2. Thread 0 replays batch.history and extracts exact libriichi state into sm
    if (tid == 0) {
        const fast::ColdMeta& cm = a.batch.cold[g];
        const u32 f0 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags0)];
        const u32 f1 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
        const u32 rp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
        const int self = static_cast<int>((f1 >> 8U) & 3U);
        const int dealer = static_cast<int>((f1 >> 10U) & 3U);
        const int last_p = static_cast<int>((f1 >> 12U) & 7U) - 1;
        const int last_draw = static_cast<int>((f1 >> 15U) & 63U) - 1;
        const int target = static_cast<int>((f1 >> 21U) & 63U) - 1;
        const int next_ix = static_cast<int>(static_cast<i8>(rp & 0xFFU));
        const int last_ix = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
        const int round_step = static_cast<int>((rp >> 16U) & 0xFFU);
        const int n_kan_doras = static_cast<int>((rp >> 24U) & 7U);
        const int n_dora =
            (1 + n_kan_doras <= kMaxDoraIndicators) ? (1 + n_kan_doras) : kMaxDoraIndicators;

        MortalExtractedState& e = sm.ext;
        e = MortalExtractedState{};
        e.self_seat = static_cast<u8>(self);
        e.oya_rel = static_cast<u8>((dealer - self + 4) & 3);
        e.target_rel = (last_p >= 0) ? static_cast<u8>((last_p - self + 4) & 3) : 0U;
        e.round_idx = static_cast<u8>(cm.round);
        e.kyoku = static_cast<u8>(cm.round & 3);
        e.bakaze = static_cast<u8>(27 + (cm.round / 4));
        e.jikaze = static_cast<u8>(27 + cm.seat_wind[self]);
        e.honba = static_cast<u8>(cm.honba < 0 ? 0 : (cm.honba > 255 ? 255 : cm.honba));
        e.kyotaku = static_cast<u8>(cm.kyotaku < 0 ? 0 : (cm.kyotaku > 255 ? 255 : cm.kyotaku));
        e.tiles_left = static_cast<u8>(clamp_int(next_ix - last_ix + 1, 0, 70));
        e.n_dora_ind = static_cast<u8>(n_dora);
        e.last_self_tsumo = static_cast<i8>((target < 0) ? last_draw : -1);
        e.last_kawa_tile = static_cast<i8>(target);

        e.hm = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + self)];
        e.hp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + self)];
        e.hs = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + self)];
        e.hz = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + self)];
        const int mc_self = static_cast<int>((e.hz >> 24U) & 7U);
        e.len_div3 = static_cast<u8>((mc_self <= 4) ? (4 - mc_self) : 0);
        for (int m = 0; m < kMaxMelds; ++m) {
            e.melds[m] = a.batch.melds[fast::aosoa_idx(g, 16, self * 4 + m)];
        }

        e.mahcu_emask0 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask0)];
        e.mahcu_emask1 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask1)];
        e.mahcu_emask2 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask2)];
        e.mahcu_pmask0 = a.batch.pmask[fast::aosoa_idx(g, 12, self * 3 + 0)];
        e.mahcu_pmask1 = a.batch.pmask[fast::aosoa_idx(g, 12, self * 3 + 1)];
        e.mahcu_pmask2 = a.batch.pmask[fast::aosoa_idx(g, 12, self * 3 + 2)];

        for (int rel = 0; rel < 4; ++rel) {
            const int abs_p = (self + rel) & 3;
            e.scores_rel[rel] = cm.score[abs_p] * 100;
            e.init_wind_rel[rel] = static_cast<u8>(cm.init_wind[abs_p] & 3);
        }
        int rk = 0;
        for (int rel = 1; rel < 4; ++rel) {
            if (e.scores_rel[rel] > e.scores_rel[0] ||
                (e.scores_rel[rel] == e.scores_rel[0] &&
                 e.init_wind_rel[rel] < e.init_wind_rel[0])) {
                ++rk;
            }
        }
        e.rank = static_cast<u8>(rk);

        for (int d = 0; d < 5; ++d) {
            e.dora_ind[d] = 0xFFU;
        }
        for (int d = 0; d < n_dora; ++d) {
            const int di = static_cast<int>(cm.dora_indicators[d]);
            if (di >= 0 && di < 37) {
                e.dora_ind[d] = static_cast<u8>(di);
                ++sm.dora_f_final[mortal_dora_next(to_tile_type(di))];
            }
        }
        for (int f = 0; f < 34; ++f) {
            e.dora_factor[f] = sm.dora_f_final[f];
        }

        // Start-of-round kawa None padding (update.rs:820-825)
        for (int rel = 0; rel < static_cast<int>(e.oya_rel); ++rel) {
            KawaEntry ne{};
            sm.kawa[rel][sm.kawa_len[rel]++] = ne;
        }

        // Reveal initial dora indicator
        sm.akas_seen = 0U;
        int dora_rev = 0;
        auto reveal_next_dora = [&]() {
            if (dora_rev < n_dora && e.dora_ind[dora_rev] < 37U) {
                const int di = static_cast<int>(e.dora_ind[dora_rev++]);
                const int df = to_tile_type(di);
                ++sm.tiles_seen[df];
                if (di >= 34) {
                    sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(di - 34));
                }
                ++sm.dora_f_cur[mortal_dora_next(df)];
            }
        };
        reveal_next_dora();

        // Pre-compute self's current 3n+1 can_win mask from mahcu for same-cycle furiten replay
        const u32 hi_mw = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHiMasksAndYaku)];
        const u64 self_cw =
            static_cast<u64>(
                a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kCanWinLo0 + self)]
            ) |
            (static_cast<u64>((hi_mw >> static_cast<u32>(self * 2)) & 3U) << 32U);

        for (int r = 0; r < 4; ++r) {
            sm.int_kan_n[r] = 0U;
            for (int k = 0; k < 4; ++k)
                sm.int_kan[r][k] = 0U;
            sm.int_cp[r][0] = 0xFFU;
            sm.int_cp[r][1] = 0xFFU;
            sm.rii_pending[r] = 0U;
        }
        bool pend_kan_dora = false;
        int last_disc_abs = -1;
        int last_disc_t37 = -1;
        int self_last_disc_step = -1;
        u8 self_real_disc = 0U;
        for (int f = 0; f < 34; ++f) {
            sm.seen_at_3n1[f] = sm.tiles_seen[f];
        }
        sm.self_same_cycle_fur = 0U;

        const int steps = (round_step < kActionHistoryLength) ? round_step : kActionHistoryLength;
        for (int stp = 0; stp < steps; ++stp) {
            const u16 hw = a.batch.history[fast::aosoa_idx(g, kActionHistoryLength, stp)];
            const int p = static_cast<int>((hw >> 9U) & 3U);
            const int act = static_cast<int>(hw & 0x7FU);
            const int tg = static_cast<int>((hw >> 7U) & 3U) - 1;
            const int rel = (p - self + 4) & 3;

            if (act == kActionRiichi) {
                sm.rii_pending[p] = 1U;
                sm.riichi_decl_flag[rel] = 1U;
            } else if (act >= 0 && act < kTileTypesWithRed) {
                const int f = to_tile_type(act);
                const bool is_aka = (act >= 34);
                const bool is_ted = (tg == 0);
                const bool is_rii = (sm.rii_pending[p] != 0U);
                const bool is_dora = (sm.dora_f_cur[f] > 0U);
                sm.rii_pending[p] = 0U;

                if (sm.kawa_len[rel] < 32U) {
                    KawaEntry ke{};
                    ke.t37 = static_cast<u8>(act);
                    ke.flags = static_cast<u8>(
                        1U | (is_aka ? 2U : 0U) | (is_dora ? 4U : 0U) | (is_ted ? 8U : 0U) |
                        (is_rii ? 16U : 0U)
                    );
                    ke.cp0 = sm.int_cp[rel][0];
                    ke.cp1 = sm.int_cp[rel][1];
                    ke.n_kan = sm.int_kan_n[rel];
                    for (int k = 0; k < static_cast<int>(ke.n_kan) && k < 4; ++k) {
                        ke.kan[k] = sm.int_kan[rel][k];
                    }
                    sm.kawa[rel][sm.kawa_len[rel]++] = ke;
                }
                sm.int_cp[rel][0] = 0xFFU;
                sm.int_cp[rel][1] = 0xFFU;
                sm.int_kan_n[rel] = 0U;

                ++sm.kawa_ov_cnt[rel][f];
                if (is_aka) {
                    sm.kawa_ov_aka[rel] |= static_cast<u8>(1U << static_cast<u32>(act - 34));
                    sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(act - 34));
                }
                ++sm.tiles_seen[f];
                if (is_ted) {
                    sm.last_ted[rel][0] = static_cast<u8>(act);
                    sm.last_ted[rel][1] = is_dora ? 1U : 0U;
                }
                if (is_rii) {
                    sm.rii_sute[rel][0] = static_cast<u8>(act);
                    sm.rii_sute[rel][1] = is_dora ? 1U : 0U;
                }
                if (pend_kan_dora) {
                    reveal_next_dora();
                    pend_kan_dora = false;
                }
                last_disc_abs = p;
                last_disc_t37 = act;
                if (p == self) {
                    ++self_real_disc;
                    e.discarded_mask |= (1ULL << static_cast<u32>(f));
                    self_last_disc_step = stp;
                    for (int t = 0; t < 34; ++t) {
                        sm.seen_at_3n1[t] = sm.tiles_seen[t];
                    }
                }
            } else if (
                act == kActionPon || act == kActionPonRed || act == kActionOpenKan ||
                is_chi_action(act)
            ) {
                const int tgt_f = (last_disc_t37 >= 0) ? to_tile_type(last_disc_t37) : 0;
                const bool tgt_aka = (last_disc_t37 >= 34);
                if ((act == kActionPon || act == kActionPonRed || act == kActionOpenKan) &&
                    last_disc_abs >= 0) {
                    int idx = (last_disc_abs + 1) & 3;
                    while (idx != p) {
                        const int r_pad = (idx - self + 4) & 3;
                        if (sm.kawa_len[r_pad] < 32U) {
                            KawaEntry ne{};
                            sm.kawa[r_pad][sm.kawa_len[r_pad]++] = ne;
                        }
                        idx = (idx + 1) & 3;
                    }
                }
                FuuroSlot fs{};
                if (is_chi_action(act)) {
                    const int ci = chi_index(act);
                    const int lo = tgt_f - ci;
                    const bool red =
                        (act == kActionChiLRed || act == kActionChiMRed || act == kActionChiRRed);
                    fs.n_tiles = 3U;
                    fs.tiles[0] = static_cast<u8>(lo);
                    fs.tiles[1] = static_cast<u8>(lo + 1);
                    fs.tiles[2] = static_cast<u8>(lo + 2);
                    fs.has_aka = (tgt_aka || red) ? 1U : 0U;
                    u8 c0 = 0xFFU, c1 = 0xFFU;
                    for (int k = 0; k < 3; ++k) {
                        const int tf = lo + k;
                        if (tf == tgt_f)
                            continue;
                        ++sm.tiles_seen[tf];
                        if (c0 == 0xFFU)
                            c0 = static_cast<u8>(tf);
                        else
                            c1 = static_cast<u8>(tf);
                    }
                    if (red && lo <= 26) {
                        sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(lo / 9));
                    }
                    sm.int_cp[rel][0] = (c0 < c1) ? c0 : c1;
                    sm.int_cp[rel][1] = (c0 < c1) ? c1 : c0;
                } else if (act == kActionPon || act == kActionPonRed) {
                    const bool red = (act == kActionPonRed);
                    fs.n_tiles = 3U;
                    fs.tiles[0] = static_cast<u8>(tgt_f);
                    fs.tiles[1] = static_cast<u8>(tgt_f);
                    fs.tiles[2] = static_cast<u8>(tgt_f);
                    fs.has_aka = (tgt_aka || red) ? 1U : 0U;
                    sm.tiles_seen[tgt_f] = static_cast<u8>(sm.tiles_seen[tgt_f] + 2U);
                    if (red && is_five_type(tgt_f)) {
                        sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                    }
                    sm.int_cp[rel][0] = static_cast<u8>(tgt_f);
                    sm.int_cp[rel][1] = static_cast<u8>(tgt_f);
                    sm.pon_mask[p] |= (1ULL << static_cast<u32>(tgt_f));
                    sm.pon_slot[rel][tgt_f] = sm.fuuro_cnt[rel];
                } else {
                    fs.n_tiles = 4U;
                    for (int k = 0; k < 4; ++k)
                        fs.tiles[k] = static_cast<u8>(tgt_f);
                    fs.has_aka = is_five_type(tgt_f) ? 1U : 0U;
                    sm.tiles_seen[tgt_f] = static_cast<u8>(sm.tiles_seen[tgt_f] + 3U);
                    if (is_five_type(tgt_f)) {
                        sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                    }
                    if (sm.int_kan_n[rel] < 4U) {
                        sm.int_kan[rel][sm.int_kan_n[rel]++] = static_cast<u8>(tgt_f);
                    }
                    if (pend_kan_dora) {
                        reveal_next_dora();
                    }
                    pend_kan_dora = true;
                }
                if (sm.fuuro_cnt[rel] < 4U) {
                    sm.fuuro[rel][sm.fuuro_cnt[rel]++] = fs;
                }
                if (p == self && act == kActionOpenKan) {
                    self_last_disc_step = stp;
                    for (int t = 0; t < 34; ++t) {
                        sm.seen_at_3n1[t] = sm.tiles_seen[t];
                    }
                }
            } else if (is_self_kan_action(act)) {
                const int kf = act - kTileTypesWithRed;
                const bool is_kakan = ((sm.pon_mask[p] >> static_cast<u32>(kf)) & 1ULL) != 0ULL;
                if (sm.int_kan_n[rel] < 4U) {
                    sm.int_kan[rel][sm.int_kan_n[rel]++] = static_cast<u8>(kf);
                }
                if (pend_kan_dora) {
                    reveal_next_dora();
                    pend_kan_dora = false;
                }
                if (is_kakan) {
                    const u8 ps = sm.pon_slot[rel][kf];
                    if (ps < 4U) {
                        sm.fuuro[rel][ps].tiles[3] = static_cast<u8>(kf);
                        sm.fuuro[rel][ps].n_tiles = 4U;
                        if (is_five_type(kf)) {
                            sm.fuuro[rel][ps].has_aka = 1U;
                            sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(kf / 9));
                        }
                    }
                    ++sm.tiles_seen[kf];
                    pend_kan_dora = true;
                } else {
                    sm.ankan_mask[rel] |= (1ULL << static_cast<u32>(kf));
                    sm.tiles_seen[kf] = static_cast<u8>(sm.tiles_seen[kf] + 4U);
                    if (is_five_type(kf)) {
                        sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(kf / 9));
                    }
                    reveal_next_dora();
                }
                if (p == self) {
                    self_last_disc_step = stp;
                    for (int t = 0; t < 34; ++t) {
                        sm.seen_at_3n1[t] = sm.tiles_seen[t];
                    }
                }
            }
        }
        // Reveal any remaining dora indicators (e.g. if history hit cap or pending resolved)
        while (dora_rev < n_dora) {
            reveal_next_dora();
        }
        // Check same-cycle opponent discards BEFORE the current offered discard (if any)
        const int fur_end = (target >= 0 && steps > 0) ? (steps - 1) : steps;
        for (int stp = self_last_disc_step + 1; stp < fur_end; ++stp) {
            const u16 hw = a.batch.history[fast::aosoa_idx(g, kActionHistoryLength, stp)];
            const int p = static_cast<int>((hw >> 9U) & 3U);
            const int act = static_cast<int>(hw & 0x7FU);
            if (p != self && act >= 0 && act < kTileTypesWithRed) {
                const int f = to_tile_type(act);
                if (((self_cw >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                    sm.self_same_cycle_fur = 1U;
                }
            }
        }

        // Add self's current concealed hand to tiles_seen & akas_seen (and 3n+1 hand to seen_at_3n1)
        u32 h3n1_m = e.hm, h3n1_p = e.hp, h3n1_s = e.hs, h3n1_z = e.hz;
        if (e.last_self_tsumo >= 0) {
            mortal_swar_sub_t37(
                h3n1_m,
                h3n1_p,
                h3n1_s,
                h3n1_z,
                static_cast<int>(e.last_self_tsumo)
            );
        }
        int self_hand_dora = __popc((e.hz >> 21U) & 7U);
        sm.akas_seen |= static_cast<u8>((e.hz >> 21U) & 7U);
        for (int f = 0; f < 34; ++f) {
            const int hc = mortal_swar_cnt(e.hm, e.hp, e.hs, e.hz, f);
            sm.tiles_seen[f] =
                static_cast<u8>(clamp_int(static_cast<int>(sm.tiles_seen[f]) + hc, 0, 4));
            const int h3c = mortal_swar_cnt(h3n1_m, h3n1_p, h3n1_s, h3n1_z, f);
            sm.seen_at_3n1[f] =
                static_cast<u8>(clamp_int(static_cast<int>(sm.seen_at_3n1[f]) + h3c, 0, 4));
            self_hand_dora += hc * static_cast<int>(sm.dora_f_final[f]);
            e.tiles_seen[f] = sm.tiles_seen[f];
        }
        e.akas_seen_mask = sm.akas_seen;

        // Compute doras_owned[0..3] & self ankan list
        e.n_ankans = 0U;
        for (int rel = 0; rel < 4; ++rel) {
            int d_own = (rel == 0) ? self_hand_dora : 0;
            for (int m = 0; m < static_cast<int>(sm.fuuro_cnt[rel]); ++m) {
                const FuuroSlot& fs = sm.fuuro[rel][m];
                for (int k = 0; k < static_cast<int>(fs.n_tiles); ++k) {
                    d_own += static_cast<int>(sm.dora_f_final[fs.tiles[k]]);
                }
                if (fs.has_aka != 0U)
                    ++d_own;
            }
            u64 am = sm.ankan_mask[rel];
            while (am != 0ULL) {
                const int af = __ffsll(static_cast<long long>(am)) - 1;
                am &= (am - 1ULL);
                d_own += 4 * static_cast<int>(sm.dora_f_final[af]) + (is_five_type(af) ? 1 : 0);
                if (rel == 0 && e.n_ankans < 4U) {
                    e.ankan_tiles[e.n_ankans++] = static_cast<u8>(af);
                }
            }
            sm.doras_owned[rel] = static_cast<u8>(d_own);
        }
        const bool is_menzen = ((f0 >> static_cast<u32>(24 + self)) & 1U) != 0U;
        e.num_doras_in_fuuro = (is_menzen && e.n_ankans == 0U)
            ? 0U
            : static_cast<u8>(
                  (static_cast<int>(sm.doras_owned[0]) > self_hand_dora)
                      ? (static_cast<int>(sm.doras_owned[0]) - self_hand_dora)
                      : 0
              );

        // Self waits (karaten-excluded using seen_at_3n1!) & furiten
        u64 w_mask = 0ULL;
        for (int f = 0; f < 34; ++f) {
            if (((self_cw >> static_cast<u32>(f)) & 1ULL) != 0ULL && sm.seen_at_3n1[f] < 4U) {
                w_mask |= (1ULL << static_cast<u32>(f));
            }
        }
        e.waits_mask = w_mask;

        const bool rii_acc = ((f0 >> static_cast<u32>(self)) & 1U) != 0U;
        const bool rii_decl = rii_acc || (((f0 >> static_cast<u32>(4 + self)) & 1U) != 0U);
        const bool mahcu_fur = (((f0 >> static_cast<u32>(16 + self)) & 1U) != 0U) ||
            (((f0 >> static_cast<u32>(20 + self)) & 1U) != 0U);
        const bool at_fur =
            mahcu_fur || (sm.self_same_cycle_fur != 0U) || ((self_cw & e.discarded_mask) != 0ULL);

        // Action cans (read players.legal_action_mask[self] for call overlap fidelity!)
        const u32 pm0 = e.mahcu_pmask0, pm1 = e.mahcu_pmask1, pm2 = e.mahcu_pmask2;
        const u32 em0 = e.mahcu_emask0, em1 = e.mahcu_emask1, em2 = e.mahcu_emask2;
        u64 disc_aka = 0ULL;
        for (int t = 0; t < 37; ++t) {
            if (pmask_bit(em0, em1, em2, t)) {
                disc_aka |= (1ULL << static_cast<u32>(t));
            }
        }
        if (pmask_bit(em0, em1, em2, kActionTsumogiri) && e.last_self_tsumo >= 0) {
            disc_aka |= (1ULL << static_cast<u32>(e.last_self_tsumo));
        }
        // Note: libriichi black-5 bit is cleared if holding only 1 copy which is aka!
        for (int s = 0; s < 3; ++s) {
            const int f5 = s * 9 + 4;
            if (((e.hz >> static_cast<u32>(21 + s)) & 1U) != 0U &&
                mortal_swar_cnt(e.hm, e.hp, e.hs, e.hz, f5) == 1) {
                disc_aka &= ~(1ULL << static_cast<u32>(f5));
            }
        }
        const bool can_disc = (disc_aka != 0ULL);
        const bool can_rii = pmask_bit(em0, em1, em2, kActionRiichi);
        const bool can_tsumo = pmask_bit(em0, em1, em2, kActionTsumo);
        const bool can_ron = pmask_bit(em0, em1, em2, kActionRon);
        const bool can_chi_l =
            pmask_bit(pm0, pm1, pm2, kActionChiL) || pmask_bit(pm0, pm1, pm2, kActionChiLRed);
        const bool can_chi_m =
            pmask_bit(pm0, pm1, pm2, kActionChiM) || pmask_bit(pm0, pm1, pm2, kActionChiMRed);
        const bool can_chi_r =
            pmask_bit(pm0, pm1, pm2, kActionChiR) || pmask_bit(pm0, pm1, pm2, kActionChiRRed);
        const bool can_pon =
            pmask_bit(pm0, pm1, pm2, kActionPon) || pmask_bit(pm0, pm1, pm2, kActionPonRed);
        const bool can_dmk = pmask_bit(pm0, pm1, pm2, kActionOpenKan);
        const bool can_pass = can_chi_l || can_chi_m || can_chi_r || can_pon || can_dmk || can_ron;
        u64 kan_m = 0ULL;
        bool has_ankan = false, has_kakan = false;
        for (int f = 0; f < 34; ++f) {
            if (pmask_bit(em0, em1, em2, 37 + f)) {
                kan_m |= (1ULL << static_cast<u32>(f));
                if (((sm.pon_mask[self] >> static_cast<u32>(f)) & 1ULL) != 0ULL)
                    has_kakan = true;
                else
                    has_ankan = true;
            }
        }
        const bool can_ryu = can_disc && pmask_bit(em0, em1, em2, kActionKyuushu);
        const bool is_non_dec = pmask_bit(em0, em1, em2, kActionDummy) ||
            (!can_disc && pmask_bit(em0, em1, em2, kActionKyuushu));

        e.discard_cand_aka_mask = disc_aka;
        e.kan_cand_mask = kan_m;
        e.flags = static_cast<u8>(
            (can_disc ? kMfCanDiscard : 0U) | (can_rii ? kMfCanRiichi : 0U) |
            (can_tsumo ? kMfCanTsumo : 0U) | (can_ron ? kMfCanRon : 0U) |
            (can_dmk ? kMfCanDaiminkan : 0U) | (has_ankan ? kMfCanAnkan : 0U) |
            (has_kakan ? kMfCanKakan : 0U) | (can_ryu ? kMfCanRyukyoku : 0U)
        );
        // ES-06: track real self discards (ignoring start-of-round None kawa padding for S/W/N!)
        const bool no_calls_or_kans =
            (sm.fuuro_cnt[0] == 0U && sm.fuuro_cnt[1] == 0U && sm.fuuro_cnt[2] == 0U &&
             sm.fuuro_cnt[3] == 0U && sm.ankan_mask[0] == 0ULL && sm.ankan_mask[1] == 0ULL &&
             sm.ankan_mask[2] == 0ULL && sm.ankan_mask[3] == 0ULL);
        const bool is_first_unint = (self_real_disc == 0U && no_calls_or_kans);
        e.flags2 = static_cast<u8>(
            (is_menzen ? kMf2IsMenzen : 0U) | (rii_acc ? kMf2RiichiAcc : 0U) |
            (rii_decl ? kMf2RiichiDecl : 0U) | (at_fur ? kMf2AtFuriten : 0U) |
            ((((f0 >> static_cast<u32>(8 + self)) & 1U) != 0U || is_first_unint) ? kMf2CanWRiichi
                                                                                 : 0U) |
            ((((f0 >> static_cast<u32>(12 + self)) & 1U) != 0U) ? kMf2IsIppatsu : 0U) |
            ((((f1 >> 30U) & 1U) != 0U) ? kMf2IsHaitei : 0U) |
            ((((f1 >> 29U) & 1U) != 0U) ? kMf2CanAfterKan : 0U)
        );
        const bool quick_bypass = a.enable_quick_eval && !a.at_kan_select && can_disc && !can_rii &&
            !can_tsumo && !has_ankan && !has_kakan && !can_ryu && (__popcll(disc_aka) == 1);
        // kFlags1 bit 28 = kan_declared; kRoundPack bit 31 = can_robbing_kan.
        const bool robbing_kan = ((((f1 >> 28U) | (rp >> 31U)) & 1U) != 0U) && (target >= 0);
        e.flags3 = static_cast<u8>(
            (robbing_kan ? kMf3RobbingKan : 0U) | (is_first_unint ? kMf3FirstTurnTenhou : 0U) |
            (quick_bypass ? kMf3QuickBypass : 0U) | (is_non_dec ? kMf3NonDecision : 0U) |
            (can_pass ? kMf3CanPass : 0U)
        );
        if (is_non_dec) {
            e.quick_mahcu_action =
                pmask_bit(em0, em1, em2, kActionDummy) ? kActionDummy : kActionKyuushu;
        } else if (quick_bypass) {
            const int only_t = __ffsll(static_cast<long long>(disc_aka)) - 1;
            e.quick_mahcu_action = decode_mortal_to_mahcu_single(e, only_t);
        }

        // Exact libriichi state.shanten (3n+1 pre-tsumo after draw, 3n+2 after chi/pon, clamped >= 0)
        int st_sh = 0;
        if (can_disc && e.last_self_tsumo < 0) {
            st_sh =
                mortal_shanten_swar(a.tables, e.hm, e.hp, e.hs, e.hz, static_cast<int>(e.len_div3));
        } else {
            st_sh = mortal_shanten_swar(
                a.tables,
                h3n1_m,
                h3n1_p,
                h3n1_s,
                h3n1_z,
                static_cast<int>(e.len_div3)
            );
        }
        e.shanten = static_cast<i8>((st_sh < 0) ? 0 : st_sh);

        // Legal mask46
        if (a.at_kan_select) {
            for (int f = 0; f < 34; ++f) {
                if (((kan_m >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                    mask[f] = 1U;
                }
            }
        } else {
            for (int t = 0; t < 37; ++t) {
                if (((disc_aka >> static_cast<u32>(t)) & 1ULL) != 0ULL) {
                    mask[t] = 1U;
                }
            }
            if (can_rii)
                mask[37] = 1U;
            if (can_chi_l)
                mask[38] = 1U;
            if (can_chi_m)
                mask[39] = 1U;
            if (can_chi_r)
                mask[40] = 1U;
            if (can_pon)
                mask[41] = 1U;
            if (can_dmk || has_ankan || has_kakan)
                mask[42] = 1U;
            if (can_tsumo || can_ron)
                mask[43] = 1U;
            if (can_ryu)
                mask[44] = 1U;
            if (can_pass)
                mask[45] = 1U;
        }
    }
    __syncthreads();

    // Fast exit for quick-eval / non-decision lanes when not explicitly encoding obs!
    const MortalExtractedState& e = sm.ext;
    const bool skip_obs =
        ((e.flags3 & (kMf3QuickBypass | kMf3NonDecision)) != 0U) && a.enable_quick_eval;
    if (skip_obs) {
        if (tid == 0) {
            a.ext[slot] = sm.ext;
        }
        return;
    }

    // 3. Parallel 34-tile discard shanten (ch 875, 876, riichi_discard_aka_mask, real_time_shanten)
    const bool can_disc = (e.flags & kMfCanDiscard) != 0U;
    if (can_disc && tid < 34) {
        const int c = mortal_swar_cnt(e.hm, e.hp, e.hs, e.hz, tid);
        if (c > 0) {
            u32 tm = e.hm, tp = e.hp, ts = e.hs, tz = e.hz;
            mortal_swar_add(tm, tp, ts, tz, tid, -1);
            const int sh_d =
                mortal_shanten_swar(a.tables, tm, tp, ts, tz, static_cast<int>(e.len_div3));
            sm.sh_after_disc[tid] = static_cast<u8>((sh_d < 0) ? 0 : sh_d);
            const bool has_cand =
                (((e.discard_cand_aka_mask >> static_cast<u32>(tid)) & 1ULL) != 0ULL) ||
                (tid == 4 && ((e.discard_cand_aka_mask >> 34U) & 1ULL) != 0ULL) ||
                (tid == 13 && ((e.discard_cand_aka_mask >> 35U) & 1ULL) != 0ULL) ||
                (tid == 22 && ((e.discard_cand_aka_mask >> 36U) & 1ULL) != 0ULL);
            if (has_cand) {
                if (sh_d == static_cast<int>(e.shanten)) {
                    sm.keep_sh_mask[tid] = 1U;
                } else if (sh_d < static_cast<int>(e.shanten)) {
                    sm.next_sh_mask[tid] = 1U;
                }
            }
        }
    }
    __syncthreads();

    // Thread 0 computes real_time_shanten & riichi_discard_aka_mask, then warp 0 computes
    // ch 877 unconditional_tenpai in 32-way parallel (replaces 476 serial shanten calls on tid 0!).
    if (tid == 0) {
        MortalExtractedState& em = sm.ext;
        int rt_sh = static_cast<int>(em.shanten);
        bool any_next = false;
        for (int f = 0; f < 34; ++f) {
            if (sm.next_sh_mask[f] != 0U)
                any_next = true;
        }
        if (can_disc) {
            if (em.shanten > 0) {
                if (any_next)
                    rt_sh = static_cast<int>(em.shanten) - 1;
            } else if (em.last_self_tsumo >= 0) {
                const int lf = to_tile_type(static_cast<int>(em.last_self_tsumo));
                if (((em.waits_mask >> static_cast<u32>(lf)) & 1ULL) != 0ULL) {
                    rt_sh = -1;
                }
            } else {
                rt_sh = mortal_shanten_swar(
                    a.tables,
                    em.hm,
                    em.hp,
                    em.hs,
                    em.hz,
                    static_cast<int>(em.len_div3)
                );
            }
        }
        em.real_time_shanten = static_cast<i8>(rt_sh);

        // Step-2 Riichi tenpai-making discard mask (0..36)
        u64 rii_d = 0ULL;
        if ((em.flags & kMfCanRiichi) != 0U) {
            for (int t = 0; t < 37; ++t) {
                if (((em.discard_cand_aka_mask >> static_cast<u32>(t)) & 1ULL) != 0ULL) {
                    const int f = to_tile_type(t);
                    if (sm.sh_after_disc[f] == 0U) {
                        rii_d |= (1ULL << static_cast<u32>(t));
                    }
                }
            }
        }
        em.riichi_discard_aka_mask = rii_d;

        if (can_disc && em.shanten <= 1 && em.tiles_left > 0U && rt_sh >= 0 &&
            ((em.flags2 & kMf2RiichiAcc) != 0U)) {
            if ((em.flags2 & kMf2AtFuriten) == 0U && em.last_self_tsumo >= 0) {
                sm.uncond_tp_mask[to_tile_type(static_cast<int>(em.last_self_tsumo))] = 1U;
            }
        }
        a.ext[slot] = sm.ext;
    }
    if (tid < 32) {
        __syncwarp();
        const MortalExtractedState& em = sm.ext;
        const int rt_sh = static_cast<int>(em.real_time_shanten);
        if (can_disc && em.shanten <= 1 && em.tiles_left > 0U && rt_sh >= 0 &&
            ((em.flags2 & kMf2RiichiAcc) == 0U)) {
            constexpr u32 kFullMask = 0xFFFFFFFFU;
            const bool live0 = (sm.tiles_seen[tid] < 4U);
            const bool live1 = (tid < 2) && (sm.tiles_seen[32 + tid] < 4U);
            const u64 live_mask = static_cast<u64>(__ballot_sync(kFullMask, live0)) |
                (static_cast<u64>(__ballot_sync(kFullMask, live1) & 3U) << 32U);
            const bool cd0 = (sm.sh_after_disc[tid] == 0U) &&
                (sm.keep_sh_mask[tid] != 0U || sm.next_sh_mask[tid] != 0U);
            const bool cd1 = (tid < 2) && (sm.sh_after_disc[32 + tid] == 0U) &&
                (sm.keep_sh_mask[32 + tid] != 0U || sm.next_sh_mask[32 + tid] != 0U);
            u64 cd_mask = static_cast<u64>(__ballot_sync(kFullMask, cd0)) |
                (static_cast<u64>(__ballot_sync(kFullMask, cd1) & 3U) << 32U);
            const int mc = static_cast<int>((em.hz >> 24U) & 7U);
            while (cd_mask != 0ULL) {
                const int d = __ffsll(static_cast<long long>(cd_mask)) - 1;
                cd_mask &= (cd_mask - 1ULL);
                u32 tm = em.hm, tp = em.hp, ts = em.hs, tz = em.hz;
                mortal_swar_add(tm, tp, ts, tz, d, -1);
                bool w0 = false;
                if (mortal_swar_cnt(tm, tp, ts, tz, tid) < 4) {
                    u32 wm = tm, wp = tp, ws = ts, wz = tz;
                    mortal_swar_add(wm, wp, ws, wz, tid, 1);
                    w0 =
                        (mortal_shanten_swar(
                             a.tables,
                             wm,
                             wp,
                             ws,
                             wz,
                             static_cast<int>(em.len_div3)
                         ) == -1);
                }
                bool w1 = false;
                if (tid < 2 && mortal_swar_cnt(tm, tp, ts, tz, 32 + tid) < 4) {
                    u32 wm = tm, wp = tp, ws = ts, wz = tz;
                    mortal_swar_add(wm, wp, ws, wz, 32 + tid, 1);
                    w1 =
                        (mortal_shanten_swar(
                             a.tables,
                             wm,
                             wp,
                             ws,
                             wz,
                             static_cast<int>(em.len_div3)
                         ) == -1);
                }
                const u64 win_mask = static_cast<u64>(__ballot_sync(kFullMask, w0)) |
                    (static_cast<u64>(__ballot_sync(kFullMask, w1) & 3U) << 32U);
                const bool fur =
                    ((win_mask & (em.discarded_mask | (1ULL << static_cast<u32>(d)))) != 0ULL);
                u64 live_waits = fur ? 0ULL : (win_mask & live_mask);
                if (live_waits != 0ULL && tid == 0) {
                    swar_to_h37(tm, tp, ts, tz, sm.h37_tmp);
                    while (live_waits != 0ULL) {
                        const int w = __ffsll(static_cast<long long>(live_waits)) - 1;
                        live_waits &= (live_waits - 1ULL);
                        const YakuValue yv = yaku_evaluate(
                            a.tables,
                            sm.h37_tmp,
                            em.melds,
                            mc,
                            w,
                            false,
                            true,
                            static_cast<int>(em.bakaze) - 27,
                            static_cast<int>(em.jikaze) - 27,
                            sm.zero_dora,
                            false,
                            nullptr,
                            false
                        );
                        if (yv.has_yaku) {
                            sm.uncond_tp_mask[d] = 1U;
                            break;
                        }
                    }
                }
                __syncwarp();
            }
        }
    }
    // Vectorized 16-byte float4 zeroing of obs[1012*34] (4x fewer store instructions than scalar).
    static_assert((kInCh * kLen) % 4 == 0, "Mortal obs size must be a multiple of 4 floats");
    {
        auto* const obs4 = reinterpret_cast<float4*>(obs);
        constexpr int kObsF4 = (kInCh * kLen) / 4;
        const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        for (int i = tid; i < kObsF4; i += 64) {
            obs4[i] = z4;
        }
    }
    __syncthreads();

    // 4. Parallel emission of channels 0..888 (all 64 threads write coalesced rows!)
    // Ch 0..3: self tehai thermometer
    if (tid < 34) {
        const int c = mortal_swar_cnt(e.hm, e.hp, e.hs, e.hz, tid);
        for (int k = 0; k < c && k < 4; ++k) {
            obs_assign(obs, k, tid, 1.0F);
        }
        // Ch 835: tiles_seen / 4.0
        obs_assign(obs, 835, tid, static_cast<float>(sm.tiles_seen[tid]) * 0.25F);
        // Ch 860: self waits
        if (((e.waits_mask >> static_cast<u32>(tid)) & 1ULL) != 0ULL) {
            obs_assign(obs, 860, tid, 1.0F);
        }
        // Ch 885..886: ankan / kakan candidates
        if (((e.kan_cand_mask >> static_cast<u32>(tid)) & 1ULL) != 0ULL) {
            const bool is_kk = ((sm.pon_mask[e.self_seat] >> static_cast<u32>(tid)) & 1ULL) != 0ULL;
            obs_assign(obs, is_kk ? 886 : 885, tid, 1.0F);
        }
        // Ch 874..877: discard-turn features
        if (can_disc) {
            const bool has_d =
                (((e.discard_cand_aka_mask >> static_cast<u32>(tid)) & 1ULL) != 0ULL) ||
                (tid == 4 && ((e.discard_cand_aka_mask >> 34U) & 1ULL) != 0ULL) ||
                (tid == 13 && ((e.discard_cand_aka_mask >> 35U) & 1ULL) != 0ULL) ||
                (tid == 22 && ((e.discard_cand_aka_mask >> 36U) & 1ULL) != 0ULL);
            if (has_d)
                obs_assign(obs, 874, tid, 1.0F);
            if (sm.keep_sh_mask[tid] != 0U)
                obs_assign(obs, 875, tid, 1.0F);
            if (sm.next_sh_mask[tid] != 0U)
                obs_assign(obs, 876, tid, 1.0F);
            if (sm.uncond_tp_mask[tid] != 0U)
                obs_assign(obs, 877, tid, 1.0F);
        }
        // Ch 723..750: kawa_overview[0..3] (tile counts)
        for (int rel = 0; rel < 4; ++rel) {
            const int cnt = static_cast<int>(sm.kawa_ov_cnt[rel][tid]);
            for (int k = 0; k < cnt && k < 4; ++k) {
                obs_assign(obs, 723 + rel * 7 + k, tid, 1.0F);
            }
            if (((sm.ankan_mask[rel] >> static_cast<u32>(tid)) & 1ULL) != 0ULL) {
                obs_assign(obs, 831 + rel, tid, 1.0F);
            }
        }
    }

    // Constant-plane channels (filled cooperatively across 64 threads)
    for (int s = 0; s < 3; ++s) {
        if (((e.hz >> static_cast<u32>(21 + s)) & 1U) != 0U) {
            obs_fill(obs, 4 + s, 1.0F, tid, 64);
        }
    }
    for (int rel = 0; rel < 4; ++rel) {
        const float sc = static_cast<float>(e.scores_rel[rel]);
        obs_fill(obs, 7 + 2 * rel, fminf(fmaxf(sc, 0.0F), 100000.0F) * 1.0e-5F, tid, 64);
        obs_fill(obs, 8 + 2 * rel, fminf(fmaxf(sc, 0.0F), 30000.0F) / 30000.0F, tid, 64);
        obs_fill(
            obs,
            718 + rel,
            fminf(static_cast<float>(sm.doras_owned[rel]), 12.0F) / 12.0F,
            tid,
            64
        );
        for (int s = 0; s < 3; ++s) {
            if (((sm.kawa_ov_aka[rel] >> static_cast<u32>(s)) & 1U) != 0U) {
                obs_fill(obs, 723 + rel * 7 + 4 + s, 1.0F, tid, 64);
            }
        }
    }
    obs_fill(obs, 15 + static_cast<int>(e.rank), 1.0F, tid, 64);
    obs_fill(obs, 19 + static_cast<int>(e.kyoku), 1.0F, tid, 64);
    obs_fill(obs, 23, fminf(static_cast<float>(e.honba), 10.0F) * 0.1F, tid, 64);
    obs_fill(obs, 24, fminf(static_cast<float>(e.kyotaku), 10.0F) * 0.1F, tid, 64);
    const int grand_k =
        (((static_cast<int>(e.bakaze) - 27) > 1) ? 1 : (static_cast<int>(e.bakaze) - 27)) * 4 +
        static_cast<int>(e.kyoku);
    obs_fill(obs, 27, static_cast<float>(grand_k) / 7.0F, tid, 64);
    obs_fill(obs, 717, static_cast<float>(e.tiles_left) / 69.0F, tid, 64);
    {
        int d_seen = __popc(sm.akas_seen & 7U);
        for (int f = 0; f < 34; ++f) {
            d_seen += static_cast<int>(sm.tiles_seen[f]) * static_cast<int>(sm.dora_f_final[f]);
        }
        const int d_uns = static_cast<int>(e.n_dora_ind) * 4 + 3 - d_seen;
        obs_fill(obs, 722, fminf(fmaxf(static_cast<float>(d_uns), 0.0F), 23.0F) / 23.0F, tid, 64);
    }

    // Ch 28..34: dora indicators encode_tile_set
    if (tid == 0) {
        obs_assign(obs, 25, static_cast<int>(e.bakaze), 1.0F);
        obs_assign(obs, 26, static_cast<int>(e.jikaze), 1.0F);
        for (int f = 0; f < 34; ++f)
            sm.di_cnt[f] = 0U;
        for (int d = 0; d < static_cast<int>(e.n_dora_ind); ++d) {
            const int t = static_cast<int>(e.dora_ind[d]);
            if (t < 37) {
                const int f = to_tile_type(t);
                const int k = sm.di_cnt[f]++;
                if (k < 4)
                    obs_assign(obs, 28 + k, f, 1.0F);
            }
        }
    }
    for (int d = 0; d < static_cast<int>(e.n_dora_ind); ++d) {
        const int t = static_cast<int>(e.dora_ind[d]);
        if (t >= 34 && t < 37) {
            obs_fill(obs, 32 + (t - 34), 1.0F, tid, 64);
        }
    }

    // Ch 35..716: kawa[0..3] (first 6, last 18 reversed, exp decay)
    int max_kl = 0;
    for (int r = 0; r < 4; ++r) {
        if (static_cast<int>(sm.kawa_len[r]) > max_kl)
            max_kl = static_cast<int>(sm.kawa_len[r]);
    }
    // Self kawa (rel=0): first 6 (ch 35..58), last 18 rev (ch 59..130), decay (ch 131)
    auto emit_self_kawa_slot = [&](int ch_base, const KawaEntry& ke) {
        if ((ke.flags & 1U) == 0U)
            return;
        if (tid == 0) {
            for (int k = 0; k < static_cast<int>(ke.n_kan) && k < 4; ++k) {
                obs_assign(obs, ch_base + 0, static_cast<int>(ke.kan[k]), 1.0F);
            }
            obs_assign(obs, ch_base + 1, to_tile_type(static_cast<int>(ke.t37)), 1.0F);
        }
        if ((ke.flags & 2U) != 0U)
            obs_fill(obs, ch_base + 2, 1.0F, tid, 64);
        if ((ke.flags & 4U) != 0U)
            obs_fill(obs, ch_base + 3, 1.0F, tid, 64);
    };
    const int kl0 = static_cast<int>(sm.kawa_len[0]);
    for (int i = 0; i < 6 && i < kl0; ++i) {
        emit_self_kawa_slot(35 + i * 4, sm.kawa[0][i]);
    }
    for (int i = 0; i < 18 && i < kl0; ++i) {
        emit_self_kawa_slot(59 + i * 4, sm.kawa[0][kl0 - 1 - i]);
    }
    // Opponents kawa (rel=1..3): base = 132 + (rel-1)*195
    auto emit_opp_kawa_slot = [&](int ch_base, const KawaEntry& ke) {
        if ((ke.flags & 1U) == 0U)
            return;
        if (tid == 0) {
            if (ke.cp0 != 0xFFU)
                obs_assign(obs, ch_base + 0, static_cast<int>(ke.cp0), 1.0F);
            if (ke.cp1 != 0xFFU)
                obs_assign(obs, ch_base + 1, static_cast<int>(ke.cp1), 1.0F);
            for (int k = 0; k < static_cast<int>(ke.n_kan) && k < 4; ++k) {
                obs_assign(obs, ch_base + 2, static_cast<int>(ke.kan[k]), 1.0F);
            }
            obs_assign(obs, ch_base + 3, to_tile_type(static_cast<int>(ke.t37)), 1.0F);
        }
        if ((ke.flags & 2U) != 0U)
            obs_fill(obs, ch_base + 4, 1.0F, tid, 64);
        if ((ke.flags & 4U) != 0U)
            obs_fill(obs, ch_base + 5, 1.0F, tid, 64);
        if ((ke.flags & 8U) != 0U)
            obs_fill(obs, ch_base + 6, 1.0F, tid, 64);
        if ((ke.flags & 16U) != 0U)
            obs_fill(obs, ch_base + 7, 1.0F, tid, 64);
    };
    for (int rel = 1; rel <= 3; ++rel) {
        const int base_r = 132 + (rel - 1) * 195;
        const int kl = static_cast<int>(sm.kawa_len[rel]);
        for (int i = 0; i < 6 && i < kl; ++i) {
            emit_opp_kawa_slot(base_r + i * 8, sm.kawa[rel][i]);
        }
        for (int i = 0; i < 18 && i < kl; ++i) {
            emit_opp_kawa_slot(base_r + 48 + i * 8, sm.kawa[rel][kl - 1 - i]);
        }
    }
    // 4-way parallel exponential river-decay emission (one thread per player rel=0..3,
    // preserving exact chronological turn overwrite order for duplicate discarded faces).
    if (tid < 4) {
        const int rel = tid;
        const int kl = static_cast<int>(sm.kawa_len[rel]);
        if (rel == 0) {
            for (int turn = 0; turn < kl; ++turn) {
                const KawaEntry& ke = sm.kawa[0][turn];
                if ((ke.flags & 1U) != 0U) {
                    const float v = expf(-0.2F * static_cast<float>(max_kl - 1 - turn));
                    obs_assign(obs, 131, to_tile_type(static_cast<int>(ke.t37)), v);
                }
            }
        } else {
            const int base_r = 132 + (rel - 1) * 195;
            for (int turn = 0; turn < kl; ++turn) {
                const KawaEntry& ke = sm.kawa[rel][turn];
                if ((ke.flags & 1U) != 0U) {
                    const float v = expf(-0.2F * static_cast<float>(max_kl - 1 - turn));
                    const int f = to_tile_type(static_cast<int>(ke.t37));
                    obs_assign(obs, base_r + 192, f, v);
                    if ((ke.flags & 8U) != 0U)
                        obs_assign(obs, base_r + 193, f, v);
                    if ((ke.flags & 16U) != 0U)
                        obs_assign(obs, base_r + 194, f, v);
                }
            }
        }
    }

    // Ch 751..830: fuuro_overview[0..3] (open melds only, 4 slots x 5 ch)
    for (int rel = 0; rel < 4; ++rel) {
        for (int m = 0; m < static_cast<int>(sm.fuuro_cnt[rel]) && m < 4; ++m) {
            const FuuroSlot& fs = sm.fuuro[rel][m];
            const int cb = 751 + (rel * 4 + m) * 5;
            if (tid == 0) {
                for (int k = 0; k < static_cast<int>(fs.n_tiles); ++k) {
                    int dup = 0;
                    for (int prev = 0; prev < k; ++prev) {
                        if (fs.tiles[prev] == fs.tiles[k])
                            ++dup;
                    }
                    obs_assign(obs, cb + dup, static_cast<int>(fs.tiles[k]), 1.0F);
                }
            }
            if (fs.has_aka != 0U) {
                obs_fill(obs, cb + 4, 1.0F, tid, 64);
            }
        }
    }

    // Ch 836..859: last_tedashis[1..3], riichi_sutehais[1..3], riichi_decl/acc[1..3]
    const u32 f0 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags0)];
    for (int rel = 1; rel <= 3; ++rel) {
        const int abs_p = (static_cast<int>(e.self_seat) + rel) & 3;
        if (sm.last_ted[rel][0] < 37U) {
            const int t = static_cast<int>(sm.last_ted[rel][0]);
            if (tid == 0)
                obs_assign(obs, 836 + (rel - 1) * 3 + 0, to_tile_type(t), 1.0F);
            if (t >= 34)
                obs_fill(obs, 836 + (rel - 1) * 3 + 1, 1.0F, tid, 64);
            if (sm.last_ted[rel][1] != 0U)
                obs_fill(obs, 836 + (rel - 1) * 3 + 2, 1.0F, tid, 64);
        }
        if (sm.rii_sute[rel][0] < 37U) {
            const int t = static_cast<int>(sm.rii_sute[rel][0]);
            if (tid == 0)
                obs_assign(obs, 845 + (rel - 1) * 3 + 0, to_tile_type(t), 1.0F);
            if (t >= 34)
                obs_fill(obs, 845 + (rel - 1) * 3 + 1, 1.0F, tid, 64);
            if (sm.rii_sute[rel][1] != 0U)
                obs_fill(obs, 845 + (rel - 1) * 3 + 2, 1.0F, tid, 64);
        }
        const bool o_acc = ((f0 >> static_cast<u32>(abs_p)) & 1U) != 0U;
        const bool o_dec = o_acc || (((f0 >> static_cast<u32>(4 + abs_p)) & 1U) != 0U) ||
            (sm.riichi_decl_flag[rel] != 0U);
        if (o_dec)
            obs_fill(obs, 854 + (rel - 1), 1.0F, tid, 64);
        if (o_acc)
            obs_fill(obs, 857 + (rel - 1), 1.0F, tid, 64);
    }

    // Ch 861..888: self furiten, shanten, riichi, at_kan_select, offered tile, action cans
    if ((e.flags2 & kMf2AtFuriten) != 0U)
        obs_fill(obs, 861, 1.0F, tid, 64);
    obs_fill(obs, 862 + ((e.shanten > 6) ? 6 : static_cast<int>(e.shanten)), 1.0F, tid, 64);
    if ((e.flags2 & kMf2RiichiAcc) != 0U)
        obs_fill(obs, 869, 1.0F, tid, 64);
    if (a.at_kan_select)
        obs_fill(obs, 870, 1.0F, tid, 64);
    if ((e.flags3 & kMf3CanPass) != 0U && e.last_kawa_tile >= 0) {
        const int lt = static_cast<int>(e.last_kawa_tile);
        const int lf = to_tile_type(lt);
        if (tid == 0)
            obs_assign(obs, 871, lf, 1.0F);
        if (lt >= 34)
            obs_fill(obs, 872, 1.0F, tid, 64);
        if (sm.dora_f_final[lf] > 0U)
            obs_fill(obs, 873, 1.0F, tid, 64);
    }
    if (can_disc && ((e.flags2 & kMf2RiichiDecl) != 0U))
        obs_fill(obs, 878, 1.0F, tid, 64);
    if ((e.flags & kMfCanRiichi) != 0U)
        obs_fill(obs, 879, 1.0F, tid, 64);
    if (pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiL) ||
        pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiLRed))
        obs_fill(obs, 880, 1.0F, tid, 64);
    if (pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiM) ||
        pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiMRed))
        obs_fill(obs, 881, 1.0F, tid, 64);
    if (pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiR) ||
        pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiRRed))
        obs_fill(obs, 882, 1.0F, tid, 64);
    if (pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionPon) ||
        pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionPonRed))
        obs_fill(obs, 883, 1.0F, tid, 64);
    if ((e.flags & kMfCanDaiminkan) != 0U)
        obs_fill(obs, 884, 1.0F, tid, 64);
    if ((e.flags & (kMfCanTsumo | kMfCanRon)) != 0U)
        obs_fill(obs, 887, 1.0F, tid, 64);
    if ((e.flags & kMfCanRyukyoku) != 0U)
        obs_fill(obs, 888, 1.0F, tid, 64);
}

// Post-Pass1 decode: applies quick-eval, agari_guard, and queues Step-2 Riichi / kan_select!
__global__ void __launch_bounds__(64, 4) mortal_post_pass1_kernel(MortalPostPass1Args a) {
    const int slot = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (slot >= a.active_count)
        return;
    const int g = a.active_lanes[slot];
    const MortalExtractedState& e = a.ext[slot];

    if (a.pass2_slot_flags != nullptr) {
        a.pass2_slot_flags[slot] = 0U;
    }
    if ((e.flags3 & (kMf3QuickBypass | kMf3NonDecision)) != 0U) {
        a.mahcu_actions_out[g] = e.quick_mahcu_action;
        return;
    }

    int m_act = a.act46[slot];
    if (m_act == 43 && a.enable_agari_guard) {
        __shared__ i8 s_h37[64][37];
        __shared__ i8 s_dora[64][34];
        __shared__ u8 s_full[64][34];
        __shared__ u8 s_seen[64][34];
        if (!eval_rule_based_agari(
                e,
                a.tables,
                s_h37[threadIdx.x],
                s_dora[threadIdx.x],
                s_full[threadIdx.x],
                s_seen[threadIdx.x]
            )) {
            const float* q = a.q46 + static_cast<std::size_t>(slot) * kActSpace;
            int best_a = 45;
            float best_q = -1.0e29F;
            for (int k = 0; k < kActSpace; ++k) {
                if (k == 43)
                    continue;
                if (q[k] > best_q) {
                    best_q = q[k];
                    best_a = k;
                }
            }
            m_act = best_a;
        }
    }

    // Two-step Riichi -> fused 87..124
    if (m_act == 37) {
        const u64 rm = e.riichi_discard_aka_mask;
        const int rcnt = __popcll(rm);
        if (rcnt <= 1) {
            const int d = (rcnt == 1) ? (__ffsll(static_cast<long long>(rm)) - 1) : 0;
            a.mahcu_actions_out[g] = (d == static_cast<int>(e.last_self_tsumo))
                ? kActionRiichiTsumogiri
                : (kActionRiichiDiscardFirst + d);
        } else {
            if (a.pass2_slot_flags != nullptr) {
                a.pass2_slot_flags[slot] = 1U;
            } else {
                const u32 p2 = atomicAdd(a.pass2_count, 1U);
                a.pass2_slots[p2] = slot;
                a.pass2_kind[p2] = 1U;
            }
        }
        return;
    }

    // Multi-candidate self-kan -> Pass-2 kan_select
    if (m_act == 42 && ((e.flags & kMfCanDaiminkan) == 0U) && (__popcll(e.kan_cand_mask) > 1)) {
        if (a.pass2_slot_flags != nullptr) {
            a.pass2_slot_flags[slot] = 2U;
        } else {
            const u32 p2 = atomicAdd(a.pass2_count, 1U);
            a.pass2_slots[p2] = slot;
            a.pass2_kind[p2] = 2U;
        }
        return;
    }

    a.mahcu_actions_out[g] = decode_mortal_to_mahcu_single(e, m_act);
}

// 1 block (256 threads) per Pass-2 lane: copies obs and mutates ONLY the delta channels!
__global__ void __launch_bounds__(256, 4) mortal_prep_pass2_kernel(MortalPrepPass2Args a) {
    const int p2 = static_cast<int>(blockIdx.x);
    if (p2 >= a.pass2_count)
        return;
    const int tid = static_cast<int>(threadIdx.x);
    const int slot = a.pass2_slots[p2];
    const u8 kind = a.pass2_kind[p2];
    const MortalExtractedState& e = a.ext[slot];

    const float* src =
        a.obs_src + static_cast<std::size_t>(slot) * static_cast<std::size_t>(kInCh * kLen);
    float* dst = a.obs_p2 + static_cast<std::size_t>(p2) * static_cast<std::size_t>(kInCh * kLen);
    const auto* src4 = reinterpret_cast<const float4*>(src);
    auto* dst4 = reinterpret_cast<float4*>(dst);
    constexpr int kObsF4 = (kInCh * kLen) / 4;
    for (int i = tid; i < kObsF4; i += 256) {
        dst4[i] = src4[i];
    }
    u8* m = a.mask_p2 + static_cast<std::size_t>(p2) * static_cast<std::size_t>(kActSpace);
    if (tid < kActSpace) {
        m[tid] = 0U;
    }
    __syncthreads();

    if (kind == 1U) {
        // Riichi Step 2: mutate ch 874, 878, 879, 885..888 + mask46[0..36]
        if (tid < 34) {
            const u64 rm = e.riichi_discard_aka_mask;
            const bool ok = (((rm >> static_cast<u32>(tid)) & 1ULL) != 0ULL) ||
                (tid == 4 && ((rm >> 34U) & 1ULL) != 0ULL) ||
                (tid == 13 && ((rm >> 35U) & 1ULL) != 0ULL) ||
                (tid == 22 && ((rm >> 36U) & 1ULL) != 0ULL);
            obs_assign(dst, 874, tid, ok ? 1.0F : 0.0F);
        }
        obs_fill(dst, 878, 1.0F, tid, 256);
        obs_fill(dst, 879, 0.0F, tid, 256);
        obs_fill(dst, 885, 0.0F, tid, 256);
        obs_fill(dst, 886, 0.0F, tid, 256);
        obs_fill(dst, 887, 0.0F, tid, 256);
        obs_fill(dst, 888, 0.0F, tid, 256);
        if (tid < 37 && (((e.riichi_discard_aka_mask >> static_cast<u32>(tid)) & 1ULL) != 0ULL)) {
            m[tid] = 1U;
        }
    } else {
        // kan_select Step 2: flip ch 870 = 1.0 + mask46[kan_cand]
        obs_fill(dst, 870, 1.0F, tid, 256);
        if (tid < 34 && (((e.kan_cand_mask >> static_cast<u32>(tid)) & 1ULL) != 0ULL)) {
            m[tid] = 1U;
        }
    }
}

__global__ void __launch_bounds__(64, 4) mortal_finish_pass2_kernel(MortalFinishPass2Args a) {
    const int p2 = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (p2 >= a.pass2_count)
        return;
    const int slot = a.pass2_slots[p2];
    const int g = a.active_lanes[slot];
    const u8 kind = a.pass2_kind[p2];
    const MortalExtractedState& e = a.ext[slot];
    const int act = a.act_p2[p2];
    if (kind == 1U) {
        a.mahcu_actions_out[g] = (act == static_cast<int>(e.last_self_tsumo))
            ? kActionRiichiTsumogiri
            : (kActionRiichiDiscardFirst + act);
    } else {
        a.mahcu_actions_out[g] = 37 + act;
    }
}

struct CompactPass2Args {
    const u8* pass2_slot_flags;
    int active_count;
    int* pass2_slots;
    u8* pass2_kind;
    u32* pass2_count;
};

// Deterministic 1-CTA ascending-order Pass-2 compaction (zero atomic scatter non-determinism!).
__global__ void __launch_bounds__(256, 1) mortal_compact_pass2_kernel(CompactPass2Args a) {
    constexpr u32 kFull = 0xFFFFFFFFU;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const u32 lt_mask = (1U << static_cast<u32>(lane)) - 1U;
    __shared__ u32 s_wcnt[8];
    __shared__ u32 s_base;
    if (tid == 0) {
        s_base = 0U;
    }
    __syncthreads();

    for (int base = 0; base < a.active_count; base += 256) {
        const int slot = base + tid;
        const u8 fl = (slot < a.active_count) ? a.pass2_slot_flags[slot] : 0U;
        const bool ok = (fl != 0U);
        const u32 m = __ballot_sync(kFull, ok);
        if (lane == 0) {
            s_wcnt[warp] = static_cast<u32>(__popc(m));
        }
        __syncthreads();
        if (tid == 0) {
            u32 run = s_base;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const u32 c = s_wcnt[w];
                s_wcnt[w] = run;
                run += c;
            }
            s_base = run;
        }
        __syncthreads();
        if (ok) {
            const u32 pos = s_wcnt[warp] + static_cast<u32>(__popc(m & lt_mask));
            a.pass2_slots[pos] = slot;
            a.pass2_kind[pos] = fl;
        }
        __syncthreads();
    }
    if (tid == 0) {
        *a.pass2_count = s_base;
    }
}

}  // namespace

void launch_mortal_compact_active(
    const mahcu::fast::DeviceBatch& batch,
    const std::uint8_t* d_lane_mask,
    int* d_active_lanes,
    mahcu::u32* d_active_count,
    cudaStream_t stream
) {
    if (batch.games <= 0) {
        if (d_active_count != nullptr) {
            ck(cudaMemsetAsync(d_active_count, 0, sizeof(mahcu::u32), stream),
               "mortal compact_active zero count");
        }
        return;
    }
    mortal_compact_active_kernel<<<1U, 256U, 0U, stream>>>(
        {batch, d_lane_mask, d_active_lanes, d_active_count}
    );
    ck(cudaGetLastError(), "mortal compact_active launch");
}

void launch_mortal_encode_base(const MortalEncodeBaseArgs& a, cudaStream_t stream) {
    if (a.active_count <= 0)
        return;
    mortal_encode_base_kernel<<<static_cast<unsigned int>(a.active_count), 64U, 0U, stream>>>(a);
    ck(cudaGetLastError(), "mortal encode_base launch");
}

void launch_mortal_post_pass1(const MortalPostPass1Args& a, cudaStream_t stream) {
    if (a.active_count <= 0) {
        if (a.pass2_count != nullptr) {
            ck(cudaMemsetAsync(a.pass2_count, 0, sizeof(mahcu::u32), stream),
               "mortal post_pass1 zero count");
        }
        return;
    }
    const unsigned int blks = (static_cast<unsigned int>(a.active_count) + 63U) / 64U;
    mortal_post_pass1_kernel<<<blks, 64U, 0U, stream>>>(a);
    ck(cudaGetLastError(), "mortal post_pass1 launch");
    if (a.pass2_slot_flags != nullptr) {
        mortal_compact_pass2_kernel<<<1U, 256U, 0U, stream>>>(
            {a.pass2_slot_flags, a.active_count, a.pass2_slots, a.pass2_kind, a.pass2_count}
        );
        ck(cudaGetLastError(), "mortal compact_pass2 launch");
    }
}

void launch_mortal_prep_pass2(const MortalPrepPass2Args& a, cudaStream_t stream) {
    if (a.pass2_count <= 0)
        return;
    mortal_prep_pass2_kernel<<<static_cast<unsigned int>(a.pass2_count), 256U, 0U, stream>>>(a);
    ck(cudaGetLastError(), "mortal prep_pass2 launch");
}

void launch_mortal_finish_pass2(const MortalFinishPass2Args& a, cudaStream_t stream) {
    if (a.pass2_count <= 0)
        return;
    const unsigned int blks = (static_cast<unsigned int>(a.pass2_count) + 63U) / 64U;
    mortal_finish_pass2_kernel<<<blks, 64U, 0U, stream>>>(a);
    ck(cudaGetLastError(), "mortal finish_pass2 launch");
}

}  // namespace hydra3::ext::mortal_detail
