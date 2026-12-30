#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "ext/epsilon_prism_common.cuh"
#include "ext/mortal_v4_common.cuh"
#include "mahcu/action.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"

namespace hydra3::ext::epsilon_detail {

using namespace mahcu;

namespace {

void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
    }
}

__device__ __forceinline__ float bf16_pre(float x) noexcept {
    return __bfloat162float(__float2bfloat16(x));
}

__device__ __forceinline__ int eps_ceil100(int x) noexcept {
    return ((x + 99) / 100) * 100;
}

__device__ __forceinline__ int eps_dora_next(int f34) noexcept {
    if (f34 < 27) {
        const int s = f34 / 9;
        const int r = f34 - s * 9;
        return s * 9 + ((r == 8) ? 0 : (r + 1));
    }
    if (f34 < 31)
        return 27 + ((f34 == 30) ? 0 : (f34 - 26));
    return 31 + ((f34 == 33) ? 0 : (f34 - 30));
}

__device__ __forceinline__ bool eps_is_term_or_hon(int f34) noexcept {
    if (f34 >= 27)
        return true;
    const int r = f34 % 9;
    return (r == 0 || r == 8);
}

__device__ __forceinline__ bool eps_above(int sw, int aw, int sl, int al) noexcept {
    return (sw > sl) || (sw == sl && aw < al);
}

__device__ __forceinline__ int eps_score_ladder_grade(
    const i32 scores[4],
    const u8 abs_seat[4],
    int rel_dealer,
    int honba,
    int kyotaku,
    int winner,
    int loser,
    bool is_tsumo,
    bool loser_pays
) noexcept {
    if (eps_above(scores[winner], abs_seat[winner], scores[loser], abs_seat[loser])) {
        return 1;  // NOT_NEEDED
    }
    constexpr int kBases[12] = {240, 320, 480, 640, 960, 1280, 1920, 2000, 3000, 4000, 6000, 8000};
    const bool dwin = (winner == rel_dealer);
    for (int g = 0; g < 12; ++g) {
        const int base = kBases[g];
        const int ron = eps_ceil100(base * (dwin ? 6 : 4)) + 300 * honba;
        const int tg =
            (dwin ? (3 * eps_ceil100(2 * base)) : (eps_ceil100(2 * base) + 2 * eps_ceil100(base))) +
            300 * honba;
        const int tl = eps_ceil100(base * ((dwin || loser == rel_dealer) ? 2 : 1)) + 100 * honba;
        const int win_d = (is_tsumo ? tg : ron) + 1000 * kyotaku;
        const int los_d = (!loser_pays) ? 0 : (is_tsumo ? tl : ron);
        if (eps_above(
                scores[winner] + win_d,
                abs_seat[winner],
                scores[loser] - los_d,
                abs_seat[loser]
            )) {
            return g + 2;
        }
    }
    return 14;  // UNREACHABLE
}

struct RawEv {
    u8 kind;  // 0=DISC, 1=CHI, 2=PON, 3=DMK, 4=ANKAN, 5=KAKAN
    u8 author;  // rel seat 0..3
    u8 tile;  // physical 0..33
    u8 flags;  // bit0=aka, bit1=tsumo, bit2=riichi_decl
    i8 called_by;
    i8 called_tile;
    i8 source;
    u8 aka_src;
    u8 disc_idx;
    i16 link_raw;
};

struct PubEv {
    u8 kind;  // 0..6 (6=DORA_INDICATOR)
    u8 author;
    u8 tile;
    u8 flags;
    i8 called_by;
    i8 called_tile;
    i8 source;
    u8 aka_src;
    u8 disc_idx;
    i16 link_pos;
};

struct ObsWorkSmem {
    RawEv raw[108];
    PubEv pub[kMaxEv];
    i16 raw_to_pos[108];
    i16 riichi_raw[4];
    i16 riichi_pos[4];
    i16 last_disc_pos[4];
    u8 disc_cnt[4];
    u8 meld_cnt_p[4];
    u8 kan_cnt_p[4];
    u8 open_yakuhai[4];
    u8 open_suit_mask[4];
    u8 open_has_term[4];
    u8 open_has_chi[4];
    u8 open_dora[4];
    u8 nagashi_ok[4];
    u8 menzen_p[4];
    u8 riichi_lvl[4];
    u8 pon_raw_idx[4][34];
    u8 pon_meld_slot[4][34];
    u8 pon_called_tile[4][34];
    i8 pon_src[4][34];
    u8 pon_aka_src[4][34];
    u8 ind_t37[5];
    u8 safety[4][34];
    u8 cur_wait[34];
    u8 cur_ukeire[34];
    int kan_raw[4];
    u8 kan_kind_list[4];
    u8 rii_pend[4];
    u64 riv[4];
    u64 aft_r[4];
    u64 cyc[4];
    u64 hand_k[3];
    u64 ind_k[3];
    int meld_f[3];
    int ev_f[3];
    int order[3];
    int ind_after[4];
    u8 fixed_self[34];
    EpsParsedState ps;
};

struct CompactArgs {
    fast::DeviceBatch batch;
    const u8* lane_mask;
    int* active_lanes;
    u32* active_count;
};
}  // namespace
}  // namespace hydra3::ext::epsilon_detail
