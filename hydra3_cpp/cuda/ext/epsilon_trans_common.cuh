#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "ext/epsilon_prism_common.cuh"
#include "ext/mortal_v4_common.cuh"
#include "mahcu/action.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/yaku.hpp"

namespace hydra3::ext::epsilon_detail {
namespace {

using namespace mahcu;
using Sz = std::size_t;

void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
    }
}

__device__ __forceinline__ float bf16_pre(float x) noexcept {
    return __bfloat162float(__float2bfloat16(x));
}

__device__ __forceinline__ bool mask_bit(u32 m0, u32 m1, u32 m2, int bit) noexcept {
    if (bit < 32)
        return ((m0 >> static_cast<u32>(bit)) & 1U) != 0U;
    if (bit < 64)
        return ((m1 >> static_cast<u32>(bit - 32)) & 1U) != 0U;
    return ((m2 >> static_cast<u32>(bit - 64)) & 1U) != 0U;
}

__device__ __forceinline__ int suit_of_five(int f) noexcept {
    return (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
}

__device__ __forceinline__ int eps_ceil100(int x) noexcept {
    return ((x + 99) / 100) * 100;
}

__device__ __forceinline__ int eps_normal_base(int han, int fu) noexcept {
    if (han >= 13)
        return 8000;
    if (han >= 11)
        return 6000;
    if (han >= 8)
        return 4000;
    if (han >= 6)
        return 3000;
    if (han >= 5)
        return 2000;
    const int raw = fu << (han + 2);
    return (raw < 2000) ? raw : 2000;
}

__device__ __forceinline__ bool eps_above(int sw, int aw, int sl, int al) noexcept {
    return (sw > sl) || (sw == sl && aw < al);
}

__device__ __forceinline__ int eps_rank0(
    int s0,
    int s1,
    int s2,
    int s3,
    int a0,
    int a1,
    int a2,
    int a3
) noexcept {
    int r = 0;
    if (eps_above(s1, a1, s0, a0))
        ++r;
    if (eps_above(s2, a2, s0, a0))
        ++r;
    if (eps_above(s3, a3, s0, a0))
        ++r;
    return r;
}

__device__ __forceinline__ bool eps_hanchan_finished(
    int s0,
    int s1,
    int s2,
    int s3,
    int a0,
    int a1,
    int a2,
    int a3,
    int kyoku,
    int rel_dealer
) noexcept {
    if (s0 < 0 || s1 < 0 || s2 < 0 || s3 < 0)
        return true;
    if (kyoku >= 11)
        return true;
    if (kyoku < 7)
        return false;
    if (rel_dealer != 0) {
        return (s0 >= 30000 || s1 >= 30000 || s2 >= 30000 || s3 >= 30000);
    }
    return (s0 >= 30000) && (eps_rank0(s0, s1, s2, s3, a0, a1, a2, a3) == 0);
}

__device__ __forceinline__ u16
eps_meld_to_mahcu(u8 kind, u8 base, u8 called, i8 src, u8 aka_src) noexcept {
    const int s = (src > 0 && src < 4) ? static_cast<int>(src) : 1;
    if (kind == 0U) {  // CHI
        const int ci = static_cast<int>(called) - static_cast<int>(base);
        const int act = kActionChiL + ci * 2 + ((aka_src == 2U) ? 1 : 0);
        const int tgt =
            (aka_src == 1U) ? to_red(static_cast<int>(called)) : static_cast<int>(called);
        return meld_make(act, tgt, 3);
    }
    if (kind == 1U) {  // PON
        const int act = (aka_src == 2U) ? kActionPonRed : kActionPon;
        const int tgt = (aka_src == 1U) ? to_red(static_cast<int>(base)) : static_cast<int>(base);
        return meld_make(act, tgt, s);
    }
    if (kind == 2U) {  // DAIMINKAN
        const int tgt = (aka_src == 1U) ? to_red(static_cast<int>(base)) : static_cast<int>(base);
        return meld_make(kActionOpenKan, tgt, s);
    }
    if (kind == 3U) {  // ANKAN
        return meld_make(kTileTypesWithRed + static_cast<int>(base), static_cast<int>(base), 0);
    }
    // KAKAN
    return meld_make(kTileTypesWithRed + static_cast<int>(base), static_cast<int>(base), s);
}

__device__ __forceinline__ void swar_to_h37_with_red(
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    u8 red_mask,
    i8* out37
) noexcept {
#pragma unroll
    for (int f = 0; f < 34; ++f) {
        out37[f] = static_cast<i8>(mortal_detail::mortal_swar_cnt(hm, hp, hs, hz, f));
    }
    const int r0 = (red_mask & 1U) ? 1 : 0;
    const int r1 = ((red_mask >> 1U) & 1U) ? 1 : 0;
    const int r2 = ((red_mask >> 2U) & 1U) ? 1 : 0;
    out37[34] = static_cast<i8>(r0);
    out37[35] = static_cast<i8>(r1);
    out37[36] = static_cast<i8>(r2);
    out37[4] = static_cast<i8>(out37[4] - r0);
    out37[13] = static_cast<i8>(out37[13] - r1);
    out37[22] = static_cast<i8>(out37[22] - r2);
}

struct LegalAct {
    u8 kind;  // 0=DAHAI, 1=CHI, 2=PON, 3=DMK, 4=ANKAN, 5=KAKAN, 6=RIICHI, 7=TSUMO, 8=RON, 9=PASS, 10=KYUUSHU
    i8 tile;  // physical 0..33, or -1
    u8 sel;  // 0=N/A, 1=NON_AKA, 2=AKA, 3=TSUMOGIRI, 4=TSUMOGIRI_AKA
    i8 base_tile;  // for CHI: lowest tile; else tile
    u8 role;  // 0=DISCARD, 1=RIICHI, 2=CALL, 3=KAN, 4=TSUMO, 5=RON, 6=KYUSHU, 7=PASS
    u8 rep;  // twin representative index
    i8 base_act;  // index of dama/pass base action, or -1
    u8 t_cnt;  // number of transitions emitted by this legal action
    u8 t_first;  // local first transition offset
    u8 pad;
    i16 mahcu_id;  // 0..124
};

struct TransDesc {
    u8 act_idx;  // index into LegalAct[0..n_act-1]
    i8 call_disc_tile;  // 0..33 for CHI/PON post-call discard, else -1
    u8 call_disc_sel;  // 1=NON_AKA, 2=AKA, 0 otherwise
    u8 pad;
};

struct CandSmem {
    EpsParsedState ps;
    LegalAct legal[kMaxActPerGame];
    TransDesc tdesc[kMaxTransPerGame];
    i8 sh_min[kMaxTransPerGame];
    u8 live_uk[kMaxTransPerGame];
    float riichi_delta[kMaxActPerGame][6];
    float win_exact[10];
    i32 win_cat[4];
    i8 dora_i8[36];  // 4-byte padded so 32-bit loads of [32..33] never overlap th_h37[0][0..1]
    i8 th_h37[64][37];
    u16 th_melds[64][4];
    u8 ch_tmp[34];
    int n_act;
    int n_trans;
    int aoff;
    int toff;
    u8 has_ron;
    u8 trivial;
    i16 trivial_act;
};

__device__ __forceinline__ u8 eps_role_of_kind(u8 kind) noexcept {
    switch (kind) {
        case 0U:
            return 0U;  // DISCARD
        case 6U:
            return 1U;  // RIICHI
        case 1U:
        case 2U:
        case 3U:
            return 2U;  // CALL
        case 4U:
        case 5U:
            return 3U;  // KAN
        case 7U:
            return 4U;  // TSUMO
        case 8U:
            return 5U;  // RON
        case 10U:
            return 6U;  // KYUSHU
        default:
            return 7U;  // PASS
    }
}

__device__ __forceinline__ void add_legal(
    CandSmem& sm,
    u8 kind,
    int tile,
    u8 sel,
    int base_tile,
    int mahcu_id
) noexcept {
    if (sm.n_act >= kMaxActPerGame)
        return;
    LegalAct la{};
    la.kind = kind;
    la.tile = static_cast<i8>(tile);
    la.sel = sel;
    la.base_tile = static_cast<i8>(base_tile);
    la.role = eps_role_of_kind(kind);
    la.rep = static_cast<u8>(sm.n_act);
    la.base_act = -1;
    la.t_cnt = 0U;
    la.t_first = 0U;
    la.mahcu_id = static_cast<i16>(mahcu_id);
    sm.legal[sm.n_act++] = la;
}

}  // namespace
}  // namespace hydra3::ext::epsilon_detail
