#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "fast_state.hpp"
#include "hydra3/ext/mortal_v4_gpu.hpp"
#include "mahcu/common.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/yaku.hpp"
#include "mortal_common_math.cuh"

namespace hydra3::ext::mortal_detail {

__device__ __forceinline__ mahcu::u32 mortal_merge_sh_dp_slot_packed6(
    mahcu::u32 a0p,
    mahcu::u32 a1p,
    mahcu::u32 b0p,
    mahcu::u32 b1p,
    int s
) noexcept {
    mahcu::u32 best0 = 255U;
    mahcu::u32 best1 = 255U;
    for (int k = 0; k <= s; ++k) {
        const mahcu::u32 sa = static_cast<mahcu::u32>((s - k) * 6);
        const mahcu::u32 sb = static_cast<mahcu::u32>(k * 6);
        const mahcu::u32 a0v = (a0p >> sa) & 63U;
        const mahcu::u32 a1v = (a1p >> sa) & 63U;
        const mahcu::u32 b0v = (b0p >> sb) & 63U;
        const mahcu::u32 b1v = (b1p >> sb) & 63U;
        const mahcu::u32 c0 = a0v + b0v;
        if (c0 < best0) {
            best0 = c0;
        }
        const mahcu::u32 c1a = a1v + b0v;
        const mahcu::u32 c1b = a0v + b1v;
        const mahcu::u32 c1 = (c1a < c1b) ? c1a : c1b;
        if (c1 < best1) {
            best1 = c1;
        }
    }
    return best0 | (best1 << 8U);
}

template <int kTsets>
__device__ __forceinline__ int mortal_combine_sh_dp_packed6(
    mahcu::u32 n0p,
    mahcu::u32 n1p,
    mahcu::u32 e0p,
    mahcu::u32 e1p
) noexcept {
    int best = 255;
#pragma unroll
    for (int i = 0; i <= kTsets; ++i) {
        const mahcu::u32 si = static_cast<mahcu::u32>(i * 6);
        const mahcu::u32 sj = static_cast<mahcu::u32>((kTsets - i) * 6);
        const int a = static_cast<int>((n0p >> si) & 63U) + static_cast<int>((e1p >> sj) & 63U);
        const int b = static_cast<int>((n1p >> si) & 63U) + static_cast<int>((e0p >> sj) & 63U);
        if (a < best) {
            best = a;
        }
        if (b < best) {
            best = b;
        }
    }
    return best;
}

__device__ __forceinline__ void mortal_shanten_base_init_warp_hopper(
    const mahcu::Tables& tables,
    mahcu::u32 hm,
    mahcu::u32 hp,
    mahcu::u32 hs,
    mahcu::u32 hz,
    int len_div3,
    int lane,
    MortalShantenBaseHopper& sb
) noexcept {
    constexpr mahcu::u32 kFull = 0xFFFFFFFFU;
    __syncwarp();
    int my_code = 0;
    mahcu::u32 my_w = 0U;
    if (lane < 4) {
        if (lane == 0) {
            my_code = mortal_suit_code9(hm);
        } else if (lane == 1) {
            my_code = mortal_suit_code9(hp);
        } else if (lane == 2) {
            my_code = mortal_suit_code9(hs);
        } else {
            my_code = mortal_honor_code7(hz);
        }
        sb.code[lane] = my_code;
        my_w = mahcu::swar::table_ldg(tables.shanten + my_code);
    }
    const mahcu::u32 w0 = __shfl_sync(kFull, my_w, 0);
    const mahcu::u32 w1 = __shfl_sync(kFull, my_w, 1);
    const mahcu::u32 w2 = __shfl_sync(kFull, my_w, 2);
    const mahcu::u32 w3 = __shfl_sync(kFull, my_w, 3);

    // Phase 1: 10 lanes compute m01 = merge(w0, w1) [lanes 0..4] and m23 = merge(w2, w3) [5..9].
    mahcu::u32 my_b01 = 0U;
    if (lane < 10) {
        const bool is_hi = (lane >= 5);
        const int s = is_hi ? (lane - 5) : lane;
        mahcu::u32 a0p = 0U;
        mahcu::u32 a1p = 0U;
        mahcu::u32 b0p = 0U;
        mahcu::u32 b1p = 0U;
        mortal_unpack_sh_row_packed6(is_hi ? w2 : w0, a0p, a1p);
        mortal_unpack_sh_row_packed6(is_hi ? w3 : w1, b0p, b1p);
        my_b01 = mortal_merge_sh_dp_slot_packed6(a0p, a1p, b0p, b1p, s);
    }
    mahcu::u32 m01_0p = 0U;
    mahcu::u32 m01_1p = 0U;
    mahcu::u32 m23_0p = 0U;
    mahcu::u32 m23_1p = 0U;
#pragma unroll
    for (int s = 0; s < 5; ++s) {
        const mahcu::u32 v01 = __shfl_sync(kFull, my_b01, s);
        const mahcu::u32 v23 = __shfl_sync(kFull, my_b01, 5 + s);
        const mahcu::u32 sh = static_cast<mahcu::u32>(s * 6);
        m01_0p |= (v01 & 63U) << sh;
        m01_1p |= ((v01 >> 8U) & 63U) << sh;
        m23_0p |= (v23 & 63U) << sh;
        m23_1p |= ((v23 >> 8U) & 63U) << sh;
    }

    // Phase 2: 20 lanes compute excl[0..3][0..4] in parallel (max 5 inner steps, zero arrays!).
    mahcu::u32 my_e01 = 0U;
    if (lane < 20) {
        const int suit = lane / 5;
        const int s = lane - suit * 5;
        mahcu::u32 a0p = 0U;
        mahcu::u32 a1p = 0U;
        mahcu::u32 b0p = 0U;
        mahcu::u32 b1p = 0U;
        if (suit == 0) {
            mortal_unpack_sh_row_packed6(w1, a0p, a1p);
            b0p = m23_0p;
            b1p = m23_1p;
        } else if (suit == 1) {
            mortal_unpack_sh_row_packed6(w0, a0p, a1p);
            b0p = m23_0p;
            b1p = m23_1p;
        } else if (suit == 2) {
            a0p = m01_0p;
            a1p = m01_1p;
            mortal_unpack_sh_row_packed6(w3, b0p, b1p);
        } else {
            a0p = m01_0p;
            a1p = m01_1p;
            mortal_unpack_sh_row_packed6(w2, b0p, b1p);
        }
        my_e01 = mortal_merge_sh_dp_slot_packed6(a0p, a1p, b0p, b1p, s);
    }
    const int base_l = (lane < 4) ? (lane * 5) : 0;
    mahcu::u32 e0p = 0U;
    mahcu::u32 e1p = 0U;
#pragma unroll
    for (int s = 0; s < 5; ++s) {
        const mahcu::u32 ve = __shfl_sync(kFull, my_e01, base_l + s);
        const mahcu::u32 sh = static_cast<mahcu::u32>(s * 6);
        e0p |= (ve & 63U) << sh;
        e1p |= ((ve >> 8U) & 63U) << sh;
    }
    if (lane < 4) {
        sb.excl0_p[lane] = e0p;
        sb.excl1_p[lane] = e1p;
    }

    if (len_div3 == 4 && lane == 0) {
        constexpr mahcu::u32 kSuitLsb = 0x01249249U;
        constexpr mahcu::u32 kHonorLsb = 0x00049249U;
        constexpr mahcu::u32 kTermLsb = 0x01000001U;
        const mahcu::u32 pm = ((hm >> 1U) | (hm >> 2U)) & kSuitLsb;
        const mahcu::u32 pp = ((hp >> 1U) | (hp >> 2U)) & kSuitLsb;
        const mahcu::u32 ps = ((hs >> 1U) | (hs >> 2U)) & kSuitLsb;
        const mahcu::u32 pz = ((hz >> 1U) | (hz >> 2U)) & kHonorLsb;
        const mahcu::u32 km = (hm | (hm >> 1U) | (hm >> 2U)) & kSuitLsb;
        const mahcu::u32 kp = (hp | (hp >> 1U) | (hp >> 2U)) & kSuitLsb;
        const mahcu::u32 ks = (hs | (hs >> 1U) | (hs >> 2U)) & kSuitLsb;
        const mahcu::u32 kz = (hz | (hz >> 1U) | (hz >> 2U)) & kHonorLsb;
        const int pz_c = __popc(pz);
        const int kz_c = __popc(kz);
        sb.base_pairs = static_cast<mahcu::u8>(__popc(pm | (pp << 1U) | (ps << 2U)) + pz_c);
        sb.base_kinds = static_cast<mahcu::u8>(__popc(km | (kp << 1U) | (ks << 2U)) + kz_c);
        sb.base_opairs = static_cast<mahcu::u8>(
            __popc((pm & kTermLsb) | ((pp & kTermLsb) << 1U) | ((ps & kTermLsb) << 2U)) + pz_c
        );
        sb.base_okinds = static_cast<mahcu::u8>(
            __popc((km & kTermLsb) | ((kp & kTermLsb) << 1U) | ((ks & kTermLsb) << 2U)) + kz_c
        );
    }
    __syncwarp();
}

__device__ __forceinline__ int mortal_shanten_inc_1tile_hopper(
    const mahcu::Tables& tables,
    const MortalShantenBaseHopper& sb,
    int f,
    int old_c,
    int delta,
    int len_div3
) noexcept {
    const int s = (f < 27) ? (f / 9) : 3;
    const int new_code = sb.code[s] + delta * mahcu::v71_detail::shanten_group_delta(f);
    const mahcu::u32 wn = mahcu::swar::table_ldg(tables.shanten + new_code);
    mahcu::u32 n0p = 0U;
    mahcu::u32 n1p = 0U;
    mortal_unpack_sh_row_packed6(wn, n0p, n1p);
    const mahcu::u32 e0p = sb.excl0_p[s];
    const mahcu::u32 e1p = sb.excl1_p[s];
    int std_raw = 9;
    switch (len_div3) {
        case 0:
            std_raw = mortal_combine_sh_dp_packed6<0>(n0p, n1p, e0p, e1p);
            break;
        case 1:
            std_raw = mortal_combine_sh_dp_packed6<1>(n0p, n1p, e0p, e1p);
            break;
        case 2:
            std_raw = mortal_combine_sh_dp_packed6<2>(n0p, n1p, e0p, e1p);
            break;
        case 3:
            std_raw = mortal_combine_sh_dp_packed6<3>(n0p, n1p, e0p, e1p);
            break;
        default:
            std_raw = mortal_combine_sh_dp_packed6<4>(n0p, n1p, e0p, e1p);
            break;
    }
    int best = std_raw - 1;
    if (len_div3 == 4) {
        const int new_c = old_c + delta;
        const int d_p = ((new_c >= 2) ? 1 : 0) - ((old_c >= 2) ? 1 : 0);
        const int d_k = ((new_c > 0) ? 1 : 0) - ((old_c > 0) ? 1 : 0);
        const int pairs = static_cast<int>(sb.base_pairs) + d_p;
        const int kinds = static_cast<int>(sb.base_kinds) + d_k;
        const int mk = (kinds < 7) ? (7 - kinds) : 0;
        const int dp = 6 - pairs + mk;
        if (dp < best) {
            best = dp;
        }
        const bool is_o = mortal_is_orphan_face(f);
        const int opairs = static_cast<int>(sb.base_opairs) + (is_o ? d_p : 0);
        const int okinds = static_cast<int>(sb.base_okinds) + (is_o ? d_k : 0);
        const int dor = 13 - okinds - ((opairs > 0) ? 1 : 0);
        if (dor < best) {
            best = dor;
        }
    }
    return best;
}

struct MortalPoint {
    int ron;
    int tsumo_oya;
    int tsumo_ko;
    int tsumo_total;
};

__device__ __forceinline__ int mortal_ceil100(int x) noexcept {
    return ((x + 99) / 100) * 100;
}

__device__ __forceinline__ MortalPoint mortal_point_from_base(bool is_oya, int base) noexcept {
    MortalPoint pt{};
    if (is_oya) {
        pt.ron = mortal_ceil100(base * 6);
        pt.tsumo_ko = mortal_ceil100(base * 2);
        pt.tsumo_oya = 0;
        pt.tsumo_total = pt.tsumo_ko * 3;
    } else {
        pt.ron = mortal_ceil100(base * 4);
        pt.tsumo_oya = mortal_ceil100(base * 2);
        pt.tsumo_ko = mortal_ceil100(base);
        pt.tsumo_total = pt.tsumo_oya + pt.tsumo_ko * 2;
    }
    return pt;
}

__device__ __forceinline__ MortalPoint mortal_point_calc(bool is_oya, int fu, int han) noexcept {
    int base = 0;
    if (han >= 13)
        base = 8000;
    else if (han >= 11)
        base = 6000;
    else if (han >= 8)
        base = 4000;
    else if (han >= 6)
        base = 3000;
    else if (han >= 5)
        base = 2000;
    else {
        const int raw = fu << (han + 2);
        base = (raw > 2000) ? 2000 : raw;
    }
    return mortal_point_from_base(is_oya, base);
}

// Forward declarations for mortal_v4_net.cu
struct MortalNetWeights;
struct MortalNetWorkspace;

MortalNetWeights* create_mortal_weights(const std::string& path, bool need_bf16);
void destroy_mortal_weights(MortalNetWeights* w);
MortalNetWorkspace* create_mortal_workspace(int max_batch, MortalPrecision prec);
void destroy_mortal_workspace(MortalNetWorkspace* ws);
void run_mortal_net_forward(
    const MortalNetWeights& w,
    MortalNetWorkspace& ws,
    const float* d_obs_nchw,
    const std::uint8_t* d_mask46,
    int B,
    float* d_q46_out,
    std::int32_t* d_act_out,
    cudaStream_t stream
);

// Forward declarations for mortal_v4_obs.cu (all launch_* take <= 4 args via structs!)
struct MortalEncodeBaseArgs {
    mahcu::fast::DeviceBatch batch;
    mahcu::Tables tables;
    const int* active_lanes;
    int active_count;
    bool at_kan_select;
    bool enable_quick_eval;
    float* obs_nchw;
    std::uint8_t* mask46;
    MortalExtractedState* ext;
};

struct MortalPostPass1Args {
    const MortalExtractedState* ext;
    const int* active_lanes;
    int active_count;
    const float* q46;
    const std::int32_t* act46;
    mahcu::Tables tables;
    bool enable_agari_guard;
    std::int32_t* mahcu_actions_out;
    mahcu::u8* pass2_slot_flags;
    int* pass2_slots;
    mahcu::u8* pass2_kind;  // 1=riichi step2, 2=kan_select step2
    mahcu::u32* pass2_count;
};

struct MortalPrepPass2Args {
    const MortalExtractedState* ext;
    const int* pass2_slots;
    const mahcu::u8* pass2_kind;
    int pass2_count;
    const float* obs_src;
    float* obs_p2;
    std::uint8_t* mask_p2;
};

struct MortalFinishPass2Args {
    const MortalExtractedState* ext;
    const int* active_lanes;
    const int* pass2_slots;
    const mahcu::u8* pass2_kind;
    const std::int32_t* act_p2;
    int pass2_count;
    std::int32_t* mahcu_actions_out;
};

void launch_mortal_compact_active(
    const mahcu::fast::DeviceBatch& batch,
    const std::uint8_t* d_lane_mask,
    int* d_active_lanes,
    mahcu::u32* d_active_count,
    cudaStream_t stream
);
void launch_mortal_encode_base(const MortalEncodeBaseArgs& a, cudaStream_t stream);
void launch_mortal_post_pass1(const MortalPostPass1Args& a, cudaStream_t stream);
void launch_mortal_prep_pass2(const MortalPrepPass2Args& a, cudaStream_t stream);
void launch_mortal_finish_pass2(const MortalFinishPass2Args& a, cudaStream_t stream);

// Forward declarations for mortal_v4_sp.cu
struct MortalSpWorkspace;
MortalSpWorkspace* create_mortal_sp_workspace(int max_batch);
void destroy_mortal_sp_workspace(MortalSpWorkspace* ws);
void launch_mortal_sp_tables(
    const MortalExtractedState* d_ext,
    const mahcu::Tables& tables,
    int active_count,
    MortalSpWorkspace& sp_ws,
    float* d_obs_nchw,
    cudaStream_t stream
);

}  // namespace hydra3::ext::mortal_detail
