#pragma once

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

}  // namespace
}  // namespace hydra3::ext::mortal_detail
