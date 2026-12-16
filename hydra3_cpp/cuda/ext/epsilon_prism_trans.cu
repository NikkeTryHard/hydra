// Clean-room 100% GPU Epsilon-Prism v760 candidate transition generator:
// exact Turn/Response legal action enumeration from mahcu masks, Twins dedup,
// PostCallDiscards kuikae expansion, SWAR ShapeAnalysis + FP64 hitWithin(1..3),
// WaitProjection, WinFacts + Pao, TRANSITION_CODE[39], and FP64 RulePrior (STACK: 0).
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

__device__ __forceinline__ void eps_eval_win_facts(
    const EpsParsedState& ps,
    const Tables& tables,
    const i8* dora_i8,
    i8* h37_buf,
    u16* melds_buf,
    bool is_tsumo,
    float win_exact[10],
    i32 win_cat[4]
) noexcept {
    for (int i = 0; i < 10; ++i)
        win_exact[i] = 0.0F;
    for (int i = 0; i < 4; ++i)
        win_cat[i] = 0;
    const int tile = static_cast<int>(ps.last_ev_tile);
    if (tile < 0 || tile >= 34)
        return;

    u32 hm = 0U, hp = 0U, hs = 0U, hz = 0U;
    for (int f = 0; f < 34; ++f) {
        if (ps.hand[f] > 0U) {
            mortal_detail::mortal_swar_add(hm, hp, hs, hz, f, static_cast<int>(ps.hand[f]));
        }
    }
    u8 hred = ps.hand_aka_mask;
    const int win_t37 = (ps.last_ev_aka != 0U && is_five_type(tile)) ? to_red(tile) : tile;
    if (is_tsumo) {
        // Subtract drawn tile so mahcu::yaku_evaluate adds it back as winning tile!
        mortal_detail::mortal_swar_add(hm, hp, hs, hz, tile, -1);
        if (ps.last_ev_aka != 0U) {
            const int s5 = suit_of_five(tile);
            if (s5 >= 0)
                hred &= static_cast<u8>(~(1U << static_cast<u32>(s5)));
        }
    }
    swar_to_h37_with_red(hm, hp, hs, hz, hred, h37_buf);

    bool closed = true;
    int n_m = static_cast<int>(ps.meld_cnt);
    for (int i = 0; i < 4; ++i) {
        if (i < n_m) {
            melds_buf[i] = eps_meld_to_mahcu(
                ps.meld_kind[i],
                ps.meld_base[i],
                ps.meld_called[i],
                ps.meld_src[i],
                ps.meld_aka_src[i]
            );
            if (ps.meld_kind[i] != 3U)
                closed = false;
        } else {
            melds_buf[i] = kEmptyMeld;
        }
    }

    const int seat_wind = (4 - static_cast<int>(ps.rel_dealer)) & 3;
    const int prev_wind = static_cast<int>(ps.round_wind);
    const int src_code = (ps.last_ev_kind == 3U && ps.last_kan_kind == 2U)
        ? 2
        : ((ps.last_ev_rinshan != 0U) ? 1 : ((ps.remaining_wall == 0U) ? 3 : 0));
    const bool first_draw = (ps.self_discards == 0U && ps.call_made == 0U);

    const YakuValue yv = yaku_evaluate(
        tables,
        h37_buf,
        melds_buf,
        n_m,
        win_t37,
        ps.self_riichi != 0U,
        !is_tsumo,
        prev_wind,
        seat_wind,
        dora_i8,
        true,
        nullptr,
        false
    );

    int yakuman = (yv.has_yaku && yv.fu == 0) ? yv.fan : 0;
    if (is_tsumo && first_draw && src_code != 1)
        ++yakuman;

    int han = 0, fu = 0, base = 0;
    if (yakuman > 0) {
        base = 8000 * yakuman;
    } else {
        int extra_ctx = 0;
        if (closed) {
            if (ps.self_riichi == 2U)
                extra_ctx += 1;  // +1 on top of riichi already added by yaku_evaluate
            if (ps.self_riichi != 0U && ps.self_ippatsu != 0U)
                extra_ctx += 1;
        }
        if (is_tsumo && src_code == 1)
            extra_ctx += 1;
        if (!is_tsumo && src_code == 2)
            extra_ctx += 1;
        if (src_code == 3)
            extra_ctx += 1;
        if (yv.has_yaku || extra_ctx > 0) {
            han = yv.fan + extra_ctx;
            fu = yv.fu;
            base = eps_normal_base(han, fu);
        }
    }

    // Check Pao (only when yakuman > 0)
    int pao = -1;
    if (yakuman > 0) {
        u32 full_d0 = ps.hand[31] + ((!is_tsumo && tile == 31) ? 1U : 0U);
        u32 full_d1 = ps.hand[32] + ((!is_tsumo && tile == 32) ? 1U : 0U);
        u32 full_d2 = ps.hand[33] + ((!is_tsumo && tile == 33) ? 1U : 0U);
        u32 full_w0 = ps.hand[27] + ((!is_tsumo && tile == 27) ? 1U : 0U);
        u32 full_w1 = ps.hand[28] + ((!is_tsumo && tile == 28) ? 1U : 0U);
        u32 full_w2 = ps.hand[29] + ((!is_tsumo && tile == 29) ? 1U : 0U);
        u32 full_w3 = ps.hand[30] + ((!is_tsumo && tile == 30) ? 1U : 0U);
        int d_cnt = 0, d_src = -1;
        int w_cnt = 0, w_src = -1;
        for (int i = 0; i < n_m; ++i) {
            const int b = static_cast<int>(ps.meld_base[i]);
            const u32 add = (ps.meld_kind[i] == 1U) ? 3U : 4U;
            if (b == 31)
                full_d0 += add;
            else if (b == 32)
                full_d1 += add;
            else if (b == 33)
                full_d2 += add;
            else if (b == 27)
                full_w0 += add;
            else if (b == 28)
                full_w1 += add;
            else if (b == 29)
                full_w2 += add;
            else if (b == 30)
                full_w3 += add;
            if (b >= 31) {
                ++d_cnt;
                if (d_cnt == 3 && ps.meld_kind[i] != 3U)
                    d_src = static_cast<int>(ps.meld_src[i]);
            } else if (b >= 27) {
                ++w_cnt;
                if (w_cnt == 4 && ps.meld_kind[i] != 3U)
                    w_src = static_cast<int>(ps.meld_src[i]);
            }
        }
        if (full_d0 >= 3U && full_d1 >= 3U && full_d2 >= 3U && d_src >= 0) {
            pao = d_src;
        } else if (full_w0 >= 3U && full_w1 >= 3U && full_w2 >= 3U && full_w3 >= 3U && w_src >= 0) {
            pao = w_src;
        }
    }

    const bool dwin = (ps.rel_dealer == 0U);
    const int from_seat = is_tsumo ? 0 : static_cast<int>(ps.last_ev_seat);
    const int ron_base = eps_ceil100(base * (dwin ? 6 : 4));
    int pay0 = 0, pay1 = 0, pay2 = 0, pay3 = 0;
    if (is_tsumo) {
        const int p1 = eps_ceil100(base * ((dwin || ps.rel_dealer == 1U) ? 2 : 1)) +
            100 * static_cast<int>(ps.honba);
        const int p2 = eps_ceil100(base * ((dwin || ps.rel_dealer == 2U) ? 2 : 1)) +
            100 * static_cast<int>(ps.honba);
        const int p3 = eps_ceil100(base * ((dwin || ps.rel_dealer == 3U) ? 2 : 1)) +
            100 * static_cast<int>(ps.honba);
        const int gain = p1 + p2 + p3;
        if (pao >= 0) {
            pay0 = gain;
            if (pao == 1)
                pay1 = -gain;
            else if (pao == 2)
                pay2 = -gain;
            else if (pao == 3)
                pay3 = -gain;
        } else {
            pay0 = gain;
            pay1 = -p1;
            pay2 = -p2;
            pay3 = -p3;
        }
    } else {
        const int gain = ron_base + 300 * static_cast<int>(ps.honba);
        pay0 = gain;
        if (pao >= 0 && pao != from_seat) {
            const int pao_pay = ron_base / 2 + 300 * static_cast<int>(ps.honba);
            const int f_pay = ron_base / 2;
            if (pao == 1)
                pay1 -= pao_pay;
            else if (pao == 2)
                pay2 -= pao_pay;
            else if (pao == 3)
                pay3 -= pao_pay;
            if (from_seat == 1)
                pay1 -= f_pay;
            else if (from_seat == 2)
                pay2 -= f_pay;
            else if (from_seat == 3)
                pay3 -= f_pay;
        } else {
            const int payer = (pao >= 0) ? pao : from_seat;
            if (payer == 1)
                pay1 = -gain;
            else if (payer == 2)
                pay2 = -gain;
            else if (payer == 3)
                pay3 = -gain;
        }
    }

    const int a0 = ps.scores[0] + pay0;
    const int a1 = ps.scores[1] + pay1;
    const int a2 = ps.scores[2] + pay2;
    const int a3 = ps.scores[3] + pay3;
    const bool ends = eps_hanchan_finished(
        a0,
        a1,
        a2,
        a3,
        ps.abs_seat[0],
        ps.abs_seat[1],
        ps.abs_seat[2],
        ps.abs_seat[3],
        ps.kyoku,
        ps.rel_dealer
    );
    const int f0 = a0 + 1000 * static_cast<int>(ps.kyotaku);
    const int rk =
        eps_rank0(f0, a1, a2, a3, ps.abs_seat[0], ps.abs_seat[1], ps.abs_seat[2], ps.abs_seat[3]);
    const float util =
        (rk == 0) ? (2.0F / 3.0F) : ((rk == 1) ? (1.0F / 3.0F) : ((rk == 2) ? 0.0F : -1.0F));
    win_exact[0] = ends ? 1.0F : 0.0F;
    win_exact[1] = ends ? util : 0.0F;
    win_exact[2] = (rk == 0) ? 1.0F : 0.0F;
    win_exact[3] = (rk == 1) ? 1.0F : 0.0F;
    win_exact[4] = (rk == 2) ? 1.0F : 0.0F;
    win_exact[5] = (rk == 3) ? 1.0F : 0.0F;
    win_exact[6] = static_cast<float>(f0 - ps.scores[0]) / 10000.0F;
    win_exact[7] = (dwin && !ends) ? 1.0F : 0.0F;
    win_exact[8] = (pao >= 0) ? 1.0F : 0.0F;
    win_exact[9] = (ps.self_riichi != 0U) ? 1.0F : 0.0F;

    const int fu_code =
        (fu == 0) ? 0 : ((fu > 110) ? 11 : ((fu == 20) ? 1 : ((fu == 25) ? 2 : (fu / 10))));
    win_cat[0] = (han > 13) ? 13 : han;
    win_cat[1] = fu_code;
    win_cat[2] = clamp_int(yakuman, 0, 12);
    win_cat[3] = (ps.self_riichi != 0U) ? clamp_int(static_cast<int>(ps.n_ind), 0, 5) : 0;
}

__device__ __forceinline__ void eps_accum_wait_outcome(
    const EpsParsedState& ps,
    int base,
    bool is_tsumo,
    bool declares,
    int weight,
    double& w_sum,
    double& ends_sum,
    double& util_sum,
    double& pts_sum
) noexcept {
    if (weight <= 0 || base <= 0)
        return;
    const bool dwin = (ps.rel_dealer == 0U);
    const int decl_stick = declares ? 1000 : 0;
    const int kyo_add = 1000 * (static_cast<int>(ps.kyotaku) + (declares ? 1 : 0));
    if (is_tsumo) {
        const int p1 = eps_ceil100(base * ((dwin || ps.rel_dealer == 1U) ? 2 : 1)) +
            100 * static_cast<int>(ps.honba);
        const int p2 = eps_ceil100(base * ((dwin || ps.rel_dealer == 2U) ? 2 : 1)) +
            100 * static_cast<int>(ps.honba);
        const int p3 = eps_ceil100(base * ((dwin || ps.rel_dealer == 3U) ? 2 : 1)) +
            100 * static_cast<int>(ps.honba);
        const int b0 = ps.scores[0] + p1 + p2 + p3 - decl_stick;
        const int b1 = ps.scores[1] - p1;
        const int b2 = ps.scores[2] - p2;
        const int b3 = ps.scores[3] - p3;
        const bool ends = eps_hanchan_finished(
            b0,
            b1,
            b2,
            b3,
            ps.abs_seat[0],
            ps.abs_seat[1],
            ps.abs_seat[2],
            ps.abs_seat[3],
            ps.kyoku,
            ps.rel_dealer
        );
        const int a0 = b0 + kyo_add;
        const int rk = eps_rank0(
            a0,
            b1,
            b2,
            b3,
            ps.abs_seat[0],
            ps.abs_seat[1],
            ps.abs_seat[2],
            ps.abs_seat[3]
        );
        const int u_num = (rk == 0) ? 2 : ((rk == 1) ? 1 : ((rk == 2) ? 0 : -3));
        const double wd = static_cast<double>(weight);
        w_sum += wd;
        if (ends) {
            ends_sum += wd;
            util_sum += wd * static_cast<double>(u_num);
        }
        pts_sum += wd * static_cast<double>(a0 - ps.scores[0]);
    } else {
        const int paid = eps_ceil100(base * (dwin ? 6 : 4)) + 300 * static_cast<int>(ps.honba);
        const int b0 = ps.scores[0] + paid - decl_stick;
        const int a0 = b0 + kyo_add;
        const double wd = static_cast<double>(weight);
#pragma unroll
        for (int loser = 1; loser <= 3; ++loser) {
            const int b1 = ps.scores[1] - ((loser == 1) ? paid : 0);
            const int b2 = ps.scores[2] - ((loser == 2) ? paid : 0);
            const int b3 = ps.scores[3] - ((loser == 3) ? paid : 0);
            const bool ends = eps_hanchan_finished(
                b0,
                b1,
                b2,
                b3,
                ps.abs_seat[0],
                ps.abs_seat[1],
                ps.abs_seat[2],
                ps.abs_seat[3],
                ps.kyoku,
                ps.rel_dealer
            );
            const int rk = eps_rank0(
                a0,
                b1,
                b2,
                b3,
                ps.abs_seat[0],
                ps.abs_seat[1],
                ps.abs_seat[2],
                ps.abs_seat[3]
            );
            const int u_num = (rk == 0) ? 2 : ((rk == 1) ? 1 : ((rk == 2) ? 0 : -3));
            w_sum += wd;
            if (ends) {
                ends_sum += wd;
                util_sum += wd * static_cast<double>(u_num);
            }
            pts_sum += wd * static_cast<double>(a0 - ps.scores[0]);
        }
    }
}

__global__ void __launch_bounds__(64, 4) eps_build_candidates_kernel(EpsCandBuildArgs a) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= a.active_b)
        return;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ CandSmem sm;

    if (tid < 36) {
        sm.dora_i8[tid] =
            (tid < 34) ? static_cast<i8>(a.parsed[b].dora_mult[tid]) : static_cast<i8>(0);
    }
    __syncthreads();  // Ensure all warps finish writing sm.dora_i8 before tid 0 reads it in eps_eval_win_facts.
    if (tid == 0) {
        sm.ps = a.parsed[b];
        sm.n_act = 0;
        sm.n_trans = 0;
        sm.has_ron = 0U;
        sm.trivial = 0U;
        sm.trivial_act = kActionPass;

        const EpsParsedState& ps = sm.ps;
        const u32 m0 = ps.em0;
        const u32 m1 = ps.em1;
        const u32 m2 = ps.em2;

        // Fast trivial bypass: dummy or single non-riichi legal action!
        const int tot_bits = __popc(m0) + __popc(m1) + __popc(m2);
        if (mask_bit(m0, m1, m2, kActionDummy) ||
            (tot_bits <= 1 && !mask_bit(m0, m1, m2, kActionRiichi))) {
            int single_a = kActionDummy;
            if (!mask_bit(m0, m1, m2, kActionDummy)) {
                if (m0 != 0U)
                    single_a = __ffs(static_cast<int>(m0)) - 1;
                else if (m1 != 0U)
                    single_a = 32 + __ffs(static_cast<int>(m1)) - 1;
                else if (m2 != 0U)
                    single_a = 64 + __ffs(static_cast<int>(m2)) - 1;
            }
            sm.trivial = 1U;
            sm.trivial_act = static_cast<i16>(single_a);
            a.buf.is_trivial[b] = 1U;
            a.buf.trivial_mahcu_act[b] = single_a;
            a.buf.act_off[b] = 0;
            a.buf.act_cnt[b] = 0;
            a.buf.trans_off[b] = 0;
            a.buf.trans_cnt[b] = 0;
        } else {
            u32 hm0 = 0U, hp0 = 0U, hs0 = 0U, hz0 = 0U;
            for (int f = 0; f < 34; ++f) {
                if (ps.hand[f] > 0U) {
                    mortal_detail::mortal_swar_add(
                        hm0,
                        hp0,
                        hs0,
                        hz0,
                        f,
                        static_cast<int>(ps.hand[f])
                    );
                }
            }
            const int draw_t37 = static_cast<int>(ps.last_draw_t37);
            const int draw_f = (draw_t37 >= 0) ? to_tile_type(draw_t37) : -1;
            const bool draw_aka = (draw_t37 >= 34);

            if (ps.decision_kind == 0U) {
                // TURN: Exact TurnActionGenerator.java order!
                if (mask_bit(m0, m1, m2, kActionTsumo)) {
                    add_legal(sm, 7U, -1, 0U, -1, kActionTsumo);
                }
                if (ps.self_riichi != 0U) {
                    for (int f = 0; f < 34; ++f) {
                        if (mask_bit(m0, m1, m2, kTileTypesWithRed + f)) {
                            add_legal(sm, 4U, f, 0U, f, kTileTypesWithRed + f);
                        }
                    }
                    if (mask_bit(m0, m1, m2, kActionTsumogiri) && draw_f >= 0) {
                        add_legal(sm, 0U, draw_f, draw_aka ? 4U : 3U, draw_f, kActionTsumogiri);
                    }
                } else {
                    // Ankan (0..33 ascending), then Kakan (meld order)
                    for (int f = 0; f < 34; ++f) {
                        if (mask_bit(m0, m1, m2, kTileTypesWithRed + f) && ps.hand[f] == 4U) {
                            add_legal(sm, 4U, f, 0U, f, kTileTypesWithRed + f);
                        }
                    }
                    for (int mi = 0; mi < static_cast<int>(ps.meld_cnt); ++mi) {
                        if (ps.meld_kind[mi] == 1U) {
                            const int f = static_cast<int>(ps.meld_base[mi]);
                            if (mask_bit(m0, m1, m2, kTileTypesWithRed + f)) {
                                add_legal(sm, 5U, f, 0U, f, kTileTypesWithRed + f);
                            }
                        }
                    }
                    // RIICHI_DAHAI (when kActionRiichi legal: tiles whose removal leaves shanten==0)
                    if (mask_bit(m0, m1, m2, kActionRiichi)) {
                        for (int f = 0; f < 34; ++f) {
                            if (ps.hand[f] == 0U)
                                continue;
                            u32 tm = hm0, tp = hp0, ts = hs0, tz = hz0;
                            mortal_detail::mortal_swar_add(tm, tp, ts, tz, f, -1);
                            const int sh = mortal_detail::mortal_shanten_swar(
                                a.tables,
                                tm,
                                tp,
                                ts,
                                tz,
                                4 - static_cast<int>(ps.meld_cnt)
                            );
                            if (sh != 0)
                                continue;
                            const int s5 = suit_of_five(f);
                            const bool is_draw = (f == draw_f);
                            const bool has_aka =
                                (s5 >= 0 &&
                                 ((ps.hand_aka_mask >> static_cast<u32>(s5)) & 1U) != 0U);
                            const bool ted_aka = has_aka && (!is_draw || !draw_aka);
                            const int non_aka_cnt =
                                static_cast<int>(ps.hand[f]) - (has_aka ? 1 : 0);
                            const bool ted_non =
                                (non_aka_cnt > 0) && (!is_draw || draw_aka || non_aka_cnt >= 2);
                            if (ted_aka) {
                                add_legal(sm, 6U, f, 2U, f, kActionRiichiDiscardFirst + 34 + s5);
                            }
                            if (ted_non) {
                                add_legal(sm, 6U, f, 1U, f, kActionRiichiDiscardFirst + f);
                            }
                            if (is_draw && mask_bit(m0, m1, m2, kActionTsumogiri)) {
                                add_legal(sm, 6U, f, draw_aka ? 4U : 3U, f, kActionRiichiTsumogiri);
                            }
                        }
                    }
                    // DAHAI (0..33 ascending: tedashi aka -> tedashi non-aka -> tsumogiri)
                    for (int f = 0; f < 34; ++f) {
                        if (ps.hand[f] == 0U)
                            continue;
                        const int s5 = suit_of_five(f);
                        if (s5 >= 0 && mask_bit(m0, m1, m2, 34 + s5)) {
                            add_legal(sm, 0U, f, 2U, f, 34 + s5);
                        }
                        if (mask_bit(m0, m1, m2, f)) {
                            add_legal(sm, 0U, f, 1U, f, f);
                        }
                        if (f == draw_f && mask_bit(m0, m1, m2, kActionTsumogiri)) {
                            add_legal(sm, 0U, f, draw_aka ? 4U : 3U, f, kActionTsumogiri);
                        }
                    }
                    if (mask_bit(m0, m1, m2, kActionKyuushu)) {
                        add_legal(sm, 10U, -1, 0U, -1, kActionKyuushu);
                    }
                }
            } else if (ps.decision_kind == 3U) {
                // POST_CALL_DAHAI: 0..33 ascending (aka -> non-aka)
                for (int f = 0; f < 34; ++f) {
                    const int s5 = suit_of_five(f);
                    if (s5 >= 0 && mask_bit(m0, m1, m2, 34 + s5)) {
                        add_legal(sm, 0U, f, 2U, f, 34 + s5);
                    }
                    if (mask_bit(m0, m1, m2, f)) {
                        add_legal(sm, 0U, f, 1U, f, f);
                    }
                }
            } else {
                // RESPONSE / CHANKAN: Exact ResponseActionGenerator.java order!
                const int tgt = static_cast<int>(ps.last_ev_tile);
                if (mask_bit(m0, m1, m2, kActionRon)) {
                    add_legal(sm, 8U, -1, 0U, -1, kActionRon);
                    sm.has_ron = 1U;
                }
                if (mask_bit(m0, m1, m2, kActionPonRed)) {
                    add_legal(sm, 2U, tgt, 2U, tgt, kActionPonRed);
                }
                if (mask_bit(m0, m1, m2, kActionPon)) {
                    add_legal(sm, 2U, tgt, 1U, tgt, kActionPon);
                }
                if (mask_bit(m0, m1, m2, kActionOpenKan)) {
                    add_legal(sm, 3U, tgt, 0U, tgt, kActionOpenKan);
                }
                // CHI: base ascending -> ChiR (tgt-2), ChiM (tgt-1), ChiL (tgt); Red before Non-Red
                if (mask_bit(m0, m1, m2, kActionChiRRed)) {
                    add_legal(sm, 1U, tgt - 2, 2U, tgt - 2, kActionChiRRed);
                }
                if (mask_bit(m0, m1, m2, kActionChiR)) {
                    add_legal(sm, 1U, tgt - 2, 1U, tgt - 2, kActionChiR);
                }
                if (mask_bit(m0, m1, m2, kActionChiMRed)) {
                    add_legal(sm, 1U, tgt - 1, 2U, tgt - 1, kActionChiMRed);
                }
                if (mask_bit(m0, m1, m2, kActionChiM)) {
                    add_legal(sm, 1U, tgt - 1, 1U, tgt - 1, kActionChiM);
                }
                if (mask_bit(m0, m1, m2, kActionChiLRed)) {
                    add_legal(sm, 1U, tgt, 2U, tgt, kActionChiLRed);
                }
                if (mask_bit(m0, m1, m2, kActionChiL)) {
                    add_legal(sm, 1U, tgt, 1U, tgt, kActionChiL);
                }
                if (mask_bit(m0, m1, m2, kActionPass)) {
                    add_legal(sm, 9U, -1, 0U, -1, kActionPass);
                }
            }

            if (sm.n_act <= 1) {
                const int sa =
                    (sm.n_act == 1) ? static_cast<int>(sm.legal[0].mahcu_id) : kActionPass;
                sm.trivial = 1U;
                sm.trivial_act = static_cast<i16>(sa);
                a.buf.is_trivial[b] = 1U;
                a.buf.trivial_mahcu_act[b] = sa;
                a.buf.act_off[b] = 0;
                a.buf.act_cnt[b] = 0;
                a.buf.trans_off[b] = 0;
                a.buf.trans_cnt[b] = 0;
            } else {
                // Twins representative & base_act linking
                int pass_idx = -1;
                for (int i = 0; i < sm.n_act; ++i) {
                    if (sm.legal[i].kind == 9U)
                        pass_idx = i;
                }
                const bool is_resp = (ps.decision_kind == 1U || ps.decision_kind == 2U);
                for (int i = 0; i < sm.n_act; ++i) {
                    LegalAct& li = sm.legal[i];
                    const bool disc_i = (li.kind == 0U || li.kind == 6U);
                    const bool red_i = (li.sel == 2U || li.sel == 4U);
                    li.rep = static_cast<u8>(i);
                    if (disc_i) {
                        for (int j = 0; j < i; ++j) {
                            const LegalAct& lj = sm.legal[j];
                            const bool red_j = (lj.sel == 2U || lj.sel == 4U);
                            if (lj.kind == li.kind && lj.tile == li.tile && red_j == red_i) {
                                li.rep = static_cast<u8>(j);
                                break;
                            }
                        }
                    }
                    if (li.kind == 6U) {
                        for (int j = 0; j < sm.n_act; ++j) {
                            if (sm.legal[j].kind == 0U && sm.legal[j].tile == li.tile &&
                                sm.legal[j].sel == li.sel) {
                                li.base_act = static_cast<i8>(j);
                                break;
                            }
                        }
                    } else if (is_resp && li.kind != 9U) {
                        li.base_act = static_cast<i8>(pass_idx);
                    }
                }

                // Expand transitions (representative actions; CHI/PON expand PostCallDiscards!)
                for (int i = 0; i < sm.n_act; ++i) {
                    LegalAct& li = sm.legal[i];
                    if (static_cast<int>(li.rep) != i) {
                        li.t_first = sm.legal[li.rep].t_first;
                        li.t_cnt = 0U;
                        continue;
                    }
                    li.t_first = static_cast<u8>(sm.n_trans);
                    if (li.kind == 1U || li.kind == 2U) {
                        const int called = static_cast<int>(ps.last_ev_tile);
                        const int base = static_cast<int>(li.base_tile);
                        const int suji = (li.kind == 1U)
                            ? ((called == base) ? (base + 3)
                                                : ((called == base + 2) ? (base - 1) : -1))
                            : -1;
                        const bool suji_ok = (suji >= 0 && suji < 27 && (suji / 9) == (base / 9));
                        // Compute post-call counts & red mask
                        for (int f = 0; f < 34; ++f)
                            sm.ch_tmp[f] = ps.hand[f];
                        u8 cred = ps.hand_aka_mask;
                        const bool uses_aka = (li.sel == 2U);
                        if (li.kind == 1U) {
                            for (int k = 0; k < 3; ++k) {
                                const int f = base + k;
                                if (f == called)
                                    continue;
                                const int s5 = suit_of_five(f);
                                if (s5 >= 0 && ((cred >> static_cast<u32>(s5)) & 1U) != 0U) {
                                    if (uses_aka || sm.ch_tmp[f] <= 1U) {
                                        cred &= static_cast<u8>(~(1U << static_cast<u32>(s5)));
                                    }
                                }
                                if (sm.ch_tmp[f] > 0U)
                                    --sm.ch_tmp[f];
                            }
                        } else {
                            const int s5 = suit_of_five(called);
                            if (s5 >= 0 && ((cred >> static_cast<u32>(s5)) & 1U) != 0U) {
                                if (uses_aka || static_cast<int>(sm.ch_tmp[called]) - 1 < 2) {
                                    cred &= static_cast<u8>(~(1U << static_cast<u32>(s5)));
                                }
                            }
                            sm.ch_tmp[called] = (sm.ch_tmp[called] >= 2U)
                                ? static_cast<u8>(sm.ch_tmp[called] - 2U)
                                : 0U;
                        }
                        int emitted = 0;
                        for (int f = 0; f < 34 && emitted < 11 && sm.n_trans < kMaxTransPerGame;
                             ++f) {
                            if (f == called || (suji_ok && f == suji))
                                continue;
                            if (sm.ch_tmp[f] == 0U)
                                continue;
                            const int s5 = suit_of_five(f);
                            const bool hr =
                                (s5 >= 0 && ((cred >> static_cast<u32>(s5)) & 1U) != 0U);
                            if (hr && emitted < 11 && sm.n_trans < kMaxTransPerGame) {
                                sm.tdesc[sm.n_trans++] =
                                    {static_cast<u8>(i), static_cast<i8>(f), 2U, 0U};
                                ++emitted;
                            }
                            if (static_cast<int>(sm.ch_tmp[f]) > (hr ? 1 : 0) && emitted < 11 &&
                                sm.n_trans < kMaxTransPerGame) {
                                sm.tdesc[sm.n_trans++] =
                                    {static_cast<u8>(i), static_cast<i8>(f), 1U, 0U};
                                ++emitted;
                            }
                        }
                        li.t_cnt = static_cast<u8>(emitted);
                    } else if (sm.n_trans < kMaxTransPerGame) {
                        sm.tdesc[sm.n_trans++] = {static_cast<u8>(i), -1, 0U, 0U};
                        li.t_cnt = 1U;
                    }
                }

                sm.aoff = static_cast<int>(atomicAdd(a.buf.total_act, static_cast<u32>(sm.n_act)));
                sm.toff =
                    static_cast<int>(atomicAdd(a.buf.total_trans, static_cast<u32>(sm.n_trans)));
                a.buf.is_trivial[b] = 0U;
                a.buf.act_off[b] = sm.aoff;
                a.buf.act_cnt[b] = sm.n_act;
                a.buf.trans_off[b] = sm.toff;
                a.buf.trans_cnt[b] = sm.n_trans;

                // Evaluate WinFacts once if TSUMO or RON is legal
                for (int i = 0; i < 10; ++i)
                    sm.win_exact[i] = 0.0F;
                for (int i = 0; i < 4; ++i)
                    sm.win_cat[i] = 0;
                for (int i = 0; i < sm.n_act; ++i) {
                    if (sm.legal[i].kind == 7U || sm.legal[i].kind == 8U) {
                        eps_eval_win_facts(
                            ps,
                            a.tables,
                            sm.dora_i8,
                            sm.th_h37[0],
                            sm.th_melds[0],
                            sm.legal[i].kind == 7U,
                            sm.win_exact,
                            sm.win_cat
                        );
                        break;
                    }
                }
            }
        }
    }
    __syncthreads();

    if (sm.trivial != 0U)
        return;

    // Phase 2: Parallel transition feature encoding across all threads!
    const EpsParsedState& ps = sm.ps;
    for (int ti = tid; ti < sm.n_trans; ti += 64) {
        const TransDesc td = sm.tdesc[ti];
        const LegalAct la = sm.legal[td.act_idx];
        const u8 kind = la.kind;
        const bool is_call = (kind == 1U || kind == 2U);
        const bool is_discard = (kind == 0U || kind == 6U);
        const bool terminal = (kind == 7U || kind == 8U || kind == 10U);
        const bool declares = (kind == 6U);
        const int discarded = is_discard ? static_cast<int>(la.tile)
                                         : (is_call ? static_cast<int>(td.call_disc_tile) : -1);
        const bool disc_red =
            is_discard ? (la.sel == 2U || la.sel == 4U) : (td.call_disc_sel == 2U);

        // Apply action + post-call discard in SWAR registers (ZERO local arrays!)
        u32 hm = 0U, hp = 0U, hs = 0U, hz = 0U;
        for (int f = 0; f < 34; ++f) {
            if (ps.hand[f] > 0U)
                mortal_detail::mortal_swar_add(hm, hp, hs, hz, f, static_cast<int>(ps.hand[f]));
        }
        u8 red_mask = ps.hand_aka_mask;
        const bool uses_aka = (la.sel == 2U || la.sel == 4U);
        const bool is_kan = (kind >= 3U && kind <= 5U);
        u8 consumed_red = 0U;
        auto sub_tile = [&](int f, int cnt) {
            if (f < 0 || f >= 34 || cnt <= 0)
                return;
            const int cur = mortal_detail::mortal_swar_cnt(hm, hp, hs, hz, f);
            const int s5 = suit_of_five(f);
            if (s5 >= 0 && ((red_mask >> static_cast<u32>(s5)) & 1U) != 0U) {
                if (uses_aka || cnt > (cur - 1) || is_kan) {
                    consumed_red |= static_cast<u8>(1U << static_cast<u32>(s5));
                    red_mask &= static_cast<u8>(~(1U << static_cast<u32>(s5)));
                }
            }
            mortal_detail::mortal_swar_add(hm, hp, hs, hz, f, -cnt);
        };
        if (kind == 1U) {
            const int base = static_cast<int>(la.base_tile);
            const int called = static_cast<int>(ps.last_ev_tile);
            for (int k = 0; k < 3; ++k) {
                if (base + k != called)
                    sub_tile(base + k, 1);
            }
        } else if (kind == 2U) {
            sub_tile(static_cast<int>(la.tile), 2);
        } else if (kind == 3U) {
            sub_tile(static_cast<int>(la.tile), 3);
        } else if (kind == 4U) {
            sub_tile(static_cast<int>(la.tile), 4);
        } else if (kind == 5U || is_discard) {
            sub_tile(static_cast<int>(la.tile), 1);
        }

        if (is_call && discarded >= 0) {
            const int cur = mortal_detail::mortal_swar_cnt(hm, hp, hs, hz, discarded);
            const int s5 = suit_of_five(discarded);
            if (s5 >= 0 && ((red_mask >> static_cast<u32>(s5)) & 1U) != 0U) {
                if (disc_red || cur == 1) {
                    red_mask &= static_cast<u8>(~(1U << static_cast<u32>(s5)));
                }
            }
            mortal_detail::mortal_swar_add(hm, hp, hs, hz, discarded, -1);
        }

        // Post-transition melds -> sm.th_melds[tid][0..3] + fixed SWAR (fm,fp,fs,fz) + owned_red + menzen
        int n_melds_after = static_cast<int>(ps.meld_cnt);
        u32 fm = 0U, fp = 0U, fs = 0U, fz = 0U;
        u8 owned_red = red_mask;
        bool menzen = true;
        int kk_slot = -1;
        if (kind == 5U) {
            for (int i = 0; i < n_melds_after; ++i) {
                if (ps.meld_kind[i] == 1U && ps.meld_base[i] == static_cast<u8>(la.tile)) {
                    kk_slot = i;
                    break;
                }
            }
        }
        const bool add_new_meld = (kind >= 1U && kind <= 4U) && (n_melds_after < 4);
        const int total_m = n_melds_after + (add_new_meld ? 1 : 0);
        for (int i = 0; i < 4; ++i) {
            if (i >= total_m) {
                sm.th_melds[tid][i] = kEmptyMeld;
                continue;
            }
            u8 mk = 0U, mb = 0U, mc = 0U, ma = 0U;
            i8 ms = -1;
            if (i < n_melds_after) {
                mk = ps.meld_kind[i];
                mb = ps.meld_base[i];
                mc = ps.meld_called[i];
                ms = ps.meld_src[i];
                ma = ps.meld_aka_src[i];
                if (i == kk_slot) {
                    mk = 4U;  // upgraded to KAKAN
                    if (consumed_red != 0U)
                        ma = 3U;
                }
            } else {
                mk = static_cast<u8>(kind - 1U);
                mb = static_cast<u8>((kind == 1U) ? la.base_tile : la.tile);
                mc = (kind == 4U) ? mb : static_cast<u8>(ps.last_ev_tile);
                ms = (kind == 4U) ? static_cast<i8>(-1) : ps.last_ev_seat;
                const bool call_r = (kind <= 3U) && (ps.last_ev_aka != 0U);
                ma = call_r ? 1U : ((consumed_red != 0U) ? 2U : 0U);
            }
            sm.th_melds[tid][i] = eps_meld_to_mahcu(mk, mb, mc, ms, ma);
            if (mk != 3U)
                menzen = false;
            if (ma > 0U && mb < 27U) {
                owned_red |= static_cast<u8>(1U << static_cast<u32>(mb / 9U));
            }
            if (mk == 0U) {
                mortal_detail::mortal_swar_add(fm, fp, fs, fz, mb, 1);
                mortal_detail::mortal_swar_add(fm, fp, fs, fz, mb + 1, 1);
                mortal_detail::mortal_swar_add(fm, fp, fs, fz, mb + 2, 1);
            } else {
                mortal_detail::mortal_swar_add(fm, fp, fs, fz, mb, (mk == 1U) ? 3 : 4);
            }
        }

        // Dora count & total_unseen
        int dora_cnt = __popc(static_cast<u32>(owned_red));
        int total_unseen = 0;
        for (int f = 0; f < 34; ++f) {
            const int cf = mortal_detail::mortal_swar_cnt(hm, hp, hs, hz, f) +
                mortal_detail::mortal_swar_cnt(fm, fp, fs, fz, f);
            dora_cnt += cf * static_cast<int>(ps.dora_mult[f]);
            total_unseen += static_cast<int>(ps.unseen[f]);
        }

        // ShapeAnalysis (STACK: 0)
        const int4 sh4 =
            mortal_detail::mortal_shanten_all4_swar(a.tables, hm, hp, hs, hz, 4 - total_m);
        const int min_sh = sh4.x;
        const int std_sh = sh4.y;
        const int chii_sh = sh4.z;
        const int koku_sh = sh4.w;

        u64 ukeire_mask = 0ULL;
        u64 waits_mask = 0ULL;
        int live_uk = 0;
        int live_waits = 0;
        if (!terminal) {
            for (int f = 0; f < 34; ++f) {
                const int cf = mortal_detail::mortal_swar_cnt(hm, hp, hs, hz, f) +
                    mortal_detail::mortal_swar_cnt(fm, fp, fs, fz, f);
                if (cf >= 4)
                    continue;
                u32 tm = hm, tp = hp, ts = hs, tz = hz;
                mortal_detail::mortal_swar_add(tm, tp, ts, tz, f, 1);
                const int nsh =
                    mortal_detail::mortal_shanten_swar(a.tables, tm, tp, ts, tz, 4 - total_m);
                if (nsh < min_sh) {
                    ukeire_mask |= (1ULL << static_cast<u32>(f));
                    live_uk += static_cast<int>(ps.unseen[f]);
                    if (min_sh == 0 && nsh == -1) {
                        waits_mask |= (1ULL << static_cast<u32>(f));
                        live_waits += static_cast<int>(ps.unseen[f]);
                    }
                }
            }
        }
        sm.sh_min[ti] = static_cast<i8>(clamp_int(min_sh, 0, 9));
        sm.live_uk[ti] = static_cast<u8>(clamp_int(live_uk, 0, 136));

        // Exact FP64 hitWithin(1, 2, 3)
        float hit1 = 0.0F, hit2 = 0.0F, hit3 = 0.0F;
        if (!terminal && live_uk > 0 && total_unseen > 0) {
            double miss = 1.0;
            bool sure = false;
            for (int stp = 0; stp < 3; ++stp) {
                float hv = 0.0F;
                if (sure) {
                    hv = 1.0F;
                } else if (stp >= total_unseen) {
                    hv = static_cast<float>(1.0 - miss);
                } else {
                    const int rem = total_unseen - live_uk - stp;
                    if (rem <= 0) {
                        sure = true;
                        hv = 1.0F;
                    } else {
                        miss *= static_cast<double>(rem) / static_cast<double>(total_unseen - stp);
                        hv = static_cast<float>(1.0 - miss);
                    }
                }
                if (stp == 0)
                    hit1 = hv;
                else if (stp == 1)
                    hit2 = hv;
                else
                    hit3 = hv;
            }
        }

        // Furiten
        const u64 riv_after =
            ps.own_river_mask | ((discarded >= 0) ? (1ULL << static_cast<u32>(discarded)) : 0ULL);
        const bool passed = (ps.temp_furiten != 0U) || (sm.has_ron != 0U && kind != 8U);
        int furiten = 0;
        if (!terminal) {
            if ((waits_mask & riv_after) != 0ULL) {
                furiten = 1;
            } else if (discarded >= 0) {
                furiten = (ps.self_riichi != 0U && ps.temp_furiten != 0U) ? 3 : 0;
            } else {
                furiten = passed ? ((ps.self_riichi != 0U) ? 3 : 2) : 0;
            }
        }
        const bool ron_blocked = (furiten == 1 || furiten == 3);
        const int trans_riichi = declares ? ((ps.self_discards == 0U && ps.call_made == 0U) ? 2 : 1)
                                          : static_cast<int>(ps.self_riichi);
        const int stance = (trans_riichi != 0) ? 1 : 0;

        // WaitProjection + wait_class + live_dama_plain_yaku (using 2x yaku_evaluate per wait tile!)
        double rw_s = 0.0, re_s = 0.0, ru_s = 0.0, rp_s = 0.0;
        double tw_s = 0.0, te_s = 0.0, tu_s = 0.0, tp_s = 0.0;
        double rw_d = 0.0, re_d = 0.0, ru_d = 0.0, rp_d = 0.0;
        double tw_d = 0.0, te_d = 0.0, tu_d = 0.0, tp_d = 0.0;
        int live_dama_ron = 0;
        int live_dama_tsumo = 0;
        u64 wcls_lo = 0ULL, wcls_hi = 0ULL;  // 3 bits per tile f=0..33!

        if (waits_mask != 0ULL) {
            swar_to_h37_with_red(hm, hp, hs, hz, red_mask, sm.th_h37[tid]);
            const int seat_wind = (4 - static_cast<int>(ps.rel_dealer)) & 3;
            const int prev_wind = static_cast<int>(ps.round_wind);
            u64 wm = waits_mask;
            while (wm != 0ULL) {
                const int f = __ffsll(static_cast<long long>(wm)) - 1;
                wm &= (wm - 1ULL);
                const int s5 = suit_of_five(f);
                const int aka_cp =
                    (s5 >= 0 && ((ps.unseen_aka_mask >> static_cast<u32>(s5)) & 1U) != 0U) ? 1 : 0;
                const int pln_cp = static_cast<int>(ps.unseen[f]) - aka_cp;

                const YakuValue y_ron = yaku_evaluate(
                    a.tables,
                    sm.th_h37[tid],
                    sm.th_melds[tid],
                    total_m,
                    f,
                    false,
                    true,
                    prev_wind,
                    seat_wind,
                    sm.dora_i8,
                    true,
                    nullptr,
                    false
                );
                const YakuValue y_tsu = yaku_evaluate(
                    a.tables,
                    sm.th_h37[tid],
                    sm.th_melds[tid],
                    total_m,
                    f,
                    false,
                    false,
                    prev_wind,
                    seat_wind,
                    sm.dora_i8,
                    true,
                    nullptr,
                    false
                );

                auto score_of =
                    [&](const YakuValue& yv, int st_riichi, int add_aka, int& out_han) -> int {
                    if (yv.has_yaku && yv.fu == 0) {
                        out_han = 0;
                        return 8000 * yv.fan;
                    }
                    const bool ok = yv.has_yaku || (st_riichi > 0 && menzen);
                    if (!ok) {
                        out_han = 0;
                        return 0;
                    }
                    const int h = yv.fan + (menzen ? st_riichi : 0) + add_aka;
                    out_han = h;
                    return eps_normal_base(h, yv.fu);
                };

                int h_d_ron = 0, h_d_tsu = 0, h_s_ron = 0, h_s_tsu = 0, h_tmp = 0;
                const int b_d_ron_p = score_of(y_ron, 0, 0, h_d_ron);
                const int b_d_tsu_p = score_of(y_tsu, 0, 0, h_d_tsu);
                if (b_d_ron_p > 0)
                    live_dama_ron += static_cast<int>(ps.unseen[f]);
                if (b_d_tsu_p > 0)
                    live_dama_tsumo += static_cast<int>(ps.unseen[f]);

                const int b_s_ron_p = (stance != 0) ? score_of(y_ron, trans_riichi, 0, h_s_ron)
                                                    : (h_s_ron = h_d_ron, b_d_ron_p);
                const int b_s_tsu_p = (stance != 0) ? score_of(y_tsu, trans_riichi, 0, h_s_tsu)
                                                    : (h_s_tsu = h_d_tsu, b_d_tsu_p);

                const int wc = (b_s_ron_p > 0)
                    ? ((h_s_ron == 0 || h_s_ron >= 6) ? 4 : ((h_s_ron >= 3) ? 3 : 2))
                    : ((b_s_tsu_p > 0) ? 1 : 0);
                if (f < 21)
                    wcls_lo |= (static_cast<u64>(wc) << static_cast<u32>(f * 3));
                else
                    wcls_hi |= (static_cast<u64>(wc) << static_cast<u32>((f - 21) * 3));

                if (pln_cp > 0) {
                    eps_accum_wait_outcome(
                        ps,
                        b_s_ron_p,
                        false,
                        declares,
                        pln_cp,
                        rw_s,
                        re_s,
                        ru_s,
                        rp_s
                    );
                    eps_accum_wait_outcome(
                        ps,
                        b_s_tsu_p,
                        true,
                        declares,
                        pln_cp,
                        tw_s,
                        te_s,
                        tu_s,
                        tp_s
                    );
                    if (declares) {
                        eps_accum_wait_outcome(
                            ps,
                            b_d_ron_p,
                            false,
                            false,
                            pln_cp,
                            rw_d,
                            re_d,
                            ru_d,
                            rp_d
                        );
                        eps_accum_wait_outcome(
                            ps,
                            b_d_tsu_p,
                            true,
                            false,
                            pln_cp,
                            tw_d,
                            te_d,
                            tu_d,
                            tp_d
                        );
                    }
                }
                if (aka_cp > 0) {
                    const int b_s_ron_a = score_of(y_ron, stance != 0 ? trans_riichi : 0, 1, h_tmp);
                    const int b_s_tsu_a = score_of(y_tsu, stance != 0 ? trans_riichi : 0, 1, h_tmp);
                    eps_accum_wait_outcome(
                        ps,
                        b_s_ron_a,
                        false,
                        declares,
                        aka_cp,
                        rw_s,
                        re_s,
                        ru_s,
                        rp_s
                    );
                    eps_accum_wait_outcome(
                        ps,
                        b_s_tsu_a,
                        true,
                        declares,
                        aka_cp,
                        tw_s,
                        te_s,
                        tu_s,
                        tp_s
                    );
                    if (declares) {
                        const int b_d_ron_a = score_of(y_ron, 0, 1, h_tmp);
                        const int b_d_tsu_a = score_of(y_tsu, 0, 1, h_tmp);
                        eps_accum_wait_outcome(
                            ps,
                            b_d_ron_a,
                            false,
                            false,
                            aka_cp,
                            rw_d,
                            re_d,
                            ru_d,
                            rp_d
                        );
                        eps_accum_wait_outcome(
                            ps,
                            b_d_tsu_a,
                            true,
                            false,
                            aka_cp,
                            tw_d,
                            te_d,
                            tu_d,
                            tp_d
                        );
                    }
                }
            }
        }

        // Write DISCARD_EXACT[8] and optional riichi_delta[act_idx][0..5]
        const int gt = sm.toff + ti;
        if (gt >= a.buf.max_trans_tot)
            continue;
        a.buf.trans_batch[gt] = b;

        float* de = a.buf.discard_exact + static_cast<Sz>(gt) * 8U;
        if (waits_mask == 0ULL) {
            for (int i = 0; i < 8; ++i)
                de[i] = 0.0F;
            if (declares) {
                for (int i = 0; i < 6; ++i)
                    sm.riichi_delta[td.act_idx][i] = 0.0F;
            }
        } else {
            const float r_ends =
                (!ron_blocked && rw_s > 0.0) ? static_cast<float>(re_s / rw_s) : 0.0F;
            const float r_util =
                (!ron_blocked && rw_s > 0.0) ? static_cast<float>((ru_s / rw_s) / 3.0) : 0.0F;
            const float r_pts =
                (!ron_blocked && rw_s > 0.0) ? static_cast<float>((rp_s / rw_s) / 10000.0) : 0.0F;
            const float t_ends = (tw_s > 0.0) ? static_cast<float>(te_s / tw_s) : 0.0F;
            const float t_util = (tw_s > 0.0) ? static_cast<float>((tu_s / tw_s) / 3.0) : 0.0F;
            const float t_pts = (tw_s > 0.0) ? static_cast<float>((tp_s / tw_s) / 10000.0) : 0.0F;
            de[0] = 1.0F;
            de[1] = static_cast<float>(live_waits) / 16.0F;
            de[2] = r_ends;
            de[3] = r_util;
            de[4] = r_pts;
            de[5] = t_ends;
            de[6] = t_util;
            de[7] = t_pts;

            if (declares) {
                const float dr_ends =
                    (!ron_blocked && rw_d > 0.0) ? static_cast<float>(re_d / rw_d) : 0.0F;
                const float dr_util =
                    (!ron_blocked && rw_d > 0.0) ? static_cast<float>((ru_d / rw_d) / 3.0) : 0.0F;
                const float dr_pts = (!ron_blocked && rw_d > 0.0)
                    ? static_cast<float>((rp_d / rw_d) / 10000.0)
                    : 0.0F;
                const float dt_ends = (tw_d > 0.0) ? static_cast<float>(te_d / tw_d) : 0.0F;
                const float dt_util = (tw_d > 0.0) ? static_cast<float>((tu_d / tw_d) / 3.0) : 0.0F;
                const float dt_pts =
                    (tw_d > 0.0) ? static_cast<float>((tp_d / tw_d) / 10000.0) : 0.0F;
                sm.riichi_delta[td.act_idx][0] = r_ends - dr_ends;
                sm.riichi_delta[td.act_idx][1] = r_util - dr_util;
                sm.riichi_delta[td.act_idx][2] = r_pts - dr_pts;
                sm.riichi_delta[td.act_idx][3] = t_ends - dt_ends;
                sm.riichi_delta[td.act_idx][4] = t_util - dt_util;
                sm.riichi_delta[td.act_idx][5] = t_pts - dt_pts;
            }
        }

        // Write TRANSITION_CATEGORY[18]
        i32* tc = a.buf.trans_cat + static_cast<Sz>(gt) * kTransCatW;
        tc[0] = static_cast<i32>(kind) + 1;
        tc[1] = (la.tile >= 0) ? (static_cast<i32>(ps.canon_tile[la.tile]) + 1) : 0;
        tc[2] = static_cast<i32>(la.sel) + 1;
        tc[3] = (is_call && discarded >= 0) ? (static_cast<i32>(ps.canon_tile[discarded]) + 1) : 0;
        tc[4] = (is_call && disc_red) ? 1 : 0;
        tc[5] = menzen ? 1 : 0;
        tc[6] = terminal ? 0 : clamp_int(min_sh + 1, 0, 7);
        tc[7] = terminal ? 0 : clamp_int(std_sh + 1, 0, 9);
        tc[8] = (terminal || total_m > 0) ? 0 : clamp_int(chii_sh + 1, 0, 7);
        tc[9] = (terminal || total_m > 0) ? 0 : clamp_int(koku_sh + 1, 0, 14);
        tc[10] = clamp_int(__popcll(ukeire_mask), 0, 34);
        tc[11] = clamp_int(__popcll(waits_mask), 0, 13);
        tc[12] = terminal ? 0 : furiten;
        tc[13] = clamp_int(dora_cnt, 0, 23);
        if (kind == 7U || kind == 8U) {
            tc[14] = sm.win_cat[0];
            tc[15] = sm.win_cat[1];
            tc[16] = sm.win_cat[2];
            tc[17] = sm.win_cat[3];
        } else {
            tc[14] = 0;
            tc[15] = 0;
            tc[16] = 0;
            tc[17] = 0;
        }

        // Write TRANSITION_SCALAR[6] (BF16 pre-rounded!)
        float* ts = a.buf.trans_scalar + static_cast<Sz>(gt) * 6U;
        if (terminal) {
            for (int i = 0; i < 6; ++i)
                ts[i] = 0.0F;
        } else {
            ts[0] = bf16_pre(static_cast<float>(live_uk) / 34.0F);
            ts[1] = bf16_pre(hit1);
            ts[2] = bf16_pre(hit2);
            ts[3] = bf16_pre(hit3);
            ts[4] = bf16_pre(static_cast<float>(live_dama_ron) / 16.0F);
            ts[5] = bf16_pre(static_cast<float>(live_dama_tsumo) / 16.0F);
        }

        // Write TRANSITION_CODE[39] (0..108)
        i32* tcd = a.buf.trans_code + static_cast<Sz>(gt) * kFixed;
        tcd[0] = 0;
        const int src_seat =
            ((kind >= 1U && kind <= 3U) || kind == 8U) ? static_cast<int>(ps.last_ev_seat) : -1;
        for (int r = 0; r < 4; ++r) {
            tcd[1 + r] = 1 + 2 * r + ((r == src_seat) ? 1 : 0);
        }
        for (int c = 0; c < 34; ++c) {
            const int p = static_cast<int>(ps.phys_tile[c]);
            const int cp = mortal_detail::mortal_swar_cnt(hm, hp, hs, hz, p);
            const int uk = (((ukeire_mask >> static_cast<u32>(p)) & 1ULL) != 0ULL) ? 1 : 0;
            int wc = 0;
            if (((waits_mask >> static_cast<u32>(p)) & 1ULL) != 0ULL) {
                wc = (p < 21)
                    ? static_cast<int>((wcls_lo >> static_cast<u32>(p * 3)) & 7ULL)
                    : static_cast<int>((wcls_hi >> static_cast<u32>((p - 21) * 3)) & 7ULL);
            }
            const int is_d = (p == discarded) ? 1 : 0;
            tcd[5 + c] = 9 + (((cp * 2 + uk) * 5 + wc) * 2 + is_d);
        }
    }
    __syncthreads();

    // Phase 3: Write ACTION_COLUMN, ACTION_EXACT, act_mahcu_id, and exact FP64 RulePrior!
    if (tid == 0) {
        int n_disc = 0, n_call = 0;
        double q_max = -1.0e30;
        for (int ai = 0; ai < sm.n_act; ++ai) {
            const LegalAct& la = sm.legal[ai];
            const int ga = sm.aoff + ai;
            if (ga < a.buf.max_act_tot) {
                i32* col = a.buf.action_col + static_cast<Sz>(ga) * 6U;
                col[0] = 0;
                col[1] = static_cast<i32>(la.t_first);
                col[2] = static_cast<i32>(la.t_cnt);
                col[3] = static_cast<i32>(la.role);
                col[4] = static_cast<i32>(la.base_act);
                col[5] = static_cast<i32>(la.rep);
                a.buf.act_mahcu_id[ga] = static_cast<i32>(la.mahcu_id);

                float* ae = a.buf.action_exact + static_cast<Sz>(ga) * 10U;
                if (la.kind == 7U || la.kind == 8U) {
                    for (int k = 0; k < 10; ++k)
                        ae[k] = sm.win_exact[k];
                } else if (la.kind == 6U) {
                    const int rep = static_cast<int>(la.rep);
                    for (int k = 0; k < 6; ++k)
                        ae[k] = sm.riichi_delta[rep][k];
                    for (int k = 6; k < 10; ++k)
                        ae[k] = 0.0F;
                } else {
                    for (int k = 0; k < 10; ++k)
                        ae[k] = 0.0F;
                }
            }
            if (la.kind == 0U || la.kind == 6U) {
                ++n_disc;
                const int ft = static_cast<int>(sm.legal[la.rep].t_first);
                const float sh_f = __fsub_rn(
                    __fmul_rn(9.0F, __fdiv_rn(static_cast<float>(sm.sh_min[ft] + 1), 9.0F)),
                    1.0F
                );
                const float uk_f =
                    __fmul_rn(136.0F, __fdiv_rn(static_cast<float>(sm.live_uk[ft]), 136.0F));
                const double q =
                    -4.0 * static_cast<double>(sh_f) + 0.05 * static_cast<double>(uk_f);
                if (q > q_max)
                    q_max = q;
            } else if (la.kind == 1U || la.kind == 2U) {
                ++n_call;
            }
        }

        double exp_disc_sum = 0.0;
        if (n_disc >= 2) {
            for (int ai = 0; ai < sm.n_act; ++ai) {
                const LegalAct& la = sm.legal[ai];
                if (la.kind == 0U || la.kind == 6U) {
                    const int ft = static_cast<int>(sm.legal[la.rep].t_first);
                    const float sh_f = __fsub_rn(
                        __fmul_rn(9.0F, __fdiv_rn(static_cast<float>(sm.sh_min[ft] + 1), 9.0F)),
                        1.0F
                    );
                    const float uk_f =
                        __fmul_rn(136.0F, __fdiv_rn(static_cast<float>(sm.live_uk[ft]), 136.0F));
                    const double q =
                        -4.0 * static_cast<double>(sh_f) + 0.05 * static_cast<double>(uk_f);
                    exp_disc_sum += exp(q - q_max);
                }
            }
        }
        const double norm = (n_disc >= 2)
            ? (q_max + log(exp_disc_sum + 1.0e-300) - log(static_cast<double>(n_disc)))
            : 0.0;
        const bool single_grp = (n_disc == sm.n_act) || (n_call == sm.n_act);
        const double disc_shift =
            (!single_grp && n_disc > 0) ? log(static_cast<double>(n_disc)) : 0.0;
        const double call_shift =
            (!single_grp && n_call > 0) ? log(static_cast<double>(n_call)) : 0.0;

        auto z_of = [&](int ai) -> double {
            const LegalAct& la = sm.legal[ai];
            double z = 0.0;
            if (la.kind == 0U || la.kind == 6U) {
                if (n_disc >= 2) {
                    const int ft = static_cast<int>(sm.legal[la.rep].t_first);
                    const float sh_f = __fsub_rn(
                        __fmul_rn(9.0F, __fdiv_rn(static_cast<float>(sm.sh_min[ft] + 1), 9.0F)),
                        1.0F
                    );
                    const float uk_f =
                        __fmul_rn(136.0F, __fdiv_rn(static_cast<float>(sm.live_uk[ft]), 136.0F));
                    const double q =
                        -4.0 * static_cast<double>(sh_f) + 0.05 * static_cast<double>(uk_f);
                    z = q - norm;
                }
                z -= disc_shift;
            } else if (la.kind == 1U || la.kind == 2U) {
                z -= call_shift;
            }
            return z;
        };

        double z_max = -1.0e30;
        for (int ai = 0; ai < sm.n_act; ++ai) {
            const double z = z_of(ai);
            if (z > z_max)
                z_max = z;
        }
        double w_sum = 0.0;
        for (int ai = 0; ai < sm.n_act; ++ai) {
            w_sum += exp(z_of(ai) - z_max);
        }
        for (int ai = 0; ai < sm.n_act; ++ai) {
            const int ga = sm.aoff + ai;
            if (ga < a.buf.max_act_tot) {
                const float p = static_cast<float>(exp(z_of(ai) - z_max) / w_sum);
                a.buf.prior[ga] = (p > FLT_MIN) ? p : FLT_MIN;
            }
        }
    }
}

}  // namespace

void launch_epsilon_build_candidates(const EpsCandBuildArgs& a, cudaStream_t stream) {
    if (a.active_b <= 0)
        return;
    eps_build_candidates_kernel<<<static_cast<unsigned int>(a.active_b), 64U, 0U, stream>>>(a);
    ck(cudaGetLastError(), "eps build_candidates launch");
}

}  // namespace hydra3::ext::epsilon_detail
