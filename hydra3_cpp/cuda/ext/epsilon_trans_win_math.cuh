#pragma once

#include "epsilon_trans_common.cuh"

namespace hydra3::ext::epsilon_detail {
namespace {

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

}  // namespace
}  // namespace hydra3::ext::epsilon_detail
