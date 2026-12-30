#pragma once

#include "epsilon_trans_candidates_phase1_detail.cuh"

namespace hydra3::ext::epsilon_detail {

__device__ __forceinline__ void eps_build_candidates_phase2(
    const EpsCandBuildArgs& a,
    int b,
    int tid,
    CandSmem& sm
) noexcept {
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
}

}  // namespace hydra3::ext::epsilon_detail
