#pragma once

#include "epsilon_trans_win_math.cuh"

namespace hydra3::ext::epsilon_detail {

__device__ __forceinline__ void eps_build_candidates_phase1(
    const EpsCandBuildArgs& a,
    int b,
    CandSmem& sm
) noexcept {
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
                mortal_detail::mortal_swar_add(hm0, hp0, hs0, hz0, f, static_cast<int>(ps.hand[f]));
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
                            (s5 >= 0 && ((ps.hand_aka_mask >> static_cast<u32>(s5)) & 1U) != 0U);
                        const bool ted_aka = has_aka && (!is_draw || !draw_aka);
                        const int non_aka_cnt = static_cast<int>(ps.hand[f]) - (has_aka ? 1 : 0);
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
            const int sa = (sm.n_act == 1) ? static_cast<int>(sm.legal[0].mahcu_id) : kActionPass;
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
                        ? ((called == base) ? (base + 3) : ((called == base + 2) ? (base - 1) : -1))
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
                    for (int f = 0; f < 34 && emitted < 11 && sm.n_trans < kMaxTransPerGame; ++f) {
                        if (f == called || (suji_ok && f == suji))
                            continue;
                        if (sm.ch_tmp[f] == 0U)
                            continue;
                        const int s5 = suit_of_five(f);
                        const bool hr = (s5 >= 0 && ((cred >> static_cast<u32>(s5)) & 1U) != 0U);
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
            sm.toff = static_cast<int>(atomicAdd(a.buf.total_trans, static_cast<u32>(sm.n_trans)));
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

}  // namespace hydra3::ext::epsilon_detail
