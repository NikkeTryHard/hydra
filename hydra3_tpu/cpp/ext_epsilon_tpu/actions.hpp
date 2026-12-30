#pragma once

namespace hydra3::tpu_ext {
namespace detail {
struct EpsActionOut {
    int n_act = 0;
    int n_trans = 0;
    bool has_ron = false;
    int n_trans_stored = 0;
    int n_act_stored = 0;
    i8 dora_i8[34] = {};
    float win_exact[10] = {};
    i32 win_cat[4] = {};
};

inline bool eps_build_actions(
    const EpsParsedState& ps,
    const mahcu::Tables& tables,
    const RowWritePointers& dst,
    ThreadScratch& sc_ws,
    EncodeStats& stats,
    const ShantenBaseCpu& self_sb,
    int self_len_div3,
    bool force_encode_trivial,
    EpsActionOut& out
) noexcept {
    int& n_act = out.n_act;
    int& n_trans = out.n_trans;
    bool& has_ron = out.has_ron;
    auto& dora_i8 = out.dora_i8;
    auto& win_exact = out.win_exact;
    auto& win_cat = out.win_cat;
    // Step 2: Legal action enumeration (exact TurnActionGenerator / ResponseActionGenerator order)
    auto add_legal = [&](u8 kind, int tile, u8 sel, int base_tile, int mahcu_id) noexcept {
        if (n_act >= kEpsMaxActions) {
            return;
        }
        LegalAct la{};
        la.kind = kind;
        la.tile = static_cast<i8>(tile);
        la.sel = sel;
        la.base_tile = static_cast<i8>(base_tile);
        la.role = eps_role_of_kind(kind);
        la.rep = static_cast<u8>(n_act);
        la.base_act = -1;
        la.t_cnt = 0U;
        la.t_first = 0U;
        la.mahcu_id = static_cast<i16>(mahcu_id);
        sc_ws.legal[n_act++] = la;
    };

    const u32 m0 = ps.em0;
    const u32 m1 = ps.em1;
    const u32 m2 = ps.em2;
    const int draw_t37 = static_cast<int>(ps.last_draw_t37);
    const int draw_f = (draw_t37 >= 0) ? mahcu::to_tile_type(draw_t37) : -1;
    const bool draw_aka = (draw_t37 >= 34);

    if (ps.decision_kind == 0U) {
        if (mask_bit(m0, m1, m2, mahcu::kActionTsumo)) {
            add_legal(7U, -1, 0U, -1, mahcu::kActionTsumo);
        }
        if (ps.self_riichi != 0U) {
            for (int f = 0; f < 34; ++f) {
                if (mask_bit(m0, m1, m2, mahcu::kTileTypesWithRed + f)) {
                    add_legal(4U, f, 0U, f, mahcu::kTileTypesWithRed + f);
                }
            }
            if (mask_bit(m0, m1, m2, mahcu::kActionTsumogiri) && draw_f >= 0) {
                add_legal(0U, draw_f, draw_aka ? 4U : 3U, draw_f, mahcu::kActionTsumogiri);
            }
        } else {
            for (int f = 0; f < 34; ++f) {
                if (mask_bit(m0, m1, m2, mahcu::kTileTypesWithRed + f) && ps.hand[f] == 4U) {
                    add_legal(4U, f, 0U, f, mahcu::kTileTypesWithRed + f);
                }
            }
            for (int mi = 0; mi < static_cast<int>(ps.meld_cnt); ++mi) {
                if (ps.meld_kind[mi] == 1U) {
                    const int f = static_cast<int>(ps.meld_base[mi]);
                    if (mask_bit(m0, m1, m2, mahcu::kTileTypesWithRed + f)) {
                        add_legal(5U, f, 0U, f, mahcu::kTileTypesWithRed + f);
                    }
                }
            }
            if (mask_bit(m0, m1, m2, mahcu::kActionRiichi)) {
                for (int f = 0; f < 34; ++f) {
                    if (ps.hand[f] == 0U) {
                        continue;
                    }
                    const int sh = shanten_inc_1tile_cpu(
                        tables,
                        self_sb,
                        f,
                        static_cast<int>(ps.hand[f]),
                        -1,
                        self_len_div3
                    );
                    if (sh != 0) {
                        continue;
                    }
                    const int s5 = suit_of_five(f);
                    const bool is_draw = (f == draw_f);
                    const bool has_aka =
                        (s5 >= 0 && ((ps.hand_aka_mask >> static_cast<u32>(s5)) & 1U) != 0U);
                    const bool ted_aka = has_aka && (!is_draw || !draw_aka);
                    const int non_aka_cnt = static_cast<int>(ps.hand[f]) - (has_aka ? 1 : 0);
                    const bool ted_non =
                        (non_aka_cnt > 0) && (!is_draw || draw_aka || non_aka_cnt >= 2);
                    if (ted_aka) {
                        add_legal(6U, f, 2U, f, mahcu::kActionRiichiDiscardFirst + 34 + s5);
                    }
                    if (ted_non) {
                        add_legal(6U, f, 1U, f, mahcu::kActionRiichiDiscardFirst + f);
                    }
                    if (is_draw && mask_bit(m0, m1, m2, mahcu::kActionTsumogiri)) {
                        add_legal(6U, f, draw_aka ? 4U : 3U, f, mahcu::kActionRiichiTsumogiri);
                    }
                }
            }
            for (int f = 0; f < 34; ++f) {
                if (ps.hand[f] == 0U) {
                    continue;
                }
                const int s5 = suit_of_five(f);
                if (s5 >= 0 && mask_bit(m0, m1, m2, 34 + s5)) {
                    add_legal(0U, f, 2U, f, 34 + s5);
                }
                if (mask_bit(m0, m1, m2, f)) {
                    add_legal(0U, f, 1U, f, f);
                }
                if (f == draw_f && mask_bit(m0, m1, m2, mahcu::kActionTsumogiri)) {
                    add_legal(0U, f, draw_aka ? 4U : 3U, f, mahcu::kActionTsumogiri);
                }
            }
            if (mask_bit(m0, m1, m2, mahcu::kActionKyuushu)) {
                add_legal(10U, -1, 0U, -1, mahcu::kActionKyuushu);
            }
        }
    } else if (ps.decision_kind == 3U) {
        for (int f = 0; f < 34; ++f) {
            const int s5 = suit_of_five(f);
            if (s5 >= 0 && mask_bit(m0, m1, m2, 34 + s5)) {
                add_legal(0U, f, 2U, f, 34 + s5);
            }
            if (mask_bit(m0, m1, m2, f)) {
                add_legal(0U, f, 1U, f, f);
            }
        }
    } else {
        const int tgt = static_cast<int>(ps.last_ev_tile);
        if (mask_bit(m0, m1, m2, mahcu::kActionRon)) {
            add_legal(8U, -1, 0U, -1, mahcu::kActionRon);
            has_ron = true;
        }
        if (mask_bit(m0, m1, m2, mahcu::kActionPonRed)) {
            add_legal(2U, tgt, 2U, tgt, mahcu::kActionPonRed);
        }
        if (mask_bit(m0, m1, m2, mahcu::kActionPon)) {
            add_legal(2U, tgt, 1U, tgt, mahcu::kActionPon);
        }
        if (mask_bit(m0, m1, m2, mahcu::kActionOpenKan)) {
            add_legal(3U, tgt, 0U, tgt, mahcu::kActionOpenKan);
        }
        if (mask_bit(m0, m1, m2, mahcu::kActionChiRRed)) {
            add_legal(1U, tgt - 2, 2U, tgt - 2, mahcu::kActionChiRRed);
        }
        if (mask_bit(m0, m1, m2, mahcu::kActionChiR)) {
            add_legal(1U, tgt - 2, 1U, tgt - 2, mahcu::kActionChiR);
        }
        if (mask_bit(m0, m1, m2, mahcu::kActionChiMRed)) {
            add_legal(1U, tgt - 1, 2U, tgt - 1, mahcu::kActionChiMRed);
        }
        if (mask_bit(m0, m1, m2, mahcu::kActionChiM)) {
            add_legal(1U, tgt - 1, 1U, tgt - 1, mahcu::kActionChiM);
        }
        if (mask_bit(m0, m1, m2, mahcu::kActionChiLRed)) {
            add_legal(1U, tgt, 2U, tgt, mahcu::kActionChiLRed);
        }
        if (mask_bit(m0, m1, m2, mahcu::kActionChiL)) {
            add_legal(1U, tgt, 1U, tgt, mahcu::kActionChiL);
        }
        if (mask_bit(m0, m1, m2, mahcu::kActionPass)) {
            add_legal(9U, -1, 0U, -1, mahcu::kActionPass);
        }
    }

    if (n_act <= 1 && !force_encode_trivial) {
        const int sa =
            (n_act == 1) ? static_cast<int>(sc_ws.legal[0].mahcu_id) : mahcu::kActionPass;
        stats.is_trivial = true;
        stats.quick_action = sa;
        return true;
    }
    if (n_act == 0) {
        add_legal(9U, -1, 0U, -1, mahcu::kActionPass);
    }

    // Twins representative & base_act linking
    int pass_idx = -1;
    for (int i = 0; i < n_act; ++i) {
        if (sc_ws.legal[i].kind == 9U) {
            pass_idx = i;
        }
    }
    const bool is_resp = (ps.decision_kind == 1U || ps.decision_kind == 2U);
    for (int i = 0; i < n_act; ++i) {
        LegalAct& li = sc_ws.legal[i];
        const bool disc_i = (li.kind == 0U || li.kind == 6U);
        const bool red_i = (li.sel == 2U || li.sel == 4U);
        li.rep = static_cast<u8>(i);
        if (disc_i) {
            for (int j = 0; j < i; ++j) {
                const LegalAct& lj = sc_ws.legal[j];
                const bool red_j = (lj.sel == 2U || lj.sel == 4U);
                if (lj.kind == li.kind && lj.tile == li.tile && red_j == red_i) {
                    li.rep = static_cast<u8>(j);
                    break;
                }
            }
        }
        if (li.kind == 6U) {
            if (static_cast<int>(li.rep) == i) {
                for (int k = 0; k < 6; ++k) {
                    sc_ws.riichi_delta[i][k] = 0.0F;
                }
            }
            for (int j = 0; j < n_act; ++j) {
                if (sc_ws.legal[j].kind == 0U && sc_ws.legal[j].tile == li.tile &&
                    sc_ws.legal[j].sel == li.sel) {
                    li.base_act = static_cast<i8>(j);
                    break;
                }
            }
        } else if (is_resp && li.kind != 9U) {
            li.base_act = static_cast<i8>(pass_idx);
        }
    }

    // Expand transitions (CHI/PON expand PostCallDiscards with kuikae exclusion)
    for (int i = 0; i < n_act; ++i) {
        LegalAct& li = sc_ws.legal[i];
        if (static_cast<int>(li.rep) != i) {
            li.t_first = sc_ws.legal[li.rep].t_first;
            li.t_cnt = 0U;
            continue;
        }
        li.t_first = static_cast<u8>(n_trans);
        if (li.kind == 1U || li.kind == 2U) {
            const int called = static_cast<int>(ps.last_ev_tile);
            const int base = static_cast<int>(li.base_tile);
            const int suji = (li.kind == 1U)
                ? ((called == base) ? (base + 3) : ((called == base + 2) ? (base - 1) : -1))
                : -1;
            const bool suji_ok = (suji >= 0 && suji < 27 && (suji / 9) == (base / 9));

            u8 ch_tmp[34];
            std::memcpy(ch_tmp, ps.hand, 34U);
            u8 cred = ps.hand_aka_mask;
            const bool uses_aka = (li.sel == 2U);
            if (li.kind == 1U) {
                for (int k = 0; k < 3; ++k) {
                    const int f = base + k;
                    if (f == called) {
                        continue;
                    }
                    const int s5 = suit_of_five(f);
                    if (s5 >= 0 && ((cred >> static_cast<u32>(s5)) & 1U) != 0U) {
                        if (uses_aka || ch_tmp[f] <= 1U) {
                            cred &= static_cast<u8>(~(1U << static_cast<u32>(s5)));
                        }
                    }
                    if (ch_tmp[f] > 0U) {
                        --ch_tmp[f];
                    }
                }
            } else {
                const int s5 = suit_of_five(called);
                if (s5 >= 0 && ((cred >> static_cast<u32>(s5)) & 1U) != 0U) {
                    if (uses_aka || static_cast<int>(ch_tmp[called]) - 1 < 2) {
                        cred &= static_cast<u8>(~(1U << static_cast<u32>(s5)));
                    }
                }
                ch_tmp[called] = (ch_tmp[called] >= 2U) ? static_cast<u8>(ch_tmp[called] - 2U) : 0U;
            }
            int emitted = 0;
            for (int f = 0; f < 34 && emitted < 11 && n_trans < kEpsMaxTrans; ++f) {
                if (f == called || (suji_ok && f == suji)) {
                    continue;
                }
                if (ch_tmp[f] == 0U) {
                    continue;
                }
                const int s5 = suit_of_five(f);
                const bool hr = (s5 >= 0 && ((cred >> static_cast<u32>(s5)) & 1U) != 0U);
                if (hr && emitted < 11 && n_trans < kEpsMaxTrans) {
                    sc_ws.tdesc[n_trans++] = {static_cast<u8>(i), static_cast<i8>(f), 2U};
                    ++emitted;
                }
                if (static_cast<int>(ch_tmp[f]) > (hr ? 1 : 0) && emitted < 11 &&
                    n_trans < kEpsMaxTrans) {
                    sc_ws.tdesc[n_trans++] = {static_cast<u8>(i), static_cast<i8>(f), 1U};
                    ++emitted;
                }
            }
            li.t_cnt = static_cast<u8>(emitted);
        } else if (n_trans < kEpsMaxTrans) {
            sc_ws.tdesc[n_trans++] = {static_cast<u8>(i), -1, 0U};
            li.t_cnt = 1U;
        }
    }

    if (n_trans > dst.max_tr || n_act > dst.max_act) {
        stats.overflow = true;
    }
    const int n_trans_stored = std::min(n_trans, dst.max_tr);
    const int n_act_stored = std::min(n_act, dst.max_act);
    out.n_trans_stored = n_trans_stored;
    out.n_act_stored = n_act_stored;
    stats.n_trans = n_trans_stored;
    stats.n_actions = n_act_stored;

    for (int f = 0; f < 34; ++f) {
        dora_i8[f] = static_cast<i8>(ps.dora_mult[f]);
    }

    // Evaluate WinFacts once if TSUMO or RON is legal
    for (int i = 0; i < n_act; ++i) {
        if (sc_ws.legal[i].kind == 7U || sc_ws.legal[i].kind == 8U) {
            eps_eval_win_facts(ps, tables, dora_i8, sc_ws.legal[i].kind == 7U, win_exact, win_cat);
            break;
        }
    }

    if (n_trans == 0) {
        sc_ws.sh_min[0] = 0;
        sc_ws.live_uk[0] = 0U;
    }
    return false;
}
}  // namespace detail
}  // namespace hydra3::tpu_ext
