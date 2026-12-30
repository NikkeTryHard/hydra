#pragma once

namespace hydra3::tpu_ext {
namespace detail {
inline void eps_encode_transition_features(
    const EpsParsedState& ps,
    const mahcu::Tables& tables,
    const RowWritePointers& dst,
    ThreadScratch& sc_ws,
    const EpsActionOut& act
) noexcept {
    const int n_trans = act.n_trans;
    const int n_trans_stored = act.n_trans_stored;
    const bool has_ron = act.has_ron;
    const auto& dora_i8 = act.dora_i8;
    const auto& win_cat = act.win_cat;
    // Step 3: Transition feature encoding (ShapeAnalysis, hitWithin, WaitProjection, TRANSITION_CODE)
    int total_unseen = 0;
    for (int f = 0; f < 34; ++f) {
        total_unseen += static_cast<int>(ps.unseen[f]);
    }

    for (int ti = 0; ti < n_trans; ++ti) {
        const TransDesc td = sc_ws.tdesc[ti];
        const LegalAct& la = sc_ws.legal[td.act_idx];
        const u8 kind = la.kind;
        const bool is_call = (kind == 1U || kind == 2U);
        const bool is_discard = (kind == 0U || kind == 6U);
        const bool terminal = (kind == 7U || kind == 8U || kind == 10U);
        const bool declares = (kind == 6U);
        const int discarded = is_discard ? static_cast<int>(la.tile)
                                         : (is_call ? static_cast<int>(td.call_disc_tile) : -1);
        const bool disc_red =
            is_discard ? (la.sel == 2U || la.sel == 4U) : (td.call_disc_sel == 2U);

        u8 h34[34];
        std::memcpy(h34, ps.hand, 34U);
        u8 red_mask = ps.hand_aka_mask;
        const bool uses_aka = (la.sel == 2U || la.sel == 4U);
        const bool is_kan = (kind >= 3U && kind <= 5U);
        u8 consumed_red = 0U;
        auto sub_tile = [&](int f, int cnt) noexcept {
            if (f < 0 || f >= 34 || cnt <= 0) {
                return;
            }
            const int cur = static_cast<int>(h34[f]);
            const int s5 = suit_of_five(f);
            if (s5 >= 0 && ((red_mask >> static_cast<u32>(s5)) & 1U) != 0U) {
                if (uses_aka || cnt > (cur - 1) || is_kan) {
                    consumed_red |= static_cast<u8>(1U << static_cast<u32>(s5));
                    red_mask &= static_cast<u8>(~(1U << static_cast<u32>(s5)));
                }
            }
            h34[f] = static_cast<u8>((cur > cnt) ? (cur - cnt) : 0);
        };
        if (kind == 1U) {
            const int base = static_cast<int>(la.base_tile);
            const int called = static_cast<int>(ps.last_ev_tile);
            for (int k = 0; k < 3; ++k) {
                if (base + k != called) {
                    sub_tile(base + k, 1);
                }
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
            const int cur = static_cast<int>(h34[discarded]);
            const int s5 = suit_of_five(discarded);
            if (s5 >= 0 && ((red_mask >> static_cast<u32>(s5)) & 1U) != 0U) {
                if (disc_red || cur == 1) {
                    red_mask &= static_cast<u8>(~(1U << static_cast<u32>(s5)));
                }
            }
            h34[discarded] = static_cast<u8>((cur > 0) ? (cur - 1) : 0);
        }

        // Post-transition melds + fixed counts + owned_red + menzen
        const int n_melds_after = static_cast<int>(ps.meld_cnt);
        u8 fixed34[34] = {};
        u16 tr_melds[4];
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
                tr_melds[i] = mahcu::kEmptyMeld;
                continue;
            }
            u8 mk = 0U;
            u8 mb = 0U;
            u8 mc = 0U;
            u8 ma = 0U;
            i8 ms = -1;
            if (i < n_melds_after) {
                mk = ps.meld_kind[i];
                mb = ps.meld_base[i];
                mc = ps.meld_called[i];
                ms = ps.meld_src[i];
                ma = ps.meld_aka_src[i];
                if (i == kk_slot) {
                    mk = 4U;
                    if (consumed_red != 0U) {
                        ma = 3U;
                    }
                }
            } else {
                mk = static_cast<u8>(kind - 1U);
                mb = static_cast<u8>((kind == 1U) ? la.base_tile : la.tile);
                mc = (kind == 4U) ? mb : static_cast<u8>(ps.last_ev_tile);
                ms = (kind == 4U) ? static_cast<i8>(-1) : ps.last_ev_seat;
                const bool call_r = (kind <= 3U) && (ps.last_ev_aka != 0U);
                ma = call_r ? 1U : ((consumed_red != 0U) ? 2U : 0U);
            }
            tr_melds[i] = eps_meld_to_mahcu(mk, mb, mc, ms, ma);
            if (mk != 3U) {
                menzen = false;
            }
            if (ma > 0U && mb < 27U) {
                owned_red |= static_cast<u8>(1U << static_cast<u32>(mb / 9U));
            }
            if (mk == 0U) {
                ++fixed34[mb];
                ++fixed34[mb + 1];
                ++fixed34[mb + 2];
            } else {
                fixed34[mb] = static_cast<u8>(fixed34[mb] + ((mk == 1U) ? 3U : 4U));
            }
        }

        int dora_cnt = std::popcount(static_cast<u32>(owned_red));
        for (int f = 0; f < 34; ++f) {
            const int cf = static_cast<int>(h34[f]) + static_cast<int>(fixed34[f]);
            dora_cnt += cf * static_cast<int>(ps.dora_mult[f]);
        }

        // Exact ShapeAnalysis using incremental 1-tile shanten base (4x faster, integer bit-exact!)
        ShantenBaseCpu tr_sb{};
        const int tr_len_div3 = 4 - total_m;
        init_shanten_base_cpu(tables, h34, tr_len_div3, tr_sb);
        const int min_sh = tr_sb.full.min_sh;
        const int std_sh = tr_sb.full.std_sh;
        const int chii_sh = tr_sb.full.chii_sh;
        const int koku_sh = tr_sb.full.koku_sh;

        u64 ukeire_mask = 0ULL;
        u64 waits_mask = 0ULL;
        int live_uk = 0;
        int live_waits = 0;
        if (!terminal) {
            for (int f = 0; f < 34; ++f) {
                const int cf = static_cast<int>(h34[f]) + static_cast<int>(fixed34[f]);
                if (cf >= 4) {
                    continue;
                }
                const int nsh = shanten_inc_1tile_cpu(
                    tables,
                    tr_sb,
                    f,
                    static_cast<int>(h34[f]),
                    1,
                    tr_len_div3
                );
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
        sc_ws.sh_min[ti] = static_cast<i8>(mahcu::clamp_int(min_sh, 0, 9));
        sc_ws.live_uk[ti] = static_cast<u8>(mahcu::clamp_int(live_uk, 0, 136));

        // Exact FP64 hitWithin(1, 2, 3)
        float hit1 = 0.0F;
        float hit2 = 0.0F;
        float hit3 = 0.0F;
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
                if (stp == 0) {
                    hit1 = hv;
                } else if (stp == 1) {
                    hit2 = hv;
                } else {
                    hit3 = hv;
                }
            }
        }

        const u64 riv_after =
            ps.own_river_mask | ((discarded >= 0) ? (1ULL << static_cast<u32>(discarded)) : 0ULL);
        const bool passed = (ps.temp_furiten != 0U) || (has_ron && kind != 8U);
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

        const EpsWaitProjection wp = eps_project_waits(
            ps,
            tables,
            h34,
            red_mask,
            tr_melds,
            total_m,
            waits_mask,
            menzen,
            declares,
            trans_riichi,
            stance,
            dora_i8
        );
        const double& rw_s = wp.rw_s;
        const double& re_s = wp.re_s;
        const double& ru_s = wp.ru_s;
        const double& rp_s = wp.rp_s;
        const double& tw_s = wp.tw_s;
        const double& te_s = wp.te_s;
        const double& tu_s = wp.tu_s;
        const double& tp_s = wp.tp_s;
        const double& rw_d = wp.rw_d;
        const double& re_d = wp.re_d;
        const double& ru_d = wp.ru_d;
        const double& rp_d = wp.rp_d;
        const double& tw_d = wp.tw_d;
        const double& te_d = wp.te_d;
        const double& tu_d = wp.tu_d;
        const double& tp_d = wp.tp_d;
        const int& live_dama_ron = wp.live_dama_ron;
        const int& live_dama_tsumo = wp.live_dama_tsumo;
        const auto& wait_cls = wp.wait_cls;

        if (ti >= n_trans_stored) {
            continue;
        }

        float* de = dst.discard_exact + static_cast<std::size_t>(ti) * kEpsDiscardExactW;
        if (waits_mask == 0ULL) {
            for (int i = 0; i < 8; ++i) {
                de[i] = 0.0F;
            }
            if (declares) {
                for (int i = 0; i < 6; ++i) {
                    sc_ws.riichi_delta[td.act_idx][i] = 0.0F;
                }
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
                sc_ws.riichi_delta[td.act_idx][0] = r_ends - dr_ends;
                sc_ws.riichi_delta[td.act_idx][1] = r_util - dr_util;
                sc_ws.riichi_delta[td.act_idx][2] = r_pts - dr_pts;
                sc_ws.riichi_delta[td.act_idx][3] = t_ends - dt_ends;
                sc_ws.riichi_delta[td.act_idx][4] = t_util - dt_util;
                sc_ws.riichi_delta[td.act_idx][5] = t_pts - dt_pts;
            }
        }

        i32* tc = dst.trans_cat + static_cast<std::size_t>(ti) * kEpsTransCatW;
        tc[0] = static_cast<i32>(kind) + 1;
        tc[1] = (la.tile >= 0) ? (static_cast<i32>(ps.canon_tile[la.tile]) + 1) : 0;
        tc[2] = static_cast<i32>(la.sel) + 1;
        tc[3] = (is_call && discarded >= 0) ? (static_cast<i32>(ps.canon_tile[discarded]) + 1) : 0;
        tc[4] = (is_call && disc_red) ? 1 : 0;
        tc[5] = menzen ? 1 : 0;
        tc[6] = terminal ? 0 : mahcu::clamp_int(min_sh + 1, 0, 7);
        tc[7] = terminal ? 0 : mahcu::clamp_int(std_sh + 1, 0, 9);
        tc[8] = (terminal || total_m > 0) ? 0 : mahcu::clamp_int(chii_sh + 1, 0, 7);
        tc[9] = (terminal || total_m > 0) ? 0 : mahcu::clamp_int(koku_sh + 1, 0, 14);
        tc[10] = mahcu::clamp_int(std::popcount(ukeire_mask), 0, 34);
        tc[11] = mahcu::clamp_int(std::popcount(waits_mask), 0, 13);
        tc[12] = terminal ? 0 : furiten;
        tc[13] = mahcu::clamp_int(dora_cnt, 0, 23);
        if (kind == 7U || kind == 8U) {
            tc[14] = win_cat[0];
            tc[15] = win_cat[1];
            tc[16] = win_cat[2];
            tc[17] = win_cat[3];
        } else {
            tc[14] = 0;
            tc[15] = 0;
            tc[16] = 0;
            tc[17] = 0;
        }

        float* ts = dst.trans_scalar + static_cast<std::size_t>(ti) * kEpsTransScalarW;
        if (terminal) {
            for (int i = 0; i < 6; ++i) {
                ts[i] = 0.0F;
            }
        } else {
            ts[0] = bf16_pre(static_cast<float>(live_uk) / 34.0F);
            ts[1] = bf16_pre(hit1);
            ts[2] = bf16_pre(hit2);
            ts[3] = bf16_pre(hit3);
            ts[4] = bf16_pre(static_cast<float>(live_dama_ron) / 16.0F);
            ts[5] = bf16_pre(static_cast<float>(live_dama_tsumo) / 16.0F);
        }

        i32* tcd = dst.trans_code + static_cast<std::size_t>(ti) * kEpsFixed;
        tcd[0] = 0;
        const int src_seat =
            ((kind >= 1U && kind <= 3U) || kind == 8U) ? static_cast<int>(ps.last_ev_seat) : -1;
        for (int r = 0; r < 4; ++r) {
            tcd[1 + r] = 1 + 2 * r + ((r == src_seat) ? 1 : 0);
        }
        for (int c = 0; c < 34; ++c) {
            const int p = static_cast<int>(ps.phys_tile[c]);
            const int cp = mahcu::clamp_int(static_cast<int>(h34[p]), 0, 4);
            const int uk = (((ukeire_mask >> static_cast<u32>(p)) & 1ULL) != 0ULL) ? 1 : 0;
            const int wc = (((waits_mask >> static_cast<u32>(p)) & 1ULL) != 0ULL)
                ? static_cast<int>(wait_cls[p])
                : 0;
            const int is_d = (p == discarded) ? 1 : 0;
            tcd[5 + c] = 9 + (((cp * 2 + uk) * 5 + wc) * 2 + is_d);
        }
    }

    if (n_trans_stored < dst.max_tr) {
        const std::size_t rem_t = static_cast<std::size_t>(dst.max_tr - n_trans_stored);
        const std::size_t off_t = static_cast<std::size_t>(n_trans_stored);
        std::memset(dst.trans_cat + off_t * kEpsTransCatW, 0, rem_t * kEpsTransCatW * sizeof(i32));
        std::memset(
            dst.trans_scalar + off_t * kEpsTransScalarW,
            0,
            rem_t * kEpsTransScalarW * sizeof(float)
        );
        std::memset(dst.trans_code + off_t * kEpsFixed, 0, rem_t * kEpsFixed * sizeof(i32));
        std::memset(
            dst.discard_exact + off_t * kEpsDiscardExactW,
            0,
            rem_t * kEpsDiscardExactW * sizeof(float)
        );
    }
}
}  // namespace detail
}  // namespace hydra3::tpu_ext
