#pragma once

namespace hydra3::tpu_ext {
namespace detail {

inline void eps_eval_win_facts(
    const EpsParsedState& ps,
    const mahcu::Tables& tables,
    const i8 dora_i8[34],
    bool is_tsumo,
    float win_exact[10],
    i32 win_cat[4]
) noexcept {
    for (int i = 0; i < 10; ++i) {
        win_exact[i] = 0.0F;
    }
    for (int i = 0; i < 4; ++i) {
        win_cat[i] = 0;
    }
    const int tile = static_cast<int>(ps.last_ev_tile);
    if (tile < 0 || tile >= 34) {
        return;
    }

    u8 h34[34];
    std::memcpy(h34, ps.hand, 34U);
    u8 hred = ps.hand_aka_mask;
    const int win_t37 =
        (ps.last_ev_aka != 0U && mahcu::is_five_type(tile)) ? mahcu::to_red(tile) : tile;
    if (is_tsumo) {
        if (h34[tile] > 0U) {
            --h34[tile];
        }
        if (ps.last_ev_aka != 0U) {
            const int s5 = suit_of_five(tile);
            if (s5 >= 0) {
                hred &= static_cast<u8>(~(1U << static_cast<u32>(s5)));
            }
        }
    }
    i8 h37_buf[37];
    hand34_to_h37_with_red(h34, hred, h37_buf);

    u16 melds_buf[4];
    bool closed = true;
    const int n_m = static_cast<int>(ps.meld_cnt);
    for (int i = 0; i < 4; ++i) {
        if (i < n_m) {
            melds_buf[i] = eps_meld_to_mahcu(
                ps.meld_kind[i],
                ps.meld_base[i],
                ps.meld_called[i],
                ps.meld_src[i],
                ps.meld_aka_src[i]
            );
            if (ps.meld_kind[i] != 3U) {
                closed = false;
            }
        } else {
            melds_buf[i] = mahcu::kEmptyMeld;
        }
    }

    const int seat_wind = (4 - static_cast<int>(ps.rel_dealer)) & 3;
    const int prev_wind = static_cast<int>(ps.round_wind);
    const int src_code = (ps.last_ev_kind == 3U && ps.last_kan_kind == 2U)
        ? 2
        : ((ps.last_ev_rinshan != 0U) ? 1 : ((ps.remaining_wall == 0U) ? 3 : 0));
    const bool first_draw = (ps.self_discards == 0U && ps.call_made == 0U);

    const mahcu::YakuValue yv = mahcu::yaku_evaluate(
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
    if (is_tsumo && first_draw && src_code != 1) {
        ++yakuman;
    }

    int han = 0;
    int fu = 0;
    int base = 0;
    if (yakuman > 0) {
        base = 8000 * yakuman;
    } else {
        int extra_ctx = 0;
        if (closed) {
            if (ps.self_riichi == 2U) {
                extra_ctx += 1;
            }
            if (ps.self_riichi != 0U && ps.self_ippatsu != 0U) {
                extra_ctx += 1;
            }
        }
        if (is_tsumo && src_code == 1) {
            extra_ctx += 1;
        }
        if (!is_tsumo && src_code == 2) {
            extra_ctx += 1;
        }
        if (src_code == 3) {
            extra_ctx += 1;
        }
        if (yv.has_yaku || extra_ctx > 0) {
            han = yv.fan + extra_ctx;
            fu = yv.fu;
            base = eps_normal_base(han, fu);
        }
    }

    int pao = -1;
    if (yakuman > 0) {
        u32 full_d0 = ps.hand[31] + ((!is_tsumo && tile == 31) ? 1U : 0U);
        u32 full_d1 = ps.hand[32] + ((!is_tsumo && tile == 32) ? 1U : 0U);
        u32 full_d2 = ps.hand[33] + ((!is_tsumo && tile == 33) ? 1U : 0U);
        u32 full_w0 = ps.hand[27] + ((!is_tsumo && tile == 27) ? 1U : 0U);
        u32 full_w1 = ps.hand[28] + ((!is_tsumo && tile == 28) ? 1U : 0U);
        u32 full_w2 = ps.hand[29] + ((!is_tsumo && tile == 29) ? 1U : 0U);
        u32 full_w3 = ps.hand[30] + ((!is_tsumo && tile == 30) ? 1U : 0U);
        int d_cnt = 0;
        int d_src = -1;
        int w_cnt = 0;
        int w_src = -1;
        for (int i = 0; i < n_m; ++i) {
            const int b = static_cast<int>(ps.meld_base[i]);
            const u32 add = (ps.meld_kind[i] == 1U) ? 3U : 4U;
            if (b == 31) {
                full_d0 += add;
            } else if (b == 32) {
                full_d1 += add;
            } else if (b == 33) {
                full_d2 += add;
            } else if (b == 27) {
                full_w0 += add;
            } else if (b == 28) {
                full_w1 += add;
            } else if (b == 29) {
                full_w2 += add;
            } else if (b == 30) {
                full_w3 += add;
            }
            if (b >= 31) {
                ++d_cnt;
                if (d_cnt == 3 && ps.meld_kind[i] != 3U) {
                    d_src = static_cast<int>(ps.meld_src[i]);
                }
            } else if (b >= 27) {
                ++w_cnt;
                if (w_cnt == 4 && ps.meld_kind[i] != 3U) {
                    w_src = static_cast<int>(ps.meld_src[i]);
                }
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
    int pay0 = 0;
    int pay1 = 0;
    int pay2 = 0;
    int pay3 = 0;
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
            if (pao == 1) {
                pay1 = -gain;
            } else if (pao == 2) {
                pay2 = -gain;
            } else if (pao == 3) {
                pay3 = -gain;
            }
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
            if (pao == 1) {
                pay1 -= pao_pay;
            } else if (pao == 2) {
                pay2 -= pao_pay;
            } else if (pao == 3) {
                pay3 -= pao_pay;
            }
            if (from_seat == 1) {
                pay1 -= f_pay;
            } else if (from_seat == 2) {
                pay2 -= f_pay;
            } else if (from_seat == 3) {
                pay3 -= f_pay;
            }
        } else {
            const int payer = (pao >= 0) ? pao : from_seat;
            if (payer == 1) {
                pay1 = -gain;
            } else if (payer == 2) {
                pay2 = -gain;
            } else if (payer == 3) {
                pay3 = -gain;
            }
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
    win_cat[2] = mahcu::clamp_int(yakuman, 0, 12);
    win_cat[3] = (ps.self_riichi != 0U) ? mahcu::clamp_int(static_cast<int>(ps.n_ind), 0, 5) : 0;
}

inline void eps_accum_wait_outcome(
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
    if (weight <= 0 || base <= 0) {
        return;
    }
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

inline void build_rel_codes_matrix(
    const i32 rel_attr[kEpsMaxSeq][kEpsRelAttrW],
    int valid_seq,
    int stride_seq,
    i16* rel_codes_out
) noexcept {
    const int s_lim = std::min(valid_seq, stride_seq);
    auto phase = [](int ev, int rk) noexcept -> int {
        return (rk > 0) ? (1 + ((ev >= rk) ? 1 : 0) + ((ev > rk) ? 1 : 0)) : 0;
    };
    const int e_plus_1 = rel_attr[0][2];

    for (int q = 0; q < s_lim; ++q) {
        const i32* aq = rel_attr[q];
        const int tq = (q == 0) ? 0 : ((q < 5) ? 1 : ((q < kEpsFixed) ? 2 : 3));
        const int oq = aq[1];
        i16* row_out =
            rel_codes_out + static_cast<std::size_t>(q) * static_cast<std::size_t>(stride_seq) * 2U;

        for (int k = 0; k < s_lim; ++k) {
            const i32* ak = rel_attr[k];
            const int tk = (k == 0) ? 0 : ((k < 5) ? 1 : ((k < kEpsFixed) ? 2 : 3));

            const int s0 = 4 * tq + tk;
            int s1 = 0;
            int s2 = 0;
            if (aq[0] > 0 && ak[0] > 0) {
                const int r = eps_tile_rel_23(aq[0] - 1, ak[0] - 1);
                if (r < 15) {
                    s1 = r + 1;
                } else {
                    s2 = r - 14;
                }
            }

            const int ok = ak[1];
            int s3 = 0;
            if (oq > 0 && ok > 0) {
                s3 = 1 + ((ok - oq + 4) & 3);
            } else if (oq == 0 && ok > 0) {
                s3 = 4 + ok;
            } else if (oq > 0 && ok == 0) {
                s3 = 8 + oq;
            }

            int s4 = 0;
            if (tk == 3) {
                const int after_last = (aq[4] > 0 && ak[2] > aq[4]) ? 1 : 0;
                s4 = 1 + phase(ak[2], ak[3]) + 4 * after_last;
            } else if (tq == 3 && tk == 1) {
                s4 = 9 + phase(aq[2], ak[3]);
            }

            int s5 = 0;
            if (tq == 3 && tk == 3) {
                const int d = ak[2] - aq[2];
                const int mag = (d < 0) ? -d : d;
                const int stp = ((mag >= 1) ? 1 : 0) + ((mag >= 2) ? 1 : 0) + ((mag >= 4) ? 1 : 0) +
                    ((mag >= 8) ? 1 : 0);
                const int sgn = (d > 0) ? 1 : ((d < 0) ? -1 : 0);
                s5 = 5 + sgn * stp;
            } else if (tq != 3 && tk == 3) {
                const int age = e_plus_1 - ak[2];
                s5 = 10 + ((age >= 5) ? 1 : 0) + ((age >= 9) ? 1 : 0) + ((age >= 17) ? 1 : 0);
            }

            int s6 = 0;
            if (tq == 3 && tk == 3) {
                const bool fwd = (aq[5] > 0 && aq[5] == ak[2]);
                const bool bwd = (!fwd && ak[5] > 0 && ak[5] == aq[2]);
                s6 = (fwd ? 1 : 0) + (bwd ? 2 : 0);
            } else if (tq == 1 && tk == 2 && oq >= 2) {
                s6 = 3 + ak[6 + (oq - 2)];
            } else if (tq == 2 && tk == 1 && ok >= 2) {
                s6 = 7 + aq[6 + (ok - 2)];
            }

            const u16 w0 = static_cast<u16>(
                (s0 & 0xF) | ((s1 & 0xF) << 4) | ((s2 & 0xF) << 8) | ((s3 & 0xF) << 12)
            );
            const u16 w1 = static_cast<u16>((s4 & 0xF) | ((s5 & 0xF) << 4) | ((s6 & 0xF) << 8));
            row_out[static_cast<std::size_t>(k) * 2U + 0U] = static_cast<i16>(w0);
            row_out[static_cast<std::size_t>(k) * 2U + 1U] = static_cast<i16>(w1);
        }
        if (s_lim < stride_seq) {
            std::memset(
                row_out + static_cast<std::size_t>(s_lim) * 2U,
                0,
                static_cast<std::size_t>(stride_seq - s_lim) * 2U * sizeof(i16)
            );
        }
    }
    if (s_lim < stride_seq) {
        std::memset(
            rel_codes_out +
                static_cast<std::size_t>(s_lim) * static_cast<std::size_t>(stride_seq) * 2U,
            0,
            static_cast<std::size_t>(stride_seq - s_lim) * static_cast<std::size_t>(stride_seq) *
                2U * sizeof(i16)
        );
    }
}
}  // namespace detail
}  // namespace hydra3::tpu_ext
