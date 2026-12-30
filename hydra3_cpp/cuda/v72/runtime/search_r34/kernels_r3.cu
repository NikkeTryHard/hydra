#include "v72_search_r34_detail.cuh"

namespace hydra3::v72 {

__global__ void __launch_bounds__(128, 6) v72_r3_unpack_bnet_worlds_kernel(UnpackBNetWorldsArgs a) {
    const int kw = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (kw >= a.num_worlds) {
        return;
    }
    const int src_kw = (a.perm_worlds != nullptr) ? a.perm_worlds[kw] : kw;
    const std::uint8_t* w4 = a.worlds_4x37 + static_cast<Sz>(src_kw) * 148U;
    if (tid < 102) {
        const int z = tid / 34;
        const int f = tid - z * 34;
        const int red_f = (f == 4) ? 34 : ((f == 13) ? 35 : ((f == 22) ? 36 : -1));
        std::uint8_t c = w4[z * 37 + f];
        if (red_f >= 0) {
            c = static_cast<std::uint8_t>(c + w4[z * 37 + red_f]);
        }
        a.opp_hands_3x34[static_cast<Sz>(kw) * 102U + static_cast<Sz>(tid)] = c;
    } else if (tid < 111) {
        const int idx = tid - 102;
        const int z = idx / 3;
        const int s = idx - z * 3;
        a.opp_aka_3x3[static_cast<Sz>(kw) * 9U + static_cast<Sz>(idx)] =
            (w4[z * 37 + 34 + s] > 0U) ? 1U : 0U;
    }
    if (tid < 34) {
        const int f = tid;
        const int red_f = (f == 4) ? 34 : ((f == 13) ? 35 : ((f == 22) ? 36 : -1));
        std::uint8_t c = w4[3 * 37 + f];
        if (red_f >= 0) {
            c = static_cast<std::uint8_t>(c + w4[3 * 37 + red_f]);
        }
        a.wall_bag_34[static_cast<Sz>(kw) * 34U + static_cast<Sz>(f)] = c;
    } else if (tid < 37) {
        const int s = tid - 34;
        a.wall_aka_3[static_cast<Sz>(kw) * 3U + static_cast<Sz>(s)] =
            (w4[3 * 37 + 34 + s] > 0U) ? 1U : 0U;
    } else if (tid == 37) {
        // Key world seed strictly by canonical original world index `src_kw` (never compacted slot).
        a.world_seeds[kw] = r4_sm64(
            a.base_seed ^ (static_cast<U64>(src_kw) * static_cast<U64>(0x9E3779B97F4A7C15ULL))
        );
    }
}

__global__ void __launch_bounds__(128, 2) v72_r3_apply_dealin_and_oorasu_kernel(R3AdjustArgs a) {
    __shared__ float s_q[kMaxAct];
    __shared__ float s_logpi[kMaxAct];
    __shared__ float s_logeq[kMaxAct];
    __shared__ std::uint8_t s_cert[kMaxAct];

    const int tid = static_cast<int>(threadIdx.x);
    const int A = (a.num_actions > kMaxAct) ? kMaxAct : a.num_actions;
    const V72OorasuState& oo = *a.oorasu;
    const mahcu::DealInTable34& di = *a.dealin;
    const bool is_oorasu = (oo.round_num >= 7U);
    const int hero = static_cast<int>(oo.hero_seat) & 3;
    const int dlr = static_cast<int>(oo.dealer) & 3;
    const int kyo_pts = static_cast<int>(oo.kyotaku) * 1000;
    const int honba_ron = static_cast<int>(oo.honba) * 300;
    const int honba_tsumo = static_cast<int>(oo.honba) * 100;

    if (tid < A) {
        const float qb = (a.q_base != nullptr) ? a.q_base[tid] : 0.0F;
        const float lg = (a.actor_logits != nullptr) ? a.actor_logits[tid] : 0.0F;
        s_logpi[tid] = lg;
        s_logeq[tid] = (a.eq_logits_opt != nullptr) ? a.eq_logits_opt[tid] : lg;
        const std::int8_t* d = a.desc_i8 + static_cast<Sz>(tid) * 16U;
        const int kind = static_cast<int>(d[mahcu::token_wire_detail::kActionKind]);
        const int face = static_cast<int>(d[mahcu::token_wire_detail::kActionPrimaryFace]);
        const int is_red =
            (static_cast<int>(d[mahcu::token_wire_detail::kActionPrimaryRed]) != 0) ? 1 : 0;

        std::uint8_t c_flag = 0U;
        if (a.enable_agari_certified) {
            if (kind == mahcu::token_wire_detail::kKindRon &&
                oo.ron_cert == static_cast<std::uint8_t>(AgariCert::CertTop)) {
                c_flag = static_cast<std::uint8_t>(AgariCert::CertTop);
            } else if (kind == mahcu::token_wire_detail::kKindTsumo) {
                if (oo.tsumo_cert == static_cast<std::uint8_t>(AgariCert::CertTop)) {
                    c_flag = static_cast<std::uint8_t>(AgariCert::CertTop);
                } else if (
                    oo.tsumo_cert == static_cast<std::uint8_t>(AgariCert::CertBottom) &&
                    oo.live_wall > 0U
                ) {
                    c_flag = static_cast<std::uint8_t>(AgariCert::CertBottom);
                }
            }
        }
        s_cert[tid] = c_flag;

        float q_adj = qb;
        const bool is_disc_like =
            (kind == mahcu::token_wire_detail::kKindDiscard ||
             kind == mahcu::token_wire_detail::kKindTsumogiri ||
             kind == mahcu::token_wire_detail::kKindRiichiDiscard);
        const bool is_ron_act = (kind == mahcu::token_wire_detail::kKindRon);
        const bool is_tsumo_act = (kind == mahcu::token_wire_detail::kKindTsumo);

        if (!is_oorasu) {
            // Non-Oorasu: Rao-Blackwellized analytical immediate deal-in risk adjustment
            if (is_disc_like && face >= 0 && face < 34) {
                const float p_ron = di.deal_in_prob[face];
                const int red_s = (face == 4) ? 0 : ((face == 13) ? 1 : ((face == 22) ? 2 : -1));
                const float e_pts = (is_red && red_s >= 0 && di.expected_ron_pts_red5[red_s] > 0.0F)
                    ? di.expected_ron_pts_red5[red_s]
                    : di.expected_ron_pts[face];
                // Convert expected Ron point loss into Tenhou utility scale (~1.0 / 25000 pts)
                const float risk_u = p_ron * (e_pts * (1.0F / 25000.0F));
                q_adj = qb - a.dealin_blend * risk_u;
            }
        } else {
            // Full South-4 / West Oorasu Exact pMCPA (zero-spill register-only Scores4)!
            const Scores4 base_sc{oo.scores[0], oo.scores[1], oo.scores[2], oo.scores[3]};
            const U32 iw_pack = static_cast<U32>(oo.init_wind[0] & 3U) |
                (static_cast<U32>(oo.init_wind[1] & 3U) << 8U) |
                (static_cast<U32>(oo.init_wind[2] & 3U) << 16U) |
                (static_cast<U32>(oo.init_wind[3] & 3U) << 24U);
            const float cur_u = rank_util_payoff(compute_rank_s4(base_sc, iw_pack, hero), a.payoff);
            const float cont_base = 0.5F * cur_u + 0.5F * qb;
            const bool has_ura_dist =
                (oo.hero_riichi != 0U) && (oo.num_ura_slots > 0U) && (oo.ura_hit_probs[0] > 0.0F);

            if (is_ron_act && oo.can_ron != 0U && oo.ron_target_seat < 4U) {
                auto eval_ron_pts = [&](int rpts) -> float {
                    Scores4 sc = base_sc;
                    const int pay = rpts + honba_ron;
                    add_s4(sc, static_cast<int>(oo.ron_target_seat), -pay);
                    add_s4(sc, hero, pay + kyo_pts);
                    const bool ends =
                        oorasu_game_ends_s4(sc, iw_pack, dlr, oo.round_num, hero == dlr);
                    const float tu = rank_util_payoff(compute_rank_s4(sc, iw_pack, hero), a.payoff);
                    return ends ? tu : (0.75F * tu + 0.25F * qb);
                };
                if (has_ura_dist && oo.ron_pts_by_ura[0] > 0) {
                    float ev = 0.0F;
                    for (int k = 0; k < 9; ++k) {
                        const float pk = oo.ura_hit_probs[k];
                        if (pk > 1.0e-7F) {
                            ev += pk * eval_ron_pts(oo.ron_pts_by_ura[k]);
                        }
                    }
                    q_adj = ev;
                } else {
                    q_adj = eval_ron_pts(oo.ron_pts);
                }
            } else if (is_tsumo_act && oo.can_tsumo != 0U) {
                auto eval_tsumo_bp = [&](int bp) -> float {
                    Scores4 sc = base_sc;
                    int gain = kyo_pts;
                    for (int p = 0; p < 4; ++p) {
                        if (p == hero) {
                            continue;
                        }
                        const int mult = (hero == dlr || p == dlr) ? 2 : 1;
                        const int pay = ceil100_hd(bp * mult) + honba_tsumo;
                        add_s4(sc, p, -pay);
                        gain += pay;
                    }
                    add_s4(sc, hero, gain);
                    const bool ends =
                        oorasu_game_ends_s4(sc, iw_pack, dlr, oo.round_num, hero == dlr);
                    const float tu = rank_util_payoff(compute_rank_s4(sc, iw_pack, hero), a.payoff);
                    return ends ? tu : (0.75F * tu + 0.25F * qb);
                };
                if (has_ura_dist && oo.tsumo_bp_by_ura[0] > 0) {
                    float ev = 0.0F;
                    for (int k = 0; k < 9; ++k) {
                        const float pk = oo.ura_hit_probs[k];
                        if (pk > 1.0e-7F) {
                            ev += pk * eval_tsumo_bp(oo.tsumo_bp_by_ura[k]);
                        }
                    }
                    q_adj = ev;
                } else {
                    q_adj = eval_tsumo_bp(oo.tsumo_basic_pts);
                }
            } else if (is_disc_like && face >= 0 && face < 34) {
                // Evaluate exact 4-seat Sashikomi & Deal-In terminal outcomes!
                // When compute_analytical_dealin_table_kernel ran with OorasuDealInSpec enabled,
                // every sampled world's single/double/triple Ron transfer, game-end condition,
                // and rank payoff were already evaluated INSIDE world k before averaging
                // (eliminating Jensen's inequality error from averaging points before rank!).
                const float p_any = fminf(1.0F, di.deal_in_prob[face]);
                const int red_s = (face == 4) ? 0 : ((face == 13) ? 1 : ((face == 22) ? 2 : -1));
                float dealin_ev = cont_base;
                if (di.oorasu_per_world_valid != 0U) {
                    const bool use_r5 = (is_red != 0 && red_s >= 0);
                    const U32 n_term = use_r5 ? di.oorasu_ron_term_worlds_red5[red_s]
                                              : di.oorasu_ron_term_worlds[face];
                    const U32 n_cont = use_r5 ? di.oorasu_ron_cont_worlds_red5[red_s]
                                              : di.oorasu_ron_cont_worlds[face];
                    const U32 n_ron = n_term + n_cont;
                    if (n_ron > 0U) {
                        const float u_term = use_r5 ? di.oorasu_ron_term_util_sum_red5[red_s]
                                                    : di.oorasu_ron_term_util_sum[face];
                        const float u_cont = use_r5 ? di.oorasu_ron_cont_util_sum_red5[red_s]
                                                    : di.oorasu_ron_cont_util_sum[face];
                        dealin_ev = (u_term + 0.65F * u_cont +
                                     0.35F * static_cast<float>(n_cont) * cont_base) /
                            static_cast<float>(n_ron);
                    }
                } else {
                    float p_sum = 0.0F;
                    float u_dealin = 0.0F;
                    for (int r = 0; r < 3; ++r) {
                        const float pr = di.opp_ron_prob[face][r];
                        if (pr <= 1.0e-6F) {
                            continue;
                        }
                        const int opp = (hero + 1 + r) & 3;
                        const float pts_f =
                            (is_red && red_s >= 0 && di.opp_ron_pts_red5[red_s][r] > 0.0F)
                            ? di.opp_ron_pts_red5[red_s][r]
                            : di.opp_ron_pts[face][r];
                        const int pay = static_cast<int>(pts_f + 0.5F) + honba_ron;
                        Scores4 sc = base_sc;
                        add_s4(sc, hero, -pay);
                        add_s4(sc, opp, pay + kyo_pts);
                        const bool ends =
                            oorasu_game_ends_s4(sc, iw_pack, dlr, oo.round_num, opp == dlr);
                        const float tu =
                            rank_util_payoff(compute_rank_s4(sc, iw_pack, hero), a.payoff);
                        u_dealin += pr * (ends ? tu : (0.65F * tu + 0.35F * cont_base));
                        p_sum += pr;
                    }
                    dealin_ev = (p_sum > 1.0e-6F) ? (u_dealin / p_sum) : cont_base;
                }

                // Continuation if no Ron: exact static Ryukyoku Keiten oracle applies ONLY at
                // haitei (live_wall == 0), conditioned on NO opponent winning on this discard!
                // Bug 3C: for Riichi discards in Oorasu, a non-Ronned Riichi is accepted and
                // deducts the 1,000-pt stick from Hero (while a Ronned Riichi on the Deal-In
                // branch above does NOT pay the 1k stick and keeps `base_sc`).
                const bool is_riichi_disc = (kind == mahcu::token_wire_detail::kKindRiichiDiscard);
                Scores4 safe_sc = base_sc;
                float safe_cont_base = cont_base;
                if (is_riichi_disc) {
                    add_s4(safe_sc, hero, -1000);
                    const float riichi_cur_u =
                        rank_util_payoff(compute_rank_s4(safe_sc, iw_pack, hero), a.payoff);
                    safe_cont_base = 0.5F * riichi_cur_u + 0.5F * qb;
                }
                float safe_ev = safe_cont_base;
                if (oo.live_wall == 0U) {
                    const bool h_ten = (oo.disc_keeps_tenpai[face] != 0U);
                    const float wtot = fmaxf(1.0F, static_cast<float>(di.world_count));
                    U32 cond_sum = 0U;
                    U32 joint_sum = 0U;
                    for (int mask = 0; mask < 8; ++mask) {
                        cond_sum += di.cond_no_ron_tenpai_mask_worlds[face][mask];
                        joint_sum += di.joint_tenpai_mask_worlds[mask];
                    }
                    const float pt0 = static_cast<float>(di.tenpai_opp_worlds[0]) / wtot;
                    const float pt1 = static_cast<float>(di.tenpai_opp_worlds[1]) / wtot;
                    const float pt2 = static_cast<float>(di.tenpai_opp_worlds[2]) / wtot;
                    // Exact expected value over all 8 opponent tenpai bitmasks conditioned on
                    // nobody Ronning `face` (including furiten opponents, who still receive
                    // tenpai payments at Ryukyoku!). Falls back to unconditional joint / marginals
                    // only in synthetic direct unit tests that omit conditional counts.
                    float ryu_u = 0.0F;
                    for (int mask = 0; mask < 8; ++mask) {
                        const float pm = (cond_sum > 0U)
                            ? (static_cast<float>(di.cond_no_ron_tenpai_mask_worlds[face][mask]) /
                               static_cast<float>(cond_sum))
                            : ((joint_sum > 0U)
                                   ? (static_cast<float>(di.joint_tenpai_mask_worlds[mask]) /
                                      static_cast<float>(joint_sum))
                                   : (((mask & 1) ? pt0 : (1.0F - pt0)) *
                                      ((mask & 2) ? pt1 : (1.0F - pt1)) *
                                      ((mask & 4) ? pt2 : (1.0F - pt2))));
                        if (pm <= 1.0e-7F) {
                            continue;
                        }
                        int full_m = (h_ten ? (1 << hero) : 0);
                        for (int r = 0; r < 3; ++r) {
                            if ((mask >> r) & 1) {
                                full_m |= (1 << ((hero + 1 + r) & 3));
                            }
                        }
                        const int n_ten = __popc(static_cast<U32>(full_m));
                        Scores4 sc = safe_sc;
                        if (n_ten > 0 && n_ten < 4) {
                            const int gain = 3000 / n_ten;
                            const int loss = 3000 / (4 - n_ten);
                            sc.s0 += ((full_m & 1) != 0) ? gain : -loss;
                            sc.s1 += ((full_m & 2) != 0) ? gain : -loss;
                            sc.s2 += ((full_m & 4) != 0) ? gain : -loss;
                            sc.s3 += ((full_m & 8) != 0) ? gain : -loss;
                        }
                        const bool dlr_ten = (((full_m >> dlr) & 1) != 0);
                        const bool ends =
                            oorasu_game_ends_s4(sc, iw_pack, dlr, oo.round_num, dlr_ten);
                        const float tu =
                            rank_util_payoff(compute_rank_s4(sc, iw_pack, hero), a.payoff);
                        ryu_u += pm * (ends ? tu : (0.70F * tu + 0.30F * safe_cont_base));
                    }
                    safe_ev = ryu_u;
                }
                q_adj = p_any * dealin_ev + (1.0F - p_any) * safe_ev;
            } else {
                // Pass / Call in Oorasu: preserve exact continuation EV
                q_adj = cont_base;
            }
        }
        s_q[tid] = q_adj;
        a.q_r3_out[tid] = q_adj;
    }
    __syncthreads();

    if (tid == 0) {
        int cert_top_i = -1;
        int cert_bot_i = -1;
        for (int i = 0; i < A; ++i) {
            if (s_cert[i] == static_cast<std::uint8_t>(AgariCert::CertTop) && cert_top_i < 0) {
                cert_top_i = i;
            }
            if (s_cert[i] == static_cast<std::uint8_t>(AgariCert::CertBottom) && cert_bot_i < 0) {
                cert_bot_i = i;
            }
        }
        if (cert_top_i >= 0) {
            for (int i = 0; i < A; ++i) {
                a.sigma_r3_out[i] = (i == cert_top_i) ? 1.0F : 0.0F;
            }
            const int best_mahcu =
                (a.desc_i8 != nullptr) ? static_cast<int>(a.desc_i8[cert_top_i * 16]) : cert_top_i;
            a.meta4_out[0] = static_cast<float>(cert_top_i);
            a.meta4_out[1] = static_cast<float>(best_mahcu);
            a.meta4_out[2] = s_q[cert_top_i];
            a.meta4_out[3] = is_oorasu ? 1.0F : 0.0F;
            return;
        }
        const int suppress_i = (A >= 2) ? cert_bot_i : -1;

        float mp = s_logpi[0];
        float me = s_logeq[0];
        for (int i = 1; i < A; ++i) {
            mp = fmaxf(mp, s_logpi[i]);
            me = fmaxf(me, s_logeq[i]);
        }
        float sp = 0.0F;
        float se = 0.0F;
        for (int i = 0; i < A; ++i) {
            sp += expf(s_logpi[i] - mp);
            se += expf(s_logeq[i] - me);
        }
        const float lzp = mp + logf(fmaxf(sp, 1.0e-30F));
        const float lze = me + logf(fmaxf(se, 1.0e-30F));

        const float eff_tau = (is_oorasu && a.oorasu_tau >= 0.0F) ? a.oorasu_tau : a.tau;
        const float eff_beta = (is_oorasu && a.oorasu_tau == 0.0F) ? 0.0F : fmaxf(0.0F, a.beta);
        const float tb = eff_tau + eff_beta;
        const bool use_reg = (tb > 1.0e-5F);
        const float w_pi = use_reg ? (eff_tau / tb) : 0.0F;
        const float w_eq = use_reg ? (eff_beta / tb) : 0.0F;
        const float inv_tb = use_reg ? (1.0F / tb) : 0.0F;

        float mx = -1.0e30F;
        int best_i = (suppress_i == 0) ? 1 : 0;
        for (int i = 0; i < A; ++i) {
            if (i == suppress_i) {
                continue;
            }
            const float sc = use_reg
                ? (w_pi * (s_logpi[i] - lzp) + w_eq * (s_logeq[i] - lze) + s_q[i] * inv_tb)
                : s_q[i];
            if (sc > mx) {
                mx = sc;
                best_i = i;
            }
        }
        float sm = 0.0F;
        for (int i = 0; i < A; ++i) {
            if (i == suppress_i) {
                a.sigma_r3_out[i] = 0.0F;
                continue;
            }
            const float sc = use_reg
                ? (w_pi * (s_logpi[i] - lzp) + w_eq * (s_logeq[i] - lze) + s_q[i] * inv_tb)
                : (s_q[i] * 100.0F);
            const float m_use = use_reg ? mx : (mx * 100.0F);
            const float e = expf(fmaxf(-60.0F, sc - m_use));
            a.sigma_r3_out[i] = e;
            sm += e;
        }
        const float inv_sm = 1.0F / fmaxf(sm, 1.0e-30F);
        for (int i = 0; i < A; ++i) {
            a.sigma_r3_out[i] *= inv_sm;
        }
        const float v_god = use_reg ? (tb * (mx + logf(fmaxf(sm, 1.0e-30F)))) : s_q[best_i];
        const int best_mahcu =
            (a.desc_i8 != nullptr) ? static_cast<int>(a.desc_i8[best_i * 16]) : best_i;
        a.meta4_out[0] = static_cast<float>(best_i);
        a.meta4_out[1] = static_cast<float>(best_mahcu);
        a.meta4_out[2] = v_god;
        a.meta4_out[3] = is_oorasu ? 1.0F : 0.0F;
    }
}

}  // namespace hydra3::v72
