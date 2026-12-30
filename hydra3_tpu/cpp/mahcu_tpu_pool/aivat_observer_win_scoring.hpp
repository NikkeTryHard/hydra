#pragma once

namespace hydra3::tpu_host {
using namespace mahcu;

namespace vr2_detail {

inline void AivatObservePostStepState::run_phase_b() noexcept {
    for (int p = 0; p < kPlayers; ++p) {
        const u64 m = pack_can_win_mask34(s.players.can_win[p]);
        seat_cw[p] = m;
        seat_fur[p] = (p != actor && m != 0ULL) ? is_furiten(s.players, p) : false;
    }
    actor_cw = seat_cw[actor];
    opp_nonfur_cw = 0ULL;
    any_opp_tp = false;
    for (int q = 0; q < kPlayers; ++q) {
        if (q == actor) {
            continue;
        }
        if (seat_cw[q] != 0ULL) {
            any_opp_tp = true;
            if (!seat_fur[q]) {
                opp_nonfur_cw |= seat_cw[q];
            }
        }
    }
    actor_rii = s.players.riichi[actor];

    // B) Exact MahJax yaku+fu scoring ONLY over active win/deal-in wait faces via TZCNT
    u64 win_cand_mask = (((sh0 == 0) ? actor_cw : 0ULL) | opp_nonfur_cw) & unseen_or_obs_mask;
    while (win_cand_mask != 0ULL) {
        const int f = std::countr_zero(win_cand_mask);
        win_cand_mask &= win_cand_mask - 1ULL;
        const int u_cnt = u_face[f];
        const bool is_obs = (f == obs_f);
        const float pf = static_cast<float>(u_cnt) * inv_n;
        const u64 fbit = 1ULL << static_cast<u32>(f);
        const bool is_ts_win = (sh0 == 0) && ((actor_cw & fbit) != 0ULL);

        if (is_ts_win) {
            const int bp = exact_yaku_bp_no_ura_cpu(
                tables,
                s,
                actor,
                pre_hand37,
                f,
                true,
                omote_dora34,
                s.players.riichi[actor],
                s.players.double_riichi[actor],
                s.players.ippatsu[actor],
                is_haitei
            );
            if (bp > 0) {
                i32 sc_w[4];
                apply_win_sc100_cpu(s.round.score, actor, actor, oya, honba_i, kyotaku_i, bp, sc_w);
                float u_v28[4] = {};
                if (do_v28) {
                    eval_v28_post_win_u4(
                        sc_w,
                        s.round.init_wind,
                        round_i,
                        oya,
                        actor == oya,
                        (actor == oya) ? (honba_i + 1) : 0,
                        0,
                        *v28_cfg,
                        u_v28
                    );
                }
                for (int hero = 0; hero < kPlayers; ++hero) {
                    const Util3 du = eval_score_util_cpu(
                        sc_w,
                        s.round.init_wind,
                        round_i,
                        oya,
                        actor == oya,
                        hero
                    );
                    const float d7 = du.u7d - base_u[hero].u7d;
                    const float dm_r = du.umr - base_u[hero].umr;
                    if (u_cnt > 0) {
                        exp_ts7[hero] += pf * d7;
                        exp_tsm[hero] += pf * dm_r;
                    }
                    if (is_obs) {
                        obs_ts7[hero] += d7;
                        obs_tsm[hero] += dm_r;
                    }
                    if (do_v28) {
                        const float dv = u_v28[hero] - base_vgrp[hero];
                        if (u_cnt > 0) {
                            exp_ts_v28[hero] += pf * dv;
                        }
                        if (is_obs) {
                            obs_ts_v28[hero] += dv;
                        }
                    }
                }
            }
        } else {
            // Compute exact Ron basic points lazily per waiting non-furiten opponent q != actor
            int ron_bp[4] = {-1, -1, -1, -1};
            i32 ron_sc[4][4] = {};
            float ron_v28[4][4] = {};
            bool ron_v28_ready[4] = {};
            int first_ron_q = -1;
            for (int off = 1; off <= 3; ++off) {
                const int q = (actor + off) & 3;
                if (!seat_fur[q] && ((seat_cw[q] & fbit) != 0ULL)) {
                    if (first_ron_q < 0) {
                        first_ron_q = q;
                    }
                    const int bp = exact_yaku_bp_no_ura_cpu(
                        tables,
                        s,
                        q,
                        s.players.hand_with_red[q],
                        f,
                        false,
                        omote_dora34,
                        s.players.riichi[q],
                        s.players.double_riichi[q],
                        s.players.ippatsu[q],
                        is_haitei
                    );
                    ron_bp[q] = bp;
                    if (bp > 0) {
                        apply_win_sc100_cpu(
                            s.round.score,
                            q,
                            actor,
                            oya,
                            honba_i,
                            kyotaku_i,
                            bp,
                            ron_sc[q]
                        );
                    }
                }
            }
            auto get_ron_v28 = [&](int sp, int hero) noexcept -> float {
                if (!ron_v28_ready[sp]) {
                    eval_v28_post_win_u4(
                        ron_sc[sp],
                        s.round.init_wind,
                        round_i,
                        oya,
                        sp == oya,
                        (sp == oya) ? (honba_i + 1) : 0,
                        0,
                        *v28_cfg,
                        ron_v28[sp]
                    );
                    ron_v28_ready[sp] = true;
                }
                return ron_v28[sp][hero] - base_vgrp[hero];
            };
            if (actor_rii && first_ron_q >= 0) {
                for (int hero = 0; hero < kPlayers; ++hero) {
                    const bool hero_waits = (hero != actor) && (ron_bp[hero] >= 0);
                    const int sp = hero_waits ? hero : first_ron_q;
                    if (ron_bp[sp] <= 0) {
                        continue;
                    }
                    const Util3 du = eval_score_util_cpu(
                        ron_sc[sp],
                        s.round.init_wind,
                        round_i,
                        oya,
                        sp == oya,
                        hero
                    );
                    const float d7 = du.u7d - base_u[hero].u7d;
                    const float dv = do_v28 ? get_ron_v28(sp, hero) : 0.0F;
                    if (actor == hero) {
                        if (u_cnt > 0) {
                            exp_fdi_s[hero] += pf * d7;
                            if (do_v28) {
                                exp_fdi_s_v28[hero] += pf * dv;
                            }
                        }
                        if (is_obs) {
                            obs_fdi_s[hero] += d7;
                            if (do_v28) {
                                obs_fdi_s_v28[hero] += dv;
                            }
                        }
                    } else if (hero_waits) {
                        if (u_cnt > 0) {
                            exp_fdi_h[hero] += pf * d7;
                            if (do_v28) {
                                exp_fdi_h_v28[hero] += pf * dv;
                            }
                        }
                        if (is_obs) {
                            obs_fdi_h[hero] += d7;
                            if (do_v28) {
                                obs_fdi_h_v28[hero] += dv;
                            }
                        }
                    } else {
                        if (u_cnt > 0) {
                            exp_fdi_o[hero] += pf * d7;
                            if (do_v28) {
                                exp_fdi_o_v28[hero] += pf * dv;
                            }
                        }
                        if (is_obs) {
                            obs_fdi_o[hero] += d7;
                            if (do_v28) {
                                obs_fdi_o_v28[hero] += dv;
                            }
                        }
                    }
                }
            } else if (!actor_rii) {
                for (int hero = 0; hero < kPlayers; ++hero) {
                    int sp = -1;
                    if (actor == hero && any_opp_tp && first_ron_q >= 0) {
                        sp = first_ron_q;
                    } else if (actor != hero && ron_bp[hero] >= 0) {
                        sp = hero;
                    }
                    if (sp < 0 || ron_bp[sp] <= 0) {
                        continue;
                    }
                    const Util3 du = eval_score_util_cpu(
                        ron_sc[sp],
                        s.round.init_wind,
                        round_i,
                        oya,
                        sp == oya,
                        hero
                    );
                    const float d7 = du.u7d - base_u[hero].u7d;
                    const float dv = do_v28 ? get_ron_v28(sp, hero) : 0.0F;
                    if (u_cnt > 0) {
                        exp_dng[hero] += pf * d7;
                        if (do_v28) {
                            exp_dng_v28[hero] += pf * dv;
                        }
                    }
                    if (is_obs) {
                        obs_dng[hero] += d7;
                        if (do_v28) {
                            obs_dng_v28[hero] += dv;
                        }
                    }
                }
            }
        }
    }
}

}  // namespace vr2_detail
}  // namespace hydra3::tpu_host
