#pragma once

#include "belief_open_tpl_cands.hpp"

namespace hydra3::tpu_host {
namespace belief_detail {

inline void sample_one_conserved_world_raw(
    const BeliefGameMeta& meta,
    const float* b1_4x37,
    const float* b2_3x34,
    u64 seed,
    int kw,
    bool is_def,
    float def_inv_t,
    float b2_logit_bias,
    u8 w4[4][37],
    i8* sampled_waits_3_opt = nullptr,
    const Tables* tables_opt = nullptr,
    bool constructive_tenpai = false,
    bool b2_is_nwm = false,
    const State* root_opt = nullptr,
    const RuleConfig* rules_opt = nullptr,
    u8* out_constructed_mask = nullptr
) noexcept {
    u64 rng =
        splitmix64(splitmix64(seed) ^ splitmix64(static_cast<u64>(kw) * 0x9E3779B97F4A7C15ULL));
    const float inv_t = is_def ? def_inv_t : 1.0F;
    const bool pow_b1 = is_def && (inv_t != 1.0F);
    const bool use_hoisted_b1 = (!is_def && b1_4x37 != nullptr && meta.has_hoisted_log_b1);
    const bool use_hoisted_b2 =
        (b2_3x34 != nullptr && meta.has_hoisted_b2_cal &&
         meta.hoisted_b2_logit_bias == b2_logit_bias && meta.hoisted_b2_is_nwm == b2_is_nwm);
    int ru[37], rc[4];
    std::memcpy(ru, meta.unseen_37, sizeof(ru));
    std::memcpy(rc, meta.zone_sz, sizeof(rc));
    std::memset(w4, 0, 148U);
    float wb1[4][37];
    if (use_hoisted_b1) {
        std::memcpy(wb1, meta.wb1_base, sizeof(wb1));
    } else {
        for (int z = 0; z < 4; ++z) {
            if (b1_4x37 == nullptr) {
                for (int t = 0; t < 37; ++t) {
                    wb1[z][t] = 1.0F;
                }
            } else {
                const float* b1_row = b1_4x37 + static_cast<std::size_t>(z) * 37U;
                if (!pow_b1) {
                    for (int t = 0; t < 37; ++t) {
                        wb1[z][t] =
                            std::isfinite(b1_row[t]) ? std::max(b1_row[t], 1.0e-12F) : 1.0e-6F;
                    }
                } else {
                    for (int t = 0; t < 37; ++t) {
                        const float p_safe =
                            std::isfinite(b1_row[t]) ? std::max(b1_row[t], 1.0e-12F) : 1.0e-6F;
                        const float pv = std::pow(p_safe, inv_t);
                        wb1[z][t] = (std::isfinite(pv) && pv > 1.0e-12F) ? pv : 1.0e-12F;
                    }
                }
            }
        }
    }
    bool ru_dirty = false;
    u8 constructed_mask = 0U;
    auto take_f = [&](int z, int f) {
        const int rf = red_slot(f), cb = ru[f], cr = (rf >= 0) ? ru[rf] : 0;
        if (rc[z] <= 0 || cb + cr <= 0) {
            return;
        }
        const float wb_p = static_cast<float>(cb) * wb1[z][f];
        const float wr_p = (rf >= 0) ? (static_cast<float>(cr) * wb1[z][rf]) : 0.0F;
        const float wtot = wb_p + wr_p;
        const int t =
            (cr > 0 &&
             (cb == 0 ||
              ((std::isfinite(wtot) && wtot > 0.0F)
                   ? (rng_u01(rng) * wtot < wr_p)
                   : (rng_u01(rng) * static_cast<float>(cb + cr) < static_cast<float>(cr)))))
            ? rf
            : f;
        --ru[t];
        --rc[z];
        ++w4[z][t];
        ru_dirty = true;
    };
    int zord[3] = {0, 1, 2};
    for (int i = 2; i > 0; --i) {
        rng = splitmix64(rng);
        std::swap(zord[i], zord[static_cast<int>(rng % static_cast<u64>(i + 1))]);
    }
    for (int o : zord) {
        const bool is_r = ((meta.riichi_mask >> o) & 1) != 0;
        if (!is_r && b2_3x34 == nullptr) {
            continue;
        }
        float b2_cal_local[34] = {};
        const float* b2_cal_ptr = b2_cal_local;
        float p_b2_tenpai = 0.0F;
        if (b2_3x34 != nullptr) {
            if (use_hoisted_b2) {
                b2_cal_ptr = meta.b2_cal[o];
                p_b2_tenpai = meta.p_b2_tenpai[o];
            } else {
                p_b2_tenpai = compute_b2_cal_row(
                    b2_3x34 + static_cast<std::size_t>(o) * 34U,
                    b2_logit_bias,
                    b2_cal_local,
                    b2_is_nwm
                );
            }
        }
        if (!is_r) {
            float p_tenpai_eff = 0.0F;
            if (b2_is_nwm) {
                p_tenpai_eff = is_def ? std::min(0.95F, 1.25F * p_b2_tenpai) : p_b2_tenpai;
            } else {
                const int m = clamp_int(meta.opp_melds[o], 0, 4);
                if (m < 1 && p_b2_tenpai < 0.08F) {
                    continue;
                }
                p_tenpai_eff =
                    compute_non_riichi_tenpai_prob(m, meta.opp_disc_cnt[o], p_b2_tenpai, is_def);
            }
            if (non_riichi_tenpai_u01(seed, kw, o) >= p_tenpai_eff) {
                continue;
            }
        }
        float wp_local[34] = {};
        const float* wp_ptr = wp_local;
        float wsum = 0.0F;
        int first_ok = -1;
        if (!is_def && use_hoisted_b2) {
            wp_ptr = meta.wp_base[o];
            wsum = meta.wp_base_sum[o];
            first_ok = meta.wp_first_ok[o];
        } else {
            for (int f = 0; f < 34; ++f) {
                if (((meta.genb[o] >> static_cast<u32>(f)) & 1ULL) == 0ULL) {
                    first_ok = (first_ok < 0) ? f : first_ok;
                    const float raw_w = (b2_3x34 != nullptr) ? b2_cal_ptr[f] : 1.0F;
                    wp_local[f] = is_def ? (pow_b1 ? std::pow(std::max(raw_w, 1.0e-5F), inv_t)
                                                   : std::max(raw_w, 1.0e-5F))
                                         : raw_w;
                    wsum += wp_local[f];
                }
            }
        }
        // Constructive direct tenpai: Riichi seats use unrestricted constructive
        // tenpai; non-Riichi open/Dama seats use 10-template yaku-aware
        // constructive tenpai when root/rules/tables are available, falling back
        // seamlessly to Sinkhorn + refine_non_riichi_shanten_swar.
        if (constructive_tenpai && is_r) {
            const float* pre_bf = (use_hoisted_b1 && !ru_dirty && meta.open_tpl_cache[o].valid)
                ? meta.open_tpl_cache[o].bf
                : nullptr;
            int cwf = -1;
            if (sample_constructive_tenpai_hand(
                    tables_opt,
                    rc[o],
                    meta.genb[o],
                    wb1[o],
                    wp_ptr,
                    ru,
                    w4[o],
                    rng,
                    cwf,
                    ConstructiveFilter{},
                    nullptr,
                    nullptr,
                    -1,
                    false,
                    pre_bf
                )) {
                rc[o] = 0;
                ru_dirty = true;
                if (tables_opt != nullptr) {
                    constructed_mask |= static_cast<u8>(1U << static_cast<u32>(o));
                }
                if (sampled_waits_3_opt != nullptr) {
                    sampled_waits_3_opt[o] = static_cast<i8>(cwf);
                }
                continue;
            }
        } else if (
            constructive_tenpai && !is_r && tables_opt != nullptr && root_opt != nullptr &&
            rules_opt != nullptr
        ) {
            const int opp_abs = (static_cast<int>(root_opt->current_player) + 1 + o) & 3;
            OpenTplHoistCtx hoist_ctx{};
            const OpenTplHoistCtx* hoist_ptr = nullptr;
            if (use_hoisted_b1 || (!is_def && use_hoisted_b2)) {
                if (use_hoisted_b1) {
                    hoist_ctx.b1_cache = &meta.open_tpl_cache[o];
                    hoist_ctx.unseen_av34 = meta.unseen_av34;
                    hoist_ctx.unseen_n_av3 = meta.unseen_n_av3;
                    hoist_ctx.ru_matches_root = !ru_dirty;
                }
                if (!is_def && use_hoisted_b2) {
                    hoist_ctx.inv_tot_m2 = meta.open_inv_tot_m2[o];
                }
                hoist_ptr = &hoist_ctx;
            }
            int cwf = -1;
            if (sample_open_yaku_constructive_tenpai(
                    tables_opt,
                    *root_opt,
                    *rules_opt,
                    opp_abs,
                    meta.opp_yaku[o],
                    rc[o],
                    meta.genb[o],
                    wb1[o],
                    wp_ptr,
                    ru,
                    w4[o],
                    rng,
                    cwf,
                    hoist_ptr
                )) {
                rc[o] = 0;
                ru_dirty = true;
                constructed_mask |= static_cast<u8>(1U << static_cast<u32>(o));
                if (sampled_waits_3_opt != nullptr) {
                    sampled_waits_3_opt[o] = static_cast<i8>(cwf);
                }
                continue;
            }
        }
        int wf = is_r ? first_ok : -1;
        if (wsum > 1.0e-8F) {
            float u = rng_u01(rng) * wsum;
            for (int f = 0; f < 34; ++f) {
                if (wp_ptr[f] > 0.0F) {
                    wf = f;
                    if ((u -= wp_ptr[f]) <= 0.0F) {
                        break;
                    }
                }
            }
        }
        if (wf < 0) {
            continue;
        }
        if (sampled_waits_3_opt != nullptr) {
            sampled_waits_3_opt[o] = static_cast<i8>(wf);
        }
        auto av = [&](int f) {
            const int rf = red_slot(f);
            return ru[f] + ((rf >= 0) ? ru[rf] : 0);
        };
        if (wf < 27 && rc[o] >= 2) {
            const int rk = wf % 9;
            int c1[4], c2[4], nc = 0;
            float cs[4], ct = 0.0F;
            auto wb1_face = [&](int z, int f) noexcept -> float {
                const int rf = red_slot(f);
                if (rf >= 0) {
                    const int cb = ru[f];
                    const int cr = ru[rf];
                    if (cb + cr > 0) {
                        return (static_cast<float>(cb) * wb1[z][f] +
                                static_cast<float>(cr) * wb1[z][rf]) /
                            static_cast<float>(cb + cr);
                    }
                }
                return wb1[z][f];
            };
            auto add = [&](int a, int b) {
                if ((a == b) ? (av(a) >= 2) : (av(a) >= 1 && av(b) >= 1)) {
                    c1[nc] = a;
                    c2[nc] = b;
                    cs[nc] = wb1_face(o, a) * wb1_face(o, b);
                    ct += cs[nc++];
                }
            };
            if (rk >= 2) {
                add(wf - 2, wf - 1);
            }
            if (rk <= 6) {
                add(wf + 1, wf + 2);
            }
            if (rk >= 1 && rk <= 7) {
                add(wf - 1, wf + 1);
            }
            add(wf, wf);
            if (nc > 0) {
                float u = rng_u01(rng) * ct;
                int pk = nc - 1;
                for (int i = 0; i < nc; ++i) {
                    if ((u -= cs[i]) <= 0.0F) {
                        pk = i;
                        break;
                    }
                }
                take_f(o, c1[pk]);
                take_f(o, c2[pk]);
            }
            if (rk >= 1) {
                wb1[o][wf - 1] *= 1.8F;
                if (const int rf = red_slot(wf - 1); rf >= 0) {
                    wb1[o][rf] *= 1.8F;
                }
            }
            if (rk <= 7) {
                wb1[o][wf + 1] *= 1.8F;
                if (const int rf = red_slot(wf + 1); rf >= 0) {
                    wb1[o][rf] *= 1.8F;
                }
            }
        } else if (rc[o] >= 1 && av(wf) >= 1) {
            take_f(o, wf);
            if (wf >= 27) {
                wb1[o][wf] *= 2.0F;
            }
        }
    }
    if (out_constructed_mask != nullptr) {
        *out_constructed_mask = constructed_mask;
    }
    if (rc[0] <= 0 && rc[1] <= 0 && rc[2] <= 0) {
        int ru_tot = 0;
        for (int t = 0; t < 37; ++t) {
            ru_tot += (ru[t] > 0) ? ru[t] : 0;
        }
        if (rc[3] >= ru_tot) {
            for (int t = 0; t < 37; ++t) {
                if (ru[t] > 0) {
                    w4[3][t] = static_cast<u8>(static_cast<int>(w4[3][t]) + ru[t]);
                }
            }
            return;
        }
    }
    float q[4][37], irc[4];
    sinkhorn_6_4x37(ru, rc, wb1, q);
    for (int z = 0; z < 4; ++z) {
        irc[z] = 1.0F / std::max(1.0F, static_cast<float>(rc[z]));
    }
    u8 tord[37];
    for (int t = 0; t < 37; ++t) {
        tord[t] = static_cast<u8>(t);
    }
    for (int i = 36; i > 0; --i) {
        rng = splitmix64(rng);
        std::swap(tord[i], tord[static_cast<int>(rng % static_cast<u64>(i + 1))]);
    }
    for (u8 t : tord) {
        for (int cp = 0; cp < ru[t]; ++cp) {
            float wz[4], tot = 0.0F;
            for (int z = 0; z < 4; ++z) {
                wz[z] = (rc[z] > 0) ? (static_cast<float>(rc[z]) * q[z][t] * irc[z]) : 0.0F;
                tot += wz[z];
            }
            int pk = -1;
            if (tot > 0.0F) {
                float u = rng_u01(rng) * tot;
                for (int z = 0; z < 4; ++z) {
                    if (wz[z] > 0.0F) {
                        pk = z;
                        if ((u -= wz[z]) <= 0.0F) {
                            break;
                        }
                    }
                }
            }
            if (pk < 0 || rc[pk] <= 0) {
                pk = -1;
                for (int z = 3; z >= 0; --z) {
                    if (rc[z] > 0) {
                        pk = z;
                        break;
                    }
                }
            }
            if (pk >= 0) {
                ++w4[pk][t];
                --rc[pk];
            }
        }
    }
}

}  // namespace belief_detail
}  // namespace hydra3::tpu_host
