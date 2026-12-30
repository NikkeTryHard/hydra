#pragma once

#include "belief_open_tpl_core.hpp"

namespace hydra3::tpu_host {
namespace belief_detail {

inline void add_open_seq_set_cands(OpenTplBuilder& b, const int f0_list[3], int km) noexcept {
    if (3 * km <= b.rc_o - 1) {
        bool ok = true;
        float lp = 0.0F;
        ConstructiveFilter f{};
        f.allow_chiitoi = false;
        for (int i = 0; i < km && ok; ++i) {
            const int f0 = f0_list[i];
            for (int d = 0; d < 3; ++d) {
                if (b.av[f0 + d] < 1) {
                    ok = false;
                    break;
                }
                f.forced_cnt[f0 + d] = 1U;
                lp += b.log_bf[f0 + d];
            }
        }
        if (ok) {
            const float gbf = std::exp(lp / static_cast<float>(3 * km));
            open_tpl_push(b, f, std::pow(0.45F, static_cast<float>(km)) * gbf);
        }
    }
    if (3 * km - 1 <= b.rc_o - 2) {
        int n_zero = 0;
        for (int i = 0; i < km; ++i) {
            const int f0 = f0_list[i];
            n_zero +=
                (b.av[f0] < 1 ? 1 : 0) + (b.av[f0 + 1] < 1 ? 1 : 0) + (b.av[f0 + 2] < 1 ? 1 : 0);
        }
        if (n_zero <= 1) {
            u64 miss_mask = 0ULL;
            float sc_sum = 0.0F;
            for (int wi = 0; wi < km; ++wi) {
                const int wf0 = f0_list[wi];
                for (int wd = 0; wd < 3; ++wd) {
                    const int w_miss = wf0 + wd;
                    if ((n_zero == 1 && b.av[w_miss] >= 1) ||
                        !open_tpl_seq_wait_clean(b.genb_o, wf0, wd)) {
                        continue;
                    }
                    bool ok = true;
                    float lp = 0.0F;
                    for (int i = 0; i < km && ok; ++i) {
                        const int f0 = f0_list[i];
                        for (int d = 0; d < 3; ++d) {
                            const int face = f0 + d;
                            if (face == w_miss) {
                                continue;
                            }
                            if (b.av[face] < 1) {
                                ok = false;
                                break;
                            }
                            lp += b.log_bf[face];
                        }
                    }
                    if (!ok) {
                        continue;
                    }
                    const float gbf = std::exp(lp / static_cast<float>(3 * km - 1));
                    const float wp_safe =
                        std::isfinite(b.wp_34[w_miss]) ? std::max(b.wp_34[w_miss], 0.0F) : 0.0F;
                    const float sc = gbf * (0.15F + 2.0F * wp_safe * b.inv_tot_m2);
                    if (sc > 0.0F && std::isfinite(sc)) {
                        sc_sum += sc;
                        miss_mask |= 1ULL << static_cast<u32>(w_miss);
                    }
                }
            }
            if (miss_mask != 0ULL && sc_sum > 0.0F) {
                ConstructiveFilter f{};
                f.allow_chiitoi = false;
                for (int i = 0; i < km; ++i) {
                    const int f0 = f0_list[i];
                    for (int d = 0; d < 3; ++d) {
                        f.forced_cnt[f0 + d] = 1U;
                    }
                }
                open_tpl_push(
                    b,
                    f,
                    std::pow(0.42F, static_cast<float>(km)) * sc_sum,
                    miss_mask,
                    static_cast<u8>(3 * km - 1)
                );
            }
        }
    }
}

inline void add_open_ittsuu_and_sanshoku_chi_cands(
    OpenTplBuilder& b,
    const OpenYakuMeta& oy
) noexcept {
    if (b.rc_o < 4) {
        return;
    }
    // T8a / T8b: Ittsuu(s) (Pure Straight).
    for (int s = 0; s < 3; ++s) {
        int f0_list[3] = {};
        int km = 0;
        for (int blk = 0; blk <= 6; blk += 3) {
            if (((oy.open_chow_mask >> static_cast<u32>(9 * s + blk)) & 1U) == 0U) {
                f0_list[km++] = 9 * s + blk;
            }
        }
        if (km > 0) {
            add_open_seq_set_cands(b, f0_list, km);
        }
    }
    // T9a / T9b: Sanshoku-Chi(r) (1 <= |need_s| <= 3; km == 3 requires rc_o >=
    // 10).
    if (oy.open_chow_mask != 0U || b.rc_o >= 10) {
        for (int r = 0; r < 7; ++r) {
            int f0_list[3] = {};
            int km = 0;
            for (int s = 0; s < 3; ++s) {
                if (((oy.open_chow_mask >> static_cast<u32>(9 * s + r)) & 1U) == 0U) {
                    f0_list[km++] = 9 * s + r;
                }
            }
            if (km >= 1 && (km <= 2 || b.rc_o >= 10)) {
                add_open_seq_set_cands(b, f0_list, km);
            }
        }
    }
}

inline void add_open_sanshoku_pon_cands(OpenTplBuilder& b, const OpenYakuMeta& oy) noexcept {
    if (b.rc_o < 4 || (oy.open_pung_mask == 0U && b.rc_o < 10)) {
        return;
    }
    for (int r = 0; r < 9; ++r) {
        int miss_s[3] = {};
        int km = 0;
        for (int s = 0; s < 3; ++s) {
            if (((oy.open_pung_mask >> static_cast<u32>(9 * s + r)) & 1U) == 0U) {
                miss_s[km++] = s;
            }
        }
        if (km < 1 || (km == 3 && b.rc_o < 10)) {
            continue;
        }
        if (3 * km <= b.rc_o - 1) {
            bool ok = true;
            float lp = 0.0F;
            ConstructiveFilter f{};
            f.allow_chiitoi = false;
            for (int i = 0; i < km; ++i) {
                const int face = 9 * miss_s[i] + r;
                if (b.av[face] < 3) {
                    ok = false;
                    break;
                }
                f.forced_cnt[face] = 3U;
                lp += b.log_bf[face];
            }
            if (ok) {
                const float gbf = std::exp(lp / static_cast<float>(km));
                open_tpl_push(b, f, std::pow(0.40F, static_cast<float>(km)) * gbf);
            }
        }
        if (3 * km - 1 <= b.rc_o - 2 && b.n_nf_av2 >= 2) {
            int n_lt3 = 0;
            for (int i = 0; i < km; ++i) {
                if (b.av[9 * miss_s[i] + r] < 3) {
                    ++n_lt3;
                }
            }
            if (n_lt3 <= 1) {
                u64 miss_mask = 0ULL;
                float sc_sum = 0.0F;
                for (int wi = 0; wi < km; ++wi) {
                    const int w_miss = 9 * miss_s[wi] + r;
                    if ((n_lt3 == 1 && b.av[w_miss] >= 3) ||
                        ((b.genb_o >> static_cast<u32>(w_miss)) & 1ULL) != 0ULL ||
                        b.av[w_miss] < 2) {
                        continue;
                    }
                    bool ok = true;
                    float lp = b.log_bf[w_miss];
                    for (int i = 0; i < km; ++i) {
                        if (i == wi) {
                            continue;
                        }
                        const int face = 9 * miss_s[i] + r;
                        if (b.av[face] < 3) {
                            ok = false;
                            break;
                        }
                        lp += b.log_bf[face];
                    }
                    if (!ok) {
                        continue;
                    }
                    const float gbf = std::exp(lp / static_cast<float>(km));
                    const float wp_safe =
                        std::isfinite(b.wp_34[w_miss]) ? std::max(b.wp_34[w_miss], 0.0F) : 0.0F;
                    const float sc = gbf * (0.15F + 2.0F * wp_safe * b.inv_tot_m2);
                    if (sc > 0.0F && std::isfinite(sc)) {
                        sc_sum += sc;
                        miss_mask |= 1ULL << static_cast<u32>(w_miss);
                    }
                }
                if (miss_mask != 0ULL && sc_sum > 0.0F) {
                    ConstructiveFilter f{};
                    f.allow_chiitoi = false;
                    for (int i = 0; i < km; ++i) {
                        f.forced_cnt[9 * miss_s[i] + r] = 3U;
                    }
                    open_tpl_push(
                        b,
                        f,
                        std::pow(0.38F, static_cast<float>(km)) * sc_sum,
                        miss_mask,
                        1U
                    );
                }
            }
        }
    }
}

inline int open_tpl_sample_miss_face(
    const OpenTplBuilder& b,
    OpenTplCand& c,
    float& tot_w,
    u64& rng
) noexcept {
    if ((c.miss_mask & (c.miss_mask - 1ULL)) == 0ULL) {
        const int w_miss = std::countr_zero(c.miss_mask);
        c.miss_mask = 0ULL;
        tot_w = std::max(0.0F, tot_w - c.weight);
        c.weight = 0.0F;
        return w_miss;
    }
    int faces[9] = {};
    float rel_w[9] = {};
    int n_opt = 0;
    float rel_sum = 0.0F;
    const float inv_denom = (c.miss_denom > 1U) ? (-1.0F / static_cast<float>(c.miss_denom)) : 0.0F;
    for (u64 m = c.miss_mask; m != 0ULL && n_opt < 9; m &= m - 1ULL) {
        const int f = std::countr_zero(m);
        const float wp_safe = std::isfinite(b.wp_34[f]) ? std::max(b.wp_34[f], 0.0F) : 0.0F;
        const float w2 = wp_safe * b.inv_tot_m2;
        const float g_rel = (c.miss_denom > 1U) ? std::exp(b.log_bf[f] * inv_denom) : 1.0F;
        const float rw = g_rel * (0.15F + 2.0F * w2);
        faces[n_opt] = f;
        rel_w[n_opt] = rw;
        rel_sum += rw;
        ++n_opt;
    }
    const int oi =
        (n_opt > 0 && rel_sum > 1.0e-12F) ? constructive_pick_idx(rel_w, n_opt, rel_sum, rng) : -1;
    if (oi < 0) {
        c.miss_mask = 0ULL;
        tot_w = std::max(0.0F, tot_w - c.weight);
        c.weight = 0.0F;
        return -1;
    }
    const int w_miss = faces[oi];
    c.miss_mask &= ~(1ULL << static_cast<u32>(w_miss));
    const float rem_frac =
        (c.miss_mask == 0ULL) ? 0.0F : std::max(0.0F, (rel_sum - rel_w[oi]) / rel_sum);
    const float new_w = c.weight * rem_frac;
    const float rm_w = c.weight - new_w;
    c.weight = new_w;
    tot_w = std::max(0.0F, tot_w - rm_w);
    return w_miss;
}

inline bool open_tpl_pick_next_cand(
    OpenTplBuilder& b,
    float& tot_w,
    u64& rng,
    ConstructiveFilter& out_flt
) noexcept {
    float u = rng_u01(rng) * tot_w;
    int pk = -1;
    for (int i = 0; i < b.n_cands; ++i) {
        if (b.cands[i].weight > 0.0F) {
            pk = i;
            if ((u -= b.cands[i].weight) <= 0.0F) {
                break;
            }
        }
    }
    if (pk < 0) {
        return false;
    }
    OpenTplCand& c = b.cands[pk];
    if (c.miss_mask == 0ULL) {
        out_flt = c.flt;
        tot_w = std::max(0.0F, tot_w - c.weight);
        c.weight = 0.0F;
        return true;
    }
    const int w_miss = open_tpl_sample_miss_face(b, c, tot_w, rng);
    if (w_miss < 0 || w_miss >= 34 || c.flt.forced_cnt[w_miss] == 0U) {
        return false;
    }
    out_flt = c.flt;
    --out_flt.forced_cnt[w_miss];
    out_flt.wait_yaku_mask = 1ULL << static_cast<u32>(w_miss);
    return true;
}

// 10-template open-hand + Dama constructive tenpai sampler (zero heap allocs).
// Covers Case 0 (guaranteed yaku), concealed Dama (unrestricted + template
// fallback), and open non-guaranteed Templates T1..T10 (Tanyao, Chinitsu,
// Honitsu, Toitoi, Junchan, Chanta, HiddenYakuhai/Atodzuke, Ittsuu/Atodzuke,
// Sanshoku-Chi/Atodzuke, Sanshoku-Pon/Atodzuke).
inline bool sample_open_yaku_constructive_tenpai(
    const Tables* tb_opt,
    const State& root,
    const RuleConfig& rules,
    int opp_abs,
    const OpenYakuMeta& oy,
    int rc_o,
    u64 genb_o,
    const float wb1_o[37],
    const float wp_34[34],
    int ru[37],
    u8 w4_o[37],
    u64& rng,
    int& out_wf,
    const OpenTplHoistCtx* hoist_opt = nullptr
) noexcept {
    if (tb_opt == nullptr || rc_o <= 0 || rc_o > 13 || (rc_o % 3) != 1) {
        return false;
    }
    const float* root_bf = (hoist_opt != nullptr && hoist_opt->ru_matches_root &&
                            hoist_opt->b1_cache != nullptr && hoist_opt->b1_cache->valid)
        ? hoist_opt->b1_cache->bf
        : nullptr;
    if (oy.guaranteed_yaku) {
        ConstructiveFilter flt{};
        flt.allow_chiitoi = oy.is_concealed;
        return sample_constructive_tenpai_hand(
            tb_opt,
            rc_o,
            genb_o,
            wb1_o,
            wp_34,
            ru,
            w4_o,
            rng,
            out_wf,
            flt,
            &root,
            &rules,
            opp_abs,
            false,
            root_bf
        );
    }
    // Unrestricted concealed Dama applies only to rc_o == 13 (concealed 1-Ankan
    // cannot Pinfu/Chiitoi).
    if (oy.is_concealed && rc_o == 13) {
        ConstructiveFilter flt{};
        flt.allow_chiitoi = true;
        if (sample_constructive_tenpai_hand(
                tb_opt,
                rc_o,
                genb_o,
                wb1_o,
                wp_34,
                ru,
                w4_o,
                rng,
                out_wf,
                flt,
                &root,
                &rules,
                opp_abs,
                true,
                root_bf
            )) {
            return true;
        }
    }

    OpenTplBuilder b{};
    if (!init_open_tpl_builder(b, rc_o, genb_o, wb1_o, wp_34, ru, hoist_opt)) {
        return false;
    }
    add_open_mask_cands(b, oy);
    add_open_yakuhai_cands(b, oy);
    add_open_ittsuu_and_sanshoku_chi_cands(b, oy);
    add_open_sanshoku_pon_cands(b, oy);

    float tot_w = 0.0F;
    int tot_opts = 0;
    for (int i = 0; i < b.n_cands; ++i) {
        tot_w += b.cands[i].weight;
        tot_opts += (b.cands[i].miss_mask != 0ULL) ? std::popcount(b.cands[i].miss_mask) : 1;
    }
    const int max_tries = std::min(4, tot_opts);
    for (int tr = 0; tr < max_tries && tot_w > 1.0e-12F; ++tr) {
        ConstructiveFilter flt{};
        if (!open_tpl_pick_next_cand(b, tot_w, rng, flt)) {
            break;
        }
        if (sample_constructive_tenpai_hand(
                tb_opt,
                rc_o,
                genb_o,
                wb1_o,
                wp_34,
                ru,
                w4_o,
                rng,
                out_wf,
                flt,
                &root,
                &rules,
                opp_abs,
                true,
                b.bf
            )) {
            return true;
        }
    }
    return false;
}

}  // namespace belief_detail
}  // namespace hydra3::tpu_host
