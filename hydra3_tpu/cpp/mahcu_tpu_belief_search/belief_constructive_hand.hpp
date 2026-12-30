#pragma once

#include "belief_constructive_core.hpp"

namespace hydra3::tpu_host {
namespace belief_detail {

inline bool sample_constructive_wait_shape(
    const ConstructiveCtx& ctx,
    ConstructiveAttemptState& st,
    int wf,
    const float cand_wp[34],
    int& melds_rem,
    bool& need_pair,
    u64& rng
) noexcept {
    const ConstructiveFilter& flt = *ctx.flt;
    const int rem_cnt = ctx.rc_o - st.cnt;
    const int rem_melds_base = (rem_cnt - 1) / 3;
    const int c_wf = constructive_av_of(st.ru, wf);
    const float w_ryan = (ctx.mc > 0) ? 0.80F : 0.95F;
    const float w_pen = (ctx.mc > 0) ? 0.60F : 0.50F;
    const float w_kan = (ctx.mc > 0) ? 0.70F : 0.60F;
    constexpr float w_shan = 0.65F;
    const float w_tank = (ctx.mc > 0) ? 1.35F : 1.05F;

    // Wait shapes: 0=low-ryan/pen, 1=hi-ryan/pen, 2=kanchan, 3=shanpon, 4=tanki.
    float sw[5] = {};
    float ssum = 0.0F;
    if (!flt.need_toitoi && wf < 27 && rem_cnt >= 4) {
        const int rk = wf % 9;
        if (rk >= 2 && (!flt.need_outside || rk == 2 || rk == 8) &&
            constructive_face_allowed(flt, wf - 2) && constructive_face_allowed(flt, wf - 1) &&
            (rk == 2 || ((ctx.genb_o >> static_cast<u32>(wf - 3)) & 1ULL) == 0ULL)) {
            const int c1 = constructive_av_of(st.ru, wf - 2);
            const int c2 = constructive_av_of(st.ru, wf - 1);
            if (c1 >= 1 && c2 >= 1) {
                sw[0] = ((rk == 2) ? w_pen : w_ryan) * static_cast<float>(c1 * c2) *
                    ctx.bf[wf - 2] * ctx.bf[wf - 1];
                ssum += sw[0];
            }
        }
        if (rk <= 6 && (!flt.need_outside || rk == 0 || rk == 6) &&
            constructive_face_allowed(flt, wf + 1) && constructive_face_allowed(flt, wf + 2) &&
            (rk == 6 || ((ctx.genb_o >> static_cast<u32>(wf + 3)) & 1ULL) == 0ULL)) {
            const int c1 = constructive_av_of(st.ru, wf + 1);
            const int c2 = constructive_av_of(st.ru, wf + 2);
            if (c1 >= 1 && c2 >= 1) {
                sw[1] = ((rk == 6) ? w_pen : w_ryan) * static_cast<float>(c1 * c2) *
                    ctx.bf[wf + 1] * ctx.bf[wf + 2];
                ssum += sw[1];
            }
        }
        if (rk >= 1 && rk <= 7 && (!flt.need_outside || rk == 1 || rk == 7) &&
            constructive_face_allowed(flt, wf - 1) && constructive_face_allowed(flt, wf + 1)) {
            const int c1 = constructive_av_of(st.ru, wf - 1);
            const int c2 = constructive_av_of(st.ru, wf + 1);
            if (c1 >= 1 && c2 >= 1) {
                sw[2] = w_kan * static_cast<float>(c1 * c2) * ctx.bf[wf - 1] * ctx.bf[wf + 1];
                ssum += sw[2];
            }
        }
    }
    const bool wf_out_ok = !flt.need_outside || constructive_face_is_outside(wf);
    if (wf_out_ok && rem_cnt >= 4 && c_wf >= 2 && st.h34[wf] <= 2U &&
        constructive_has_other_nf_pair(ctx, st, wf)) {
        sw[3] = w_shan * kConstructiveComb2[std::min(c_wf, 4)] * ctx.bf[wf] * ctx.bf[wf];
        ssum += sw[3];
    }
    if (wf_out_ok && c_wf >= 1 && st.h34[wf] <= 2U) {
        sw[4] = w_tank * static_cast<float>(c_wf) * ctx.bf[wf];
        ssum += sw[4];
    }
    const int shape = (ssum > 1.0e-12F) ? constructive_pick_idx(sw, 5, ssum, rng) : -1;
    if (shape < 0) {
        return false;
    }
    melds_rem = rem_melds_base;
    need_pair = false;
    if (shape <= 2) {
        melds_rem = rem_melds_base - 1;
        need_pair = true;
        const int a = (shape == 0) ? (wf - 2) : ((shape == 1) ? (wf + 1) : (wf - 1));
        const int b = (shape == 0) ? (wf - 1) : ((shape == 1) ? (wf + 2) : (wf + 1));
        return constructive_take_face(st, ctx.wb1_o, rng, a) &&
            constructive_take_face(st, ctx.wb1_o, rng, b);
    }
    if (shape == 3) {
        melds_rem = rem_melds_base - 1;
        return constructive_take_face(st, ctx.wb1_o, rng, wf) &&
            constructive_take_face(st, ctx.wb1_o, rng, wf) &&
            sample_constructive_second_pair(ctx, st, wf, cand_wp, rng);
    }
    return constructive_take_face(st, ctx.wb1_o, rng, wf);
}

inline bool sample_constructive_melds(
    const ConstructiveCtx& ctx,
    ConstructiveAttemptState& st,
    int wf,
    int melds_rem,
    bool wf_shanpon,
    u64& rng
) noexcept {
    const ConstructiveFilter& flt = *ctx.flt;
    bool ok = true;
    for (int mi = 0; mi < melds_rem && ok; ++mi) {
        float mw[55] = {};
        float msum = 0.0F;
        if (!flt.need_toitoi) {
            for (int s = 0; s < 3; ++s) {
                for (int r = 0; r < 7; ++r) {
                    if (flt.need_outside && r != 0 && r != 6) {
                        continue;
                    }
                    const int f0 = s * 9 + r;
                    if (!constructive_face_allowed(flt, f0) ||
                        !constructive_face_allowed(flt, f0 + 1) ||
                        !constructive_face_allowed(flt, f0 + 2)) {
                        continue;
                    }
                    const bool uses_wf = (wf == f0 || wf == f0 + 1 || wf == f0 + 2);
                    if (uses_wf && (wf_shanpon || st.h34[wf] >= 3U)) {
                        continue;
                    }
                    const int c0 = constructive_av_of(st.ru, f0);
                    const int c1 = constructive_av_of(st.ru, f0 + 1);
                    const int c2 = constructive_av_of(st.ru, f0 + 2);
                    if (c0 < 1 || c1 < 1 || c2 < 1 || st.h34[f0] >= 4U || st.h34[f0 + 1] >= 4U ||
                        st.h34[f0 + 2] >= 4U) {
                        continue;
                    }
                    const float w = static_cast<float>(c0 * c1 * c2) * ctx.bf[f0] * ctx.bf[f0 + 1] *
                        ctx.bf[f0 + 2];
                    mw[s * 7 + r] = w;
                    msum += w;
                }
            }
        }
        for (int f = 0; f < 34; ++f) {
            if (!constructive_face_allowed(flt, f) ||
                (flt.need_outside && !constructive_face_is_outside(f))) {
                continue;
            }
            const int c = constructive_av_of(st.ru, f);
            if (c < 3 || st.h34[f] >= 2U || (f == wf && st.h34[wf] >= 1U)) {
                continue;
            }
            const float w = kConstructiveComb3[std::min(c, 4)] * ctx.bf[f] * ctx.bf[f] * ctx.bf[f];
            mw[21 + f] = w;
            msum += w;
        }
        const int mp = (msum > 1.0e-12F) ? constructive_pick_idx(mw, 55, msum, rng) : -1;
        if (mp < 0) {
            ok = false;
        } else if (mp < 21) {
            const int f0 = (mp / 7) * 9 + (mp % 7);
            ok = constructive_take_face(st, ctx.wb1_o, rng, f0) &&
                constructive_take_face(st, ctx.wb1_o, rng, f0 + 1) &&
                constructive_take_face(st, ctx.wb1_o, rng, f0 + 2);
        } else {
            const int f = mp - 21;
            ok = constructive_take_face(st, ctx.wb1_o, rng, f) &&
                constructive_take_face(st, ctx.wb1_o, rng, f) &&
                constructive_take_face(st, ctx.wb1_o, rng, f);
        }
    }
    return ok;
}

inline bool sample_constructive_pair(
    const ConstructiveCtx& ctx,
    ConstructiveAttemptState& st,
    int wf,
    bool wf_shanpon,
    u64& rng
) noexcept {
    const ConstructiveFilter& flt = *ctx.flt;
    float pw[34] = {};
    float psum = 0.0F;
    for (int f = 0; f < 34; ++f) {
        if (!constructive_face_allowed(flt, f) ||
            (flt.need_outside && !constructive_face_is_outside(f))) {
            continue;
        }
        if (wf_shanpon && ((ctx.genb_o >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
            continue;
        }
        const int c = constructive_av_of(st.ru, f);
        if (c >= 2 && st.h34[f] <= 2U && !(f == wf && st.h34[wf] >= 2U)) {
            pw[f] = kConstructiveComb2[std::min(c, 4)] * ctx.bf[f] * ctx.bf[f];
            psum += pw[f];
        }
    }
    const int pf = (psum > 1.0e-12F) ? constructive_pick_idx(pw, 34, psum, rng) : -1;
    return pf >= 0 && constructive_take_face(st, ctx.wb1_o, rng, pf) &&
        constructive_take_face(st, ctx.wb1_o, rng, pf);
}

inline bool constructive_run_attempt(
    const ConstructiveCtx& ctx,
    const int ru[37],
    int wf,
    int forced_total,
    int n_pair_faces,
    bool atodzuke_pair,
    bool atodzuke_seed,
    const float cand_wp[34],
    int attempt,
    ConstructiveAttemptState& st,
    int& commit_wf,
    u64& rng
) noexcept {
    const ConstructiveFilter& flt = *ctx.flt;
    std::memcpy(st.ru, ru, sizeof(st.ru));
    bool ok = true;
    if (forced_total > 0) {
        for (int f = 0; f < 34 && ok; ++f) {
            for (int k = 0; k < static_cast<int>(flt.forced_cnt[f]) && ok; ++k) {
                ok = constructive_take_face(st, ctx.wb1_o, rng, f);
            }
        }
        if (!ok) {
            return false;
        }
    }
    const int c_wf = constructive_av_of(st.ru, wf);
    const int other_pairs =
        n_pair_faces - ((c_wf >= 2 && constructive_face_allowed(flt, wf)) ? 1 : 0);
    if (!atodzuke_pair && !atodzuke_seed && flt.allow_chiitoi && !flt.need_toitoi &&
        !flt.need_outside && forced_total == 0 && ctx.mc == 0 && ctx.rc_o == 13 && c_wf >= 1 &&
        other_pairs >= 6 && rng_u01(rng) < 0.08F) {
        ok = sample_constructive_chiitoi(ctx, st, wf, rng);
    } else {
        int melds_rem = 0;
        bool need_pair = false;
        if (atodzuke_pair) {
            ok = constructive_take_face(st, ctx.wb1_o, rng, wf) &&
                constructive_take_face(st, ctx.wb1_o, rng, wf) &&
                sample_constructive_second_pair(ctx, st, wf, ctx.wp_34, rng);
            melds_rem = (ctx.rc_o - st.cnt) / 3;
        } else if (atodzuke_seed) {
            melds_rem = (ctx.rc_o - st.cnt) / 3;
            need_pair = true;
        } else {
            ok = sample_constructive_wait_shape(ctx, st, wf, cand_wp, melds_rem, need_pair, rng);
        }
        // Preserve forced shanpon pair (T10b) against sequence absorption and
        // furiten 2nd pairs.
        const bool wf_shanpon = atodzuke_seed && (flt.forced_cnt[wf] == 2U);
        if (ok) {
            ok = sample_constructive_melds(ctx, st, wf, melds_rem, wf_shanpon, rng);
        }
        if (ok && need_pair) {
            ok = sample_constructive_pair(ctx, st, wf, wf_shanpon, rng);
        }
    }
    if (!ok || st.cnt != ctx.rc_o) {
        return false;
    }
    commit_wf = wf;
    if (ctx.tb_opt == nullptr) {
        return true;
    }
    const u64 cw = tenpai_mask_u8(*ctx.tb_opt, st.h34, ctx.mc);
    if (cw == 0ULL || (cw & ctx.genb_o) != 0ULL || (cw & flt.wait_yaku_mask) == 0ULL) {
        return false;
    }
    const bool run_yaku_verify =
        ctx.verify_yaku && ctx.root_opt != nullptr && ctx.rules_opt != nullptr && ctx.opp_abs >= 0;
    if (!run_yaku_verify && ((cw >> static_cast<u32>(wf)) & 1ULL) == 0ULL) {
        return false;
    }
    const int nw = std::popcount(cw);
    if (attempt < 2 && nw >= 3 && std::popcount(flt.allowed_mask) > 9 &&
        rng_u01(rng) < ((nw >= 4) ? 0.85F : 0.65F)) {
        return false;
    }
    if (run_yaku_verify) {
        const int yaku_wf = verify_constructive_yaku(ctx, st.w37, cw, wf);
        if (yaku_wf < 0) {
            return false;
        }
        commit_wf = yaku_wf;
    }
    return true;
}

// Zero-heap-alloc constructive direct tenpai sampler: draws target wait face
// from calibrated non-furiten B2 (optionally constrained by
// ConstructiveFilter), samples a legal non-furiten wait shape (or ~8% chiitoi
// on closed hands), and sequentially samples the remaining complete melds (from
// 21 sequences + 34 triplets) + pair weighted by hypergeometric availability *
// B1 with B1-weighted red-5 allocation. Commits atomically only after verifying
// exact tile count, non-furiten waits, SWAR tenpai legality, and (when
// requested) exact MahCu Ron yaku.
inline bool sample_constructive_tenpai_hand(
    const Tables* tb_opt,
    int rc_o,
    u64 genb_o,
    const float wb1_o[37],
    const float wp_34[34],
    int ru[37],
    u8 w4_o[37],
    u64& rng,
    int& out_wf,
    const ConstructiveFilter& flt = ConstructiveFilter{},
    const State* root_opt = nullptr,
    const RuleConfig* rules_opt = nullptr,
    int opp_abs = -1,
    bool verify_yaku = false,
    const float* precomputed_bf_34 = nullptr
) noexcept {
    if (rc_o <= 0 || rc_o > 13 || (rc_o % 3) != 1) {
        return false;
    }
    int forced_total = 0;
    for (int f = 0; f < 34; ++f) {
        const int fc = static_cast<int>(flt.forced_cnt[f]);
        if (fc > 0) {
            if (fc > 4 || constructive_av_of(ru, f) < fc) {
                return false;
            }
            forced_total += fc;
        }
    }
    const int rem_cnt_init = rc_o - forced_total;
    if (rem_cnt_init <= 0) {
        return false;
    }

    ConstructiveCtx ctx{};
    ctx.tb_opt = tb_opt;
    ctx.root_opt = root_opt;
    ctx.rules_opt = rules_opt;
    ctx.wb1_o = wb1_o;
    ctx.wp_34 = wp_34;
    ctx.flt = &flt;
    ctx.genb_o = genb_o;
    ctx.rc_o = rc_o;
    ctx.mc = clamp_int((13 - rc_o + 1) / 3, 0, 4);
    ctx.opp_abs = opp_abs;
    ctx.verify_yaku = verify_yaku;

    int n_pair_faces = 0;
    if (precomputed_bf_34 != nullptr) {
        std::memcpy(ctx.bf, precomputed_bf_34, sizeof(ctx.bf));
        for (int f = 0; f < 34; ++f) {
            if (constructive_face_allowed(flt, f) && constructive_av_of(ru, f) >= 2) {
                ++n_pair_faces;
            }
        }
    } else if (!constructive_init_face_weights(ru, wb1_o, flt, ctx.bf, n_pair_faces)) {
        return false;
    }
    if (rc_o == 1) {
        if (forced_total != 0 || flt.force_atodzuke_yaku_pair >= 0) {
            return false;
        }
        return sample_constructive_tanki_rc1(ctx, ru, w4_o, rng, out_wf);
    }

    const bool atodzuke_pair = (flt.force_atodzuke_yaku_pair >= 0);
    const bool atodzuke_seed = (!atodzuke_pair && (rem_cnt_init % 3) == 2);
    int fixed_wf = -1;
    float cand_wp[34] = {};
    float cand_wsum = 0.0F;
    if (!constructive_prepare_wait_plan(
            ctx,
            ru,
            forced_total,
            rem_cnt_init,
            atodzuke_pair,
            atodzuke_seed,
            fixed_wf,
            cand_wp,
            cand_wsum
        )) {
        return false;
    }

    for (int attempt = 0; attempt < 3; ++attempt) {
        const int wf = (atodzuke_pair || atodzuke_seed)
            ? fixed_wf
            : constructive_pick_idx(cand_wp, 34, cand_wsum, rng);
        if (wf < 0) {
            return false;
        }
        ConstructiveAttemptState st{};
        int commit_wf = wf;
        if (constructive_run_attempt(
                ctx,
                ru,
                wf,
                forced_total,
                n_pair_faces,
                atodzuke_pair,
                atodzuke_seed,
                cand_wp,
                attempt,
                st,
                commit_wf,
                rng
            )) {
            std::memcpy(ru, st.ru, sizeof(st.ru));
            std::memcpy(w4_o, st.w37, 37U);
            out_wf = commit_wf;
            return true;
        }
    }
    return false;
}

}  // namespace belief_detail
}  // namespace hydra3::tpu_host
