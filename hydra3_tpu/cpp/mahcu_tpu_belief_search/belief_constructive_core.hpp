#pragma once

#include "belief_meta.hpp"

namespace hydra3::tpu_host {
namespace belief_detail {

inline u64 compute_opp_pass_furiten_mask(const State& s, int opp) noexcept {
    const int tgt = static_cast<int>(s.round.target);
    const bool has_tgt = (tgt >= 0 && tgt < kTileTypesWithRed);
    const bool kan_decl = s.round.kan_declared;
    const int last_p = static_cast<int>(s.round.last_player);
    const int rstep = std::min<int>(s.round.round_step, kActionHistoryLength);
    // Locate the live claim trigger in action_history, skipping any intervening
    // kActionRon entries appended during post-Ron Double/Triple-Ron windows.
    int live_claim_hi = -1;
    if (has_tgt) {
        for (int hi = rstep - 1; hi >= 0; --hi) {
            const int ep = static_cast<int>(s.round.action_history[0][hi]);
            const int ea = static_cast<int>(s.round.action_history[1][hi]) & 0x7F;
            if (ea == kActionRon) {
                continue;
            }
            if (ep == last_p &&
                (kan_decl ? is_self_kan_action(ea) : (ea >= 0 && ea < kTileTypesWithRed))) {
                live_claim_hi = hi;
            }
            break;
        }
    }
    auto is_open_kakan_entry = [&](int ep, int ea) noexcept -> bool {
        if (ep < 0 || ep >= kPlayers || !is_self_kan_action(ea)) {
            return false;
        }
        const int f = ea - kTileTypesWithRed;
        const int mc = std::min<int>(s.players.meld_counts[ep], kMaxMelds);
        for (int mi = 0; mi < mc; ++mi) {
            const u16 m = s.players.melds[ep][mi];
            if (meld_is_added_kan(m) && meld_target_type(m) == f) {
                return true;
            }
        }
        return false;
    };
    u64 pr_disc = 0ULL;
    if (s.players.riichi[opp] || s.players.riichi_declared[opp]) {
        const int h_lim = (live_claim_hi >= 0) ? live_claim_hi : rstep;
        bool seen = false;
        for (int hi = 0; hi < h_lim; ++hi) {
            const int ep = static_cast<int>(s.round.action_history[0][hi]);
            const int ea = static_cast<int>(s.round.action_history[1][hi]) & 0x7F;
            if (!seen) {
                seen = (ep == opp && ea == kActionRiichi);
            } else if (ea >= 0 && ea < kTileTypesWithRed) {
                pr_disc |= 1ULL << static_cast<u32>(to_tile_type(ea));
            } else if (ep != opp && is_open_kakan_entry(ep, ea)) {
                pr_disc |= 1ULL << static_cast<u32>(ea - kTileTypesWithRed);
            }
        }
        return pr_disc;
    }
    // Non-Riichi same-cycle temporary pass-furiten: scan backwards from
    // round_step - 1 until opp's most recent discard or call (which clears
    // furiten_by_pass in mahcu::rules). The currently live claim trigger at
    // live_claim_hi (even after a prior kActionRon in a Double/Triple-Ron window)
    // is left to the caller's live-claim ron_open / yaku logic, while still
    // terminating the scan when opp is the discarder/caller.
    for (int hi = rstep - 1; hi >= 0; --hi) {
        const int ep = static_cast<int>(s.round.action_history[0][hi]);
        if (ep < 0 || ep >= kPlayers) {
            continue;
        }
        const int ea = static_cast<int>(s.round.action_history[1][hi]) & 0x7F;
        const bool is_disc = (ea >= 0 && ea < kTileTypesWithRed);
        const bool is_call = (ea >= kActionPon && ea <= kActionChiRRed) || is_self_kan_action(ea);
        if (ep == opp) {
            if (is_disc || is_call) {
                break;
            }
            continue;
        }
        if (hi == live_claim_hi) {
            continue;
        }
        if (is_disc) {
            pr_disc |= 1ULL << static_cast<u32>(to_tile_type(ea));
        } else if (is_open_kakan_entry(ep, ea)) {
            pr_disc |= 1ULL << static_cast<u32>(ea - kTileTypesWithRed);
        }
    }
    return pr_disc;
}

struct ConstructiveFilter {
    u64 allowed_mask = (1ULL << 34U) - 1ULL;
    u64 wait_yaku_mask = (1ULL << 34U) - 1ULL;
    u8 forced_cnt[34] = {};
    int force_atodzuke_yaku_pair = -1;
    bool allow_chiitoi = true;
    bool need_toitoi = false;
    bool need_outside = false;
};

struct ConstructiveCtx {
    const Tables* tb_opt = nullptr;
    const State* root_opt = nullptr;
    const RuleConfig* rules_opt = nullptr;
    const float* wb1_o = nullptr;
    const float* wp_34 = nullptr;
    const ConstructiveFilter* flt = nullptr;
    u64 genb_o = 0ULL;
    int rc_o = 0;
    int mc = 0;
    int opp_abs = -1;
    bool verify_yaku = false;
    float bf[34] = {};
};

struct ConstructiveAttemptState {
    int ru[37] = {};
    u8 w37[37] = {};
    u8 h34[34] = {};
    int cnt = 0;
};

inline constexpr float kConstructiveComb2[5] = {0.0F, 0.0F, 1.0F, 3.0F, 6.0F};
inline constexpr float kConstructiveComb3[5] = {0.0F, 0.0F, 0.0F, 1.0F, 4.0F};

inline int constructive_av_of(const int pool[37], int f) noexcept {
    const int rf = red_slot(f);
    return pool[f] + ((rf >= 0) ? pool[rf] : 0);
}

inline bool constructive_face_allowed(const ConstructiveFilter& flt, int f) noexcept {
    return ((flt.allowed_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL;
}

inline bool constructive_face_is_outside(int f) noexcept {
    return f >= 27 || (f % 9) == 0 || (f % 9) == 8;
}

inline int constructive_pick_idx(const float* w, int n, float total, u64& rng) noexcept {
    float u = rng_u01(rng) * total;
    int pk = -1;
    for (int i = 0; i < n; ++i) {
        if (w[i] > 0.0F) {
            pk = i;
            if ((u -= w[i]) <= 0.0F) {
                break;
            }
        }
    }
    return pk;
}

inline bool constructive_take_face(
    ConstructiveAttemptState& st,
    const float wb1_o[37],
    u64& rng,
    int f
) noexcept {
    const int rf = red_slot(f);
    const int cb = st.ru[f];
    const int cr = (rf >= 0) ? st.ru[rf] : 0;
    if (cb + cr <= 0 || st.h34[f] >= 4U) {
        return false;
    }
    const float wb_p = static_cast<float>(cb) * wb1_o[f];
    const float wr_p = (rf >= 0) ? (static_cast<float>(cr) * wb1_o[rf]) : 0.0F;
    const float wtot = wb_p + wr_p;
    const int t = (cr > 0 &&
                   (cb == 0 ||
                    ((std::isfinite(wtot) && wtot > 0.0F)
                         ? (rng_u01(rng) * wtot < wr_p)
                         : (rng_u01(rng) * static_cast<float>(cb + cr) < static_cast<float>(cr)))))
        ? rf
        : f;
    --st.ru[t];
    ++st.w37[t];
    ++st.h34[f];
    ++st.cnt;
    return true;
}

inline bool constructive_init_face_weights(
    const int ru[37],
    const float wb1_o[37],
    const ConstructiveFilter& flt,
    float bf[34],
    int& out_n_pair_faces
) noexcept {
    float bf_sum = 0.0F;
    int bf_cnt = 0;
    out_n_pair_faces = 0;
    for (int f = 0; f < 34; ++f) {
        const int rf = red_slot(f);
        const int cb = ru[f];
        const int cr = (rf >= 0) ? ru[rf] : 0;
        const int c = cb + cr;
        if (c > 0) {
            const float w = (static_cast<float>(cb) * wb1_o[f] +
                             ((rf >= 0) ? static_cast<float>(cr) * wb1_o[rf] : 0.0F)) /
                static_cast<float>(c);
            bf[f] = std::max(w, 1.0e-5F);
            bf_sum += bf[f];
            ++bf_cnt;
            if (c >= 2 && constructive_face_allowed(flt, f)) {
                ++out_n_pair_faces;
            }
        }
    }
    if (bf_cnt <= 0) {
        return false;
    }
    const float inv_mean_bf = static_cast<float>(bf_cnt) / std::max(bf_sum, 1.0e-12F);
    for (int f = 0; f < 34; ++f) {
        bf[f] *= inv_mean_bf;
    }
    return true;
}

inline int verify_constructive_yaku(
    const ConstructiveCtx& ctx,
    const u8 loc_w37[37],
    u64 cw,
    int wf
) noexcept {
    static constexpr i8 kZeroDora[kTileTypes] = {};
    i8 cand_h37[kTileTypesWithRed] = {};
    for (int t = 0; t < kTileTypesWithRed; ++t) {
        cand_h37[t] = static_cast<i8>(loc_w37[t]);
    }
    if (((cw >> static_cast<u32>(wf)) & 1ULL) != 0ULL &&
        eval_seat_yaku(
            *ctx.tb_opt,
            *ctx.rules_opt,
            *ctx.root_opt,
            ctx.opp_abs,
            cand_h37,
            wf,
            true,
            kZeroDora
        )
            .has_yaku) {
        return wf;
    }
    for (u64 wm = cw & ~(1ULL << static_cast<u32>(wf)); wm != 0ULL; wm &= wm - 1ULL) {
        const int f = std::countr_zero(wm);
        if (eval_seat_yaku(
                *ctx.tb_opt,
                *ctx.rules_opt,
                *ctx.root_opt,
                ctx.opp_abs,
                cand_h37,
                f,
                true,
                kZeroDora
            )
                .has_yaku) {
            return f;
        }
    }
    return -1;
}

inline bool sample_constructive_tanki_rc1(
    const ConstructiveCtx& ctx,
    int ru[37],
    u8 w4_o[37],
    u64& rng,
    int& out_wf
) noexcept {
    const ConstructiveFilter& flt = *ctx.flt;
    float tw[34] = {};
    float tsum = 0.0F;
    const u64 tanki_mask = flt.allowed_mask & flt.wait_yaku_mask & ~ctx.genb_o;
    for (int f = 0; f < 34; ++f) {
        if (((tanki_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL &&
            (!flt.need_outside || constructive_face_is_outside(f)) &&
            constructive_av_of(ru, f) >= 1) {
            tw[f] = std::max(ctx.wp_34[f], 1.0e-5F) * ctx.bf[f];
            tsum += tw[f];
        }
    }
    if (tsum <= 1.0e-12F) {
        return false;
    }
    for (int attempt = 0; attempt < 3 && tsum > 1.0e-12F; ++attempt) {
        const int wf = constructive_pick_idx(tw, 34, tsum, rng);
        if (wf < 0) {
            return false;
        }
        ConstructiveAttemptState st{};
        std::memcpy(st.ru, ru, sizeof(st.ru));
        if (!constructive_take_face(st, ctx.wb1_o, rng, wf)) {
            tsum -= tw[wf];
            tw[wf] = 0.0F;
            continue;
        }
        if (ctx.verify_yaku && ctx.tb_opt != nullptr && ctx.root_opt != nullptr &&
            ctx.rules_opt != nullptr && ctx.opp_abs >= 0) {
            const u64 single_cw = 1ULL << static_cast<u32>(wf);
            if (verify_constructive_yaku(ctx, st.w37, single_cw, wf) < 0) {
                tsum -= tw[wf];
                tw[wf] = 0.0F;
                continue;
            }
        }
        std::memcpy(ru, st.ru, sizeof(st.ru));
        std::memcpy(w4_o, st.w37, 37U);
        out_wf = wf;
        return true;
    }
    return false;
}

inline float constructive_build_wait_candidates(
    const ConstructiveCtx& ctx,
    const int ru[37],
    int rem_cnt_init,
    float cand_wp[34]
) noexcept {
    const ConstructiveFilter& flt = *ctx.flt;
    int rem_av[34];
    for (int f = 0; f < 34; ++f) {
        rem_av[f] = constructive_av_of(ru, f) - static_cast<int>(flt.forced_cnt[f]);
    }
    float cand_wsum = 0.0F;
    const u64 w_allow = flt.allowed_mask & flt.wait_yaku_mask & ~ctx.genb_o;
    for (int f = 0; f < 34; ++f) {
        if (((w_allow >> static_cast<u32>(f)) & 1ULL) == 0ULL) {
            continue;
        }
        const bool can_tanki = !flt.need_outside || constructive_face_is_outside(f);
        // Keep tanki <= 2 forced copies so a forced triplet (T7a/T10a) never adds a
        // 4th copy.
        bool feasible = can_tanki && (rem_av[f] >= 1) && (flt.forced_cnt[f] <= 2U);
        if (!feasible && !flt.need_toitoi && f < 27 && rem_cnt_init >= 4) {
            const int rk = f % 9;
            if (rk >= 2 && (!flt.need_outside || rk == 2 || rk == 8) &&
                constructive_face_allowed(flt, f - 2) && constructive_face_allowed(flt, f - 1) &&
                rem_av[f - 2] >= 1 && rem_av[f - 1] >= 1 &&
                (rk == 2 || ((ctx.genb_o >> static_cast<u32>(f - 3)) & 1ULL) == 0ULL)) {
                feasible = true;
            } else if (
                rk <= 6 && (!flt.need_outside || rk == 0 || rk == 6) &&
                constructive_face_allowed(flt, f + 1) && constructive_face_allowed(flt, f + 2) &&
                rem_av[f + 1] >= 1 && rem_av[f + 2] >= 1 &&
                (rk == 6 || ((ctx.genb_o >> static_cast<u32>(f + 3)) & 1ULL) == 0ULL)
            ) {
                feasible = true;
            } else if (
                rk >= 1 && rk <= 7 && (!flt.need_outside || rk == 1 || rk == 7) &&
                constructive_face_allowed(flt, f - 1) && constructive_face_allowed(flt, f + 1) &&
                rem_av[f - 1] >= 1 && rem_av[f + 1] >= 1
            ) {
                feasible = true;
            }
        }
        if (feasible) {
            cand_wp[f] = std::max(ctx.wp_34[f], 1.0e-5F);
            cand_wsum += cand_wp[f];
        }
    }
    return cand_wsum;
}

inline bool constructive_prepare_wait_plan(
    const ConstructiveCtx& ctx,
    const int ru[37],
    int forced_total,
    int rem_cnt_init,
    bool atodzuke_pair,
    bool atodzuke_seed,
    int& fixed_wf,
    float cand_wp[34],
    float& cand_wsum
) noexcept {
    const ConstructiveFilter& flt = *ctx.flt;
    if (atodzuke_pair) {
        const int yp = flt.force_atodzuke_yaku_pair;
        if (yp < 0 || yp >= 34 || forced_total != 0 || rem_cnt_init < 4 ||
            (rem_cnt_init % 3) != 1 || !constructive_face_allowed(flt, yp) ||
            ((ctx.genb_o >> static_cast<u32>(yp)) & 1ULL) != 0ULL ||
            constructive_av_of(ru, yp) < 2) {
            return false;
        }
        fixed_wf = yp;
        return true;
    }
    if (atodzuke_seed) {
        if (rem_cnt_init < 2 || flt.wait_yaku_mask == 0ULL) {
            return false;
        }
        fixed_wf = std::countr_zero(flt.wait_yaku_mask);
        return fixed_wf < 34 && ((ctx.genb_o >> static_cast<u32>(fixed_wf)) & 1ULL) == 0ULL;
    }
    if ((rem_cnt_init % 3) != 1) {
        return false;
    }
    cand_wsum = constructive_build_wait_candidates(ctx, ru, rem_cnt_init, cand_wp);
    return cand_wsum > 1.0e-12F;
}

inline bool sample_constructive_chiitoi(
    const ConstructiveCtx& ctx,
    ConstructiveAttemptState& st,
    int wf,
    u64& rng
) noexcept {
    const ConstructiveFilter& flt = *ctx.flt;
    bool ok = constructive_take_face(st, ctx.wb1_o, rng, wf);
    u64 used = 1ULL << static_cast<u32>(wf);
    for (int pi = 0; pi < 6 && ok; ++pi) {
        float pw[34] = {};
        float psum = 0.0F;
        for (int f = 0; f < 34; ++f) {
            const int c = constructive_av_of(st.ru, f);
            if (constructive_face_allowed(flt, f) &&
                ((used >> static_cast<u32>(f)) & 1ULL) == 0ULL && c >= 2) {
                pw[f] = kConstructiveComb2[std::min(c, 4)] * ctx.bf[f] * ctx.bf[f];
                psum += pw[f];
            }
        }
        const int pf = (psum > 1.0e-12F) ? constructive_pick_idx(pw, 34, psum, rng) : -1;
        ok = pf >= 0 && constructive_take_face(st, ctx.wb1_o, rng, pf) &&
            constructive_take_face(st, ctx.wb1_o, rng, pf);
        if (ok) {
            used |= 1ULL << static_cast<u32>(pf);
        }
    }
    return ok;
}

inline bool constructive_has_other_nf_pair(
    const ConstructiveCtx& ctx,
    const ConstructiveAttemptState& st,
    int wf
) noexcept {
    const ConstructiveFilter& flt = *ctx.flt;
    for (int f = 0; f < 34; ++f) {
        if (f != wf && constructive_face_allowed(flt, f) &&
            (!flt.need_outside || constructive_face_is_outside(f)) &&
            ((ctx.genb_o >> static_cast<u32>(f)) & 1ULL) == 0ULL &&
            constructive_av_of(st.ru, f) >= 2 && st.h34[f] <= 2U) {
            return true;
        }
    }
    return false;
}

inline bool sample_constructive_second_pair(
    const ConstructiveCtx& ctx,
    ConstructiveAttemptState& st,
    int wf,
    const float bonus_34[34],
    u64& rng
) noexcept {
    const ConstructiveFilter& flt = *ctx.flt;
    float p2w[34] = {};
    float p2sum = 0.0F;
    for (int f = 0; f < 34; ++f) {
        const int c = constructive_av_of(st.ru, f);
        if (f != wf && constructive_face_allowed(flt, f) &&
            (!flt.need_outside || constructive_face_is_outside(f)) &&
            ((ctx.genb_o >> static_cast<u32>(f)) & 1ULL) == 0ULL && c >= 2 && st.h34[f] <= 2U) {
            p2w[f] = kConstructiveComb2[std::min(c, 4)] * ctx.bf[f] * ctx.bf[f] *
                (0.25F + std::max(bonus_34[f], 0.0F));
            p2sum += p2w[f];
        }
    }
    const int p2 = (p2sum > 1.0e-12F) ? constructive_pick_idx(p2w, 34, p2sum, rng) : -1;
    return p2 >= 0 && constructive_take_face(st, ctx.wb1_o, rng, p2) &&
        constructive_take_face(st, ctx.wb1_o, rng, p2);
}

}  // namespace belief_detail
}  // namespace hydra3::tpu_host
