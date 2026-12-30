#pragma once

namespace hydra3::tpu_host {
using namespace mahcu;

namespace vr2_detail {

struct AivatObservePostStepState {
    AivatObservePostStepState(
        const Tables& tables_,
        const State& s_,
        u32 deal_,
        AivatLaneState av4_[4],
        AivatScoreUtilCache* util_cache_,
        const ShantenOutV71* post_sh_,
        const AivatV28Config* v28_cfg_,
        float (*v28_delta_)[kAivat28Channels],
        const u64* genbutsu_opp3_,
        u8* out_u37_opt_,
        bool* out_u37_filled_
    )
        : tables(tables_),
          s(s_),
          deal(deal_),
          av4(av4_),
          util_cache(util_cache_),
          post_sh(post_sh_),
          v28_cfg(v28_cfg_),
          v28_delta(v28_delta_),
          genbutsu_opp3(genbutsu_opp3_),
          out_u37_opt(out_u37_opt_),
          out_u37_filled(out_u37_filled_) {}

    void init_event() noexcept;
    void init_cache() noexcept;
    void run_kyoku() noexcept;
    bool run_visibility() noexcept;
    bool prepare() noexcept;
    void compute_base_dp() noexcept;
    void compute_pairs_meta() noexcept;
    void run_phase_a() noexcept;
    void run_phase_b() noexcept;
    void run_phase_c() noexcept;
    void run_finalize() noexcept;

    const Tables& tables;
    const State& s;
    u32 deal;
    AivatLaneState* av4;
    AivatScoreUtilCache* util_cache;
    const ShantenOutV71* post_sh;
    const AivatV28Config* v28_cfg;
    float (*v28_delta)[kAivat28Channels];
    const u64* genbutsu_opp3;
    u8* out_u37_opt;
    bool* out_u37_filled;

    int actor = 0;
    int oya = 0;
    int last_draw = 0;
    int target = 0;
    bool is_haitei = false;
    int n_kan_doras = 0;
    int n_dora = 0;
    u32 deal_key = 0U;
    u32 draw_key = 0U;
    bool new_kyoku = false;
    int prev_n_kan = 0;
    bool new_kan_dora = false;
    bool is_new_draw = false;
    bool do_v28 = false;
    bool use_red = false;
    int round_i = 0;
    int honba_i = 0;
    int kyotaku_i = 0;
    u32 cur_u4_bits[4][4] = {};
    u32 cur_vgrp_gen = 0U;
    Util3 base_u_local[4] = {};
    float lev_local[4] = {};
    float base_vgrp_local[4] = {};
    float lev_vgrp_local[4] = {};
    const Util3* base_u = nullptr;
    const float* lev = nullptr;
    const float* base_vgrp = nullptr;
    const float* lev_vgrp = nullptr;
    bool wrote_any = false;
    int vis_draw[kTileTypes] = {};
    u8 seen_red_mask = 0U;
    int obs_f = 0;
    i8 omote_dora34[kTileTypes] = {};
    int u_face[kTileTypes] = {};
    u8 u37[kTileTypesWithRed] = {};
    u64 unseen_or_obs_mask = 0ULL;
    float inv_n = 0.0F;
    i8 pre_hand37[kTileTypesWithRed] = {};
    i8 pre_hand34[kTileTypes] = {};
    int amc = 0;
    int tsets = 0;
    int pw_tile = 0;
    int sw_tile = 0;
    int sh0 = 0;
    int base_c[4] = {0, 0, 0, static_cast<int>(kSuitCodeCount)};
    ShDp32 d0{};
    ShDp32 d1{};
    ShDp32 d2{};
    ShDp32 d3{};
    ShDp32 m01{};
    ShDp32 m23{};
    bool dp_ready = false;
    int base_pairs = 0;
    int base_kinds = 0;
    int base_opairs = 0;
    int base_okinds = 0;
    bool pairs_ready = false;
    float exp_imp = 0.0F;
    float obs_imp = 0.0F;
    float actor_val_w = 0.0F;
    u64 sh_cand_mask = 0ULL;
    u64 imp_mask = 0ULL;
    float wall_w = 0.0F;
    bool actor_closed = false;
    float actor_val_w_all = 0.0F;
    u64 seat_cw[4] = {};
    bool seat_fur[4] = {};
    u64 actor_cw = 0ULL;
    u64 opp_nonfur_cw = 0ULL;
    bool any_opp_tp = false;
    bool actor_rii = false;
    float exp_ts7[4] = {};
    float obs_ts7[4] = {};
    float exp_tsm[4] = {};
    float obs_tsm[4] = {};
    float exp_fdi_s[4] = {};
    float obs_fdi_s[4] = {};
    float exp_fdi_h[4] = {};
    float obs_fdi_h[4] = {};
    float exp_fdi_o[4] = {};
    float obs_fdi_o[4] = {};
    float exp_dng[4] = {};
    float obs_dng[4] = {};
    float exp_ts_v28[4] = {};
    float obs_ts_v28[4] = {};
    float exp_fdi_s_v28[4] = {};
    float obs_fdi_s_v28[4] = {};
    float exp_fdi_h_v28[4] = {};
    float obs_fdi_h_v28[4] = {};
    float exp_fdi_o_v28[4] = {};
    float obs_fdi_o_v28[4] = {};
    float exp_dng_v28[4] = {};
    float obs_dng_v28[4] = {};
    float base_d_red5 = 0.0F;
    float base_d_dora_keep = 0.0F;
    float base_d_ukeire = 0.0F;
    float base_d_wait_w = 0.0F;
    float base_d_safe = 0.0F;
    float base_d_suji = 0.0F;
};

inline void AivatObservePostStepState::init_event() noexcept {
    actor = static_cast<int>(s.current_player) & 3;
    oya = static_cast<int>(s.round.dealer) & 3;
    last_draw = static_cast<int>(s.round.last_draw);
    target = static_cast<int>(s.round.target);
    const bool draw_next = s.round.draw_next;
    is_haitei = s.round.is_haitei;
    n_kan_doras = clamp_int(static_cast<int>(s.round.n_kan_doras), 0, 4);
    n_dora = std::min(1 + n_kan_doras, kMaxDoraIndicators);
    deal_key = make_deal_key(s, deal);
    draw_key = make_draw_key(s, deal);

    new_kyoku = (deal_key != av4[0].last_deal_key);
    prev_n_kan = static_cast<int>(av4[0].last_n_kan_doras);
    new_kan_dora = (!new_kyoku) && (n_kan_doras > prev_n_kan);
    is_new_draw =
        (!draw_next) && (target < 0) && (last_draw >= 0) && (draw_key != av4[0].last_draw_key);
}

inline void AivatObservePostStepState::init_cache() noexcept {
    do_v28 = (v28_cfg != nullptr && v28_delta != nullptr);
    use_red = (v28_cfg != nullptr) ? v28_cfg->use_red_fives : true;
    round_i = static_cast<int>(s.round.round);
    honba_i = static_cast<int>(s.round.honba);
    kyotaku_i = static_cast<int>(s.round.kyotaku);

    if (v28_cfg != nullptr) {
        std::memcpy(cur_u4_bits, v28_cfg->u4_bits, sizeof(cur_u4_bits));
        cur_vgrp_gen = v28_cfg->vgrp_gen;
    }

    base_u = base_u_local;
    lev = lev_local;
    base_vgrp = base_vgrp_local;
    lev_vgrp = lev_vgrp_local;
    const bool cache_hit = (util_cache != nullptr) && (util_cache->valid != 0U) &&
        (static_cast<int>(util_cache->round) == round_i) &&
        (static_cast<int>(util_cache->oya) == oya) && (util_cache->honba == honba_i) &&
        (static_cast<int>(util_cache->kyotaku) == kyotaku_i) &&
        (util_cache->score[0] == s.round.score[0]) && (util_cache->score[1] == s.round.score[1]) &&
        (util_cache->score[2] == s.round.score[2]) && (util_cache->score[3] == s.round.score[3]) &&
        (util_cache->init_wind[0] == s.round.init_wind[0]) &&
        (util_cache->init_wind[1] == s.round.init_wind[1]) &&
        (util_cache->init_wind[2] == s.round.init_wind[2]) &&
        (util_cache->init_wind[3] == s.round.init_wind[3]) &&
        (util_cache->vgrp_gen == cur_vgrp_gen) &&
        (std::memcmp(util_cache->u4_bits, cur_u4_bits, sizeof(cur_u4_bits)) == 0);
    if (cache_hit) {
        base_u = util_cache->base_u;
        lev = util_cache->lev;
        base_vgrp = util_cache->base_vgrp;
        lev_vgrp = util_cache->lev_vgrp;
    } else {
        for (int hero = 0; hero < kPlayers; ++hero) {
            base_u_local[hero] =
                eval_score_util_cpu(s.round.score, s.round.init_wind, round_i, oya, false, hero);
            i32 sc_hi[4];
            for (int p = 0; p < 4; ++p) {
                sc_hi[p] = s.round.score[p] + ((p == hero) ? 80 : ((p == oya) ? -40 : -20));
            }
            const Util3 hi_u =
                eval_score_util_cpu(sc_hi, s.round.init_wind, round_i, oya, hero == oya, hero);
            lev_local[hero] =
                std::fmin(6.0F, std::fmax(0.25F, (hi_u.u7d - base_u_local[hero].u7d) * 0.04F));
        }
        if (v28_cfg != nullptr) {
            if (v28_cfg->vgrp != nullptr && v28_cfg->vgrp->is_loaded()) {
                i32 sc_pts[4];
                u8 iw_u8[4];
                for (int p = 0; p < 4; ++p) {
                    sc_pts[p] = s.round.score[p] * 100;
                    iw_u8[p] = static_cast<u8>(s.round.init_wind[p] & 3);
                }
                float dv_dpts[4] = {};
                v28_cfg->vgrp->eval_vgrp_u4_per_seat_and_jacobian(
                    round_i,
                    honba_i,
                    kyotaku_i,
                    sc_pts,
                    v28_cfg->u4_per_seat,
                    base_vgrp_local,
                    dv_dpts,
                    iw_u8,
                    oya,
                    v28_cfg->vgrp_rules
                );
                for (int hero = 0; hero < kPlayers; ++hero) {
                    const float u_span = std::fmax(
                        1.0e-4F,
                        v28_cfg->u4_per_seat[hero][0] - v28_cfg->u4_per_seat[hero][3]
                    );
                    lev_vgrp_local[hero] =
                        std::clamp((dv_dpts[hero] * 8000.0F) * (9.0F / u_span), 0.25F, 8.0F);
                }
            } else {
                for (int hero = 0; hero < kPlayers; ++hero) {
                    base_vgrp_local[hero] = eval_score_util_u4_cpu(
                        s.round.score,
                        s.round.init_wind,
                        round_i,
                        oya,
                        false,
                        hero,
                        v28_cfg->u4_per_seat[hero]
                    );
                    i32 sc_hi[4];
                    i32 sc_lo[4];
                    for (int p = 0; p < 4; ++p) {
                        sc_hi[p] = s.round.score[p] + ((p == hero) ? 80 : ((p == oya) ? -40 : -20));
                        sc_lo[p] = s.round.score[p] +
                            ((p == hero) ? -80 : ((p == ((hero + 1) & 3)) ? 26 : 27));
                    }
                    const float hi_u = eval_score_util_u4_cpu(
                        sc_hi,
                        s.round.init_wind,
                        round_i,
                        oya,
                        hero == oya,
                        hero,
                        v28_cfg->u4_per_seat[hero]
                    );
                    const float lo_u = eval_score_util_u4_cpu(
                        sc_lo,
                        s.round.init_wind,
                        round_i,
                        oya,
                        false,
                        hero,
                        v28_cfg->u4_per_seat[hero]
                    );
                    const float u_span = std::fmax(
                        1.0e-4F,
                        v28_cfg->u4_per_seat[hero][0] - v28_cfg->u4_per_seat[hero][3]
                    );
                    lev_vgrp_local[hero] =
                        std::clamp(0.5F * (hi_u - lo_u) * (9.0F / u_span), 0.25F, 8.0F);
                }
            }
        } else {
            for (int hero = 0; hero < kPlayers; ++hero) {
                base_vgrp_local[hero] = base_u_local[hero].upl;
                lev_vgrp_local[hero] = lev_local[hero];
            }
        }
        if (util_cache != nullptr) {
            std::memcpy(util_cache->score, s.round.score, sizeof(util_cache->score));
            std::memcpy(util_cache->init_wind, s.round.init_wind, sizeof(util_cache->init_wind));
            util_cache->honba = honba_i;
            util_cache->round = s.round.round;
            util_cache->oya = static_cast<i8>(oya);
            util_cache->kyotaku = static_cast<i8>(clamp_int(kyotaku_i, -128, 127));
            std::memcpy(util_cache->u4_bits, cur_u4_bits, sizeof(cur_u4_bits));
            util_cache->vgrp_gen = cur_vgrp_gen;
            std::memcpy(util_cache->base_u, base_u_local, sizeof(base_u_local));
            std::memcpy(util_cache->lev, lev_local, sizeof(lev_local));
            std::memcpy(util_cache->base_vgrp, base_vgrp_local, sizeof(base_vgrp_local));
            std::memcpy(util_cache->lev_vgrp, lev_vgrp_local, sizeof(lev_vgrp_local));
            util_cache->valid = 1U;
        }
    }
}

}  // namespace vr2_detail
}  // namespace hydra3::tpu_host
