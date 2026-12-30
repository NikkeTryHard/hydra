#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::rollout_rank_tv_and_dr(int r, RlRank& rk) {
    if (rk.tv_ring.enabled()) {
        detail::V72TvRolloutInput tv_in{};
        tv_in.tok_priv_tb = rk.tok_priv;
        tv_in.tok_ext_tb = is_v73 ? rk.tok_ext : nullptr;
        tv_in.events_tb = qcfg.enable_event_gru ? rk.ev_u32 : nullptr;
        tv_in.event_lens_tb = qcfg.enable_event_gru ? rk.evl : nullptr;
        tv_in.desc_compact_tc = rk.desc_c;
        tv_in.cand_feat_tc = is_v73 ? rk.cand_feat_c : nullptr;
        tv_in.offsets_tb = rk.offs;
        tv_in.lc_tb = rk.lc;
        tv_in.chosen_idx_tb = rk.ch;
        tv_in.cat_win_tb = rk.cw;
        tv_in.hero_mask_tb = has_league ? rk.hero_mask : nullptr;
        tv_in.term_done_tb = rk.term_done;
        tv_in.term_rank4_abs_tb = rk.term_rk4_abs;
        tv_in.lane_lambda_b = cfg.multi_lambda ? rk.lane_lambda : nullptr;
        tv_in.horizon = T;
        tv_in.cap_cands = static_cast<U32>(cc);
        tv_in.c_tv = cfg.tv_c_scale;
        tv_in.p_calib = cfg.tv_p_calib;
        tv_in.uma_lambda = cfg.uma_lambda;
        tv_in.utility_mode = cfg.utility_mode;
        tv_in.rng_seed = cfg.seed;
        tv_in.rng_step_base = rk.rng + 1ULL;
        tv_in.rng_stream_id = make_v72_rng_stream(V72RngDomain::TvCapture, r, 0);
        tv_in.uniform_train = cfg.tv_uniform_train;
        tv_in.has_multi_lambda = cfg.multi_lambda;
        tv_in.reset_gen_verified = true;
        rk.rng += static_cast<U64>(T);
        rk.tv_ring.capture_and_commit_rollout_batched(tv_in, rk.stream);
        if (all_gh200 && cfg.tv_critic_passes > 0 && cfg.tv_critic_weight > 0.0F) {
            ck(cudaMemcpyAsync(
                   rk.gh_tv_pin,
                   rk.tv_ring.d_write_cursor,
                   sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   rk.stream
               ),
               "ddp gh tv hc");
            ck(cudaMemcpyAsync(
                   rk.gh_tv_pin + 1,
                   rk.tv_ring.d_gen_verified,
                   sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   rk.stream
               ),
               "ddp gh tv hg");
            ck(cudaMemcpyAsync(
                   rk.gh_tv_pin + 2,
                   rk.tv_ring.d_calib_cursor,
                   sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   rk.stream
               ),
               "ddp gh tv hcal");
            ck(cudaMemcpyAsync(
                   rk.gh_tv_pin + 3,
                   rk.tv_ring.d_pend_overflow,
                   sizeof(U32),
                   cudaMemcpyDeviceToHost,
                   rk.stream
               ),
               "ddp gh tv hovf");
            ck(cudaEventRecord(rk.gh_tv_ev, rk.stream), "ddp gh tv rec");
        }
    }
    if (regret_active && rk.dr_blend_buf != nullptr) {
        launch_v72_blend_f32(
            {rk.qp,
             rk.regret_priv,
             rk.dr_blend_buf,
             static_cast<int>(static_cast<Sz>(T) * cc),
             eff_regret_dr_blend},
            rk.stream
        );
    }
}

}  // namespace hydra3::v72::ddp
