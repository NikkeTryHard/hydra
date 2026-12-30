#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/shared/simbav2_hlgauss.cuh"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v72_wave4_ops.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/token_wire.hpp"
#include "v72/runtime/v72_terminal_critic.cuh"
#include "v72_rl_ops_detail.cuh"
#include "v72_rl_ops_kernels.cuh"

namespace hydra3::v72 {
using namespace rl_ops_detail;

void launch_v72_regret_gauge_grad(const RlRegretGaugeArgs& a, cudaStream_t stream) {
    if (a.batch <= 0) {
        return;
    }
    v72_regret_gauge_grad_kernel<<<
        static_cast<unsigned int>((a.batch + 255) / 256),
        256U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_regret_gauge_grad");
}

void launch_v72_fork_scatter_regret_pair(const RlForkRegretPairArgs& a, cudaStream_t stream) {
    if (a.num_forks <= 0) {
        return;
    }
    v72_fork_scatter_regret_pair_kernel<<<
        static_cast<unsigned int>((a.num_forks + 63) / 64),
        64U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_fork_scatter_regret_pair");
}

void launch_v72_fork_extract_regret(const RlForkExtractRegretArgs& a, cudaStream_t stream) {
    if (a.num_forks <= 0) {
        return;
    }
    v72_fork_extract_regret_kernel<<<
        static_cast<unsigned int>((a.num_forks + 63) / 64),
        64U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_fork_extract_regret");
}

void launch_v72_blend_f32(const RlBlendF32Args& a, cudaStream_t stream) {
    if (a.n <= 0) {
        return;
    }
    v72_blend_f32_kernel<<<static_cast<unsigned int>((a.n + 255) / 256), 256U, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_blend_f32");
}

void launch_v72_tv_capture_step_v73(
    const RlTvCaptureArgs& a,
    const RlTvV73CaptureExt& ext,
    cudaStream_t stream
) {
    if (a.games <= 0 || a.pend_cap <= 0) {
        return;
    }
    v72_tv_capture_step_kernel<<<static_cast<unsigned int>((a.games + 3) / 4), 128U, 0U, stream>>>(
        a,
        ext
    );
    ck_launch(cudaGetLastError(), "v72_tv_capture_step");
}

void launch_v72_tv_capture_step(const RlTvCaptureArgs& a, cudaStream_t stream) {
    launch_v72_tv_capture_step_v73(a, RlTvV73CaptureExt{}, stream);
}

void launch_v72_tv_commit_completed_v73(
    const RlTvCommitArgs& a,
    const RlTvV73CommitExt& ext,
    cudaStream_t stream
) {
    if (a.games <= 0 || a.pend_cap <= 0 || a.ring_cap <= 0) {
        return;
    }
    v72_tv_commit_completed_kernel<<<
        static_cast<unsigned int>((a.games + 3) / 4),
        128U,
        0U,
        stream>>>(a, ext);
    ck_launch(cudaGetLastError(), "v72_tv_commit_completed");
}

void launch_v72_tv_commit_completed(const RlTvCommitArgs& a, cudaStream_t stream) {
    launch_v72_tv_commit_completed_v73(a, RlTvV73CommitExt{}, stream);
}

void launch_v72_tv_gather_minibatch_v73(
    const RlTvGatherArgs& a,
    const RlTvV73GatherExt& ext,
    cudaStream_t stream
) {
    if (a.batch_tv <= 0 || a.filled_verified <= 0 || a.ring_cap <= 0) {
        return;
    }
    v72_tv_gather_minibatch_kernel<<<
        static_cast<unsigned int>((a.batch_tv + 3) / 4),
        128U,
        0U,
        stream>>>(a, ext);
    ck_launch(cudaGetLastError(), "v72_tv_gather_minibatch");
}

void launch_v72_tv_gather_minibatch(const RlTvGatherArgs& a, cudaStream_t stream) {
    launch_v72_tv_gather_minibatch_v73(a, RlTvV73GatherExt{}, stream);
}

void launch_v72_tv_capture_and_commit_batched(
    const RlTvBatchedConfig& cfg,
    const RlTvBatchedViews& v,
    cudaStream_t stream
) {
    if (cfg.games <= 0 || cfg.horizon <= 0 || cfg.pend_cap <= 0 || cfg.max_commit_jobs <= 0 ||
        cfg.max_save_jobs <= 0 || v.d_job_counts == nullptr || v.stage_t_seat == nullptr ||
        v.commit_jobs == nullptr || v.save_jobs == nullptr) {
        return;
    }
    ck_launch(
        cudaMemsetAsync(v.d_job_counts, 0, 4U * sizeof(U32), stream),
        "v72_tv_batched zero job_counts"
    );
    const unsigned int plan_blks = static_cast<unsigned int>((cfg.games + 127) / 128);
    v72_tv_plan_batched_kernel<<<plan_blks, 128U, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_tv_plan_batched");

    const unsigned int raw_c_blks = static_cast<unsigned int>((cfg.max_commit_jobs + 7) / 8);
    const unsigned int commit_blks = (raw_c_blks < 1024U) ? raw_c_blks : 1024U;
    v72_tv_exec_commit_uint4_kernel<<<commit_blks, 256U, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_tv_exec_commit_uint4");

    const unsigned int raw_s_blks = static_cast<unsigned int>((cfg.max_save_jobs + 7) / 8);
    const unsigned int save_blks = (raw_s_blks < 1024U) ? raw_s_blks : 1024U;
    v72_tv_exec_save_uint4_kernel<<<save_blks, 256U, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_tv_exec_save_uint4");

    v72_tv_finalize_save_top_kernel<<<1U, 1U, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_tv_finalize_save_top");
}

void launch_v72_fork_select_wave(const RlForkSelectWaveArgs& a, cudaStream_t stream) {
    if ((a.n_unif + a.n_strat) <= 0 || a.games <= 0) {
        return;
    }
    v72_fork_select_wave_kernel<<<1U, 256U, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_fork_select_wave");
}

void launch_v72_fork_sample_alt(const RlForkSampleAltArgs& a, cudaStream_t stream) {
    if (a.num_forks <= 0) {
        return;
    }
    v72_fork_sample_alt_kernel<<<
        static_cast<unsigned int>((a.num_forks + 63) / 64),
        64U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_fork_sample_alt");
}

void launch_v72_fork_step_accum(const RlForkStepAccumArgs& a, cudaStream_t stream) {
    if (a.num_forks <= 0) {
        return;
    }
    const int f2 = 2 * a.num_forks;
    v72_fork_step_accum_kernel<<<static_cast<unsigned int>((f2 + 63) / 64), 64U, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_fork_step_accum");
}

void launch_v72_fork_finalize_returns(const RlForkFinalizeArgs& a, cudaStream_t stream) {
    if (a.num_forks <= 0) {
        return;
    }
    v72_fork_finalize_returns_kernel<<<
        static_cast<unsigned int>((a.num_forks + 63) / 64),
        64U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_fork_finalize_returns");
}

void launch_v72_fork_scatter_critic_pair(const RlForkScatterCriticArgs& a, cudaStream_t stream) {
    if (a.num_forks <= 0) {
        return;
    }
    v72_fork_scatter_critic_pair_kernel<<<
        static_cast<unsigned int>((a.num_forks + 63) / 64),
        64U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_fork_scatter_critic_pair");
}

void launch_v72_grad_snr_dot4(const RlGradSnrDotArgs& a, cudaStream_t stream) {
    if (a.numel == 0U || a.g_a == nullptr || a.g_b == nullptr || a.out_dot4 == nullptr) {
        return;
    }
    const unsigned int blocks = static_cast<unsigned int>(
        ((a.numel + 255U) / 256U < 256U) ? ((a.numel + 255U) / 256U) : 256U
    );
    v72_grad_snr_dot4_kernel<<<blocks, 256U, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_grad_snr_dot4");
}

void launch_v72_extract_cur_player(
    const mahcu::LaneRolloutMeta* meta,
    std::uint8_t* cur_player_out,
    int games,
    cudaStream_t stream
) {
    if (games <= 0) {
        return;
    }
    v72_rl_extract_cur_player_kernel<<<
        static_cast<unsigned int>((games + 255) / 256),
        256U,
        0U,
        stream>>>(meta, cur_player_out, games);
    ck_launch(cudaGetLastError(), "v72_rl_extract_cur_player");
}

void launch_v72_aivat_rl_accum_gram(const RlAivatGramArgs& a, cudaStream_t stream) {
    if (a.games <= 0 || a.horizon <= 0 || a.delta_ch_tb4x20 == nullptr || a.adv_out_tb == nullptr ||
        a.out_gram421 == nullptr) {
        return;
    }
    const unsigned int blocks =
        static_cast<unsigned int>((a.games + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_aivat_rl_accum_gram_kernel<<<blocks, static_cast<unsigned int>(kThreads), 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_aivat_rl_accum_gram");
}

void launch_v72_imag_deal_stamp_lambda(const RlImagDealStampLambdaArgs& a, cudaStream_t stream) {
    if (a.count <= 0 || a.tok_priv_bf16 == nullptr || a.kd_g == nullptr ||
        a.lane_lid_b == nullptr || a.lane_lambda_b == nullptr) {
        return;
    }
    v72_imag_deal_stamp_lambda_kernel<<<
        static_cast<unsigned int>((a.count + 255) / 256),
        256U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_imag_deal_stamp_lambda");
}

void launch_v72_imag_deal_accum_val(const RlImagDealAccumValArgs& a, cudaStream_t stream) {
    if (a.chunk <= 0 || a.rank4_logits == nullptr || a.kd_dealer == nullptr) {
        return;
    }
    v72_imag_deal_accum_val_kernel<<<
        static_cast<unsigned int>((a.chunk + 255) / 256),
        256U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_imag_deal_accum_val");
}

void launch_v72_imag_deal_scatter_cv(const RlImagDealScatterCvArgs& a, cudaStream_t stream) {
    if (a.count <= 0 || a.imag_m <= 0 ||
        (a.chance_cv4_tb_io == nullptr && a.delta_ch_tb4x21_io == nullptr)) {
        return;
    }
    v72_imag_deal_scatter_cv_kernel<<<
        static_cast<unsigned int>((a.count + 255) / 256),
        256U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_imag_deal_scatter_cv");
}

void launch_v72_ema_update_f32(
    std::size_t numel,
    const float* src_f32,
    float* ema_f32,
    float beta,
    cudaStream_t stream
) {
    if (numel == 0U || src_f32 == nullptr || ema_f32 == nullptr) {
        return;
    }
    const std::size_t n4 = (numel + 3U) / 4U;
    v72_ema_update_f32_kernel<<<static_cast<unsigned int>((n4 + 255U) / 256U), 256U, 0U, stream>>>(
        numel,
        src_f32,
        ema_f32,
        beta
    );
    ck_launch(cudaGetLastError(), "v72_ema_update_f32");
}

void launch_v72_mask_tv_heldout_critic_targets(
    int horizon,
    int games,
    float* rank4_soft_tb16,
    float* hlgauss_mask_tb,
    cudaStream_t stream,
    bool mask_tv_heldout,
    const std::uint8_t* hero_mask_tb,
    std::uint8_t* chosen_idx_tb
) {
    const int total = horizon * games;
    const bool do_tv = mask_tv_heldout && (games >= 2);
    if (total <= 0 || (!do_tv && hero_mask_tb == nullptr) ||
        (rank4_soft_tb16 == nullptr && hlgauss_mask_tb == nullptr && chosen_idx_tb == nullptr)) {
        return;
    }
    v72_mask_tv_heldout_critic_targets_kernel<<<
        static_cast<unsigned int>((total + 255) / 256),
        256U,
        0U,
        stream>>>(
        horizon,
        games,
        rank4_soft_tb16,
        hlgauss_mask_tb,
        do_tv,
        hero_mask_tb,
        chosen_idx_tb
    );
    ck_launch(cudaGetLastError(), "v72_mask_tv_heldout_critic_targets");
}

void launch_v72_mask_nonhero_actor_aux(const RlMaskNonHeroActorAuxArgs& a, cudaStream_t stream) {
    const int total = a.horizon * a.games;
    if (total <= 0 || a.hero_mask_tb == nullptr) {
        return;
    }
    v72_mask_nonhero_actor_aux_kernel<<<
        static_cast<unsigned int>((total + 255) / 256),
        256U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_mask_nonhero_actor_aux");
}

void launch_v72_count_hero_per_tick(
    const std::uint8_t* hero_mask_tb,
    int horizon,
    int games,
    std::uint32_t* hero_cnt_t_out,
    cudaStream_t stream
) {
    if (horizon <= 0 || games <= 0 || hero_mask_tb == nullptr || hero_cnt_t_out == nullptr) {
        return;
    }
    v72_count_hero_per_tick_kernel<<<static_cast<unsigned int>(horizon), 256U, 0U, stream>>>(
        {hero_mask_tb, hero_cnt_t_out, games}
    );
    ck_launch(cudaGetLastError(), "v72_count_hero_per_tick");
}

void launch_v72_accum_decoupled_cstar(const RlDecoupledCstarArgs& a, cudaStream_t stream) {
    const int total = a.horizon * a.games;
    if (total <= 0 || a.offsets_tb == nullptr || a.lc_tb == nullptr || a.chosen_idx_tb == nullptr ||
        a.old_logp_tc == nullptr || a.q_priv_tc == nullptr || a.adv_tb == nullptr ||
        a.v_exp_tb == nullptr || a.cstar_stats8_out == nullptr) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((total + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_accum_decoupled_cstar_kernel<<<blks, kThreads, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_accum_decoupled_cstar");
}

void launch_v72_accum_hero_style_stats(const RlHeroStyleArgs& a, cudaStream_t stream) {
    const int total = a.horizon * a.games;
    if (total <= 0 || a.desc_compact == nullptr || a.offsets == nullptr || a.lc == nullptr ||
        a.chosen_idx == nullptr || a.style_stats7_out == nullptr) {
        return;
    }
    v72_accum_hero_style_stats_kernel<<<
        static_cast<unsigned int>((total + 255) / 256),
        256U,
        0U,
        stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_accum_hero_style_stats");
}

void launch_v72_critic_ev_stats(
    int n,
    const float* pred_v,
    const float* target_ret,
    const std::uint8_t* valid_opt,
    double* stats6_out,
    cudaStream_t stream,
    const std::uint8_t* hero_mask_opt
) {
    if (n <= 0 || pred_v == nullptr || target_ret == nullptr || stats6_out == nullptr) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>(((n + 255) / 256 < 256) ? ((n + 255) / 256) : 256);
    v72_critic_ev_stats_kernel<<<blks, 256U, 0U, stream>>>(
        n,
        pred_v,
        target_ret,
        valid_opt,
        hero_mask_opt,
        stats6_out
    );
    ck_launch(cudaGetLastError(), "v72_critic_ev_stats");
}

}  // namespace hydra3::v72
