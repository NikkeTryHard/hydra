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

void launch_v72_logsoftmax_sample(
    const RlSampleV72Config& cfg,
    const RlSampleV72Views& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>((cfg.batch + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_logsoftmax_sample_kernel<<<blks, kThreads, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_logsoftmax_sample");
}

void launch_v72_rl_reg_loss_bwd(
    const RlRegV72Config& cfg,
    const RlRegV72Views& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>((cfg.batch + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_rl_reg_loss_bwd_kernel<<<blks, kThreads, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_rl_reg_loss_bwd");
}

void launch_v72_rl_cautious_adamw_anchor(
    const RlAdamWAnchorConfig& cfg,
    const RlAdamWAnchorViews& v,
    cudaStream_t stream
) {
    if (cfg.numel == 0U) {
        return;
    }
    const Sz n4 = (cfg.numel + 3U) / 4U;
    const unsigned int blks = static_cast<unsigned int>((n4 + 255U) / 256U);
    v72_rl_cautious_adamw_anchor_kernel<<<blks, 256U, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_rl_cautious_adamw_anchor");
}

void launch_v72_compute_v_exp(int batch, const RlExpectedValViews& v, cudaStream_t stream) {
    if (batch <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((batch + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_compute_v_exp_kernel<<<blks, kThreads, 0U, stream>>>(batch, v);
    ck_launch(cudaGetLastError(), "v72_compute_v_exp");
}

void launch_v72_compute_v_state_from_rk4(
    int batch,
    const float* v_rk4_act_b4,
    const float* lane_lambda_opt,
    V72UtilityMode utility_mode,
    float default_lambda,
    float* v_exp_out,
    cudaStream_t stream
) {
    if (batch <= 0 || v_rk4_act_b4 == nullptr || v_exp_out == nullptr) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((batch + 255) / 256);
    v72_compute_v_state_from_rk4_kernel<<<blks, 256U, 0U, stream>>>(
        batch,
        v_rk4_act_b4,
        lane_lambda_opt,
        utility_mode,
        default_lambda,
        v_exp_out
    );
    ck_launch(cudaGetLastError(), "v72_compute_v_state_from_rk4");
}

void launch_v72_compute_boot_v_exp4(const RlBootVExpArgs& a, cudaStream_t stream) {
    if (a.games <= 0) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>((a.games + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_compute_boot_v_exp4_kernel<<<blks, kThreads, 0U, stream>>>(a);
    ck_launch(cudaGetLastError(), "v72_compute_boot_v_exp4");
}

void launch_v72_gae_expected_sarsa(
    const RlGaeV72Config& cfg,
    const RlGaeV72Views& v,
    cudaStream_t stream
) {
    if (cfg.games <= 0 || cfg.horizon <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((cfg.games + 255) / 256);
    v72_gae_expected_sarsa_kernel<<<blks, 256U, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_gae_expected_sarsa");
}

void launch_v72_scatter_chosen_q_targets(
    int batch,
    const RlScatterChosenQViews& v,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((batch + 255) / 256);
    v72_scatter_chosen_q_targets_kernel<<<blks, 256U, 0U, stream>>>(batch, v);
    ck_launch(cudaGetLastError(), "v72_scatter_chosen_q_targets");
}

void launch_v72_extract_boot_rank4_probs(
    int games,
    const float* rank4_logits_rel,
    const std::uint8_t* cur_player_b,
    float* boot_rank4_abs_out,
    cudaStream_t stream
) {
    if (games <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((games + 255) / 256);
    v72_extract_boot_rank4_probs_kernel<<<blks, 256U, 0U, stream>>>(
        games,
        rank4_logits_rel,
        cur_player_b,
        boot_rank4_abs_out
    );
    ck_launch(cudaGetLastError(), "v72_extract_boot_rank4_probs");
}

void launch_v72_extract_act_rank4_probs(
    int games,
    const float* rank4_logits_rel,
    float* act_rank4_out,
    cudaStream_t stream
) {
    if (games <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((games + 255) / 256);
    v72_extract_act_rank4_probs_kernel<<<blks, 256U, 0U, stream>>>(
        games,
        rank4_logits_rel,
        act_rank4_out
    );
    ck_launch(cudaGetLastError(), "v72_extract_act_rank4_probs");
}

void launch_v72_gae_4seat_semimdp(
    const RlSeatGaeV72Config& cfg,
    const RlSeatGaeV72Views& v,
    cudaStream_t stream
) {
    if (cfg.games <= 0 || cfg.horizon <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((cfg.games + 127) / 128);
    v72_gae_4seat_semimdp_kernel<<<blks, 128U, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_gae_4seat_semimdp");
    if (v.opp_cv_unit_out_tb != nullptr) {
        v72_opp_cv_unit_trace_kernel<<<blks, 128U, 0U, stream>>>(cfg, v);
        ck_launch(cudaGetLastError(), "v72_opp_cv_unit_trace");
    }
}

void launch_v72_public_entropy_stats(
    int games,
    const RlPublicCritStatsViews& v,
    cudaStream_t stream
) {
    if (games <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((games + 255) / 256);
    v72_public_entropy_stats_kernel<<<blks, 256U, 0U, stream>>>(games, v);
    ck_launch(cudaGetLastError(), "v72_public_entropy_stats");
}

void launch_v72_stage2b_revkl_bwd(
    const RlStage2BRevKlConfig& cfg,
    const RlStage2BRevKlViews& v,
    cudaStream_t stream
) {
    if (cfg.games <= 0) {
        return;
    }
    const unsigned int blks = static_cast<unsigned int>((cfg.games + 255) / 256);
    v72_stage2b_revkl_bwd_kernel<<<blks, 256U, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_stage2b_revkl_bwd");
}

void launch_v72_sparse_contrast_bwd(
    const RlSparseContrastConfig& cfg,
    const RlSparseContrastViews& v,
    cudaStream_t stream
) {
    if (cfg.num_forks <= 0) {
        return;
    }
    const unsigned int blks =
        static_cast<unsigned int>((cfg.num_forks + kWarpsPerBlk - 1) / kWarpsPerBlk);
    v72_sparse_contrast_bwd_kernel<<<blks, kThreads, 0U, stream>>>(cfg, v);
    ck_launch(cudaGetLastError(), "v72_sparse_contrast_bwd");
}

}  // namespace hydra3::v72
