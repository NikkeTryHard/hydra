#pragma once

#include <cuda_runtime_api.h>

namespace hydra3::kernels::v8 {

// Slice 3: Unified [4 x 37] hidden-tile belief conservation layer (CD1).
//
// Zones: {Opp1, Opp2, Opp3, WallBag}.
// Faces: 0..33 standard tiles (5m/5p/5s black cap 3; all others cap 4),
//        34..36 red fives (cap 1 each).
// Both forward and backward kernels run 1 warp per state with 0 B SMEM and
// STACK: 0 on both sm_90a and sm_120a.

inline constexpr int kCd1Zones = 4;
inline constexpr int kCd1Faces37 = 37;
inline constexpr int kCd1StateFloats = 148;

static_assert(kCd1StateFloats == kCd1Zones * kCd1Faces37);

struct Cd1BregmanConfig {
    int batch = 0;
    int max_iters = 20;
    float tol = 1.0e-5f;
    float eps = 1.0e-12f;
};

// INVARIANT (KILL-06): `box_cap_4x37_opt` defaults to nullptr (exact Sinkhorn
// fast path) and MUST NEVER encode public genbutsu / opp_furiten_by_discard
// ownership zeroing. Box caps enforce only structural tile caps (u_j=0 kabe,
// black-5 <= 3, red-5 <= 1, deterministic kuikae exclusions).
struct Cd1FwdViews {
    const float* logits_4x37 = nullptr;
    const float* row_sums_4 = nullptr;
    const float* col_sums_37 = nullptr;
    const float* box_cap_4x37_opt = nullptr;
    float* probs_4x37_out = nullptr;
};

struct Cd1SchurBwdConfig {
    int batch = 0;
    float tikhonov_damp = 1.0e-6f;
    float box_eps = 1.0e-6f;
    float loss_scale = 1.0f;
    bool fused_kl_mode = false;
    bool normalize_by_unseen = false;
};

// Supports both General VJP (`fused_kl_mode=false`, `d_probs_or_targets_4x37`
// holds dL/dP) and Pole-Free Fused KL (`fused_kl_mode=true`, holds target
// counts T_ij to avoid 0/0 poles under FP32 probability underflow). Passing
// `row_sums_4` and `col_sums_37` directly allows exact active-support masking.
struct Cd1BwdViews {
    const float* probs_4x37 = nullptr;
    const float* row_sums_4 = nullptr;
    const float* col_sums_37 = nullptr;
    const float* box_cap_4x37_opt = nullptr;
    const float* d_probs_or_targets_4x37 = nullptr;
    float* d_logits_4x37_out = nullptr;
};

void launch_v8_cd1_bregman_dykstra_4x37_fwd(
    const Cd1BregmanConfig& cfg,
    const Cd1FwdViews& v,
    cudaStream_t stream
);

void launch_v8_cd1_schur_4x4_vjp_bwd(
    const Cd1SchurBwdConfig& cfg,
    const Cd1BwdViews& v,
    cudaStream_t stream
);

}  // namespace hydra3::kernels::v8
