#pragma once

#include "v72_gh200_swiglu_evt_config.cuh"

namespace hydra3::v72::gh200::evt_detail {

[[nodiscard]] bool launch_singlepass_gateup_swiglu_fwd_w256_f512(
    const GateUpSwigluFwdEvtConfig& cfg,
    const GateUpSwigluFwdEvtViews& v,
    int dev,
    cudaStream_t stream
) noexcept;

}  // namespace hydra3::v72::gh200::evt_detail
