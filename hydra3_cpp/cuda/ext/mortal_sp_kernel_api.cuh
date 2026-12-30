#pragma once

#include <cuda_runtime.h>

#include "mortal_sp_args.cuh"

namespace hydra3::ext::mortal_detail {

void launch_mortal_sp_prep(const SpPrepArgs& a, unsigned int grid, cudaStream_t stream);
void launch_mortal_sp_build_wave(const SpBuildWaveArgs& a, cudaStream_t stream);
void launch_mortal_sp_worker(const SpWorkerArgs& a, unsigned int workers, cudaStream_t stream);
void launch_mortal_sp_hi_reduce(const SpHiReduceArgs& a, unsigned int grid, cudaStream_t stream);
void launch_mortal_sp_hopper_build_unified(const SpHopperBuildUnifiedArgs& a, cudaStream_t stream);
void launch_mortal_sp_hopper_unified_worker(
    const SpHopperUnifiedWorkerArgs& a,
    unsigned int workers,
    cudaStream_t stream
);
void launch_mortal_sp_hopper_hi_reduce(
    const SpHopperHiReduceArgs& a,
    unsigned int grid,
    cudaStream_t stream
);
void launch_mortal_sp_write_obs(const SpWriteObsArgs& a, unsigned int grid, cudaStream_t stream);

}  // namespace hydra3::ext::mortal_detail
