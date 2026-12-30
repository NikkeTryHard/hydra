#pragma once

#include <cuda_runtime.h>

#include "mortal_net_common.cuh"

namespace hydra3::ext::mortal_detail {

void launch_mortal_stem_im2col(const StemIm2ColArgs& a, cudaStream_t stream);
void launch_mortal_stem_im2col_tiled(const StemIm2ColTiledArgs& a, cudaStream_t stream);
void launch_mortal_bn_mish_im2col(const BnMishIm2ColArgs& a, cudaStream_t stream);
void launch_mortal_bn_mish_im2col_hopper(
    const BnMishIm2ColHopperArgs& a,
    unsigned int smem_bytes,
    cudaStream_t stream
);
void launch_mortal_bn_mish_im2col_hopper_f32(
    const BnMishIm2ColHopperF32Args& a,
    unsigned int smem_bytes,
    cudaStream_t stream
);
void launch_mortal_set_real_b(int* dst, int val, cudaStream_t stream);
void launch_mortal_ca_resadd(const CaResAddFusedArgs& a, cudaStream_t stream);
void launch_mortal_ca_resadd_hopper(const CaResAddHopperArgs& a, cudaStream_t stream);
void launch_mortal_ca_resadd_hopper_f32(const CaResAddHopperF32Args& a, cudaStream_t stream);
void launch_mortal_bias_mish(const BiasMishArgs& a, cudaStream_t stream);
void launch_mortal_dueling_dqn(const DuelingDqnArgs& a, cudaStream_t stream);
void launch_mortal_cast_f32_bf16(const CastF32ToBf16Args& a, cudaStream_t stream);
void launch_mortal_cast_f32_bf16_padded_rows(
    const CastF32ToBf16PaddedRowsArgs& a,
    cudaStream_t stream
);

}  // namespace hydra3::ext::mortal_detail
