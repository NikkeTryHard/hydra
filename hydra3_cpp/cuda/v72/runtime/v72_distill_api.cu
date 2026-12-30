#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v72/v72_distill.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/wall.hpp"
#include "v72_distill_detail.cuh"
#include "v72_distill_trainer_detail.cuh"
#include "v72_rl_common.cuh"

namespace hydra3::v72 {
namespace detail {

V72ModelConfig make_v72_distill_model_cfg(const V72DistillConfig& d) {
    V72ModelConfig c = v72_distill_config_from_name(d.arch);
    c.enable_event_gru = c.enable_event_gru && d.enable_event_gru;
    c.enable_graph_bias = c.enable_graph_bias && d.enable_graph_bias;
    c.enable_attn_res = c.enable_attn_res && d.enable_attn_res;
    return c;
}

void launch_v72_distill_bf16_u16_to_f32(
    const std::uint16_t* src_u16,
    float* dst_f32,
    std::size_t numel,
    cudaStream_t stream
) {
    if (numel == 0U) {
        return;
    }
    v72_bf16_u16_to_f32_kernel<<<
        static_cast<unsigned int>(((numel + 7U) / 8U + 255U) / 256U),
        256U,
        0U,
        stream>>>(src_u16, dst_f32, numel);
    ck(cudaGetLastError(), "v72_bf16_u16_to_f32");
}

void launch_v72_distill_teacher_v71_soft_rank4(
    const float* teacher_val4c,
    float* rank4_soft_out,
    int games,
    cudaStream_t stream
) {
    if (games <= 0) {
        return;
    }
    v72_teacher_v71_soft_rank4_kernel<<<
        static_cast<unsigned int>((games + 255) / 256),
        256U,
        0U,
        stream>>>(teacher_val4c, rank4_soft_out, games);
    ck(cudaGetLastError(), "v72_teacher_v71_soft_rank4");
}

}  // namespace detail
}  // namespace hydra3::v72
