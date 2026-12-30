#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../v72_critic_replay.cuh"
#include "../v72_rl_common.cuh"
#include "../v72_terminal_critic.cuh"
#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/v72/all_actions_qpriv.hpp"
#include "hydra3/v72/arch/gh200_opt.hpp"
#include "hydra3/v72/arch/sm120_opt.hpp"
#include "hydra3/v72/v72_config.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v72_wave4_ops.hpp"
#include "mahcu/aivat.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/wall.hpp"
#include "rl_arena.cuh"
#include "rl_common.cuh"
#include "rl_detail.cuh"
#include "rl_kernels.cuh"
#include "rl_state.cuh"
#include "rl_types.cuh"

namespace hydra3::v72 {
bool read_v72_safetensors_metadata_gen(const std::string& path, std::int64_t& gen_out);
V72RlSummary run_v72_grad_snr_bench(const V72RlConfig& cfg);
}  // namespace hydra3::v72

namespace hydra3::v72::rl {

using detail::ck;

}  // namespace hydra3::v72::rl
