#pragma once
// Standalone, zero-dependency, AVX-512-friendly H3GRP2 V_grp MLP loader & forward/Jacobian
// evaluator (91,772B H3GRP2 binary ABI). Shared cleanly across TPU host and CUDA host without
// pulling in mahcu_tpu_belief_search.hpp or colliding with hydra3::tpu_host::H3Grp2Mlp.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

// clang-format off
#include "h3grp2_mlp/types.hpp"
#include "h3grp2_mlp/mlp.hpp"
#include "h3grp2_mlp/kernels.hpp"
#include "h3grp2_mlp/eval.hpp"
#include "h3grp2_mlp/io.hpp"
// clang-format on
