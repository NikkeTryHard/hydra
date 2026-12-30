#pragma once

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "hydra3/v72/v72_eval.hpp"
#include "hydra3/v72/v72_search_r34.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire_v71.hpp"

namespace {

inline void fill_desc(std::int8_t* dst, int mahcu_act, int kind, int face, int is_red = 0) {
    std::memset(dst, 0, 16U);
    dst[mahcu::token_wire_detail::kActionId] = static_cast<std::int8_t>(mahcu_act);
    dst[mahcu::token_wire_detail::kActionKind] = static_cast<std::int8_t>(kind);
    dst[mahcu::token_wire_detail::kActionPrimaryFace] = static_cast<std::int8_t>(face);
    dst[mahcu::token_wire_detail::kActionPrimaryRed] = static_cast<std::int8_t>(is_red);
}

}  // namespace
