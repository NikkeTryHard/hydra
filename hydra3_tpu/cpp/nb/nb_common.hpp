#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace hydra3::tpu_nb {

inline constexpr std::uint64_t kJointDfaMask34 = (1ULL << 34U) - 1ULL;
inline constexpr int kJointDfaFaces = 34;
inline constexpr int kJointDfaOpps = 3;

}  // namespace hydra3::tpu_nb
