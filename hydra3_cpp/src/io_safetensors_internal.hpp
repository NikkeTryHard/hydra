#pragma once

#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>

#include "hydra3/io_safetensors.hpp"

namespace hydra3::safetensors_detail {

inline constexpr std::size_t kMaxHeaderBytes = 100U * 1024U * 1024U;  // 100 MiB spec cap

[[nodiscard]] inline std::size_t checked_mul_size(std::size_t a, std::size_t b, const char* what) {
    if (b != 0U && a > (std::numeric_limits<std::size_t>::max() / b)) {
        throw std::overflow_error(what);
    }
    return a * b;
}

void parse_header(
    std::string_view header_sv,
    std::size_t payload_len,
    std::map<std::string, std::string>& metadata,
    std::map<std::string, StTensorInfo>& tensors
);

}  // namespace hydra3::safetensors_detail
