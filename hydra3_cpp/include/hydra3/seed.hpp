#pragma once

#include <cstdint>
#include <string_view>

namespace hydra3 {

// Bit-exact C++23 port of hydra3.runtime.derive_seed (NumPy SeedSequence).
[[nodiscard]] std::uint64_t derive_seed(std::uint64_t root, std::string_view purpose,
                                        std::uint64_t index) noexcept;

} // namespace hydra3
