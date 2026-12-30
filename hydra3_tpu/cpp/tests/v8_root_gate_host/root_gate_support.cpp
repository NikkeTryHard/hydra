#include "tests/v8_root_gate_host/host_tests.hpp"

namespace hydra3_tpu_tests::v8_root_gate_host {

std::uint16_t f32_to_bf16(float v) noexcept {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(v);
    return static_cast<std::uint16_t>(u >> 16U);
}

void set_tok(std::vector<std::uint16_t>& tok, int b, int row, int col, float val) noexcept {
    tok[static_cast<std::size_t>(b) * kRootGateTokStride +
        static_cast<std::size_t>(row) * kRootGateTokCols + static_cast<std::size_t>(col)] =
        f32_to_bf16(val);
}

void set_desc(
    std::vector<std::int8_t>& desc,
    int b,
    int slot,
    int kind,
    int face,
    int red,
    int from_draw
) noexcept {
    std::int8_t* p = desc.data() +
        static_cast<std::size_t>(b) * kRootGateMaxActions * kRootGateDescStride +
        static_cast<std::size_t>(slot) * kRootGateDescStride;
    p[kDescColKind] = static_cast<std::int8_t>(kind);
    p[kDescColPrimaryFace] = static_cast<std::int8_t>(face);
    p[kDescColPrimaryRed] = static_cast<std::int8_t>(red);
    p[kDescColFromDraw] = static_cast<std::int8_t>(from_draw);
}

bool near(double a, double b, double eps) noexcept {
    return std::abs(a - b) <= eps;
}

}  // namespace hydra3_tpu_tests::v8_root_gate_host
