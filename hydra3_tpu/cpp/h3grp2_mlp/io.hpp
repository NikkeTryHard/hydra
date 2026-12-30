#pragma once
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mlp.hpp"

namespace hydra3::vgrp {

inline void H3Grp2Mlp::set_flat_weights(const float* src, std::size_t n) {
    if (src == nullptr || n != kPayloadFloats) {
        throw std::invalid_argument("H3Grp2Mlp: expected 22936 floats");
    }
    for (std::size_t i = 0U; i < n; ++i) {
        if (!std::isfinite(src[i])) {
            throw std::invalid_argument("H3Grp2Mlp: non-finite weight");
        }
        w_[i] = src[i];
    }
    pack_aligned_weights();
    loaded_ = true;
}

inline void H3Grp2Mlp::set_weights(
    const float* w1,
    const float* b1,
    const float* w2,
    const float* b2,
    const float* w3,
    const float* b3
) {
    if (!w1 || !b1 || !w2 || !b2 || !w3 || !b3) {
        throw std::invalid_argument("H3Grp2Mlp::set_weights: null pointer");
    }
    std::array<float, kPayloadFloats> tmp{};
    std::memcpy(tmp.data() + kOffW1, w1, 3200U * sizeof(float));
    std::memcpy(tmp.data() + kOffB1, b1, 128U * sizeof(float));
    std::memcpy(tmp.data() + kOffW2, w2, 16384U * sizeof(float));
    std::memcpy(tmp.data() + kOffB2, b2, 128U * sizeof(float));
    std::memcpy(tmp.data() + kOffW3, w3, 3072U * sizeof(float));
    std::memcpy(tmp.data() + kOffB3, b3, 24U * sizeof(float));
    set_flat_weights(tmp.data(), tmp.size());
}

inline void H3Grp2Mlp::load_bytes(const std::uint8_t* data, std::size_t n) {
    if (data == nullptr || n != kTotalBytes || std::memcmp(data, kMagic, 8U) != 0) {
        throw std::runtime_error("H3Grp2Mlp: invalid size or magic (expected 91772B H3GRP2)");
    }
    std::uint32_t hdr[5];
    std::memcpy(hdr, data + 8U, 20U);
    if (std::memcmp(hdr, kHdr, 20U) != 0) {
        throw std::runtime_error("H3Grp2Mlp: unsupported header version/dimensions");
    }
    std::array<float, kPayloadFloats> tmp{};
    std::memcpy(tmp.data(), data + kHeaderBytes, kPayloadFloats * sizeof(float));
    set_flat_weights(tmp.data(), tmp.size());
}

inline void H3Grp2Mlp::load_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("H3Grp2Mlp: cannot open " + path);
    }
    const auto pos = ifs.tellg();
    if (pos < 0) {
        throw std::runtime_error("H3Grp2Mlp: cannot stat " + path);
    }
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(pos));
    ifs.seekg(0);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()))) {
        throw std::runtime_error("H3Grp2Mlp: cannot read " + path);
    }
    load_bytes(buf.data(), buf.size());
}

inline std::vector<std::uint8_t> H3Grp2Mlp::save_bytes() const {
    std::vector<std::uint8_t> out(kTotalBytes);
    std::memcpy(out.data(), kMagic, 8U);
    std::memcpy(out.data() + 8U, kHdr, 20U);
    std::memcpy(out.data() + kHeaderBytes, w_.data(), kPayloadFloats * sizeof(float));
    return out;
}

inline void H3Grp2Mlp::save_file(const std::string& path) const {
    const auto b = save_bytes();
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.write(
            reinterpret_cast<const char*>(b.data()),
            static_cast<std::streamsize>(b.size())
        )) {
        throw std::runtime_error("H3Grp2Mlp: cannot write " + path);
    }
}

inline void H3Grp2Mlp::reset() noexcept {
    loaded_ = false;
}

inline bool H3Grp2Mlp::is_loaded() const noexcept {
    return loaded_;
}
}  // namespace hydra3::vgrp
