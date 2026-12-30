// Imaginary-deal state download and VR-3 device-weight upload API.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../aivat_launch.hpp"
#include "../fast_launch.hpp"
#include "../fast_state.hpp"
#include "mahcu/aivat.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"

namespace mahcu {

void imag_deal_download_states(
    const CudaBatch& imag_batch,
    const EngineConfig& config,
    State* out,
    int count,
    void* cuda_stream
) {
    if (count <= 0 || out == nullptr) {
        return;
    }
    fast::DeviceBatch fb{};
    Tables tables{};
    imag_batch.get_fast_device_handles(&fb, &tables);
    const int n = (count < fb.games) ? count : fb.games;
    if (n <= 0) {
        return;
    }
    fb.games = n;
    auto stream = static_cast<cudaStream_t>(cuda_stream);

    struct DevUnpackGuard {
        State* states = nullptr;
        u32* deals = nullptr;

        DevUnpackGuard() = default;
        DevUnpackGuard(const DevUnpackGuard&) = delete;
        DevUnpackGuard& operator=(const DevUnpackGuard&) = delete;

        ~DevUnpackGuard() {
            if (states != nullptr) {
                (void)cudaFree(states);
            }
            if (deals != nullptr) {
                (void)cudaFree(deals);
            }
        }
    } guard{};

    auto ck = [](cudaError_t err, const char* what) {
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("imag_deal_download_states ") + what + ": " + cudaGetErrorString(err)
            );
        }
    };
    const std::size_t n_u = static_cast<std::size_t>(n);
    ck(cudaMalloc(&guard.states, n_u * sizeof(State)), "cudaMalloc states");
    ck(cudaMalloc(&guard.deals, n_u * sizeof(u32)), "cudaMalloc deals");
    fast::launch_unpack_states(fb, guard.states, guard.deals, tables, config, stream);
    ck(cudaGetLastError(), "launch_unpack_states");
    ck(cudaMemcpyAsync(out, guard.states, n_u * sizeof(State), cudaMemcpyDeviceToHost, stream),
       "cudaMemcpyAsync states");
    ck(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
}

AivatV28DeviceWeights::~AivatV28DeviceWeights() {
    reset();
}

AivatV28DeviceWeights::AivatV28DeviceWeights(AivatV28DeviceWeights&& other) noexcept
    : d_weights(other.d_weights), generation(other.generation) {
    other.d_weights = nullptr;
    other.generation = 0U;
}

AivatV28DeviceWeights& AivatV28DeviceWeights::operator=(AivatV28DeviceWeights&& other) noexcept {
    if (this != &other) {
        reset();
        d_weights = other.d_weights;
        generation = other.generation;
        other.d_weights = nullptr;
        other.generation = 0U;
    }
    return *this;
}

void AivatV28DeviceWeights::reset() noexcept {
    if (d_weights != nullptr) {
        (void)cudaFree(d_weights);
        d_weights = nullptr;
    }
}

void AivatV28DeviceWeights::load_flat_weights(
    const float* weights,
    std::size_t n_floats,
    void* cuda_stream
) {
    if (weights == nullptr || n_floats != kH3Grp2PayloadFloats) {
        throw std::invalid_argument("AivatV28DeviceWeights: expected 22936 floats");
    }
    for (std::size_t i = 0U; i < n_floats; ++i) {
        if (!std::isfinite(weights[i])) {
            throw std::invalid_argument("AivatV28DeviceWeights: non-finite weight");
        }
    }

    constexpr std::size_t kOffW1 = 0U;
    constexpr std::size_t kOffB1 = 3200U;
    constexpr std::size_t kOffW2 = 3328U;
    constexpr std::size_t kOffB2 = 19712U;
    constexpr std::size_t kOffW3 = 19840U;
    constexpr std::size_t kOffB3 = 22912U;

    std::vector<float> packed(kH3Grp2DevTotalFloats, 0.0F);
    for (std::size_t j = 0U; j < 128U; ++j) {
        for (std::size_t i = 0U; i < 25U; ++i) {
            packed[kH3Grp2DevW1Off + i * 128U + j] = weights[kOffW1 + j * 25U + i];
        }
    }
    std::memcpy(packed.data() + kH3Grp2DevB1Off, weights + kOffB1, 128U * sizeof(float));
    for (std::size_t j = 0U; j < 128U; ++j) {
        for (std::size_t i = 0U; i < 128U; ++i) {
            packed[kH3Grp2DevW2Off + i * 128U + j] = weights[kOffW2 + j * 128U + i];
        }
    }
    std::memcpy(packed.data() + kH3Grp2DevB2Off, weights + kOffB2, 128U * sizeof(float));
    for (std::size_t j = 0U; j < 24U; ++j) {
        for (std::size_t i = 0U; i < 128U; ++i) {
            packed[kH3Grp2DevW3Off + i * 32U + j] = weights[kOffW3 + j * 128U + i];
        }
    }
    std::memcpy(packed.data() + kH3Grp2DevB3Off, weights + kOffB3, 24U * sizeof(float));

    const std::size_t dev_bytes = kH3Grp2DevTotalFloats * sizeof(float);
    if (d_weights == nullptr) {
        const cudaError_t err = cudaMalloc(&d_weights, dev_bytes);
        if (err != cudaSuccess) {
            d_weights = nullptr;
            throw std::runtime_error(
                std::string("AivatV28DeviceWeights cudaMalloc: ") + cudaGetErrorString(err)
            );
        }
    }
    if (cuda_stream != nullptr) {
        auto stream = static_cast<cudaStream_t>(cuda_stream);
        const cudaError_t cp_err =
            cudaMemcpyAsync(d_weights, packed.data(), dev_bytes, cudaMemcpyHostToDevice, stream);
        if (cp_err != cudaSuccess) {
            throw std::runtime_error(
                std::string("AivatV28DeviceWeights cudaMemcpyAsync: ") + cudaGetErrorString(cp_err)
            );
        }
        const cudaError_t sy_err = cudaStreamSynchronize(stream);
        if (sy_err != cudaSuccess) {
            throw std::runtime_error(
                std::string("AivatV28DeviceWeights cudaStreamSynchronize: ") +
                cudaGetErrorString(sy_err)
            );
        }
    } else {
        const cudaError_t cp_err =
            cudaMemcpy(d_weights, packed.data(), dev_bytes, cudaMemcpyHostToDevice);
        if (cp_err != cudaSuccess) {
            throw std::runtime_error(
                std::string("AivatV28DeviceWeights cudaMemcpy: ") + cudaGetErrorString(cp_err)
            );
        }
    }
    ++generation;
}

void AivatV28DeviceWeights::load_bytes(
    const std::uint8_t* data,
    std::size_t n_bytes,
    void* cuda_stream
) {
    if (data == nullptr || n_bytes != kH3Grp2TotalBytes ||
        std::memcmp(data, kH3Grp2Magic, 8U) != 0) {
        throw std::runtime_error(
            "AivatV28DeviceWeights: invalid size or magic (expected 91772B H3GRP2)"
        );
    }
    std::uint32_t hdr[5] = {};
    std::memcpy(hdr, data + 8U, 20U);
    if (std::memcmp(hdr, kH3Grp2Header, 20U) != 0) {
        throw std::runtime_error("AivatV28DeviceWeights: unsupported header version/dimensions");
    }
    std::vector<float> flat(kH3Grp2PayloadFloats, 0.0F);
    std::memcpy(flat.data(), data + kH3Grp2HeaderBytes, kH3Grp2PayloadFloats * sizeof(float));
    load_flat_weights(flat.data(), flat.size(), cuda_stream);
}

void AivatV28DeviceWeights::load_file(const std::string& path, void* cuda_stream) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("AivatV28DeviceWeights: cannot open " + path);
    }
    const auto pos = ifs.tellg();
    if (pos < 0) {
        throw std::runtime_error("AivatV28DeviceWeights: cannot stat " + path);
    }
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(pos));
    ifs.seekg(0);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()))) {
        throw std::runtime_error("AivatV28DeviceWeights: cannot read " + path);
    }
    load_bytes(buf.data(), buf.size(), cuda_stream);
}

}  // namespace mahcu
