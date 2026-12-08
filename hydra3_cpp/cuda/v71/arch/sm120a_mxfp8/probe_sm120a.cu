#include <cuda_runtime.h>

#include <mutex>
#include <unordered_map>

#include "hydra3/kernels/v8_arch_dispatch.cuh"
#include "hydra3/v71/arch/sm120a_mxfp8.cuh"

namespace hydra3::v71 {

namespace {

__global__ __launch_bounds__(32, 1) void v71_mxfp8_sm120a_probe_kernel(int* out) {
    if (threadIdx.x == 0U && blockIdx.x == 0U) {
#if HYDRA3_V8_SM120A
        *out = 1;
#else
        *out = 0;
#endif
    }
}

struct ScopedCudaDevice {
    int prev_dev = -1;
    bool switched = false;

    ScopedCudaDevice() = default;
    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice(ScopedCudaDevice&&) = delete;
    ScopedCudaDevice& operator=(ScopedCudaDevice&&) = delete;

    bool enter(int target_dev, int current_dev, bool has_current) noexcept {
        if (has_current && current_dev == target_dev) {
            return true;
        }
        if (cudaSetDevice(target_dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        prev_dev = has_current ? current_dev : -1;
        switched = has_current && (current_dev != target_dev);
        return true;
    }

    ~ScopedCudaDevice() {
        if (switched && prev_dev >= 0) {
            if (cudaSetDevice(prev_dev) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }
};

struct ScopedCudaInt {
    int* ptr = nullptr;

    ScopedCudaInt() = default;
    ScopedCudaInt(const ScopedCudaInt&) = delete;
    ScopedCudaInt& operator=(const ScopedCudaInt&) = delete;
    ScopedCudaInt(ScopedCudaInt&&) = delete;
    ScopedCudaInt& operator=(ScopedCudaInt&&) = delete;

    ~ScopedCudaInt() {
        if (ptr != nullptr) {
            if (cudaFree(ptr) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }
};

struct ScopedCudaStream {
    cudaStream_t stream = nullptr;

    ScopedCudaStream() = default;
    ScopedCudaStream(const ScopedCudaStream&) = delete;
    ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;
    ScopedCudaStream(ScopedCudaStream&&) = delete;
    ScopedCudaStream& operator=(ScopedCudaStream&&) = delete;

    ~ScopedCudaStream() {
        if (stream != nullptr) {
            if (cudaStreamDestroy(stream) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }
};

struct Sm120aProbeResult {
    bool supported = false;
    bool cacheable = true;
};

[[nodiscard]] bool is_transient_probe_error(cudaError_t err) noexcept {
    return err == cudaErrorStreamCaptureUnsupported || err == cudaErrorStreamCaptureInvalidated ||
        err == cudaErrorStreamCaptureImplicit || err == cudaErrorMemoryAllocation;
}

[[nodiscard]] Sm120aProbeResult probe_sm120a_cubin_on_device(
    int dev,
    int cur_dev,
    bool has_cur_dev
) noexcept {
    ScopedCudaDevice dev_guard;
    if (!dev_guard.enter(dev, cur_dev, has_cur_dev)) {
        return {false, false};
    }

    cudaFuncAttributes attr{};
    const cudaError_t attr_err = cudaFuncGetAttributes(&attr, v71_mxfp8_sm120a_probe_kernel);
    if (attr_err != cudaSuccess) {
        (void)cudaGetLastError();
        return {false, !is_transient_probe_error(attr_err)};
    }

    ScopedCudaInt d_flag;
    const cudaError_t alloc_err = cudaMalloc(&d_flag.ptr, sizeof(int));
    if (alloc_err != cudaSuccess) {
        (void)cudaGetLastError();
        return {false, !is_transient_probe_error(alloc_err)};
    }

    ScopedCudaStream probe_stream;
    const cudaError_t stream_err =
        cudaStreamCreateWithFlags(&probe_stream.stream, cudaStreamNonBlocking);
    if (stream_err != cudaSuccess) {
        (void)cudaGetLastError();
        return {false, !is_transient_probe_error(stream_err)};
    }

    v71_mxfp8_sm120a_probe_kernel<<<1U, 1U, 0U, probe_stream.stream>>>(d_flag.ptr);
    const cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        return {false, !is_transient_probe_error(launch_err)};
    }

    int h_flag = 0;
    const cudaError_t copy_err = cudaMemcpyAsync(
        &h_flag,
        d_flag.ptr,
        sizeof(int),
        cudaMemcpyDeviceToHost,
        probe_stream.stream
    );
    if (copy_err != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaStreamSynchronize(probe_stream.stream);
        (void)cudaGetLastError();
        return {false, !is_transient_probe_error(copy_err)};
    }

    const cudaError_t sync_err = cudaStreamSynchronize(probe_stream.stream);
    if (sync_err != cudaSuccess) {
        (void)cudaGetLastError();
        return {false, !is_transient_probe_error(sync_err)};
    }
    return {h_flag == 1, true};
}

struct Sm120aSupportCache {
    std::mutex mu;
    std::unordered_map<int, bool> by_device;
};

Sm120aSupportCache& sm120a_support_cache() noexcept {
    static Sm120aSupportCache cache;
    return cache;
}

}  // namespace

bool v71_mxfp8_sm120a_supported(int device) noexcept {
    try {
        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
            (void)cudaGetLastError();
            return false;
        }
        int cur_dev = -1;
        const bool has_cur_dev = (cudaGetDevice(&cur_dev) == cudaSuccess);
        if (!has_cur_dev) {
            (void)cudaGetLastError();
        }
        const int dev = (device < 0) ? cur_dev : device;
        if (dev < 0 || dev >= dev_count) {
            return false;
        }

        auto& cache = sm120a_support_cache();
        std::lock_guard<std::mutex> lock(cache.mu);
        if (const auto it = cache.by_device.find(dev); it != cache.by_device.end()) {
            return it->second;
        }

        int major = 0;
        int minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (major != 12 || minor != 0) {
            cache.by_device.emplace(dev, false);
            return false;
        }
        if (hydra3::kernels::v8::make_v8_device_caps(major, minor, 0, 0, 0).arch !=
            hydra3::kernels::v8::V8Arch::Sm120a) {
            cache.by_device.emplace(dev, false);
            return false;
        }

        const Sm120aProbeResult probe = probe_sm120a_cubin_on_device(dev, cur_dev, has_cur_dev);
        if (probe.cacheable) {
            cache.by_device.emplace(dev, probe.supported);
        }
        return probe.supported;
    } catch (...) {
        return false;
    }
}

}  // namespace hydra3::v71
