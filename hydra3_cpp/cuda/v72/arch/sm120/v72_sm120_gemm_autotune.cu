#include <cublasLt.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "hydra3/v72/arch/sm120_opt.hpp"
#include "v72_sm120_gemm_detail.cuh"

namespace hydra3::v72::sm120 {
using namespace gemm_detail;

void autotune_plan_algo(
    const V72ModelWorkspace& ws,
    const Sm120LtKey& key,
    cublasOperation_t op_a,
    cublasOperation_t op_b,
    cudaDataType_t type_c,
    float beta,
    cudaStream_t stream,
    Sm120LtPlan& p
) {
    if (lt_autotune_disabled()) {
        p.autotuned = true;
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return;
    }
    p.autotuned = true;

    const Sm120DeviceSig sig = query_dev_sig(key.dev);
    if (try_load_cached_algo(ws, sig, key, p)) {
        return;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        return;
    }
    (void)cublasLtMatmulPreferenceSetAttribute(
        pref,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &ws.cublas_ws_bytes,
        sizeof(ws.cublas_ws_bytes)
    );
    constexpr int kMaxCands = 32;
    cublasLtMatmulHeuristicResult_t res[kMaxCands]{};
    int returned = 0;
    const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
        ws.cublas_lt,
        p.op_desc,
        p.a_desc,
        p.b_desc,
        p.c_desc,
        p.c_desc,
        pref,
        kMaxCands,
        res,
        &returned
    );
    (void)cublasLtMatmulPreferenceDestroy(pref);
    if (hst != CUBLAS_STATUS_SUCCESS || returned <= 1) {
        return;
    }

    const std::uint64_t a_cols = static_cast<std::uint64_t>(op_a == CUBLAS_OP_N ? key.k : key.m);
    const std::uint64_t b_cols = static_cast<std::uint64_t>(op_b == CUBLAS_OP_N ? key.n : key.k);
    const std::size_t a_bytes = static_cast<std::size_t>(key.lda) * a_cols * std::size_t{2U};
    const std::size_t b_bytes = static_cast<std::size_t>(key.ldb) * b_cols * std::size_t{2U};
    const std::size_t c_elem = (type_c == CUDA_R_32F) ? std::size_t{4U} : std::size_t{2U};
    const std::size_t c_bytes =
        static_cast<std::size_t>(key.ldc) * static_cast<std::size_t>(key.n) * c_elem;
    const std::size_t total_bytes = a_bytes + b_bytes + c_bytes;

    ScopedDeviceBuf d_buf{stream};
    if (!d_buf.alloc(total_bytes)) {
        return;
    }
    // Non-zero BF16 pattern (0x3C3C -> ~0.0115) avoids zero-skipping / cold-clock bias in autotune.
    (void)cudaMemsetAsync(d_buf.ptr, 0x3C, a_bytes + b_bytes, stream);
    (void)cudaMemsetAsync(
        static_cast<std::uint8_t*>(d_buf.ptr) + a_bytes + b_bytes,
        0,
        c_bytes,
        stream
    );
    auto* base = static_cast<std::uint8_t*>(d_buf.ptr);
    const void* ta = base;
    const void* tb = base + a_bytes;
    void* tc = base + a_bytes + b_bytes;

    ScopedCudaEvent e0{};
    ScopedCudaEvent e1{};
    if (!e0.create() || !e1.create()) {
        return;
    }

    const float alpha = 1.0F;
    float best_ms = 1.0e30F;
    bool found_winner = false;
    const int n_try = (returned < 16) ? returned : 16;
    for (int i = 0; i < n_try; ++i) {
        if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize > ws.cublas_ws_bytes ||
            algo_uses_inplace_reduction(res[i].algo)) {
            continue;
        }
        bool warm_ok = true;
        for (int w = 0; w < 2; ++w) {
            if (cublasLtMatmul(
                    ws.cublas_lt,
                    p.op_desc,
                    &alpha,
                    ta,
                    p.a_desc,
                    tb,
                    p.b_desc,
                    &beta,
                    tc,
                    p.c_desc,
                    tc,
                    p.c_desc,
                    &res[i].algo,
                    ws.cublas_ws,
                    ws.cublas_ws_bytes,
                    stream
                ) != CUBLAS_STATUS_SUCCESS) {
                warm_ok = false;
                break;
            }
        }
        if (!warm_ok) {
            continue;
        }
        (void)cudaStreamSynchronize(stream);
        // Time each launch individually and score by 2nd-smallest of 7 samples so any desktop/X11
        // context preemption spike cannot poison the cached kernel choice for the whole run!
        constexpr int kIters = 7;
        float samples[kIters]{};
        bool ok = true;
        for (int it = 0; it < kIters; ++it) {
            if (cudaEventRecord(e0.ev, stream) != cudaSuccess) {
                (void)cudaGetLastError();
                ok = false;
                break;
            }
            if (cublasLtMatmul(
                    ws.cublas_lt,
                    p.op_desc,
                    &alpha,
                    ta,
                    p.a_desc,
                    tb,
                    p.b_desc,
                    &beta,
                    tc,
                    p.c_desc,
                    tc,
                    p.c_desc,
                    &res[i].algo,
                    ws.cublas_ws,
                    ws.cublas_ws_bytes,
                    stream
                ) != CUBLAS_STATUS_SUCCESS) {
                ok = false;
                break;
            }
            if (cudaEventRecord(e1.ev, stream) != cudaSuccess ||
                cudaEventSynchronize(e1.ev) != cudaSuccess ||
                cudaEventElapsedTime(&samples[it], e0.ev, e1.ev) != cudaSuccess) {
                (void)cudaGetLastError();
                ok = false;
                break;
            }
        }
        if (ok) {
            std::sort(samples, samples + kIters);
            const float score_ms = samples[1];
            if (score_ms < best_ms) {
                best_ms = score_ms;
                p.algo = res[i].algo;
                p.algo_ws_bytes = res[i].workspaceSize;
                p.has_algo = true;
                found_winner = true;
            }
        }
    }
    if (found_winner) {
        auto& reg = registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        persist_disk_cache_algo_locked(reg, sig, key, p.algo);
    }
}

}  // namespace hydra3::v72::sm120
