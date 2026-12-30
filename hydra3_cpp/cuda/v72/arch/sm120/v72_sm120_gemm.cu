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
);

void lt_gemm_bf16_sm120(
    const V72ModelWorkspace& ws,
    cublasOperation_t op_a,
    cublasOperation_t op_b,
    int m,
    int n,
    int k,
    const void* a,
    int lda,
    const void* b,
    int ldb,
    const void* c_in,
    void* d_out,
    int ldc,
    cudaDataType_t type_c,
    float beta,
    cudaStream_t stream
) {
    // ARCH-U2: keep fast thread-local device cache when dev_count == 1; query active device when
    // dev_count > 1 so multi-GPU Blackwell never aliases device 0.
    static const int dev_count = []() noexcept -> int {
        int cnt = 0;
        if (cudaGetDeviceCount(&cnt) != cudaSuccess || cnt <= 0) {
            (void)cudaGetLastError();
            return 1;
        }
        return cnt;
    }();
    int dev = 0;
    if (dev_count == 1) {
        thread_local int tl_dev = -1;
        if (tl_dev < 0) {
            int d = 0;
            if (cudaGetDevice(&d) == cudaSuccess) {
                tl_dev = d;
            } else {
                (void)cudaGetLastError();
                tl_dev = 0;
            }
        }
        dev = tl_dev;
    } else if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        dev = 0;
    }
    const Sm120LtKey key{
        m,
        n,
        k,
        lda,
        ldb,
        ldc,
        static_cast<int>(op_a),
        static_cast<int>(op_b),
        type_c == CUDA_R_32F ? 1 : 0,
        beta != 0.0F ? 1 : 0,
        dev
    };

    // Fast lock-free thread-local cache stores ONLY settled plans (!eligible || autotuned).
    // Unsettled plans track `calls` in process-global `reg.plans[key]` so ephemeral DDP
    // `run_ranks()` threads advance warmup monotonically and deduplicate cold autotuning.
    thread_local std::unordered_map<Sm120LtKey, Sm120LtPlan, Sm120LtKeyHash> tl_cache;
    Sm120LtPlan plan{};
    const auto tl_it = tl_cache.find(key);
    if (tl_it != tl_cache.end()) {
        plan = tl_it->second;
    } else {
        auto& reg = registry();
        bool need_autotune = false;
        std::string dkey;
        {
            std::unique_lock<std::mutex> lk(reg.mu);
            auto it = reg.plans.find(key);
            if (it == reg.plans.end()) {
                lk.unlock();
                Sm120LtPlan built = build_heuristic_plan(ws, key, op_a, op_b, type_c);
                lk.lock();
                const auto [ins_it, inserted] = reg.plans.emplace(key, built);
                if (!inserted) {
                    (void)cublasLtMatrixLayoutDestroy(built.c_desc);
                    (void)cublasLtMatrixLayoutDestroy(built.b_desc);
                    (void)cublasLtMatrixLayoutDestroy(built.a_desc);
                    (void)cublasLtMatmulDescDestroy(built.op_desc);
                }
                it = ins_it;
            }
            if (!it->second.eligible || it->second.autotuned) {
                plan = it->second;
                lk.unlock();
                tl_cache.emplace(key, plan);
            } else if (lt_autotune_disabled()) {
                it->second.autotuned = true;
                plan = it->second;
                lk.unlock();
                tl_cache.emplace(key, plan);
            } else {
                const Sm120DeviceSig sig = query_dev_sig(key.dev);
                dkey = make_disk_cache_key(sig, key);
                ensure_disk_cache_loaded_locked(reg);
                if (reg.disk_algos.find(dkey) != reg.disk_algos.end()) {
                    plan = it->second;
                    lk.unlock();
                    if (try_load_cached_algo(ws, sig, key, plan)) {
                        lk.lock();
                        auto uit = reg.plans.find(key);
                        if (uit != reg.plans.end()) {
                            uit->second.algo = plan.algo;
                            uit->second.algo_ws_bytes = plan.algo_ws_bytes;
                            uit->second.has_algo = plan.has_algo;
                            uit->second.autotuned = true;
                        }
                        lk.unlock();
                        tl_cache.emplace(key, plan);
                    } else {
                        lk.lock();
                        reg.disk_algos.erase(dkey);
                        lk.unlock();
                    }
                } else {
                    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                    const bool capturing =
                        (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
                         cap != cudaStreamCaptureStatusNone);
                    if (!capturing) {
                        if (it->second.calls < 12) {
                            ++it->second.calls;
                        }
                        if (it->second.calls >= 12) {
                            reg.cv.wait(lk, [&] {
                                return reg.inflight_dkeys.find(dkey) == reg.inflight_dkeys.end();
                            });
                            it = reg.plans.find(key);
                            if (it != reg.plans.end() && it->second.autotuned) {
                                plan = it->second;
                                lk.unlock();
                                tl_cache.emplace(key, plan);
                            } else if (reg.disk_algos.find(dkey) != reg.disk_algos.end()) {
                                plan = it->second;
                                lk.unlock();
                                if (try_load_cached_algo(ws, sig, key, plan)) {
                                    lk.lock();
                                    auto uit = reg.plans.find(key);
                                    if (uit != reg.plans.end()) {
                                        uit->second.algo = plan.algo;
                                        uit->second.algo_ws_bytes = plan.algo_ws_bytes;
                                        uit->second.has_algo = plan.has_algo;
                                        uit->second.autotuned = true;
                                    }
                                    lk.unlock();
                                    tl_cache.emplace(key, plan);
                                }
                            } else {
                                reg.inflight_dkeys.insert(dkey);
                                plan = it->second;
                                need_autotune = true;
                            }
                        } else {
                            plan = it->second;
                        }
                    } else {
                        plan = it->second;
                    }
                }
            }
        }
        if (need_autotune) {
            struct InflightGuard {
                Sm120PlanRegistry& r;
                const std::string& dk;

                ~InflightGuard() noexcept {
                    {
                        std::lock_guard<std::mutex> lk(r.mu);
                        r.inflight_dkeys.erase(dk);
                    }
                    r.cv.notify_all();
                }
            } inflight_guard{reg, dkey};

            autotune_plan_algo(ws, key, op_a, op_b, type_c, beta, stream, plan);
            if (plan.autotuned) {
                {
                    std::lock_guard<std::mutex> lk(reg.mu);
                    auto it = reg.plans.find(key);
                    if (it != reg.plans.end()) {
                        it->second.algo = plan.algo;
                        it->second.algo_ws_bytes = plan.algo_ws_bytes;
                        it->second.has_algo = plan.has_algo;
                        it->second.autotuned = true;
                    }
                }
                tl_cache.emplace(key, plan);
            }
        }
    }

    const float alpha = 1.0F;
    const void* c_ptr = (c_in != nullptr) ? c_in : d_out;
    // ARCH-U1: validate cached algo workspace requirement against active workspace capacity.
    const cublasLtMatmulAlgo_t* algo_ptr =
        (plan.has_algo && plan.algo_ws_bytes <= ws.cublas_ws_bytes) ? &plan.algo : nullptr;
    const cublasStatus_t mst = cublasLtMatmul(
        ws.cublas_lt,
        plan.op_desc,
        &alpha,
        a,
        plan.a_desc,
        b,
        plan.b_desc,
        &beta,
        c_ptr,
        plan.c_desc,
        d_out,
        plan.c_desc,
        algo_ptr,
        ws.cublas_ws,
        ws.cublas_ws_bytes,
        stream
    );
    ck_blas(mst, "v72 sm120 lt_gemm_bf16");
}

}  // namespace hydra3::v72::sm120
