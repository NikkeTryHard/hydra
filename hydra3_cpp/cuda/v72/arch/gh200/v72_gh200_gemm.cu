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
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "v72_gh200_gemm_cache_detail.cuh"

namespace hydra3::v72::gh200 {
using namespace gemm_detail;

bool autotune_plan_algo(
    cublasLtHandle_t lt_handle,
    void* lt_ws,
    std::size_t lt_ws_bytes,
    const Gh200LtKey& key,
    cublasOperation_t op_a,
    cublasOperation_t op_b,
    cudaDataType_t type_c,
    float beta,
    cudaStream_t stream,
    Gh200LtPlan& p
);

void lt_gemm_bf16_gh200(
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
    // Isolate secondary stream_dw onto its own cuBLASLt handle + workspace so concurrent
    // dW || dX GEMMs on GH200 never race on ws.cublas_ws.
    const bool use_dw_ctx =
        (ws.gh200_exec.stream_dw != nullptr && stream == ws.gh200_exec.stream_dw &&
         ws.gh200_exec.dw_cublas_lt != nullptr && ws.gh200_exec.dw_cublas_ws != nullptr);
    const cublasLtHandle_t lt_handle = use_dw_ctx ? ws.gh200_exec.dw_cublas_lt : ws.cublas_lt;
    void* const lt_ws = use_dw_ctx ? ws.gh200_exec.dw_cublas_ws : ws.cublas_ws;
    const std::size_t lt_ws_bytes =
        use_dw_ctx ? ws.gh200_exec.dw_cublas_ws_bytes : ws.cublas_ws_bytes;

    // Always query current CUDA device (~15ns TLS read) so single-thread multi-GPU DDP loops
    // across 4x GH200 ranks never alias another rank's device key.
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        dev = 0;
    }
    const int in_place_cd = (c_in == nullptr || c_in == d_out) ? 1 : 0;
    const Gh200LtKey key{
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
        in_place_cd,
        dev
    };

    // Fast lock-free thread-local cache stores ONLY settled plans (!eligible || autotuned).
    // Unsettled plans track `calls` in process-global `reg.plans[key]` so ephemeral DDP
    // `run_ranks()` threads advance warmup monotonically and deduplicate cold autotuning.
    thread_local std::unordered_map<Gh200LtKey, Gh200LtPlan, Gh200LtKeyHash> tl_cache;
    Gh200LtPlan plan{};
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
                Gh200LtPlan built =
                    build_heuristic_plan(lt_handle, lt_ws_bytes, key, op_a, op_b, type_c);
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
                const Gh200DeviceSig sig = query_dev_sig(key.dev);
                dkey = make_disk_cache_key(sig, key);
                ensure_disk_cache_loaded_locked(reg);
                if (reg.disk_algos.find(dkey) != reg.disk_algos.end()) {
                    plan = it->second;
                    lk.unlock();
                    if (try_load_cached_algo(lt_handle, lt_ws_bytes, sig, key, plan)) {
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
                                if (try_load_cached_algo(lt_handle, lt_ws_bytes, sig, key, plan)) {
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
                Gh200PlanRegistry& r;
                const std::string& dk;

                ~InflightGuard() noexcept {
                    {
                        std::lock_guard<std::mutex> lk(r.mu);
                        r.inflight_dkeys.erase(dk);
                    }
                    r.cv.notify_all();
                }
            } inflight_guard{reg, dkey};

            // Drain companion stream_dw / active_stream before cold autotune so dX timing never
            // races live dW GEMMs (or vice versa).
            auto sync_if_not_capturing = [](cudaStream_t s) noexcept {
                if (s == nullptr) {
                    return;
                }
                cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(s, &cs) == cudaSuccess &&
                    cs == cudaStreamCaptureStatusNone) {
                    (void)cudaStreamSynchronize(s);
                }
            };
            sync_if_not_capturing(stream);
            if (ws.gh200_exec.stream_dw != nullptr && ws.gh200_exec.stream_dw != stream) {
                sync_if_not_capturing(ws.gh200_exec.stream_dw);
            }
            if (ws.active_stream != nullptr && ws.active_stream != stream &&
                ws.active_stream != ws.gh200_exec.stream_dw) {
                sync_if_not_capturing(ws.active_stream);
            }

            if (autotune_plan_algo(
                    lt_handle,
                    lt_ws,
                    lt_ws_bytes,
                    key,
                    op_a,
                    op_b,
                    type_c,
                    beta,
                    stream,
                    plan
                )) {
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
    // ARCH-U1: validate cached algo workspace & in-place/out-of-place eligibility before launch.
    const cublasLtMatmulAlgo_t* algo_ptr = (plan.has_algo && plan.algo_ws_bytes <= lt_ws_bytes &&
                                            algo_allowed_for_key(plan.algo, key.in_place_cd))
        ? &plan.algo
        : nullptr;
    const cublasStatus_t mst = cublasLtMatmul(
        lt_handle,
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
        lt_ws,
        lt_ws_bytes,
        stream
    );
    ck_blas(mst, "v72 gh200 lt_gemm_bf16");
}

}  // namespace hydra3::v72::gh200
