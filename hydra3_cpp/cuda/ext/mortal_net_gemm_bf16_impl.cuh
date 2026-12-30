#pragma once

#include "mortal_net_guards.cuh"
#include "mortal_net_workspace.cuh"

namespace hydra3::ext::mortal_detail {

inline bool MortalNetWorkspace::try_gemm_lt_bf16(
    int m_out,
    int n_rows,
    int k_in,
    const Bf16* w_bf16,
    const Bf16* a_bf16,
    void* c_out,
    bool out_bf16,
    cudaStream_t stream
) {
    if (!is_hopper || cublas_lt == nullptr || prec != MortalPrecision::Bf16) {
        return false;
    }
    const LtShapeKey key{m_out, n_rows, k_in, out_bf16 ? 1 : 0};
    auto it = lt_plans.find(key);
    if (it == lt_plans.end()) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (stream != nullptr) {
            (void)cudaStreamIsCapturing(stream, &cap_st);
        }
        if (cap_st != cudaStreamCaptureStatusNone) {
            return false;
        }
        LtPlanGuard plan_guard{};
        LtPlanEntry& p = plan_guard.plan;
        const cudaDataType_t c_dt = out_bf16 ? CUDA_R_16BF : CUDA_R_32F;
        const cublasOperation_t op_a = CUBLAS_OP_T;
        const cublasOperation_t op_b = CUBLAS_OP_N;
        ck_bl(cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "m lt op");
        ck_bl(
            cublasLtMatmulDescSetAttribute(
                p.op_desc,
                CUBLASLT_MATMUL_DESC_TRANSA,
                &op_a,
                sizeof(op_a)
            ),
            "m lt ta"
        );
        ck_bl(
            cublasLtMatmulDescSetAttribute(
                p.op_desc,
                CUBLASLT_MATMUL_DESC_TRANSB,
                &op_b,
                sizeof(op_b)
            ),
            "m lt tb"
        );
        const auto m_u64 = static_cast<std::uint64_t>(m_out);
        const auto n_u64 = static_cast<std::uint64_t>(n_rows);
        const auto k_u64 = static_cast<std::uint64_t>(k_in);
        const auto m_i64 = static_cast<std::int64_t>(m_out);
        const auto k_i64 = static_cast<std::int64_t>(k_in);
        ck_bl(
            cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_16BF, k_u64, m_u64, k_i64),
            "m lt layout a"
        );
        ck_bl(
            cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_16BF, k_u64, n_u64, k_i64),
            "m lt layout b"
        );
        ck_bl(cublasLtMatrixLayoutCreate(&p.c_desc, c_dt, m_u64, n_u64, m_i64), "m lt layout c");
        // Deterministic Hopper cublasLt algo selection (Fix 0.2 + ES-01 + ES-08 + Pass-3 Gap #3):
        // 1. Enforce CUBLASLT_REDUCTION_SCHEME_NONE (zero split-K non-associativity & zero
        //    splitKreduce_kernel launch tax on small batches!).
        // 2. Maintain TWO canonical (m, k, out_bf16, tier) algo sets: tier 0 (B <= 32 Pass-2 /
        //    tail small-N WGMMA tile) and tier 1 (B >= 64..384 L2-resident wide WGMMA tile).
        // 3. Autotune once per tier on Hopper (unless HYDRA3_DISABLE_LT_AUTOTUNE/FAST_PROBE=1)
        //    with 5-iter median + RAII events and persist under mortal_v3 when cache env is set.
        const MortalDeviceSig sig = query_mortal_dev_sig();
        auto algo_is_valid_nosplitk = [&](const cublasLtMatmulAlgo_t& cand) -> bool {
            std::size_t sz_out = 0U;
            std::int32_t splitk = 1;
            if (cublasLtMatmulAlgoConfigGetAttribute(
                    &cand,
                    CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                    &splitk,
                    sizeof(splitk),
                    &sz_out
                ) == CUBLAS_STATUS_SUCCESS &&
                splitk > 1) {
                return false;
            }
            std::uint32_t red = static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE);
            if (cublasLtMatmulAlgoConfigGetAttribute(
                    &cand,
                    CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                    &red,
                    sizeof(red),
                    &sz_out
                ) == CUBLAS_STATUS_SUCCESS &&
                red != static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE)) {
                return false;
            }
            cublasLtMatmulHeuristicResult_t chk{};
            return cublasLtMatmulAlgoCheck(
                       cublas_lt,
                       p.op_desc,
                       p.a_desc,
                       p.b_desc,
                       p.c_desc,
                       p.c_desc,
                       &cand,
                       &chk
                   ) == CUBLAS_STATUS_SUCCESS &&
                chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= cublas_ws_bytes;
        };
        auto& dcache = mortal_lt_disk_cache();
        bool has_disk_cache_env = false;
        {
            std::lock_guard<std::mutex> lk(dcache.mu);
            mortal_lt_load_disk_locked(dcache);
            has_disk_cache_env = !dcache.path.empty();
            // First try canonical (m, k, out_bf16) algo so ALL n_rows buckets share 1 K-tile!
            const auto cmit = dcache.canonical_mk_algos.find(mortal_lt_canonical_mk_key(sig, key));
            if (cmit != dcache.canonical_mk_algos.end() && algo_is_valid_nosplitk(cmit->second)) {
                p.algo = cmit->second;
                p.has_algo = true;
            }
            if (!p.has_algo) {
                const auto dit = dcache.algos.find(mortal_lt_cache_key(sig, key));
                if (dit != dcache.algos.end() && algo_is_valid_nosplitk(dit->second)) {
                    p.algo = dit->second;
                    p.has_algo = true;
                }
            }
        }
        if (!p.has_algo) {
            LtPrefGuard pref_guard{};
            ck_bl(cublasLtMatmulPreferenceCreate(&pref_guard.pref), "m lt pref");
            ck_bl(
                cublasLtMatmulPreferenceSetAttribute(
                    pref_guard.pref,
                    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    &cublas_ws_bytes,
                    sizeof(cublas_ws_bytes)
                ),
                "m lt pref ws"
            );
            const std::uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE;
            ck_bl(
                cublasLtMatmulPreferenceSetAttribute(
                    pref_guard.pref,
                    CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                    &red_mask,
                    sizeof(red_mask)
                ),
                "m lt pref red"
            );
            constexpr int kMaxCand = 32;
            cublasLtMatmulHeuristicResult_t heur[kMaxCand]{};
            int n_found = 0;
            const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
                cublas_lt,
                p.op_desc,
                p.a_desc,
                p.b_desc,
                p.c_desc,
                p.c_desc,
                pref_guard.pref,
                kMaxCand,
                heur,
                &n_found
            );
            if (hst == CUBLAS_STATUS_SUCCESS && n_found > 0) {
                const float alpha = 1.0F;
                const float beta = 0.0F;
                const bool skip_tune = mortal_lt_autotune_disabled();
                bool tuned_for_disk = false;
                if (skip_tune || n_found == 1) {
                    for (int i = 0; i < n_found; ++i) {
                        if (heur[i].state == CUBLAS_STATUS_SUCCESS &&
                            heur[i].workspaceSize <= cublas_ws_bytes &&
                            algo_is_valid_nosplitk(heur[i].algo)) {
                            p.algo = heur[i].algo;
                            p.has_algo = true;
                            tuned_for_disk = has_disk_cache_env && !skip_tune;
                            break;
                        }
                    }
                } else {
                    ScopedCudaEvent ev0{};
                    ScopedCudaEvent ev1{};
                    float best_ms = 1.0e30F;
                    for (int i = 0; i < n_found; ++i) {
                        if (heur[i].state != CUBLAS_STATUS_SUCCESS ||
                            heur[i].workspaceSize > cublas_ws_bytes ||
                            !algo_is_valid_nosplitk(heur[i].algo)) {
                            continue;
                        }
                        const cublasStatus_t wst = cublasLtMatmul(
                            cublas_lt,
                            p.op_desc,
                            &alpha,
                            w_bf16,
                            p.a_desc,
                            a_bf16,
                            p.b_desc,
                            &beta,
                            c_out,
                            p.c_desc,
                            c_out,
                            p.c_desc,
                            &heur[i].algo,
                            cublas_ws,
                            cublas_ws_bytes,
                            stream
                        );
                        if (wst != CUBLAS_STATUS_SUCCESS) {
                            continue;
                        }
                        constexpr int kReps = 5;
                        float samples[kReps]{};
                        bool ok = true;
                        for (int rep = 0; rep < kReps; ++rep) {
                            ck(cudaEventRecord(ev0.ev, stream), "m lt rec0");
                            if (cublasLtMatmul(
                                    cublas_lt,
                                    p.op_desc,
                                    &alpha,
                                    w_bf16,
                                    p.a_desc,
                                    a_bf16,
                                    p.b_desc,
                                    &beta,
                                    c_out,
                                    p.c_desc,
                                    c_out,
                                    p.c_desc,
                                    &heur[i].algo,
                                    cublas_ws,
                                    cublas_ws_bytes,
                                    stream
                                ) != CUBLAS_STATUS_SUCCESS) {
                                ok = false;
                                break;
                            }
                            ck(cudaEventRecord(ev1.ev, stream), "m lt rec1");
                            ck(cudaEventSynchronize(ev1.ev), "m lt sync");
                            ck(cudaEventElapsedTime(&samples[rep], ev0.ev, ev1.ev), "m lt elapsed");
                        }
                        if (!ok) {
                            continue;
                        }
                        std::sort(samples, samples + kReps);
                        const float med_ms = samples[kReps / 2];
                        if (med_ms < best_ms) {
                            best_ms = med_ms;
                            p.algo = heur[i].algo;
                            p.has_algo = true;
                            tuned_for_disk = has_disk_cache_env;
                        }
                    }
                }
                if (p.has_algo) {
                    std::lock_guard<std::mutex> lk(dcache.mu);
                    mortal_lt_persist_disk_locked(dcache, sig, key, p.algo, tuned_for_disk);
                }
            }
        }
        it = lt_plans.emplace(key, p).first;
        plan_guard.release();
    }
    const LtPlanEntry& pl = it->second;
    if (!pl.has_algo) {
        return false;
    }
    const float alpha = 1.0F;
    const float beta = 0.0F;
    ck_bl(
        cublasLtMatmul(
            cublas_lt,
            pl.op_desc,
            &alpha,
            w_bf16,
            pl.a_desc,
            a_bf16,
            pl.b_desc,
            &beta,
            c_out,
            pl.c_desc,
            c_out,
            pl.c_desc,
            &pl.algo,
            cublas_ws,
            cublas_ws_bytes,
            stream
        ),
        "mortal lt gemm"
    );
    return true;
}

inline void MortalNetWorkspace::gemm_tn_bf16_out(
    int m_out,
    int n_rows,
    int k_in,
    const Bf16* w_bf16,
    const Bf16* a_bf16,
    Bf16* c_bf16,
    cudaStream_t stream
) {
    if (try_gemm_lt_bf16(m_out, n_rows, k_in, w_bf16, a_bf16, c_bf16, true, stream)) {
        return;
    }
    const float alpha = 1.0F;
    const float beta = 0.0F;
    ck_bl(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            m_out,
            n_rows,
            k_in,
            &alpha,
            w_bf16,
            CUDA_R_16BF,
            k_in,
            a_bf16,
            CUDA_R_16BF,
            k_in,
            &beta,
            c_bf16,
            CUDA_R_16BF,
            m_out,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ),
        "mortal gemm bf16->bf16"
    );
}

}  // namespace hydra3::ext::mortal_detail
