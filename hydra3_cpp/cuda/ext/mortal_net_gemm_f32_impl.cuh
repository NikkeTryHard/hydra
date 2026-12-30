#pragma once

#include "mortal_net_guards.cuh"
#include "mortal_net_workspace.cuh"

namespace hydra3::ext::mortal_detail {

inline bool MortalNetWorkspace::try_gemm_lt_f32_nosplitk(
    int m_out,
    int n_rows,
    int k_in,
    const float* w_f32,
    const float* a_f32,
    float* c_f32,
    bool use_tf32,
    bool allow_splitk,
    cudaStream_t stream
) {
    if (cublas_lt == nullptr) {
        return false;
    }
    // Encode mode in LtShapeKey::out_bf16 so disk and memory caches stay 100% disjoint:
    //   0 = BF16->FP32, 1 = BF16->BF16, 2 = non-Hopper FP32 pedantic nosplitK,
    //   3 = TF32 nosplitK, 4 = Hopper strict FP32 nosplitK,
    //   5 = Hopper strict IEEE FP32 FMA w/ workspace splitK, 6 = Hopper TF32 w/ splitK.
    const bool hopper_strict_f32 = is_hopper && !use_tf32;
    const int mode_id =
        allow_splitk ? (use_tf32 ? 6 : 5) : (use_tf32 ? 3 : (hopper_strict_f32 ? 4 : 2));
    const LtShapeKey key{m_out, n_rows, k_in, mode_id};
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
        const cublasComputeType_t ct = use_tf32
            ? CUBLAS_COMPUTE_32F_FAST_TF32
            : (hopper_strict_f32 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC);
        const cublasOperation_t op_a = CUBLAS_OP_T;
        const cublasOperation_t op_b = CUBLAS_OP_N;
        ck_bl(cublasLtMatmulDescCreate(&p.op_desc, ct, CUDA_R_32F), "m lt f32 op");
        ck_bl(
            cublasLtMatmulDescSetAttribute(
                p.op_desc,
                CUBLASLT_MATMUL_DESC_TRANSA,
                &op_a,
                sizeof(op_a)
            ),
            "m lt f32 ta"
        );
        ck_bl(
            cublasLtMatmulDescSetAttribute(
                p.op_desc,
                CUBLASLT_MATMUL_DESC_TRANSB,
                &op_b,
                sizeof(op_b)
            ),
            "m lt f32 tb"
        );
        const auto m_u64 = static_cast<std::uint64_t>(m_out);
        const auto n_u64 = static_cast<std::uint64_t>(n_rows);
        const auto k_u64 = static_cast<std::uint64_t>(k_in);
        const auto m_i64 = static_cast<std::int64_t>(m_out);
        const auto k_i64 = static_cast<std::int64_t>(k_in);
        ck_bl(
            cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_32F, k_u64, m_u64, k_i64),
            "m lt f32 layout a"
        );
        ck_bl(
            cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_32F, k_u64, n_u64, k_i64),
            "m lt f32 layout b"
        );
        ck_bl(
            cublasLtMatrixLayoutCreate(&p.c_desc, CUDA_R_32F, m_u64, n_u64, m_i64),
            "m lt f32 layout c"
        );
        // Strict IEEE FP32 guard: forbid Tensor Cores, TF32, FP16/BF16 down-conversion, and
        // Gaussian 3M paths so Hopper FP32 runs exclusively on IEEE-754 FP32 FFMA hardware.
        constexpr std::uint64_t kStrictFp32ForbiddenImpl =
            CUBLASLT_NUMERICAL_IMPL_FLAGS_TENSOR_OP_MASK | CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_16F |
            CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_16BF | CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32 |
            CUBLASLT_NUMERICAL_IMPL_FLAGS_GAUSSIAN;
        const MortalDeviceSig sig = query_mortal_dev_sig();
        auto algo_is_valid_nosplitk = [&](const cublasLtMatmulAlgo_t& cand) -> bool {
            std::size_t sz_out = 0U;
            if (!allow_splitk) {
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
            }
            if (!use_tf32) {
                std::uint64_t impl_flags = 0ULL;
                if (cublasLtMatmulAlgoCapGetAttribute(
                        &cand,
                        CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
                        &impl_flags,
                        sizeof(impl_flags),
                        &sz_out
                    ) == CUBLAS_STATUS_SUCCESS &&
                    (impl_flags & kStrictFp32ForbiddenImpl) != 0ULL) {
                    return false;
                }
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
            ck_bl(cublasLtMatmulPreferenceCreate(&pref_guard.pref), "m lt f32 pref");
            ck_bl(
                cublasLtMatmulPreferenceSetAttribute(
                    pref_guard.pref,
                    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    &cublas_ws_bytes,
                    sizeof(cublas_ws_bytes)
                ),
                "m lt f32 pref ws"
            );
            const std::uint32_t red_mask = allow_splitk
                ? static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_MASK)
                : static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE);
            ck_bl(
                cublasLtMatmulPreferenceSetAttribute(
                    pref_guard.pref,
                    CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                    &red_mask,
                    sizeof(red_mask)
                ),
                "m lt f32 pref red"
            );
            if (!use_tf32) {
                const std::uint64_t impl_mask = ~kStrictFp32ForbiddenImpl;
                ck_bl(
                    cublasLtMatmulPreferenceSetAttribute(
                        pref_guard.pref,
                        CUBLASLT_MATMUL_PREF_IMPL_MASK,
                        &impl_mask,
                        sizeof(impl_mask)
                    ),
                    "m lt f32 pref impl"
                );
            }
            constexpr int kMaxCand = 64;
            cublasLtMatmulHeuristicResult_t heur[kMaxCand]{};
            int n_found = 0;
            cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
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
            if (!use_tf32 && (hst != CUBLAS_STATUS_SUCCESS || n_found == 0)) {
                const std::uint64_t all_impl = ~std::uint64_t{0};
                (void)cublasLtMatmulPreferenceSetAttribute(
                    pref_guard.pref,
                    CUBLASLT_MATMUL_PREF_IMPL_MASK,
                    &all_impl,
                    sizeof(all_impl)
                );
                n_found = 0;
                hst = cublasLtMatmulAlgoGetHeuristic(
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
            }
            if (hst == CUBLAS_STATUS_SUCCESS && n_found > 0) {
                const float alpha = 1.0F;
                const float beta = 0.0F;
                const bool skip_tune = !is_hopper || mortal_lt_autotune_disabled();
                bool tuned_for_disk = false;
                if (skip_tune || n_found == 1) {
                    for (int i = 0; i < n_found; ++i) {
                        if (heur[i].state == CUBLAS_STATUS_SUCCESS &&
                            heur[i].workspaceSize <= cublas_ws_bytes &&
                            algo_is_valid_nosplitk(heur[i].algo)) {
                            p.algo = heur[i].algo;
                            p.has_algo = true;
                            tuned_for_disk = is_hopper && has_disk_cache_env && !skip_tune;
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
                            w_f32,
                            p.a_desc,
                            a_f32,
                            p.b_desc,
                            &beta,
                            c_f32,
                            p.c_desc,
                            c_f32,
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
                            ck(cudaEventRecord(ev0.ev, stream), "m lt f32 rec0");
                            if (cublasLtMatmul(
                                    cublas_lt,
                                    p.op_desc,
                                    &alpha,
                                    w_f32,
                                    p.a_desc,
                                    a_f32,
                                    p.b_desc,
                                    &beta,
                                    c_f32,
                                    p.c_desc,
                                    c_f32,
                                    p.c_desc,
                                    &heur[i].algo,
                                    cublas_ws,
                                    cublas_ws_bytes,
                                    stream
                                ) != CUBLAS_STATUS_SUCCESS) {
                                ok = false;
                                break;
                            }
                            ck(cudaEventRecord(ev1.ev, stream), "m lt f32 rec1");
                            ck(cudaEventSynchronize(ev1.ev), "m lt f32 sync");
                            ck(cudaEventElapsedTime(&samples[rep], ev0.ev, ev1.ev),
                               "m lt f32 elapsed");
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
            w_f32,
            pl.a_desc,
            a_f32,
            pl.b_desc,
            &beta,
            c_f32,
            pl.c_desc,
            c_f32,
            pl.c_desc,
            &pl.algo,
            cublas_ws,
            cublas_ws_bytes,
            stream
        ),
        "mortal lt f32 gemm"
    );
    return true;
}

inline void MortalNetWorkspace::gemm_tn(const GemmTnArgs& args) {
    const int m_out = args.m_out;
    const int n_rows = args.n_rows;
    const int k_in = args.k_in;
    const float* w_f32 = args.w_f32;
    const Bf16* w_bf16 = args.w_bf16;
    const float* a_f32 = args.a_f32;
    const Bf16* a_bf16 = args.a_bf16;
    float* c_f32 = args.c_f32;
    cudaStream_t stream = args.stream;
    const bool force_lt_nosplitk = args.force_lt_nosplitk;
    const float alpha = 1.0F;
    const float beta = 0.0F;
    if (prec == MortalPrecision::Bf16 && w_bf16 != nullptr && a_bf16 != nullptr) {
        if (try_gemm_lt_bf16(m_out, n_rows, k_in, w_bf16, a_bf16, c_f32, false, stream)) {
            return;
        }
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
                c_f32,
                CUDA_R_32F,
                m_out,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP
            ),
            "mortal gemm bf16"
        );
    } else {
        const bool use_tf32 = (prec == MortalPrecision::Tf32);
        const bool allow_splitk = is_hopper && !force_lt_nosplitk;
        if ((is_hopper || force_lt_nosplitk) &&
            try_gemm_lt_f32_nosplitk(
                m_out,
                n_rows,
                k_in,
                w_f32,
                a_f32,
                c_f32,
                use_tf32,
                allow_splitk,
                stream
            )) {
            return;
        }
        const cublasComputeType_t ct =
            use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F_PEDANTIC;
        ck_bl(
            cublasGemmEx(
                cublas,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                m_out,
                n_rows,
                k_in,
                &alpha,
                w_f32,
                CUDA_R_32F,
                k_in,
                a_f32,
                CUDA_R_32F,
                k_in,
                &beta,
                c_f32,
                CUDA_R_32F,
                m_out,
                ct,
                CUBLAS_GEMM_DEFAULT
            ),
            "mortal gemm f32"
        );
    }
}

}  // namespace hydra3::ext::mortal_detail
