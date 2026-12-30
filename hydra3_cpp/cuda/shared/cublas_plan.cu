#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "cublas_plan_helpers.cuh"
#include "hydra3/arena.hpp"
#include "shared/cublas_internal.hpp"

namespace hydra3 {

CublasLtContext::Impl::Impl(std::size_t ws_bytes, bool allow_inplace_red)
    : workspace_bytes(ws_bytes),
      allow_inplace(allow_inplace_red),
      fast_probe(env_fast_probe_enabled()) {
    (void)probe_arena_registry();
    if (cudaGetDevice(&dev_id) != cudaSuccess) {
        (void)cudaGetLastError();
        dev_id = -1;
    }
    detail::cublas_check(cublasLtCreate(&handle), "cublasLtCreate");
    detail::ScopeGuard handle_guard{[this]() noexcept {
        if (handle != nullptr) {
            (void)cublasLtDestroy(handle);
            handle = nullptr;
        }
    }};
    if (workspace_bytes > 0U) {
        cuda_check(cudaMalloc(&workspace, workspace_bytes), "cublasLt workspace cudaMalloc");
    }
    handle_guard.active = false;
}

CublasLtContext::Impl::~Impl() {
    const ScopedCudaDevice dev_guard(dev_id);
    for (auto& [k, p] : plans) {
        p.destroy();
    }
    plans.clear();
    release_probe_arena(this);
    free_cuda_ptr(fp8_transpose_scratch);
    fp8_transpose_bytes = 0U;
    free_cuda_ptr(workspace);
    if (handle != nullptr) {
        (void)cublasLtDestroy(handle);
        handle = nullptr;
    }
}

void CublasLtContext::Impl::ensure_fp8_transpose_scratch(std::size_t need_bytes) {
    if (need_bytes <= fp8_transpose_bytes) {
        return;
    }
    free_cuda_ptr(fp8_transpose_scratch);
    fp8_transpose_bytes = 0U;
    cuda_check(
        cudaMalloc(&fp8_transpose_scratch, need_bytes),
        "cublasLt fp8 transpose scratch cudaMalloc"
    );
    fp8_transpose_bytes = need_bytes;
}

bool CublasLtContext::Impl::build_and_probe_plan(
    const GemmKey& key,
    GemmEpilogue ep_try,
    std::int32_t sm_count_target,
    detail::CachedPlan& out,
    cudaStream_t stream
) {
    out.destroy();
    detail::ScopeGuard plan_guard{[&out]() noexcept {
        out.destroy();
    }};
    const bool fp8 = detail::is_fp8_dtype(key.dtype);
    const bool fp8_out = detail::is_fp8_out_dtype(key.dtype);
    const bool nvfp4 = detail::is_nvfp4_dtype(key.dtype);
    if (nvfp4) {
        if (epilogue_uses_aux(key.epilogue) || epilogue_uses_aux(ep_try)) {
            return false;
        }
#if !defined(CUDART_VERSION) || (CUDART_VERSION < 12080)
        return false;
#else
        if ((key.m % 16) != 0 || (key.n % 32) != 0 || (key.k % 32) != 0 || key.trans_a ||
            !key.trans_b) {
            return false;
        }
        int dev = 0;
        int cc_major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) !=
                cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (cc_major < 12) {
            return false;
        }
#endif
    }
    if (!build_plan_descriptors(key, ep_try, sm_count_target, out)) {
        return false;
    }

    // Allocate/reuse persistent zeroed probe buffers BEFORE heuristic query so
    // D_SCALE_POINTER, AMAX_D_POINTER, and BIAS_POINTER are present when
    // cuBLASLt filters candidate algorithms (required for FP8 D + AMAX_D).
    const cudaDataType_t out_dt = detail::output_dtype(key.dtype);
    const std::size_t m = static_cast<std::size_t>(key.m);
    const std::size_t n = static_cast<std::size_t>(key.n);
    const std::size_t k = static_cast<std::size_t>(key.k);
    const std::size_t rm_a_b =
        nvfp4 ? 0U : detail::dtype_bytes(detail::row_major_a_dtype(key.dtype));
    const std::size_t rm_b_b =
        nvfp4 ? 0U : detail::dtype_bytes(detail::row_major_b_dtype(key.dtype));
    const std::size_t c_elem_b = detail::dtype_bytes(fp8_out ? CUDA_R_16BF : out_dt);
    const std::size_t c_bytes = m * n * c_elem_b;
    const bool has_aux = epilogue_uses_aux(ep_try);

    ArenaPlanner planner;
    const std::size_t off_a =
        planner.reserve<std::byte>(nvfp4 ? ((m * k) / 2U) : (m * k * rm_a_b), 256U);
    const std::size_t off_b =
        planner.reserve<std::byte>(nvfp4 ? ((k * n) / 2U) : (k * n * rm_b_b), 256U);
    const std::size_t off_d =
        planner.reserve<std::byte>(std::max(m * n * detail::dtype_bytes(out_dt), c_bytes), 256U);
    const std::size_t off_bias = planner.reserve<std::byte>(n * c_elem_b, 256U);
    const std::size_t off_aux = has_aux ? planner.reserve<std::byte>(c_bytes, 256U) : 0U;
    const std::size_t off_scales = fp8 ? planner.reserve<float>(4U, 64U) : 0U;
    const std::size_t off_sf_a = nvfp4
        ? planner.reserve<std::uint8_t>(detail::nvfp4_scale_tensor_bytes(key.m, key.k), 256U)
        : 0U;
    const std::size_t off_sf_b = nvfp4
        ? planner.reserve<std::uint8_t>(detail::nvfp4_scale_tensor_bytes(key.n, key.k), 256U)
        : 0U;
    const std::size_t probe_bytes = planner.total_bytes(256U);
    GpuArena& scratch = get_probe_arena(this);
    if (probe_bytes > scratch.bytes()) {
        scratch.allocate(probe_bytes);
    }
    detail::ScopeGuard sync_guard{[stream]() noexcept {
        (void)cudaStreamSynchronize(stream);
    }};
    if (probe_bytes > 0U) {
        cuda_check(cudaMemsetAsync(scratch.raw(), 0, probe_bytes, stream), "zero probe arena");
    }

    void* probe_d = scratch.at<std::byte>(off_d);
    auto set_p = [&](cublasLtMatmulDescAttributes_t a, const auto& v, const char* w) {
        set_desc_attr(out.op_desc, a, v, w);
    };
    if (nvfp4) {
        const auto* sf_a = scratch.at<std::uint8_t>(off_sf_a);
        const auto* sf_b = scratch.at<std::uint8_t>(off_sf_b);
        set_p(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, sf_b, "probe NVFP4 A_SCALE");
        set_p(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, sf_a, "probe NVFP4 B_SCALE");
    }
    if (fp8) {
        float* ps = scratch.at<float>(off_scales);
        const float ones[4] = {1.0F, 1.0F, 1.0F, 0.0F};
        cuda_check(
            cudaMemcpyAsync(ps, ones, sizeof(ones), cudaMemcpyHostToDevice, stream),
            "init probe FP8 scales"
        );
        set_p(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, ps + 1, "probe A_SCALE");
        set_p(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, ps + 0, "probe B_SCALE");
        if (fp8_out) {
            set_p(CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, ps + 2, "probe D_SCALE");
            set_p(CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, ps + 3, "probe AMAX_D");
        }
    }
    if (ep_try != GemmEpilogue::Default) {
        set_p(CUBLASLT_MATMUL_DESC_BIAS_POINTER, scratch.at<std::byte>(off_bias), "probe BIAS");
    }
    if (has_aux) {
        auto* aux_p = scratch.at<std::byte>(off_aux);
        set_p(CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, aux_p, "probe AUX");
    }

    const detail::CublasProbeInput probe_in{
        handle,
        &key,
        &out,
        scratch.at<std::byte>(off_a),
        scratch.at<std::byte>(off_b),
        fp8_out ? nullptr : probe_d,
        probe_d,
        workspace,
        workspace_bytes,
        allow_inplace,
        fast_probe,
        stream,
        dev_id,
        ep_try,
        sm_count_target,
    };
    constexpr int kMaxHeuristics = 112;
    cublasLtMatmulHeuristicResult_t results[kMaxHeuristics]{};
    int found = detail::cublas_query_plan_heuristics(probe_in, out_dt, results, kMaxHeuristics);
    bool picked = (found > 0) &&
        detail::cublas_select_plan_candidate(
                      probe_in,
                      results,
                      found,
                      !allow_inplace,
                      out.algo,
                      out.workspace_bytes
        );
    if (!picked && !allow_inplace) {
        const int fallback_cand = fast_probe ? 8 : 64;
        found = detail::cublas_query_heuristics(
            probe_in,
            0U,
            static_cast<std::uint32_t>(CUBLASLT_REDUCTION_SCHEME_NONE),
            fallback_cand,
            results
        );
        picked = (found > 0) &&
            detail::cublas_select_plan_candidate(
                     probe_in,
                     results,
                     found,
                     false,
                     out.algo,
                     out.workspace_bytes
            );
    }
    if (!picked) {
        return false;
    }
    out.sm_count_target = sm_count_target;
    out.effective_epilogue = ep_try;
    out.split_gelu = false;
    plan_guard.active = false;
    return true;
}

bool CublasLtContext::Impl::try_build_with_fp8_tn_fallback(
    const GemmKey& key,
    GemmEpilogue ep_try,
    std::int32_t sm_count_target,
    detail::CachedPlan& out,
    cudaStream_t stream
) {
    if (build_and_probe_plan(key, ep_try, sm_count_target, out, stream)) {
        return true;
    }
    if (!detail::is_fp8_dtype(key.dtype) || (!key.trans_a && key.trans_b)) {
        return false;
    }
    GemmKey tn = key;
    tn.trans_a = false;
    tn.trans_b = true;
    if (!build_and_probe_plan(tn, ep_try, sm_count_target, out, stream)) {
        return false;
    }
    detail::ScopeGuard cleanup{[&out]() noexcept {
        out.destroy();
    }};
    out.fp8_tn_transpose_a = key.trans_a;
    out.fp8_tn_transpose_b = !key.trans_b;
    ensure_fp8_transpose_scratch(
        detail::fp8_tn_scratch_bytes(key, out.fp8_tn_transpose_a, out.fp8_tn_transpose_b)
    );
    cleanup.active = false;
    return true;
}

bool CublasLtContext::Impl::try_build_effective_plan(
    const GemmKey& key,
    std::int32_t sm_target,
    detail::CachedPlan& plan,
    cudaStream_t stream
) {
    // FP32 parity and gradient checks always split the GELU, so they use the
    // exact erff() instead of cuBLASLt's tanh approximation. BF16 uses the
    // fused GELU_BIAS or GELU_AUX_BIAS epilogue unless cuBLASLt rejects it on
    // this shape.
    const bool want_gelu =
        (key.epilogue == GemmEpilogue::GeluBias || key.epilogue == GemmEpilogue::GeluAuxBias);
    if (key.dtype == GemmDtype::TF32 && (want_gelu || key.epilogue == GemmEpilogue::DgeluBgrad)) {
        return false;
    }
    if (want_gelu && key.dtype == GemmDtype::FP32) {
        if (!build_and_probe_plan(key, GemmEpilogue::Bias, sm_target, plan, stream)) {
            return false;
        }
        plan.split_gelu = true;
        return true;
    }
    if (try_build_with_fp8_tn_fallback(key, key.epilogue, sm_target, plan, stream)) {
        return true;
    }
    if (want_gelu && !detail::is_fp8_out_dtype(key.dtype) &&
        try_build_with_fp8_tn_fallback(key, GemmEpilogue::Bias, sm_target, plan, stream)) {
        plan.split_gelu = true;
        return true;
    }
    return false;
}

detail::CachedPlan& CublasLtContext::Impl::get_or_prepare(const GemmKey& key, cudaStream_t stream) {
    const std::int32_t sm_target = detail::active_h100_cublas_sm_count_target();
    const detail::PlanCacheKey cache_key{key, sm_target};
    auto it = plans.find(cache_key);
    if (it != plans.end()) {
        return it->second;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        throw std::runtime_error(
            "CublasLtContext::gemm called with unprepared GemmKey (" + gemm_shape_str(key) +
            ") during CUDA Graph capture"
        );
    }
    const bool want_gelu =
        (key.epilogue == GemmEpilogue::GeluBias || key.epilogue == GemmEpilogue::GeluAuxBias);
    if (key.dtype == GemmDtype::TF32 && (want_gelu || key.epilogue == GemmEpilogue::DgeluBgrad)) {
        throw std::invalid_argument(
            "cuBLASLt TF32 forbids fused tanh GELU epilogue; use standalone exact erff GELU"
        );
    }
    detail::CachedPlan plan{};
    detail::ScopeGuard plan_guard{[&plan]() noexcept {
        plan.destroy();
    }};
    if (!try_build_effective_plan(key, sm_target, plan, stream)) {
        throw std::runtime_error("cuBLASLt found no valid algorithm for " + gemm_shape_str(key));
    }
    auto [ins, inserted] = plans.emplace(cache_key, plan);
    if (inserted) {
        plan_guard.active = false;
    }
    return ins->second;
}

CublasLtContext::CublasLtContext(std::size_t workspace_bytes, bool allow_inplace_reduction)
    : impl_(std::make_unique<Impl>(workspace_bytes, allow_inplace_reduction)) {}

CublasLtContext::~CublasLtContext() = default;
CublasLtContext::CublasLtContext(CublasLtContext&&) noexcept = default;
CublasLtContext& CublasLtContext::operator=(CublasLtContext&&) noexcept = default;

void CublasLtContext::prepare(const GemmKey& key, cudaStream_t stream) {
    (void)impl_->get_or_prepare(key, stream);
}

bool CublasLtContext::try_prepare(const GemmKey& key, cudaStream_t stream) {
    const std::int32_t sm_target = detail::active_h100_cublas_sm_count_target();
    const detail::PlanCacheKey cache_key{key, sm_target};
    if (impl_->plans.find(cache_key) != impl_->plans.end()) {
        return true;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    detail::CachedPlan plan{};
    detail::ScopeGuard plan_guard{[&plan]() noexcept {
        plan.destroy();
    }};
    if (!impl_->try_build_effective_plan(key, sm_target, plan, stream)) {
        return false;
    }
    auto [ins, inserted] = impl_->plans.emplace(cache_key, plan);
    (void)ins;
    if (inserted) {
        plan_guard.active = false;
    }
    return true;
}

bool CublasLtContext::is_prepared(const GemmKey& key) const noexcept {
    const detail::PlanCacheKey cache_key{key, detail::active_h100_cublas_sm_count_target()};
    return impl_->plans.find(cache_key) != impl_->plans.end();
}

void CublasLtContext::set_fast_probe(bool fast) noexcept {
    impl_->fast_probe = fast;
}

void CublasLtContext::copy_plan_cache_from(const CublasLtContext& other) {
    if (this == &other || !impl_ || !other.impl_) {
        return;
    }
    const ScopedCudaDevice dev_guard(impl_->dev_id);
    const std::size_t max_ws = impl_->workspace_bytes;
    for (const auto& [cache_key, src] : other.impl_->plans) {
        if (impl_->plans.find(cache_key) != impl_->plans.end()) {
            continue;
        }
        if (src.workspace_bytes > max_ws ||
            !detail::cublas_algo_allowed(src.algo, impl_->allow_inplace) ||
            (!impl_->allow_inplace &&
             detail::cublas_algo_is_streamk(src.algo, src.workspace_bytes))) {
            continue;
        }
        detail::CachedPlan dst{};
        detail::ScopeGuard dst_guard{[&dst]() noexcept {
            dst.destroy();
        }};
        const GemmKey& key = cache_key.gemm;
        GemmKey eff = key;
        if (src.fp8_tn_transpose_a || src.fp8_tn_transpose_b) {
            eff.trans_a = false;
            eff.trans_b = true;
        }
        if (!build_plan_descriptors(eff, src.effective_epilogue, cache_key.sm_count_target, dst)) {
            continue;
        }
        dst.algo = src.algo;
        dst.workspace_bytes = src.workspace_bytes;
        dst.sm_count_target = cache_key.sm_count_target;
        dst.effective_epilogue = src.effective_epilogue;
        dst.split_gelu = src.split_gelu;
        dst.fp8_tn_transpose_a = src.fp8_tn_transpose_a;
        dst.fp8_tn_transpose_b = src.fp8_tn_transpose_b;
        if (dst.fp8_tn_transpose_a || dst.fp8_tn_transpose_b) {
            impl_->ensure_fp8_transpose_scratch(
                detail::fp8_tn_scratch_bytes(key, dst.fp8_tn_transpose_a, dst.fp8_tn_transpose_b)
            );
        }
        auto [ins, inserted] = impl_->plans.emplace(cache_key, dst);
        (void)ins;
        if (inserted) {
            dst_guard.active = false;
        }
    }
}

std::size_t CublasLtContext::cached_plan_count() const noexcept {
    return impl_->plans.size();
}

void* CublasLtContext::workspace() noexcept {
    return impl_ ? impl_->workspace : nullptr;
}

std::size_t CublasLtContext::workspace_bytes() const noexcept {
    return impl_ ? impl_->workspace_bytes : 0U;
}

}  // namespace hydra3
