#pragma once

#include "v72_gh200_gemm_detail.cuh"

namespace hydra3::v72::gh200::gemm_detail {

inline void ensure_disk_cache_loaded_locked(Gh200PlanRegistry& reg) {
    if (reg.disk_loaded) {
        return;
    }
    reg.disk_loaded = true;
    const char* env_p = std::getenv("HYDRA_GH200_LT_CACHE");
    if (env_p == nullptr || env_p[0] == '\0') {
        return;
    }
    reg.disk_path = env_p;
    const std::filesystem::path lock_path(reg.disk_path + ".lock");
    if (lock_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(lock_path.parent_path(), ec);
    }
    PosixFlockGuard flock_guard(lock_path.string(), LOCK_SH);
    std::ifstream ifs(reg.disk_path);
    if (!ifs.is_open()) {
        return;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::istringstream iss(line);
        std::string ver;
        Gh200DeviceSig sig{};
        Gh200LtKey k{};
        if (!(iss >> ver >> sig.cublas_ver >> sig.cc_maj >> sig.cc_min >> sig.sm_count >> k.m >>
              k.n >> k.k >> k.lda >> k.ldb >> k.ldc >> k.op_a >> k.op_b >> k.type_c >> k.has_beta >>
              k.in_place_cd) ||
            ver != "v3") {
            continue;
        }
        cublasLtMatmulAlgo_t algo{};
        bool ok = true;
        for (int i = 0; i < 8; ++i) {
            unsigned long long w = 0ULL;
            if (!(iss >> std::hex >> w)) {
                ok = false;
                break;
            }
            algo.data[i] = static_cast<std::uint64_t>(w);
        }
        if (ok) {
            reg.disk_algos[make_disk_cache_key(sig, k)] = algo;
        }
    }
}

inline void persist_disk_cache_algo_locked(
    Gh200PlanRegistry& reg,
    const Gh200DeviceSig& sig,
    const Gh200LtKey& key,
    const cublasLtMatmulAlgo_t& algo
) {
    ensure_disk_cache_loaded_locked(reg);
    const std::string dkey = make_disk_cache_key(sig, key);
    reg.disk_algos[dkey] = algo;
    if (reg.disk_path.empty()) {
        return;
    }
    std::error_code ec;
    const std::filesystem::path p(reg.disk_path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    PosixFlockGuard flock_guard(reg.disk_path + ".lock", LOCK_EX);
    char hex_buf[256];
    const int n = std::snprintf(
        hex_buf,
        sizeof(hex_buf),
        "%s %016llx %016llx %016llx %016llx %016llx %016llx %016llx %016llx\n",
        dkey.c_str(),
        static_cast<unsigned long long>(algo.data[0]),
        static_cast<unsigned long long>(algo.data[1]),
        static_cast<unsigned long long>(algo.data[2]),
        static_cast<unsigned long long>(algo.data[3]),
        static_cast<unsigned long long>(algo.data[4]),
        static_cast<unsigned long long>(algo.data[5]),
        static_cast<unsigned long long>(algo.data[6]),
        static_cast<unsigned long long>(algo.data[7])
    );
    if (n <= 0 || static_cast<std::size_t>(n) >= sizeof(hex_buf)) {
        return;
    }
    const int fd = ::open(reg.disk_path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd < 0) {
        return;
    }
    const std::size_t total = static_cast<std::size_t>(n);
    std::size_t off = 0U;
    while (off < total) {
        const ssize_t w = ::write(fd, hex_buf + off, total - off);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (w == 0) {
            break;
        }
        off += static_cast<std::size_t>(w);
    }
    (void)::close(fd);
}

inline bool try_load_cached_algo(
    cublasLtHandle_t lt_handle,
    std::size_t lt_ws_bytes,
    const Gh200DeviceSig& sig,
    const Gh200LtKey& key,
    Gh200LtPlan& p
) {
    auto& reg = registry();
    cublasLtMatmulAlgo_t cand{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        ensure_disk_cache_loaded_locked(reg);
        if (!reg.disk_algos.empty()) {
            const auto it = reg.disk_algos.find(make_disk_cache_key(sig, key));
            if (it != reg.disk_algos.end()) {
                cand = it->second;
                found = true;
            }
        }
    }
    if (!found) {
        return false;
    }
    if (!algo_allowed_for_key(cand, key.in_place_cd)) {
        return false;
    }
    cublasLtMatmulHeuristicResult_t chk{};
    const cublasStatus_t st = cublasLtMatmulAlgoCheck(
        lt_handle,
        p.op_desc,
        p.a_desc,
        p.b_desc,
        p.c_desc,
        p.c_desc,
        &cand,
        &chk
    );
    if (st == CUBLAS_STATUS_SUCCESS && chk.state == CUBLAS_STATUS_SUCCESS &&
        chk.workspaceSize <= lt_ws_bytes) {
        p.algo = cand;
        p.algo_ws_bytes = chk.workspaceSize;
        p.has_algo = true;
        p.autotuned = true;
        return true;
    }
    return false;
}

inline Gh200LtPlan build_heuristic_plan(
    cublasLtHandle_t lt_handle,
    std::size_t lt_ws_bytes,
    const Gh200LtKey& key,
    cublasOperation_t op_a,
    cublasOperation_t op_b,
    cudaDataType_t type_c
) {
    Gh200LtPlan p{};
    ck_blas(cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "gh200 op");
    ck_blas(
        cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)),
        "gh200 ta"
    );
    ck_blas(
        cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)),
        "gh200 tb"
    );

    const std::uint64_t a_rows = static_cast<std::uint64_t>(op_a == CUBLAS_OP_N ? key.m : key.k);
    const std::uint64_t a_cols = static_cast<std::uint64_t>(op_a == CUBLAS_OP_N ? key.k : key.m);
    const std::uint64_t b_rows = static_cast<std::uint64_t>(op_b == CUBLAS_OP_N ? key.k : key.n);
    const std::uint64_t b_cols = static_cast<std::uint64_t>(op_b == CUBLAS_OP_N ? key.n : key.k);
    ck_blas(
        cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_16BF, a_rows, a_cols, key.lda),
        "gh200 adesc"
    );
    ck_blas(
        cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_16BF, b_rows, b_cols, key.ldb),
        "gh200 bdesc"
    );
    ck_blas(
        cublasLtMatrixLayoutCreate(
            &p.c_desc,
            type_c,
            static_cast<std::uint64_t>(key.m),
            static_cast<std::uint64_t>(key.n),
            key.ldc
        ),
        "gh200 cdesc"
    );

    constexpr int kHeurCands = 8;
    cublasLtMatmulHeuristicResult_t res[kHeurCands]{};
    // Query full cuBLASLt Hopper WGMMA heuristics (rejecting INPLACE) so warmup, ragged TC
    // shapes, and HYDRA3_DISABLE_LT_AUTOTUNE=1 pick native Hopper WGMMA kernels without
    // biasing dW toward non-WGMMA / 1x1 plans.
    const int returned =
        query_heuristics_filtered(lt_handle, p, lt_ws_bytes, kRedMaskAll, kHeurCands, res);
    for (int i = 0; i < returned; ++i) {
        if (res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize <= lt_ws_bytes &&
            algo_allowed_for_key(res[i].algo, key.in_place_cd)) {
            p.algo = res[i].algo;
            p.algo_ws_bytes = res[i].workspaceSize;
            p.has_algo = true;
            break;
        }
    }

    const std::size_t flops = std::size_t{2U} * static_cast<std::size_t>(key.m) *
        static_cast<std::size_t>(key.n) * static_cast<std::size_t>(key.k);
    const bool is_dw = (op_a == CUBLAS_OP_N && op_b == CUBLAS_OP_T);
    const bool is_fwd_or_dx = (op_b == CUBLAS_OP_N);
    const bool fixed_shape = is_dw
        ? (((key.m % 16) == 0) && (key.n > 0) && is_canonical_gh200_batch_dim(key.k))
        : (is_fwd_or_dx && ((key.m % 16) == 0) && ((key.k % 16) == 0) &&
           is_canonical_gh200_batch_dim(key.n));
    const std::size_t min_flops = is_dw ? (std::size_t{16U} << 20U) : (std::size_t{64U} << 20U);
    const std::size_t a_bytes = static_cast<std::size_t>(key.lda) * a_cols * std::size_t{2U};
    const std::size_t b_bytes = static_cast<std::size_t>(key.ldb) * b_cols * std::size_t{2U};
    const std::size_t c_elem = (type_c == CUDA_R_32F) ? std::size_t{4U} : std::size_t{2U};
    const std::size_t c_bytes =
        static_cast<std::size_t>(key.ldc) * static_cast<std::size_t>(key.n) * c_elem;
    p.eligible = fixed_shape && (flops >= min_flops) &&
        ((a_bytes + b_bytes + c_bytes) <= (std::size_t{1024U} << 20U));
    if (p.eligible) {
        if (lt_autotune_disabled()) {
            p.autotuned = true;
        } else {
            const Gh200DeviceSig sig = query_dev_sig(key.dev);
            (void)try_load_cached_algo(lt_handle, lt_ws_bytes, sig, key, p);
        }
    }
    return p;
}

}  // namespace hydra3::v72::gh200::gemm_detail
