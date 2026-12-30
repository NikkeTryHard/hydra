#pragma once

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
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
#include <vector>

#include "ext/mortal_v4_common.cuh"
#include "hydra3/io_safetensors.hpp"
#include "mortal_net_common.cuh"
#include "mortal_net_kernel_api.cuh"

namespace hydra3::ext::mortal_detail {

struct MortalNetWeights {
    float* stem_w_f32 = nullptr;
    Bf16* stem_w_bf16 = nullptr;
    int stem_k_bf16 = kStemKRaw;

    struct BlockW {
        float* bn0_s = nullptr;
        float* bn0_b = nullptr;
        float* conv0_w_f32 = nullptr;
        Bf16* conv0_w_bf16 = nullptr;
        float* bn1_s = nullptr;
        float* bn1_b = nullptr;
        float* conv1_w_f32 = nullptr;
        Bf16* conv1_w_bf16 = nullptr;
        float* ca_fc0_w = nullptr;
        float* ca_fc0_b = nullptr;
        float* ca_fc1_w = nullptr;
        float* ca_fc1_b = nullptr;
    };

    BlockW blocks[kBlocks]{};

    float* head_bn_s = nullptr;
    float* head_bn_b = nullptr;
    float* head_conv_w_f32 = nullptr;
    Bf16* head_conv_w_bf16 = nullptr;
    float* head_conv_b = nullptr;
    float* head_fc_w_f32 = nullptr;
    Bf16* head_fc_w_bf16 = nullptr;
    float* head_fc_b = nullptr;
    float* dqn_w_f32 = nullptr;
    float* dqn_b = nullptr;

    std::vector<void*> allocs;

    MortalNetWeights() = default;
    MortalNetWeights(const MortalNetWeights&) = delete;
    MortalNetWeights& operator=(const MortalNetWeights&) = delete;

    ~MortalNetWeights() {
        for (void* p : allocs) {
            if (p != nullptr) {
                (void)cudaFree(p);
            }
        }
    }

    float* upload_f32(const SafeTensorsFile& st, const std::string& name, Sz expected_n) {
        const auto sp = st.view<float>(name, StDtype::F32);
        if (sp.size() != expected_n) {
            throw std::runtime_error(
                "mortal_v4_net: tensor size mismatch for " + name + ": got " +
                std::to_string(sp.size()) + " expected " + std::to_string(expected_n)
            );
        }
        float* d = nullptr;
        ck(cudaMalloc(&d, expected_n * sizeof(float)), "mortal malloc f32");
        allocs.push_back(d);
        ck(cudaMemcpy(d, sp.data(), expected_n * sizeof(float), cudaMemcpyHostToDevice),
           "mortal h2d f32");
        return d;
    }

    Bf16* make_bf16(const float* d_f32, Sz n) {
        Bf16* d = nullptr;
        ck(cudaMalloc(&d, n * sizeof(Bf16)), "mortal malloc bf16");
        allocs.push_back(d);
        launch_mortal_cast_f32_bf16({d_f32, d, n}, nullptr);
        ck(cudaGetLastError(), "mortal cast bf16");
        return d;
    }

    Bf16* make_bf16_padded_rows(const float* d_f32, int rows, int src_cols, int dst_cols) {
        const Sz n = static_cast<Sz>(rows) * static_cast<Sz>(dst_cols);
        Bf16* d = nullptr;
        ck(cudaMalloc(&d, n * sizeof(Bf16)), "mortal malloc bf16 pad");
        allocs.push_back(d);
        launch_mortal_cast_f32_bf16_padded_rows({d_f32, d, rows, src_cols, dst_cols}, nullptr);
        ck(cudaGetLastError(), "mortal cast bf16 pad");
        return d;
    }

    float* alloc_synth_f32(Sz expected_n, float fill_val = 0.0F) {
        float* d = nullptr;
        ck(cudaMalloc(&d, expected_n * sizeof(float)), "mortal synth malloc f32");
        allocs.push_back(d);
        if (fill_val == 0.0F) {
            ck(cudaMemset(d, 0, expected_n * sizeof(float)), "mortal synth zero f32");
        } else {
            std::vector<float> h(expected_n, fill_val);
            ck(cudaMemcpy(d, h.data(), expected_n * sizeof(float), cudaMemcpyHostToDevice),
               "mortal synth h2d f32");
        }
        return d;
    }

    void load_synthetic(bool need_bf16) {
        const bool is_hopper = query_is_hopper_device();
        stem_k_bf16 = is_hopper ? kHopperStemKPad : kStemKRaw;
        stem_w_f32 = alloc_synth_f32(static_cast<Sz>(kC) * static_cast<Sz>(kStemKRaw), 0.0F);
        if (need_bf16) {
            if (is_hopper) {
                stem_w_bf16 = make_bf16_padded_rows(stem_w_f32, kC, kStemKRaw, kHopperStemKPad);
            } else {
                stem_w_bf16 =
                    make_bf16(stem_w_f32, static_cast<Sz>(kC) * static_cast<Sz>(kStemKRaw));
            }
        }
        for (int b = 0; b < kBlocks; ++b) {
            auto& bw = blocks[b];
            bw.bn0_s = alloc_synth_f32(kC, 1.0F);
            bw.bn0_b = alloc_synth_f32(kC, 0.0F);
            bw.conv0_w_f32 = alloc_synth_f32(static_cast<Sz>(kC) * 3U * kC, 0.0F);
            if (need_bf16) {
                bw.conv0_w_bf16 = make_bf16(bw.conv0_w_f32, static_cast<Sz>(kC) * 3U * kC);
            }
            bw.bn1_s = alloc_synth_f32(kC, 1.0F);
            bw.bn1_b = alloc_synth_f32(kC, 0.0F);
            bw.conv1_w_f32 = alloc_synth_f32(static_cast<Sz>(kC) * 3U * kC, 0.0F);
            if (need_bf16) {
                bw.conv1_w_bf16 = make_bf16(bw.conv1_w_f32, static_cast<Sz>(kC) * 3U * kC);
            }
            bw.ca_fc0_w = alloc_synth_f32(static_cast<Sz>(kCaHidden) * kC, 0.0F);
            bw.ca_fc0_b = alloc_synth_f32(kCaHidden, 0.0F);
            bw.ca_fc1_w = alloc_synth_f32(static_cast<Sz>(kC) * kCaHidden, 0.0F);
            bw.ca_fc1_b = alloc_synth_f32(kC, 0.0F);
        }
        head_bn_s = alloc_synth_f32(kC, 1.0F);
        head_bn_b = alloc_synth_f32(kC, 0.0F);
        head_conv_w_f32 = alloc_synth_f32(static_cast<Sz>(kHeadCh) * 3U * kC, 0.0F);
        if (need_bf16) {
            head_conv_w_bf16 = make_bf16(head_conv_w_f32, static_cast<Sz>(kHeadCh) * 3U * kC);
        }
        head_conv_b = alloc_synth_f32(kHeadCh, 0.0F);
        head_fc_w_f32 = alloc_synth_f32(static_cast<Sz>(kFcDim) * kFlatDim, 0.0F);
        if (need_bf16) {
            head_fc_w_bf16 = make_bf16(head_fc_w_f32, static_cast<Sz>(kFcDim) * kFlatDim);
        }
        head_fc_b = alloc_synth_f32(kFcDim, 0.0F);
        dqn_w_f32 = alloc_synth_f32(static_cast<Sz>(kDqnOut) * kFcDim, 0.0F);
        // Bias Riichi (action 37 -> bias[38]) slightly high so synthetic sanitizer tests exercise
        // Pass-2 Riichi selection whenever a tenpai hand appears!
        std::vector<float> h_dqn_b(kDqnOut, 0.0F);
        h_dqn_b[38] = 0.5F;
        ck(cudaMalloc(&dqn_b, static_cast<Sz>(kDqnOut) * sizeof(float)), "mortal synth dqn_b");
        allocs.push_back(dqn_b);
        ck(cudaMemcpy(
               dqn_b,
               h_dqn_b.data(),
               static_cast<Sz>(kDqnOut) * sizeof(float),
               cudaMemcpyHostToDevice
           ),
           "mortal synth h2d dqn_b");
        if (need_bf16) {
            ck(cudaDeviceSynchronize(), "mortal synth bf16 sync");
        }
    }

    void load(const std::string& path, bool need_bf16) {
        if (path == "__synthetic__") {
            load_synthetic(need_bf16);
            return;
        }
        const bool is_hopper = query_is_hopper_device();
        stem_k_bf16 = is_hopper ? kHopperStemKPad : kStemKRaw;
        SafeTensorsFile st(path);
        stem_w_f32 =
            upload_f32(st, "stem.weight", static_cast<Sz>(kC) * static_cast<Sz>(kStemKRaw));
        if (need_bf16) {
            if (is_hopper) {
                stem_w_bf16 = make_bf16_padded_rows(stem_w_f32, kC, kStemKRaw, kHopperStemKPad);
            } else {
                stem_w_bf16 =
                    make_bf16(stem_w_f32, static_cast<Sz>(kC) * static_cast<Sz>(kStemKRaw));
            }
        }
        for (int b = 0; b < kBlocks; ++b) {
            const std::string p = "b" + std::to_string(b) + ".";
            auto& bw = blocks[b];
            bw.bn0_s = upload_f32(st, p + "bn0.scale", kC);
            bw.bn0_b = upload_f32(st, p + "bn0.shift", kC);
            bw.conv0_w_f32 = upload_f32(st, p + "conv0.weight", static_cast<Sz>(kC) * 3U * kC);
            if (need_bf16) {
                bw.conv0_w_bf16 = make_bf16(bw.conv0_w_f32, static_cast<Sz>(kC) * 3U * kC);
            }
            bw.bn1_s = upload_f32(st, p + "bn1.scale", kC);
            bw.bn1_b = upload_f32(st, p + "bn1.shift", kC);
            bw.conv1_w_f32 = upload_f32(st, p + "conv1.weight", static_cast<Sz>(kC) * 3U * kC);
            if (need_bf16) {
                bw.conv1_w_bf16 = make_bf16(bw.conv1_w_f32, static_cast<Sz>(kC) * 3U * kC);
            }
            bw.ca_fc0_w = upload_f32(st, p + "ca.fc0.weight", static_cast<Sz>(kCaHidden) * kC);
            bw.ca_fc0_b = upload_f32(st, p + "ca.fc0.bias", kCaHidden);
            bw.ca_fc1_w = upload_f32(st, p + "ca.fc1.weight", static_cast<Sz>(kC) * kCaHidden);
            bw.ca_fc1_b = upload_f32(st, p + "ca.fc1.bias", kC);
        }
        head_bn_s = upload_f32(st, "head.bn.scale", kC);
        head_bn_b = upload_f32(st, "head.bn.shift", kC);
        head_conv_w_f32 = upload_f32(st, "head.conv.weight", static_cast<Sz>(kHeadCh) * 3U * kC);
        if (need_bf16) {
            head_conv_w_bf16 = make_bf16(head_conv_w_f32, static_cast<Sz>(kHeadCh) * 3U * kC);
        }
        head_conv_b = upload_f32(st, "head.conv.bias", kHeadCh);
        head_fc_w_f32 = upload_f32(st, "head.fc.weight", static_cast<Sz>(kFcDim) * kFlatDim);
        if (need_bf16) {
            head_fc_w_bf16 = make_bf16(head_fc_w_f32, static_cast<Sz>(kFcDim) * kFlatDim);
        }
        head_fc_b = upload_f32(st, "head.fc.bias", kFcDim);
        dqn_w_f32 = upload_f32(st, "dqn.weight", static_cast<Sz>(kDqnOut) * kFcDim);
        dqn_b = upload_f32(st, "dqn.bias", kDqnOut);
        if (need_bf16) {
            ck(cudaDeviceSynchronize(), "mortal weight bf16 sync");
        }
    }
};

struct LtShapeKey {
    int m = 0;
    int n = 0;
    int k = 0;
    int out_bf16 = 0;

    bool operator==(const LtShapeKey& o) const noexcept {
        return m == o.m && n == o.n && k == o.k && out_bf16 == o.out_bf16;
    }
};

struct LtShapeKeyHash {
    Sz operator()(const LtShapeKey& x) const noexcept {
        constexpr Sz kMix = static_cast<Sz>(0x9E3779B97F4A7C15ULL);
        Sz h = static_cast<Sz>(x.m) * kMix;
        h ^= static_cast<Sz>(x.n) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<Sz>(x.k) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<Sz>(x.out_bf16) + kMix + (h << 6U) + (h >> 2U);
        return h;
    }
};

struct LtPlanEntry {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool has_algo = false;
};

struct ScopedCudaEvent {
    cudaEvent_t ev = nullptr;

    ScopedCudaEvent() {
        ck(cudaEventCreate(&ev), "m lt event create");
    }

    ~ScopedCudaEvent() {
        if (ev != nullptr) {
            (void)cudaEventDestroy(ev);
        }
    }

    ScopedCudaEvent(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;
};

struct MortalDeviceSig {
    std::size_t lt_ver = 0U;
    int cc_maj = 0;
    int cc_min = 0;
    int sm_count = 0;
};

MortalDeviceSig query_mortal_dev_sig() noexcept {
    MortalDeviceSig s{};
    s.lt_ver = cublasLtGetVersion();
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        if (cudaDeviceGetAttribute(&s.cc_maj, cudaDevAttrComputeCapabilityMajor, dev) !=
            cudaSuccess) {
            (void)cudaGetLastError();
        }
        if (cudaDeviceGetAttribute(&s.cc_min, cudaDevAttrComputeCapabilityMinor, dev) !=
            cudaSuccess) {
            (void)cudaGetLastError();
        }
        if (cudaDeviceGetAttribute(&s.sm_count, cudaDevAttrMultiProcessorCount, dev) !=
            cudaSuccess) {
            (void)cudaGetLastError();
        }
    } else {
        (void)cudaGetLastError();
    }
    return s;
}

struct MortalLtDiskCache {
    std::mutex mu;
    bool loaded = false;
    std::string path;
    std::unordered_map<std::string, cublasLtMatmulAlgo_t> algos;
    std::unordered_map<std::string, cublasLtMatmulAlgo_t> canonical_mk_algos;
    std::unordered_map<std::string, int> canonical_mk_best_n;
};

MortalLtDiskCache& mortal_lt_disk_cache() {
    static auto* c = new MortalLtDiskCache();
    return *c;
}

bool mortal_lt_autotune_disabled() noexcept {
    const char* const env_dis = std::getenv("HYDRA3_DISABLE_LT_AUTOTUNE");
    if (env_dis != nullptr && env_dis[0] == '1') {
        return true;
    }
    const char* const env_fast = std::getenv("HYDRA3_CUBLAS_FAST_PROBE");
    return env_fast != nullptr && env_fast[0] == '1';
}

int mortal_lt_max_canonical_n(const LtShapeKey& k) noexcept {
    if (k.m == kDqnOut && k.k == kFcDim) {
        return 65535;
    }
    const int max_chunk = (k.out_bf16 <= 1) ? kHopperMaxChunkBf16 : kHopperMaxChunkF32;
    return (k.m == kFcDim && k.k == kFlatDim) ? max_chunk : (max_chunk * kLen);
}

int mortal_lt_batch_tier(const LtShapeKey& k) noexcept {
    // Step-4 Dueling DQN FP32 head uses ONE canonical tier across all batch sizes so changing B
    // never switches K-tile / reduction order.
    if (k.m == kDqnOut && k.k == kFcDim) {
        return 0;
    }
    // Tier 0: tiny-batch / Pass-2 (B <= 32) -> small-N / tall-M Hopper tile.
    // Tier 1: large-batch / Pass-1 (B >= 64, up to 384 BF16 / 256 FP32) -> L2-resident Hopper tile.
    // HeadFC uses n == B (m == kFcDim, k == kFlatDim); Stem/Conv0-1/HeadConv use n == B * kLen.
    const int n_small_max = (k.m == kFcDim && k.k == kFlatDim) ? 32 : (32 * kLen);
    return (k.n <= n_small_max) ? 0 : 1;
}

struct ScopedPosixFlock {
    int fd = -1;

    ScopedPosixFlock(const std::string& lock_path, int operation, bool create_if_missing) noexcept {
        const int flags = create_if_missing ? (O_CREAT | O_RDWR) : O_RDONLY;
        fd = ::open(lock_path.c_str(), flags, 0666);
        if (fd < 0) {
            return;
        }
        int rc = 0;
        do {
            rc = ::flock(fd, operation);
        } while (rc != 0 && errno == EINTR);
        if (rc != 0) {
            (void)::close(fd);
            fd = -1;
        }
    }

    ~ScopedPosixFlock() noexcept {
        if (fd >= 0) {
            (void)::flock(fd, LOCK_UN);
            (void)::close(fd);
        }
    }

    ScopedPosixFlock(const ScopedPosixFlock&) = delete;
    ScopedPosixFlock& operator=(const ScopedPosixFlock&) = delete;
};

std::string mortal_lt_cache_key(const MortalDeviceSig& sig, const LtShapeKey& k) {
    char buf[160];
    (void)std::snprintf(
        buf,
        sizeof(buf),
        "mortal_v3 %zu %d %d %d %d %d %d %d",
        sig.lt_ver,
        sig.cc_maj,
        sig.cc_min,
        sig.sm_count,
        k.m,
        k.n,
        k.k,
        k.out_bf16
    );
    return std::string(buf);
}

std::string mortal_lt_canonical_mk_key(const MortalDeviceSig& sig, const LtShapeKey& k) {
    char buf[160];
    (void)std::snprintf(
        buf,
        sizeof(buf),
        "mortal_mk_v3 %zu %d %d %d %d %d %d %d",
        sig.lt_ver,
        sig.cc_maj,
        sig.cc_min,
        sig.sm_count,
        k.m,
        k.k,
        k.out_bf16,
        mortal_lt_batch_tier(k)
    );
    return std::string(buf);
}

void mortal_lt_load_disk_locked(MortalLtDiskCache& c) {
    if (c.loaded) {
        return;
    }
    c.loaded = true;
    const char* env_p = std::getenv("HYDRA_GH200_LT_CACHE");
    if (env_p == nullptr || env_p[0] == '\0') {
        return;
    }
    c.path = env_p;
    const ScopedPosixFlock read_lock(c.path + ".lock", LOCK_SH, false);
    std::ifstream ifs(c.path);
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
        MortalDeviceSig sig{};
        LtShapeKey k{};
        if (!(iss >> ver >> sig.lt_ver >> sig.cc_maj >> sig.cc_min >> sig.sm_count >> k.m >> k.n >>
              k.k >> k.out_bf16) ||
            ver != "mortal_v3") {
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
            c.algos[mortal_lt_cache_key(sig, k)] = algo;
            // Ignore stale B > max_chunk (e.g. legacy B=512/1024) entries for canonical Tier-1
            // selection so 50 MB L2-resident chunks tune fresh; within a tier, prefer largest n.
            if (k.n <= mortal_lt_max_canonical_n(k)) {
                const std::string mk_key = mortal_lt_canonical_mk_key(sig, k);
                const auto nit = c.canonical_mk_best_n.find(mk_key);
                if (nit == c.canonical_mk_best_n.end() || k.n >= nit->second) {
                    c.canonical_mk_algos[mk_key] = algo;
                    c.canonical_mk_best_n[mk_key] = k.n;
                }
            }
        }
    }
}

void mortal_lt_persist_disk_locked(
    MortalLtDiskCache& c,
    const MortalDeviceSig& sig,
    const LtShapeKey& k,
    const cublasLtMatmulAlgo_t& algo,
    bool write_disk
) {
    mortal_lt_load_disk_locked(c);
    const std::string key = mortal_lt_cache_key(sig, k);
    c.algos[key] = algo;
    if (k.n <= mortal_lt_max_canonical_n(k)) {
        const std::string mk_key = mortal_lt_canonical_mk_key(sig, k);
        const auto nit = c.canonical_mk_best_n.find(mk_key);
        if (nit == c.canonical_mk_best_n.end() || k.n >= nit->second) {
            c.canonical_mk_algos[mk_key] = algo;
            c.canonical_mk_best_n[mk_key] = k.n;
        }
    }
    if (!write_disk || c.path.empty()) {
        return;
    }
    std::error_code ec;
    const std::filesystem::path p(c.path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    const ScopedPosixFlock write_lock(c.path + ".lock", LOCK_EX, true);
    std::ofstream ofs(c.path, std::ios::app);
    if (!ofs.is_open()) {
        return;
    }
    char hex_buf[256];
    (void)std::snprintf(
        hex_buf,
        sizeof(hex_buf),
        "%s %016llx %016llx %016llx %016llx %016llx %016llx %016llx %016llx\n",
        key.c_str(),
        static_cast<unsigned long long>(algo.data[0]),
        static_cast<unsigned long long>(algo.data[1]),
        static_cast<unsigned long long>(algo.data[2]),
        static_cast<unsigned long long>(algo.data[3]),
        static_cast<unsigned long long>(algo.data[4]),
        static_cast<unsigned long long>(algo.data[5]),
        static_cast<unsigned long long>(algo.data[6]),
        static_cast<unsigned long long>(algo.data[7])
    );
    ofs << hex_buf;
    ofs.flush();
}

struct HopperGraphKey {
    const void* w_id = nullptr;
    const float* obs = nullptr;
    const std::uint8_t* mask = nullptr;
    float* q46 = nullptr;
    std::int32_t* act = nullptr;
    int b_pad = 0;

    bool operator==(const HopperGraphKey& o) const noexcept {
        return w_id == o.w_id && obs == o.obs && mask == o.mask && q46 == o.q46 && act == o.act &&
            b_pad == o.b_pad;
    }
};

struct HopperGraphKeyHash {
    Sz operator()(const HopperGraphKey& x) const noexcept {
        constexpr Sz kMix = static_cast<Sz>(0x9E3779B97F4A7C15ULL);
        Sz h = reinterpret_cast<Sz>(x.w_id) * kMix;
        h ^= reinterpret_cast<Sz>(x.obs) + kMix + (h << 6U) + (h >> 2U);
        h ^= reinterpret_cast<Sz>(x.mask) + kMix + (h << 6U) + (h >> 2U);
        h ^= reinterpret_cast<Sz>(x.q46) + kMix + (h << 6U) + (h >> 2U);
        h ^= reinterpret_cast<Sz>(x.act) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<Sz>(x.b_pad) + kMix + (h << 6U) + (h >> 2U);
        return h;
    }
};

}  // namespace hydra3::ext::mortal_detail
