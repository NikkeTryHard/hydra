#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/ext/epsilon_prism_gpu.hpp"
#include "hydra3/ext/mortal_v4_gpu.hpp"
#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables_io.hpp"

using namespace mahcu;
using hydra3::ext::EpsilonPrecision;
using hydra3::ext::EpsilonPrismConfig;
using hydra3::ext::EpsilonPrismGpuEngine;
using hydra3::ext::EpsilonTokenizedRowView;
using hydra3::ext::MortalPrecision;
using hydra3::ext::MortalV4Config;
using hydra3::ext::MortalV4GpuEngine;

void ck(cudaError_t e, const char* msg);

template <typename T>
struct CudaDevBuf {
    T* ptr = nullptr;

    CudaDevBuf() = default;
    CudaDevBuf(const CudaDevBuf&) = delete;
    CudaDevBuf& operator=(const CudaDevBuf&) = delete;

    void alloc(std::size_t count, const char* msg) {
        reset();
        ck(cudaMalloc(&ptr, count * sizeof(T)), msg);
    }

    void reset() noexcept {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
            ptr = nullptr;
        }
    }

    ~CudaDevBuf() {
        reset();
    }
};

inline std::string tile37_mjai(int t) {
    static constexpr const char* kNames[37] = {"1m", "2m", "3m",  "4m",  "5m", "6m", "7m", "8m",
                                               "9m", "1p", "2p",  "3p",  "4p", "5p", "6p", "7p",
                                               "8p", "9p", "1s",  "2s",  "3s", "4s", "5s", "6s",
                                               "7s", "8s", "9s",  "E",   "S",  "W",  "N",  "P",
                                               "F",  "C",  "5mr", "5pr", "5sr"};
    if (t < 0 || t >= 37) {
        return "?";
    }
    return kNames[t];
}

int run_mortal_net(
    const std::string& weights,
    const std::string& in_path,
    const std::string& prec_s
);
int run_epsilon_net(
    const std::string& weights,
    const std::string& in_path,
    const std::string& prec_s
);
int run_dump_mahcu_trace(
    const std::string& assets_dir,
    const std::string& mortal_w,
    const std::string& eps_w,
    const std::string& prec_s,
    int n_games,
    int max_decisions,
    const std::string& out_prefix
);
