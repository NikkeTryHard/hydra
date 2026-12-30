#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>

#include "v72_eval_buffers.cuh"
#include "v72_eval_detail.cuh"

namespace hydra3::v72 {

struct HydraEvalGraphKey {
    const std::int8_t* desc = nullptr;
    const std::uint16_t* cand_feat = nullptr;
    const U32* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    int b_pad = 0;
    int evlen_pad = 0;
    int tc_pad = 0;

    bool operator==(const HydraEvalGraphKey& o) const noexcept {
        return desc == o.desc && cand_feat == o.cand_feat && offsets == o.offsets && lc == o.lc &&
            b_pad == o.b_pad && evlen_pad == o.evlen_pad && tc_pad == o.tc_pad;
    }
};

struct HydraEvalGraphKeyHash {
    Sz operator()(const HydraEvalGraphKey& x) const noexcept {
        constexpr Sz kMix = static_cast<Sz>(0x9E3779B97F4A7C15ULL);
        Sz h = reinterpret_cast<Sz>(x.desc) * kMix;
        h ^= reinterpret_cast<Sz>(x.cand_feat) + kMix + (h << 6U) + (h >> 2U);
        h ^= reinterpret_cast<Sz>(x.offsets) + kMix + (h << 6U) + (h >> 2U);
        h ^= reinterpret_cast<Sz>(x.lc) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<Sz>(x.b_pad) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<Sz>(x.evlen_pad) + kMix + (h << 6U) + (h >> 2U);
        h ^= static_cast<Sz>(x.tc_pad) + kMix + (h << 6U) + (h >> 2U);
        return h;
    }
};

struct HydraEvalGraphEntry {
    int seen = 0;
    cudaGraphExec_t exec = nullptr;
    bool failed = false;
};

struct EvalSlotModel {
    std::string family;
    bool is_hopper = false;
    V72ModelConfig v72_cfg{};
    std::unique_ptr<V72ModelParams> v72;
    std::unique_ptr<V72ModelWorkspace> ws_v72;
    std::unique_ptr<hydra3::v71::V71PolicyParams> v71;
    std::unique_ptr<hydra3::v71::V71ForwardWorkspace> ws_v71;
    std::unique_ptr<hydra3::v71::V71PolicyRunner> run_v71;
    std::unique_ptr<hydra3::ext::MortalV4GpuEngine> mortal;
    std::unique_ptr<hydra3::ext::EpsilonPrismGpuEngine> epsilon;
    std::unordered_map<HydraEvalGraphKey, HydraEvalGraphEntry, HydraEvalGraphKeyHash> v72_graphs;

    ~EvalSlotModel() {
        for (auto& kv : v72_graphs) {
            if (kv.second.exec != nullptr) {
                (void)cudaGraphExecDestroy(kv.second.exec);
                kv.second.exec = nullptr;
            }
        }
        v72_graphs.clear();
    }

    void init(
        const std::string& type,
        const std::string& arch,
        const std::string& ckpt,
        bool fp32,
        const std::string& prec_str,
        int B,
        int compact_b_cap,
        int cap_cands,
        bool hopper,
        U64 seed
    );
    void infer_actions(
        const mahcu::CudaBatch& batch,
        const EvalBuffers& buf,
        const EvalInferSide& s,
        cudaStream_t stream
    );
};

}  // namespace hydra3::v72
