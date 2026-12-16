// 100% GPU Mortal v4 (`0308`) host orchestrator on mahcu::CudaBatch.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "ext/mortal_v4_common.cuh"
#include "hydra3/ext/mortal_v4_gpu.hpp"

namespace hydra3::ext {
namespace {

using namespace mortal_detail;
using Sz = std::size_t;

void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
    }
}

__global__ void __launch_bounds__(256, 4) mortal_iota_kernel(int* out, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        out[i] = i;
    }
}

}  // namespace

struct MortalV4GpuEngine::Impl {
    MortalV4Config cfg{};
    int max_b = 0;
    MortalNetWeights* w = nullptr;
    MortalNetWorkspace* net_ws = nullptr;
    MortalSpWorkspace* sp_ws = nullptr;

    // Device scratch for compacted active lanes & Pass-2 Riichi / kan_select
    int* d_active_lanes = nullptr;
    mahcu::u32* d_active_count = nullptr;
    float* d_obs_p1 = nullptr;  // [max_b, 1012, 34]
    std::uint8_t* d_mask_p1 = nullptr;  // [max_b, 46]
    float* d_q46_p1 = nullptr;  // [max_b, 46]
    std::int32_t* d_act_p1 = nullptr;  // [max_b]
    MortalExtractedState* d_ext = nullptr;  // [max_b]

    mahcu::u8* d_p2_slot_flags = nullptr;
    int* d_p2_slots = nullptr;
    mahcu::u8* d_p2_kind = nullptr;
    mahcu::u32* d_p2_count = nullptr;
    float* d_obs_p2 = nullptr;  // [max_b, 1012, 34]
    std::uint8_t* d_mask_p2 = nullptr;  // [max_b, 46]
    std::int32_t* d_act_p2 = nullptr;  // [max_b]
    mahcu::u32* h_counts = nullptr;  // pinned [2]

    Impl(const MortalV4Config& c, int max_batch) : cfg(c), max_b(max_batch) {
        if (max_b <= 0) {
            throw std::invalid_argument("MortalV4GpuEngine: max_batch must be > 0");
        }
        try {
            w = create_mortal_weights(
                cfg.weights_safetensors,
                cfg.precision == MortalPrecision::Bf16
            );
            net_ws = create_mortal_workspace(max_b, cfg.precision);
            sp_ws = create_mortal_sp_workspace(max_b);
            const Sz b = static_cast<Sz>(max_b);
            auto mal = [](auto*& p, Sz n) {
                ck(cudaMalloc(&p, n * sizeof(*p)), "mortal eng malloc");
            };
            mal(d_active_lanes, b);
            mal(d_active_count, 1U);
            mal(d_obs_p1, b * kInCh * kLen);
            mal(d_mask_p1, b * kActSpace);
            ck(cudaMemset(d_obs_p1, 0, b * kInCh * kLen * sizeof(float)), "mortal zero obs_p1");
            ck(cudaMemset(d_mask_p1, 0, b * kActSpace), "mortal zero mask_p1");
            mal(d_q46_p1, b * kActSpace);
            mal(d_act_p1, b);
            mal(d_ext, b);
            mal(d_p2_slot_flags, b);
            mal(d_p2_slots, b);
            mal(d_p2_kind, b);
            mal(d_p2_count, 1U);
            mal(d_obs_p2, b * kInCh * kLen);
            mal(d_mask_p2, b * kActSpace);
            mal(d_act_p2, b);
            ck(cudaMallocHost(&h_counts, 2U * sizeof(mahcu::u32)), "mortal eng pinned");
        } catch (...) {
            cleanup();
            throw;
        }
    }

    void cleanup() noexcept {
        auto fr = [](auto*& p) {
            if (p != nullptr) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        fr(d_active_lanes);
        fr(d_active_count);
        fr(d_obs_p1);
        fr(d_mask_p1);
        fr(d_q46_p1);
        fr(d_act_p1);
        fr(d_ext);
        fr(d_p2_slot_flags);
        fr(d_p2_slots);
        fr(d_p2_kind);
        fr(d_p2_count);
        fr(d_obs_p2);
        fr(d_mask_p2);
        fr(d_act_p2);
        if (h_counts != nullptr) {
            (void)cudaFreeHost(h_counts);
            h_counts = nullptr;
        }
        destroy_mortal_sp_workspace(sp_ws);
        sp_ws = nullptr;
        destroy_mortal_workspace(net_ws);
        net_ws = nullptr;
        destroy_mortal_weights(w);
        w = nullptr;
    }

    ~Impl() {
        cleanup();
    }
};

MortalV4GpuEngine::MortalV4GpuEngine(const MortalV4Config& cfg, int max_batch)
    : impl_(std::make_unique<Impl>(cfg, max_batch)) {}

MortalV4GpuEngine::~MortalV4GpuEngine() = default;

void MortalV4GpuEngine::forward_net_async(
    const float* d_obs_nchw,
    const std::uint8_t* d_mask46,
    int batch,
    float* d_q46_out,
    std::int32_t* d_act_out,
    void* cuda_stream
) {
    cudaStream_t s = static_cast<cudaStream_t>(cuda_stream);
    run_mortal_net_forward(
        *impl_->w,
        *impl_->net_ws,
        d_obs_nchw,
        d_mask46,
        batch,
        d_q46_out,
        d_act_out,
        s
    );
}

void MortalV4GpuEngine::encode_obs_from_batch_async(
    const mahcu::CudaBatch& batch,
    float* d_obs_nchw,
    std::uint8_t* d_mask46,
    bool at_kan_select,
    void* cuda_stream
) {
    const int n = batch.games();
    if (n <= 0)
        return;
    if (n > impl_->max_b) {
        throw std::invalid_argument("encode_obs_from_batch_async: batch.games() > max_batch");
    }
    cudaStream_t s = static_cast<cudaStream_t>(cuda_stream);
    mahcu::fast::DeviceBatch fb{};
    mahcu::Tables tbl{};
    batch.get_fast_device_handles(&fb, &tbl);

    const unsigned int blks = static_cast<unsigned int>((n + 255) / 256);
    mortal_iota_kernel<<<blks, 256U, 0U, s>>>(impl_->d_active_lanes, n);
    ck(cudaGetLastError(), "mortal iota launch");
    launch_mortal_encode_base(
        {fb,
         tbl,
         impl_->d_active_lanes,
         n,
         at_kan_select,
         false,
         d_obs_nchw,
         d_mask46,
         impl_->d_ext},
        s
    );
    launch_mortal_sp_tables(impl_->d_ext, tbl, n, *impl_->sp_ws, d_obs_nchw, s);
}

void MortalV4GpuEngine::infer_active_lanes_async(
    const mahcu::CudaBatch& batch,
    const int* d_active_lanes,
    int active_count,
    std::int32_t* d_mahcu_actions_out,
    void* cuda_stream
) {
    if (active_count <= 0) {
        return;
    }
    if (active_count > impl_->max_b) {
        throw std::invalid_argument("MortalV4GpuEngine: active_count > max_batch");
    }
    cudaStream_t s = static_cast<cudaStream_t>(cuda_stream);
    mahcu::fast::DeviceBatch fb{};
    mahcu::Tables tbl{};
    batch.get_fast_device_handles(&fb, &tbl);

    launch_mortal_encode_base(
        {fb,
         tbl,
         d_active_lanes,
         active_count,
         false,
         impl_->cfg.enable_quick_eval,
         impl_->d_obs_p1,
         impl_->d_mask_p1,
         impl_->d_ext},
        s
    );
    launch_mortal_sp_tables(impl_->d_ext, tbl, active_count, *impl_->sp_ws, impl_->d_obs_p1, s);
    run_mortal_net_forward(
        *impl_->w,
        *impl_->net_ws,
        impl_->d_obs_p1,
        impl_->d_mask_p1,
        active_count,
        impl_->d_q46_p1,
        impl_->d_act_p1,
        s
    );

    launch_mortal_post_pass1(
        {impl_->d_ext,
         d_active_lanes,
         active_count,
         impl_->d_q46_p1,
         impl_->d_act_p1,
         tbl,
         impl_->cfg.enable_agari_guard,
         d_mahcu_actions_out,
         impl_->d_p2_slot_flags,
         impl_->d_p2_slots,
         impl_->d_p2_kind,
         impl_->d_p2_count},
        s
    );
    ck(cudaMemcpyAsync(
           impl_->h_counts + 1,
           impl_->d_p2_count,
           sizeof(mahcu::u32),
           cudaMemcpyDeviceToHost,
           s
       ),
       "mortal d2h p2");
    ck(cudaStreamSynchronize(s), "mortal sync p2");
    const int p2 = static_cast<int>(impl_->h_counts[1]);
    if (p2 > 0) {
        launch_mortal_prep_pass2(
            {impl_->d_ext,
             impl_->d_p2_slots,
             impl_->d_p2_kind,
             p2,
             impl_->d_obs_p1,
             impl_->d_obs_p2,
             impl_->d_mask_p2},
            s
        );
        run_mortal_net_forward(
            *impl_->w,
            *impl_->net_ws,
            impl_->d_obs_p2,
            impl_->d_mask_p2,
            p2,
            nullptr,
            impl_->d_act_p2,
            s
        );
        launch_mortal_finish_pass2(
            {impl_->d_ext,
             d_active_lanes,
             impl_->d_p2_slots,
             impl_->d_p2_kind,
             impl_->d_act_p2,
             p2,
             d_mahcu_actions_out},
            s
        );
    }
}

void MortalV4GpuEngine::infer_batch_actions_async(
    const mahcu::CudaBatch& batch,
    const std::uint8_t* d_lane_mask,
    std::int32_t* d_mahcu_actions_out,
    void* cuda_stream
) {
    const int n = batch.games();
    if (n <= 0)
        return;
    if (n > impl_->max_b) {
        throw std::invalid_argument("infer_batch_actions_async: batch.games() > max_batch");
    }
    cudaStream_t s = static_cast<cudaStream_t>(cuda_stream);
    mahcu::fast::DeviceBatch fb{};
    mahcu::Tables tbl{};
    batch.get_fast_device_handles(&fb, &tbl);

    launch_mortal_compact_active(fb, d_lane_mask, impl_->d_active_lanes, impl_->d_active_count, s);
    ck(cudaMemcpyAsync(
           impl_->h_counts + 0,
           impl_->d_active_count,
           sizeof(mahcu::u32),
           cudaMemcpyDeviceToHost,
           s
       ),
       "mortal d2h active");
    ck(cudaStreamSynchronize(s), "mortal sync active");
    const int active = static_cast<int>(impl_->h_counts[0]);
    if (active <= 0) {
        return;
    }
    infer_active_lanes_async(
        batch,
        impl_->d_active_lanes,
        active,
        d_mahcu_actions_out,
        cuda_stream
    );
}

}  // namespace hydra3::ext
