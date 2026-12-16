// Clean-room 100% GPU Epsilon-Prism v760 (`epsilon-prism-v2`) host orchestrator on mahcu::CudaBatch.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "ext/epsilon_prism_common.cuh"
#include "ext/epsilon_prism_net_internal.cuh"
#include "hydra3/ext/epsilon_prism_gpu.hpp"

namespace hydra3::ext {
namespace {

using namespace epsilon_detail;
using Sz = std::size_t;

void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
    }
}

struct ActiveLanesRestoreGuard {
    int*& slot;
    int* saved;

    ActiveLanesRestoreGuard(int*& target, const int* alias) noexcept : slot(target), saved(target) {
        if (alias != nullptr && alias != saved) {
            slot = const_cast<int*>(alias);
        }
    }

    ActiveLanesRestoreGuard(const ActiveLanesRestoreGuard&) = delete;
    ActiveLanesRestoreGuard& operator=(const ActiveLanesRestoreGuard&) = delete;

    ~ActiveLanesRestoreGuard() {
        slot = saved;
    }
};

}  // namespace

struct EpsilonPrismGpuEngine::Impl {
    EpsilonPrismConfig cfg{};
    int max_b = 0;
    EpsilonNetWeights* w = nullptr;
    EpsilonNetWorkspace* ws = nullptr;
    EpsilonBatchDeviceBuf buf{};
    EpsParsedState* d_parsed = nullptr;
    mahcu::u32* h_meta = nullptr;  // pinned [4]: active_cnt, max_ev, total_trans, total_act

    Impl(const EpsilonPrismConfig& c, int max_batch) : cfg(c), max_b(max_batch) {
        if (max_b <= 0) {
            throw std::invalid_argument("EpsilonPrismGpuEngine: max_batch must be > 0");
        }
        try {
            w = create_epsilon_weights(cfg.weights_bin, cfg.precision == EpsilonPrecision::Bf16);
            ws = create_epsilon_workspace(max_b, cfg.precision);
            allocate_epsilon_batch_buf(buf, max_b);
            ck(cudaMalloc(&d_parsed, static_cast<Sz>(max_b) * sizeof(EpsParsedState)),
               "eps malloc parsed");
            ck(cudaMallocHost(&h_meta, 4U * sizeof(mahcu::u32)), "eps malloc pinned meta");
        } catch (...) {
            cleanup();
            throw;
        }
    }

    void cleanup() noexcept {
        if (h_meta != nullptr) {
            (void)cudaFreeHost(h_meta);
            h_meta = nullptr;
        }
        if (d_parsed != nullptr) {
            (void)cudaFree(d_parsed);
            d_parsed = nullptr;
        }
        free_epsilon_batch_buf(buf);
        destroy_epsilon_workspace(ws);
        ws = nullptr;
        destroy_epsilon_weights(w);
        w = nullptr;
    }

    ~Impl() {
        cleanup();
    }
};

EpsilonPrismGpuEngine::EpsilonPrismGpuEngine(const EpsilonPrismConfig& cfg, int max_batch)
    : impl_(std::make_unique<Impl>(cfg, max_batch)) {}

EpsilonPrismGpuEngine::~EpsilonPrismGpuEngine() = default;

int EpsilonPrismGpuEngine::forward_tokenized_row_sync(
    const EpsilonTokenizedRowView& row,
    float* scores_out,
    void* cuda_stream
) {
    if (row.n_events < 0 || row.n_events > kMaxEv) {
        throw std::invalid_argument("forward_tokenized_row_sync: n_events out of range");
    }
    if (row.n_trans <= 0 || row.n_trans > impl_->buf.max_trans_tot || row.n_actions <= 0 ||
        row.n_actions > impl_->buf.max_act_tot) {
        throw std::invalid_argument("forward_tokenized_row_sync: n_trans/n_actions out of range");
    }
    cudaStream_t s = static_cast<cudaStream_t>(cuda_stream);
    auto& buf = impl_->buf;

    ck(cudaMemcpyAsync(
           buf.round_cat,
           row.round_cat,
           kRoundCatW * sizeof(std::int32_t),
           cudaMemcpyHostToDevice,
           s
       ),
       "eps row round_cat");
    ck(cudaMemcpyAsync(
           buf.round_scalar,
           row.round_scalar,
           sizeof(float),
           cudaMemcpyHostToDevice,
           s
       ),
       "eps row round_scl");
    ck(cudaMemcpyAsync(
           buf.seat_cat,
           row.seat_cat,
           4U * kSeatCatW * sizeof(std::int32_t),
           cudaMemcpyHostToDevice,
           s
       ),
       "eps row seat_cat");
    ck(cudaMemcpyAsync(
           buf.seat_scalar,
           row.seat_scalar,
           4U * 2U * sizeof(float),
           cudaMemcpyHostToDevice,
           s
       ),
       "eps row seat_scl");
    ck(cudaMemcpyAsync(
           buf.tile_cat,
           row.tile_cat,
           34U * kTileCatW * sizeof(std::int32_t),
           cudaMemcpyHostToDevice,
           s
       ),
       "eps row tile_cat");
    if (row.n_events > 0) {
        ck(cudaMemcpyAsync(
               buf.event_cat,
               row.event_cat,
               static_cast<Sz>(row.n_events) * kEventCatW * sizeof(std::int32_t),
               cudaMemcpyHostToDevice,
               s
           ),
           "eps row event_cat");
        ck(cudaMemcpyAsync(
               buf.event_scalar,
               row.event_scalar,
               static_cast<Sz>(row.n_events) * sizeof(float),
               cudaMemcpyHostToDevice,
               s
           ),
           "eps row event_scl");
    }
    const std::int32_t ev_cnt = row.n_events;
    ck(cudaMemcpyAsync(buf.event_count, &ev_cnt, sizeof(std::int32_t), cudaMemcpyHostToDevice, s),
       "eps row ev_cnt");

    // Pad S x S x 2 rel_codes into [1, kMaxSeq, kMaxSeq, 2]
    const int S = kFixed + row.n_events;
    std::vector<std::int16_t> rel_pad(static_cast<Sz>(kMaxSeq) * kMaxSeq * 2U, 0);
    for (int q = 0; q < S; ++q) {
        for (int k = 0; k < S; ++k) {
            const Sz src_i = (static_cast<Sz>(q) * static_cast<Sz>(S) + static_cast<Sz>(k)) * 2U;
            const Sz dst_i = (static_cast<Sz>(q) * kMaxSeq + static_cast<Sz>(k)) * 2U;
            rel_pad[dst_i + 0U] = row.rel_codes[src_i + 0U];
            rel_pad[dst_i + 1U] = row.rel_codes[src_i + 1U];
        }
    }
    ck(cudaMemcpyAsync(
           buf.rel_codes,
           rel_pad.data(),
           rel_pad.size() * sizeof(std::int16_t),
           cudaMemcpyHostToDevice,
           s
       ),
       "eps row rel_codes");

    const std::int32_t zero_i = 0;
    const std::uint8_t zero_u8 = 0U;
    const std::int32_t nt = row.n_trans;
    const std::int32_t na = row.n_actions;
    std::vector<std::int32_t> tbatch(static_cast<Sz>(nt), 0);
    ck(cudaMemcpyAsync(buf.trans_off, &zero_i, sizeof(std::int32_t), cudaMemcpyHostToDevice, s),
       "eps row toff");
    ck(cudaMemcpyAsync(buf.trans_cnt, &nt, sizeof(std::int32_t), cudaMemcpyHostToDevice, s),
       "eps row tcnt");
    ck(cudaMemcpyAsync(
           buf.trans_batch,
           tbatch.data(),
           static_cast<Sz>(nt) * sizeof(std::int32_t),
           cudaMemcpyHostToDevice,
           s
       ),
       "eps row tbatch");
    ck(cudaMemcpyAsync(
           buf.trans_cat,
           row.trans_cat,
           static_cast<Sz>(nt) * kTransCatW * sizeof(std::int32_t),
           cudaMemcpyHostToDevice,
           s
       ),
       "eps row tcat");
    ck(cudaMemcpyAsync(
           buf.trans_scalar,
           row.trans_scalar,
           static_cast<Sz>(nt) * 6U * sizeof(float),
           cudaMemcpyHostToDevice,
           s
       ),
       "eps row tscl");
    ck(cudaMemcpyAsync(
           buf.trans_code,
           row.trans_code,
           static_cast<Sz>(nt) * kFixed * sizeof(std::int32_t),
           cudaMemcpyHostToDevice,
           s
       ),
       "eps row tcode");
    ck(cudaMemcpyAsync(
           buf.discard_exact,
           row.discard_exact,
           static_cast<Sz>(nt) * 8U * sizeof(float),
           cudaMemcpyHostToDevice,
           s
       ),
       "eps row dexact");
    ck(cudaMemcpyAsync(buf.act_off, &zero_i, sizeof(std::int32_t), cudaMemcpyHostToDevice, s),
       "eps row aoff");
    ck(cudaMemcpyAsync(buf.act_cnt, &na, sizeof(std::int32_t), cudaMemcpyHostToDevice, s),
       "eps row acnt");
    ck(cudaMemcpyAsync(
           buf.action_col,
           row.action_col,
           static_cast<Sz>(na) * 6U * sizeof(std::int32_t),
           cudaMemcpyHostToDevice,
           s
       ),
       "eps row acol");
    ck(cudaMemcpyAsync(
           buf.action_exact,
           row.action_exact,
           static_cast<Sz>(na) * 10U * sizeof(float),
           cudaMemcpyHostToDevice,
           s
       ),
       "eps row aexact");
    ck(cudaMemcpyAsync(
           buf.prior,
           row.prior,
           static_cast<Sz>(na) * sizeof(float),
           cudaMemcpyHostToDevice,
           s
       ),
       "eps row prior");
    ck(cudaMemcpyAsync(buf.is_trivial, &zero_u8, sizeof(std::uint8_t), cudaMemcpyHostToDevice, s),
       "eps row trivial");

    run_epsilon_net_forward(*impl_->w, *impl_->ws, {&buf, 1, row.n_events, nt, na, nullptr}, s);

    std::int32_t chosen = 0;
    if (scores_out != nullptr) {
        ck(cudaMemcpyAsync(
               scores_out,
               buf.act_scores,
               static_cast<Sz>(na) * sizeof(float),
               cudaMemcpyDeviceToHost,
               s
           ),
           "eps row d2h scores");
    }
    ck(cudaMemcpyAsync(&chosen, buf.chosen_idx, sizeof(std::int32_t), cudaMemcpyDeviceToHost, s),
       "eps row d2h chosen");
    ck(cudaStreamSynchronize(s), "eps row sync");
    return static_cast<int>(chosen);
}

void EpsilonPrismGpuEngine::infer_active_lanes_async(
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
        throw std::invalid_argument("EpsilonPrismGpuEngine: active_count > max_batch");
    }
    cudaStream_t s = static_cast<cudaStream_t>(cuda_stream);
    auto& buf = impl_->buf;
    mahcu::fast::DeviceBatch fb{};
    mahcu::Tables tbl{};
    batch.get_fast_device_handles(&fb, &tbl);

    // Temporarily alias buf.active_lanes to caller's compacted active_lanes (zero copy/sync!).
    // RAII restore guarantees ~Impl() never frees caller memory or leaks owned_active_lanes.
    ActiveLanesRestoreGuard active_lanes_guard(buf.active_lanes, d_active_lanes);

    // 2. Parse states -> ROUND/SEAT/TILE/EVENT tokens + build candidates (1 memset + 1 memcpy!)
    ck(cudaMemsetAsync(buf.meta_counters, 0, 3U * sizeof(mahcu::u32), s), "eps zero meta");
    launch_epsilon_parse_state({fb, tbl, buf, impl_->d_parsed, active_count}, s);
    launch_epsilon_build_candidates({impl_->d_parsed, tbl, buf, active_count}, s);

    ck(cudaMemcpyAsync(
           impl_->h_meta + 1,
           buf.meta_counters,
           3U * sizeof(mahcu::u32),
           cudaMemcpyDeviceToHost,
           s
       ),
       "eps d2h meta");
    ck(cudaStreamSynchronize(s), "eps sync meta");

    const int max_ev = std::min<int>(static_cast<int>(impl_->h_meta[1]), kMaxEv);
    const int tot_trans = std::min<int>(static_cast<int>(impl_->h_meta[2]), buf.max_trans_tot);
    const int tot_act = std::min<int>(static_cast<int>(impl_->h_meta[3]), buf.max_act_tot);

    // 3. Build 7-nibble pairwise relation bias matrix + full neural forward + Greedy.argmax!
    if (tot_act == 0) {
        // Every active lane is either trivial (single forced legal action) or has acnt == 0;
        // skip the 2-layer Transformer encoder and scatter chosen_idx / trivial_mahcu_act directly.
        launch_eps_compose_greedy(
            {nullptr,
             nullptr,
             buf.prior,
             buf.trans_off,
             buf.act_off,
             buf.act_cnt,
             buf.action_col,
             buf.act_mahcu_id,
             buf.active_lanes,
             buf.is_trivial,
             buf.trivial_mahcu_act,
             buf.act_scores,
             buf.chosen_idx,
             d_mahcu_actions_out,
             active_count},
            s
        );
        return;
    }
    if (tot_trans > 0) {
        launch_epsilon_build_relations(buf, active_count, max_ev, s);
    }
    run_epsilon_net_forward(
        *impl_->w,
        *impl_->ws,
        {&buf, active_count, max_ev, tot_trans, tot_act, d_mahcu_actions_out},
        s
    );
}

void EpsilonPrismGpuEngine::infer_batch_actions_async(
    const mahcu::CudaBatch& batch,
    const std::uint8_t* d_lane_mask,
    std::int32_t* d_mahcu_actions_out,
    void* cuda_stream
) {
    const int n = batch.games();
    if (n <= 0)
        return;
    if (n > impl_->max_b) {
        throw std::invalid_argument("EpsilonPrismGpuEngine: batch.games() > max_batch");
    }
    cudaStream_t s = static_cast<cudaStream_t>(cuda_stream);
    auto& buf = impl_->buf;
    mahcu::fast::DeviceBatch fb{};
    mahcu::Tables tbl{};
    batch.get_fast_device_handles(&fb, &tbl);

    // 1. Compact active lanes selected by d_lane_mask
    ck(cudaMemsetAsync(buf.active_count, 0, sizeof(mahcu::u32), s), "eps zero active");
    launch_epsilon_compact_active(fb, d_lane_mask, buf.active_lanes, buf.active_count, s);
    ck(cudaMemcpyAsync(
           impl_->h_meta + 0,
           buf.active_count,
           sizeof(mahcu::u32),
           cudaMemcpyDeviceToHost,
           s
       ),
       "eps d2h active");
    ck(cudaStreamSynchronize(s), "eps sync active");
    const int active = static_cast<int>(impl_->h_meta[0]);
    if (active <= 0) {
        return;
    }
    infer_active_lanes_async(batch, buf.active_lanes, active, d_mahcu_actions_out, cuda_stream);
}

}  // namespace hydra3::ext
