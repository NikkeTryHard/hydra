// Clean-room 100% GPU CUDA/cuBLAS Epsilon-Prism v760 (`epsilon-prism-v2`) weight loader,
// workspace/buffer lifecycle, and host forward driver.
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "epsilon_net_types.cuh"
#include "epsilon_net_workspace.cuh"
#include "ext/epsilon_prism_net_internal.cuh"

namespace hydra3::ext::epsilon_detail {

EpsilonNetWeights* create_epsilon_weights(const std::string& weights_bin, bool need_bf16) {
    auto* w = new EpsilonNetWeights();
    try {
        w->load(weights_bin, need_bf16);
    } catch (...) {
        delete w;
        throw;
    }
    return w;
}

void destroy_epsilon_weights(EpsilonNetWeights* w) {
    delete w;
}

EpsilonNetWorkspace* create_epsilon_workspace(int max_batch, EpsilonPrecision prec) {
    auto* ws = new EpsilonNetWorkspace();
    try {
        ws->allocate(max_batch, prec);
    } catch (...) {
        delete ws;
        throw;
    }
    return ws;
}

void destroy_epsilon_workspace(EpsilonNetWorkspace* ws) {
    delete ws;
}

void allocate_epsilon_batch_buf(EpsilonBatchDeviceBuf& buf, int max_batch) {
    buf = EpsilonBatchDeviceBuf{};
    try {
        buf.max_b = max_batch;
        buf.max_trans_tot = max_batch * kMaxTransPerGame;
        buf.max_act_tot = max_batch * kMaxActPerGame;
        const Sz b = static_cast<Sz>(max_batch);
        const Sz mt = static_cast<Sz>(buf.max_trans_tot);
        const Sz ma = static_cast<Sz>(buf.max_act_tot);
        auto mal = [](auto*& p, Sz n) {
            eps_ck(cudaMalloc(&p, n * sizeof(*p)), "eps batch buf malloc");
            eps_ck(cudaMemset(p, 0, n * sizeof(*p)), "eps batch buf memset");
        };
        mal(buf.active_lanes, b);
        mal(buf.active_count, 1U);
        mal(buf.meta_counters, 3U);
        buf.max_ev_len = buf.meta_counters + 0;
        buf.total_trans = buf.meta_counters + 1;
        buf.total_act = buf.meta_counters + 2;
        mal(buf.round_cat, b * kRoundCatW);
        mal(buf.round_scalar, b);
        mal(buf.seat_cat, b * 4U * kSeatCatW);
        mal(buf.seat_scalar, b * 4U * 2U);
        mal(buf.tile_cat, b * 34U * kTileCatW);
        mal(buf.event_cat, b * kMaxEv * kEventCatW);
        mal(buf.event_scalar, b * kMaxEv);
        mal(buf.event_count, b);
        mal(buf.relation_attr, b * kMaxSeq * 9U);
        mal(buf.rel_codes, b * kMaxSeq * kMaxSeq * 2U);
        mal(buf.trans_off, b);
        mal(buf.trans_cnt, b);
        mal(buf.trans_batch, mt);
        mal(buf.trans_cat, mt * kTransCatW);
        mal(buf.trans_scalar, mt * 6U);
        mal(buf.trans_code, mt * kFixed);
        mal(buf.discard_exact, mt * 8U);
        mal(buf.act_off, b);
        mal(buf.act_cnt, b);
        mal(buf.action_col, ma * 6U);
        mal(buf.action_exact, ma * 10U);
        mal(buf.prior, ma);
        mal(buf.act_mahcu_id, ma);
        mal(buf.act_scores, ma);
        mal(buf.chosen_idx, b);
        mal(buf.is_trivial, b);
        mal(buf.trivial_mahcu_act, b);
    } catch (...) {
        free_epsilon_batch_buf(buf);
        throw;
    }
}

void free_epsilon_batch_buf(EpsilonBatchDeviceBuf& buf) {
    auto fr = [](auto*& p) {
        if (p != nullptr) {
            (void)cudaFree(p);
            p = nullptr;
        }
    };
    fr(buf.active_lanes);
    fr(buf.active_count);
    fr(buf.meta_counters);
    buf.max_ev_len = nullptr;
    buf.total_trans = nullptr;
    buf.total_act = nullptr;
    fr(buf.round_cat);
    fr(buf.round_scalar);
    fr(buf.seat_cat);
    fr(buf.seat_scalar);
    fr(buf.tile_cat);
    fr(buf.event_cat);
    fr(buf.event_scalar);
    fr(buf.event_count);
    fr(buf.relation_attr);
    fr(buf.rel_codes);
    fr(buf.trans_off);
    fr(buf.trans_cnt);
    fr(buf.trans_batch);
    fr(buf.trans_cat);
    fr(buf.trans_scalar);
    fr(buf.trans_code);
    fr(buf.discard_exact);
    fr(buf.act_off);
    fr(buf.act_cnt);
    fr(buf.action_col);
    fr(buf.action_exact);
    fr(buf.prior);
    fr(buf.act_mahcu_id);
    fr(buf.act_scores);
    fr(buf.chosen_idx);
    fr(buf.is_trivial);
    fr(buf.trivial_mahcu_act);
}

}  // namespace hydra3::ext::epsilon_detail
