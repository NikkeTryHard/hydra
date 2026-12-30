#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "v72_eval_detail.cuh"

namespace hydra3::v72 {

struct EvalBuffers {
    std::uint16_t* tok71_bf16 = nullptr;
    float* tok71_f32 = nullptr;
    std::uint16_t* tok72_pub_bf16 = nullptr;
    std::uint16_t* tok72_compact_bf16 = nullptr;
    std::uint16_t* tok_ext_bf16 = nullptr;
    std::uint16_t* tok_ext_compact_bf16 = nullptr;
    std::int8_t* desc_dense = nullptr;
    std::uint16_t* cand_feat_dense = nullptr;
    std::int8_t* cand_desc_compact = nullptr;
    std::uint16_t* cand_feat_compact = nullptr;
    uint4* cand_slot_masks = nullptr;
    U32* cand_offsets = nullptr;
    std::uint8_t* cand_lc = nullptr;
    std::int8_t* opp_desc_compact = nullptr;
    std::uint16_t* opp_cand_feat_compact = nullptr;
    uint4* opp_slot_masks = nullptr;
    U32* opp_offsets = nullptr;
    std::uint8_t* opp_lc = nullptr;
    std::uint8_t* lc = nullptr;  // full-indexed [B] for Rung 1..4 search
    U32* events_u32 = nullptr;
    U32* events_compact_u32 = nullptr;
    std::int32_t* event_lens = nullptr;
    std::int32_t* event_lens_compact = nullptr;
    float* cand_logits = nullptr;
    float* opp_logits = nullptr;
    std::int32_t* act_compact = nullptr;
    std::int32_t* cand_act = nullptr;
    std::int32_t* opp_act = nullptr;
    std::int32_t* merged_act = nullptr;
    mahcu::LaneRolloutMeta* meta = nullptr;
    mahcu::AivatLaneState* aivat_states = nullptr;
    std::uint8_t* latched_done = nullptr;
    std::uint8_t* final_rank = nullptr;
    std::int32_t* final_score = nullptr;
    // Consolidated 7 counters: [0]=done, [1]=max_ev, [2]=cand_act_n, [3]=opp_act_n, [4]=cand_tc,
    // [5]=opp_tc, [6]=pending_done_cnt (persists across ticks until continuous refill drains it!)
    U32* d_counters = nullptr;
    std::uint8_t* cand_lane_mask = nullptr;
    std::uint8_t* opp_lane_mask = nullptr;
    int* cand_active_lanes = nullptr;
    int* opp_active_lanes = nullptr;
    U64* lane_seeds = nullptr;
    U64* lane_rng_keys = nullptr;
    std::uint8_t* lane_swap = nullptr;
    U64* slot_rng_keys_compact = nullptr;
    U32* slot_rng_steps_compact = nullptr;
    uint2* pre_flags = nullptr;
    std::uint16_t* lane_hanchan_flags = nullptr;
    unsigned long long* d_combat = nullptr;
    EvalCompletedRecord* done_records = nullptr;
    int* refill_lanes = nullptr;
    U64* refill_seeds = nullptr;
    U64* refill_rng_keys = nullptr;
    std::uint8_t* refill_swap = nullptr;
    U32* h_u32_pinned = nullptr;
    EvalCompletedRecord* h_done_records = nullptr;
    int* h_refill_lanes = nullptr;
    U64* h_refill_seeds = nullptr;
    U64* h_refill_rng_keys = nullptr;
    std::uint8_t* h_refill_swap = nullptr;
    U32 cap_cands = 0U;
    int compact_cap = 0;
    int max_events = kV72MaxEvents;

    EvalBuffers() = default;
    EvalBuffers(const EvalBuffers&) = delete;
    EvalBuffers& operator=(const EvalBuffers&) = delete;

    void allocate(
        int B,
        int compact_b_cap,
        int cap_cands_in,
        bool need_v71,
        bool need_v72,
        bool cand_is_hydra,
        bool opp_is_hydra,
        bool need_aivat,
        bool cand_is_v73 = false,
        bool opp_is_v73 = false,
        int max_ev_in = kV72MaxEvents
    ) {
        const Sz b = static_cast<Sz>(B);
        compact_cap = std::max(B, compact_b_cap);
        const Sz cb = static_cast<Sz>(compact_cap);
        const bool need_hydra_obs = need_v71 || need_v72;
        const bool need_v73 = cand_is_v73 || opp_is_v73;
        max_events = (max_ev_in > 0) ? max_ev_in : kV72MaxEvents;
        cap_cands = static_cast<U32>(cap_cands_in);
        auto mal = [](auto*& p, Sz n) {
            ck(cudaMalloc(&p, n * sizeof(*p)), "eval malloc");
            ck(cudaMemset(p, 0, n * sizeof(*p)), "eval memset");
        };
        if (need_hydra_obs) {
            mal(tok71_bf16, b * 39U * 64U);
            mal(desc_dense, b * static_cast<Sz>(kMaxActV71) * 16U);
            mal(lc, b);
            mal(act_compact, cb);
            mal(slot_rng_keys_compact, cb);
            mal(slot_rng_steps_compact, cb);
        }
        if (cand_is_hydra) {
            mal(cand_desc_compact, static_cast<Sz>(cap_cands) * 16U);
            if (cand_is_v73) {
                mal(cand_feat_compact,
                    static_cast<Sz>(cap_cands) * static_cast<Sz>(kV73CandFeatCols));
            }
            mal(cand_slot_masks, b);
            mal(cand_offsets, cb);
            mal(cand_lc, cb);
        }
        if (opp_is_hydra) {
            mal(opp_desc_compact, static_cast<Sz>(cap_cands) * 16U);
            if (opp_is_v73) {
                mal(opp_cand_feat_compact,
                    static_cast<Sz>(cap_cands) * static_cast<Sz>(kV73CandFeatCols));
            }
            mal(opp_slot_masks, b);
            mal(opp_offsets, cb);
            mal(opp_lc, cb);
        }
        if (need_v71) {
            mal(tok71_f32, b * 39U * 64U);
            mal(cand_logits, static_cast<Sz>(cap_cands));
            mal(opp_logits, static_cast<Sz>(cap_cands));
        }
        if (need_v72) {
            mal(tok72_pub_bf16, b * static_cast<Sz>(kV72PublicWireFloats));
            mal(tok72_compact_bf16, cb * static_cast<Sz>(kV72PublicWireFloats));
            mal(events_u32, b * static_cast<Sz>(max_events));
            mal(events_compact_u32, cb * static_cast<Sz>(max_events));
            mal(event_lens, b);
            mal(event_lens_compact, cb);
        }
        if (need_v73) {
            mal(tok_ext_bf16, b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols));
            mal(tok_ext_compact_bf16, cb * static_cast<Sz>(kV72SeqLen * kV73TokExtCols));
            mal(cand_feat_dense,
                b * static_cast<Sz>(kMaxActV71) * static_cast<Sz>(kV73CandFeatCols));
        }
        if (need_aivat) {
            mal(aivat_states, b);
        }
        mal(cand_act, b);
        mal(opp_act, b);
        mal(merged_act, b);
        mal(meta, b);
        mal(latched_done, b);
        mal(final_rank, b);
        mal(final_score, b);
        mal(d_counters, 7U);
        mal(cand_lane_mask, b);
        mal(opp_lane_mask, b);
        mal(cand_active_lanes, b);
        mal(opp_active_lanes, b);
        mal(lane_seeds, b);
        mal(lane_rng_keys, b);
        mal(lane_swap, b);
        mal(pre_flags, b);
        mal(lane_hanchan_flags, b);
        mal(d_combat, static_cast<Sz>(2 * kEvalCombatSlots));
        mal(done_records, b);
        mal(refill_lanes, b);
        mal(refill_seeds, b);
        mal(refill_rng_keys, b);
        mal(refill_swap, b);
        ck(cudaMallocHost(&h_u32_pinned, 7U * sizeof(U32)), "eval host u32");
        ck(cudaMallocHost(&h_done_records, b * sizeof(EvalCompletedRecord)), "eval host done recs");
        ck(cudaMallocHost(&h_refill_lanes, b * sizeof(int)), "eval host refill lanes");
        ck(cudaMallocHost(&h_refill_seeds, b * sizeof(U64)), "eval host refill seeds");
        ck(cudaMallocHost(&h_refill_rng_keys, b * sizeof(U64)), "eval host refill rng keys");
        ck(cudaMallocHost(&h_refill_swap, b * sizeof(std::uint8_t)), "eval host refill swap");
    }

    ~EvalBuffers() {
        auto fr = [](auto*& p) {
            if (p != nullptr) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        fr(tok71_bf16);
        fr(tok71_f32);
        fr(tok72_pub_bf16);
        fr(tok72_compact_bf16);
        fr(tok_ext_bf16);
        fr(tok_ext_compact_bf16);
        fr(desc_dense);
        fr(cand_feat_dense);
        fr(cand_desc_compact);
        fr(cand_feat_compact);
        fr(cand_slot_masks);
        fr(cand_offsets);
        fr(cand_lc);
        fr(opp_desc_compact);
        fr(opp_cand_feat_compact);
        fr(opp_slot_masks);
        fr(opp_offsets);
        fr(opp_lc);
        fr(lc);
        fr(events_u32);
        fr(events_compact_u32);
        fr(event_lens);
        fr(event_lens_compact);
        fr(cand_logits);
        fr(opp_logits);
        fr(act_compact);
        fr(cand_act);
        fr(opp_act);
        fr(merged_act);
        fr(meta);
        fr(aivat_states);
        fr(latched_done);
        fr(final_rank);
        fr(final_score);
        fr(d_counters);
        fr(cand_lane_mask);
        fr(opp_lane_mask);
        fr(cand_active_lanes);
        fr(opp_active_lanes);
        fr(lane_seeds);
        fr(lane_rng_keys);
        fr(lane_swap);
        fr(slot_rng_keys_compact);
        fr(slot_rng_steps_compact);
        fr(pre_flags);
        fr(lane_hanchan_flags);
        fr(d_combat);
        fr(done_records);
        fr(refill_lanes);
        fr(refill_seeds);
        fr(refill_rng_keys);
        fr(refill_swap);
        auto fr_host = [](auto*& p) {
            if (p != nullptr) {
                (void)cudaFreeHost(p);
                p = nullptr;
            }
        };
        fr_host(h_u32_pinned);
        fr_host(h_done_records);
        fr_host(h_refill_lanes);
        fr_host(h_refill_seeds);
        fr_host(h_refill_rng_keys);
        fr_host(h_refill_swap);
    }
};

struct EvalStreams {
    cudaStream_t stream = nullptr;
    cudaStream_t stream_opp = nullptr;
    cudaEvent_t ev_infer_start = nullptr;
    cudaEvent_t ev_opp_done = nullptr;

    EvalStreams() = default;
    EvalStreams(const EvalStreams&) = delete;
    EvalStreams& operator=(const EvalStreams&) = delete;

    ~EvalStreams() {
        if (stream_opp != nullptr) {
            (void)cudaStreamSynchronize(stream_opp);
        }
        if (stream != nullptr) {
            (void)cudaStreamSynchronize(stream);
        }
        if (ev_infer_start != nullptr) {
            (void)cudaEventDestroy(ev_infer_start);
        }
        if (ev_opp_done != nullptr) {
            (void)cudaEventDestroy(ev_opp_done);
        }
        if (stream_opp != nullptr) {
            (void)cudaStreamDestroy(stream_opp);
        }
        if (stream != nullptr) {
            (void)cudaStreamDestroy(stream);
        }
    }
};

}  // namespace hydra3::v72
