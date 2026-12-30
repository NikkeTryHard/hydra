#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "v72_distill_trainer_detail.cuh"

namespace hydra3::v72 {

struct DistillBuffers {
    std::uint16_t* tok71_bf16 = nullptr;
    float* tok71_f32 = nullptr;
    std::uint16_t* tok72_pub_bf16 = nullptr;
    std::uint16_t* tok72_priv_bf16 = nullptr;
    std::int8_t* desc_dense = nullptr;
    std::int8_t* desc_compact = nullptr;
    U32* offsets = nullptr;
    std::uint8_t* lc = nullptr;
    U32* d_total_cands = nullptr;
    U32* events_u32 = nullptr;
    std::int32_t* event_lens = nullptr;
    float* b1_counts = nullptr;
    float* b1_rows = nullptr;
    float* b1_cols = nullptr;
    U64* b2_wait_u64 = nullptr;
    U64* b2_danger_u64 = nullptr;
    float* b2_wait = nullptr;
    float* b2_danger = nullptr;
    float* teacher_logits = nullptr;
    float* teacher_val4c = nullptr;
    float* teacher_valhl = nullptr;
    float* rank4_soft_tgt = nullptr;
    float* hlgauss_tgt = nullptr;
    std::int32_t* actions = nullptr;
    float* loss_slots7 = nullptr;
    U32* h_tc_pinned = nullptr;
    float* h_loss_pinned = nullptr;
    float* h_gnorm_pinned = nullptr;
    U32* h_nf_pinned = nullptr;
    U32 cap_cands = 0U;

    DistillBuffers() = default;
    DistillBuffers(const DistillBuffers&) = delete;
    DistillBuffers& operator=(const DistillBuffers&) = delete;

    void allocate(int B, bool want_priv) {
        const Sz b = static_cast<Sz>(B);
        cap_cands = static_cast<U32>(B) * 64U;
        auto mal = [](auto*& p, Sz n) {
            ck(cudaMalloc(&p, n * sizeof(*p)), "distill malloc");
            ck(cudaMemset(p, 0, n * sizeof(*p)), "distill memset");
        };
        ck(cudaMallocHost(&h_tc_pinned, 2U * sizeof(U32)), "distill host tc2");
        ck(cudaMallocHost(&h_loss_pinned, 7U * sizeof(float)), "distill host loss");
        ck(cudaMallocHost(&h_gnorm_pinned, 4U * sizeof(float)), "distill host gnorm");
        ck(cudaMallocHost(&h_nf_pinned, sizeof(U32)), "distill host nf");
        mal(tok71_bf16, b * 39U * 64U);
        mal(tok71_f32, b * 39U * 64U);
        mal(tok72_pub_bf16, b * static_cast<Sz>(kV72PublicWireFloats));
        if (want_priv) {
            mal(tok72_priv_bf16, b * static_cast<Sz>(kV72PrivWireFloats));
        }
        mal(desc_dense, b * static_cast<Sz>(kMaxActV71) * 16U);
        mal(desc_compact, static_cast<Sz>(cap_cands) * 16U);
        mal(offsets, b);
        mal(lc, b);
        mal(d_total_cands, 2U);
        mal(events_u32, b * 72U);
        mal(event_lens, b);
        mal(b1_counts, b * 148U);
        mal(b1_rows, b * 4U);
        mal(b1_cols, b * 37U);
        mal(b2_wait_u64, b * 3U);
        mal(b2_danger_u64, b * 3U);
        mal(b2_wait, b * 102U);
        mal(b2_danger, b * 102U);
        mal(teacher_logits, static_cast<Sz>(cap_cands));
        mal(teacher_val4c, b * 4U);
        mal(teacher_valhl, b * 21U);
        mal(rank4_soft_tgt, b * 16U);
        mal(hlgauss_tgt, b);
        mal(actions, b);
        mal(loss_slots7, 7U);
    }

    ~DistillBuffers() {
        auto fr = [](auto*& p) {
            if (p != nullptr)
                (void)cudaFree(p);
            p = nullptr;
        };
        fr(tok71_bf16);
        fr(tok71_f32);
        fr(tok72_pub_bf16);
        fr(tok72_priv_bf16);
        fr(desc_dense);
        fr(desc_compact);
        fr(offsets);
        fr(lc);
        fr(d_total_cands);
        fr(events_u32);
        fr(event_lens);
        fr(b1_counts);
        fr(b1_rows);
        fr(b1_cols);
        fr(b2_wait_u64);
        fr(b2_danger_u64);
        fr(b2_wait);
        fr(b2_danger);
        fr(teacher_logits);
        fr(teacher_val4c);
        fr(teacher_valhl);
        fr(rank4_soft_tgt);
        fr(hlgauss_tgt);
        fr(actions);
        fr(loss_slots7);
        if (h_tc_pinned != nullptr) {
            (void)cudaFreeHost(h_tc_pinned);
            h_tc_pinned = nullptr;
        }
        if (h_loss_pinned != nullptr) {
            (void)cudaFreeHost(h_loss_pinned);
            h_loss_pinned = nullptr;
        }
        if (h_gnorm_pinned != nullptr) {
            (void)cudaFreeHost(h_gnorm_pinned);
            h_gnorm_pinned = nullptr;
        }
        if (h_nf_pinned != nullptr) {
            (void)cudaFreeHost(h_nf_pinned);
            h_nf_pinned = nullptr;
        }
    }
};

}  // namespace hydra3::v72
