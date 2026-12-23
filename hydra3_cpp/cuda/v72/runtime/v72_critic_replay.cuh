// On-GPU FIFO Replay Ring Buffer for Asymmetric PrivQCritic Training
// (Miai C / Fan & Farina arXiv:2605.19235 style decorrelated multi-wave critic updates).
// Shared cleanly by both single-GPU (`v72_rl_trainer.cu`) and multi-GPU (`v72_ddp.cu`).
#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/v72_config.hpp"

namespace hydra3::v72::detail {

struct V72CriticReplayRing {
    using U32 = std::uint32_t;
    using Sz = std::size_t;

    int cap_waves = 0;
    int T = 0;
    int B = 0;
    int cap_ticks = 0;
    U32 cap_cands = 0U;
    bool has_eg = false;
    int wire_version = 6;
    int max_events = kV72MaxEvents;
    int write_wave = 0;
    int filled_waves = 0;

    std::uint16_t* tok_priv = nullptr;  // [cap_ticks, B, 39, 144]
    std::uint16_t* tok_ext = nullptr;  // [cap_ticks, B, 39, 16] (if wire_version >= 7)
    U32* events_u32 = nullptr;  // [cap_ticks, B, max_events] (if has_eg)
    std::int32_t* event_lens = nullptr;  // [cap_ticks, B] (if has_eg)
    std::int8_t* desc_compact = nullptr;  // [cap_ticks, cap_cands, 16]
    std::uint16_t* cand_feat = nullptr;  // [cap_ticks, cap_cands, 16] (if wire_version >= 7)
    U32* offsets = nullptr;  // [cap_ticks, B]
    std::uint8_t* lc = nullptr;  // [cap_ticks, B]
    std::uint8_t* chosen_idx = nullptr;  // [cap_ticks, B]
    float* ret = nullptr;  // [cap_ticks, B]
    float* rank4_soft_tgt = nullptr;  // [cap_ticks, B, 16]
    float* hlgauss_tgt = nullptr;  // [cap_ticks, B]
    float* hlgauss_mask = nullptr;  // [cap_ticks, B]

    std::vector<int> tc_slot;
    std::vector<int> ev_slot;

    static void ck_rr(cudaError_t err, const char* msg) {
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
        }
    }

    void allocate(
        int waves,
        int horizon,
        int games,
        U32 cands,
        bool enable_eg,
        int wire_ver = 6,
        int max_ev = 0
    ) {
        release();
        if (waves <= 0 || horizon <= 0 || games <= 0) {
            return;
        }
        cap_waves = waves;
        T = horizon;
        B = games;
        cap_ticks = waves * horizon;
        cap_cands = cands;
        has_eg = enable_eg;
        wire_version = (wire_ver >= 7) ? wire_ver : 6;
        max_events = (max_ev > 0) ? max_ev : ((wire_version >= 7) ? kV73MaxEvents : kV72MaxEvents);
        write_wave = 0;
        filled_waves = 0;
        tc_slot.assign(static_cast<Sz>(cap_ticks), 0);
        ev_slot.assign(static_cast<Sz>(cap_ticks), 0);

        const Sz ct = static_cast<Sz>(cap_ticks);
        const Sz b = static_cast<Sz>(B);
        const Sz cc = static_cast<Sz>(cap_cands);
        const Sz ev_s = static_cast<Sz>(max_events);
        auto mal = [](auto*& p, Sz n, const char* tag) {
            ck_rr(cudaMalloc(&p, n * sizeof(*p)), tag);
        };
        mal(tok_priv, ct * b * static_cast<Sz>(kV72PrivWireFloats), "rr tok_priv");
        if (wire_version >= 7) {
            mal(tok_ext, ct * b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols), "rr tok_ext");
        }
        if (has_eg) {
            mal(events_u32, ct * b * ev_s, "rr ev_u32");
            mal(event_lens, ct * b, "rr ev_lens");
        }
        mal(desc_compact, ct * cc * 16U, "rr desc");
        if (wire_version >= 7) {
            mal(cand_feat, ct * cc * static_cast<Sz>(kV73CandFeatCols), "rr cand_feat");
        }
        mal(offsets, ct * b, "rr offs");
        mal(lc, ct * b, "rr lc");
        mal(chosen_idx, ct * b, "rr ch");
        mal(ret, ct * b, "rr ret");
        mal(rank4_soft_tgt, ct * b * 16U, "rr rk4");
        mal(hlgauss_tgt, ct * b, "rr hlg");
        mal(hlgauss_mask, ct * b, "rr hlgm");
    }

    void release() noexcept {
        auto fr = [](auto*& p) {
            if (p != nullptr) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        fr(tok_priv);
        fr(tok_ext);
        fr(events_u32);
        fr(event_lens);
        fr(desc_compact);
        fr(cand_feat);
        fr(offsets);
        fr(lc);
        fr(chosen_idx);
        fr(ret);
        fr(rank4_soft_tgt);
        fr(hlgauss_tgt);
        fr(hlgauss_mask);
        cap_waves = 0;
        cap_ticks = 0;
        wire_version = 6;
        max_events = kV72MaxEvents;
        write_wave = 0;
        filled_waves = 0;
    }

    ~V72CriticReplayRing() {
        release();
    }

    V72CriticReplayRing() = default;
    V72CriticReplayRing(const V72CriticReplayRing&) = delete;
    V72CriticReplayRing& operator=(const V72CriticReplayRing&) = delete;

    struct PushSrcViews {
        const std::uint16_t* tok_priv = nullptr;
        const U32* events_u32 = nullptr;
        const std::int32_t* event_lens = nullptr;
        const std::int8_t* desc_compact = nullptr;
        const U32* offsets = nullptr;
        const std::uint8_t* lc = nullptr;
        const std::uint8_t* chosen_idx = nullptr;
        const float* ret = nullptr;
        const float* rank4_soft_tgt = nullptr;
        const float* hlgauss_tgt = nullptr;
        const float* hlgauss_mask = nullptr;
        const std::uint16_t* tok_ext = nullptr;
        const std::uint16_t* cand_feat = nullptr;
    };

    void push_wave(
        const PushSrcViews& src,
        const std::vector<int>& tc_per_t,
        const std::vector<int>& ev_per_t,
        cudaStream_t stream
    ) {
        if (cap_waves <= 0) {
            return;
        }
        const int w_slot = write_wave % cap_waves;
        const Sz base = static_cast<Sz>(w_slot) * static_cast<Sz>(T);
        const Sz t = static_cast<Sz>(T);
        const Sz b = static_cast<Sz>(B);
        const Sz cc = static_cast<Sz>(cap_cands);

        auto cpy = [&](auto* dst_base, const auto* src_ptr, Sz stride_elems, const char* tag) {
            ck_rr(
                cudaMemcpyAsync(
                    dst_base + base * stride_elems,
                    src_ptr,
                    t * stride_elems * sizeof(*dst_base),
                    cudaMemcpyDeviceToDevice,
                    stream
                ),
                tag
            );
        };
        cpy(tok_priv, src.tok_priv, b * static_cast<Sz>(kV72PrivWireFloats), "rr cpy tok_priv");
        if (tok_ext != nullptr && src.tok_ext != nullptr) {
            cpy(tok_ext,
                src.tok_ext,
                b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols),
                "rr cpy te");
        }
        if (has_eg && src.events_u32 != nullptr && src.event_lens != nullptr) {
            cpy(events_u32, src.events_u32, b * static_cast<Sz>(max_events), "rr cpy ev");
            cpy(event_lens, src.event_lens, b, "rr cpy evl");
        }
        cpy(desc_compact, src.desc_compact, cc * 16U, "rr cpy desc");
        if (cand_feat != nullptr && src.cand_feat != nullptr) {
            cpy(cand_feat, src.cand_feat, cc * static_cast<Sz>(kV73CandFeatCols), "rr cpy cf");
        }
        cpy(offsets, src.offsets, b, "rr cpy offs");
        cpy(lc, src.lc, b, "rr cpy lc");
        cpy(chosen_idx, src.chosen_idx, b, "rr cpy ch");
        cpy(ret, src.ret, b, "rr cpy ret");
        cpy(rank4_soft_tgt, src.rank4_soft_tgt, b * 16U, "rr cpy rk4");
        cpy(hlgauss_tgt, src.hlgauss_tgt, b, "rr cpy hlg");
        cpy(hlgauss_mask, src.hlgauss_mask, b, "rr cpy hlgm");

        for (int i = 0; i < T; ++i) {
            tc_slot[base + static_cast<Sz>(i)] = tc_per_t[static_cast<Sz>(i)];
            ev_slot[base + static_cast<Sz>(i)] = ev_per_t[static_cast<Sz>(i)];
        }
        ++write_wave;
        filled_waves = std::min(cap_waves, filled_waves + 1);
    }

    bool is_v73() const noexcept {
        return wire_version >= 7;
    }

    int filled_ticks() const noexcept {
        return filled_waves * T;
    }

    static void shuffle_ticks(std::vector<int>& perm, std::uint64_t& rng) noexcept {
        const std::size_t n = perm.size();
        for (std::size_t i = n; i > 1U; --i) {
            rng += static_cast<std::uint64_t>(0x9E3779B97F4A7C15ULL);
            std::uint64_t z = rng;
            z = (z ^ (z >> 30U)) * static_cast<std::uint64_t>(0xBF58476D1CE4E5B9ULL);
            z = (z ^ (z >> 27U)) * static_cast<std::uint64_t>(0x94D049BB133111EBULL);
            z ^= (z >> 31U);
            const std::size_t j = static_cast<std::size_t>(z % static_cast<std::uint64_t>(i));
            std::swap(perm[i - 1U], perm[j]);
        }
    }
};

}  // namespace hydra3::v72::detail
