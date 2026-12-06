#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define HYDRA3_SLOT_HD __host__ __device__
#else
#define HYDRA3_SLOT_HD
#endif

namespace hydra3 {

// Convert a strongly-typed slot enum into a flat buffer index without implicit conversions.
template <typename E>
HYDRA3_SLOT_HD constexpr std::size_t slot_idx(E e) noexcept {
    return static_cast<std::size_t>(e);
}

template <typename E>
HYDRA3_SLOT_HD constexpr int slot_i(E e) noexcept {
    return static_cast<int>(e);
}

// Delayed FP8 scale slot layout shared across model params, encoder fwd/bwd, and diagnostics:
//   [0 .. 4*L - 1]         E4M3 per-layer forward activations (4 slots/layer)
//   [4*L]                  E4M3 scorer tile input activations
//   [4*L + 1 .. 4*L + 4]   E4M3 reserved post-tile slots (4 slots)
//   [4*L + 5 .. 5*L + 4]   E4M3 QKV projection outputs (L slots)
//   [5*L + 5 .. 9*L + 4]   E5M2 per-layer backward gradients (4 slots/layer)
//   [9*L + 5]              E5M2 scorer tile gradient slot
enum class Fp8FwdSlot : std::uint8_t {
    LnAttn = 0,
    AttnOut = 1,
    LnFf = 2,
    FfAct = 3,
    PerLayer = 4
};

enum class Fp8BwdSlot : std::uint8_t {
    DResFf = 0,
    DFf0 = 1,
    DResAttn = 2,
    DQkv = 3,
    PerLayer = 4
};

HYDRA3_SLOT_HD constexpr int fp8_fwd_layer_base(int layer) noexcept {
    return layer * slot_i(Fp8FwdSlot::PerLayer);
}

HYDRA3_SLOT_HD constexpr int fp8_fwd_slot(int layer, Fp8FwdSlot s) noexcept {
    return fp8_fwd_layer_base(layer) + slot_i(s);
}

HYDRA3_SLOT_HD constexpr int fp8_tile_slot(int depth) noexcept {
    return depth * slot_i(Fp8FwdSlot::PerLayer);
}

inline constexpr int kFp8ReservedPostTileSlots = 4;

HYDRA3_SLOT_HD constexpr int fp8_qkv_base(int depth) noexcept {
    return fp8_tile_slot(depth) + 1 + kFp8ReservedPostTileSlots;
}

HYDRA3_SLOT_HD constexpr int fp8_qkv_slot(int depth, int layer) noexcept {
    return fp8_qkv_base(depth) + layer;
}

HYDRA3_SLOT_HD constexpr int fp8_e4m3_slots(int depth) noexcept {
    return fp8_qkv_base(depth) + depth;
}

HYDRA3_SLOT_HD constexpr int fp8_bwd_base(int depth) noexcept {
    return fp8_e4m3_slots(depth);
}

HYDRA3_SLOT_HD constexpr int fp8_bwd_layer_base(int depth, int layer) noexcept {
    return fp8_bwd_base(depth) + layer * slot_i(Fp8BwdSlot::PerLayer);
}

HYDRA3_SLOT_HD constexpr int fp8_bwd_slot(int depth, int layer, Fp8BwdSlot s) noexcept {
    return fp8_bwd_layer_base(depth, layer) + slot_i(s);
}

HYDRA3_SLOT_HD constexpr int fp8_dtile_slot(int depth) noexcept {
    return fp8_bwd_base(depth) + depth * slot_i(Fp8BwdSlot::PerLayer);
}

HYDRA3_SLOT_HD constexpr int fp8_total_train_slots(int depth) noexcept {
    return fp8_dtile_slot(depth) + 1;
}

// Per-minibatch loss and PPO accumulator indices (d_metrics6).
// RatioMin stores the order-reversing uint32 encoding (kRatioMinEncBias - __float_as_uint(r))
// so zero-initialized buffers support lock-free atomicMax across blocks and minibatches.
inline constexpr std::uint32_t kRatioMinEncBias = 0x7F800000U;

enum class LossMetricSlot : std::uint8_t {
    TotalLoss = 0,
    PolicyLoss = 1,
    Entropy = 2,
    ValueLoss = 3,
    ApproxKl = 4,
    ClipFrac = 5,
    ClipHiFrac = 6,
    ClipLoFrac = 7,
    RatioMax = 8,
    RatioMin = 9,
    Count = 10
};

// Exact full-distribution anchor KL reduction slots (d_exact_kl_sum / exact_kl_stats4).
enum class ExactKlStatSlot : std::uint8_t {
    Sum = 0,
    Gt01 = 1,
    Gt05 = 2,
    Max = 3,
    Count = 4
};

// Paired GPU evaluation combat counters per side (d_cand_stats / d_ref_stats).
enum class EvalSideStatSlot : std::uint8_t {
    DecNonForced = 0,
    Tedashi = 1,
    Tsumogiri = 2,
    RiichiTake = 3,
    CallTake = 4,
    Ron = 5,
    Tsumo = 6,
    Pass = 7,
    CallOpp = 8,
    RiichiOpp = 9,
    Houjuu = 10,
    Count = 11
};

// BC evaluation rich metrics buffer slots (d_metrics29 / sm_m).
enum class BcRichMetricSlot : std::uint8_t {
    AllCe = 0,
    AllTop1 = 1,
    AllTop3 = 2,
    AllEntropy = 3,
    AllCount = 4,
    DiscardCe = 5,
    DiscardTop1 = 6,
    DiscardTop3 = 7,
    DiscardCount = 8,
    CallCe = 9,
    CallTop1 = 10,
    CallTp = 11,
    CallFp = 12,
    CallFn = 13,
    CallCount = 14,
    RiichiCe = 15,
    RiichiTop1 = 16,
    RiichiTp = 17,
    RiichiFp = 18,
    RiichiFn = 19,
    RiichiCount = 20,
    ValLoss = 21,
    ValBrier = 22,
    ValTop1 = 23,
    ValP1 = 24,
    ValP2 = 25,
    ValP3 = 26,
    ValP4 = 27,
    ValCount = 28,
    LogitMaxProb = 29,
    LogitStd = 30,
    LogitRange = 31,
    Count = 32
};

// Optimizer step-finite gradient norm telemetry accumulators (d_epoch_grad_stats).
enum class EpochGradStatSlot : std::uint8_t {
    Sum = 0,
    Max = 1,
    Clipped = 2,
    Count = 3,
    EncSum = 4,
    ActorSum = 5,
    CriticSum = 6,
    Total = 7
};

static_assert(fp8_e4m3_slots(8) == 45);
static_assert(fp8_qkv_base(8) == 37);
static_assert(fp8_bwd_base(8) == 45);
static_assert(fp8_dtile_slot(8) == 77);
static_assert(fp8_total_train_slots(8) == 78);
static_assert(slot_idx(LossMetricSlot::Count) == 10U);
static_assert(slot_idx(ExactKlStatSlot::Count) == 4U);
static_assert(slot_idx(EvalSideStatSlot::Count) == 11U);
static_assert(slot_idx(BcRichMetricSlot::Count) == 32U);
static_assert(slot_idx(EpochGradStatSlot::Total) == 7U);

}  // namespace hydra3

#undef HYDRA3_SLOT_HD
