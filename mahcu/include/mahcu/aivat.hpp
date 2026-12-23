// Baked-in zero-bias GPU Tier-0++ AIVAT (Factorization A, unified unseen pool U)
// for mahcu::CudaBatch evaluations (Hydra vs Hydra / Mortal 0308 / Epsilon-Prism).
// Exact MahJax yaku+fu winning-tile scoring, continuous non-riichi Ron risk,
// value/dora/wall-weighted shanten improvement, and exact S_4 deal centering (STACK: 0).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace mahcu {

inline constexpr int kAivatChannels = 20;

// Exact zero-mean control-variate channel indices (sign convention: E[V] - V(obs)).
enum AivatChannel : int {
    kAivatUra7d = 0,
    kAivatUraMr = 1,
    kAivatUraPl = 2,
    kAivatOwnTsumo7d = 3,
    kAivatOppTsumo7d = 4,
    kAivatOwnTsumoMr = 5,
    kAivatOppTsumoMr = 6,
    kAivatOwnImp1 = 7,
    kAivatOwnImp2 = 8,
    kAivatOwnImp3 = 9,
    kAivatOppImp1 = 10,
    kAivatOppImp2 = 11,
    kAivatOwnForcedDi = 12,
    kAivatOppForcedToSelf = 13,
    kAivatOppForcedToOther = 14,
    kAivatOwnDrawnDanger = 15,
    kAivatOppDrawnChance = 16,
    kAivatKanDora = 17,
    kAivatDealShanten = 18,
    kAivatDealDora = 19,
};

struct alignas(16) AivatLaneState {
    float accum[kAivatChannels];
    std::uint32_t last_deal_key;
    std::uint32_t last_draw_key;
    std::uint32_t last_ura_deal_key;
    std::uint8_t last_n_kan_doras;
    std::uint8_t hero_seat;
    std::uint8_t pad0;
    std::uint8_t pad1;
};

class CudaBatch;
struct EngineConfig;
struct State;

// Fused 4-seat post-step AIVAT observation descriptor (seat-major states_4b[s * stride + game]).
// Computes shared actor/draw/shanten/kan-dora expectations once per game and updates all 4 seats
// bit-identically to calling CudaBatch::aivat_observe_post_step_async 4 times.
struct AivatPostStep4SeatDesc {
    AivatLaneState* states_4b = nullptr;  // [4, stride] seat-major
    int stride = 0;  // 0 => batch.games()
};

// Static conditioning scales bringing 7d (~120x larger) channels onto O(1) scale
// alongside Arena/MR/Shanten/Dora channels for well-conditioned 20x20 lagged ridge fit.
inline constexpr float kAivatRlChanScale[kAivatChannels] = {
    1.0F / 120.0F,  // 0: kAivatUra7d
    1.0F,  // 1: kAivatUraMr
    1.0F,  // 2: kAivatUraPl
    1.0F / 120.0F,  // 3: kAivatOwnTsumo7d
    1.0F / 120.0F,  // 4: kAivatOppTsumo7d
    1.0F,  // 5: kAivatOwnTsumoMr
    1.0F,  // 6: kAivatOppTsumoMr
    1.0F,  // 7: kAivatOwnImp1
    1.0F,  // 8: kAivatOwnImp2
    1.0F,  // 9: kAivatOwnImp3
    1.0F,  // 10: kAivatOppImp1
    1.0F,  // 11: kAivatOppImp2
    1.0F / 120.0F,  // 12: kAivatOwnForcedDi
    1.0F / 120.0F,  // 13: kAivatOppForcedToSelf
    1.0F / 120.0F,  // 14: kAivatOppForcedToOther
    1.0F / 120.0F,  // 15: kAivatOwnDrawnDanger
    1.0F / 120.0F,  // 16: kAivatOppDrawnChance
    1.0F,  // 17: kAivatKanDora
    1.0F,  // 18: kAivatDealShanten
    1.0F,  // 19: kAivatDealDora
};

// Synchronize 4-seat AivatLaneState[4 * B] keys/hero_seat to freshly reset lanes in `batch`.
// Zeroes accum[0..19], sets hero_seat = s, and syncs last_deal_key/last_draw_key/last_n_kan_doras
// so already-observed opening hands of newly reset hanchans never fire as post-action luck.
void aivat_rl_sync_reset_lanes_async(
    const CudaBatch& batch,
    AivatLaneState* d_states_4b,
    const std::uint8_t* d_mask_b_opt,
    void* cuda_stream = nullptr
);

// Extract per-step 4-seat scaled chance deltas from AivatLaneState[4 * B], optionally accumulate
// dot(w_lag, scaled_delta) into d_cv4_b4_io ([B, 4]), and clear av.accum[0..19] = 0 in place.
struct AivatRlExtractStepDesc {
    AivatLaneState* d_states_4b = nullptr;  // [4, B] seat-major
    const float* d_w_lag20_opt = nullptr;  // optional [20] lagged ridge weights
    float* d_delta_ch_b4x20_out = nullptr;  // optional [B, 4, delta_stride] scaled step deltas
    float* d_cv4_b4_io = nullptr;  // optional [B, 4] additive scalar CV
    const std::uint8_t* d_valid_b_opt = nullptr;  // optional [B] 1 => valid tick
    int games = 0;
    int delta_stride = kAivatChannels;  // 20 (legacy) or 21 (unified VR-2 with imag_deal ch 20)
};

void aivat_rl_extract_step_delta_async(
    const AivatRlExtractStepDesc& desc,
    void* cuda_stream = nullptr
);

// Compact non-terminal kyoku-boundary opening states (valid && kyoku_done && !term_done)
// from src_batch into dst_imag_batch[0..imag_cap-1] for Zero-Bias Imaginary-Deal CV.
struct ImagDealCaptureDesc {
    const std::uint8_t* d_valid_b = nullptr;
    const std::uint8_t* d_kyoku_done_b = nullptr;
    const std::uint8_t* d_term_done_b = nullptr;
    int* d_kd_t_out = nullptr;  // [imag_cap] rollout step index t
    int* d_kd_g_out = nullptr;  // [imag_cap] source lane index g
    std::uint8_t* d_kd_dealer_out = nullptr;  // [imag_cap] opening dealer (cur_player)
    std::uint32_t* d_kd_cnt_io = nullptr;  // [1] atomic counter
    int cur_t = 0;
    int imag_cap = 0;
};

void imag_deal_capture_step_async(
    const CudaBatch& src_batch,
    CudaBatch& dst_imag_batch,
    const ImagDealCaptureDesc& desc,
    void* cuda_stream = nullptr
);

// Reshuffle lanes [0..count-1] of imag_batch with fresh i.i.d. Philox-4x32-10 136-tile opening
// deals while keeping (score[4], order_points[4], round, round_limit, dealer, honba, kyotaku,
// init_wind[4], seat_wind[4], dummy_count) bit-identical to MahCu new-kyoku deal.
// Note: mutates imag_batch's live fast::DeviceBatch directly (read directly by
// encode_packet_v72_dense_async); use imag_deal_download_states to unpack host State snapshots.
struct ImagDealReshuffleDesc {
    int count = 0;
    std::uint64_t rng_seed = 0ULL;
    std::uint64_t rng_step = 0ULL;
    std::uint32_t draw_idx_m = 0U;
    bool enable_ura_dora = true;
    bool enable_special_abortive = true;
    bool antithetic = false;  // VR-3: pair (2j-1, 2j) via shared Philox seed + 68-swap involution
};

void imag_deal_reshuffle_async(
    CudaBatch& imag_batch,
    const ImagDealReshuffleDesc& desc,
    void* cuda_stream = nullptr
);

// Unpack lanes [0..count-1] directly from imag_batch's live fast::DeviceBatch into host `out`,
// bypassing CudaBatch's private fast_dirty cache flag after direct fast-batch mutations.
void imag_deal_download_states(
    const CudaBatch& imag_batch,
    const EngineConfig& config,
    State* out,
    int count,
    void* cuda_stream = nullptr
);

// VR-3 AIVAT-28 (A6a) + H3GRP2 V_grp GPU extensions (100% default-OFF, zero change to 20ch VR-2).
inline constexpr int kAivatV28ExtraChannels = 8;
inline constexpr int kAivatV28Channels = kAivatChannels + kAivatV28ExtraChannels;

// Exact H3GRP2 binary ABI constants matching hydra3_tpu/cpp/h3grp2_mlp.hpp (91,772 bytes).
inline constexpr std::uint8_t kH3Grp2Magic[8] = {'H', '3', 'G', 'R', 'P', '2', 0U, 0U};
inline constexpr std::uint32_t kH3Grp2Header[5] = {1U, 25U, 128U, 128U, 24U};
inline constexpr std::size_t kH3Grp2HeaderBytes = 28U;
inline constexpr std::size_t kH3Grp2PayloadFloats = 22936U;
inline constexpr std::size_t kH3Grp2TotalBytes = kH3Grp2HeaderBytes + kH3Grp2PayloadFloats * 4U;
static_assert(kH3Grp2TotalBytes == 91772U, "H3GRP2 binary ABI must remain 91,772 bytes");

// Coalesced transposed GPU weight layout (23,968 floats = 95,872 bytes, single allocation).
inline constexpr std::size_t kH3Grp2DevW1Off = 0U;  // [25, 128]
inline constexpr std::size_t kH3Grp2DevB1Off = 3200U;  // [128]
inline constexpr std::size_t kH3Grp2DevW2Off = 3328U;  // [128, 128]
inline constexpr std::size_t kH3Grp2DevB2Off = 19712U;  // [128]
inline constexpr std::size_t kH3Grp2DevW3Off = 19840U;  // [128, 32] (24 active + 8 zero pad)
inline constexpr std::size_t kH3Grp2DevB3Off = 23936U;  // [32] (24 active + 8 zero pad)
inline constexpr std::size_t kH3Grp2DevTotalFloats = 23968U;

// Exact zero-mean VR-3 extra-8 channel indices (sign convention: E[V] - V(obs)),
// stored at offsets 0..7 in [B, 8] / [B, 4, 8] buffers or 20..27 in [B, 28] / [B, 4, 28] buffers.
enum AivatV28ExtraChannel : int {
    kAivatV28Red5 = 0,
    kAivatV28SafeDraw = 1,
    kAivatV28SujiSafeDraw = 2,
    kAivatV28DoraKeep = 3,
    kAivatV28UkeireImp = 4,
    kAivatV28WaitWidth = 5,
    kAivatV28DealUkeire = 6,
    kAivatV28VgrpShift = 7,
};

// Device-resident H3GRP2 V_grp MLP weights matching hydra3_tpu/cpp/h3grp2_mlp.hpp exact 91,772B
// binary ABI (e.g. vgrp_h3grp2_v2_21m_s1.bin). Exposes no CUDA types in this header.
struct AivatV28DeviceWeights {
    AivatV28DeviceWeights() = default;
    ~AivatV28DeviceWeights();
    AivatV28DeviceWeights(const AivatV28DeviceWeights&) = delete;
    AivatV28DeviceWeights& operator=(const AivatV28DeviceWeights&) = delete;
    AivatV28DeviceWeights(AivatV28DeviceWeights&& other) noexcept;
    AivatV28DeviceWeights& operator=(AivatV28DeviceWeights&& other) noexcept;

    void load_file(const std::string& path, void* cuda_stream = nullptr);
    void load_bytes(const std::uint8_t* data, std::size_t n_bytes, void* cuda_stream = nullptr);
    void load_flat_weights(const float* weights, std::size_t n_floats, void* cuda_stream = nullptr);
    void reset() noexcept;

    [[nodiscard]] bool is_loaded() const noexcept {
        return d_weights != nullptr;
    }

    [[nodiscard]] const float* device_ptr() const noexcept {
        return d_weights;
    }

    float* d_weights = nullptr;
    std::uint32_t generation = 0U;
};

// Configuration for opt-in VR-3 AIVAT-28 extra-8 accumulation + H3GRP2 V_grp baseline pricing.
// Default-OFF (`enable_v28 = false`): all v28 entry points return immediately with zero GPU work.
struct AivatV28Config {
    bool enable_v28 = false;
    bool use_red_fives = true;
    bool west_round_enabled = true;
    bool agariyame_enabled = true;
    bool tobi_enabled = true;
    int round_limit = 7;
    int target_score = 30000;
    int sudden_death_rounds = 4;
    float u4_per_seat[4][4] = {
        {0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F},
        {0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F},
        {0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F},
        {0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F},
    };
    const AivatV28DeviceWeights* vgrp_weights = nullptr;

    void set_uniform_u4(const float u4[4]) noexcept {
        for (int s = 0; s < 4; ++s) {
            for (int r = 0; r < 4; ++r) {
                u4_per_seat[s][r] = u4[r];
            }
        }
    }

    void set_per_seat_u4(const float u4_4x4[4][4]) noexcept {
        for (int s = 0; s < 4; ++s) {
            for (int r = 0; r < 4; ++r) {
                u4_per_seat[s][r] = u4_4x4[s][r];
            }
        }
    }
};

// Lightweight per-game dedup keys for AIVAT-28 (kept strictly separate from 20ch AivatLaneState).
struct alignas(8) AivatV28LaneKey {
    std::uint32_t last_deal_key = 0xFFFFFFFFU;
    std::uint32_t last_draw_key = 0xFFFFFFFFU;
};

// Opt-in descriptor for `aivat_v28_accumulate_extra8_async`.
// Supports single-hero [B, 8] / [B, 28] (num_seats == 1) and 4-seat [B, 4, 8] / [B, 4, 28]
// (num_seats == 4) device layouts while leaving legacy 20-channel AivatLaneState untouched.
struct AivatV28AccumExtra8Desc {
    AivatV28Config config{};
    float* d_out = nullptr;
    AivatV28LaneKey* d_lane_keys_opt = nullptr;  // optional [B] dedup keys (nullptr => draw-only)
    const std::uint8_t* d_hero_seats_opt = nullptr;  // optional [B] hero seat when num_seats == 1
    const std::uint8_t* d_valid_b_opt = nullptr;  // optional [B] 1 => valid tick
    int out_stride = kAivatV28ExtraChannels;  // 8 ([B, 8]) or 28 ([B, 28])
    int out_channel_offset = 0;  // 0 for [B, 8], or 20 for [B, 28]
    int num_seats = 1;  // 1 => [B, out_stride]; 4 => [B, 4, out_stride]
    bool accumulate = true;  // true => += into d_out; false => overwrite
};

void aivat_v28_sync_reset_lanes_async(
    const CudaBatch& batch,
    AivatV28LaneKey* d_lane_keys,
    const std::uint8_t* d_mask_b_opt = nullptr,
    void* cuda_stream = nullptr
);

void aivat_v28_accumulate_extra8_async(
    const CudaBatch& batch,
    const AivatV28AccumExtra8Desc& desc,
    void* cuda_stream = nullptr
);

// Standalone GPU H3GRP2 post-kyoku query for parity checks against CPU hydra3::vgrp::H3Grp2Mlp.
struct alignas(8) AivatV28VgrpQuery {
    std::int32_t scores4_pts[4] = {25000, 25000, 25000, 25000};
    std::uint8_t init_wind4[4] = {0U, 1U, 2U, 3U};
    std::int32_t round = 0;
    std::int32_t honba = 0;
    std::int32_t kyotaku = 0;
    std::int32_t dealer = 0;
    std::uint8_t dealer_continues = 0U;
    std::uint8_t is_post_kyoku = 1U;
    std::uint8_t pad0 = 0U;
    std::uint8_t pad1 = 0U;
};

void aivat_v28_eval_vgrp_batch_async(
    const AivatV28Config& config,
    const AivatV28VgrpQuery* d_queries,
    int count,
    float* d_out_util4,
    void* cuda_stream = nullptr
);

}  // namespace mahcu
