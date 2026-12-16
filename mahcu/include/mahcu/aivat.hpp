// Baked-in zero-bias GPU Tier-0++ AIVAT (Factorization A, unified unseen pool U)
// for mahcu::CudaBatch evaluations (Hydra vs Hydra / Mortal 0308 / Epsilon-Prism).
// Exact MahJax yaku+fu winning-tile scoring, continuous non-riichi Ron risk,
// value/dora/wall-weighted shanten improvement, and exact S_4 deal centering (STACK: 0).
#pragma once

#include <cstdint>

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

}  // namespace mahcu
