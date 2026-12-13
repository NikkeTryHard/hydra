#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>

#include "fast_state.hpp"
#include "hydra3/ext/epsilon_prism_gpu.hpp"
#include "mahcu/common.hpp"
#include "mahcu/tables.hpp"

namespace hydra3::ext::epsilon_detail {

inline constexpr int kFixed = 39;  // 1 ROUND + 4 SEAT + 34 TILE
inline constexpr int kMaxEv = 112;
inline constexpr int kMaxSeq = kFixed + kMaxEv;  // 151
inline constexpr int kHidden = 256;
inline constexpr int kFfn = 512;
inline constexpr int kHeads = 8;
inline constexpr int kHeadDim = 16;
inline constexpr int kAttnDim = 128;
inline constexpr int kMaxTransPerGame = 96;
inline constexpr int kMaxActPerGame = 48;
inline constexpr int kCandCodes = 109;
inline constexpr int kGateKinds = 6;

// Category column widths
inline constexpr int kRoundCatW = 21;
inline constexpr int kSeatCatW = 21;
inline constexpr int kTileCatW = 18;
inline constexpr int kEventCatW = 12;
inline constexpr int kTransCatW = 18;

// Packed projection input widths
inline constexpr int kProjInG = 187;  // 11*16 + 10 + 1
inline constexpr int kProjInP = 248;  // 15*16 + 6 + 2
inline constexpr int kProjInT = 102;  // 12*8 + 6
inline constexpr int kProjInE = 69;  // 8*8 + 4 + 1
inline constexpr int kProjInC = 144;  // 16*8 + 2 + 6 + 8

// Device-resident tokenized batch buffers produced by epsilon_prism_obs.cu and consumed by net.cu
struct EpsilonBatchDeviceBuf {
    int max_b = 0;
    int max_trans_tot = 0;
    int max_act_tot = 0;

    int* active_lanes = nullptr;  // [max_b]
    mahcu::u32* active_count = nullptr;  // [1]
    mahcu::u32* meta_counters = nullptr;  // contiguous [3]: max_ev_len, total_trans, total_act
    mahcu::u32* max_ev_len = nullptr;  // alias -> meta_counters + 0
    mahcu::u32* total_trans = nullptr;  // alias -> meta_counters + 1
    mahcu::u32* total_act = nullptr;  // alias -> meta_counters + 2

    std::int32_t* round_cat = nullptr;  // [max_b, 21]
    float* round_scalar = nullptr;  // [max_b, 1]
    std::int32_t* seat_cat = nullptr;  // [max_b, 4, 21]
    float* seat_scalar = nullptr;  // [max_b, 4, 2]
    std::int32_t* tile_cat = nullptr;  // [max_b, 34, 18]
    std::int32_t* event_cat = nullptr;  // [max_b, kMaxEv, 12]
    float* event_scalar = nullptr;  // [max_b, kMaxEv, 1]
    std::int32_t* event_count = nullptr;  // [max_b]
    std::int32_t* relation_attr = nullptr;  // [max_b, kMaxSeq, 9]
    std::int16_t* rel_codes = nullptr;  // [max_b, kMaxSeq, kMaxSeq, 2]

    // Ragged transitions across active batch
    std::int32_t* trans_off = nullptr;  // [max_b]
    std::int32_t* trans_cnt = nullptr;  // [max_b]
    std::int32_t* trans_batch = nullptr;  // [max_trans_tot] -> slot b in [0..active)
    std::int32_t* trans_cat = nullptr;  // [max_trans_tot, 18]
    float* trans_scalar = nullptr;  // [max_trans_tot, 6]
    std::int32_t* trans_code = nullptr;  // [max_trans_tot, 39]
    float* discard_exact = nullptr;  // [max_trans_tot, 8]

    // Ragged legal actions across active batch
    std::int32_t* act_off = nullptr;  // [max_b]
    std::int32_t* act_cnt = nullptr;  // [max_b]
    std::int32_t* action_col = nullptr;  // [max_act_tot, 6] (local first/rep/base!)
    float* action_exact = nullptr;  // [max_act_tot, 10]
    float* prior = nullptr;  // [max_act_tot]
    std::int32_t* act_mahcu_id = nullptr;  // [max_act_tot] -> legal mahcu action 0..124!

    // Outputs
    float* act_scores = nullptr;  // [max_act_tot]
    std::int32_t* chosen_idx = nullptr;  // [max_b] index in [0..act_cnt[b])
    std::uint8_t* is_trivial = nullptr;  // [max_b] 1 => bypass NN, use trivial_mahcu_act
    std::int32_t* trivial_mahcu_act = nullptr;  // [max_b]
};

struct EpsilonNetWeights;
struct EpsilonNetWorkspace;

EpsilonNetWeights* create_epsilon_weights(const std::string& weights_bin, bool need_bf16);
void destroy_epsilon_weights(EpsilonNetWeights* w);
EpsilonNetWorkspace* create_epsilon_workspace(int max_batch, EpsilonPrecision prec);
void destroy_epsilon_workspace(EpsilonNetWorkspace* ws);

void allocate_epsilon_batch_buf(EpsilonBatchDeviceBuf& buf, int max_batch);
void free_epsilon_batch_buf(EpsilonBatchDeviceBuf& buf);

struct EpsilonForwardArgs {
    const EpsilonBatchDeviceBuf* buf;
    int active_b;
    int max_ev;
    int total_trans;
    int total_act;
    std::int32_t* mahcu_actions_out;  // optional [batch.games()]
};

void run_epsilon_net_forward(
    const EpsilonNetWeights& w,
    EpsilonNetWorkspace& ws,
    const EpsilonForwardArgs& a,
    cudaStream_t stream
);

// Shared per-lane unpacked state passed between epsilon_prism_obs.cu and epsilon_prism_trans.cu
struct alignas(16) EpsParsedState {
    mahcu::u8 hand[34];
    mahcu::u8 hand_aka_mask;  // bits 0..2
    mahcu::u8 meld_cnt;
    mahcu::u8 meld_kind[4];  // 0=CHI, 1=PON, 2=DAIMINKAN, 3=ANKAN, 4=KAKAN
    mahcu::u8 meld_base[4];
    mahcu::u8 meld_called[4];
    mahcu::i8 meld_src[4];
    mahcu::u8 meld_aka_src[4];
    mahcu::u16 mahcu_melds[4];
    mahcu::u8 visible[34];
    mahcu::u8 unseen[34];
    mahcu::u8 unseen_aka_mask;
    mahcu::u8 dora_mult[34];
    mahcu::u8 n_ind;
    mahcu::u8 self_seat;
    mahcu::u8 rel_dealer;
    mahcu::u8 kyoku;
    mahcu::u8 round_wind;
    mahcu::u8 honba;
    mahcu::u8 kyotaku;
    mahcu::u8 remaining_wall;
    mahcu::u8 decision_kind;  // 0=TURN, 1=RESPONSE, 2=CHANKAN, 3=POST_CALL_DAHAI
    mahcu::u8 last_ev_kind;  // 0=absent, 1=DRAW, 2=DISCARD, 3=KAN_ATTEMPT
    mahcu::i8 last_ev_seat;
    mahcu::i8 last_ev_tile;
    mahcu::u8 last_ev_aka;
    mahcu::u8 last_ev_rinshan;
    mahcu::u8 last_kan_kind;  // 0=absent, 1=ANKAN, 2=KAKAN, 3=DAIMINKAN
    mahcu::u8 call_made;
    mahcu::u8 self_riichi;  // 0=NONE, 1=RIICHI, 2=DOUBLE_RIICHI
    mahcu::u8 self_ippatsu;
    mahcu::u8 temp_furiten;
    mahcu::u8 self_discards;
    mahcu::u8 canon_suit[3];
    mahcu::u8 phys_tile[34];
    mahcu::u8 canon_tile[34];
    mahcu::u64 own_river_mask;
    mahcu::i32 scores[4];
    mahcu::u8 abs_seat[4];
    mahcu::u32 em0, em1, em2;
    mahcu::u32 pm0, pm1, pm2;
    mahcu::i8 last_draw_t37;
    mahcu::u8 pad0, pad1, pad2;
};

struct EpsParseAndStateArgs {
    mahcu::fast::DeviceBatch batch;
    mahcu::Tables tables;
    EpsilonBatchDeviceBuf buf;
    EpsParsedState* parsed_out;
    int active_b;
};

struct EpsCandBuildArgs {
    const EpsParsedState* parsed;
    mahcu::Tables tables;
    EpsilonBatchDeviceBuf buf;
    int active_b;
};

void launch_epsilon_compact_active(
    const mahcu::fast::DeviceBatch& batch,
    const std::uint8_t* d_lane_mask,
    int* d_active_lanes,
    mahcu::u32* d_active_count,
    cudaStream_t stream
);

void launch_epsilon_parse_state(const EpsParseAndStateArgs& a, cudaStream_t stream);
void launch_epsilon_build_relations(
    const EpsilonBatchDeviceBuf& buf,
    int active_b,
    int max_ev,
    cudaStream_t stream
);
void launch_epsilon_build_candidates(const EpsCandBuildArgs& a, cudaStream_t stream);

}  // namespace hydra3::ext::epsilon_detail
