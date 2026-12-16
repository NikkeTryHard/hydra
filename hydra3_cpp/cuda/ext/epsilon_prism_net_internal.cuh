#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "ext/epsilon_prism_common.cuh"

namespace hydra3::ext::epsilon_detail {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using mahcu::i16;
using mahcu::i32;
using mahcu::u16;
using mahcu::u32;
using mahcu::u8;

inline void eps_ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
    }
}

inline void eps_ck_bl(cublasStatus_t s, const char* msg) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(msg) + ": cuBLAS status " + std::to_string(s));
    }
}

struct PackTokArgs {
    const i32* cat;
    const float* table;
    const float* scl0;
    const float* scl1;
    float* out_f32;
    Bf16* out_bf16;
    int rows;
    int kind;  // 0=G, 1=P, 2=T, 3=E, 4=C
    int max_ev;  // for E: stride = kMaxEv
    const i32* ev_cnt;  // for E: mask padded rows!
};

struct ScatterInitH0Args {
    const float* g_out;  // [B, 256]
    const float* p_out;  // [B*4, 256]
    const float* t_out;  // [B*34, 256]
    const float* e_out;  // [B*max_ev, 256]
    const float* bg;
    const float* bp;
    const float* bt;
    const float* be;
    const i32* ev_cnt;
    float* h0_out;  // [B, S, 256]
    int B;
    int max_ev;
    bool bf16_round;
};

struct RmsNormArgs {
    const float* x;  // [rows, 256]
    const float* gain;  // [256]
    float* out_f32;  // optional [rows, 256]
    Bf16* out_bf16;  // optional [rows, 256]
    int rows;
    bool bf16_round;
};

struct BiasResRmsNormArgs {
    const float* y;  // [rows, 256]
    const float* bias;  // optional [256]
    float* res;  // [rows, 256] (in-place updated if write_res)
    const float* gain;  // [256]
    float* out_f32;  // optional [rows, 256]
    Bf16* out_bf16;  // optional [rows, 256]
    float* copy_fixed_opt;  // optional [B, 39, 256]
    int rows;
    int s_stride;  // S when copy_fixed_opt != nullptr, else 0
    bool write_res;
};

struct AddBiasArgs {
    float* y;  // [rows, cols]
    const float* bias;  // [cols]
    float* res_opt;  // optional [rows, cols]
    Bf16* out_bf16_opt;  // optional [rows, cols]
    int rows;
    int cols;
    bool apply_silu;
    bool bf16_round;
    bool write_to_res;
};

struct RelAttnArgs {
    const float* qkv;  // [B, S, 384] (Q=0..127, K=128..255, V=256..383)
    const float* qkv_bias;  // [384]
    const float* rel_table;  // [112, 8]
    const i16* rel_codes;  // [B, kMaxSeq, kMaxSeq, 2]
    const i32* ev_cnt;  // [B]
    float* out_f32;  // [B, Q_len, 128]
    Bf16* out_bf16;  // optional [B, Q_len, 128]
    int B;
    int Q_len;
    int S;
};

struct GatherTileStateArgs {
    const float* states;  // [B, 39, 256]
    const i32* trans_cat;  // [T_tot, 18]
    const i32* trans_batch;  // [T_tot]
    float* out_f32;  // [T_tot, 256]
    Bf16* out_bf16;  // optional [T_tot, 256]
    int T_tot;
};

struct CandCrossAttnArgs {
    const float* q_cand;  // [T_tot, 128]
    const float* q_bias;  // [128]
    const float* kv_fixed;  // [B, 39, 256]
    const float* kv_bias;  // [256]
    const float* code_key;  // [109, 128]
    const float* code_val;  // [109, 128]
    const i32* trans_code;  // [T_tot, 39]
    const i32* trans_batch;  // [T_tot]
    float* out_f32;  // [T_tot, 128]
    Bf16* out_bf16;  // optional [T_tot, 128]
    int T_tot;
    bool bf16_round;
};

struct DiscardValArgs {
    const float* u_hid;  // [T_tot, 256]
    const float* u_bias;  // [256]
    const float* dv_out;  // [256]
    const float* dv_exact;  // [8]
    const float* disc_exact;  // [T_tot, 8]
    float* B_out;  // [T_tot]
    int T_tot;
    bool bf16_round;
};

struct PrepGatesArgs {
    const float* z_fp32;  // [T_tot, 256]
    const float* B_val;  // [T_tot]
    const float* states;  // [B, 39, 256]
    const float* gate_norm;  // [256]
    const i32* trans_off;  // [B]
    const i32* act_off;  // [B]
    const i32* act_cnt;  // [B]
    const i32* action_col;  // [A_tot, 6]
    float* g_in_f32;  // [A_tot, 768]
    Bf16* g_in_bf16;  // optional [A_tot, 768]
    int B;
    bool bf16_round;
};

struct GateDeltaArgs {
    const float* g_hid;  // [A_tot, 256]
    const float* g_hid_bias;  // [256]
    const float* kind_off;  // [6, 256]
    const float* exact_proj;  // [6, 256, 10]
    const float* g_out;  // [6, 256]
    const float* g_out_bias;  // [6]
    const float* exact_out;  // [6, 10]
    const i32* action_col;  // [A_tot, 6]
    const float* action_exact;  // [A_tot, 10]
    float* delta_out;  // [A_tot]
    int A_tot;
    bool bf16_round;
};

struct ComposeGreedyArgs {
    const float* B_val;
    const float* delta_val;
    const float* prior;
    const i32* trans_off;
    const i32* act_off;
    const i32* act_cnt;
    const i32* action_col;
    const i32* act_mahcu_id;
    const int* active_lanes;
    const u8* is_trivial;
    const i32* trivial_mahcu_act;
    float* scores_out;
    i32* chosen_idx_out;
    i32* mahcu_actions_out;
    int B;
};

struct CastF32Bf16Args {
    const float* src;
    Bf16* dst;
    Sz n;
};

void launch_eps_pack_tokens(const PackTokArgs& a, unsigned int threads, cudaStream_t stream);
void launch_eps_scatter_h0(const ScatterInitH0Args& a, cudaStream_t stream);
void launch_eps_rmsnorm_256(const RmsNormArgs& a, cudaStream_t stream);
void launch_eps_bias_res_rmsnorm_256(const BiasResRmsNormArgs& a, cudaStream_t stream);
void launch_eps_bias_act_res(const AddBiasArgs& a, cudaStream_t stream);
void launch_eps_rel_attn(const RelAttnArgs& a, cudaStream_t stream);
void launch_eps_gather_tile_state(const GatherTileStateArgs& a, cudaStream_t stream);
void launch_eps_cand_cross_attn(const CandCrossAttnArgs& a, cudaStream_t stream);
void launch_eps_discard_value(const DiscardValArgs& a, cudaStream_t stream);
void launch_eps_prep_gates(const PrepGatesArgs& a, cudaStream_t stream);
void launch_eps_gate_delta(const GateDeltaArgs& a, cudaStream_t stream);
void launch_eps_compose_greedy(const ComposeGreedyArgs& a, cudaStream_t stream);
void launch_eps_cast_f32_bf16(const CastF32Bf16Args& a, cudaStream_t stream);

}  // namespace hydra3::ext::epsilon_detail
