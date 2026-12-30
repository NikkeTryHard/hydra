#pragma once

#include "v8_ext16_tokens.hpp"

#ifndef HYDRA3_TPU_ALWAYS_INLINE
#if defined(__GNUC__) || defined(__clang__)
#define HYDRA3_TPU_ALWAYS_INLINE [[gnu::always_inline]] inline
#else
#define HYDRA3_TPU_ALWAYS_INLINE inline
#endif
#endif

namespace hydra3::tpu_host {

using namespace mahcu;

struct EncodePrivExtraV72Work {
    const Tables& tables;
    const State& state;
    u16* out_extra_39x16;
    u8* out_b1_cd1_4x37;
    u64* out_b2_wait3;
    u64* out_b2_danger3;
    const RuleConfig* rules_opt;
    bool privq_factorization_a;
    int actor = 0;
    int op_seat[3] = {};
    int wall_rem = 0;
    i8 dora_i8[kTileTypes] = {};
    u64 opp_waits[3] = {};
    bool opp_fur_arr[3] = {};
    bool use_red = false;

    EncodePrivExtraV72Work(
        const Tables& tables_,
        const State& state_,
        u16* out_extra_39x16_,
        u8* out_b1_cd1_4x37_,
        u64* out_b2_wait3_,
        u64* out_b2_danger3_,
        const RuleConfig* rules_opt_,
        bool privq_factorization_a_
    )
        : tables(tables_),
          state(state_),
          out_extra_39x16(out_extra_39x16_),
          out_b1_cd1_4x37(out_b1_cd1_4x37_),
          out_b2_wait3(out_b2_wait3_),
          out_b2_danger3(out_b2_danger3_),
          rules_opt(rules_opt_),
          privq_factorization_a(privq_factorization_a_) {}

    HYDRA3_TPU_ALWAYS_INLINE void stage1() noexcept;
    HYDRA3_TPU_ALWAYS_INLINE void stage2() noexcept;
};

}  // namespace hydra3::tpu_host
