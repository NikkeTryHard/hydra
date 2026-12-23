// Suit-permutation-invariant (S_3) tie-break and averaging helpers shared across
// host reference, TPU host, and CUDA packet kernels (STACK: 0 on sm_120/sm_90a).
#pragma once

#include <cstdint>

#include "mahcu/common.hpp"

namespace mahcu {

enum class S3Cmp : int {
    kWorse = -1,
    kTie = 0,
    kBetter = 1,
};

struct ClaimSlotKeyV72 {
    int post_sh = 99;
    int ukeire = -1;
    float yaku_ready = -1.0F;
};

MAHCU_HD MAHCU_INLINE S3Cmp
compare_claim_slot_v72(const ClaimSlotKeyV72& cand, const ClaimSlotKeyV72& best) noexcept {
    if (cand.post_sh != best.post_sh) {
        return (cand.post_sh < best.post_sh) ? S3Cmp::kBetter : S3Cmp::kWorse;
    }
    if (cand.ukeire != best.ukeire) {
        return (cand.ukeire > best.ukeire) ? S3Cmp::kBetter : S3Cmp::kWorse;
    }
    if (cand.yaku_ready != best.yaku_ready) {
        return (cand.yaku_ready > best.yaku_ready) ? S3Cmp::kBetter : S3Cmp::kWorse;
    }
    return S3Cmp::kTie;
}

MAHCU_HD MAHCU_INLINE void accumulate_best_f32_mask(
    float val,
    int face,
    float& best_val,
    u64& best_mask
) noexcept {
    const u64 bit = 1ULL << static_cast<u32>(face);
    if (best_mask == 0ULL || val > best_val) {
        best_val = val;
        best_mask = bit;
    } else if (val == best_val) {
        best_mask |= bit;
    }
}

// Strict weak ordering over suit-invariant post-call discard features:
//   tier -> ukeire -> yaku_ready -> est_han -> kept_dora_aka -> safety.
// Ensures dora/red-5 tiles are never arbitrarily discarded over non-dora ties
// and preserves higher-han shapes while collecting exact ties into best_mask.
struct CallDiscardKeyV73 {
    int tier = -1;
    int ukeire = -1;
    float yaku_ready = -1.0F;
    float est_han = -1.0F;
    int kept_dora_aka = -1000;
    float safety = -1.0F;
};

MAHCU_HD MAHCU_INLINE S3Cmp
compare_call_discard_v73(const CallDiscardKeyV73& cand, const CallDiscardKeyV73& best) noexcept {
    if (cand.tier != best.tier) {
        return (cand.tier > best.tier) ? S3Cmp::kBetter : S3Cmp::kWorse;
    }
    if (cand.ukeire != best.ukeire) {
        return (cand.ukeire > best.ukeire) ? S3Cmp::kBetter : S3Cmp::kWorse;
    }
    if (cand.yaku_ready != best.yaku_ready) {
        return (cand.yaku_ready > best.yaku_ready) ? S3Cmp::kBetter : S3Cmp::kWorse;
    }
    if (cand.est_han != best.est_han) {
        return (cand.est_han > best.est_han) ? S3Cmp::kBetter : S3Cmp::kWorse;
    }
    if (cand.kept_dora_aka != best.kept_dora_aka) {
        return (cand.kept_dora_aka > best.kept_dora_aka) ? S3Cmp::kBetter : S3Cmp::kWorse;
    }
    if (cand.safety != best.safety) {
        return (cand.safety > best.safety) ? S3Cmp::kBetter : S3Cmp::kWorse;
    }
    return S3Cmp::kTie;
}

MAHCU_HD MAHCU_INLINE float s3_fdiv_rn(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}

MAHCU_HD MAHCU_INLINE float s3_fmul_rn(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

MAHCU_HD MAHCU_INLINE float s3_clamp_f32(float x, float lo, float hi) noexcept {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

MAHCU_HD MAHCU_INLINE float s3_avg_dora_c6(int sum_post_dora, int count) noexcept {
    if (count <= 0) {
        return 0.0F;
    }
    if (count == 1) {
        return s3_clamp_f32(static_cast<float>(sum_post_dora) * 0.125F, 0.0F, 1.5F);
    }
    return s3_clamp_f32(
        s3_fmul_rn(
            s3_fdiv_rn(static_cast<float>(sum_post_dora), static_cast<float>(count)),
            0.125F
        ),
        0.0F,
        1.5F
    );
}

MAHCU_HD MAHCU_INLINE float s3_avg_aka_c7(int sum_post_aka, int count) noexcept {
    if (count <= 0) {
        return 0.0F;
    }
    if (count == 1) {
        return s3_clamp_f32(static_cast<float>(sum_post_aka) * (1.0F / 3.0F), 0.0F, 1.0F);
    }
    return s3_clamp_f32(
        s3_fmul_rn(
            s3_fdiv_rn(static_cast<float>(sum_post_aka), static_cast<float>(count)),
            1.0F / 3.0F
        ),
        0.0F,
        1.0F
    );
}

// Commutative/associative Q16 fixed-point quantization over [-4, +4] so 3+-way
// suit-permuted tie averages are bit-exact across CPU, TPU, and CUDA (STACK: 0).
MAHCU_HD MAHCU_INLINE i32 s3_f32_to_q16(float x) noexcept {
    const float c = s3_clamp_f32(x, -4.0F, 4.0F);
    const float sc = s3_fmul_rn(c, 65536.0F);
    return static_cast<i32>((sc >= 0.0F) ? (sc + 0.5F) : (sc - 0.5F));
}

MAHCU_HD MAHCU_INLINE float s3_q16_avg_to_f32(i32 sum_q16, int count) noexcept {
    if (count <= 0) {
        return 0.0F;
    }
    return s3_fdiv_rn(static_cast<float>(sum_q16), 65536.0F * static_cast<float>(count));
}

struct CallTieAvgAccV73 {
    int count = 0;
    int sum_post_dora = 0;
    int sum_post_aka = 0;
    int sum_fur = 0;
    i32 sum_c4_q16 = 0;
    i32 sum_c5_q16 = 0;
    i32 sum_c8_q16 = 0;
    i32 sum_c9_q16 = 0;
    i32 sum_c13_q16 = 0;

    MAHCU_HD MAHCU_INLINE void add(
        int post_dora,
        int post_aka,
        float c4,
        float c5,
        float c8,
        float c9,
        bool is_fur,
        float c13
    ) noexcept {
        ++count;
        sum_post_dora += post_dora;
        sum_post_aka += post_aka;
        sum_fur += is_fur ? 1 : 0;
        sum_c4_q16 += s3_f32_to_q16(c4);
        sum_c5_q16 += s3_f32_to_q16(c5);
        sum_c8_q16 += s3_f32_to_q16(c8);
        sum_c9_q16 += s3_f32_to_q16(c9);
        sum_c13_q16 += s3_f32_to_q16(c13);
    }

    MAHCU_HD MAHCU_INLINE void finalize(
        float& c4,
        float& c5,
        float& c6,
        float& c7,
        float& c8,
        float& c9,
        float& c10,
        float& c13
    ) const noexcept {
        if (count <= 0) {
            c4 = c5 = c6 = c7 = c8 = c9 = c10 = c13 = 0.0F;
            return;
        }
        c4 = s3_clamp_f32(s3_q16_avg_to_f32(sum_c4_q16, count), 0.0F, 1.0F);
        c5 = s3_clamp_f32(s3_q16_avg_to_f32(sum_c5_q16, count), 0.0F, 1.5F);
        c6 = s3_avg_dora_c6(sum_post_dora, count);
        c7 = s3_avg_aka_c7(sum_post_aka, count);
        c8 = s3_clamp_f32(s3_q16_avg_to_f32(sum_c8_q16, count), 0.0F, 3.0F);
        c9 = s3_clamp_f32(s3_q16_avg_to_f32(sum_c9_q16, count), 0.0F, 1.0F);
        c10 = s3_clamp_f32(
            s3_fdiv_rn(static_cast<float>(sum_fur), static_cast<float>(count)),
            0.0F,
            1.0F
        );
        c13 = s3_clamp_f32(s3_q16_avg_to_f32(sum_c13_q16, count), -1.0F, 1.0F);
    }
};

}  // namespace mahcu
