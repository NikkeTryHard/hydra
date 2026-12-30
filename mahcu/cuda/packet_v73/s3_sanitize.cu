// Option S3-C in-place token sanitizer kernel and launch entry.
#include "common_detail.cuh"

namespace mahcu::cuda_detail {
namespace {

// Kernel 1: Exact Option S3-C in-place sanitizer on tok_pub [B, 39, 128] matching
// `sanitize_tok_pub_s3` in `hydra3_tpu/hydra3_tpu/s3_symmetry.py:617-690`:
//   - Trap #1: zero col 95 strictly on suited tile rows 0..26 (leave rows 27..38 untouched).
//   - Trap #2: exact 3-CAS compare-exchange ascending sort in FP32 on seat rows 34..37 cols 45..47.
//   - Trap #3: replace suited meld suit entries (meld_kind > 0 & clip(rint(ms*3), 0, 3) < 3)
//     on seat rows 34..37 cols {66, 72, 78, 84} with 0.5 (0x3F00U); leave empty/honor untouched.
//   - Match row 38 (including cols 91..95) stays 100% untouched.
__global__ void __launch_bounds__(kV73LightThreads, 4) v73_sanitize_s3_kernel(
    int games,
    u16* MAHCU_RESTRICT tok_v72_pub_bf16
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int game = static_cast<int>(blockIdx.x) * kV73LightWarps + warp_in_blk;
    if (game >= games || tok_v72_pub_bf16 == nullptr) {
        return;
    }
    u16* const tok = tok_v72_pub_bf16 +
        static_cast<std::size_t>(game) * static_cast<std::size_t>(kTokenFloatsV72);
    if (lane < 27) {
        tok[lane * kTokenWidthV72 + 95] = 0U;
        return;
    }
    if (lane < 31) {
        const int rel = lane - 27;
        u16* const r = tok + (34 + rel) * kTokenWidthV72;
        const float a = v72_detail::bf16_bits_to_float(r[45]);
        const float b = v72_detail::bf16_bits_to_float(r[46]);
        const float c = v72_detail::bf16_bits_to_float(r[47]);
        const float ab_lo = fminf(a, b);
        const float ab_hi = fmaxf(a, b);
        const float hi = fmaxf(ab_hi, c);
        const float mid_tmp = fminf(ab_hi, c);
        const float lo = fminf(ab_lo, mid_tmp);
        const float mid = fmaxf(ab_lo, mid_tmp);
        r[45] = f2bf(lo);
        r[46] = f2bf(mid);
        r[47] = f2bf(hi);

#pragma unroll
        for (int m = 0; m < kMaxMelds; ++m) {
            const int mk_col = 65 + m * 6;
            const int ms_col = 66 + m * 6;
            const float mk = v72_detail::bf16_bits_to_float(r[mk_col]);
            if (mk > 0.0F) {
                const float ms = v72_detail::bf16_bits_to_float(r[ms_col]);
                const int s_idx = clamp_int(static_cast<int>(rintf(ms * 3.0F)), 0, 3);
                if (s_idx < 3) {
                    r[ms_col] = kBf16Half;
                }
            }
        }
    }
}

}  // namespace

void launch_packet_v73_sanitize_s3(int games, u16* tok_v72_pub_bf16, void* stream) {
    if (games <= 0 || tok_v72_pub_bf16 == nullptr) {
        return;
    }
    const unsigned int blocks =
        (static_cast<unsigned int>(games) + static_cast<unsigned int>(kV73LightWarps) - 1U) /
        static_cast<unsigned int>(kV73LightWarps);
    v73_sanitize_s3_kernel<<<blocks, kV73LightThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        games,
        tok_v72_pub_bf16
    );
}

}  // namespace mahcu::cuda_detail
