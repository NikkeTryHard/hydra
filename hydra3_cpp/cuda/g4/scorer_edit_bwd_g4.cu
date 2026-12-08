#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>

#include "detail/mxfp8_common.cuh"
#include "detail/pdl.cuh"
#include "detail/scorer_common.cuh"
#include "hydra3/config.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels/g4/scorer_edit_bwd_g4.cuh"

namespace hydra3::kernels {

namespace {

using detail::desc_i8_at;
using detail::dgelu_for;
using detail::to_f32;

struct DecodedDescG4 {
    int kind;
    int src_raw;
    int pri_raw;
    bool src_ok;
    bool pri_ok;
    std::uint32_t scal_mask;
    std::uint32_t rem_pack;
    std::uint32_t red_mask;
};

__device__ __forceinline__ DecodedDescG4 decode_desc_i8_g4(uint4 d_raw) {
    DecodedDescG4 d{};
    d.kind = desc_i8_at(d_raw, 1);
    if (d.kind < 0) {
        d.kind = 0;
    } else if (d.kind >= kActionKindCount) {
        d.kind = kActionKindCount - 1;
    }
    d.src_raw = desc_i8_at(d_raw, 2);
    d.src_ok = (d.src_raw >= 0 && d.src_raw < kSeatTokens);
    d.pri_raw = desc_i8_at(d_raw, 3);
    d.pri_ok = (d.pri_raw >= 0 && d.pri_raw < kTileFaces);
    unsigned int sm = ((d.pri_ok && desc_i8_at(d_raw, 4) > 0) ? 1U : 0U) |
        ((desc_i8_at(d_raw, 5) > 0) ? 2U : 0U) | ((desc_i8_at(d_raw, 6) > 0) ? 4U : 0U) |
        ((desc_i8_at(d_raw, 15) > 0) ? 8U : 0U) | (d.src_ok ? 16U : 0U) | (d.pri_ok ? 32U : 0U);
    d.rem_pack = 0U;
    d.red_mask = 0U;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int rr = desc_i8_at(d_raw, 7 + j);
        const bool rok = (rr >= 0 && rr < kTileFaces);
        const unsigned int ju = static_cast<unsigned int>(j);
        d.rem_pack |= (rok ? static_cast<std::uint32_t>(rr) : 0xFFU) << (ju * 8U);
        if (rok) {
            sm |= 1U << (6U + ju);
            if (desc_i8_at(d_raw, 11 + j) > 0) {
                d.red_mask |= (1U << ju);
                sm |= 1U << (10U + ju);
            }
        }
    }
    d.scal_mask = sm;
    return d;
}

struct EditFaceG4 {
    int f;
    float bc, br, ac, ar;
};

__device__ __forceinline__ bool next_unique_edit_face_g4(
    const DecodedDescG4& d,
    int i,
    const float* s_own_cnt,
    const float* s_own_red,
    EditFaceG4& out
) {
    const std::uint32_t f_u = (d.rem_pack >> (static_cast<unsigned int>(i) * 8U)) & 0xFFU;
    if (f_u == 0xFFU) {
        return false;
    }
    bool dup = false;
    int cnt = 0;
    int rsum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (((d.rem_pack >> (static_cast<unsigned int>(j) * 8U)) & 0xFFU) == f_u) {
            if (j < i) {
                dup = true;
            } else {
                ++cnt;
                rsum += static_cast<int>((d.red_mask >> static_cast<unsigned int>(j)) & 1U);
            }
        }
    }
    if (dup) {
        return false;
    }
    out.f = static_cast<int>(f_u);
    out.bc = s_own_cnt[out.f];
    out.br = s_own_red[out.f];
    out.ac = fminf(fmaxf(out.bc - static_cast<float>(cnt), 0.0f), static_cast<float>(kMaxOwnCount));
    out.ar = fminf(fmaxf(out.br - static_cast<float>(rsum), 0.0f), 1.0f);
    return true;
}

__device__ __forceinline__ void load_own_tile_stats_nosync_g4(
    const __nv_bfloat16* tokens,
    int b,
    int tid,
    float* s_own_cnt,
    float* s_own_red
) {
    if (tid < kTileFaces) {
        const std::size_t tok_base =
            (static_cast<std::size_t>(b) * static_cast<std::size_t>(kTokenCount) +
             static_cast<std::size_t>(tid)) *
            static_cast<std::size_t>(kTokenWidth);
        s_own_cnt[tid] =
            fminf(fmaxf(to_f32(tokens[tok_base + 0U]), 0.0f), static_cast<float>(kMaxOwnCount));
        s_own_red[tid] = fminf(fmaxf(to_f32(tokens[tok_base + 1U]), 0.0f), 1.0f);
    }
}

// Persistent G4 W=512 BF16 descriptor/edit backward kernel (grid=(gx, 2),
// 128T, <= 33.8 KiB SMEM -> 3 CTAs/SM, STACK: 0). Uses per-thread touched[3]
// bitmask (skipping upfront zero_slice + untouched reads) and optional kFp8Only
// CTA-private L2-resident scratch in d_tile_all + warp-coalesced st.global.cg.v4.
template <bool kIsEdit, bool kFp8Only>
__global__ void __launch_bounds__(128, 3) fused_desc_edit_bwd_bf16_w512_g4_kernel(
    ScorerEditBwdG4Params a
) {
    constexpr int W = 512, W2 = W >> 1, kCtaCols2 = 128, kChans = kIsEdit ? 3 : 2;
    constexpr int kTileCols = kChans * W, kTileCols2 = kChans * W2;
    const int tid = static_cast<int>(threadIdx.x);
    const int col_base2 = static_cast<int>(blockIdx.y) * kCtaCols2;
    const int col2 = col_base2 + tid;

    __shared__ float s_own_cnt[kIsEdit ? kTileFaces : 1], s_own_red[kIsEdit ? kTileFaces : 1];
    __shared__ float2 s_shg[29][kCtaCols2];
    const float2 zf2 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int s = 0; s < 29; ++s) {
        s_shg[s][tid] = zf2;
    }

    auto ld2 = [](const __nv_bfloat162* p) -> float2 {
        return __bfloat1622float2(*p);
    };
    auto add_sh2 = [&](int slot, float g0, float g1) {
        float2 v = s_shg[slot][tid];
        v.x += g0;
        v.y += g1;
        s_shg[slot][tid] = v;
    };

    const float2 wc_v =
        kIsEdit ? ld2(reinterpret_cast<const __nv_bfloat162*>(a.w_count) + col2) : zf2;
    const float2 wr_v =
        kIsEdit ? ld2(reinterpret_cast<const __nv_bfloat162*>(a.w_red) + col2) : zf2;
    const float2 be_v =
        kIsEdit ? ld2(reinterpret_cast<const __nv_bfloat162*>(a.b_edit) + col2) : zf2;
    const float inv_sc = (a.fp8_d_tile_all != nullptr) ? *a.d_dtile_inv_scale : 0.0f;

    const auto* desc_v = reinterpret_cast<const uint4*>(a.desc_i8);
    const auto* dpre_v2 = reinterpret_cast<const __nv_bfloat162*>(a.desc_pre);
    const auto* ddh_v2 = reinterpret_cast<const __nv_bfloat162*>(a.d_desc_hidden);
    const auto* ddl_v2 = reinterpret_cast<const __nv_bfloat162*>(a.d_delta_hidden);
    auto* const d_tile_cta_v2 = reinterpret_cast<__nv_bfloat162*>(
        a.d_tile_all +
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kTileFaces * kTileCols)
    );

    bool any_shg_dirty = false;
    float cta_lmax = 0.0f;
    [[maybe_unused]] float2 g_wc = zf2, g_wr = zf2, g_be = zf2;
    // Launched with cudaLaunchAttributeProgrammaticStreamSerialization; wait for any
    // PDL-emitting predecessor (e.g. cuBLASLt scorer MLP dX GEMM) before reading
    // d_desc_hidden / d_delta_hidden while overlapping s_shg zeroing and weight preloads.
    detail::pdl_wait();

    for (int b = static_cast<int>(blockIdx.x); b < a.batch; b += static_cast<int>(gridDim.x)) {
        const int lc = static_cast<int>(a.legal_count[b]);
        const bool masked = (lc <= 0) || (a.actor_weight != nullptr && a.actor_weight[b] <= 0.0f);
        const std::size_t tile_b_off =
            static_cast<std::size_t>(b) * static_cast<std::size_t>(kTileFaces * kTileCols);
        __nv_bfloat16* const d_tile_b = a.d_tile_all + tile_b_off;
        auto* const d_tile_v2 =
            kFp8Only ? d_tile_cta_v2 : reinterpret_cast<__nv_bfloat162*>(d_tile_b);
        auto* d_seat_v2 = reinterpret_cast<__nv_bfloat162*>(
            a.d_seat_proj + static_cast<std::size_t>(b) * static_cast<std::size_t>(kSeatTokens * W)
        );
        auto* d_glob_v2 = reinterpret_cast<__nv_bfloat162*>(
            a.d_global_term + static_cast<std::size_t>(b) * static_cast<std::size_t>(W)
        );

        if (masked) {
            if constexpr (!kFp8Only) {
                if ((tid & 3) == 0) {
                    auto* const dt_u4 = reinterpret_cast<uint4*>(d_tile_b);
                    const std::size_t col_u4 = static_cast<std::size_t>(col2) >> 2;
                    for (int s = 0; s < kTileFaces * kChans; ++s) {
                        const uint4* ptr = dt_u4 + static_cast<std::size_t>(s) * (W >> 3) + col_u4;
                        asm volatile("st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};\n"
                                     :
                                     : "l"(ptr), "r"(0U), "r"(0U), "r"(0U), "r"(0U)
                                     : "memory");
                    }
                }
            }
            if (a.fp8_d_tile_all != nullptr && (tid & 7) == 0) {
                auto* const fp8_u4 = reinterpret_cast<uint4*>(a.fp8_d_tile_all + tile_b_off);
                const std::size_t col_u4 = static_cast<std::size_t>(col2) >> 3;
                for (int s = 0; s < kTileFaces * kChans; ++s) {
                    const uint4* ptr = fp8_u4 + static_cast<std::size_t>(s) * (W >> 4) + col_u4;
                    asm volatile("st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};\n"
                                 :
                                 : "l"(ptr), "r"(0U), "r"(0U), "r"(0U), "r"(0U)
                                 : "memory");
                }
            }
            const __nv_bfloat162 z2 = __floats2bfloat162_rn(0.0f, 0.0f);
#pragma unroll
            for (int s = 0; s < kSeatTokens; ++s) {
                d_seat_v2[s * W2 + col2] = z2;
            }
            d_glob_v2[col2] = z2;
            continue;
        }

        if constexpr (kIsEdit) {
            load_own_tile_stats_nosync_g4(a.tokens_bf16, b, tid, s_own_cnt, s_own_red);
            __syncthreads();
        }

        std::uint64_t touched[3]{0ULL, 0ULL, 0ULL};
        auto add_tile2 = [&](int f, int ch, float g0, float g1) {
            const int idx2 = f * kTileCols2 + ch * W2 + col2;
            const std::uint64_t bit = 1ULL << static_cast<unsigned int>(f);
            const bool hit = (touched[ch] & bit) != 0ULL;
            const float2 cur = hit ? ld2(d_tile_v2 + idx2) : zf2;
            touched[ch] |= bit;
            d_tile_v2[idx2] = __floats2bfloat162_rn(cur.x + g0, cur.y + g1);
        };

        const __nv_bfloat162* tile_v2 =
            kIsEdit ? reinterpret_cast<const __nv_bfloat162*>(a.tile_all + tile_b_off) : nullptr;
        float ag0 = 0.0f, ag1 = 0.0f, as00 = 0.0f, as01 = 0.0f, as10 = 0.0f, as11 = 0.0f,
              as20 = 0.0f, as21 = 0.0f, as30 = 0.0f, as31 = 0.0f;
        const std::uint32_t row_off = a.offsets[b];

        for (int k = 0; k < lc; ++k) {
            const std::size_t r = static_cast<std::size_t>(row_off) + static_cast<std::size_t>(k);
            const std::size_t r2 =
                r * static_cast<std::size_t>(W2) + static_cast<std::size_t>(col2);
            const float2 dy2 = ld2(ddh_v2 + r2);
            const float2 gdh = kIsEdit ? ld2(ddl_v2 + r2) : zf2;
            if (dy2.x == 0.0f && dy2.y == 0.0f && (!kIsEdit || (gdh.x == 0.0f && gdh.y == 0.0f))) {
                continue;
            }
            any_shg_dirty = true;
            const DecodedDescG4 d = decode_desc_i8_g4(desc_v[r]);
            const float2 zp2 = ld2(dpre_v2 + r2);
            const float g0 = dy2.x * dgelu_for<__nv_bfloat16>(zp2.x);
            const float g1 = dy2.y * dgelu_for<__nv_bfloat16>(zp2.y);

            ag0 += g0;
            ag1 += g1;
            add_sh2(d.kind, g0, g1);
            if (d.src_ok) {
                as00 += (d.src_raw == 0) ? g0 : 0.0f;
                as01 += (d.src_raw == 0) ? g1 : 0.0f;
                as10 += (d.src_raw == 1) ? g0 : 0.0f;
                as11 += (d.src_raw == 1) ? g1 : 0.0f;
                as20 += (d.src_raw == 2) ? g0 : 0.0f;
                as21 += (d.src_raw == 2) ? g1 : 0.0f;
                as30 += (d.src_raw == 3) ? g0 : 0.0f;
                as31 += (d.src_raw == 3) ? g1 : 0.0f;
            } else {
                add_sh2(13, g0, g1);
            }
            if (d.pri_ok) {
                add_tile2(d.pri_raw, 0, g0, g1);
            } else {
                add_sh2(14, g0, g1);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const std::uint32_t fj =
                    (d.rem_pack >> (static_cast<unsigned int>(j) * 8U)) & 0xFFU;
                if (fj != 0xFFU) {
                    add_tile2(static_cast<int>(fj), 1, g0, g1);
                }
            }
#pragma unroll
            for (int s = 0; s < 14; ++s) {
                if ((d.scal_mask & (1U << static_cast<unsigned int>(s))) != 0U) {
                    add_sh2(15 + s, g0, g1);
                }
            }
            if constexpr (kIsEdit) {
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    EditFaceG4 ef{};
                    if (!next_unique_edit_face_g4(d, i, s_own_cnt, s_own_red, ef)) {
                        continue;
                    }
                    const float2 tv = ld2(tile_v2 + ef.f * kTileCols2 + 2 * W2 + col2);
                    const float b0 = tv.x + be_v.x, b1 = tv.y + be_v.y;
                    const float ga0 =
                        gdh.x * dgelu_for<__nv_bfloat16>(b0 + ef.ac * wc_v.x + ef.ar * wr_v.x);
                    const float gb0 =
                        -gdh.x * dgelu_for<__nv_bfloat16>(b0 + ef.bc * wc_v.x + ef.br * wr_v.x);
                    const float ga1 =
                        gdh.y * dgelu_for<__nv_bfloat16>(b1 + ef.ac * wc_v.y + ef.ar * wr_v.y);
                    const float gb1 =
                        -gdh.y * dgelu_for<__nv_bfloat16>(b1 + ef.bc * wc_v.y + ef.br * wr_v.y);
                    const float gbase0 = ga0 + gb0, gbase1 = ga1 + gb1;
                    add_tile2(ef.f, 2, gbase0, gbase1);
                    g_wc.x += ga0 * ef.ac + gb0 * ef.bc;
                    g_wc.y += ga1 * ef.ac + gb1 * ef.bc;
                    g_wr.x += ga0 * ef.ar + gb0 * ef.br;
                    g_wr.y += ga1 * ef.ar + gb1 * ef.br;
                    g_be.x += gbase0;
                    g_be.y += gbase1;
                }
            }
        }

        d_seat_v2[0 * W2 + col2] = __floats2bfloat162_rn(as00, as01);
        d_seat_v2[1 * W2 + col2] = __floats2bfloat162_rn(as10, as11);
        d_seat_v2[2 * W2 + col2] = __floats2bfloat162_rn(as20, as21);
        d_seat_v2[3 * W2 + col2] = __floats2bfloat162_rn(as30, as31);
        d_glob_v2[col2] = __floats2bfloat162_rn(ag0, ag1);

        const __nv_bfloat162 z2 = __floats2bfloat162_rn(0.0f, 0.0f);
        auto* const fp8_tile_v2 = (a.fp8_d_tile_all != nullptr)
            ? reinterpret_cast<std::uint16_t*>(a.fp8_d_tile_all + tile_b_off)
            : nullptr;
        for (int f = 0; f < kTileFaces; ++f) {
            const std::uint64_t bit = 1ULL << static_cast<unsigned int>(f);
            const int row_base2 = f * kTileCols2 + col2;
#pragma unroll
            for (int ch = 0; ch < kChans; ++ch) {
                const bool hit = (touched[ch] & bit) != 0ULL;
                const int idx2 = row_base2 + ch * W2;
                if constexpr (!kFp8Only) {
                    if (!hit) {
                        d_tile_v2[idx2] = z2;
                    }
                }
                if (fp8_tile_v2 != nullptr) {
                    if (__ballot_sync(0xFFFFFFFFU, hit) == 0U) {
                        if ((tid & 7) == 0) {
                            asm volatile(
                                "st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};\n"
                                :
                                : "l"(fp8_tile_v2 + idx2), "r"(0U), "r"(0U), "r"(0U), "r"(0U)
                                : "memory"
                            );
                        }
                    } else {
                        std::uint16_t q16 = 0U;
                        if (hit) {
                            const float2 v = ld2(d_tile_v2 + idx2);
                            cta_lmax = fmaxf(cta_lmax, fmaxf(fabsf(v.x), fabsf(v.y)));
                            const __nv_fp8x2_e5m2 q(make_float2(v.x * inv_sc, v.y * inv_sc));
                            q16 = q.__x;
                        }
                        const std::uint32_t lane_u = static_cast<std::uint32_t>(q16);
                        const std::uint32_t p2 =
                            lane_u | (__shfl_down_sync(0xFFFFFFFFU, lane_u, 1) << 16U);
                        const std::uint32_t w1 = __shfl_down_sync(0xFFFFFFFFU, p2, 2);
                        const std::uint32_t w2 = __shfl_down_sync(0xFFFFFFFFU, p2, 4);
                        const std::uint32_t w3 = __shfl_down_sync(0xFFFFFFFFU, p2, 6);
                        if ((tid & 7) == 0) {
                            asm volatile(
                                "st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};\n"
                                :
                                : "l"(fp8_tile_v2 + idx2), "r"(p2), "r"(w1), "r"(w2), "r"(w3)
                                : "memory"
                            );
                        }
                    }
                }
            }
        }
        if constexpr (kIsEdit) {
            __syncthreads();
        }
    }

    if (a.fp8_d_tile_all != nullptr && a.d_dtile_amax_cur != nullptr) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            cta_lmax = fmaxf(cta_lmax, __shfl_xor_sync(0xFFFFFFFFU, cta_lmax, off));
        }
        if ((tid & 31) == 0 && isfinite(cta_lmax)) {
            const std::uint32_t u = __float_as_uint(cta_lmax);
            if (u > *a.d_dtile_amax_cur) {
                atomicMax(a.d_dtile_amax_cur, u);
            }
        }
    }
    detail::pdl_trigger();

    if (!any_shg_dirty) {
        return;
    }

    auto flush_val2 = [&](float2 v, float* dst_base) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        if (v.x != 0.0f || v.y != 0.0f) {
            asm volatile("red.global.v2.f32.add [%0], {%1, %2};\n"
                         :
                         : "l"(dst_base + 2 * col2), "f"(v.x), "f"(v.y)
                         : "memory");
        }
#else
        if (v.x != 0.0f) {
            atomicAdd(dst_base + 2 * col2 + 0, v.x);
        }
        if (v.y != 0.0f) {
            atomicAdd(dst_base + 2 * col2 + 1, v.y);
        }
#endif
    };
    auto flush2 = [&](int slot, float* dst_base) {
        flush_val2(s_shg[slot][tid], dst_base);
    };
    for (int k = 0; k < kActionKindCount; ++k) {
        flush2(k, a.shared_grads.d_kind_table + k * W);
    }
    flush2(13, a.shared_grads.d_null_seat_proj);
    flush2(14, a.shared_grads.d_null_prim);
    for (int s = 0; s < 14; ++s) {
        flush2(15 + s, a.shared_grads.d_w_scal_t + s * W);
    }
    if constexpr (kIsEdit) {
        flush_val2(g_wc, a.shared_grads.d_w_count);
        flush_val2(g_wr, a.shared_grads.d_w_red);
        flush_val2(g_be, a.shared_grads.d_b_edit);
    }
}

void ensure_scorer_edit_bwd_g4_carveout(cudaStream_t stream) noexcept {
    static std::atomic<bool> configured{false};
    if (configured.load(std::memory_order_acquire) || detail::stream_is_capturing(stream)) {
        return;
    }
    static std::once_flag once;
    std::call_once(once, []() {
        for (const void* fn : {
                 reinterpret_cast<const void*>(
                     fused_desc_edit_bwd_bf16_w512_g4_kernel<true, false>
                 ),
                 reinterpret_cast<const void*>(fused_desc_edit_bwd_bf16_w512_g4_kernel<true, true>),
                 reinterpret_cast<const void*>(
                     fused_desc_edit_bwd_bf16_w512_g4_kernel<false, false>
                 ),
                 reinterpret_cast<const void*>(
                     fused_desc_edit_bwd_bf16_w512_g4_kernel<false, true>
                 ),
             }) {
            detail::set_smem_carveout_100(fn);
        }
        configured.store(true, std::memory_order_release);
    });
}

}  // namespace

bool launch_fused_desc_edit_bwd_bf16_w512_g4(const ScorerEditBwdG4Params& p, cudaStream_t stream) {
    if (p.batch <= 0) {
        return true;
    }
    auto aligned16 = [](const void* ptr) noexcept {
        return ptr == nullptr || ((reinterpret_cast<std::uintptr_t>(ptr) & 15U) == 0U);
    };
    auto aligned8 = [](const void* ptr) noexcept {
        return ptr == nullptr || ((reinterpret_cast<std::uintptr_t>(ptr) & 7U) == 0U);
    };
    auto aligned4 = [](const void* ptr) noexcept {
        return ptr == nullptr || ((reinterpret_cast<std::uintptr_t>(ptr) & 3U) == 0U);
    };

    if (p.desc_i8 == nullptr || p.offsets == nullptr || p.legal_count == nullptr ||
        p.desc_pre == nullptr || p.d_desc_hidden == nullptr || p.d_tile_all == nullptr ||
        p.d_seat_proj == nullptr || p.d_global_term == nullptr ||
        p.shared_grads.d_kind_table == nullptr || p.shared_grads.d_null_seat_proj == nullptr ||
        p.shared_grads.d_null_prim == nullptr || p.shared_grads.d_w_scal_t == nullptr) {
        return false;
    }
    if (p.is_edit &&
        (p.tokens_bf16 == nullptr || p.tile_all == nullptr || p.w_count == nullptr ||
         p.w_red == nullptr || p.b_edit == nullptr || p.d_delta_hidden == nullptr ||
         p.shared_grads.d_w_count == nullptr || p.shared_grads.d_w_red == nullptr ||
         p.shared_grads.d_b_edit == nullptr)) {
        return false;
    }
    if (p.fp8_d_tile_all != nullptr && p.d_dtile_inv_scale == nullptr) {
        return false;
    }

    ScorerEditBwdG4Params args = p;
    if (!args.is_edit) {
        args.w_count = nullptr;
        args.w_red = nullptr;
        args.b_edit = nullptr;
        args.d_delta_hidden = nullptr;
    }
    if (args.fp8_d_tile_all == nullptr) {
        args.d_dtile_inv_scale = nullptr;
        args.d_dtile_amax_cur = nullptr;
    }

    const bool ok_align = aligned16(args.desc_i8) && aligned16(args.d_tile_all) &&
        aligned16(args.fp8_d_tile_all) && aligned4(args.tile_all) && aligned4(args.d_seat_proj) &&
        aligned4(args.d_global_term) && aligned4(args.desc_pre) && aligned4(args.d_desc_hidden) &&
        aligned4(args.d_delta_hidden) && aligned4(args.w_count) && aligned4(args.w_red) &&
        aligned4(args.b_edit) && aligned8(args.shared_grads.d_kind_table) &&
        aligned8(args.shared_grads.d_null_seat_proj) && aligned8(args.shared_grads.d_null_prim) &&
        aligned8(args.shared_grads.d_w_scal_t) &&
        (!args.is_edit ||
         (aligned8(args.shared_grads.d_w_count) && aligned8(args.shared_grads.d_w_red) &&
          aligned8(args.shared_grads.d_b_edit)));
    if (!ok_align) {
        return false;
    }

    ensure_scorer_edit_bwd_g4_carveout(stream);
    const bool fp8_only = args.fp8_only_dtile && (args.fp8_d_tile_all != nullptr);
    const unsigned int max_bx = std::max(
        1U,
        fp8_only ? (query_device_profile().sm_grid(3U) / 2U)
                 : (query_device_profile().sm_grid(3U) * 2U)
    );
    const unsigned int target_bx = fp8_only ? static_cast<unsigned int>(args.batch)
                                            : ((static_cast<unsigned int>(args.batch) + 1U) / 2U);
    const dim3 grid(std::max(1U, std::min(target_bx, max_bx)), 2U);
    auto* fn = args.is_edit ? (fp8_only ? fused_desc_edit_bwd_bf16_w512_g4_kernel<true, true>
                                        : fused_desc_edit_bwd_bf16_w512_g4_kernel<true, false>)
                            : (fp8_only ? fused_desc_edit_bwd_bf16_w512_g4_kernel<false, true>
                                        : fused_desc_edit_bwd_bf16_w512_g4_kernel<false, false>);
    (void)detail::launch_kernel_pdl(grid, 128U, 0U, stream, fn, args);
    return true;
}

}  // namespace hydra3::kernels
