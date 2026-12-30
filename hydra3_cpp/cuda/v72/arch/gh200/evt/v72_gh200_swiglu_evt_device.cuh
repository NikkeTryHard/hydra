#pragma once

#include "v72_gh200_swiglu_evt_config.cuh"

namespace hydra3::v72::gh200::evt_detail {

#if HYDRA3_V72_SP_SM90A

__device__ __forceinline__ std::uint32_t sp_bf162_to_u32(__nv_bfloat162 v) noexcept {
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

__device__ __forceinline__ std::uint32_t sp_swiglu_fwd_bf162(
    __nv_bfloat162 g,
    __nv_bfloat162 u
) noexcept {
    const float2 fg = __bfloat1622float2(g);
    const float2 fu = __bfloat1622float2(u);
    const __nv_bfloat162 y =
        __floats2bfloat162_rn(fg.x * sigmoidf_fast(fg.x) * fu.x, fg.y * sigmoidf_fast(fg.y) * fu.y);
    return sp_bf162_to_u32(y);
}

__device__ __forceinline__ void sp_pdl_wait() noexcept {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
}

__device__ __forceinline__ void sp_pdl_launch_dependents() noexcept {
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

template <int kRegs>
__device__ __forceinline__ void sp_warpgroup_reg_dealloc() noexcept {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" : : "n"(kRegs));
}

template <int kRegs>
__device__ __forceinline__ void sp_warpgroup_reg_alloc() noexcept {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" : : "n"(kRegs));
}

template <int kBarId, int kThreads>
__device__ __forceinline__ void sp_named_bar_sync() noexcept {
    asm volatile("bar.sync %0, %1;\n" : : "n"(kBarId), "n"(kThreads) : "memory");
}

__device__ __forceinline__ void sp_wg_bar_sync(int math_wg) noexcept {
    if (math_wg == 0) {
        sp_named_bar_sync<1, 128>();
    } else {
        sp_named_bar_sync<2, 128>();
    }
}

__device__ __forceinline__ void sp_fence_proxy_async_cta() noexcept {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void sp_prefetch_tensormap(const CUtensorMap* desc) noexcept {
    asm volatile("prefetch.tensormap [%0];\n" : : "l"(desc) : "memory");
}

__device__ __forceinline__ void sp_mbarrier_init(std::uint32_t mbar, std::uint32_t count) noexcept {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" : : "r"(mbar), "r"(count) : "memory");
}

__device__ __forceinline__ void sp_mbarrier_arrive_expect_tx(
    std::uint32_t mbar,
    std::uint32_t tx_bytes
) noexcept {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :
                 : "r"(mbar), "r"(tx_bytes)
                 : "memory");
}

__device__ __forceinline__ void sp_mbarrier_arrive_cta(std::uint32_t mbar) noexcept {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" : : "r"(mbar) : "memory");
}

__device__ __forceinline__ void sp_mbarrier_wait_parity(
    std::uint32_t mbar,
    std::uint32_t phase
) noexcept {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "L_V72_SP_WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
        "@!p bra L_V72_SP_WAIT_%=;\n\t"
        "}\n"
        :
        : "r"(mbar), "r"(phase)
        : "memory"
    );
}

__device__ __forceinline__ void sp_tma_load_2d_cta(
    std::uint32_t smem_dst,
    const CUtensorMap* tensor_map,
    std::int32_t coord0,
    std::int32_t coord1,
    std::uint32_t mbar
) noexcept {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :
        : "r"(smem_dst), "l"(tensor_map), "r"(coord0), "r"(coord1), "r"(mbar)
        : "memory"
    );
}

__device__ __forceinline__ void sp_tma_store_2d_cta(
    std::uint32_t smem_src,
    const CUtensorMap* tensor_map,
    std::int32_t coord0,
    std::int32_t coord1
) noexcept {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n"
                 :
                 : "l"(tensor_map), "r"(smem_src), "r"(coord0), "r"(coord1)
                 : "memory");
}

__device__ __forceinline__ void sp_stmatrix_x4(
    std::uint32_t smem_addr,
    std::uint32_t r0,
    std::uint32_t r1,
    std::uint32_t r2,
    std::uint32_t r3
) noexcept {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "r"(smem_addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
                 : "memory");
}

__device__ __forceinline__ std::uint64_t sp_make_wgmma_desc_128b(std::uint32_t smem_addr) noexcept {
    const std::uint64_t lo = static_cast<std::uint64_t>((smem_addr & 0x3FFFFU) >> 4U);
    return kSpWgmmaDescHi128B | lo;
}

__device__ __forceinline__ void sp_wgmma_fence_operands_64(float (&acc)[64]) noexcept {
#pragma unroll
    for (int i = 0; i < 64; ++i) {
        cute::warpgroup_fence_operand(acc[i]);
    }
}

template <bool kScaleD>
__device__ __forceinline__ void sp_wgmma_m64n128k16_bf16(
    float (&d)[64],
    std::uint64_t desc_a,
    std::uint64_t desc_b
) noexcept {
    using Atom = cute::SM90::GMMA::
        MMA_64x128x16_F32BF16BF16_SS<cute::SM90::GMMA::Major::K, cute::SM90::GMMA::Major::K>;
    constexpr auto kScale =
        kScaleD ? cute::SM90::GMMA::ScaleOut::One : cute::SM90::GMMA::ScaleOut::Zero;
    Atom::fma(
        desc_a,
        desc_b,
        d[0],
        d[1],
        d[2],
        d[3],
        d[4],
        d[5],
        d[6],
        d[7],
        d[8],
        d[9],
        d[10],
        d[11],
        d[12],
        d[13],
        d[14],
        d[15],
        d[16],
        d[17],
        d[18],
        d[19],
        d[20],
        d[21],
        d[22],
        d[23],
        d[24],
        d[25],
        d[26],
        d[27],
        d[28],
        d[29],
        d[30],
        d[31],
        d[32],
        d[33],
        d[34],
        d[35],
        d[36],
        d[37],
        d[38],
        d[39],
        d[40],
        d[41],
        d[42],
        d[43],
        d[44],
        d[45],
        d[46],
        d[47],
        d[48],
        d[49],
        d[50],
        d[51],
        d[52],
        d[53],
        d[54],
        d[55],
        d[56],
        d[57],
        d[58],
        d[59],
        d[60],
        d[61],
        d[62],
        d[63],
        kScale
    );
}

template <bool kSaveGateUp>
__device__ __forceinline__ void run_gateup_swiglu_fwd_w256_f512_sm90a(
    std::uint8_t* smem_raw,
    const CUtensorMap& tma_x,
    const CUtensorMap& tma_w,
    const CUtensorMap& tma_act,
    [[maybe_unused]] const CUtensorMap* tma_gu_opt,
    int m_rows,
    int num_ctas
) noexcept {
    constexpr int kWStg = kSpWStages<kSaveGateUp>;
    constexpr int kOutBufs = kSpOutBufsPerWg<kSaveGateUp>;

    const std::uint32_t sX_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_raw));
    const std::uint32_t sW_base = sX_base + static_cast<std::uint32_t>(kSpXSlots) * kSpXSlotBytes;
    const std::uint32_t sOut_base = sW_base + static_cast<std::uint32_t>(kWStg) * kSpWStageBytes;
    const std::uint32_t mbar_base =
        sOut_base + static_cast<std::uint32_t>(2 * kOutBufs) * kSpOutTileBytes;

    // Mbarrier layout (all 8B-aligned inside 1 KiB tail block):
    //   [0..7]                  : x_full_mbar[2][4]
    //   [8..9]                  : x_empty_mbar[2]
    //   [10..10+kWStg-1]        : w_full_mbar[kWStg]
    //   [10+kWStg..10+2*kWStg-1]: w_empty_mbar[kWStg]
    auto x_full_mbar = [&](int slot, int ks) noexcept -> std::uint32_t {
        return mbar_base + static_cast<std::uint32_t>(slot * kSpKSlabs + ks) * 8U;
    };
    auto x_empty_mbar = [&](int slot) noexcept -> std::uint32_t {
        return mbar_base + static_cast<std::uint32_t>(kSpXSlots * kSpKSlabs + slot) * 8U;
    };
    auto w_full_mbar = [&](int stg) noexcept -> std::uint32_t {
        return mbar_base + static_cast<std::uint32_t>(kSpXSlots * (kSpKSlabs + 1) + stg) * 8U;
    };
    auto w_empty_mbar = [&](int stg) noexcept -> std::uint32_t {
        return mbar_base +
            static_cast<std::uint32_t>(kSpXSlots * (kSpKSlabs + 1) + kWStg + stg) * 8U;
    };

    const int tid = static_cast<int>(threadIdx.x);
    const int wg = tid >> 7;
    const int cid = static_cast<int>(blockIdx.x);
    const int m_tiles = (m_rows + kSpBM - 1) / kSpBM;
    const int total_tiles = m_tiles * kSpNTiles;
    const int t_begin = static_cast<int>((static_cast<std::int64_t>(cid) * total_tiles) / num_ctas);
    const int t_end =
        static_cast<int>((static_cast<std::int64_t>(cid + 1) * total_tiles) / num_ctas);

    if (tid == 0) {
        sp_prefetch_tensormap(&tma_x);
        sp_prefetch_tensormap(&tma_w);
        sp_prefetch_tensormap(&tma_act);
        if constexpr (kSaveGateUp) {
            sp_prefetch_tensormap(tma_gu_opt);
        }
#pragma unroll
        for (int s = 0; s < kSpXSlots; ++s) {
#pragma unroll
            for (int ks = 0; ks < kSpKSlabs; ++ks) {
                sp_mbarrier_init(x_full_mbar(s, ks), 1U);
            }
            sp_mbarrier_init(x_empty_mbar(s), 8U);
        }
#pragma unroll
        for (int s = 0; s < kWStg; ++s) {
            sp_mbarrier_init(w_full_mbar(s), 1U);
            sp_mbarrier_init(w_empty_mbar(s), 8U);
        }
        sp_fence_proxy_async_cta();
    }
    __syncthreads();

    if (wg == 0) {
        sp_warpgroup_reg_dealloc<40>();
        if (tid == 0) {
            sp_pdl_wait();
            int x_slot = 0;
            std::uint32_t x_phase = 0U;
            int w_stage = 0;
            std::uint32_t w_phase = 0U;

            for (int t = t_begin; t < t_end; ++t) {
                const int m_tile = t >> 3;
                const int n_tile = t & 7;
                const bool first_x = (t == t_begin) || (n_tile == 0);
                const bool last_x = ((t + 1) == t_end) || (n_tile == 7);

                if (first_x) {
                    sp_mbarrier_wait_parity(x_empty_mbar(x_slot), x_phase ^ 1U);
                    const std::int32_t m_crd = static_cast<std::int32_t>(m_tile * kSpBM);
                    const std::uint32_t sx_slot_dst =
                        sX_base + static_cast<std::uint32_t>(x_slot) * kSpXSlotBytes;
#pragma unroll
                    for (int ks = 0; ks < kSpKSlabs; ++ks) {
                        const std::uint32_t fmb = x_full_mbar(x_slot, ks);
                        sp_mbarrier_arrive_expect_tx(fmb, kSpXSlabBytes);
                        sp_tma_load_2d_cta(
                            sx_slot_dst + static_cast<std::uint32_t>(ks) * kSpXSlabBytes,
                            &tma_x,
                            static_cast<std::int32_t>(ks * kSpBK),
                            m_crd,
                            fmb
                        );
                    }
                }

                const std::int32_t n_col = static_cast<std::int32_t>(n_tile * kSpBNPair);
#pragma unroll
                for (int ks = 0; ks < kSpKSlabs; ++ks) {
                    sp_mbarrier_wait_parity(w_empty_mbar(w_stage), w_phase ^ 1U);
                    const std::uint32_t fmb = w_full_mbar(w_stage);
                    const std::uint32_t sw_dst =
                        sW_base + static_cast<std::uint32_t>(w_stage) * kSpWStageBytes;
                    const std::int32_t k_crd = static_cast<std::int32_t>(ks * kSpBK);
                    sp_mbarrier_arrive_expect_tx(fmb, kSpWStageBytes);
                    sp_tma_load_2d_cta(sw_dst, &tma_w, k_crd, n_col, fmb);
                    sp_tma_load_2d_cta(sw_dst + 8192U, &tma_w, k_crd, 512 + n_col, fmb);
                    if (++w_stage == kWStg) {
                        w_stage = 0;
                        w_phase ^= 1U;
                    }
                }

                if (last_x) {
                    if (++x_slot == kSpXSlots) {
                        x_slot = 0;
                        x_phase ^= 1U;
                    }
                }
            }
        }
        sp_pdl_launch_dependents();
        return;
    }

    sp_warpgroup_reg_alloc<232>();
    const int math_wg = wg - 1;
    const int local_tid = tid & 127;
    const int wg_warp = local_tid >> 5;
    const int lane = local_tid & 31;
    const int st_row = wg_warp * 16 + (lane & 15);
    const std::uint32_t sOut_wg_base =
        sOut_base + static_cast<std::uint32_t>(math_wg * kOutBufs) * kSpOutTileBytes;

    float acc[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) {
        acc[i] = 0.0F;
    }

    int x_slot = 0;
    std::uint32_t x_phase = 0U;
    int w_stage = 0;
    std::uint32_t w_phase = 0U;
    [[maybe_unused]] int out_stage = 0;

    for (int t = t_begin; t < t_end; ++t) {
        const int m_tile = t >> 3;
        const int n_tile = t & 7;
        const bool first_x = (t == t_begin) || (n_tile == 0);
        const bool last_x = ((t + 1) == t_end) || (n_tile == 7);

        const std::uint32_t sx_wg_base = sX_base +
            static_cast<std::uint32_t>(x_slot) * kSpXSlotBytes +
            static_cast<std::uint32_t>(math_wg) * 8192U;

        int prev_w_stage = 0;
#pragma unroll
        for (int ks = 0; ks < kSpKSlabs; ++ks) {
            if (first_x) {
                sp_mbarrier_wait_parity(x_full_mbar(x_slot, ks), x_phase);
            }
            const int cur_w_stage = w_stage;
            sp_mbarrier_wait_parity(w_full_mbar(cur_w_stage), w_phase);
            if (++w_stage == kWStg) {
                w_stage = 0;
                w_phase ^= 1U;
            }

            const std::uint64_t desc_a = sp_make_wgmma_desc_128b(
                sx_wg_base + static_cast<std::uint32_t>(ks) * kSpXSlabBytes
            );
            const std::uint64_t desc_b = sp_make_wgmma_desc_128b(
                sW_base + static_cast<std::uint32_t>(cur_w_stage) * kSpWStageBytes
            );

            sp_wgmma_fence_operands_64(acc);
            cute::warpgroup_arrive();
            if (ks == 0) {
                sp_wgmma_m64n128k16_bf16<false>(acc, desc_a, desc_b);
            } else {
                sp_wgmma_m64n128k16_bf16<true>(acc, desc_a, desc_b);
            }
            sp_wgmma_m64n128k16_bf16<true>(acc, desc_a + 2ULL, desc_b + 2ULL);
            sp_wgmma_m64n128k16_bf16<true>(acc, desc_a + 4ULL, desc_b + 4ULL);
            sp_wgmma_m64n128k16_bf16<true>(acc, desc_a + 6ULL, desc_b + 6ULL);
            cute::warpgroup_commit_batch();
            sp_wgmma_fence_operands_64(acc);

            if (ks > 0) {
                cute::warpgroup_wait<1>();
                if (lane == 0) {
                    sp_mbarrier_arrive_cta(w_empty_mbar(prev_w_stage));
                }
            }
            prev_w_stage = cur_w_stage;
        }
        cute::warpgroup_wait<0>();
        sp_wgmma_fence_operands_64(acc);
        if (lane == 0) {
            sp_mbarrier_arrive_cta(w_empty_mbar(prev_w_stage));
            if (last_x) {
                sp_mbarrier_arrive_cta(x_empty_mbar(x_slot));
            }
        }
        if (last_x) {
            if (++x_slot == kSpXSlots) {
                x_slot = 0;
                x_phase ^= 1U;
            }
        }

        const int wg_row_base = m_tile * kSpBM + math_wg * 64;
        if (wg_row_base < m_rows) {
            if (local_tid == 0) {
                if constexpr (kSaveGateUp) {
                    cute::tma_store_wait<0>();
                } else {
                    cute::tma_store_wait<1>();
                }
            }
            sp_wg_bar_sync(math_wg);

            const std::uint32_t sAct_base = [&]() noexcept -> std::uint32_t {
                if constexpr (kSaveGateUp) {
                    return sOut_wg_base + 2U * kSpOutTileBytes;
                } else {
                    return sOut_wg_base + static_cast<std::uint32_t>(out_stage) * kSpOutTileBytes;
                }
            }();

#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int b = p * 8;
                const __nv_bfloat162 g01 = __floats2bfloat162_rn(acc[b + 0], acc[b + 1]);
                const __nv_bfloat162 g23 = __floats2bfloat162_rn(acc[b + 2], acc[b + 3]);
                const __nv_bfloat162 g45 = __floats2bfloat162_rn(acc[b + 4], acc[b + 5]);
                const __nv_bfloat162 g67 = __floats2bfloat162_rn(acc[b + 6], acc[b + 7]);

                const __nv_bfloat162 u01 = __floats2bfloat162_rn(acc[32 + b + 0], acc[32 + b + 1]);
                const __nv_bfloat162 u23 = __floats2bfloat162_rn(acc[32 + b + 2], acc[32 + b + 3]);
                const __nv_bfloat162 u45 = __floats2bfloat162_rn(acc[32 + b + 4], acc[32 + b + 5]);
                const __nv_bfloat162 u67 = __floats2bfloat162_rn(acc[32 + b + 6], acc[32 + b + 7]);

                const std::uint32_t a0 = sp_swiglu_fwd_bf162(g01, u01);
                const std::uint32_t a1 = sp_swiglu_fwd_bf162(g23, u23);
                const std::uint32_t a2 = sp_swiglu_fwd_bf162(g45, u45);
                const std::uint32_t a3 = sp_swiglu_fwd_bf162(g67, u67);

                const int st_c8 = (p * 2) + (lane >> 4);
                const std::uint32_t st_off =
                    static_cast<std::uint32_t>(st_row * 128 + ((st_c8 ^ (st_row & 7)) * 16));
                sp_stmatrix_x4(sAct_base + st_off, a0, a1, a2, a3);
                if constexpr (kSaveGateUp) {
                    sp_stmatrix_x4(
                        sOut_wg_base + st_off,
                        sp_bf162_to_u32(g01),
                        sp_bf162_to_u32(g23),
                        sp_bf162_to_u32(g45),
                        sp_bf162_to_u32(g67)
                    );
                    sp_stmatrix_x4(
                        sOut_wg_base + kSpOutTileBytes + st_off,
                        sp_bf162_to_u32(u01),
                        sp_bf162_to_u32(u23),
                        sp_bf162_to_u32(u45),
                        sp_bf162_to_u32(u67)
                    );
                }
            }

            sp_fence_proxy_async_cta();
            sp_wg_bar_sync(math_wg);

            if (local_tid == 0) {
                const std::int32_t n_col = static_cast<std::int32_t>(n_tile * kSpBNPair);
                const std::int32_t m_crd = static_cast<std::int32_t>(wg_row_base);
                sp_tma_store_2d_cta(sAct_base, &tma_act, n_col, m_crd);
                if constexpr (kSaveGateUp) {
                    sp_tma_store_2d_cta(sOut_wg_base, tma_gu_opt, n_col, m_crd);
                    sp_tma_store_2d_cta(
                        sOut_wg_base + kSpOutTileBytes,
                        tma_gu_opt,
                        512 + n_col,
                        m_crd
                    );
                }
                cute::tma_store_arrive();
            }
            if constexpr (!kSaveGateUp) {
                out_stage ^= 1;
            }
        }
    }

    if (local_tid == 0) {
        cute::tma_store_wait<0>();
    }
    sp_wg_bar_sync(math_wg);
    sp_pdl_launch_dependents();
}

#endif  // HYDRA3_V72_SP_SM90A

}  // namespace hydra3::v72::gh200::evt_detail
