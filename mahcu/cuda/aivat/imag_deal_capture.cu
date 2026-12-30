// Imaginary-deal inter-kyoku capture kernel and public async entry point.
#include <cuda_runtime.h>

#include <cstdint>

#include "../aivat_launch.hpp"
#include "../fast_state.hpp"
#include "api_util.cuh"
#include "imag_detail.cuh"
#include "mahcu/aivat.hpp"
#include "mahcu/cuda_batch.hpp"

namespace mahcu::aivat_detail {
namespace {

struct ImagDealCaptureArgs {
    fast::DeviceBatch src;
    fast::DeviceBatch dst;
    const u8* valid_b;
    const u8* kyoku_done_b;
    const u8* term_done_b;
    int* kd_t_out;
    int* kd_g_out;
    u8* kd_dealer_out;
    u32* kd_cnt_io;
    int cur_t;
    int imag_cap;
};

__global__ void __launch_bounds__(256, 4) imag_deal_capture_step_kernel(ImagDealCaptureArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.src.games) {
        return;
    }
    if (a.valid_b[g] == 0U || a.kyoku_done_b[g] == 0U || a.term_done_b[g] != 0U) {
        return;
    }
    const u32 rp = a.src.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
    const u32 dm = a.src.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kDiscAndMeta)];
    const u32 f1 = a.src.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
    // Strictly G_pre-deal opening-state guard (never reads hands or deck):
    // not terminated, round_step == 0, all 4 discard counts == 0, target == -1.
    if (((rp >> 28U) & 1U) != 0U || ((rp >> 16U) & 0xFFU) != 0U || (dm & 0xFFFFFU) != 0U ||
        ((f1 >> 21U) & 63U) != 0U) {
        return;
    }
    const u32 slot_u = atomicAdd(a.kd_cnt_io, 1U);
    if (slot_u >= static_cast<u32>(a.imag_cap)) {
        return;
    }
    const int dst_lane = static_cast<int>(slot_u);
    a.kd_t_out[dst_lane] = a.cur_t;
    a.kd_g_out[dst_lane] = g;
    a.kd_dealer_out[dst_lane] = static_cast<u8>((f1 >> 8U) & 3U);

#pragma unroll 1
    for (int f = 0; f < fast::kHotWords; ++f) {
        a.dst.hot[fast::aosoa_idx(dst_lane, fast::kHotWords, f)] =
            a.src.hot[fast::aosoa_idx(g, fast::kHotWords, f)];
    }
#pragma unroll 1
    for (int f = 0; f < 12; ++f) {
        a.dst.pmask[fast::aosoa_idx(dst_lane, 12, f)] = a.src.pmask[fast::aosoa_idx(g, 12, f)];
    }
#pragma unroll 1
    for (int f = 0; f < 16; ++f) {
        a.dst.melds[fast::aosoa_idx(dst_lane, 16, f)] = kEmptyMeld;
    }
    const uint4* const src_deck = reinterpret_cast<const uint4*>(a.src.deck + fast::deck_idx(g, 0));
    uint4* const dst_deck = reinterpret_cast<uint4*>(a.dst.deck + fast::deck_idx(dst_lane, 0));
#pragma unroll
    for (int q = 0; q < fast::kDeckStride / 16; ++q) {
        dst_deck[q] = src_deck[q];
    }
    a.dst.cold[dst_lane] = a.src.cold[g];
}

}  // namespace
}  // namespace mahcu::aivat_detail

namespace mahcu {

void imag_deal_capture_step_async(
    const CudaBatch& src_batch,
    CudaBatch& dst_imag_batch,
    const ImagDealCaptureDesc& desc,
    void* cuda_stream
) {
    if (desc.imag_cap <= 0 || desc.d_kd_cnt_io == nullptr) {
        return;
    }
    if (desc.d_valid_b == nullptr || desc.d_kyoku_done_b == nullptr ||
        desc.d_term_done_b == nullptr || desc.d_kd_t_out == nullptr || desc.d_kd_g_out == nullptr ||
        desc.d_kd_dealer_out == nullptr) {
        throw std::invalid_argument(
            "imag_deal_capture_step_async: required descriptor buffer pointer is null"
        );
    }
    fast::DeviceBatch src_fb{};
    fast::DeviceBatch dst_fb{};
    Tables tables{};
    src_batch.get_fast_device_handles(&src_fb, &tables);
    dst_imag_batch.get_fast_device_handles(&dst_fb, &tables);
    const int capped = (desc.imag_cap < dst_fb.games) ? desc.imag_cap : dst_fb.games;
    const unsigned int blocks = (static_cast<unsigned int>(src_fb.games) + 255U) / 256U;
    if (blocks == 0U || capped <= 0) {
        return;
    }
    auto stream = static_cast<cudaStream_t>(cuda_stream);
    aivat_detail::imag_deal_capture_step_kernel<<<blocks, 256U, 0U, stream>>>({
        src_fb,
        dst_fb,
        desc.d_valid_b,
        desc.d_kyoku_done_b,
        desc.d_term_done_b,
        desc.d_kd_t_out,
        desc.d_kd_g_out,
        desc.d_kd_dealer_out,
        desc.d_kd_cnt_io,
        desc.cur_t,
        capped,
    });
    check_aivat_launch("imag_deal_capture_step_kernel");
    dst_imag_batch.mark_fast_dirty();
}

}  // namespace mahcu
