// Clean-room 100% GPU Epsilon-Prism v760 state/event tokenizer kernels.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "epsilon_obs_parse_tokens_detail.cuh"
#include "ext/epsilon_prism_common.cuh"
#include "ext/mortal_v4_common.cuh"
#include "mahcu/action.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"

namespace hydra3::ext::epsilon_detail {
namespace {

__global__ void __launch_bounds__(64, 4) eps_parse_state_tokens_kernel(EpsParseAndStateArgs a) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= a.active_b)
        return;
    const int tid = static_cast<int>(threadIdx.x);
    const int g = a.buf.active_lanes[b];

    __shared__ ObsWorkSmem sm;
    if (tid < 34) {
        sm.cur_wait[tid] = 0U;
        sm.cur_ukeire[tid] = 0U;
        for (int r = 0; r < 4; ++r) {
            sm.pon_raw_idx[r][tid] = 0xFFU;
            sm.pon_meld_slot[r][tid] = 0xFFU;
            sm.pon_called_tile[r][tid] = 0xFFU;
            sm.pon_src[r][tid] = -1;
            sm.pon_aka_src[r][tid] = 0U;
            sm.safety[r][tid] = 0U;
        }
    }
    if (tid < 4) {
        sm.riichi_raw[tid] = -1;
        sm.riichi_pos[tid] = -1;
        sm.last_disc_pos[tid] = -1;
        sm.disc_cnt[tid] = 0U;
        sm.meld_cnt_p[tid] = 0U;
        sm.kan_cnt_p[tid] = 0U;
        sm.open_yakuhai[tid] = 0U;
        sm.open_suit_mask[tid] = 0U;
        sm.open_has_term[tid] = 0U;
        sm.open_has_chi[tid] = 0U;
        sm.open_dora[tid] = 0U;
        sm.nagashi_ok[tid] = 1U;
        sm.menzen_p[tid] = 1U;
        sm.riichi_lvl[tid] = 0U;
    }
    __syncthreads();
    if (tid == 0) {
        EpsParseScratch scratch{};
        eps_parse_events_into_smem(a, b, g, sm, scratch);
        eps_parse_write_tokens(a, b, sm, scratch);
    }
    __syncthreads();
    eps_parse_write_tile_event_tokens(a, b, tid, sm);
}

}  // namespace

void launch_epsilon_parse_state(const EpsParseAndStateArgs& a, cudaStream_t stream) {
    if (a.active_b <= 0)
        return;
    eps_parse_state_tokens_kernel<<<static_cast<unsigned int>(a.active_b), 64U, 0U, stream>>>(a);
    ck(cudaGetLastError(), "eps parse_state launch");
}

}  // namespace hydra3::ext::epsilon_detail
