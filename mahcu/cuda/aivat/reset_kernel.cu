// AIVAT lane-state reset kernel and launcher.
#include <cuda_runtime.h>

#include "../aivat_launch.hpp"
#include "../fast_state.hpp"
#include "config_detail.cuh"
#include "mahcu/aivat.hpp"

namespace mahcu::aivat_detail {
namespace {

struct AivatResetArgs {
    AivatLaneState* states;
    const u8* hero_seats_opt;
    int games;
};

__global__ void __launch_bounds__(256, 4) aivat_reset_kernel(AivatResetArgs a) {
    const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= a.games)
        return;
    AivatLaneState st{};
    st.last_deal_key = 0xFFFFFFFFU;
    st.last_draw_key = 0xFFFFFFFFU;
    st.last_ura_deal_key = 0xFFFFFFFFU;
    st.last_n_kan_doras = 0U;
    st.hero_seat =
        (a.hero_seats_opt != nullptr) ? (a.hero_seats_opt[g] & 3U) : static_cast<u8>(g & 3);
    a.states[g] = st;
}

}  // namespace

void launch_aivat_reset(
    AivatLaneState* d_states,
    const u8* d_hero_seats_opt,
    int games,
    cudaStream_t stream
) {
    const unsigned int blocks = (static_cast<unsigned int>(games) + 255U) / 256U;
    if (blocks == 0U)
        return;
    aivat_reset_kernel<<<blocks, 256U, 0U, stream>>>({d_states, d_hero_seats_opt, games});
}

}  // namespace mahcu::aivat_detail
