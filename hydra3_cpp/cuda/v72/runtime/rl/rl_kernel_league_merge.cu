#include "rl_internal.cuh"

namespace hydra3::v72::rl {

struct RlLeagueMergeSliceArgs {
    RlLeagueMergeArgs base{};
    const U32* opp_offsets_opt = nullptr;  // [B - slice_start] when trailing-slice league active
    int slice_start = 0;  // leading [0 .. slice_start - 1] lanes are guaranteed 4x-self (255)
};

// Phase-4 Heterogeneous Per-Seat League: merges seat-specific executed opponent actions,
// candidate indices, and behavior log-probabilities, and marks live-actor hero turns.
__global__ void __launch_bounds__(256, 4) v72_rl_league_merge_kernel(RlLeagueMergeSliceArgs ka) {
    const RlLeagueMergeArgs& a = ka.base;
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.games) {
        return;
    }
    const U32 off = a.offsets[g];
    const int lc = static_cast<int>(a.lc[g]);
    if (g < ka.slice_start) {
        if (a.pass_idx == 0) {
            if (a.hero_mask_out != nullptr) {
                a.hero_mask_out[g] = 1U;
            }
            if (a.beh_logp_io != nullptr && a.actor_logp != nullptr &&
                a.beh_logp_io != a.actor_logp) {
                for (int k = 0; k < lc; ++k) {
                    a.beh_logp_io[off + static_cast<U32>(k)] =
                        a.actor_logp[off + static_cast<U32>(k)];
                }
            }
        }
        return;
    }
    const int cur = static_cast<int>(a.meta_pre[g].current_player) & 3;
    const int hero = g & 3;
    const int seat_m = (cur == hero)
        ? 255
        : static_cast<int>(a.opp_seat_model[static_cast<Sz>(g) * 4U + static_cast<Sz>(cur)]);
    if (a.pass_idx == 0) {
        if (a.hero_mask_out != nullptr) {
            a.hero_mask_out[g] = (seat_m == 255) ? 1U : 0U;
        }
        if (seat_m == 255 && a.beh_logp_io != nullptr && a.actor_logp != nullptr &&
            a.beh_logp_io != a.actor_logp) {
            for (int k = 0; k < lc; ++k) {
                a.beh_logp_io[off + static_cast<U32>(k)] = a.actor_logp[off + static_cast<U32>(k)];
            }
        }
    }
    if (seat_m == a.model_idx) {
        const int sg = g - ka.slice_start;
        if (a.actions_io != nullptr && a.opp_actions != nullptr) {
            a.actions_io[g] = a.opp_actions[sg];
        }
        if (a.chosen_idx_io != nullptr && a.opp_chosen_idx != nullptr) {
            a.chosen_idx_io[g] = a.opp_chosen_idx[sg];
        }
        if (a.beh_logp_io != nullptr && a.opp_logp != nullptr) {
            const U32 opp_off = (ka.opp_offsets_opt != nullptr) ? ka.opp_offsets_opt[sg] : off;
            for (int k = 0; k < lc; ++k) {
                a.beh_logp_io[off + static_cast<U32>(k)] =
                    a.opp_logp[opp_off + static_cast<U32>(k)];
            }
        }
    }
}

void launch_v72_rl_league_merge_slice(
    const RlLeagueMergeArgs& a,
    const U32* opp_offsets_opt,
    int slice_start,
    cudaStream_t stream
) {
    if (a.games <= 0) {
        return;
    }
    v72_rl_league_merge_kernel<<<
        static_cast<unsigned int>((a.games + 255) / 256),
        256U,
        0U,
        stream>>>({a, opp_offsets_opt, slice_start});
    ck(cudaGetLastError(), "v72_rl_league_merge");
}

}  // namespace hydra3::v72::rl

namespace hydra3::v72 {

void launch_v72_rl_league_merge(const RlLeagueMergeArgs& a, cudaStream_t stream) {
    rl::launch_v72_rl_league_merge_slice(a, nullptr, 0, stream);
}

}  // namespace hydra3::v72
