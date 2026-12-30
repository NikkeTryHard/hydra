#include "ddp_internal.cuh"

namespace hydra3::v72::ddp {

__global__ void __launch_bounds__(256, 4) v72_ddp_league_merge_kernel(DdpLeagueMergeSliceArgs ka) {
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

void launch_v72_ddp_league_merge_slice(
    const RlLeagueMergeArgs& a,
    const U32* opp_offsets_opt,
    int slice_start,
    cudaStream_t stream
) {
    if (a.games <= 0) {
        return;
    }
    v72_ddp_league_merge_kernel<<<
        static_cast<unsigned int>((a.games + 255) / 256),
        256U,
        0U,
        stream>>>({a, opp_offsets_opt, slice_start});
    ck(cudaGetLastError(), "ddp league merge");
}

V72ForwardInput make_ddp_league_slice_fwd_input(
    const V72ForwardInput& fin_a,
    int slice_start,
    int slice_len,
    int tc_opp,
    Sz ev_s,
    const std::int8_t* opp_desc_c,
    const std::uint16_t* opp_cand_feat_c,
    const U32* opp_offsets,
    bool actor_is_v73
) noexcept {
    V72ForwardInput fin_opp = fin_a;
    const Sz s0 = static_cast<Sz>(slice_start);
    fin_opp.batch = slice_len;
    fin_opp.total_cands = tc_opp;
    fin_opp.tokens_bf16 = fin_a.tokens_bf16 + s0 * static_cast<Sz>(kV72PublicWireFloats);
    if (fin_a.tok_ext_bf16 != nullptr) {
        fin_opp.tok_ext_bf16 =
            fin_a.tok_ext_bf16 + s0 * static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
    }
    if (fin_a.events_u32 != nullptr) {
        fin_opp.events_u32 = fin_a.events_u32 + s0 * ev_s;
    }
    if (fin_a.event_lens != nullptr) {
        fin_opp.event_lens = fin_a.event_lens + s0;
    }
    if (fin_a.cd1_row_sums_4 != nullptr) {
        fin_opp.cd1_row_sums_4 = fin_a.cd1_row_sums_4 + s0 * 4U;
    }
    if (fin_a.cd1_col_sums_37 != nullptr) {
        fin_opp.cd1_col_sums_37 = fin_a.cd1_col_sums_37 + s0 * 37U;
    }
    fin_opp.desc_i8 = opp_desc_c;
    fin_opp.cand_feat_bf16 = (actor_is_v73 && opp_cand_feat_c != nullptr)
        ? reinterpret_cast<const Bf16*>(opp_cand_feat_c)
        : nullptr;
    fin_opp.offsets = opp_offsets;
    fin_opp.legal_count = fin_a.legal_count + s0;
    fin_opp.skip_value_head = true;
    fin_opp.skip_belief_heads = true;
    fin_opp.skip_q_pub_head = true;
    return fin_opp;
}

}  // namespace hydra3::v72::ddp
