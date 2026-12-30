#include "v72_search_r34_detail.cuh"

namespace hydra3::v72 {

__global__ void __launch_bounds__(256, 4) v72_r4_fill_root_actions_kernel(
    const std::int32_t* cand_mahcu,
    std::int32_t* actions_out,
    int m_actions,
    int k_worlds
) {
    const int lane = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (lane >= m_actions * k_worlds) {
        return;
    }
    const int m = lane / k_worlds;
    actions_out[lane] = cand_mahcu[m];
}

__global__ void __launch_bounds__(256, 4) v72_r4_extract_roll_done_kernel(
    const mahcu::LaneRolloutMeta* meta,
    std::uint8_t* roll_done_out,
    int lanes
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= lanes) {
        return;
    }
    roll_done_out[g] = (meta[g].done != 0U) ? 1U : 0U;
}

__global__ void __launch_bounds__(128, 6) v72_r4_compact_desc_kernel(R4CompactArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * 4 + warp;
    if (g >= a.lanes) {
        return;
    }
    // Short-circuit terminated or latched lanes BEFORE counting or atomicAdd so all-86/87
    // reset legal masks on finished Oorasu lanes can never overflow cap_cands or corrupt live lanes.
    if ((a.latch_done != nullptr && a.latch_done[g] != 0U) ||
        (a.roll_done != nullptr && a.roll_done[g] != 0U)) {
        if (lane == 0) {
            a.lc_out[g] = 0U;
            a.offsets_out[g] = 0U;
        }
        return;
    }
    const auto* src_u4 = reinterpret_cast<const uint4*>(
        a.dense_desc + static_cast<Sz>(g) * static_cast<Sz>(kMaxAct) * 16U
    );
    const U32 lt_mask = (1U << static_cast<unsigned int>(lane)) - 1U;
    U32 m[4] = {0U, 0U, 0U, 0U};
    U32 c[4] = {0U, 0U, 0U, 0U};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int act = p * 32 + lane;
        const bool ok =
            (act < kMaxAct) && (a.dense_desc[(static_cast<Sz>(g) * kMaxAct + act) * 16U] >= 0);
        m[p] = __ballot_sync(kFullMask, ok);
        c[p] = static_cast<U32>(__popc(m[p]));
    }
    const U32 lc = c[0] + c[1] + c[2] + c[3];
    U32 base = 0U;
    if (lane == 0) {
        base = (lc > 0U) ? atomicAdd(&a.d_tc2[0], lc) : 0U;
        if (a.ev_lens != nullptr) {
            const int ev = a.ev_lens[g];
            if (ev > 0) {
                atomicMax(&a.d_tc2[1], static_cast<U32>(ev));
            }
        }
        if (base + lc > a.cap_cands) {
            a.lc_out[g] = 0U;
            a.offsets_out[g] = 0U;
        } else {
            a.offsets_out[g] = base;
            a.lc_out[g] = static_cast<std::uint8_t>(lc);
        }
    }
    base = __shfl_sync(kFullMask, base, 0);
    if (lc == 0U || base + lc > a.cap_cands) {
        return;
    }
    auto* dst_u4 = reinterpret_cast<uint4*>(a.compact_desc);
    U32 prefix = 0U;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int act = p * 32 + lane;
        if (((m[p] >> static_cast<unsigned int>(lane)) & 1U) != 0U) {
            const U32 idx = base + prefix + static_cast<U32>(__popc(m[p] & lt_mask));
            dst_u4[idx] = src_u4[act];
        }
        prefix += c[p];
    }
}

__global__ void __launch_bounds__(256, 4) v72_r4_pick_actions_kernel(R4PickArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.lanes) {
        return;
    }
    const int n = static_cast<int>(a.lc[g]);
    if (n <= 0) {
        a.acts_out[g] = 0;
        return;
    }
    const U32 off = a.offs[g];
    const float* lg = a.logits + off;
    const std::int8_t* dc_base = a.desc_c + static_cast<Sz>(off) * 16U;
    // Apply continuation portfolio tilt strictly on HERO turns (opponents stay neutral tilt=0!).
    const int eff_tilt =
        (a.policy_tilt != 0 &&
         (a.meta == nullptr || (static_cast<int>(a.meta[g].current_player) & 3) == a.hero_seat))
        ? a.policy_tilt
        : 0;
    int chosen = 0;
    if (a.inv_temp <= 0.0F) {
        float best = lg[0] + r4_tilt_bias(dc_base, eff_tilt);
        for (int i = 1; i < n; ++i) {
            const float sc = lg[i] + r4_tilt_bias(dc_base + static_cast<Sz>(i) * 16U, eff_tilt);
            if (sc > best) {
                best = sc;
                chosen = i;
            }
        }
    } else {
        float mx = (lg[0] + r4_tilt_bias(dc_base, eff_tilt)) * a.inv_temp;
        for (int i = 1; i < n; ++i) {
            const float sc =
                (lg[i] + r4_tilt_bias(dc_base + static_cast<Sz>(i) * 16U, eff_tilt)) * a.inv_temp;
            mx = fmaxf(mx, sc);
        }
        float sm = 0.0F;
        for (int i = 0; i < n; ++i) {
            const float sc =
                (lg[i] + r4_tilt_bias(dc_base + static_cast<Sz>(i) * 16U, eff_tilt)) * a.inv_temp;
            sm += __expf(sc - mx);
        }
        // Hash CRN rollout sampling strictly by canonical (rng_seed, world_idx_orig, ply_idx, seat)
        // so all candidate actions m=0..M-1 sharing world k draw identical opponent stochastic moves.
        const int local_k = (a.k_worlds > 0) ? (g % a.k_worlds) : g;
        const int canon_w = (a.world_idx_orig != nullptr) ? a.world_idx_orig[local_k] : local_k;
        const int seat = (a.meta != nullptr) ? (static_cast<int>(a.meta[g].current_player) & 3) : 0;
        const U64 h = r4_sm64(
            r4_sm64(a.rng_seed) ^
            r4_sm64(static_cast<U64>(canon_w) * static_cast<U64>(0x9E3779B97F4A7C15ULL)) ^
            r4_sm64((static_cast<U64>(a.ply_idx) << 8U) | static_cast<U64>(seat))
        );
        const float u = static_cast<float>(h >> 40U) * (1.0F / 16777216.0F) * sm;
        float acc = 0.0F;
        chosen = n - 1;
        for (int i = 0; i < n; ++i) {
            const float sc =
                (lg[i] + r4_tilt_bias(dc_base + static_cast<Sz>(i) * 16U, eff_tilt)) * a.inv_temp;
            acc += __expf(sc - mx);
            if (u <= acc) {
                chosen = i;
                break;
            }
        }
    }
    a.acts_out[g] = static_cast<std::int32_t>(dc_base[static_cast<Sz>(chosen) * 16U]);
}

__global__ void __launch_bounds__(128, 4) v72_r4_latch_kyoku_end_kernel(R4LatchArgs a) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * 4 + warp;
    if (g >= a.lanes || a.lane_latched[g] != 0U) {
        return;
    }
    const mahcu::LaneRolloutMeta& m = a.roll_meta[g];
    const bool settled = (a.force_all != 0) || (m.done != 0U) ||
        (static_cast<int>(m.round) != a.root_round) || (m.honba != a.root_honba);
    if (!settled) {
        return;
    }
    // 39 * 144 * sizeof(uint16_t) = 11232 bytes = 702 exact 16-byte uint4 vectors per lane.
    constexpr int kPrivVec4 = (kV72PrivWireFloats * 2) / 16;
    const auto* src_u4 = reinterpret_cast<const uint4*>(
        a.roll_priv + static_cast<Sz>(g) * static_cast<Sz>(kV72PrivWireFloats)
    );
    auto* dst_u4 = reinterpret_cast<uint4*>(
        a.latched_priv + static_cast<Sz>(g) * static_cast<Sz>(kV72PrivWireFloats)
    );
    for (int i = lane; i < kPrivVec4; i += 32) {
        dst_u4[i] = src_u4[i];
    }
    if (a.roll_ev != nullptr && a.latched_ev != nullptr && a.roll_evl != nullptr &&
        a.latched_evl != nullptr) {
        const int raw_ev = a.roll_evl[g];
        const int ev_c = (raw_ev < 0) ? 0 : ((raw_ev > kV72MaxEvents) ? kV72MaxEvents : raw_ev);
        const Sz ev_base = static_cast<Sz>(g) * static_cast<Sz>(kV72MaxEvents);
        for (int t = lane; t < ev_c; t += 32) {
            a.latched_ev[ev_base + static_cast<Sz>(t)] = a.roll_ev[ev_base + static_cast<Sz>(t)];
        }
        if (lane == 0) {
            a.latched_evl[g] = ev_c;
            if (ev_c > 0 && a.latch_stats2 != nullptr) {
                atomicMax(&a.latch_stats2[1], static_cast<U32>(ev_c));
            }
        }
    }
    if (lane == 0) {
        a.latched_meta[g] = m;
        a.lane_latched[g] = 1U;
        if (a.latch_stats2 != nullptr) {
            atomicAdd(&a.latch_stats2[0], 1U);
        }
    }
}

__global__ void __launch_bounds__(256, 4) v72_r4_eval_leaf_utility_kernel(R4LeafArgs a) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= a.lanes) {
        return;
    }
    const mahcu::LaneRolloutMeta& m = a.meta[g];
    if (m.done != 0U) {
        const Scores4 sc{m.scores[0], m.scores[1], m.scores[2], m.scores[3]};
        const U32 iw = static_cast<U32>(m.init_wind[0] & 3U) |
            (static_cast<U32>(m.init_wind[1] & 3U) << 8U) |
            (static_cast<U32>(m.init_wind[2] & 3U) << 16U) |
            (static_cast<U32>(m.init_wind[3] & 3U) << 24U);
        const int rk = compute_rank_s4(sc, iw, a.hero_seat & 3);
        a.leaf_util_out[g] = rank_util_payoff(rk, a.payoff);
        return;
    }
    const int cur = static_cast<int>(m.current_player) & 3;
    const int rel = ((a.hero_seat & 3) - cur + 4) & 3;
    const float* l4 = a.rank4_logits + (static_cast<Sz>(g) * 4U + static_cast<Sz>(rel)) * 4U;
    const float mx = fmaxf(fmaxf(l4[0], l4[1]), fmaxf(l4[2], l4[3]));
    const float e0 = __expf(l4[0] - mx);
    const float e1 = __expf(l4[1] - mx);
    const float e2 = __expf(l4[2] - mx);
    const float e3 = __expf(l4[3] - mx);
    const float inv = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
    a.leaf_util_out[g] =
        inv * (e0 * a.payoff.u[0] + e1 * a.payoff.u[1] + e2 * a.payoff.u[2] + e3 * a.payoff.u[3]);
}

}  // namespace hydra3::v72
