#pragma once

namespace hydra3::tpu_host {
using namespace mahcu;

namespace vr2_detail {

inline void philox4x32_round_cpu(u32& c0, u32& c1, u32& c2, u32& c3, u32 k0, u32 k1) noexcept {
    constexpr u64 kMul0 = 0xD2511F53ULL;
    constexpr u64 kMul1 = 0xCD9E8D57ULL;
    const u64 p0 = kMul0 * static_cast<u64>(c0);
    const u64 p1 = kMul1 * static_cast<u64>(c2);
    const u32 hi0 = static_cast<u32>(p0 >> 32U);
    const u32 lo0 = static_cast<u32>(p0);
    const u32 hi1 = static_cast<u32>(p1 >> 32U);
    const u32 lo1 = static_cast<u32>(p1);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
}

inline void philox4x32_10_cpu(u32 c0, u32 c1, u32 c2, u32 c3, u32 k0, u32 k1, u32 out[4]) noexcept {
    constexpr u32 kWeyl0 = 0x9E3779B9U;
    constexpr u32 kWeyl1 = 0xBB67AE85U;
    for (int r = 0; r < 10; ++r) {
        philox4x32_round_cpu(c0, c1, c2, c3, k0, k1);
        k0 += kWeyl0;
        k1 += kWeyl1;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

inline bool is_valid_opening_deal_state(const State& s) noexcept {
    return !s.terminated && s.round.round_step == 0 && s.round.target < 0 &&
        s.players.discard_counts[0] == 0 && s.players.discard_counts[1] == 0 &&
        s.players.discard_counts[2] == 0 && s.players.discard_counts[3] == 0;
}

// Exact 1:1 CPU port of mahcu/cuda/aivat_kernels.cu::imag_deal_reshuffle_kernel:
// generates an i.i.d. Philox-4x32-10 136-tile opening deal while keeping all pre-deal match
// context (score, order_points, init_wind, seat_wind, round, round_limit, dealer, honba,
// kyotaku, dummy_count, per_seat_queues) bit-identical to `real_st`.
inline void reshuffle_opening_deal_state(
    const Tables& tables,
    const RuleConfig& rules,
    const State& real_st,
    u64 rng_seed,
    u64 rng_step,
    int lane_id,
    u32 draw_idx_m,
    State& out_st,
    bool antithetic = false
) noexcept {
    // When antithetic=true and draw_idx_m >= 1, pair (2j-1, 2j) share eff_m = ((m-1)>>1)+1 and the
    // odd replica applies exact 68 in-place swaps swap(wall[i], wall[i+68]) for i=0..67, giving
    // strictly disjoint starting hands + dora indicators ({8,9} U [83..135] vs {76,77} U [15..67])
    // while preserving exact 136-tile multiset and per_seat_queues=1 parity with CUDA.
    const bool use_anti = antithetic && (draw_idx_m >= 1U);
    const u32 eff_m = use_anti ? (((draw_idx_m - 1U) >> 1U) + 1U) : draw_idx_m;
    const bool do_anti_swap = use_anti && (((draw_idx_m - 1U) & 1U) != 0U);

    i8 wall[kPhysicalTiles];
    for (int id = 0; id < kPhysicalTiles; ++id) {
        wall[id] = static_cast<i8>(tile_from_id(id));
    }
    const u64 mixed_key = mix_u64(rng_seed ^ mix_u64(rng_step ^ 0xA0761D6478BD642FULL));
    const u32 k0 = static_cast<u32>(mixed_key);
    const u32 k1 = static_cast<u32>(mixed_key >> 32U);
    const u32 c3_step = static_cast<u32>(rng_step);
    u32 rbuf[4] = {};
    u32 blk_idx = 0U;
    int rpos = 4;
    for (int i = kPhysicalTiles - 1; i > 0; --i) {
        if (rpos == 4) {
            philox4x32_10_cpu(static_cast<u32>(lane_id), eff_m, blk_idx, c3_step, k0, k1, rbuf);
            ++blk_idx;
            rpos = 0;
        }
        const u32 r = rbuf[rpos++];
        const u32 other = static_cast<u32>((static_cast<u64>(r) * static_cast<u64>(i + 1)) >> 32U);
        const i8 tmp = wall[i];
        wall[i] = wall[other];
        wall[other] = tmp;
    }
    if (do_anti_swap) {
        constexpr int kHalf = kPhysicalTiles / 2;
        for (int i = 0; i < kHalf; ++i) {
            std::swap(wall[i], wall[i + kHalf]);
        }
    }

    PreparedRound prepared{};
    prepare_round_assets_from_faces(tables, rules, wall, prepared);

    reset_state(out_st);
    out_st.current_player = real_st.round.dealer;
    out_st.round.dealer = real_st.round.dealer;
    out_st.round.round = real_st.round.round;
    out_st.round.round_limit = real_st.round.round_limit;
    out_st.round.honba = real_st.round.honba;
    out_st.round.kyotaku = real_st.round.kyotaku;
    out_st.round.dummy_count = real_st.round.dummy_count;
    out_st.round.per_seat_queues = real_st.round.per_seat_queues;
    for (int p = 0; p < kPlayers; ++p) {
        out_st.round.score[p] = real_st.round.score[p];
        out_st.round.order_points[p] = real_st.round.order_points[p];
        out_st.round.init_wind[p] = real_st.round.init_wind[p];
        out_st.round.seat_wind[p] = real_st.round.seat_wind[p];
    }
    init_round_from_prepared<false>(tables, out_st, prepared, rules);
}

}  // namespace vr2_detail
}  // namespace hydra3::tpu_host
