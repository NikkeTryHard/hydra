// Exact analytical deal-in table kernels and launcher over K worlds.
#include <cuda_runtime.h>

#include <cstdint>

#include "../detail/swar_helpers.cuh"
#include "../fast_state.hpp"
#include "../search_primitives_launch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/search_primitives.hpp"
#include "mahcu/yaku.hpp"
#include "primitives_detail.cuh"

namespace mahcu::cuda_detail {
namespace {

struct DealInArgs {
    int hero_seat = 0;
    int num_worlds = 0;
    bool enable_kiriage_mangan = false;
    bool use_red_fives = true;
    bool enable_ura_dora = true;
    bool enable_single_double_yakuman = false;
    bool allow_double_ron = true;
    bool enable_triple_ron_abort = true;
    bool enable_special_abortive_draw = true;
    bool multi_ron_all_honba = false;
    bool oorasu_enabled = false;
    float payoff0 = 1.0F;
    float payoff1 = 0.5F;
    float payoff2 = 0.0F;
    float payoff3 = -1.5F;
    DealInTable34* out = nullptr;
};

struct DealInShared {
    i8 dora[kSearchBlock][2][kTileTypes];
    i8 hand37[kSearchBlock][kHand37Stride];
    u16 melds[kSearchBlock][kMaxMelds];
    u16 opp_pts100[kSearchBlock][3][kTileTypes];
    u16 opp_pts100_red5[kSearchBlock][3][3];
};

struct DealInScores4 {
    i32 s0 = 0;
    i32 s1 = 0;
    i32 s2 = 0;
    i32 s3 = 0;
};

__device__ __forceinline__ i32 di_get_s4(DealInScores4 s, int idx) noexcept {
    return (idx == 0) ? s.s0 : ((idx == 1) ? s.s1 : ((idx == 2) ? s.s2 : s.s3));
}

__device__ __forceinline__ void di_add_s4(DealInScores4& s, int idx, i32 dv) noexcept {
    if (idx == 0) {
        s.s0 += dv;
    } else if (idx == 1) {
        s.s1 += dv;
    } else if (idx == 2) {
        s.s2 += dv;
    } else {
        s.s3 += dv;
    }
}

__device__ __forceinline__ int di_get_iw4(u32 iw_pack, int idx) noexcept {
    return static_cast<int>((iw_pack >> static_cast<u32>((idx & 3) * 8)) & 3U);
}

__device__ __forceinline__ int di_compute_rank_s4(
    DealInScores4 sc,
    u32 iw_pack,
    int target
) noexcept {
    const i32 st = di_get_s4(sc, target);
    const int wt = di_get_iw4(iw_pack, target);
    int rk = 0;
    if (target != 0 && (sc.s0 > st || (sc.s0 == st && di_get_iw4(iw_pack, 0) < wt))) {
        ++rk;
    }
    if (target != 1 && (sc.s1 > st || (sc.s1 == st && di_get_iw4(iw_pack, 1) < wt))) {
        ++rk;
    }
    if (target != 2 && (sc.s2 > st || (sc.s2 == st && di_get_iw4(iw_pack, 2) < wt))) {
        ++rk;
    }
    if (target != 3 && (sc.s3 > st || (sc.s3 == st && di_get_iw4(iw_pack, 3) < wt))) {
        ++rk;
    }
    return rk;
}

__device__ __forceinline__ bool di_oorasu_game_ends_s4(
    DealInScores4 sc,
    u32 iw_pack,
    int dealer,
    int round_num,
    bool dealer_continues
) noexcept {
    if (sc.s0 < 0 || sc.s1 < 0 || sc.s2 < 0 || sc.s3 < 0) {
        return true;
    }
    if (round_num < 7) {
        return false;
    }
    if (round_num >= 11 && !dealer_continues) {
        return true;
    }
    if (dealer_continues) {
        return (
            di_compute_rank_s4(sc, iw_pack, dealer) == 0 && di_get_s4(sc, dealer) >= kTargetScore
        );
    }
    const i32 mx01 = (sc.s0 > sc.s1) ? sc.s0 : sc.s1;
    const i32 mx23 = (sc.s2 > sc.s3) ? sc.s2 : sc.s3;
    const i32 mx = (mx01 > mx23) ? mx01 : mx23;
    return (mx >= kTargetScore);
}

__device__ __forceinline__ float di_rank_payoff(int rk, const DealInArgs& a) noexcept {
    if (rk <= 0) {
        return a.payoff0;
    }
    if (rk == 1) {
        return a.payoff1;
    }
    if (rk == 2) {
        return a.payoff2;
    }
    return a.payoff3;
}

__global__ void __launch_bounds__(
    kSearchBlock,
    2
) compute_analytical_dealin_table_kernel(fast::DeviceBatch batch, Tables tables, DealInArgs args) {
    __shared__ DealInShared sh;
    const int tid = static_cast<int>(threadIdx.x);
    const int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= args.num_worlds || k >= batch.games) {
        return;
    }

    const int hero = args.hero_seat & 3;
    const fast::ColdMeta& cm = batch.cold[k];
    const u32 f0 = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kFlags0)];
    const u32 f1 = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kFlags1)];
    const u32 hi_word = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHiMasksAndYaku)];
    const int dealer = static_cast<int>((f1 >> 10U) & 3U);
    const u32 rp_di = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kRoundPack)];
    const int next_ix_di = static_cast<int>(static_cast<i8>(rp_di & 0xFFU));
    const int last_ix_di = static_cast<int>(static_cast<i8>((rp_di >> 8U) & 0xFFU));
    const bool is_haitei = (((f1 >> 30U) & 1U) != 0U) || (next_ix_di < last_ix_di);
    const int prev_wind = static_cast<int>(cm.round) / kPlayers;

    // Build omote (slot 0) and omote+ura (slot 1) dora tables in shared memory.
    i8* const dora0 = sh.dora[tid][0];
    i8* const dora1 = sh.dora[tid][1];
#pragma unroll
    for (int t = 0; t < kTileTypes; ++t) {
        dora0[t] = 0;
        dora1[t] = 0;
    }
#pragma unroll
    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        const int ind = static_cast<int>(cm.dora_indicators[i]);
        if (ind >= 0) {
            dora0[dora_of_indicator(to_tile_type(ind))] += 1;
        }
        const int ura = static_cast<int>(cm.ura_dora_indicators[i]);
        if (ura >= 0 && args.enable_ura_dora) {
            dora1[dora_of_indicator(to_tile_type(ura))] += 1;
        }
    }
#pragma unroll
    for (int t = 0; t < kTileTypes; ++t) {
        dora1[t] = static_cast<i8>(dora1[t] + dora0[t]);
    }

    // Track per-opponent Ron wait masks in 3 registers (ZERO local arrays, ZERO init overhead!).
    u64 opp_ron_mask0 = 0ULL;
    u64 opp_ron_mask1 = 0ULL;
    u64 opp_ron_mask2 = 0ULL;
    u32 joint_tenpai_mask = 0U;
    DealInTable34* const out = args.out;

    // Evaluate each relative opponent (1=shimo, 2=toimen, 3=kami).
#pragma unroll 1
    for (int rel = 1; rel <= 3; ++rel) {
        const int opp = (hero + rel) & 3;
        const u32 cw_lo = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kCanWinLo0 + opp)];
        const u32 cw_hi = (hi_word >> static_cast<u32>(opp * 2)) & 3U;
        u64 cw = static_cast<u64>(cw_lo) | (static_cast<u64>(cw_hi) << 32U);
        if (cw != 0ULL) {
            // Furiten opponents are still legally tenpai at exhaustive draw (Ryukyoku).
            joint_tenpai_mask |= (1U << static_cast<u32>(rel - 1));
        }
        const bool furiten =
            (((f0 >> static_cast<u32>(16 + opp)) | (f0 >> static_cast<u32>(20 + opp))) & 1U) != 0U;
        if (furiten || cw == 0ULL) {
            continue;
        }
        atomicAdd(&out->tenpai_opp_worlds[rel - 1], 1U);

        const u32 hm = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandM0 + opp)];
        const u32 hp = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandP0 + opp)];
        const u32 hs = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandS0 + opp)];
        const u32 hz = batch.hot[fast::aosoa_idx(k, fast::kHotWords, fast::kHandZ0 + opp)];
        const int n_meld = static_cast<int>((hz >> 24U) & 7U);
        const bool rii = ((f0 >> static_cast<u32>(opp)) & 1U) != 0U;
        const bool dbl_rii = ((f0 >> static_cast<u32>(8 + opp)) & 1U) != 0U;
        const bool ippatsu = (((f0 >> static_cast<u32>(12 + opp)) & 1U) != 0U) && rii;
        const int opp_wind = static_cast<int>(cm.seat_wind[opp]);
        const bool opp_is_dlr = (opp == dealer);

        i8* const h37 = sh.hand37[tid];
        expand_hand37_local(h37, hm, hp, hs, hz);
        u16* const melds = sh.melds[tid];
#pragma unroll
        for (int m = 0; m < kMaxMelds; ++m) {
            melds[m] = batch.melds[fast::aosoa_idx(k, 16, opp * kMaxMelds + m)];
        }

        // Loop strictly over active wait bits (typically 1..3 bits!).
        u64 rest = cw;
        while (rest != 0ULL) {
            const int t = __ffsll(static_cast<long long>(rest)) - 1;
            rest &= rest - 1ULL;
            if (t < 0 || t >= kTileTypes) {
                continue;
            }
            const YakuValue yv = yaku_evaluate(
                tables,
                h37,
                melds,
                n_meld,
                t,
                rii,
                /*is_ron=*/true,
                prev_wind,
                opp_wind,
                rii ? dora1 : dora0,
                args.use_red_fives,
                nullptr,
                args.enable_single_double_yakuman
            );
            const bool has_yaku = yv.has_yaku || is_haitei;
            if (!has_yaku) {
                continue;
            }
            const bool is_yak = (yv.has_yaku && yv.fu == 0);
            i32 fan = yv.fan;
            const i32 fu = is_yak ? 0 : ((yv.fu > 0) ? yv.fu : 30);
            if (!is_yak) {
                fan += (ippatsu ? 1 : 0) + (dbl_rii ? 1 : 0) + (is_haitei ? 1 : 0);
            }
            const i32 pts100 =
                win_score(yaku_score(fan, fu, args.enable_kiriage_mangan), opp_is_dlr);
            const float pts = static_cast<float>(pts100 * 100);
            const u64 bit = 1ULL << static_cast<u32>(t);
            if (rel == 1) {
                opp_ron_mask0 |= bit;
            } else if (rel == 2) {
                opp_ron_mask1 |= bit;
            } else {
                opp_ron_mask2 |= bit;
            }
            sh.opp_pts100[tid][rel - 1][t] = static_cast<u16>(pts100);
            atomicAdd(&out->opp_ron_prob[t][rel - 1], 1.0F);
            atomicAdd(&out->opp_ron_pts[t][rel - 1], pts);
            atomicAdd(&out->expected_ron_pts[t], pts);

            const int s_red = suit_of_red5_face(t);
            if (s_red >= 0) {
                const i32 fan_red = is_yak ? fan : (fan + (args.use_red_fives ? 1 : 0));
                const i32 pts100_red =
                    win_score(yaku_score(fan_red, fu, args.enable_kiriage_mangan), opp_is_dlr);
                const float pts_red = static_cast<float>(pts100_red * 100);
                sh.opp_pts100_red5[tid][rel - 1][s_red] = static_cast<u16>(pts100_red);
                atomicAdd(&out->opp_ron_pts_red5[s_red][rel - 1], pts_red);
                atomicAdd(&out->expected_ron_pts_red5[s_red], pts_red);
            }
        }
    }

    const u32 jt_m = joint_tenpai_mask & 7U;
    atomicAdd(&out->joint_tenpai_mask_worlds[jt_m], 1U);

    const DealInScores4 base_sc{cm.score[0], cm.score[1], cm.score[2], cm.score[3]};
    const u32 iw_pack = static_cast<u32>(cm.init_wind[0] & 3) |
        (static_cast<u32>(cm.init_wind[1] & 3) << 8U) |
        (static_cast<u32>(cm.init_wind[2] & 3) << 16U) |
        (static_cast<u32>(cm.init_wind[3] & 3) << 24U);
    const int round_num = static_cast<int>(cm.round);
    const i32 kyo100 = static_cast<i32>(cm.kyotaku) * kRiichiBetScore;
    const i32 honba100 = static_cast<i32>(cm.honba) * kHonbaScore;

    auto eval_world_ron = [&](int t, bool use_red5, int s_red, bool& ends_out, float& tu_out) {
        const u64 bit = 1ULL << static_cast<u32>(t);
        const bool r0 = (opp_ron_mask0 & bit) != 0ULL;
        const bool r1 = (opp_ron_mask1 & bit) != 0ULL;
        const bool r2 = (opp_ron_mask2 & bit) != 0ULL;
        const int n_win = (r0 ? 1 : 0) + (r1 ? 1 : 0) + (r2 ? 1 : 0);
        if (n_win >= 3 && args.allow_double_ron && args.enable_special_abortive_draw &&
            args.enable_triple_ron_abort) {
            // Sanchahou (triple-ron abortive draw): scores unchanged, dealer repeats (non-terminal).
            ends_out = false;
            tu_out = di_rank_payoff(di_compute_rank_s4(base_sc, iw_pack, hero), args);
            return;
        }
        DealInScores4 sc = base_sc;
        bool first_ron = true;
        bool dealer_won = false;
        for (int r = 0; r < 3; ++r) {
            const bool won = (r == 0) ? r0 : ((r == 1) ? r1 : r2);
            if (!won) {
                continue;
            }
            const int opp = (hero + 1 + r) & 3;
            const i32 p100 = static_cast<i32>(
                (use_red5 && s_red >= 0) ? sh.opp_pts100_red5[tid][r][s_red]
                                         : sh.opp_pts100[tid][r][t]
            );
            const i32 hb = (first_ron || args.multi_ron_all_honba) ? honba100 : 0;
            const i32 pay = p100 + hb;
            di_add_s4(sc, hero, -pay);
            di_add_s4(sc, opp, pay + (first_ron ? kyo100 : 0));
            if (opp == dealer) {
                dealer_won = true;
            }
            first_ron = false;
            if (!args.allow_double_ron) {
                break;  // Head-bump: only closest counter-clockwise opponent collects.
            }
        }
        ends_out = di_oorasu_game_ends_s4(sc, iw_pack, dealer, round_num, dealer_won);
        tu_out = di_rank_payoff(di_compute_rank_s4(sc, iw_pack, hero), args);
    };

    // Record P(at least one opponent Rons face t), conditional-Haitei Ron counts,
    // and exact per-world Oorasu terminal/continuation placement utilities!
    u64 hit = opp_ron_mask0 | opp_ron_mask1 | opp_ron_mask2;
    while (hit != 0ULL) {
        const int t = __ffsll(static_cast<long long>(hit)) - 1;
        hit &= hit - 1ULL;
        if (t < 0 || t >= kTileTypes) {
            continue;
        }
        atomicAdd(&out->deal_in_prob[t], 1.0F);
        // Temporarily store Ron-world counts here; finalize_dealin_table_kernel subtracts from
        // joint_tenpai_mask_worlds[m] to produce exact no-Ron conditional counts in O(1)!
        atomicAdd(&out->cond_no_ron_tenpai_mask_worlds[t][jt_m], 1U);
        if (args.oorasu_enabled) {
            bool ends = false;
            float tu = 0.0F;
            eval_world_ron(t, false, -1, ends, tu);
            if (ends) {
                atomicAdd(&out->oorasu_ron_term_util_sum[t], tu);
                atomicAdd(&out->oorasu_ron_term_worlds[t], 1U);
            } else {
                atomicAdd(&out->oorasu_ron_cont_util_sum[t], tu);
                atomicAdd(&out->oorasu_ron_cont_worlds[t], 1U);
            }
            const int s_red = suit_of_red5_face(t);
            if (s_red >= 0) {
                bool ends_r = false;
                float tu_r = 0.0F;
                eval_world_ron(t, true, s_red, ends_r, tu_r);
                if (ends_r) {
                    atomicAdd(&out->oorasu_ron_term_util_sum_red5[s_red], tu_r);
                    atomicAdd(&out->oorasu_ron_term_worlds_red5[s_red], 1U);
                } else {
                    atomicAdd(&out->oorasu_ron_cont_util_sum_red5[s_red], tu_r);
                    atomicAdd(&out->oorasu_ron_cont_worlds_red5[s_red], 1U);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(
    64,
    1
) finalize_dealin_table_kernel(DealInTable34* out, int num_worlds, bool oorasu_enabled) {
    const int t = static_cast<int>(threadIdx.x);
    if (t == 0) {
        out->world_count = static_cast<std::uint32_t>(num_worlds > 0 ? num_worlds : 0);
        out->oorasu_per_world_valid = (oorasu_enabled && num_worlds > 0) ? 1U : 0U;
    }
    if (t >= kTileTypes || num_worlds <= 0) {
        return;
    }
    const float inv_k = 1.0F / static_cast<float>(num_worlds);
    const float any_hits = out->deal_in_prob[t];
    out->deal_in_prob[t] = any_hits * inv_k;
    out->expected_ron_pts[t] = (any_hits > 0.0F) ? (out->expected_ron_pts[t] / any_hits) : 0.0F;
    const int s_red = suit_of_red5_face(t);
    if (s_red >= 0) {
        out->expected_ron_pts_red5[s_red] =
            (any_hits > 0.0F) ? (out->expected_ron_pts_red5[s_red] / any_hits) : 0.0F;
    }
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        const float opp_hits = out->opp_ron_prob[t][r];
        out->opp_ron_prob[t][r] = opp_hits * inv_k;
        out->opp_ron_pts[t][r] = (opp_hits > 0.0F) ? (out->opp_ron_pts[t][r] / opp_hits) : 0.0F;
        if (s_red >= 0) {
            out->opp_ron_pts_red5[s_red][r] =
                (opp_hits > 0.0F) ? (out->opp_ron_pts_red5[s_red][r] / opp_hits) : 0.0F;
        }
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const std::uint32_t tot_m = out->joint_tenpai_mask_worlds[m];
        const std::uint32_t ron_m = out->cond_no_ron_tenpai_mask_worlds[t][m];
        out->cond_no_ron_tenpai_mask_worlds[t][m] = (tot_m >= ron_m) ? (tot_m - ron_m) : 0U;
    }
}

}  // namespace

void launch_compute_analytical_dealin_table(
    const fast::DeviceBatch& batch,
    const Tables& tables,
    int hero_seat,
    int num_worlds,
    const RuleConfig& rules,
    DealInTable34* d_out,
    cudaStream_t stream,
    const OorasuDealInSpec* oorasu_opt
) {
    if (num_worlds <= 0 || d_out == nullptr) {
        return;
    }
    (void)cudaMemsetAsync(d_out, 0, sizeof(DealInTable34), stream);
    const unsigned int blocks =
        static_cast<unsigned int>((num_worlds + kSearchBlock - 1) / kSearchBlock);
    const bool oo_en = (oorasu_opt != nullptr && oorasu_opt->enabled);
    const DealInArgs args{
        hero_seat,
        num_worlds,
        rules.enable_kiriage_mangan,
        rules.use_red_fives,
        rules.enable_ura_dora,
        rules.enable_single_double_yakuman,
        rules.allow_double_ron,
        rules.enable_triple_ron_abort,
        rules.enable_special_abortive_draw,
        rules.multi_ron_all_honba,
        oo_en,
        oo_en ? oorasu_opt->payoff[0] : 1.0F,
        oo_en ? oorasu_opt->payoff[1] : 0.5F,
        oo_en ? oorasu_opt->payoff[2] : 0.0F,
        oo_en ? oorasu_opt->payoff[3] : -1.5F,
        d_out
    };
    compute_analytical_dealin_table_kernel<<<
        blocks,
        static_cast<unsigned int>(kSearchBlock),
        0U,
        stream>>>(batch, tables, args);
    finalize_dealin_table_kernel<<<1U, 64U, 0U, stream>>>(d_out, num_worlds, oo_en);
}

}  // namespace mahcu::cuda_detail
