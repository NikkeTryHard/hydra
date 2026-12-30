// Pre-action exact hypergeometric Ura-Dora AIVAT kernel and launcher.
#include <cuda_runtime.h>

#include "../aivat_launch.hpp"
#include "../fast_state.hpp"
#include "basic_detail.cuh"
#include "config_detail.cuh"
#include "mahcu/aivat.hpp"
#include "visible_detail.cuh"

namespace mahcu::aivat_detail {
namespace {

// Fused 4-seat post-step Tier-0++ AIVAT kernel (1 warp/game, STACK: 0 on sm_90a & sm_120a).
// Computes seat-independent visible counts, pre/post-draw shanten, kan-dora pool, and exact
// MahJax yaku+fu scoring ONCE per game and updates all 4 seat-major AivatLaneState slots
// bit-identically to calling aivat_observe_post_step_kernel 4 times.

struct AivatPreUraArgs {
    fast::DeviceBatch batch;
    const i32* actions;
    AivatLaneState* states;
};

__device__ __forceinline__ float binom_f32(int n, int r) noexcept {
    if (r < 0 || r > n)
        return 0.0F;
    float v = 1.0F;
    for (int i = 1; i <= r; ++i) {
        v = v * static_cast<float>(n - r + i) / static_cast<float>(i);
    }
    return v;
}

// Pre-action exact hypergeometric Ura-Dora AIVAT (wakes only on ~0.3% of ticks when a riichi
// player is declaring kActionTsumo or kActionRon with pending_winners == 0!).
// Uses exact ColdMeta fan/fu (minus obs_k_raw ura hits -> strictly G^- measurable, zero leakage!)
// so pinfu 20 fu, chiitoi 25 fu, ankou 40+ fu, and yakuman are scored bit-identically to MahJax.
__global__ void __launch_bounds__(kBlockThreads, 4) aivat_pre_action_ura_kernel(AivatPreUraArgs a) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_in_blk;
    if (g >= a.batch.games)
        return;

    const i32 act = a.actions[g];
    if (act != kActionTsumo && act != kActionRon)
        return;

    const u32 rp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
    if (((rp >> 28U) & 1U) != 0U)
        return;

    const u32 m2 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask2)];
    if (((m2 >> static_cast<u32>(act - 64)) & 1U) == 0U)
        return;  // illegal win action guard

    const u32 f0 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags0)];
    const u32 f1 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
    const int actor = static_cast<int>((f1 >> 8U) & 3U);
    if (((f0 >> static_cast<u32>(actor)) & 1U) == 0U)
        return;  // not in riichi
    const bool is_first_ron = (((f1 >> 4U) & 0xFU) == 0U);

    const fast::ColdMeta& cm = a.batch.cold[g];
    AivatLaneState& av = a.states[g];
    const u32 deal_key = (cm.deal << 8U) | (static_cast<u32>(cm.round) & 0xFFU);
    const u8 actor_bit = static_cast<u8>(1U << static_cast<u32>(actor));
    const u8 ura_mask = (av.last_ura_deal_key == deal_key) ? av.pad0 : 0U;
    if ((ura_mask & actor_bit) != 0U)
        return;  // already scored this winner in this kyoku

    // No-ura ruleset guard (enable_ura_dora == false sets ura_dora_indicators[d] = -1):
    // ura-dora does not exist, so skip DP completely to preserve exact zero AIVAT bias.
    if (cm.ura_dora_indicators[0] < 0) {
        if (lane == 0) {
            av.pad0 = static_cast<u8>(ura_mask | actor_bit);
            av.last_ura_deal_key = deal_key;
        }
        return;
    }

    // Skip ultra-rare Chankan (robbing added kan) where pre-kan dora count can differ (G^- safe).
    const bool robbing = ((f1 >> 28U) & 1U) != 0U;
    if (robbing) {
        if (lane == 0) {
            av.pad0 = static_cast<u8>(ura_mask | actor_bit);
            av.last_ura_deal_key = deal_key;
        }
        return;
    }

    // Exact MahJax fu: 0 indicates Yakuman (ura dora adds 0 points -> exp - obs == 0 identically).
    const i32 exact_fu = cm.fu[actor][0];
    if (exact_fu <= 0) {
        if (lane == 0) {
            av.pad0 = static_cast<u8>(ura_mask | actor_bit);
            av.last_ura_deal_key = deal_key;
        }
        return;
    }

    const u32 dm = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kDiscAndMeta)];
    const int n_kan_doras = static_cast<int>((rp >> 24U) & 7U);
    const int n_dora =
        (1 + n_kan_doras <= kMaxDoraIndicators) ? (1 + n_kan_doras) : kMaxDoraIndicators;
    const bool is_tsumo = (act == kActionTsumo);
    const int last_p = static_cast<int>((f1 >> 12U) & 7U) - 1;
    const int tgt_seat = is_tsumo ? actor : ((last_p >= 0 && last_p < 4) ? last_p : actor);
    const int win_t37 = is_tsumo ? (static_cast<int>((f1 >> 15U) & 63U) - 1)
                                 : (static_cast<int>((f1 >> 21U) & 63U) - 1);
    const int win_f = (win_t37 >= 0) ? to_tile_type(win_t37) : -1;

    // Count buckets b0..b4 in scalar registers (STACK: 0!)
    int bl0 = 0, bl1 = 0, bl2 = 0, bl3 = 0, bl4 = 0;
    auto accum_face = [&](int ind_f) {
        const int u = 4 - compute_visible_face_cnt(a.batch, cm, g, dm, n_dora, ind_f);
        if (u <= 0)
            return;
        const int df = dora_next_face(ind_f);
        int wc = player_full_face_cnt(a.batch, g, actor, df);
        if (!is_tsumo && df == win_f)
            ++wc;
        if (wc <= 0)
            bl0 += u;
        else if (wc == 1)
            bl1 += u;
        else if (wc == 2)
            bl2 += u;
        else if (wc == 3)
            bl3 += u;
        else
            bl4 += u;
    };
    accum_face(lane);
    if (lane < 2)
        accum_face(32 + lane);

    const int b0 = warp_sum_i32(bl0);
    const int b1 = warp_sum_i32(bl1);
    const int b2 = warp_sum_i32(bl2);
    const int b3 = warp_sum_i32(bl3);
    const int b4 = warp_sum_i32(bl4);
    const int tot = b0 + b1 + b2 + b3 + b4;
    if (lane != 0 || tot < n_dora)
        return;

    // Lane 0 runs exact hypergeometric DP over 5 buckets using shared memory per warp (STACK: 0!)
    __shared__ float s_dp[kWarpsPerBlock][6][17];
    __shared__ float s_nxt[kWarpsPerBlock][6][17];
    for (int d = 0; d <= n_dora; ++d) {
        for (int k = 0; k < 17; ++k)
            s_dp[warp_in_blk][d][k] = 0.0F;
    }
    s_dp[warp_in_blk][0][0] = 1.0F;
    for (int w = 0; w <= 4; ++w) {
        for (int d = 0; d <= n_dora; ++d) {
            for (int k = 0; k < 17; ++k)
                s_nxt[warp_in_blk][d][k] = 0.0F;
        }
        const int bw = (w == 0) ? b0 : ((w == 1) ? b1 : ((w == 2) ? b2 : ((w == 3) ? b3 : b4)));
        for (int d = 0; d <= n_dora; ++d) {
            for (int k = 0; k < 17; ++k) {
                const float cur = s_dp[warp_in_blk][d][k];
                if (cur <= 0.0F)
                    continue;
                const int max_c = (bw < (n_dora - d)) ? bw : (n_dora - d);
                for (int c = 0; c <= max_c; ++c) {
                    const int nk = (k + c * w < 16) ? (k + c * w) : 16;
                    s_nxt[warp_in_blk][d + c][nk] += cur * binom_f32(bw, c);
                }
            }
        }
        for (int d = 0; d <= n_dora; ++d) {
            for (int k = 0; k < 17; ++k)
                s_dp[warp_in_blk][d][k] = s_nxt[warp_in_blk][d][k];
        }
    }
    const float denom = binom_f32(tot, n_dora);
    if (denom <= 0.0F)
        return;

    int obs_k_raw = 0;
    for (int d = 0; d < n_dora; ++d) {
        const int ui = static_cast<int>(cm.ura_dora_indicators[d]);
        if (ui >= 0) {
            const int df = dora_next_face(to_tile_type(ui));
            obs_k_raw +=
                player_full_face_cnt(a.batch, g, actor, df) + ((!is_tsumo && df == win_f) ? 1 : 0);
        }
    }
    const int obs_k = (obs_k_raw > 16) ? 16 : obs_k_raw;

    // Recover exact pre-ura fan = cm.fan[actor][0] - obs_k_raw + situational yaku (zero leakage!)
    const bool actor_dr = ((f0 >> static_cast<u32>(8 + actor)) & 1U) != 0U;
    const bool actor_ip = ((f0 >> static_cast<u32>(12 + actor)) & 1U) != 0U;
    const bool after_kan = ((f1 >> 29U) & 1U) != 0U;
    const bool is_haitei = ((f1 >> 30U) & 1U) != 0U;
    int han0 = cm.fan[actor][0] - obs_k_raw + (actor_dr ? 1 : 0) + (actor_ip ? 1 : 0);
    if (is_tsumo) {
        han0 += (after_kan ? 1 : 0) + ((is_haitei && !after_kan) ? 1 : 0);
    } else {
        han0 += is_haitei ? 1 : 0;
    }
    if (han0 < 1)
        han0 = 1;

    const int oya = static_cast<int>((f1 >> 10U) & 3U);
    const int hero = static_cast<int>(av.hero_seat & 3U);
    const Sc4 sc100{cm.score[0], cm.score[1], cm.score[2], cm.score[3]};
    const Sc4 iw4{
        static_cast<int>(cm.init_wind[0]),
        static_cast<int>(cm.init_wind[1]),
        static_cast<int>(cm.init_wind[2]),
        static_cast<int>(cm.init_wind[3])
    };

    float exp7 = 0.0F, expm = 0.0F, expp = 0.0F;
    float obs7 = 0.0F, obsm = 0.0F, obsp = 0.0F;
    for (int k = 0; k < 17; ++k) {
        const float pk = s_dp[warp_in_blk][n_dora][k] / denom;
        if (pk <= 0.0F && k != obs_k)
            continue;
        const int bp = yaku_score(han0 + k, exact_fu, false);
        const int eff_honba = (is_tsumo || is_first_ron) ? cm.honba : 0;
        const int eff_kyotaku = (is_tsumo || is_first_ron) ? static_cast<int>(cm.kyotaku) : 0;
        const Sc4 sc_k = apply_win_sc100(sc100, actor, tgt_seat, oya, eff_honba, eff_kyotaku, bp);
        const Util3 uk =
            eval_score_util_gpu(sc_k, iw4, static_cast<int>(cm.round), oya, actor == oya, hero);
        exp7 += pk * uk.u7d;
        expm += pk * uk.umr;
        expp += pk * uk.upl;
        if (k == obs_k) {
            obs7 = uk.u7d;
            obsm = uk.umr;
            obsp = uk.upl;
        }
    }
    av.accum[kAivatUra7d] += (exp7 - obs7);
    av.accum[kAivatUraMr] += (expm - obsm);
    av.accum[kAivatUraPl] += (expp - obsp);
    av.pad0 = static_cast<u8>(ura_mask | actor_bit);
    av.last_ura_deal_key = deal_key;
}

}  // namespace

void launch_aivat_pre_action_ura(
    fast::DeviceBatch batch,
    const i32* d_actions,
    AivatLaneState* d_states,
    cudaStream_t stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(batch.games) + static_cast<unsigned int>(kWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kWarpsPerBlock);
    if (blocks == 0U)
        return;
    aivat_pre_action_ura_kernel<<<blocks, kBlockThreads, 0U, stream>>>(
        {batch, d_actions, d_states}
    );
}

}  // namespace mahcu::aivat_detail
