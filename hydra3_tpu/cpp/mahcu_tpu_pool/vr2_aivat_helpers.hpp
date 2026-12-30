#pragma once

namespace hydra3::tpu_host {
using namespace mahcu;

namespace vr2_detail {

// Compute base visible counts (4 hands + unclaimed rivers + 4 melds, excluding dora indicators)
// and per-player full face counts (hand + melds) in one linear pass.
inline void compute_vis_and_full(
    const State& s,
    int vis_base[kTileTypes],
    int p_full[kPlayers][kTileTypes]
) noexcept {
    std::memset(vis_base, 0, static_cast<std::size_t>(kTileTypes) * sizeof(int));
    for (int p = 0; p < kPlayers; ++p) {
        for (int f = 0; f < kTileTypes; ++f) {
            const int hc = static_cast<int>(s.players.hand[p][f]);
            vis_base[f] += hc;
            p_full[p][f] = hc;
        }
        const int dc = std::min(static_cast<int>(s.players.discard_counts[p]), kMaxRiverTiles);
        for (int i = 0; i < dc; ++i) {
            const u16 rv = s.players.river[p][i];
            if (rv != kEmptyRiver && !river_is_called_away(rv)) {
                const int rt = river_tile(rv);
                if (rt >= 0 && rt < kTileTypesWithRed) {
                    ++vis_base[to_tile_type(rt)];
                }
            }
        }
        const int mc = std::min(static_cast<int>(s.players.meld_counts[p]), kMaxMelds);
        for (int m = 0; m < mc; ++m) {
            const u16 mw = s.players.melds[p][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            const int tgt = meld_target_type(mw);
            if (meld_is_chi(mw)) {
                const int lo = tgt - chi_index(meld_action(mw));
                for (int k = 0; k < 3; ++k) {
                    if (lo + k >= 0 && lo + k < kTileTypes) {
                        ++vis_base[lo + k];
                        ++p_full[p][lo + k];
                    }
                }
            } else if (tgt >= 0 && tgt < kTileTypes) {
                const int add = meld_is_kan(mw) ? 4 : 3;
                vis_base[tgt] += add;
                p_full[p][tgt] += add;
            }
        }
    }
}

// Exact 1:1 CPU port of mahcu/cuda/aivat_kernels.cu::aivat_pre_action_ura_kernel across all 4 seats.
// Returns true iff av4[0..3].accum was updated.
inline bool aivat_pre_action_ura_4p(
    const State& s,
    u32 deal,
    int act,
    AivatLaneState av4[4],
    const AivatV28Config* v28_cfg = nullptr,
    float (*v28_delta)[kAivat28Channels] = nullptr
) noexcept {
    if (act != kActionTsumo && act != kActionRon) {
        return false;
    }
    if (s.terminated || s.legal_action_mask[act] == 0U) {
        return false;
    }
    const int actor = static_cast<int>(s.current_player) & 3;
    if (!s.players.riichi[actor]) {
        return false;
    }
    const bool is_first_ron =
        (!s.pending_winners[0] && !s.pending_winners[1] && !s.pending_winners[2] &&
         !s.pending_winners[3]);
    const u32 deal_key = make_deal_key(s, deal);
    const u8 actor_bit = static_cast<u8>(1U << static_cast<u32>(actor));
    const u8 ura_mask0 = (av4[0].last_ura_deal_key == deal_key) ? av4[0].pad0 : 0U;
    if ((ura_mask0 & actor_bit) != 0U) {
        return false;
    }

    // No-ura ruleset guard (enable_ura_dora == false sets ura_dora_indicators[d] = -1),
    // matching CUDA MAHCU-U4 (mahcu/cuda/aivat_kernels.cu) for exact zero AIVAT bias.
    const bool no_ura = (s.round.ura_dora_indicators[0] < 0);
    const bool robbing = s.round.kan_declared;
    const i32 exact_fu = s.players.fu[actor][kWinCurrentTile];
    if (no_ura || robbing || exact_fu <= 0) {
        for (int hero = 0; hero < kPlayers; ++hero) {
            const u8 um = (av4[hero].last_ura_deal_key == deal_key) ? av4[hero].pad0 : 0U;
            av4[hero].pad0 = static_cast<u8>(um | actor_bit);
            av4[hero].last_ura_deal_key = deal_key;
        }
        return false;
    }

    const int n_kan_doras = clamp_int(static_cast<int>(s.round.n_kan_doras), 0, 4);
    const int n_dora = std::min(1 + n_kan_doras, kMaxDoraIndicators);
    const bool is_tsumo = (act == kActionTsumo);
    const int last_p = static_cast<int>(s.round.last_player);
    const int tgt_seat = is_tsumo ? actor : ((last_p >= 0 && last_p < 4) ? last_p : actor);
    const int win_t37 =
        is_tsumo ? static_cast<int>(s.round.last_draw) : static_cast<int>(s.round.target);
    const int win_f = (win_t37 >= 0 && win_t37 < kTileTypesWithRed) ? to_tile_type(win_t37) : -1;

    int vis_base[kTileTypes];
    int p_full[kPlayers][kTileTypes];
    compute_vis_and_full(s, vis_base, p_full);
    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(s.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            ++vis_base[to_tile_type(di)];
        }
    }

    int b[5] = {};
    for (int ind_f = 0; ind_f < kTileTypes; ++ind_f) {
        const int u = 4 - vis_base[ind_f];
        if (u <= 0) {
            continue;
        }
        const int df = dora_next_face(ind_f);
        int wc = p_full[actor][df];
        if (!is_tsumo && df == win_f) {
            ++wc;
        }
        const int bucket = clamp_int(wc, 0, 4);
        b[bucket] += u;
    }
    const int tot = b[0] + b[1] + b[2] + b[3] + b[4];
    if (tot < n_dora) {
        return false;
    }

    float dp[6][17] = {};
    float nxt[6][17] = {};
    dp[0][0] = 1.0F;
    for (int w = 0; w <= 4; ++w) {
        std::memset(nxt, 0, sizeof(nxt));
        const int bw = b[w];
        for (int d = 0; d <= n_dora; ++d) {
            for (int k = 0; k < 17; ++k) {
                const float cur = dp[d][k];
                if (cur <= 0.0F) {
                    continue;
                }
                const int max_c = std::min(bw, n_dora - d);
                for (int c = 0; c <= max_c; ++c) {
                    const int nk = std::min(k + c * w, 16);
                    nxt[d + c][nk] += cur * binom_f32(bw, c);
                }
            }
        }
        std::memcpy(dp, nxt, sizeof(dp));
    }
    const float denom = binom_f32(tot, n_dora);
    if (denom <= 0.0F) {
        return false;
    }

    int obs_k_raw = 0;
    for (int d = 0; d < n_dora; ++d) {
        const int ui = static_cast<int>(s.round.ura_dora_indicators[d]);
        if (ui >= 0 && ui < kTileTypesWithRed) {
            const int df = dora_next_face(to_tile_type(ui));
            obs_k_raw += p_full[actor][df] + ((!is_tsumo && df == win_f) ? 1 : 0);
        }
    }
    const int obs_k = std::min(obs_k_raw, 16);

    int han0 = s.players.fan[actor][kWinCurrentTile] - obs_k_raw +
        (s.players.double_riichi[actor] ? 1 : 0) + (s.players.ippatsu[actor] ? 1 : 0);
    if (is_tsumo) {
        han0 += (s.round.can_after_kan ? 1 : 0) +
            ((s.round.is_haitei && !s.round.can_after_kan) ? 1 : 0);
    } else {
        han0 += s.round.is_haitei ? 1 : 0;
    }
    if (han0 < 1) {
        han0 = 1;
    }

    const int oya = static_cast<int>(s.round.dealer) & 3;
    const int eff_honba = (is_tsumo || is_first_ron) ? static_cast<int>(s.round.honba) : 0;
    const int eff_kyotaku = (is_tsumo || is_first_ron) ? static_cast<int>(s.round.kyotaku) : 0;

    float exp7[4] = {};
    float expm[4] = {};
    float expp[4] = {};
    float obs7[4] = {};
    float obsm[4] = {};
    float obsp[4] = {};
    float exp_v28[4] = {};
    float obs_v28[4] = {};
    const bool do_v28 = (v28_cfg != nullptr && v28_delta != nullptr);
    const int round_i = static_cast<int>(s.round.round);
    const int next_honba = (actor == oya) ? (static_cast<int>(s.round.honba) + 1) : 0;
    for (int k = 0; k < 17; ++k) {
        const float pk = dp[n_dora][k] / denom;
        if (pk <= 0.0F && k != obs_k) {
            continue;
        }
        const int bp = yaku_score(han0 + k, exact_fu, false);
        i32 sc_k[4];
        apply_win_sc100_cpu(s.round.score, actor, tgt_seat, oya, eff_honba, eff_kyotaku, bp, sc_k);
        for (int hero = 0; hero < kPlayers; ++hero) {
            const Util3 uk =
                eval_score_util_cpu(sc_k, s.round.init_wind, round_i, oya, actor == oya, hero);
            exp7[hero] += pk * uk.u7d;
            expm[hero] += pk * uk.umr;
            expp[hero] += pk * uk.upl;
            if (k == obs_k) {
                obs7[hero] = uk.u7d;
                obsm[hero] = uk.umr;
                obsp[hero] = uk.upl;
            }
        }
        if (do_v28) {
            float u_v28[4];
            eval_v28_post_win_u4(
                sc_k,
                s.round.init_wind,
                round_i,
                oya,
                actor == oya,
                next_honba,
                0,
                *v28_cfg,
                u_v28
            );
            for (int hero = 0; hero < kPlayers; ++hero) {
                exp_v28[hero] += pk * u_v28[hero];
                if (k == obs_k) {
                    obs_v28[hero] = u_v28[hero];
                }
            }
        }
    }
    for (int hero = 0; hero < kPlayers; ++hero) {
        av4[hero].accum[kAivatUra7d] += (exp7[hero] - obs7[hero]);
        av4[hero].accum[kAivatUraMr] += (expm[hero] - obsm[hero]);
        av4[hero].accum[kAivatUraPl] += (expp[hero] - obsp[hero]);
        if (do_v28) {
            v28_delta[hero][kAivat28UraUtil] += (exp_v28[hero] - obs_v28[hero]);
        }
        const u8 um = (av4[hero].last_ura_deal_key == deal_key) ? av4[hero].pad0 : 0U;
        av4[hero].pad0 = static_cast<u8>(um | actor_bit);
        av4[hero].last_ura_deal_key = deal_key;
    }
    return true;
}

// Per-lane bit-exact cache for eval_score_util_cpu and optional H3Grp2Mlp V_grp + Jacobian.
// Keyed on (score[4], init_wind[4], round, oya, honba, kyotaku, u4_bits[4][4], vgrp_gen) so
// redeals (Kyuushu/honba bumps), riichi sticks (kyotaku), multi-utility A4 u4 switches, and
// H3GRP2 reloads never return stale cached values.
struct alignas(64) AivatScoreUtilCache {
    i32 score[4] = {};
    i32 honba = -1;
    i8 init_wind[4] = {};
    i8 round = -1;
    i8 oya = -1;
    i8 kyotaku = -1;
    u8 valid = 0U;
    u32 u4_bits[4][4] = {};
    u32 vgrp_gen = 0U;
    Util3 base_u[4] = {};
    float lev[4] = {};
    float base_vgrp[4] = {};
    float lev_vgrp[4] = {};
};

inline u64 pack_can_win_mask34(const bool cw[kTileTypes]) noexcept {
    static_assert(sizeof(bool) == 1U && kTileTypes == 34);
    u64 w0 = 0ULL;
    u64 w1 = 0ULL;
    u64 w2 = 0ULL;
    u64 w3 = 0ULL;
    u16 w4 = 0U;
    std::memcpy(&w0, cw + 0, 8U);
    std::memcpy(&w1, cw + 8, 8U);
    std::memcpy(&w2, cw + 16, 8U);
    std::memcpy(&w3, cw + 24, 8U);
    std::memcpy(&w4, cw + 32, 2U);
    if ((w0 | w1 | w2 | w3 | static_cast<u64>(w4)) == 0ULL) {
        return 0ULL;
    }
    u64 m = 0ULL;
    for (int f = 0; f < kTileTypes; ++f) {
        if (cw[f]) {
            m |= (1ULL << static_cast<u32>(f));
        }
    }
    return m;
}

inline void unpack_dp32_arrays(ShDp32 d, u32 o0[5], u32 o1[5]) noexcept {
    for (int s = 0; s <= 4; ++s) {
        const u32 sh = static_cast<u32>(s * 6);
        o0[s] = (d.w0 >> sh) & 0x3FU;
        o1[s] = (d.w1 >> sh) & 0x3FU;
    }
}

template <int kTarget>
inline int combine_packed_fixed_cpu(const u32 o0[5], const u32 o1[5], u32 packed) noexcept {
    static_assert(kTarget >= 0 && kTarget <= 4, "kTarget out of range");
    u32 s0 = 0U;
    u32 s1 = (packed >> 8U) & 3U;
    const u32 c0a = o1[kTarget];
    const u32 c0b = o0[kTarget] + s1;
    u32 best = c0a < c0b ? c0a : c0b;
    for (int k = 1; k <= kTarget; ++k) {
        s0 += (packed >> static_cast<u32>((k - 1) * 2)) & 3U;
        s1 += (packed >> static_cast<u32>((4 + k) * 2)) & 3U;
        const int idx = kTarget - k;
        const u32 ca = o1[idx] + s0;
        const u32 cb = o0[idx] + s1;
        const u32 c = ca < cb ? ca : cb;
        best = c < best ? c : best;
    }
    return static_cast<int>(best);
}

}  // namespace vr2_detail
}  // namespace hydra3::tpu_host
