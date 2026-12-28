#pragma once
// Persistent dynamic work-stealing C++23 MahCu TPU host pool (Architecture 1B).
// Features:
//   - Independent splitmix64 per-game seeds (Commit-A wall correlation fix) +
//     crn_round_wall_key=true + fused_riichi=true.
//   - Cross-kyoku CRN fork cloning (Commit-E P0.1: identical pair_seed_base per pair).
//   - 2-cohort ping-pong slabs (page-aligned, compact 8,909 B/game Arch-1B layout,
//     static max_TC = 16 * B_cohort with zero silent truncation).
//   - Dynamic work-stealing across persistent adaptive spin-then-park atomic generation workers.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "h3grp2_mlp.hpp"
#include "mahcu/aivat.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu_tpu_wire.hpp"
#include "mahcu_tpu_wire_packed.hpp"

namespace hydra3::tpu_host {

using namespace mahcu;

inline constexpr int kAivat28Channels = 28;

// VR-3 AIVAT-28 strictly zero-mean analytical channels (sign convention: E[V] - V(obs)).
// Prunes the 4 collinear 7d/Mr duplicates from legacy 20 -> 16 base channels (0..15) and adds
// 12 O(37) analytical channels (16..27) covering red-5 draw luck, shanten-neutral dora/ukeire/
// wait-width upgrades, defensive genbutsu/suji replenishment vs active Riichi, and opening-deal
// ukeire, optionally priced & Jacobian-scaled by H3Grp2Mlp under each seat's active A4 u4.
enum Aivat28Channel : int {
    kAivat28UraUtil = 0,
    kAivat28OwnTsumoUtil = 1,
    kAivat28OppTsumoUtil = 2,
    kAivat28OwnImp1 = 3,
    kAivat28OwnImp2 = 4,
    kAivat28OwnImp3 = 5,
    kAivat28OppImp1 = 6,
    kAivat28OppImp2 = 7,
    kAivat28OwnForcedDi = 8,
    kAivat28OppForcedToSelf = 9,
    kAivat28OppForcedToOther = 10,
    kAivat28OwnDrawnDanger = 11,
    kAivat28OppDrawnChance = 12,
    kAivat28KanDora = 13,
    kAivat28DealShanten = 14,
    kAivat28DealDora = 15,
    kAivat28OwnRed5 = 16,
    kAivat28OppRed5 = 17,
    kAivat28OwnDoraKeep = 18,
    kAivat28OppDoraKeep = 19,
    kAivat28OwnUkeireImp = 20,
    kAivat28OppUkeireImp = 21,
    kAivat28OwnWaitWidth = 22,
    kAivat28OppWaitWidth = 23,
    kAivat28OwnSafeDraw = 24,
    kAivat28OppSafeDraw = 25,
    kAivat28OwnSujiSafeDraw = 26,
    kAivat28DealUkeire = 27,
};

inline u64 splitmix64(u64 x) noexcept {
    x += static_cast<u64>(0x9E3779B97F4A7C15ULL);
    x = (x ^ (x >> 30U)) * static_cast<u64>(0xBF58476D1CE4E5B9ULL);
    x = (x ^ (x >> 27U)) * static_cast<u64>(0x94D049BB133111EBULL);
    return x ^ (x >> 31U);
}

inline u64 derive_game_seed(
    u64 base_seed,
    int rank,
    int cohort,
    int game_idx,
    u64 gen_idx
) noexcept {
    const u64 k = (static_cast<u64>(rank) << 48U) ^ (static_cast<u64>(cohort) << 40U) ^
        (static_cast<u64>(game_idx) << 16U) ^ gen_idx;
    return splitmix64(base_seed ^ splitmix64(k));
}

// Verified TPU-1 contract (fixed in 12047994): ds4_pts emits raw 100-pt MahCu score deltas
// matching scores4 (Python multiplies by SCORE_UNIT_PTS = 100.0 for 1-pt units).
inline constexpr bool kDs4PtsRawPoints = false;
inline constexpr float kDs4PtsUnitPts = 100.0F;

namespace vr2_detail {

inline int compute_live_wall(const State& s) noexcept {
    return clamp_int(
        static_cast<int>(s.round.next_deck_ix) - static_cast<int>(s.round.last_deck_ix) + 1,
        0,
        70
    );
}

// Exact parity with CUDA v72_rl_trainer.cu:417 / v72_ddp.cu:436 (TPU-DEF-1):
// post_live_wall > pre_live_wall catches rare kyoku boundaries even if (round, honba) repeat.
inline bool detect_kyoku_boundary(
    bool term_done,
    int pre_round,
    int pre_honba,
    int pre_live_wall,
    int post_round,
    int post_honba,
    int post_live_wall
) noexcept {
    return term_done || (post_round != pre_round) || (post_honba != pre_honba) ||
        (post_live_wall > pre_live_wall);
}

// Convert a live linear-wall State (per_seat_queues == 0) into call-resilient per-seat draw queues
// when cloning into a counterfactual fork cohort (exact parity with mahcu/cuda/search_primitives.cu).
inline void enable_per_seat_queues_on_state(
    const Tables& tables,
    const RuleConfig& rules,
    State& s
) noexcept {
    if (s.terminated || s.round.per_seat_queues != 0U) {
        return;
    }
    const int next_ix = static_cast<int>(s.round.next_deck_ix);
    if (next_ix < kDeadWallTiles - 1 || next_ix > kFirstDrawIndex) {
        return;
    }
    for (int ix = next_ix + 1; ix <= kFirstDrawIndex; ++ix) {
        s.round.deck[ix] = static_cast<i8>(kDrawnDeckSentinel);
    }
    const int d = kFirstDrawIndex - next_ix;
    const int dealer = static_cast<int>(s.round.dealer) & 3;
    for (int p = 0; p < kPlayers; ++p) {
        const int rel = (p - dealer) & 3;
        s.round.seat_draw_cnt[p] = static_cast<u8>((d - rel + 3) >> 2);
    }
    s.round.per_seat_queues = 1U;

    // If claims are pending after a discard, refresh next_drawer's kWinNextDraw yaku lookahead
    // whenever an earlier call shifted phase so peek_seat_draw_ix != linear next_ix.
    if (s.round.target >= 0 && !s.round.kan_declared && s.round.last_player >= 0) {
        const int next_drawer = next_seat(static_cast<int>(s.round.last_player));
        const int new_next_ix = peek_seat_draw_ix(
            s.round.deck,
            s.round.seat_draw_cnt,
            dealer,
            next_drawer,
            static_cast<int>(s.round.last_deck_ix)
        );
        if (new_next_ix != next_ix) {
            const int new_next_tile = static_cast<int>(s.round.deck[new_next_ix]);
            const int new_next_type = (new_next_tile >= 0 && new_next_tile < kTileTypesWithRed)
                ? to_tile_type(new_next_tile)
                : -1;
            if (new_next_type >= 0 && s.players.can_win[next_drawer][new_next_type] != 0) {
                i8 state_indicators[kMaxDoraIndicators];
                i8 state_ura[kMaxDoraIndicators];
                dora_indicators_for_state(s, state_indicators, state_ura);
                i8 tsumo_rows[2][kTileTypes] = {};
                dora_rows(rules, state_indicators, state_ura, tsumo_rows);
                i8 tsumo_dora[kTileTypes];
                select_dora(tsumo_rows, s.players.riichi[next_drawer] != 0, tsumo_dora);
                const YakuValue tsumo =
                    judge_hand(tables, s, rules, next_drawer, false, new_next_tile, tsumo_dora);
                s.players.has_yaku[next_drawer][kWinNextDraw] = tsumo.has_yaku ? 1 : 0;
                s.players.fan[next_drawer][kWinNextDraw] = tsumo.fan;
                s.players.fu[next_drawer][kWinNextDraw] = tsumo.fu;
            } else {
                s.players.has_yaku[next_drawer][kWinNextDraw] = 0;
                s.players.fan[next_drawer][kWinNextDraw] = 0;
                s.players.fu[next_drawer][kWinNextDraw] = 0;
            }
        }
    }
}

inline int dora_next_face(int f34) noexcept {
    if (f34 < 27) {
        const int s = f34 / 9;
        const int r = f34 - s * 9;
        return s * 9 + ((r == 8) ? 0 : (r + 1));
    }
    if (f34 < 31) {
        return 27 + ((f34 == 30) ? 0 : (f34 - 26));
    }
    return 31 + ((f34 == 33) ? 0 : (f34 - 30));
}

struct Util3 {
    float u7d;
    float umr;
    float upl;
};

inline int rem_dealer_turns(int next_r, int iw_p) noexcept {
    if (next_r >= 8) {
        return 0;
    }
    const int rem_r = 8 - next_r;
    const int offset = (iw_p - (next_r & 3)) & 3;
    return (rem_r >> 2) + ((offset < (rem_r & 3)) ? 1 : 0);
}

inline Util3 eval_score_util_cpu(
    const i32 sc[4],
    const i8 iw[4],
    int round_idx,
    int oya,
    bool dealer_cont,
    int hero
) noexcept {
    const bool tobi = (sc[0] < 0) || (sc[1] < 0) || (sc[2] < 0) || (sc[3] < 0);
    int best_sc = sc[0];
    for (int p = 1; p < 4; ++p) {
        if (sc[p] > best_sc) {
            best_sc = sc[p];
        }
    }
    const int sh = sc[hero];
    const int ih = static_cast<int>(iw[hero]);
    const int so = sc[oya];
    const int io = static_cast<int>(iw[oya]);
    int hero_rk = 0;
    int oya_rk = 0;
    for (int p = 0; p < 4; ++p) {
        const int sp = sc[p];
        const int ip = static_cast<int>(iw[p]);
        if (sp > sh || (sp == sh && ip < ih)) {
            ++hero_rk;
        }
        if (sp > so || (sp == so && ip < io)) {
            ++oya_rk;
        }
    }

    const bool final_r = (round_idx >= 7);
    const bool deal_pass = (!dealer_cont) || (oya_rk == 0);
    const bool ended =
        tobi || (round_idx >= 11 && !dealer_cont) || (final_r && deal_pass && best_sc >= 300);

    if (ended) {
        const float u7 =
            (hero_rk == 0) ? 90.0F : ((hero_rk == 1) ? 45.0F : ((hero_rk == 2) ? 0.0F : -135.0F));
        const float um = static_cast<float>(hero_rk + 1);
        const float up = (hero_rk == 0)
            ? 0.75F
            : ((hero_rk == 1) ? (5.0F / 12.0F)
                              : ((hero_rk == 2) ? (-1.0F / 12.0F) : (-13.0F / 12.0F)));
        return {u7, um, up};
    }

    const int next_r = dealer_cont ? round_idx : (round_idx + 1);
    const float rem = std::fmax(1.0F, static_cast<float>(8 - next_r));
    const float inv_sig = 1.0F / (44.0F * std::sqrt(rem));
    const float eff_h = static_cast<float>(sh + 14 * rem_dealer_turns(next_r, ih));
    float p0 = 1.0F;
    float p1 = 0.0F;
    float p2 = 0.0F;
    float p3 = 0.0F;
    for (int q = 0; q < 4; ++q) {
        if (q == hero) {
            continue;
        }
        const int iq = static_cast<int>(iw[q]);
        const float eff_q = static_cast<float>(sc[q] + 14 * rem_dealer_turns(next_r, iq));
        const float z = (eff_q - eff_h) * inv_sig + ((iq < ih) ? 0.015F : -0.015F);
        const float p_behind = 1.0F / (1.0F + std::exp(-z));
        const float p_ahead = 1.0F - p_behind;
        p3 = p3 * p_ahead + p2 * p_behind;
        p2 = p2 * p_ahead + p1 * p_behind;
        p1 = p1 * p_ahead + p0 * p_behind;
        p0 = p0 * p_ahead;
    }
    return {
        p0 * 90.0F + p1 * 45.0F - p3 * 135.0F,
        p0 * 1.0F + p1 * 2.0F + p2 * 3.0F + p3 * 4.0F,
        p0 * 0.75F + p1 * (5.0F / 12.0F) - p2 * (1.0F / 12.0F) - p3 * (13.0F / 12.0F),
    };
}

// Analytical Plackett-Luce score utility priced under an arbitrary active A4 u4[4] payoff profile.
inline float eval_score_util_u4_cpu(
    const i32 sc[4],
    const i8 iw[4],
    int round_idx,
    int oya,
    bool dealer_cont,
    int hero,
    const float u4[4]
) noexcept {
    const bool tobi = (sc[0] < 0) || (sc[1] < 0) || (sc[2] < 0) || (sc[3] < 0);
    int best_sc = sc[0];
    for (int p = 1; p < 4; ++p) {
        if (sc[p] > best_sc) {
            best_sc = sc[p];
        }
    }
    const int sh = sc[hero];
    const int ih = static_cast<int>(iw[hero]);
    const int so = sc[oya];
    const int io = static_cast<int>(iw[oya]);
    int hero_rk = 0;
    int oya_rk = 0;
    for (int p = 0; p < 4; ++p) {
        const int sp = sc[p];
        const int ip = static_cast<int>(iw[p]);
        if (sp > sh || (sp == sh && ip < ih)) {
            ++hero_rk;
        }
        if (sp > so || (sp == so && ip < io)) {
            ++oya_rk;
        }
    }
    const bool final_r = (round_idx >= 7);
    const bool deal_pass = (!dealer_cont) || (oya_rk == 0);
    const bool ended =
        tobi || (round_idx >= 11 && !dealer_cont) || (final_r && deal_pass && best_sc >= 300);
    if (ended) {
        return u4[hero_rk];
    }

    const int next_r = dealer_cont ? round_idx : (round_idx + 1);
    const float rem = std::fmax(1.0F, static_cast<float>(8 - next_r));
    const float inv_sig = 1.0F / (44.0F * std::sqrt(rem));
    const float eff_h = static_cast<float>(sh + 14 * rem_dealer_turns(next_r, ih));
    float p0 = 1.0F;
    float p1 = 0.0F;
    float p2 = 0.0F;
    float p3 = 0.0F;
    for (int q = 0; q < 4; ++q) {
        if (q == hero) {
            continue;
        }
        const int iq = static_cast<int>(iw[q]);
        const float eff_q = static_cast<float>(sc[q] + 14 * rem_dealer_turns(next_r, iq));
        const float z = (eff_q - eff_h) * inv_sig + ((iq < ih) ? 0.015F : -0.015F);
        const float p_behind = 1.0F / (1.0F + std::exp(-z));
        const float p_ahead = 1.0F - p_behind;
        p3 = p3 * p_ahead + p2 * p_behind;
        p2 = p2 * p_ahead + p1 * p_behind;
        p1 = p1 * p_ahead + p0 * p_behind;
        p0 = p0 * p_ahead;
    }
    return p0 * u4[0] + p1 * u4[1] + p2 * u4[2] + p3 * u4[3];
}

struct AivatV28Config {
    const hydra3::vgrp::H3Grp2Mlp* vgrp = nullptr;
    hydra3::vgrp::RuleParams vgrp_rules{};
    float u4_per_seat[4][4] = {
        {0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F},
        {0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F},
        {0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F},
        {0.75F, 5.0F / 12.0F, -1.0F / 12.0F, -13.0F / 12.0F},
    };
    u32 u4_bits[4][4] = {};
    u32 vgrp_gen = 0U;
    bool use_red_fives = true;

    void refresh_u4_bits() noexcept {
        for (int s = 0; s < 4; ++s) {
            for (int r = 0; r < 4; ++r) {
                u4_bits[s][r] = std::bit_cast<u32>(u4_per_seat[s][r]);
            }
        }
    }

    void set_uniform_u4(const float u4[4]) noexcept {
        for (int s = 0; s < 4; ++s) {
            for (int r = 0; r < 4; ++r) {
                u4_per_seat[s][r] = u4[r];
            }
        }
        refresh_u4_bits();
    }

    void set_per_seat_u4(const float u4_4x4[4][4]) noexcept {
        for (int s = 0; s < 4; ++s) {
            for (int r = 0; r < 4; ++r) {
                u4_per_seat[s][r] = u4_4x4[s][r];
            }
        }
        refresh_u4_bits();
    }
};

inline hydra3::vgrp::RuleParams vgrp_rules_from_rule_config(
    const RuleConfig& rules,
    int round_limit = 7
) noexcept {
    hydra3::vgrp::RuleParams rp{};
    rp.west_round_enabled = rules.enable_west_round;
    rp.agariyame_enabled = rules.enable_agariyame;
    rp.tobi_enabled = rules.enable_tobi;
    rp.round_limit = (round_limit >= 0) ? round_limit : 0;
    rp.target_score = kTargetScore * 100;
    rp.sudden_death_rounds = kSuddenDeathRounds;
    return rp;
}

inline void eval_v28_post_win_u4(
    const i32 sc_win100[4],
    const i8 init_wind[4],
    int round_i,
    int oya,
    bool dealer_cont,
    int next_honba,
    int next_kyo,
    const AivatV28Config& cfg,
    float out_v4[4]
) noexcept {
    if (cfg.vgrp != nullptr && cfg.vgrp->is_loaded()) {
        i32 sc_pts[4];
        u8 iw_u8[4];
        for (int p = 0; p < 4; ++p) {
            sc_pts[p] = sc_win100[p] * 100;
            iw_u8[p] = static_cast<u8>(init_wind[p] & 3);
        }
        cfg.vgrp->eval_post_kyoku_per_seat_u4(
            sc_pts,
            iw_u8,
            oya,
            round_i,
            dealer_cont,
            next_honba,
            next_kyo,
            cfg.u4_per_seat,
            out_v4,
            cfg.vgrp_rules
        );
        return;
    }
    for (int hero = 0; hero < kPlayers; ++hero) {
        out_v4[hero] = eval_score_util_u4_cpu(
            sc_win100,
            init_wind,
            round_i,
            oya,
            dealer_cont,
            hero,
            cfg.u4_per_seat[hero]
        );
    }
}

// Compute exact seen red-5 mask (bits 0..2 for 0m/0p/0s) across all 4 hands, unclaimed rivers,
// and melds (excluding dora_indicators, which are added separately).
inline u8 compute_seen_red_mask_base(const State& s, bool use_red) noexcept {
    if (!use_red) {
        return 0U;
    }
    u8 seen_red = 0U;
    for (int p = 0; p < kPlayers; ++p) {
        const i8* hr = s.players.hand_with_red[p];
        if (hr[34] > 0) {
            seen_red |= 1U;
        }
        if (hr[35] > 0) {
            seen_red |= 2U;
        }
        if (hr[36] > 0) {
            seen_red |= 4U;
        }
        const int dc = std::min(static_cast<int>(s.players.discard_counts[p]), kMaxRiverTiles);
        const u16* rv_p = s.players.river[p];
        for (int i = 0; i < dc; ++i) {
            const u16 rv = rv_p[i];
            if (rv != kEmptyRiver && !river_is_called_away(rv)) {
                const int rt = river_tile(rv);
                if (rt >= kTileTypes && rt < kTileTypesWithRed) {
                    seen_red |= static_cast<u8>(1U << static_cast<u32>(rt - kTileTypes));
                }
            }
        }
        const int mc = std::min(static_cast<int>(s.players.meld_counts[p]), kMaxMelds);
        for (int m = 0; m < mc; ++m) {
            const u16 mw = s.players.melds[p][m];
            if (!meld_is_empty(mw) && meld_contains_red(mw)) {
                const int tgt = meld_target_type(mw);
                if (tgt >= 0 && tgt < 27) {
                    seen_red |= static_cast<u8>(1U << static_cast<u32>(tgt / 9));
                }
            }
        }
    }
    return seen_red;
}

// Construct exact 37-tile unseen multiset U_k[0..36] at post-step state k as
// (unseen_at_k) U {obs_tile37} using zero deck reads. Explicitly counts unseen red-5s (34..36)
// minus all 4 hands, all 4 unclaimed rivers, all melds (meld_contains_red), and all revealed
// omote dora_indicators[0..n_dora-1] (respecting rules.use_red_fives), then adds +1 on obs_tile37.
// Handles Ankan simultaneous kan-dora + rinshan, Daiminkan/Kakan deferred kan-dora, Chankan,
// and per_seat_queues=1 identically. Returns sum_{t=0}^{36} out_u37[t].
inline int compute_draw_u37_post_step(
    const State& s,
    const RuleConfig& rules,
    int obs_tile37,
    u8 out_u37[kTileTypesWithRed]
) noexcept {
    const bool use_red = rules.use_red_fives;
    int vis34[kTileTypes];
    for (int f = 0; f < kTileTypes; ++f) {
        vis34[f] = static_cast<int>(s.players.hand[0][f]) + static_cast<int>(s.players.hand[1][f]) +
            static_cast<int>(s.players.hand[2][f]) + static_cast<int>(s.players.hand[3][f]);
    }
    u8 seen_red = 0U;
    for (int p = 0; p < kPlayers; ++p) {
        if (use_red) {
            const i8* hr = s.players.hand_with_red[p];
            if (hr[34] > 0) {
                seen_red |= 1U;
            }
            if (hr[35] > 0) {
                seen_red |= 2U;
            }
            if (hr[36] > 0) {
                seen_red |= 4U;
            }
        }
        const int dc = std::min(static_cast<int>(s.players.discard_counts[p]), kMaxRiverTiles);
        const u16* rv_p = s.players.river[p];
        for (int i = 0; i < dc; ++i) {
            const u16 rv = rv_p[i];
            if (rv != kEmptyRiver && !river_is_called_away(rv)) {
                const int rt = river_tile(rv);
                if (rt >= 0 && rt < kTileTypesWithRed) {
                    ++vis34[to_tile_type(rt)];
                    if (use_red && rt >= kTileTypes) {
                        seen_red |= static_cast<u8>(1U << static_cast<u32>(rt - kTileTypes));
                    }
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
                        ++vis34[lo + k];
                    }
                }
            } else if (tgt >= 0 && tgt < kTileTypes) {
                vis34[tgt] += meld_is_kan(mw) ? 4 : 3;
            }
            if (use_red && meld_contains_red(mw) && tgt >= 0 && tgt < 27) {
                seen_red |= static_cast<u8>(1U << static_cast<u32>(tgt / 9));
            }
        }
    }
    const int n_kan_doras = clamp_int(static_cast<int>(s.round.n_kan_doras), 0, 4);
    const int n_dora = revealed_omote_dora_count(n_kan_doras, rules.enable_kan_dora);
    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(s.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            ++vis34[to_tile_type(di)];
            if (use_red && di >= kTileTypes) {
                seen_red |= static_cast<u8>(1U << static_cast<u32>(di - kTileTypes));
            }
        }
    }

    for (int f = 0; f < kTileTypes; ++f) {
        const int rem = 4 - vis34[f];
        out_u37[f] = static_cast<u8>(rem > 0 ? rem : 0);
    }
    out_u37[34] = 0U;
    out_u37[35] = 0U;
    out_u37[36] = 0U;
    if (use_red) {
        const u8 unseen_red = static_cast<u8>(7U & ~seen_red);
        for (int r = 0; r < 3; ++r) {
            const int ff = 4 + r * 9;
            if (((unseen_red >> static_cast<u32>(r)) & 1U) != 0U && out_u37[ff] > 0U) {
                --out_u37[ff];
                out_u37[kTileTypes + r] = 1U;
            }
        }
    }
    if (obs_tile37 >= 0 && obs_tile37 < kTileTypesWithRed) {
        const int obs_t = use_red ? obs_tile37 : to_tile_type(obs_tile37);
        ++out_u37[obs_t];
    }
    int tot = 0;
    for (int t = 0; t < kTileTypesWithRed; ++t) {
        tot += static_cast<int>(out_u37[t]);
    }
    return tot;
}

inline int ceil100_cpu(int x) noexcept {
    return ((x + 99) / 100) * 100;
}

inline void apply_win_sc100_cpu(
    const i32 base[4],
    int winner,
    int target,
    int oya,
    int honba,
    int kyotaku,
    int bp,
    i32 out[4]
) noexcept {
    for (int p = 0; p < 4; ++p) {
        out[p] = base[p];
    }
    if (winner == target) {
        int tot = 0;
        if (winner == oya) {
            const int each = (ceil100_cpu(bp * 2) / 100) + honba;
            for (int p = 0; p < 4; ++p) {
                if (p == winner) {
                    continue;
                }
                out[p] -= each;
                tot += each;
            }
        } else {
            const int dpay = (ceil100_cpu(bp * 2) / 100) + honba;
            const int npay = (ceil100_cpu(bp) / 100) + honba;
            for (int p = 0; p < 4; ++p) {
                if (p == winner) {
                    continue;
                }
                const int pay = (p == oya) ? dpay : npay;
                out[p] -= pay;
                tot += pay;
            }
        }
        out[winner] += tot + 10 * kyotaku;
    } else {
        const int mult = (winner == oya) ? 6 : 4;
        const int pay = (ceil100_cpu(bp * mult) / 100) + 3 * honba;
        out[target] -= pay;
        out[winner] += pay + 10 * kyotaku;
    }
}

inline float binom_f32(int n, int r) noexcept {
    if (r < 0 || r > n) {
        return 0.0F;
    }
    float v = 1.0F;
    for (int i = 1; i <= r; ++i) {
        v = v * static_cast<float>(n - r + i) / static_cast<float>(i);
    }
    return v;
}

// Fast exact shanten matching mahcu/cuda/aivat_kernels.cu::shanten_swar_fast.
inline int shanten_counts34_fast(const Tables& tables, const i8* cnt34, int mc) noexcept {
    const int tsets = (mc <= 4) ? (4 - mc) : 0;
    int c0 = 0;
    int c1 = 0;
    int c2 = 0;
    for (int r = 0; r < 9; ++r) {
        const int p5 = pow5(r);
        c0 += static_cast<int>(cnt34[r]) * p5;
        c1 += static_cast<int>(cnt34[9 + r]) * p5;
        c2 += static_cast<int>(cnt34[18 + r]) * p5;
    }
    int c3 = static_cast<int>(kSuitCodeCount);
    for (int h = 0; h < 7; ++h) {
        c3 += static_cast<int>(cnt34[27 + h]) * pow5(h + 2);
    }
    const ShDp32 d0 = unpack_dp32_cpu(shanten_word(tables, c0));
    const ShDp32 d1 = unpack_dp32_cpu(shanten_word(tables, c1));
    const ShDp32 d2 = unpack_dp32_cpu(shanten_word(tables, c2));
    const ShDp32 d3 = unpack_dp32_cpu(shanten_word(tables, c3));
    int best = combine_at_t32_cpu(merge_dp32_cpu(d0, d1), merge_dp32_cpu(d2, d3), tsets) - 1;
    if (mc == 0) {
        int pairs = 0;
        int kinds = 0;
        int opairs = 0;
        int okinds = 0;
        for (int f = 0; f < kTileTypes; ++f) {
            const int c = static_cast<int>(cnt34[f]);
            if (c > 0) {
                ++kinds;
                if (c >= 2) {
                    ++pairs;
                }
                if (is_orphan_tile(f)) {
                    ++okinds;
                    if (c >= 2) {
                        ++opairs;
                    }
                }
            }
        }
        const int mk = (kinds < 7) ? (7 - kinds) : 0;
        const int dp = 6 - pairs + mk;
        const int dor = 13 - okinds - ((opairs > 0) ? 1 : 0);
        if (dp < best) {
            best = dp;
        }
        if (dor < best) {
            best = dor;
        }
    }
    return best;
}

inline int exact_yaku_bp_no_ura_cpu(
    const Tables& tables,
    const State& s,
    int p,
    const i8* pre_hand37,
    int win_f,
    bool is_tsumo,
    const i8* omote_dora34,
    bool is_riichi,
    bool is_dbl_r,
    bool is_ippatsu,
    bool is_haitei
) noexcept {
    const int nm = static_cast<int>(s.players.meld_counts[p]);
    const int pw = static_cast<int>(s.round.round) / 4;
    const int sw = static_cast<int>(s.round.seat_wind[p]);
    const YakuValue yv = yaku_evaluate(
        tables,
        pre_hand37,
        s.players.melds[p],
        nm,
        win_f,
        is_riichi,
        !is_tsumo,
        pw,
        sw,
        omote_dora34,
        true,
        nullptr,
        false
    );
    if (yv.has_yaku && yv.fu == 0) {
        return yaku_score(yv.fan, 0, false);
    }
    const bool has_yaku = yv.has_yaku || is_dbl_r || is_ippatsu || is_haitei;
    if (!has_yaku) {
        return 0;
    }
    const i32 han = yv.fan + (is_dbl_r ? 1 : 0) + (is_ippatsu ? 1 : 0) + (is_haitei ? 1 : 0);
    return yaku_score(han, yv.fu, false);
}

inline u32 make_deal_key(const State& s, u32 deal) noexcept {
    return (deal << 8U) | static_cast<u32>(static_cast<u8>(s.round.round));
}

inline u32 make_draw_key(const State& s, u32 deal) noexcept {
    const u32 rp16 = static_cast<u32>(static_cast<u8>(static_cast<i8>(s.round.next_deck_ix))) |
        (static_cast<u32>(static_cast<u8>(s.round.last_deck_ix)) << 8U);
    return ((deal & 0xFFFFU) << 16U) | rp16;
}

inline void sync_aivat_lane_state(const State& s, u32 deal, AivatLaneState av4[4]) noexcept {
    const u32 deal_key = make_deal_key(s, deal);
    const u32 draw_key = make_draw_key(s, deal);
    const u8 n_kan_doras = static_cast<u8>(clamp_int(static_cast<int>(s.round.n_kan_doras), 0, 7));
    for (int seat = 0; seat < kPlayers; ++seat) {
        AivatLaneState& av = av4[seat];
        for (int c = 0; c < kAivatChannels; ++c) {
            av.accum[c] = 0.0F;
        }
        av.last_deal_key = deal_key;
        av.last_draw_key = draw_key;
        av.last_ura_deal_key = 0xFFFFFFFFU;
        av.last_n_kan_doras = n_kan_doras;
        av.hero_seat = static_cast<u8>(seat);
        av.pad0 = 0U;
        av.pad1 = 0U;
    }
}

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

inline constexpr int kShantenGroupDelta34[kTileTypes] = {
    390625, 78125, 15625, 3125, 625, 125, 25, 5, 1, 390625, 78125, 15625, 3125, 625, 125, 25, 5, 1,
    390625, 78125, 15625, 3125, 625, 125, 25, 5, 1, 15625,  3125,  625,   125,  25,  5,   1,
};
static_assert(
    kShantenGroupDelta34[0] == pow5(0) && kShantenGroupDelta34[8] == pow5(8) &&
        kShantenGroupDelta34[27] == pow5(2) && kShantenGroupDelta34[33] == pow5(8),
    "kShantenGroupDelta34 must match descending mahcu::pow5 encoding"
);

inline constexpr u64 kSuitFaceMask[4] = {
    0x1FFULL,
    0x1FFULL << 9U,
    0x1FFULL << 18U,
    0x7FULL << 27U,
};

inline constexpr u64 kMidSimpleMask = (0x1FULL << 2U) | (0x1FULL << 11U) | (0x1FULL << 20U);

struct AivatShantenImpCtx {
    const Tables* tables = nullptr;
    const int* base_c = nullptr;
    const u32 (*other_o0)[5] = nullptr;
    const u32 (*other_o1)[5] = nullptr;
    const int* u_face = nullptr;
    const i8* omote_dora34 = nullptr;
    u64 sh_cand_mask = 0ULL;
    u64 special_imp_mask = 0ULL;
    u64 yk_pair_mask = 0ULL;
    u32 base_sm = 0U;
    int sh0 = 0;
    int obs_f = -1;
    float inv_n = 0.0F;
    bool base_has_th = false;
    bool base_no_honors = false;
    bool base_yk = false;
};

template <int kTarget>
inline void eval_shanten_imp_loop_t(
    const AivatShantenImpCtx& ctx,
    float& exp_imp,
    float& obs_imp,
    u64* out_imp_mask = nullptr
) noexcept {
    const bool is_sh1 = (ctx.sh0 == 1);
    u64 imp_mask_acc = 0ULL;
    for (int g = 0; g < 4; ++g) {
        u64 gm = ctx.sh_cand_mask & kSuitFaceMask[g];
        if (gm == 0ULL) {
            continue;
        }
        const int base_cg = ctx.base_c[g];
        const u32* o0 = ctx.other_o0[g];
        const u32* o1 = ctx.other_o1[g];
        const u32 sm_g = (g < 3) ? (ctx.base_sm | (1U << static_cast<u32>(g))) : ctx.base_sm;
        const bool sm_single_g = (std::popcount(sm_g) == 1);
        const float sm_bonus_g = ((g < 3) && ctx.base_no_honors) ? 0.90F : 0.55F;

        while (gm != 0ULL) {
            const int f = std::countr_zero(gm);
            gm &= gm - 1ULL;
            const u64 fbit = 1ULL << static_cast<u32>(f);
            bool improves = ((ctx.special_imp_mask & fbit) != 0ULL);
            if (!improves) {
                const int best = combine_packed_fixed_cpu<kTarget>(
                    o0,
                    o1,
                    shanten_word(*ctx.tables, base_cg + kShantenGroupDelta34[f])
                );
                improves = (best <= ctx.sh0);
            }
            if (!improves) {
                continue;
            }
            imp_mask_acc |= fbit;
            float w = 1.0F + 0.45F * static_cast<float>(ctx.omote_dora34[f]);
            if (is_sh1) {
                const bool has_th = ctx.base_has_th || is_orphan_tile(f);
                if (!has_th) {
                    w += 0.25F;
                }
                if (sm_single_g) {
                    w += sm_bonus_g;
                }
                if (ctx.base_yk || ((ctx.yk_pair_mask & fbit) != 0ULL)) {
                    w += 0.30F;
                }
                if ((kMidSimpleMask & fbit) != 0ULL) {
                    w += 0.10F;
                }
            }
            const int u_cnt = ctx.u_face[f];
            if (u_cnt > 0) {
                exp_imp += (static_cast<float>(u_cnt) * ctx.inv_n) * w;
            }
            if (f == ctx.obs_f) {
                obs_imp += w;
            }
        }
    }
    if (out_imp_mask != nullptr) {
        *out_imp_mask = imp_mask_acc;
    }
}

// Fast hoisted 13-tile opening-deal ukeire count for AIVAT-28 DealUkeire (called once per kyoku).
inline int compute_ukeire_13_cpu(
    const Tables& tables,
    const i8 h34[kTileTypes],
    int mc,
    int sh0
) noexcept {
    if (sh0 <= 0) {
        return 0;
    }
    const int tsets = (mc <= 4) ? (4 - mc) : 0;
    int base_c[4] = {0, 0, 0, static_cast<int>(kSuitCodeCount)};
    for (int r = 0; r < 9; ++r) {
        const int p5 = pow5(r);
        base_c[0] += static_cast<int>(h34[r]) * p5;
        base_c[1] += static_cast<int>(h34[9 + r]) * p5;
        base_c[2] += static_cast<int>(h34[18 + r]) * p5;
    }
    for (int h = 0; h < 7; ++h) {
        base_c[3] += static_cast<int>(h34[27 + h]) * pow5(h + 2);
    }
    const ShDp32 d0 = unpack_dp32_cpu(shanten_word(tables, base_c[0]));
    const ShDp32 d1 = unpack_dp32_cpu(shanten_word(tables, base_c[1]));
    const ShDp32 d2 = unpack_dp32_cpu(shanten_word(tables, base_c[2]));
    const ShDp32 d3 = unpack_dp32_cpu(shanten_word(tables, base_c[3]));
    const ShDp32 m01 = merge_dp32_cpu(d0, d1);
    const ShDp32 m23 = merge_dp32_cpu(d2, d3);
    u32 other_o0[4][5];
    u32 other_o1[4][5];
    unpack_dp32_arrays(merge_dp32_cpu(d1, m23), other_o0[0], other_o1[0]);
    unpack_dp32_arrays(merge_dp32_cpu(d0, m23), other_o0[1], other_o1[1]);
    unpack_dp32_arrays(merge_dp32_cpu(m01, d3), other_o0[2], other_o1[2]);
    unpack_dp32_arrays(merge_dp32_cpu(m01, d2), other_o0[3], other_o1[3]);

    int pairs = 0;
    int kinds = 0;
    int opairs = 0;
    int okinds = 0;
    bool chk_ch = false;
    bool chk_ko = false;
    if (mc == 0) {
        for (int f = 0; f < kTileTypes; ++f) {
            const int c = static_cast<int>(h34[f]);
            if (c > 0) {
                ++kinds;
                if (c >= 2) {
                    ++pairs;
                }
                if (is_orphan_tile(f)) {
                    ++okinds;
                    if (c >= 2) {
                        ++opairs;
                    }
                }
            }
        }
        const int dp0 = 6 - pairs + ((kinds < 7) ? (7 - kinds) : 0);
        const int dor0 = 13 - okinds - ((opairs > 0) ? 1 : 0);
        chk_ch = (dp0 == sh0);
        chk_ko = (dor0 == sh0);
    }

    int ukeire = 0;
    for (int f = 0; f < kTileTypes; ++f) {
        const int c = static_cast<int>(h34[f]);
        if (c >= 4) {
            continue;
        }
        bool imp = (chk_ch && (c == 1 || (c == 0 && kinds < 7))) ||
            (chk_ko && is_orphan_tile(f) && (c == 0 || (c == 1 && opairs == 0)));
        if (!imp) {
            const int g = (f < 27) ? (f / 9) : 3;
            const u32 w = shanten_word(tables, base_c[g] + kShantenGroupDelta34[f]);
            int best = 100;
            switch (tsets) {
                case 0:
                    best = combine_packed_fixed_cpu<0>(other_o0[g], other_o1[g], w);
                    break;
                case 1:
                    best = combine_packed_fixed_cpu<1>(other_o0[g], other_o1[g], w);
                    break;
                case 2:
                    best = combine_packed_fixed_cpu<2>(other_o0[g], other_o1[g], w);
                    break;
                case 3:
                    best = combine_packed_fixed_cpu<3>(other_o0[g], other_o1[g], w);
                    break;
                default:
                    best = combine_packed_fixed_cpu<4>(other_o0[g], other_o1[g], w);
                    break;
            }
            imp = (best <= sh0);
        }
        if (imp) {
            ukeire += (4 - c);
        }
    }
    return ukeire;
}

// Fast O(34) strictly G^-_k-measurable tenpai wait-width after drawing non-winning face `draw_f`
// and picking the best discard (only runs on the ~3% sh0 == 0 && !actor_rii ticks).
inline int compute_tenpai_best_wait_width_cpu(
    const Tables& tables,
    const i8 pre_hand34[kTileTypes],
    int amc,
    const int u_face[kTileTypes],
    int draw_f
) noexcept {
    // Disconnected draw cannot upgrade wait width beyond pre_hand34.
    bool connected = (pre_hand34[draw_f] > 0);
    if (!connected && draw_f < 27) {
        const int r = draw_f % 9;
        const int b = draw_f - r;
        const int lo = std::max(0, r - 2);
        const int hi = std::min(8, r + 2);
        for (int nr = lo; nr <= hi; ++nr) {
            if (pre_hand34[b + nr] > 0) {
                connected = true;
                break;
            }
        }
    }
    if (!connected) {
        return 0;
    }

    i8 h14[kTileTypes];
    std::memcpy(h14, pre_hand34, sizeof(h14));
    ++h14[draw_f];
    u32 hm = 0U;
    u32 hp = 0U;
    u32 hs = 0U;
    u32 hz = 0U;
    u32 sm = 0U;
    u32 sp = 0U;
    u32 ss = 0U;
    for (int r = 0; r < 9; ++r) {
        const u32 sh = static_cast<u32>(r * 3);
        const u32 cm = static_cast<u32>(h14[r]);
        const u32 cp = static_cast<u32>(h14[9 + r]);
        const u32 cs = static_cast<u32>(h14[18 + r]);
        hm |= cm << sh;
        hp |= cp << sh;
        hs |= cs << sh;
        sm += cm;
        sp += cp;
        ss += cs;
    }
    hm |= sm << 27U;
    hp |= sp << 27U;
    hs |= ss << 27U;
    for (int h = 0; h < 7; ++h) {
        hz |= static_cast<u32>(h14[27 + h]) << static_cast<u32>(h * 3);
    }

    int best_w = 0;
    for (int d = 0; d < kTileTypes; ++d) {
        if (h14[d] <= 0 || d == draw_f) {
            continue;
        }
        u32 dm = hm;
        u32 dp = hp;
        u32 ds = hs;
        u32 dz = hz;
        if (d < 9) {
            dm -= (1U << static_cast<u32>(d * 3)) + (1U << 27U);
        } else if (d < 18) {
            dp -= (1U << static_cast<u32>((d - 9) * 3)) + (1U << 27U);
        } else if (d < 27) {
            ds -= (1U << static_cast<u32>((d - 18) * 3)) + (1U << 27U);
        } else {
            dz -= (1U << static_cast<u32>((d - 27) * 3));
        }
        u64 wmask = swar::fast_can_win_mask(tables, dm, dp, ds, dz);
        if (amc == 0 && swar::fast_kokushi_candidate(dm, dp, ds)) {
            static constexpr int kOrph[13] = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};
            int pres = 0;
            int opairs = 0;
            int osum = 0;
            int miss = -1;
            for (int f : kOrph) {
                const int c = static_cast<int>(h14[f]) - ((f == d) ? 1 : 0);
                osum += c;
                if (c > 0) {
                    ++pres;
                    if (c == 2) {
                        ++opairs;
                    }
                } else {
                    miss = f;
                }
            }
            if (osum == 13) {
                if (pres == 13) {
                    wmask |= (1ULL << 0U) | (1ULL << 8U) | (1ULL << 9U) | (1ULL << 17U) |
                        (1ULL << 18U) | (1ULL << 26U) | (0x7FULL << 27U);
                } else if (pres == 12 && opairs == 1 && miss >= 0) {
                    wmask |= (1ULL << static_cast<u32>(miss));
                }
            }
        }
        if (wmask == 0ULL) {
            continue;
        }
        int w_cnt = 0;
        while (wmask != 0ULL) {
            const int w = std::countr_zero(wmask);
            wmask &= wmask - 1ULL;
            int rem = u_face[w] - ((w == draw_f) ? 1 : 0);
            if (rem > 0) {
                w_cnt += rem;
            }
        }
        if (w_cnt > best_w) {
            best_w = w_cnt;
        }
    }
    return best_w;
}

// Standalone fallback genbutsu masks for actor's 3 opponents (used only when v73_shared is not
// passed from encode_game_into_scratch). Mirrors mahcu_tpu_wire.hpp exact river + post-riichi scan.
inline void compute_opp_genbutsu_masks_cpu(
    const State& s,
    int actor,
    u64 genbutsu_opp[3]
) noexcept {
    u64 own_disc[kPlayers] = {};
    int rii_slot[kPlayers] = {999, 999, 999, 999};
    for (int p = 0; p < kPlayers; ++p) {
        const int dc = std::min(static_cast<int>(s.players.discard_counts[p]), kMaxRiverTiles);
        for (int i = 0; i < dc; ++i) {
            const u16 rv = s.players.river[p][i];
            const int rt = river_tile(rv);
            if (rt >= 0 && rt < kTileTypesWithRed) {
                own_disc[p] |= (1ULL << static_cast<u32>(to_tile_type(rt)));
            }
            if (river_is_riichi(rv) && rii_slot[p] == 999) {
                rii_slot[p] = i;
            }
        }
    }
    const int dealer = static_cast<int>(s.round.dealer) & 3;
    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) & 3;
        u64 g = own_disc[op];
        if (s.players.riichi[op] && rii_slot[op] < 999) {
            const int op_off = (op - dealer + 4) & 3;
            for (int p = 0; p < kPlayers; ++p) {
                if (p == op) {
                    continue;
                }
                const int p_off = (p - dealer + 4) & 3;
                const int start = (p_off > op_off) ? rii_slot[op] : (rii_slot[op] + 1);
                const int dc =
                    std::min(static_cast<int>(s.players.discard_counts[p]), kMaxRiverTiles);
                for (int i = start; i < dc; ++i) {
                    const int rt = river_tile(s.players.river[p][i]);
                    if (rt >= 0 && rt < kTileTypesWithRed) {
                        g |= (1ULL << static_cast<u32>(to_tile_type(rt)));
                    }
                }
            }
        }
        genbutsu_opp[o] = g;
    }
}

inline bool is_suji_to_mask(u64 genbutsu_mask, int f) noexcept {
    if (f >= 27) {
        return false;
    }
    const int r = f % 9;
    const int b = f - r;
    if (r <= 2) {
        return ((genbutsu_mask >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL;
    }
    if (r >= 6) {
        return ((genbutsu_mask >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL;
    }
    return (((genbutsu_mask >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL) &&
        (((genbutsu_mask >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL);
}

// Exact 1:1 CPU port of mahcu/cuda/aivat_kernels.cu::aivat_observe_post_step_kernel across all 4 seats,
// extended with optional VR-3 AIVAT-28 (v28_cfg + v28_delta) and exact 37-tile DrawCV-37 emission
// (out_u37_opt) sharing one single hand/river/meld/shanten/yaku pass.
// Legacy av4[0..3].accum[0..19] stays 100% bit-identical when v28_delta == nullptr.
// Returns true iff av4[0..3].accum or v28_delta was updated.
inline bool aivat_observe_post_step_4p(
    const Tables& tables,
    const State& s,
    u32 deal,
    AivatLaneState av4[4],
    AivatScoreUtilCache* util_cache = nullptr,
    const ShantenOutV71* post_sh = nullptr,
    const AivatV28Config* v28_cfg = nullptr,
    float (*v28_delta)[kAivat28Channels] = nullptr,
    const u64* genbutsu_opp3 = nullptr,
    u8* out_u37_opt = nullptr,
    bool* out_u37_filled = nullptr
) noexcept {
    if (out_u37_filled != nullptr) {
        *out_u37_filled = false;
    }
    if (s.terminated) {
        return false;
    }
    const int actor = static_cast<int>(s.current_player) & 3;
    const int oya = static_cast<int>(s.round.dealer) & 3;
    const int last_draw = static_cast<int>(s.round.last_draw);
    const int target = static_cast<int>(s.round.target);
    const bool draw_next = s.round.draw_next;
    const bool is_haitei = s.round.is_haitei;
    const int n_kan_doras = clamp_int(static_cast<int>(s.round.n_kan_doras), 0, 4);
    const int n_dora = std::min(1 + n_kan_doras, kMaxDoraIndicators);
    const u32 deal_key = make_deal_key(s, deal);
    const u32 draw_key = make_draw_key(s, deal);

    const bool new_kyoku = (deal_key != av4[0].last_deal_key);
    const int prev_n_kan = static_cast<int>(av4[0].last_n_kan_doras);
    const bool new_kan_dora = (!new_kyoku) && (n_kan_doras > prev_n_kan);
    const bool is_new_draw =
        (!draw_next) && (target < 0) && (last_draw >= 0) && (draw_key != av4[0].last_draw_key);
    if (!new_kyoku && !new_kan_dora && !is_new_draw) {
        return false;
    }

    const bool do_v28 = (v28_cfg != nullptr && v28_delta != nullptr);
    const bool use_red = (v28_cfg != nullptr) ? v28_cfg->use_red_fives : true;
    const int round_i = static_cast<int>(s.round.round);
    const int honba_i = static_cast<int>(s.round.honba);
    const int kyotaku_i = static_cast<int>(s.round.kyotaku);

    u32 cur_u4_bits[4][4] = {};
    u32 cur_vgrp_gen = 0U;
    if (v28_cfg != nullptr) {
        std::memcpy(cur_u4_bits, v28_cfg->u4_bits, sizeof(cur_u4_bits));
        cur_vgrp_gen = v28_cfg->vgrp_gen;
    }

    Util3 base_u_local[4];
    float lev_local[4];
    float base_vgrp_local[4] = {};
    float lev_vgrp_local[4] = {};
    const Util3* base_u = base_u_local;
    const float* lev = lev_local;
    const float* base_vgrp = base_vgrp_local;
    const float* lev_vgrp = lev_vgrp_local;
    const bool cache_hit = (util_cache != nullptr) && (util_cache->valid != 0U) &&
        (static_cast<int>(util_cache->round) == round_i) &&
        (static_cast<int>(util_cache->oya) == oya) && (util_cache->honba == honba_i) &&
        (static_cast<int>(util_cache->kyotaku) == kyotaku_i) &&
        (util_cache->score[0] == s.round.score[0]) && (util_cache->score[1] == s.round.score[1]) &&
        (util_cache->score[2] == s.round.score[2]) && (util_cache->score[3] == s.round.score[3]) &&
        (util_cache->init_wind[0] == s.round.init_wind[0]) &&
        (util_cache->init_wind[1] == s.round.init_wind[1]) &&
        (util_cache->init_wind[2] == s.round.init_wind[2]) &&
        (util_cache->init_wind[3] == s.round.init_wind[3]) &&
        (util_cache->vgrp_gen == cur_vgrp_gen) &&
        (std::memcmp(util_cache->u4_bits, cur_u4_bits, sizeof(cur_u4_bits)) == 0);
    if (cache_hit) {
        base_u = util_cache->base_u;
        lev = util_cache->lev;
        base_vgrp = util_cache->base_vgrp;
        lev_vgrp = util_cache->lev_vgrp;
    } else {
        for (int hero = 0; hero < kPlayers; ++hero) {
            base_u_local[hero] =
                eval_score_util_cpu(s.round.score, s.round.init_wind, round_i, oya, false, hero);
            i32 sc_hi[4];
            for (int p = 0; p < 4; ++p) {
                sc_hi[p] = s.round.score[p] + ((p == hero) ? 80 : ((p == oya) ? -40 : -20));
            }
            const Util3 hi_u =
                eval_score_util_cpu(sc_hi, s.round.init_wind, round_i, oya, hero == oya, hero);
            lev_local[hero] =
                std::fmin(6.0F, std::fmax(0.25F, (hi_u.u7d - base_u_local[hero].u7d) * 0.04F));
        }
        if (v28_cfg != nullptr) {
            if (v28_cfg->vgrp != nullptr && v28_cfg->vgrp->is_loaded()) {
                i32 sc_pts[4];
                u8 iw_u8[4];
                for (int p = 0; p < 4; ++p) {
                    sc_pts[p] = s.round.score[p] * 100;
                    iw_u8[p] = static_cast<u8>(s.round.init_wind[p] & 3);
                }
                float dv_dpts[4] = {};
                v28_cfg->vgrp->eval_vgrp_u4_per_seat_and_jacobian(
                    round_i,
                    honba_i,
                    kyotaku_i,
                    sc_pts,
                    v28_cfg->u4_per_seat,
                    base_vgrp_local,
                    dv_dpts,
                    iw_u8,
                    oya,
                    v28_cfg->vgrp_rules
                );
                for (int hero = 0; hero < kPlayers; ++hero) {
                    const float u_span = std::fmax(
                        1.0e-4F,
                        v28_cfg->u4_per_seat[hero][0] - v28_cfg->u4_per_seat[hero][3]
                    );
                    lev_vgrp_local[hero] =
                        std::clamp((dv_dpts[hero] * 8000.0F) * (9.0F / u_span), 0.25F, 8.0F);
                }
            } else {
                for (int hero = 0; hero < kPlayers; ++hero) {
                    base_vgrp_local[hero] = eval_score_util_u4_cpu(
                        s.round.score,
                        s.round.init_wind,
                        round_i,
                        oya,
                        false,
                        hero,
                        v28_cfg->u4_per_seat[hero]
                    );
                    i32 sc_hi[4];
                    i32 sc_lo[4];
                    for (int p = 0; p < 4; ++p) {
                        sc_hi[p] = s.round.score[p] + ((p == hero) ? 80 : ((p == oya) ? -40 : -20));
                        sc_lo[p] = s.round.score[p] +
                            ((p == hero) ? -80 : ((p == ((hero + 1) & 3)) ? 26 : 27));
                    }
                    const float hi_u = eval_score_util_u4_cpu(
                        sc_hi,
                        s.round.init_wind,
                        round_i,
                        oya,
                        hero == oya,
                        hero,
                        v28_cfg->u4_per_seat[hero]
                    );
                    const float lo_u = eval_score_util_u4_cpu(
                        sc_lo,
                        s.round.init_wind,
                        round_i,
                        oya,
                        false,
                        hero,
                        v28_cfg->u4_per_seat[hero]
                    );
                    const float u_span = std::fmax(
                        1.0e-4F,
                        v28_cfg->u4_per_seat[hero][0] - v28_cfg->u4_per_seat[hero][3]
                    );
                    lev_vgrp_local[hero] =
                        std::clamp(0.5F * (hi_u - lo_u) * (9.0F / u_span), 0.25F, 8.0F);
                }
            }
        } else {
            for (int hero = 0; hero < kPlayers; ++hero) {
                base_vgrp_local[hero] = base_u_local[hero].upl;
                lev_vgrp_local[hero] = lev_local[hero];
            }
        }
        if (util_cache != nullptr) {
            std::memcpy(util_cache->score, s.round.score, sizeof(util_cache->score));
            std::memcpy(util_cache->init_wind, s.round.init_wind, sizeof(util_cache->init_wind));
            util_cache->honba = honba_i;
            util_cache->round = s.round.round;
            util_cache->oya = static_cast<i8>(oya);
            util_cache->kyotaku = static_cast<i8>(clamp_int(kyotaku_i, -128, 127));
            std::memcpy(util_cache->u4_bits, cur_u4_bits, sizeof(cur_u4_bits));
            util_cache->vgrp_gen = cur_vgrp_gen;
            std::memcpy(util_cache->base_u, base_u_local, sizeof(base_u_local));
            std::memcpy(util_cache->lev, lev_local, sizeof(lev_local));
            std::memcpy(util_cache->base_vgrp, base_vgrp_local, sizeof(base_vgrp_local));
            std::memcpy(util_cache->lev_vgrp, lev_vgrp_local, sizeof(lev_vgrp_local));
            util_cache->valid = 1U;
        }
    }

    bool wrote_any = false;

    // 1) Kyoku-start exact S_4 seat-permutation contrast (ch 18, 19; v28 ch 14, 15, 27)
    if (new_kyoku) {
        float sh_val[4] = {};
        float dora_val[4] = {};
        float uk_val[4] = {};
        const int d0 = static_cast<int>(s.round.dora_indicators[0]);
        const int d0_face =
            (d0 >= 0 && d0 < kTileTypesWithRed) ? dora_next_face(to_tile_type(d0)) : -1;
        const int pw_tile = 27 + ((round_i / 4) & 3);
        for (int p = 0; p < kPlayers; ++p) {
            i8 h34[kTileTypes];
            std::memcpy(h34, s.players.hand[p], sizeof(h34));
            int red_cnt = static_cast<int>(s.players.hand_with_red[p][34]) +
                static_cast<int>(s.players.hand_with_red[p][35]) +
                static_cast<int>(s.players.hand_with_red[p][36]);
            if (p == actor && last_draw >= 0 && last_draw < kTileTypesWithRed && target < 0) {
                const int lf = to_tile_type(last_draw);
                if (h34[lf] > 0) {
                    --h34[lf];
                }
                if (last_draw >= kTileTypes && red_cnt > 0) {
                    --red_cnt;
                }
            }
            const int pmc = static_cast<int>(s.players.meld_counts[p]);
            const int sh_init = shanten_counts34_fast(tables, h34, pmc);
            sh_val[p] = std::exp(-0.55F * static_cast<float>(sh_init));
            int dc = red_cnt;
            if (d0_face >= 0) {
                dc += static_cast<int>(h34[d0_face]);
            }
            dora_val[p] = static_cast<float>(dc);
            if (do_v28) {
                const int uk13 = compute_ukeire_13_cpu(tables, h34, pmc, sh_init);
                const int sw_tile = 27 + (static_cast<int>(s.round.seat_wind[p]) & 3);
                int yk_pairs = (h34[31] >= 2 ? 1 : 0) + (h34[32] >= 2 ? 1 : 0) +
                    (h34[33] >= 2 ? 1 : 0) + (h34[pw_tile] >= 2 ? 1 : 0);
                if (h34[sw_tile] >= 2) {
                    ++yk_pairs;
                }
                uk_val[p] =
                    std::log1p(static_cast<float>(uk13)) + 0.35F * static_cast<float>(yk_pairs);
            }
        }
        const float sh_all = sh_val[0] + sh_val[1] + sh_val[2] + sh_val[3];
        const float dr_all = dora_val[0] + dora_val[1] + dora_val[2] + dora_val[3];
        const float uk_all = uk_val[0] + uk_val[1] + uk_val[2] + uk_val[3];
        for (int hero = 0; hero < kPlayers; ++hero) {
            const float oya_m = (hero == oya) ? 1.25F : 1.0F;
            const float deal_mult = lev[hero] * oya_m;
            av4[hero].accum[kAivatDealShanten] += (0.25F * sh_all - sh_val[hero]) * deal_mult;
            av4[hero].accum[kAivatDealDora] += (0.25F * dr_all - dora_val[hero]) * deal_mult;
            if (do_v28) {
                const float dm28 = lev_vgrp[hero] * oya_m;
                v28_delta[hero][kAivat28DealShanten] += (0.25F * sh_all - sh_val[hero]) * dm28;
                v28_delta[hero][kAivat28DealDora] += (0.25F * dr_all - dora_val[hero]) * dm28;
                v28_delta[hero][kAivat28DealUkeire] += (0.25F * uk_all - uk_val[hero]) * dm28;
            }
            av4[hero].last_deal_key = deal_key;
            av4[hero].last_n_kan_doras = static_cast<u8>(n_kan_doras);
        }
        wrote_any = true;
    }

    if (!new_kan_dora && !is_new_draw) {
        return wrote_any;
    }

    int vis_draw[kTileTypes];
    u8 seen_red_mask = 0U;
    if (new_kan_dora) {
        int vis_base[kTileTypes];
        int p_full[kPlayers][kTileTypes];
        compute_vis_and_full(s, vis_base, p_full);

        // 2) Kan-dora flip exact zero-mean control variate (ch 17; v28 ch 13)
        const int end_d = std::min(1 + n_kan_doras, kMaxDoraIndicators);
        for (int kd = prev_n_kan + 1; kd < end_d; ++kd) {
            const int cur_nd = kd + 1;
            const int obs_di = static_cast<int>(s.round.dora_indicators[kd]);
            const int obs_f_kd =
                (obs_di >= 0 && obs_di < kTileTypesWithRed) ? to_tile_type(obs_di) : -1;
            int vis_d[kTileTypes];
            std::memcpy(vis_d, vis_base, sizeof(vis_d));
            for (int d = 0; d < cur_nd && d < kMaxDoraIndicators; ++d) {
                const int di = static_cast<int>(s.round.dora_indicators[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    ++vis_d[to_tile_type(di)];
                }
            }
            int tot_u = 0;
            float exp_num[4] = {};
            for (int f = 0; f < kTileTypes; ++f) {
                int u = 4 - vis_d[f];
                if (f == obs_f_kd) {
                    ++u;
                }
                if (u <= 0) {
                    continue;
                }
                tot_u += u;
                const int df = dora_next_face(f);
                const int sum_all = p_full[0][df] + p_full[1][df] + p_full[2][df] + p_full[3][df];
                for (int hero = 0; hero < kPlayers; ++hero) {
                    const int hc = p_full[hero][df];
                    const int oc = sum_all - hc;
                    const float nd =
                        static_cast<float>(hc) - static_cast<float>(oc) * (1.0F / 3.0F);
                    exp_num[hero] += static_cast<float>(u) * nd;
                }
            }
            if (tot_u > 0 && obs_f_kd >= 0) {
                const float inv_tot = 1.0F / static_cast<float>(tot_u);
                const int obs_df = dora_next_face(obs_f_kd);
                const int sum_obs =
                    p_full[0][obs_df] + p_full[1][obs_df] + p_full[2][obs_df] + p_full[3][obs_df];
                for (int hero = 0; hero < kPlayers; ++hero) {
                    const int hc = p_full[hero][obs_df];
                    const int oc = sum_obs - hc;
                    const float obs_v =
                        static_cast<float>(hc) - static_cast<float>(oc) * (1.0F / 3.0F);
                    const float exp_v = exp_num[hero] * inv_tot;
                    av4[hero].accum[kAivatKanDora] += (exp_v - obs_v) * lev[hero];
                    if (do_v28) {
                        v28_delta[hero][kAivat28KanDora] += (exp_v - obs_v) * lev_vgrp[hero];
                    }
                }
                wrote_any = true;
            }
        }
        for (int hero = 0; hero < kPlayers; ++hero) {
            av4[hero].last_n_kan_doras = static_cast<u8>(n_kan_doras);
        }
        if (!is_new_draw) {
            return wrote_any;
        }
        std::memcpy(vis_draw, vis_base, sizeof(vis_draw));
        if (do_v28 || out_u37_opt != nullptr) {
            seen_red_mask = compute_seen_red_mask_base(s, use_red);
        }
    } else {
        // Fast single-pass visible count for the 99.5% !new_kan_dora draw path (skips p_full[4][34]).
        const bool track_red = use_red && (do_v28 || out_u37_opt != nullptr);
        for (int f = 0; f < kTileTypes; ++f) {
            vis_draw[f] = static_cast<int>(s.players.hand[0][f]) +
                static_cast<int>(s.players.hand[1][f]) + static_cast<int>(s.players.hand[2][f]) +
                static_cast<int>(s.players.hand[3][f]);
        }
        for (int p = 0; p < kPlayers; ++p) {
            if (track_red) {
                const i8* hr = s.players.hand_with_red[p];
                if (hr[34] > 0) {
                    seen_red_mask |= 1U;
                }
                if (hr[35] > 0) {
                    seen_red_mask |= 2U;
                }
                if (hr[36] > 0) {
                    seen_red_mask |= 4U;
                }
            }
            const int dc = std::min(static_cast<int>(s.players.discard_counts[p]), kMaxRiverTiles);
            const u16* rv_p = s.players.river[p];
            for (int i = 0; i < dc; ++i) {
                const u16 rv = rv_p[i];
                if (rv != kEmptyRiver && !river_is_called_away(rv)) {
                    const int rt = river_tile(rv);
                    if (rt >= 0 && rt < kTileTypesWithRed) {
                        ++vis_draw[to_tile_type(rt)];
                        if (track_red && rt >= kTileTypes) {
                            seen_red_mask |=
                                static_cast<u8>(1U << static_cast<u32>(rt - kTileTypes));
                        }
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
                            ++vis_draw[lo + k];
                        }
                    }
                } else if (tgt >= 0 && tgt < kTileTypes) {
                    vis_draw[tgt] += meld_is_kan(mw) ? 4 : 3;
                }
                if (track_red && meld_contains_red(mw) && tgt >= 0 && tgt < 27) {
                    seen_red_mask |= static_cast<u8>(1U << static_cast<u32>(tgt / 9));
                }
            }
        }
    }

    // 3) Post-draw exact zero-mean Luck Ledger (legacy ch 3..16; v28 ch 1..12, 16..26)
    const int obs_f = to_tile_type(last_draw);
    i8 omote_dora34[kTileTypes] = {};
    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(s.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            const int dif = to_tile_type(di);
            ++vis_draw[dif];
            ++omote_dora34[dora_next_face(dif)];
            if (use_red && di >= kTileTypes) {
                seen_red_mask |= static_cast<u8>(1U << static_cast<u32>(di - kTileTypes));
            }
        }
    }

    int u_face[kTileTypes];
    u8 u37[kTileTypesWithRed] = {};
    int n_unseen = 0;
    u64 unseen_or_obs_mask = 0ULL;
    if (do_v28 || out_u37_opt != nullptr) {
        for (int f = 0; f < kTileTypes; ++f) {
            const int u_post = 4 - vis_draw[f];
            u37[f] = static_cast<u8>(u_post > 0 ? u_post : 0);
        }
        if (use_red) {
            const u8 unseen_red_at_k = static_cast<u8>(7U & ~seen_red_mask);
            for (int r = 0; r < 3; ++r) {
                const int ff = 4 + r * 9;
                if (((unseen_red_at_k >> static_cast<u32>(r)) & 1U) != 0U && u37[ff] > 0U) {
                    --u37[ff];
                    u37[kTileTypes + r] = 1U;
                }
            }
        }
        const int obs_t37 = use_red ? last_draw : obs_f;
        if (obs_t37 >= 0 && obs_t37 < kTileTypesWithRed) {
            ++u37[obs_t37];
        }
        if (out_u37_opt != nullptr) {
            std::memcpy(out_u37_opt, u37, sizeof(u37));
            if (out_u37_filled != nullptr) {
                *out_u37_filled = true;
            }
        }
        for (int f = 0; f < kTileTypes; ++f) {
            const int rf = (f == 4) ? 34 : ((f == 13) ? 35 : ((f == 22) ? 36 : -1));
            const int uc = static_cast<int>(u37[f]) + ((rf >= 0) ? static_cast<int>(u37[rf]) : 0);
            u_face[f] = uc;
            n_unseen += uc;
            if (uc > 0 || f == obs_f) {
                unseen_or_obs_mask |= (1ULL << static_cast<u32>(f));
            }
        }
    } else {
        for (int f = 0; f < kTileTypes; ++f) {
            int u = 4 - vis_draw[f];
            if (f == obs_f) {
                ++u;
            }
            const int uc = (u > 0) ? u : 0;
            u_face[f] = uc;
            n_unseen += uc;
            if (uc > 0 || f == obs_f) {
                unseen_or_obs_mask |= (1ULL << static_cast<u32>(f));
            }
        }
    }
    if (n_unseen <= 0) {
        for (int hero = 0; hero < kPlayers; ++hero) {
            av4[hero].last_draw_key = draw_key;
        }
        return wrote_any;
    }
    const float inv_n = 1.0F / static_cast<float>(n_unseen);

    // Pre-draw 13-tile hand of actor (subtract last_draw!)
    i8 pre_hand37[kTileTypesWithRed];
    std::memcpy(pre_hand37, s.players.hand_with_red[actor], sizeof(pre_hand37));
    if (last_draw >= 0 && last_draw < kTileTypesWithRed && pre_hand37[last_draw] > 0) {
        --pre_hand37[last_draw];
    }
    i8 pre_hand34[kTileTypes];
    std::memcpy(pre_hand34, s.players.hand[actor], sizeof(pre_hand34));
    if (pre_hand34[obs_f] > 0) {
        --pre_hand34[obs_f];
    }

    const int amc = static_cast<int>(s.players.meld_counts[actor]);
    const int tsets = (amc <= 4) ? (4 - amc) : 0;
    const int pw_h = round_i / 4;
    const int sw_actor_h = static_cast<int>(s.round.seat_wind[actor]);
    const int pw_tile = 27 + (pw_h & 3);
    const int sw_tile = 27 + (sw_actor_h & 3);

    // Reuse post-step wire ShantenOutV71::d_min[obs_f] (exact shanten of hand - obs_f) when available;
    // on tenpai draws (sh0 == 0), this skips all 4-suit DP merges and shanten metadata completely!
    const bool have_post_sh0 = (post_sh != nullptr) && (obs_f >= 0) && (obs_f < kTileTypes) &&
        (s.players.hand[actor][obs_f] > 0) && (post_sh->d_min[obs_f] < 14);
    int sh0 = 0;
    int base_c[4] = {0, 0, 0, static_cast<int>(kSuitCodeCount)};
    ShDp32 d0{};
    ShDp32 d1{};
    ShDp32 d2{};
    ShDp32 d3{};
    ShDp32 m01{};
    ShDp32 m23{};
    bool dp_ready = false;
    int base_pairs = 0;
    int base_kinds = 0;
    int base_opairs = 0;
    int base_okinds = 0;
    bool pairs_ready = false;

    auto compute_base_dp = [&]() noexcept {
        for (int r = 0; r < 9; ++r) {
            const int p5 = pow5(r);
            base_c[0] += static_cast<int>(pre_hand34[r]) * p5;
            base_c[1] += static_cast<int>(pre_hand34[9 + r]) * p5;
            base_c[2] += static_cast<int>(pre_hand34[18 + r]) * p5;
        }
        for (int h = 0; h < 7; ++h) {
            base_c[3] += static_cast<int>(pre_hand34[27 + h]) * pow5(h + 2);
        }
        d0 = unpack_dp32_cpu(shanten_word(tables, base_c[0]));
        d1 = unpack_dp32_cpu(shanten_word(tables, base_c[1]));
        d2 = unpack_dp32_cpu(shanten_word(tables, base_c[2]));
        d3 = unpack_dp32_cpu(shanten_word(tables, base_c[3]));
        m01 = merge_dp32_cpu(d0, d1);
        m23 = merge_dp32_cpu(d2, d3);
        dp_ready = true;
    };

    auto compute_pairs_meta = [&]() noexcept {
        for (int f = 0; f < kTileTypes; ++f) {
            const int c = static_cast<int>(pre_hand34[f]);
            if (c > 0) {
                ++base_kinds;
                if (c >= 2) {
                    ++base_pairs;
                }
                if (is_orphan_tile(f)) {
                    ++base_okinds;
                    if (c >= 2) {
                        ++base_opairs;
                    }
                }
            }
        }
        pairs_ready = true;
    };

    if (have_post_sh0) {
        sh0 = static_cast<int>(post_sh->d_min[obs_f]);
    } else {
        compute_base_dp();
        sh0 = combine_at_t32_cpu(m01, m23, tsets) - 1;
        if (amc == 0) {
            compute_pairs_meta();
            const int mk = (base_kinds < 7) ? (7 - base_kinds) : 0;
            const int dp = 6 - base_pairs + mk;
            const int dor = 13 - base_okinds - ((base_opairs > 0) ? 1 : 0);
            if (dp < sh0) {
                sh0 = dp;
            }
            if (dor < sh0) {
                sh0 = dor;
            }
        }
    }

    float exp_imp = 0.0F;
    float obs_imp = 0.0F;
    float actor_val_w = 0.0F;
    u64 sh_cand_mask = 0ULL;
    u64 imp_mask = 0ULL;

    const int rem_wall = (s.round.next_deck_ix > static_cast<int>(s.round.last_deck_ix))
        ? (s.round.next_deck_ix - static_cast<int>(s.round.last_deck_ix))
        : 0;
    const float wall_w = std::fmin(1.25F, 0.35F + 0.015F * static_cast<float>(rem_wall));
    const bool actor_closed = s.players.is_hand_concealed[actor];

    // A) Value/dora/wait-quality shanten improvement for sh0 >= 1 (hoisted 3-suit other_dp + fused combine!)
    if (sh0 >= 1) {
        if (!dp_ready) {
            compute_base_dp();
        }
        if (amc == 0 && !pairs_ready) {
            compute_pairs_meta();
        }

        // Pre-draw hand-value metadata of actor (G^- measurable)
        int actor_dora_pre = static_cast<int>(pre_hand37[34]) + static_cast<int>(pre_hand37[35]) +
            static_cast<int>(pre_hand37[36]);
        u32 actor_meld_flags = 0U;
        u8 actor_meld_f[kTileTypes] = {};
        for (int m = 0; m < amc && m < kMaxMelds; ++m) {
            const u16 mw = s.players.melds[actor][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            if (meld_contains_red(mw)) {
                ++actor_dora_pre;
            }
            const int tgt = meld_target_type(mw);
            if (meld_is_chi(mw)) {
                const int lo = tgt - chi_index(meld_action(mw));
                for (int k = 0; k < 3; ++k) {
                    if (lo + k >= 0 && lo + k < kTileTypes) {
                        ++actor_meld_f[lo + k];
                    }
                }
                if (sh0 == 1) {
                    actor_meld_flags |= (1U << static_cast<u32>(lo / 9));
                    if ((lo % 9) == 0 || (lo % 9) == 6) {
                        actor_meld_flags |= 8U;
                    }
                }
            } else if (tgt < 27) {
                if (tgt >= 0) {
                    actor_meld_f[tgt] =
                        static_cast<u8>(actor_meld_f[tgt] + (meld_is_kan(mw) ? 4U : 3U));
                }
                if (sh0 == 1) {
                    actor_meld_flags |= (1U << static_cast<u32>(tgt / 9));
                    if ((tgt % 9) == 0 || (tgt % 9) == 8) {
                        actor_meld_flags |= 8U;
                    }
                }
            } else {
                if (tgt < kTileTypes) {
                    actor_meld_f[tgt] =
                        static_cast<u8>(actor_meld_f[tgt] + (meld_is_kan(mw) ? 4U : 3U));
                }
                if (sh0 == 1) {
                    actor_meld_flags |= 8U;
                    if (tgt >= 31 || tgt == pw_tile || tgt == sw_tile) {
                        actor_meld_flags |= 16U;
                    }
                }
            }
        }
        for (int d = 0; d < n_dora; ++d) {
            const int di = static_cast<int>(s.round.dora_indicators[d]);
            if (di >= 0 && di < kTileTypesWithRed) {
                const int df = dora_next_face(to_tile_type(di));
                const int actor_df = static_cast<int>(s.players.hand[actor][df]) +
                    static_cast<int>(actor_meld_f[df]) - ((df == obs_f) ? 1 : 0);
                actor_dora_pre += (actor_df > 0) ? actor_df : 0;
            }
        }

        actor_val_w = (1.0F + 0.25F * std::fmin(4.0F, static_cast<float>(actor_dora_pre)) +
                       (actor_closed ? 0.30F : 0.0F)) *
            ((actor == oya) ? 1.35F : 1.0F) * wall_w;

        // Build candidate face bitmask (unseen or obs AND pre_hand34[f] < 4)
        u64 m_scan = unseen_or_obs_mask;
        while (m_scan != 0ULL) {
            const int f = std::countr_zero(m_scan);
            m_scan &= m_scan - 1ULL;
            if (static_cast<int>(pre_hand34[f]) < 4) {
                sh_cand_mask |= (1ULL << static_cast<u32>(f));
            }
        }

        if (sh_cand_mask != 0ULL) {
            // Hoist chiitoi / kokushi exact 1-tile improvement bitmask (only non-zero if tied with sh0)
            u64 special_imp_mask = 0ULL;
            if (amc == 0) {
                const int dp0 = 6 - base_pairs + ((base_kinds < 7) ? (7 - base_kinds) : 0);
                const int dor0 = 13 - base_okinds - ((base_opairs > 0) ? 1 : 0);
                const bool chk_ch = (dp0 == sh0);
                const bool chk_ko = (dor0 == sh0);
                if (chk_ch || chk_ko) {
                    const bool need_kinds = (base_kinds < 7);
                    const bool no_opairs = (base_opairs == 0);
                    u64 sm = sh_cand_mask;
                    while (sm != 0ULL) {
                        const int f = std::countr_zero(sm);
                        sm &= sm - 1ULL;
                        const int old_c = static_cast<int>(pre_hand34[f]);
                        if ((chk_ch && (old_c == 1 || (old_c == 0 && need_kinds))) ||
                            (chk_ko && is_orphan_tile(f) &&
                             (old_c == 0 || (old_c == 1 && no_opairs)))) {
                            special_imp_mask |= (1ULL << static_cast<u32>(f));
                        }
                    }
                }
            }

            // Hoist sh0 == 1 weight invariants outside the 34-tile loop
            bool base_has_th = false;
            bool base_no_honors = false;
            bool base_yk = false;
            u32 base_sm = 0U;
            u64 yk_pair_mask = 0ULL;
            if (sh0 == 1) {
                int base_honors = 0;
                int base_terms = 0;
                int suit_cnt[3] = {};
                for (int f = 0; f < kTileTypes; ++f) {
                    const int c = static_cast<int>(pre_hand34[f]);
                    if (c > 0) {
                        if (f < 27) {
                            suit_cnt[f / 9] += c;
                            const int r = f % 9;
                            if (r == 0 || r == 8) {
                                base_terms += c;
                            }
                        } else {
                            base_honors += c;
                        }
                    }
                }
                base_has_th =
                    ((actor_meld_flags & 8U) != 0U) || (base_honors > 0) || (base_terms > 0);
                base_no_honors = (base_honors == 0) && ((actor_meld_flags & 8U) == 0U);
                base_sm = (actor_meld_flags & 7U) | ((suit_cnt[0] > 0) ? 1U : 0U) |
                    ((suit_cnt[1] > 0) ? 2U : 0U) | ((suit_cnt[2] > 0) ? 4U : 0U);
                base_yk = ((actor_meld_flags & 16U) != 0U) || (pre_hand34[31] >= 3) ||
                    (pre_hand34[32] >= 3) || (pre_hand34[33] >= 3) || (pre_hand34[pw_tile] >= 3) ||
                    (pre_hand34[sw_tile] >= 3);
                if (!base_yk) {
                    if (pre_hand34[31] == 2) {
                        yk_pair_mask |= (1ULL << 31U);
                    }
                    if (pre_hand34[32] == 2) {
                        yk_pair_mask |= (1ULL << 32U);
                    }
                    if (pre_hand34[33] == 2) {
                        yk_pair_mask |= (1ULL << 33U);
                    }
                    if (pre_hand34[pw_tile] == 2) {
                        yk_pair_mask |= (1ULL << static_cast<u32>(pw_tile));
                    }
                    if (pre_hand34[sw_tile] == 2) {
                        yk_pair_mask |= (1ULL << static_cast<u32>(sw_tile));
                    }
                }
            }

            // Precompute complementary 3-suit merges once per active suit (4 merges max vs 30+!)
            u32 other_o0[4][5] = {};
            u32 other_o1[4][5] = {};
            if ((sh_cand_mask & kSuitFaceMask[0]) != 0ULL) {
                unpack_dp32_arrays(merge_dp32_cpu(d1, m23), other_o0[0], other_o1[0]);
            }
            if ((sh_cand_mask & kSuitFaceMask[1]) != 0ULL) {
                unpack_dp32_arrays(merge_dp32_cpu(d0, m23), other_o0[1], other_o1[1]);
            }
            if ((sh_cand_mask & kSuitFaceMask[2]) != 0ULL) {
                unpack_dp32_arrays(merge_dp32_cpu(m01, d3), other_o0[2], other_o1[2]);
            }
            if ((sh_cand_mask & kSuitFaceMask[3]) != 0ULL) {
                unpack_dp32_arrays(merge_dp32_cpu(m01, d2), other_o0[3], other_o1[3]);
            }

            const AivatShantenImpCtx imp_ctx{
                &tables,
                base_c,
                other_o0,
                other_o1,
                u_face,
                omote_dora34,
                sh_cand_mask,
                special_imp_mask,
                yk_pair_mask,
                base_sm,
                sh0,
                obs_f,
                inv_n,
                base_has_th,
                base_no_honors,
                base_yk,
            };
            u64* imp_ptr = do_v28 ? &imp_mask : nullptr;
            switch (tsets) {
                case 0:
                    eval_shanten_imp_loop_t<0>(imp_ctx, exp_imp, obs_imp, imp_ptr);
                    break;
                case 1:
                    eval_shanten_imp_loop_t<1>(imp_ctx, exp_imp, obs_imp, imp_ptr);
                    break;
                case 2:
                    eval_shanten_imp_loop_t<2>(imp_ctx, exp_imp, obs_imp, imp_ptr);
                    break;
                case 3:
                    eval_shanten_imp_loop_t<3>(imp_ctx, exp_imp, obs_imp, imp_ptr);
                    break;
                default:
                    eval_shanten_imp_loop_t<4>(imp_ctx, exp_imp, obs_imp, imp_ptr);
                    break;
            }
        }
    }

    const float actor_val_w_all = (sh0 >= 1)
        ? actor_val_w
        : ((1.0F + (actor_closed ? 0.30F : 0.0F)) * ((actor == oya) ? 1.35F : 1.0F) * wall_w);

    u64 seat_cw[4] = {};
    bool seat_fur[4] = {};
    for (int p = 0; p < kPlayers; ++p) {
        const u64 m = pack_can_win_mask34(s.players.can_win[p]);
        seat_cw[p] = m;
        seat_fur[p] = (p != actor && m != 0ULL) ? is_furiten(s.players, p) : false;
    }
    const u64 actor_cw = seat_cw[actor];
    u64 opp_nonfur_cw = 0ULL;
    bool any_opp_tp = false;
    for (int q = 0; q < kPlayers; ++q) {
        if (q == actor) {
            continue;
        }
        if (seat_cw[q] != 0ULL) {
            any_opp_tp = true;
            if (!seat_fur[q]) {
                opp_nonfur_cw |= seat_cw[q];
            }
        }
    }
    const bool actor_rii = s.players.riichi[actor];

    float exp_ts7[4] = {};
    float obs_ts7[4] = {};
    float exp_tsm[4] = {};
    float obs_tsm[4] = {};
    float exp_fdi_s[4] = {};
    float obs_fdi_s[4] = {};
    float exp_fdi_h[4] = {};
    float obs_fdi_h[4] = {};
    float exp_fdi_o[4] = {};
    float obs_fdi_o[4] = {};
    float exp_dng[4] = {};
    float obs_dng[4] = {};

    float exp_ts_v28[4] = {};
    float obs_ts_v28[4] = {};
    float exp_fdi_s_v28[4] = {};
    float obs_fdi_s_v28[4] = {};
    float exp_fdi_h_v28[4] = {};
    float obs_fdi_h_v28[4] = {};
    float exp_fdi_o_v28[4] = {};
    float obs_fdi_o_v28[4] = {};
    float exp_dng_v28[4] = {};
    float obs_dng_v28[4] = {};

    // B) Exact MahJax yaku+fu scoring ONLY over active win/deal-in wait faces via TZCNT
    u64 win_cand_mask = (((sh0 == 0) ? actor_cw : 0ULL) | opp_nonfur_cw) & unseen_or_obs_mask;
    while (win_cand_mask != 0ULL) {
        const int f = std::countr_zero(win_cand_mask);
        win_cand_mask &= win_cand_mask - 1ULL;
        const int u_cnt = u_face[f];
        const bool is_obs = (f == obs_f);
        const float pf = static_cast<float>(u_cnt) * inv_n;
        const u64 fbit = 1ULL << static_cast<u32>(f);
        const bool is_ts_win = (sh0 == 0) && ((actor_cw & fbit) != 0ULL);

        if (is_ts_win) {
            const int bp = exact_yaku_bp_no_ura_cpu(
                tables,
                s,
                actor,
                pre_hand37,
                f,
                true,
                omote_dora34,
                s.players.riichi[actor],
                s.players.double_riichi[actor],
                s.players.ippatsu[actor],
                is_haitei
            );
            if (bp > 0) {
                i32 sc_w[4];
                apply_win_sc100_cpu(s.round.score, actor, actor, oya, honba_i, kyotaku_i, bp, sc_w);
                float u_v28[4] = {};
                if (do_v28) {
                    eval_v28_post_win_u4(
                        sc_w,
                        s.round.init_wind,
                        round_i,
                        oya,
                        actor == oya,
                        (actor == oya) ? (honba_i + 1) : 0,
                        0,
                        *v28_cfg,
                        u_v28
                    );
                }
                for (int hero = 0; hero < kPlayers; ++hero) {
                    const Util3 du = eval_score_util_cpu(
                        sc_w,
                        s.round.init_wind,
                        round_i,
                        oya,
                        actor == oya,
                        hero
                    );
                    const float d7 = du.u7d - base_u[hero].u7d;
                    const float dm_r = du.umr - base_u[hero].umr;
                    if (u_cnt > 0) {
                        exp_ts7[hero] += pf * d7;
                        exp_tsm[hero] += pf * dm_r;
                    }
                    if (is_obs) {
                        obs_ts7[hero] += d7;
                        obs_tsm[hero] += dm_r;
                    }
                    if (do_v28) {
                        const float dv = u_v28[hero] - base_vgrp[hero];
                        if (u_cnt > 0) {
                            exp_ts_v28[hero] += pf * dv;
                        }
                        if (is_obs) {
                            obs_ts_v28[hero] += dv;
                        }
                    }
                }
            }
        } else {
            // Compute exact Ron basic points lazily per waiting non-furiten opponent q != actor
            int ron_bp[4] = {-1, -1, -1, -1};
            i32 ron_sc[4][4] = {};
            float ron_v28[4][4] = {};
            bool ron_v28_ready[4] = {};
            int first_ron_q = -1;
            for (int off = 1; off <= 3; ++off) {
                const int q = (actor + off) & 3;
                if (!seat_fur[q] && ((seat_cw[q] & fbit) != 0ULL)) {
                    if (first_ron_q < 0) {
                        first_ron_q = q;
                    }
                    const int bp = exact_yaku_bp_no_ura_cpu(
                        tables,
                        s,
                        q,
                        s.players.hand_with_red[q],
                        f,
                        false,
                        omote_dora34,
                        s.players.riichi[q],
                        s.players.double_riichi[q],
                        s.players.ippatsu[q],
                        is_haitei
                    );
                    ron_bp[q] = bp;
                    if (bp > 0) {
                        apply_win_sc100_cpu(
                            s.round.score,
                            q,
                            actor,
                            oya,
                            honba_i,
                            kyotaku_i,
                            bp,
                            ron_sc[q]
                        );
                    }
                }
            }
            auto get_ron_v28 = [&](int sp, int hero) noexcept -> float {
                if (!ron_v28_ready[sp]) {
                    eval_v28_post_win_u4(
                        ron_sc[sp],
                        s.round.init_wind,
                        round_i,
                        oya,
                        sp == oya,
                        (sp == oya) ? (honba_i + 1) : 0,
                        0,
                        *v28_cfg,
                        ron_v28[sp]
                    );
                    ron_v28_ready[sp] = true;
                }
                return ron_v28[sp][hero] - base_vgrp[hero];
            };
            if (actor_rii && first_ron_q >= 0) {
                for (int hero = 0; hero < kPlayers; ++hero) {
                    const bool hero_waits = (hero != actor) && (ron_bp[hero] >= 0);
                    const int sp = hero_waits ? hero : first_ron_q;
                    if (ron_bp[sp] <= 0) {
                        continue;
                    }
                    const Util3 du = eval_score_util_cpu(
                        ron_sc[sp],
                        s.round.init_wind,
                        round_i,
                        oya,
                        sp == oya,
                        hero
                    );
                    const float d7 = du.u7d - base_u[hero].u7d;
                    const float dv = do_v28 ? get_ron_v28(sp, hero) : 0.0F;
                    if (actor == hero) {
                        if (u_cnt > 0) {
                            exp_fdi_s[hero] += pf * d7;
                            if (do_v28) {
                                exp_fdi_s_v28[hero] += pf * dv;
                            }
                        }
                        if (is_obs) {
                            obs_fdi_s[hero] += d7;
                            if (do_v28) {
                                obs_fdi_s_v28[hero] += dv;
                            }
                        }
                    } else if (hero_waits) {
                        if (u_cnt > 0) {
                            exp_fdi_h[hero] += pf * d7;
                            if (do_v28) {
                                exp_fdi_h_v28[hero] += pf * dv;
                            }
                        }
                        if (is_obs) {
                            obs_fdi_h[hero] += d7;
                            if (do_v28) {
                                obs_fdi_h_v28[hero] += dv;
                            }
                        }
                    } else {
                        if (u_cnt > 0) {
                            exp_fdi_o[hero] += pf * d7;
                            if (do_v28) {
                                exp_fdi_o_v28[hero] += pf * dv;
                            }
                        }
                        if (is_obs) {
                            obs_fdi_o[hero] += d7;
                            if (do_v28) {
                                obs_fdi_o_v28[hero] += dv;
                            }
                        }
                    }
                }
            } else if (!actor_rii) {
                for (int hero = 0; hero < kPlayers; ++hero) {
                    int sp = -1;
                    if (actor == hero && any_opp_tp && first_ron_q >= 0) {
                        sp = first_ron_q;
                    } else if (actor != hero && ron_bp[hero] >= 0) {
                        sp = hero;
                    }
                    if (sp < 0 || ron_bp[sp] <= 0) {
                        continue;
                    }
                    const Util3 du = eval_score_util_cpu(
                        ron_sc[sp],
                        s.round.init_wind,
                        round_i,
                        oya,
                        sp == oya,
                        hero
                    );
                    const float d7 = du.u7d - base_u[hero].u7d;
                    const float dv = do_v28 ? get_ron_v28(sp, hero) : 0.0F;
                    if (u_cnt > 0) {
                        exp_dng[hero] += pf * d7;
                        if (do_v28) {
                            exp_dng_v28[hero] += pf * dv;
                        }
                    }
                    if (is_obs) {
                        obs_dng[hero] += d7;
                        if (do_v28) {
                            obs_dng_v28[hero] += dv;
                        }
                    }
                }
            }
        }
    }

    // C) VR-3 AIVAT-28 O(37) analytical draw channels (ch 16..26): Red-5, shanten-neutral
    //    dora/ukeire/wait-width upgrades, and defensive genbutsu/suji replenishment vs Riichi.
    float base_d_red5 = 0.0F;
    float base_d_dora_keep = 0.0F;
    float base_d_ukeire = 0.0F;
    float base_d_wait_w = 0.0F;
    float base_d_safe = 0.0F;
    float base_d_suji = 0.0F;
    if (do_v28) {
        // C1. Red-5 (0m/0p/0s) draw luck (strictly zero-mean over exact 37-tile U_k!)
        if (use_red) {
            const int r_unseen =
                static_cast<int>(u37[34]) + static_cast<int>(u37[35]) + static_cast<int>(u37[36]);
            const bool obs_is_red = (last_draw >= kTileTypes);
            if (r_unseen > 0 || obs_is_red) {
                base_d_red5 = (static_cast<float>(r_unseen) * inv_n - (obs_is_red ? 1.0F : 0.0F)) *
                    actor_val_w_all;
            }
        }

        // C2. Shanten-neutral omote dora draw (sh1 == sh0)
        const u64 sh_neutral_mask =
            (sh0 >= 1) ? (unseen_or_obs_mask & ~imp_mask) : (unseen_or_obs_mask & ~actor_cw);
        {
            float exp_dk = 0.0F;
            float obs_dk = 0.0F;
            u64 dm = sh_neutral_mask;
            while (dm != 0ULL) {
                const int f = std::countr_zero(dm);
                dm &= dm - 1ULL;
                const int om = static_cast<int>(omote_dora34[f]);
                if (om <= 0) {
                    continue;
                }
                const float w = static_cast<float>(om);
                const int uc = u_face[f];
                if (uc > 0) {
                    exp_dk += (static_cast<float>(uc) * inv_n) * w;
                }
                if (f == obs_f) {
                    obs_dk += w;
                }
            }
            base_d_dora_keep = (exp_dk - obs_dk) * actor_val_w_all;
        }

        // C3. Shanten-neutral ukeire / shape connectivity upgrade (sh0 >= 1 && sh1 == sh0)
        if (sh0 >= 1) {
            float exp_uk = 0.0F;
            float obs_uk = 0.0F;
            u64 um = sh_cand_mask & ~imp_mask;
            while (um != 0ULL) {
                const int f = std::countr_zero(um);
                um &= um - 1ULL;
                float sc = 0.0F;
                if (f < 27) {
                    const int r = f % 9;
                    if (r >= 1 && pre_hand34[f - 1] > 0) {
                        const int ext =
                            ((r >= 2) ? u_face[f - 2] : 0) + ((r <= 7) ? u_face[f + 1] : 0);
                        sc += static_cast<float>(ext) * ((r >= 2 && r <= 7) ? 0.12F : 0.05F);
                    }
                    if (r <= 7 && pre_hand34[f + 1] > 0) {
                        const int ext =
                            ((r >= 1) ? u_face[f - 1] : 0) + ((r <= 6) ? u_face[f + 2] : 0);
                        sc += static_cast<float>(ext) * ((r >= 1 && r <= 6) ? 0.12F : 0.05F);
                    }
                    if (r >= 2 && pre_hand34[f - 2] > 0 && pre_hand34[f - 1] == 0) {
                        sc += static_cast<float>(u_face[f - 1]) * 0.06F;
                    }
                    if (r <= 6 && pre_hand34[f + 2] > 0 && pre_hand34[f + 1] == 0) {
                        sc += static_cast<float>(u_face[f + 1]) * 0.06F;
                    }
                    if (pre_hand34[f] == 1 || pre_hand34[f] == 2) {
                        const int rem_c = u_face[f] - 1;
                        if (rem_c > 0) {
                            sc += static_cast<float>(rem_c) * 0.08F;
                        }
                    }
                    if (sc > 2.5F) {
                        sc = 2.5F;
                    }
                } else if (pre_hand34[f] == 1 || pre_hand34[f] == 2) {
                    const int rem_c = u_face[f] - 1;
                    if (rem_c > 0) {
                        const bool is_yk = (f >= 31) || (f == pw_tile) || (f == sw_tile);
                        sc = static_cast<float>(rem_c) * (is_yk ? 0.25F : 0.10F);
                    }
                }
                if (sc <= 0.0F) {
                    continue;
                }
                const int uc = u_face[f];
                if (uc > 0) {
                    exp_uk += (static_cast<float>(uc) * inv_n) * sc;
                }
                if (f == obs_f) {
                    obs_uk += sc;
                }
            }
            base_d_ukeire = (exp_uk - obs_uk) * actor_val_w_all;
        }

        // C4. Tenpai wait-width upgrade on non-winning draw (sh0 == 0 && !actor_rii)
        if (sh0 == 0 && !actor_rii) {
            int base_waits = 0;
            u64 cw_scan = actor_cw;
            while (cw_scan != 0ULL) {
                const int w = std::countr_zero(cw_scan);
                cw_scan &= cw_scan - 1ULL;
                base_waits += u_face[w];
            }
            float exp_ww = 0.0F;
            float obs_ww = 0.0F;
            u64 wm = unseen_or_obs_mask & ~actor_cw;
            while (wm != 0ULL) {
                const int f = std::countr_zero(wm);
                wm &= wm - 1ULL;
                if (static_cast<int>(pre_hand34[f]) >= 4) {
                    continue;
                }
                const int best_w =
                    compute_tenpai_best_wait_width_cpu(tables, pre_hand34, amc, u_face, f);
                const int gain = best_w - base_waits;
                if (gain <= 0) {
                    continue;
                }
                const float phi = static_cast<float>(gain) * 0.25F;
                const int uc = u_face[f];
                if (uc > 0) {
                    exp_ww += (static_cast<float>(uc) * inv_n) * phi;
                }
                if (f == obs_f) {
                    obs_ww += phi;
                }
            }
            base_d_wait_w = (exp_ww - obs_ww) * actor_val_w_all;
        }

        // C5. Defensive genbutsu & suji/dead-honor replenishment against active Riichi opponents
        if (!actor_rii) {
            u32 rii_opp_bits = 0U;
            for (int o = 0; o < 3; ++o) {
                const int op = (actor + 1 + o) & 3;
                if (s.players.riichi[op]) {
                    rii_opp_bits |= (1U << static_cast<u32>(o));
                }
            }
            if (rii_opp_bits != 0U) {
                u64 genb_local[3] = {};
                const u64* genb = genbutsu_opp3;
                if (genb == nullptr) {
                    compute_opp_genbutsu_masks_cpu(s, actor, genb_local);
                    genb = genb_local;
                }
                u64 genb_all = (1ULL << 34U) - 1ULL;
                for (int o = 0; o < 3; ++o) {
                    if (((rii_opp_bits >> static_cast<u32>(o)) & 1U) != 0U) {
                        genb_all &= genb[o];
                    }
                }
                int n_genb_in_hand = 0;
                for (int f = 0; f < kTileTypes; ++f) {
                    if (pre_hand34[f] > 0 && ((genb_all >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                        n_genb_in_hand += static_cast<int>(pre_hand34[f]);
                    }
                }
                const float inv_safe_denom = 1.0F / (1.0F + static_cast<float>(n_genb_in_hand));
                float exp_sf = 0.0F;
                float obs_sf = 0.0F;
                float exp_sj = 0.0F;
                float obs_sj = 0.0F;
                u64 sm = unseen_or_obs_mask;
                while (sm != 0ULL) {
                    const int f = std::countr_zero(sm);
                    sm &= sm - 1ULL;
                    const u64 fbit = 1ULL << static_cast<u32>(f);
                    const int uc = u_face[f];
                    if ((genb_all & fbit) != 0ULL) {
                        if (uc > 0) {
                            exp_sf += static_cast<float>(uc) * inv_n;
                        }
                        if (f == obs_f) {
                            obs_sf += 1.0F;
                        }
                    } else {
                        bool semi_safe = false;
                        if (f >= 27) {
                            // Dead/1-copy-left honor in pre-draw unseen pool (u_face[f] <= 1 -> >=3 seen)
                            semi_safe = (u_face[f] <= 1);
                        } else {
                            semi_safe = true;
                            for (int o = 0; o < 3; ++o) {
                                if (((rii_opp_bits >> static_cast<u32>(o)) & 1U) != 0U) {
                                    if (((genb[o] & fbit) == 0ULL) &&
                                        !is_suji_to_mask(genb[o], f)) {
                                        semi_safe = false;
                                        break;
                                    }
                                }
                            }
                        }
                        if (semi_safe) {
                            if (uc > 0) {
                                exp_sj += static_cast<float>(uc) * inv_n;
                            }
                            if (f == obs_f) {
                                obs_sj += 1.0F;
                            }
                        }
                    }
                }
                base_d_safe = (exp_sf - obs_sf) * inv_safe_denom;
                base_d_suji = (exp_sj - obs_sj) * inv_safe_denom;
            }
        }
    }

    const float base_d_imp = (exp_imp - obs_imp) * actor_val_w;
    for (int hero = 0; hero < kPlayers; ++hero) {
        const float d_ts7 = exp_ts7[hero] - obs_ts7[hero];
        const float d_tsm = exp_tsm[hero] - obs_tsm[hero];
        const float d_imp = base_d_imp * lev[hero];
        if (sh0 == 0) {
            if (actor == hero) {
                av4[hero].accum[kAivatOwnTsumo7d] += d_ts7;
                av4[hero].accum[kAivatOwnTsumoMr] += d_tsm;
            } else {
                av4[hero].accum[kAivatOppTsumo7d] += d_ts7;
                av4[hero].accum[kAivatOppTsumoMr] += d_tsm;
            }
        } else if (actor == hero) {
            if (sh0 == 1) {
                av4[hero].accum[kAivatOwnImp1] += d_imp;
            } else if (sh0 == 2) {
                av4[hero].accum[kAivatOwnImp2] += d_imp;
            } else {
                av4[hero].accum[kAivatOwnImp3] += d_imp;
            }
        } else {
            if (sh0 == 1) {
                av4[hero].accum[kAivatOppImp1] += d_imp;
            } else if (sh0 == 2) {
                av4[hero].accum[kAivatOppImp2] += d_imp;
            }
        }
        if (actor_rii) {
            av4[hero].accum[kAivatOwnForcedDi] += (exp_fdi_s[hero] - obs_fdi_s[hero]);
            av4[hero].accum[kAivatOppForcedToSelf] += (exp_fdi_h[hero] - obs_fdi_h[hero]);
            av4[hero].accum[kAivatOppForcedToOther] += (exp_fdi_o[hero] - obs_fdi_o[hero]);
        } else if (actor == hero) {
            av4[hero].accum[kAivatOwnDrawnDanger] += (exp_dng[hero] - obs_dng[hero]);
        } else {
            av4[hero].accum[kAivatOppDrawnChance] += (exp_dng[hero] - obs_dng[hero]);
        }
        if (do_v28) {
            const float lh = lev_vgrp[hero];
            const float d_imp28 = base_d_imp * lh;
            if (sh0 == 0) {
                const float d_ts28 = exp_ts_v28[hero] - obs_ts_v28[hero];
                if (actor == hero) {
                    v28_delta[hero][kAivat28OwnTsumoUtil] += d_ts28;
                } else {
                    v28_delta[hero][kAivat28OppTsumoUtil] += d_ts28;
                }
            } else if (actor == hero) {
                if (sh0 == 1) {
                    v28_delta[hero][kAivat28OwnImp1] += d_imp28;
                } else if (sh0 == 2) {
                    v28_delta[hero][kAivat28OwnImp2] += d_imp28;
                } else {
                    v28_delta[hero][kAivat28OwnImp3] += d_imp28;
                }
            } else {
                if (sh0 == 1) {
                    v28_delta[hero][kAivat28OppImp1] += d_imp28;
                } else if (sh0 == 2) {
                    v28_delta[hero][kAivat28OppImp2] += d_imp28;
                }
            }
            if (actor_rii) {
                v28_delta[hero][kAivat28OwnForcedDi] += (exp_fdi_s_v28[hero] - obs_fdi_s_v28[hero]);
                v28_delta[hero][kAivat28OppForcedToSelf] +=
                    (exp_fdi_h_v28[hero] - obs_fdi_h_v28[hero]);
                v28_delta[hero][kAivat28OppForcedToOther] +=
                    (exp_fdi_o_v28[hero] - obs_fdi_o_v28[hero]);
            } else if (actor == hero) {
                v28_delta[hero][kAivat28OwnDrawnDanger] += (exp_dng_v28[hero] - obs_dng_v28[hero]);
            } else {
                v28_delta[hero][kAivat28OppDrawnChance] += (exp_dng_v28[hero] - obs_dng_v28[hero]);
            }
            if (actor == hero) {
                v28_delta[hero][kAivat28OwnRed5] += base_d_red5 * lh;
                v28_delta[hero][kAivat28OwnDoraKeep] += base_d_dora_keep * lh;
                v28_delta[hero][kAivat28OwnUkeireImp] += base_d_ukeire * lh;
                v28_delta[hero][kAivat28OwnWaitWidth] += base_d_wait_w * lh;
                v28_delta[hero][kAivat28OwnSafeDraw] += base_d_safe * lh;
                v28_delta[hero][kAivat28OwnSujiSafeDraw] += base_d_suji * lh;
            } else {
                v28_delta[hero][kAivat28OppRed5] += base_d_red5 * lh;
                v28_delta[hero][kAivat28OppDoraKeep] += base_d_dora_keep * lh;
                v28_delta[hero][kAivat28OppUkeireImp] += base_d_ukeire * lh;
                v28_delta[hero][kAivat28OppWaitWidth] += base_d_wait_w * lh;
                v28_delta[hero][kAivat28OppSafeDraw] += base_d_safe * lh;
            }
        }
        av4[hero].last_draw_key = draw_key;
    }
    return true;
}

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

// Best-effort transparent hugepages hint for >= 2 MiB slabs on Linux (reduces 4 KiB TLB misses
// when VM THP is madvise-only; ignores return value so restricted kernels never fail).
inline void advise_hugepage(void* ptr, std::size_t bytes) noexcept {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    constexpr std::size_t kMinHugepageBytes = 2U * 1024U * 1024U;
    if (ptr == nullptr || bytes < kMinHugepageBytes) {
        return;
    }
    static const std::size_t kPageSize = []() noexcept -> std::size_t {
        const long ps = ::sysconf(_SC_PAGESIZE);
        return (ps > 0) ? static_cast<std::size_t>(ps) : 4096U;
    }();
    const std::uintptr_t raw_addr = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uintptr_t aligned_addr = raw_addr & ~(kPageSize - 1U);
    const std::size_t delta = static_cast<std::size_t>(raw_addr - aligned_addr);
    const std::size_t aligned_len = ((bytes + delta + kPageSize - 1U) / kPageSize) * kPageSize;
    (void)::madvise(reinterpret_cast<void*>(aligned_addr), aligned_len, MADV_HUGEPAGE);
#else
    (void)ptr;
    (void)bytes;
#endif
}

template <std::size_t kBytes>
inline void copy_packed_row_256b(void* __restrict__ dst, const void* __restrict__ src) noexcept {
    static_assert((kBytes % 256U) == 0U, "copy_packed_row_256b requires 256-byte multiple");
#if defined(__AVX512F__)
    auto* d = static_cast<char*>(dst);
    const auto* s = static_cast<const char*>(src);
    for (std::size_t off = 0U; off < kBytes; off += 256U) {
        const __m512i v0 = _mm512_loadu_si512(s + off + 0U);
        const __m512i v1 = _mm512_loadu_si512(s + off + 64U);
        const __m512i v2 = _mm512_loadu_si512(s + off + 128U);
        const __m512i v3 = _mm512_loadu_si512(s + off + 192U);
        _mm512_storeu_si512(d + off + 0U, v0);
        _mm512_storeu_si512(d + off + 64U, v1);
        _mm512_storeu_si512(d + off + 128U, v2);
        _mm512_storeu_si512(d + off + 192U, v3);
    }
#else
    std::memcpy(dst, src, kBytes);
#endif
}

template <typename T>
struct AlignedSlab {
    std::shared_ptr<void> owner;
    T* ptr = nullptr;
    std::size_t count = 0;

    AlignedSlab() = default;

    explicit AlignedSlab(std::size_t n) {
        allocate(n);
    }

    ~AlignedSlab() = default;

    AlignedSlab(const AlignedSlab&) = delete;
    AlignedSlab& operator=(const AlignedSlab&) = delete;

    AlignedSlab(AlignedSlab&& o) noexcept : owner(std::move(o.owner)), ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }

    AlignedSlab& operator=(AlignedSlab&& o) noexcept {
        if (this != &o) {
            owner = std::move(o.owner);
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }

    void allocate(std::size_t n) {
        reset();
        count = n;
        if (n == 0) {
            return;
        }
        constexpr std::size_t kHugepageAlign = 2U * 1024U * 1024U;
        const std::size_t bytes = ((n * sizeof(T) + 4095U) / 4096U) * 4096U;
        void* p = nullptr;
        int rc = 1;
        if (bytes >= kHugepageAlign) {
            rc = posix_memalign(&p, kHugepageAlign, bytes);
        }
        if (rc != 0 || p == nullptr) {
            p = nullptr;
            rc = posix_memalign(&p, 4096U, bytes);
        }
        if (rc != 0 || p == nullptr) {
            count = 0;
            throw std::bad_alloc();
        }
        advise_hugepage(p, bytes);
        std::memset(p, 0, bytes);
        try {
            owner = std::shared_ptr<void>(p, [](void* q) noexcept {
                std::free(q);
            });
        } catch (...) {
            std::free(p);
            count = 0;
            throw;
        }
        ptr = static_cast<T*>(p);
    }

    void alias(const std::shared_ptr<void>& shared_owner, T* sub_ptr, std::size_t n) noexcept {
        owner = shared_owner;
        ptr = sub_ptr;
        count = n;
    }

    void reset() noexcept {
        owner.reset();
        ptr = nullptr;
        count = 0;
    }
};

inline std::size_t align128_u32(std::size_t n) noexcept {
    return ((n + 127U) / 128U) * 128U;
}

inline int validate_wire_version(int wire_version) {
    if (wire_version != kWireVersionV72 && wire_version != kWireVersionV73 &&
        wire_version != kTpuWireVersionV8) {
        throw std::invalid_argument(
            "wire_version must be 6 (v7.2), 7 (v7.3), or 8 (v6_ext16), got " +
            std::to_string(wire_version)
        );
    }
    return wire_version;
}

inline constexpr int max_events_for_wire(int wire_version) noexcept {
    return (wire_version == kWireVersionV73) ? kMaxEventsV73 : kMaxEventsV72;
}

inline constexpr int kTokMetaU32Words = kTokMetaU16Elems / 2;
static_assert(kTokMetaU32Words == 320, "tok_meta_u16 must span 320 uint32 words (1,280 B)");

inline void validate_packed_tok_pub(int wire_version, bool packed_tok_pub) {
    if (packed_tok_pub && wire_version != kWireVersionV72 && wire_version != kTpuWireVersionV8) {
        throw std::invalid_argument(
            "packed_tok_pub is only supported for wire_version 6 (v7.2) and 8 (v6_ext16), got " +
            std::to_string(wire_version)
        );
    }
}

struct SliceU32 {
    std::size_t start = 0;
    std::size_t end = 0;
};

struct FlatPartLayout {
    int b_maj = 0;
    int b_min = 0;
    int wire_version = kWireVersionV72;
    int max_events = kMaxEventsV72;
    bool packed_tok_pub = false;
    SliceU32 maj_tok_u16;
    SliceU32 min_tok_u16;
    SliceU32 maj_tok_meta_u16;
    SliceU32 min_tok_meta_u16;
    SliceU32 maj_tok_ext_u16;
    SliceU32 min_tok_ext_u16;
    SliceU32 maj_cand_feat_u16;
    SliceU32 min_cand_feat_u16;
    SliceU32 maj_tok_tile_u32;
    SliceU32 min_tok_tile_u32;
    SliceU32 maj_ev_u32;
    SliceU32 min_ev_u32;
    SliceU32 maj_desc_bk_i8;
    SliceU32 min_desc_bk_i8;
    SliceU32 meta_i32;
    std::size_t total_words = 0;

    [[nodiscard]] std::size_t split_tail_u32() const noexcept {
        return packed_tok_pub ? maj_tok_tile_u32.start : maj_ev_u32.start;
    }
};

inline FlatPartLayout compute_flat_part_layout(
    int b_maj,
    int b_min,
    int wire_version = kWireVersionV72,
    bool packed_tok_pub = false
) {
    if (b_maj < 0 || b_min < 0) {
        throw std::invalid_argument("flat_part_slices: b_maj and b_min must be non-negative");
    }
    const int wv = validate_wire_version(wire_version);
    validate_packed_tok_pub(wv, packed_tok_pub);
    const int max_ev = max_events_for_wire(wv);
    FlatPartLayout L{};
    L.b_maj = b_maj;
    L.b_min = b_min;
    L.wire_version = wv;
    L.max_events = max_ev;
    L.packed_tok_pub = packed_tok_pub;
    const std::size_t bm = static_cast<std::size_t>(b_maj);
    const std::size_t bn = static_cast<std::size_t>(b_min);
    const std::size_t evu = static_cast<std::size_t>(max_ev);
    std::size_t cur = 0;
    auto take = [&](std::size_t raw_words) -> SliceU32 {
        const std::size_t s = cur;
        const std::size_t e = cur + align128_u32(raw_words);
        cur = e;
        return SliceU32{s, e};
    };
    if (packed_tok_pub) {
        L.maj_tok_u16 = SliceU32{0, 0};
        L.min_tok_u16 = SliceU32{0, 0};
        L.maj_tok_meta_u16 = take(bm * static_cast<std::size_t>(kTokMetaU32Words));
        L.min_tok_meta_u16 = take(bn * static_cast<std::size_t>(kTokMetaU32Words));
    } else {
        L.maj_tok_u16 = take(bm * 39U * 64U);
        L.min_tok_u16 = take(bn * 39U * 64U);
        L.maj_tok_meta_u16 = SliceU32{0, 0};
        L.min_tok_meta_u16 = SliceU32{0, 0};
    }
    if (wire_has_tok_ext(wv)) {
        L.maj_tok_ext_u16 = take(bm * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2));
        L.min_tok_ext_u16 = take(bn * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2));
    } else {
        L.maj_tok_ext_u16 = SliceU32{cur, cur};
        L.min_tok_ext_u16 = SliceU32{cur, cur};
    }
    if (wire_has_cand_feat(wv)) {
        L.maj_cand_feat_u16 = take(bm * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2));
        L.min_cand_feat_u16 = take(bn * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2));
    } else {
        L.maj_cand_feat_u16 = SliceU32{cur, cur};
        L.min_cand_feat_u16 = SliceU32{cur, cur};
    }
    if (packed_tok_pub) {
        L.maj_tok_tile_u32 = take(bm * static_cast<std::size_t>(kTokTileU32Words));
        L.min_tok_tile_u32 = take(bn * static_cast<std::size_t>(kTokTileU32Words));
    } else {
        L.maj_tok_tile_u32 = SliceU32{cur, cur};
        L.min_tok_tile_u32 = SliceU32{cur, cur};
    }
    L.maj_ev_u32 = take(bm * evu);
    L.min_ev_u32 = take(bn * evu);
    L.maj_desc_bk_i8 = take(bm * 32U * 4U);
    L.min_desc_bk_i8 = take(bn * 32U * 4U);
    L.meta_i32 = take(2U * bm + 2U * bn);
    L.total_words = cur;
    return L;
}

struct FlatPart4Layout {
    int b[4] = {0, 0, 0, 0};
    int wire_version = kWireVersionV72;
    int max_events = kMaxEventsV72;
    bool packed_tok_pub = false;
    SliceU32 tok_u16[4];
    SliceU32 tok_meta_u16[4];
    SliceU32 tok_ext_u16[4];
    SliceU32 cand_feat_u16[4];
    SliceU32 tok_tile_u32[4];
    SliceU32 ev_u32[4];
    SliceU32 desc_bk_i8[4];
    SliceU32 meta_i32;
    std::size_t total_words = 0;

    [[nodiscard]] std::size_t split_tail_u32() const noexcept {
        return packed_tok_pub ? tok_tile_u32[0].start : ev_u32[0].start;
    }
};

inline FlatPart4Layout compute_flat_part4_layout(
    int b_h,
    int b_o0,
    int b_o1,
    int b_o2,
    int wire_version = kWireVersionV72,
    bool packed_tok_pub = false
) {
    if (b_h < 0 || b_o0 < 0 || b_o1 < 0 || b_o2 < 0) {
        throw std::invalid_argument("flat_part4_slices: bucket sizes must be non-negative");
    }
    const int wv = validate_wire_version(wire_version);
    validate_packed_tok_pub(wv, packed_tok_pub);
    const int max_ev = max_events_for_wire(wv);
    const std::size_t evu = static_cast<std::size_t>(max_ev);
    FlatPart4Layout L{};
    L.b[0] = b_h;
    L.b[1] = b_o0;
    L.b[2] = b_o1;
    L.b[3] = b_o2;
    L.wire_version = wv;
    L.max_events = max_ev;
    L.packed_tok_pub = packed_tok_pub;
    std::size_t cur = 0;
    auto take = [&](std::size_t raw_words) -> SliceU32 {
        const std::size_t s = cur;
        const std::size_t e = cur + align128_u32(raw_words);
        cur = e;
        return SliceU32{s, e};
    };
    std::size_t b_sum = 0;
    if (packed_tok_pub) {
        for (int k = 0; k < 4; ++k) {
            const auto bk = static_cast<std::size_t>(L.b[k]);
            L.tok_u16[k] = SliceU32{0, 0};
            L.tok_meta_u16[k] = take(bk * static_cast<std::size_t>(kTokMetaU32Words));
            b_sum += bk;
        }
    } else {
        for (int k = 0; k < 4; ++k) {
            const auto bk = static_cast<std::size_t>(L.b[k]);
            L.tok_u16[k] = take(bk * 39U * 64U);
            L.tok_meta_u16[k] = SliceU32{0, 0};
            b_sum += bk;
        }
    }
    if (wire_has_tok_ext(wv)) {
        for (int k = 0; k < 4; ++k) {
            const auto bk = static_cast<std::size_t>(L.b[k]);
            L.tok_ext_u16[k] = take(bk * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2));
        }
    } else {
        for (int k = 0; k < 4; ++k) {
            L.tok_ext_u16[k] = SliceU32{cur, cur};
        }
    }
    if (wire_has_cand_feat(wv)) {
        for (int k = 0; k < 4; ++k) {
            const auto bk = static_cast<std::size_t>(L.b[k]);
            L.cand_feat_u16[k] = take(bk * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2));
        }
    } else {
        for (int k = 0; k < 4; ++k) {
            L.cand_feat_u16[k] = SliceU32{cur, cur};
        }
    }
    if (packed_tok_pub) {
        for (int k = 0; k < 4; ++k) {
            const auto bk = static_cast<std::size_t>(L.b[k]);
            L.tok_tile_u32[k] = take(bk * static_cast<std::size_t>(kTokTileU32Words));
        }
    } else {
        for (int k = 0; k < 4; ++k) {
            L.tok_tile_u32[k] = SliceU32{cur, cur};
        }
    }
    for (int k = 0; k < 4; ++k) {
        const auto bk = static_cast<std::size_t>(L.b[k]);
        L.ev_u32[k] = take(bk * evu);
    }
    for (int k = 0; k < 4; ++k) {
        const auto bk = static_cast<std::size_t>(L.b[k]);
        L.desc_bk_i8[k] = take(bk * 32U * 4U);
    }
    L.meta_i32 = take(2U * b_sum);
    L.total_words = cur;
    return L;
}

struct FlatRawKLayout {
    int k_steps = 0;
    int bc = 0;
    int wire_version = kWireVersionV72;
    int max_events = kMaxEventsV72;
    bool packed_tok_pub = false;
    SliceU32 tok_pub_pad128_u16;
    SliceU32 tok_meta_u16;
    SliceU32 priv_extra_u16;
    SliceU32 tok_ext_u16;
    SliceU32 cand_feat_u16;
    SliceU32 tok_tile_u32;
    SliceU32 events_u32;
    SliceU32 event_lens;
    SliceU32 desc_bk;
    SliceU32 legal_counts;
    SliceU32 b1_cd1_u8;
    SliceU32 b2_wait_u32;
    SliceU32 b2_danger_u32;
    SliceU32 actor_seat;
    std::size_t total_words = 0;

    [[nodiscard]] std::size_t split_tail_u32() const noexcept {
        return packed_tok_pub ? tok_tile_u32.start : events_u32.start;
    }

    [[nodiscard]] std::size_t lean_actor_seat_start() const noexcept {
        return b1_cd1_u8.start;
    }

    [[nodiscard]] std::size_t lean_total_words() const noexcept {
        return b1_cd1_u8.start + (actor_seat.end - actor_seat.start);
    }
};

inline FlatRawKLayout compute_flat_raw_k_layout(
    int k_steps,
    int bc,
    int wire_version = kWireVersionV72,
    bool packed_tok_pub = false
) {
    if (k_steps <= 0 || bc <= 0) {
        throw std::invalid_argument("flat_raw_k_slices: K and Bc must be positive");
    }
    const int wv = validate_wire_version(wire_version);
    validate_packed_tok_pub(wv, packed_tok_pub);
    const int max_ev = max_events_for_wire(wv);
    FlatRawKLayout L{};
    L.k_steps = k_steps;
    L.bc = bc;
    L.wire_version = wv;
    L.max_events = max_ev;
    L.packed_tok_pub = packed_tok_pub;
    const std::size_t M = static_cast<std::size_t>(k_steps) * static_cast<std::size_t>(bc);
    std::size_t cur = 0;
    auto take = [&](std::size_t raw_words) -> SliceU32 {
        const std::size_t s = cur;
        const std::size_t e = cur + align128_u32(raw_words);
        cur = e;
        return SliceU32{s, e};
    };
    // Split-BF16 prefix: tok_pub (or tok_meta_u16 when packed), priv_extra, tok_ext (v7/v8),
    // and cand_feat (v7) stay strictly BEFORE s_tail so host uploads all BF16 tensors in one
    // contiguous 1D DMA with zero width-changing bitcast.
    if (packed_tok_pub) {
        L.tok_pub_pad128_u16 = SliceU32{0, 0};
        L.tok_meta_u16 = take(M * static_cast<std::size_t>(kTokMetaU32Words));
    } else {
        L.tok_pub_pad128_u16 = take(M * 39U * 64U);
        L.tok_meta_u16 = SliceU32{0, 0};
    }
    L.priv_extra_u16 = take(M * 39U * static_cast<std::size_t>(kTpuPrivExtraColsV72 / 2));
    if (wire_has_tok_ext(wv)) {
        L.tok_ext_u16 = take(M * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2));
    } else {
        L.tok_ext_u16 = SliceU32{cur, cur};
    }
    if (wire_has_cand_feat(wv)) {
        L.cand_feat_u16 = take(M * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2));
    } else {
        L.cand_feat_u16 = SliceU32{cur, cur};
    }
    // u32 tail (starting at s_tail): tok_tile_u32 FIRST when packed, preserving exact trailing
    // b1/b2 -> actor_seat order so lean raw1_selfplay stripping works automatically.
    if (packed_tok_pub) {
        L.tok_tile_u32 = take(M * static_cast<std::size_t>(kTokTileU32Words));
    } else {
        L.tok_tile_u32 = SliceU32{cur, cur};
    }
    L.events_u32 = take(M * static_cast<std::size_t>(max_ev));
    L.event_lens = take(M);
    L.desc_bk = take(M * 32U * 4U);
    L.legal_counts = take(M);
    L.b1_cd1_u8 = take(M * 37U);
    L.b2_wait_u32 = take(M * 6U);
    L.b2_danger_u32 = take(M * 6U);
    L.actor_seat = take(M);
    L.total_words = cur;
    return L;
}

struct FlatPartBuffer {
    FlatPartLayout layout{};
    AlignedSlab<u32> flat_u32;
    AlignedSlab<i32> maj_gids;
    AlignedSlab<i32> min_gids;
    int dirty_maj = 0;
    int dirty_min = 0;
    int last_n_maj = 0;
    int last_n_min = 0;
    int last_n_alive = 0;
    bool last_overflow = false;

    void init(
        int b_maj,
        int b_min,
        int wire_version = kWireVersionV72,
        bool packed_tok_pub = false
    ) {
        layout = compute_flat_part_layout(b_maj, b_min, wire_version, packed_tok_pub);
        flat_u32.allocate(layout.total_words);
        maj_gids.allocate(static_cast<std::size_t>(b_maj));
        min_gids.allocate(static_cast<std::size_t>(b_min));
        dirty_maj = 0;
        dirty_min = 0;
        last_n_maj = 0;
        last_n_min = 0;
        last_n_alive = 0;
        last_overflow = false;
    }
};

struct FlatPart4Buffer {
    FlatPart4Layout layout{};
    AlignedSlab<u32> flat_u32;
    AlignedSlab<i32> gids[4];
    AlignedSlab<i32> counts;
    int dirty[4] = {0, 0, 0, 0};
    int last_counts[4] = {0, 0, 0, 0};
    int last_n_alive = 0;
    bool last_overflow = false;

    void init(
        int b_h,
        int b_o0,
        int b_o1,
        int b_o2,
        int wire_version = kWireVersionV72,
        bool packed_tok_pub = false
    ) {
        layout = compute_flat_part4_layout(b_h, b_o0, b_o1, b_o2, wire_version, packed_tok_pub);
        flat_u32.allocate(layout.total_words);
        counts.allocate(4U);
        for (int k = 0; k < 4; ++k) {
            const auto bk = static_cast<std::size_t>(layout.b[k]);
            gids[k].allocate(bk);
            if (bk > 0U) {
                std::fill_n(gids[k].ptr, bk, -1);
            }
            dirty[k] = 0;
            last_counts[k] = 0;
        }
        last_n_alive = 0;
        last_overflow = false;
    }
};

struct RawKFlatBuffer {
    FlatRawKLayout layout{};
    AlignedSlab<u32> flat_u32;

    void ensure(
        int k_steps,
        int bc,
        int wire_version = kWireVersionV72,
        bool packed_tok_pub = false
    ) {
        const int wv = validate_wire_version(wire_version);
        validate_packed_tok_pub(wv, packed_tok_pub);
        if (layout.k_steps == k_steps && layout.bc == bc && layout.wire_version == wv &&
            layout.packed_tok_pub == packed_tok_pub && flat_u32.ptr != nullptr) {
            return;
        }
        layout = compute_flat_raw_k_layout(k_steps, bc, wv, packed_tok_pub);
        flat_u32.allocate(layout.total_words);
    }
};

// Zero-copy split-BF16 views into a 2-bucket FlatPartBuffer (BF16 prefix + u32 tail).
struct FlatPartSplitView {
    u16* bf16_u16 = nullptr;
    std::size_t bf16_u16_len = 0;
    u32* tail_u32 = nullptr;
    std::size_t tail_u32_len = 0;
    FlatPartBuffer* fb = nullptr;
};

// Zero-copy split-BF16 views into a 4-bucket FlatPart4Buffer (BF16 prefix + u32 tail).
struct FlatPart4SplitView {
    u16* bf16_u16 = nullptr;
    std::size_t bf16_u16_len = 0;
    u32* tail_u32 = nullptr;
    std::size_t tail_u32_len = 0;
    FlatPart4Buffer* fb = nullptr;
};

// Staging descriptor for fused single-barrier pack/step + raw-K staging into raw_k_bufs_.
struct RawKStageSpec {
    int buf_slot = -1;
    int tick_in_k = 0;
    int k_steps = 0;
    bool skip_belief_targets = false;
};

// Options bundle for fused step_encode_and_pack_flat_* calls.
struct StepEncodeOpts {
    bool encode_priv = true;
    bool auto_reset = true;
    bool skip_compact = true;
    bool stop_at_kyoku = false;
    bool compute_aivat = true;
    bool encode_belief = true;
    bool ch_local_input = false;
};

// Extended per-step telemetry layout (26 x uint32):
//   [0..9]  = exact mirror of CohortBuffers::step_stats_u32
//   [10]    = post-step ev_trunc_cnt (count of lanes with event_lens[g] >= max_events)
//   [11..25]= exact 1-player Hero step/kyoku/terminal outcomes (using pre-step hero_seat_mask)
inline constexpr std::size_t kStepStatsExtCount = 26U;
inline constexpr int kStepStatCallOpp = 0;
inline constexpr int kStepStatCallCh = 1;
inline constexpr int kStepStatRiichiOpp = 2;
inline constexpr int kStepStatRiichiCh = 3;
inline constexpr int kStepStatWinLegal = 4;
inline constexpr int kStepStatWinCh = 5;
inline constexpr int kStepStatRon = 6;
inline constexpr int kStepStatTsumo = 7;
inline constexpr int kStepStatKyokuDone = 8;
inline constexpr int kStepStatTermDone = 9;
inline constexpr int kStepStatEvTrunc = 10;
inline constexpr int kStepStatHeroKyoku = 11;
inline constexpr int kStepStatHeroFuuro = 12;
inline constexpr int kStepStatHeroDamaWins = 13;
inline constexpr int kStepStatHeroOpenWins = 14;
inline constexpr int kStepStatHeroRiichiDecl = 15;
inline constexpr int kStepStatHeroWins = 16;
inline constexpr int kStepStatHeroRon = 17;
inline constexpr int kStepStatHeroTsumo = 18;
inline constexpr int kStepStatHeroCallCh = 19;
inline constexpr int kStepStatHeroDealinX4 = 20;
inline constexpr int kStepStatHeroTermSeats = 21;
inline constexpr int kStepStatHeroS1 = 22;
inline constexpr int kStepStatHeroS2 = 23;
inline constexpr int kStepStatHeroS3 = 24;
inline constexpr int kStepStatHeroS4 = 25;

// Compact per-step telemetry summary accumulated inside the single WorkPool dispatch
// (replaces per-tick Python _accumulate_hero_kyoku_outcomes and ev_trunc counting).
struct StepStatsOut {
    u32 call_opp = 0U;
    u32 call_ch = 0U;
    u32 riichi_opp = 0U;
    u32 riichi_ch = 0U;
    u32 win_legal = 0U;
    u32 win_ch = 0U;
    u32 ron = 0U;
    u32 tsumo = 0U;
    u32 kyoku_done = 0U;
    u32 term_done = 0U;
    u32 ev_trunc_cnt = 0U;
    u32 hero_kyoku = 0U;
    u32 hero_fuuro = 0U;
    u32 hero_dama_wins = 0U;
    u32 hero_open_wins = 0U;
    u32 hero_riichi_decl = 0U;
    u32 hero_wins = 0U;
    u32 hero_ron = 0U;
    u32 hero_tsumo = 0U;
    u32 hero_call_ch = 0U;
    u32 hero_dealin_x4 = 0U;
    u32 hero_term_seats = 0U;
    u32 hero_s1 = 0U;
    u32 hero_s2 = 0U;
    u32 hero_s3 = 0U;
    u32 hero_s4 = 0U;

    [[nodiscard]] float hero_dealin() const noexcept {
        return static_cast<float>(hero_dealin_x4) * 0.25F;
    }

    void load_from_u32(const u32* src) noexcept {
        call_opp = src[kStepStatCallOpp];
        call_ch = src[kStepStatCallCh];
        riichi_opp = src[kStepStatRiichiOpp];
        riichi_ch = src[kStepStatRiichiCh];
        win_legal = src[kStepStatWinLegal];
        win_ch = src[kStepStatWinCh];
        ron = src[kStepStatRon];
        tsumo = src[kStepStatTsumo];
        kyoku_done = src[kStepStatKyokuDone];
        term_done = src[kStepStatTermDone];
        ev_trunc_cnt = src[kStepStatEvTrunc];
        hero_kyoku = src[kStepStatHeroKyoku];
        hero_fuuro = src[kStepStatHeroFuuro];
        hero_dama_wins = src[kStepStatHeroDamaWins];
        hero_open_wins = src[kStepStatHeroOpenWins];
        hero_riichi_decl = src[kStepStatHeroRiichiDecl];
        hero_wins = src[kStepStatHeroWins];
        hero_ron = src[kStepStatHeroRon];
        hero_tsumo = src[kStepStatHeroTsumo];
        hero_call_ch = src[kStepStatHeroCallCh];
        hero_dealin_x4 = src[kStepStatHeroDealinX4];
        hero_term_seats = src[kStepStatHeroTermSeats];
        hero_s1 = src[kStepStatHeroS1];
        hero_s2 = src[kStepStatHeroS2];
        hero_s3 = src[kStepStatHeroS3];
        hero_s4 = src[kStepStatHeroS4];
    }

    void store_to_u32(u32* dst) const noexcept {
        dst[kStepStatCallOpp] = call_opp;
        dst[kStepStatCallCh] = call_ch;
        dst[kStepStatRiichiOpp] = riichi_opp;
        dst[kStepStatRiichiCh] = riichi_ch;
        dst[kStepStatWinLegal] = win_legal;
        dst[kStepStatWinCh] = win_ch;
        dst[kStepStatRon] = ron;
        dst[kStepStatTsumo] = tsumo;
        dst[kStepStatKyokuDone] = kyoku_done;
        dst[kStepStatTermDone] = term_done;
        dst[kStepStatEvTrunc] = ev_trunc_cnt;
        dst[kStepStatHeroKyoku] = hero_kyoku;
        dst[kStepStatHeroFuuro] = hero_fuuro;
        dst[kStepStatHeroDamaWins] = hero_dama_wins;
        dst[kStepStatHeroOpenWins] = hero_open_wins;
        dst[kStepStatHeroRiichiDecl] = hero_riichi_decl;
        dst[kStepStatHeroWins] = hero_wins;
        dst[kStepStatHeroRon] = hero_ron;
        dst[kStepStatHeroTsumo] = hero_tsumo;
        dst[kStepStatHeroCallCh] = hero_call_ch;
        dst[kStepStatHeroDealinX4] = hero_dealin_x4;
        dst[kStepStatHeroTermSeats] = hero_term_seats;
        dst[kStepStatHeroS1] = hero_s1;
        dst[kStepStatHeroS2] = hero_s2;
        dst[kStepStatHeroS3] = hero_s3;
        dst[kStepStatHeroS4] = hero_s4;
    }
};

struct StepPackFlatResult {
    int actual_tc = 0;
    FlatPartBuffer* fb = nullptr;
};

struct StepPackFlatSplitResult {
    int actual_tc = 0;
    FlatPartSplitView view{};
};

// Input/output bundle for single-barrier 2-phase 4-bucket (3-opponent) step + stage + pack.
struct StepPack3OppArgs {
    const i32* actions_ext = nullptr;
    const i32* seat_opp_slot = nullptr;
    const i32* replacement_seat_opp_slot = nullptr;
    std::array<i32, 3> default_palette{0, 0, 0};
    int b_h = 0;
    int b_o0 = 0;
    int b_o1 = 0;
    int b_o2 = 0;
    StepEncodeOpts step_opts{};
    RawKStageSpec stage{};
    i32* comb_out = nullptr;
    const u8* hero_seat_mask = nullptr;
    StepStatsOut* out_stats = nullptr;
    u8* out_bucket_id_u8 = nullptr;
    i32* out_seat_slot_i32 = nullptr;
};

struct StepPackFlat4Result {
    int actual_tc = 0;
    FlatPart4Buffer* fb = nullptr;
    std::array<i32, 3> b_slots{0, 0, 0};
    int n_strag = 0;
};

struct StepPackFlat4SplitResult {
    int actual_tc = 0;
    FlatPart4SplitView view{};
    std::array<i32, 3> b_slots{0, 0, 0};
    int n_strag = 0;
};

// Raw pointer descriptors for zero-copy 1-copy TvHostRingBridge pending pool and verified rings.
struct TvPendingPoolPointers {
    int cap = 0;
    int max_events = kMaxEventsV72;
    u16* tok_pub = nullptr;  // [cap, 39, 128]
    u16* priv_extra = nullptr;  // [cap, 39, 16]
    u32* events = nullptr;  // [cap, max_events]
    i32* event_lens = nullptr;  // [cap]
    i8* ch_desc = nullptr;  // [cap, 16]
    i8* seat = nullptr;  // [cap]
    float* weight = nullptr;  // optional [cap]
    float* u4 = nullptr;  // optional [cap, 4]
    u16* tok_ext = nullptr;  // optional [cap, 39, 16]
    u16* ch_cand_feat = nullptr;  // optional [cap, 16]
    u32* tok_tile_u32 = nullptr;  // [cap, 384] when packed_tok_pub == true
    u16* tok_meta_u16 = nullptr;  // [cap, 5, 128] when packed_tok_pub == true
    bool packed_tok_pub = false;
};

struct TvVerifiedRingPointers {
    int cap = 0;
    int max_events = kMaxEventsV72;
    u16* tok_pub = nullptr;  // [cap, 39, 128]
    u16* priv_extra = nullptr;  // [cap, 39, 16]
    u32* events = nullptr;  // [cap, max_events]
    i32* event_lens = nullptr;  // [cap]
    i8* ch_desc = nullptr;  // [cap, 16]
    float* ret = nullptr;  // optional [cap] (TerminalVerifiedRing v_ret / u_ret)
    float* rk4 = nullptr;  // optional [cap, 4, 4] (TerminalVerifiedRing v_rk4 / u_rk4)
    i8* seat = nullptr;  // optional [cap]
    i8* rank4 = nullptr;  // optional [cap, 4]
    float* weight = nullptr;  // optional [cap]
    float* u4 = nullptr;  // optional [cap, 4]
    u16* tok_ext = nullptr;  // optional [cap, 39, 16]
    u16* ch_cand_feat = nullptr;  // optional [cap, 16]
    u32* tok_tile_u32 = nullptr;  // [cap, 384] when packed_tok_pub == true
    u16* tok_meta_u16 = nullptr;  // [cap, 5, 128] when packed_tok_pub == true
    bool packed_tok_pub = false;
};

struct TvDirectCaptureArgs {
    int cohort = 0;
    float c_tv = 0.0F;
    float p_calib = 0.0F;
    int crn_group = 1;
    int total_lanes = 0;
    u64 step_seed = 0ULL;
    const u8* hero_mask = nullptr;  // optional [B]
    const i32* ch_local = nullptr;  // required [B]
    const float* u4_act = nullptr;  // optional [B, 4]
    const i32* free_slots = nullptr;  // required when n_free_avail > 0
    int n_free_avail = 0;
    i32* out_gids = nullptr;  // required [out_cap]
    i32* out_used_slots = nullptr;  // required [out_cap]
    int out_cap = -1;  // if < 0, caller guarantees >= selected count
    bool uniform_train = true;
    const i32* u4_seat_prof = nullptr;  // optional [B, 4] profile IDs
    const float* mu_u4_table = nullptr;  // optional [mu_k, 4] utility table
    int mu_k = 0;
    bool pop_from_back = false;  // false: free_slots[0..n_sel-1]; true: LIFO from end
};

// Selection parameters for zero-allocation C++ TV capture (uniform or stratified).
struct TvCaptureParams {
    float c_tv = 0.0F;
    float p_calib = 0.0F;
    int crn_group = 1;
    int total_lanes = 0;
    u64 step_seed = 0ULL;
    const u8* hero_mask = nullptr;
    bool uniform_train = false;
};

// Caller-owned preallocated scratch buffers filled in-place by select_tv_capture_into.
struct TvCaptureOutBufs {
    int capacity = 0;
    i32* out_game_id = nullptr;
    const i32* ch_local = nullptr;
    u16* out_tok_pub = nullptr;
    u16* out_priv_extra = nullptr;
    u32* out_events = nullptr;
    i32* out_event_lens = nullptr;
    i8* out_ch_desc = nullptr;
    i8* out_seat_i8 = nullptr;
    i32* out_seat_i32 = nullptr;
    float* out_weight = nullptr;
    u16* out_tok_ext = nullptr;
    u16* out_ch_cand_feat = nullptr;
    u32* out_tok_tile_u32 = nullptr;
    u16* out_tok_meta_u16 = nullptr;
};

// Zero-copy 4 KiB-aligned PrivQ packet batch for VR-2 Channel-20 Imaginary Opening-Deal CV.
struct ImagDealBatch {
    int n_kyoku = 0;
    int n_imag = 0;
    int imag_deal_m = 0;
    bool include_real = false;
    int wire_version = kWireVersionV72;
    int max_events = kMaxEventsV72;
    int cap_rows = 0;

    AlignedSlab<i32> cohort_ids;  // [n_imag]
    AlignedSlab<i32> tick_ids;  // [n_imag] (-1 if immediate cohort materialize)
    AlignedSlab<i32> game_ids;  // [n_imag]
    AlignedSlab<i32> seat_ids;  // [n_imag] opening dealer / actor seat (0..3)
    AlignedSlab<i32> draw_idx;  // [n_imag] 0 = real (if include_real), 1..M = imaginary reshuffle
    AlignedSlab<u16> tok_pub_u16;  // [n_imag, 39, 128]
    AlignedSlab<u16> tok_pub_pad128_u16;  // [n_imag, 39, 128] (aliases tok_pub_u16)
    AlignedSlab<u16> priv_extra_u16;  // [n_imag, 39, 16]
    AlignedSlab<u16> tok_ext_u16;  // [n_imag, 39, 16] (allocated iff wire_version >= 7)
    AlignedSlab<u32> events_u32;  // [n_imag, max_events]
    AlignedSlab<i32> event_lens;  // [n_imag]
    std::vector<State> states;  // populated only when store_states=true (unit tests)

    void ensure(int n_rows, int wv = kWireVersionV72) {
        static_assert(
            kTpuTokenWidthV72 == 128 && kTpuTokenFloatsV72 == 39 * 128,
            "ImagDealBatch expects 128-wide v7.2 public wire"
        );
        const int vwv = validate_wire_version(wv);
        const int mev = max_events_for_wire(vwv);
        const int need = std::max(1, n_rows);
        if (cap_rows >= need && wire_version == vwv && tok_pub_u16.ptr != nullptr) {
            return;
        }
        wire_version = vwv;
        max_events = mev;
        cap_rows = need;
        const std::size_t nu = static_cast<std::size_t>(need);
        cohort_ids.allocate(nu);
        tick_ids.allocate(nu);
        game_ids.allocate(nu);
        seat_ids.allocate(nu);
        draw_idx.allocate(nu);
        tok_pub_u16.allocate(nu * static_cast<std::size_t>(kTpuTokenFloatsV72));
        tok_pub_pad128_u16.alias(tok_pub_u16.owner, tok_pub_u16.ptr, nu * 39U * 128U);
        priv_extra_u16.allocate(
            nu * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72)
        );
        if (wire_has_tok_ext(vwv)) {
            tok_ext_u16.allocate(nu * static_cast<std::size_t>(kTpuTokExtFloatsV73));
        } else {
            tok_ext_u16.reset();
        }
        events_u32.allocate(nu * static_cast<std::size_t>(mev));
        event_lens.allocate(nu);
    }
};

struct CohortBuffers {
    int batch = 0;
    int max_tc = 0;
    int actual_tc = 0;
    int overflow_count = 0;
    int wire_version = kWireVersionV72;
    int max_events = kMaxEventsV72;
    bool packed_tok_pub = false;

    // 4 KiB-aligned slabs for zero-copy nanobind ndarray views & fast PCIe DMA.
    // Single contiguous flat_raw_k_slices(1, B, wire_version, packed_tok_pub) slab backs the
    // rollout/training fields below (512-byte aligned per slice) for single-upload self-play.
    FlatRawKLayout raw1_layout{};
    AlignedSlab<u32> raw1_u32;  // [raw1_layout.total_words]
    AlignedSlab<u16> tok_pub;  // [B, 39, 128] BF16 raw uint16 bits (aliases tok_pub_pad128)
    AlignedSlab<u16>
        tok_pub_pad128;  // [B, 39, 128] BF16 raw uint16 bits (aliased into raw1_u32, full 128 cols)
    AlignedSlab<u32>
        tok_tile_u32;  // [B, 384] packed tile bitfields (aliased into raw1_u32 iff packed_tok_pub)
    AlignedSlab<u16>
        tok_meta_u16;  // [B, 5, 128] BF16 meta rows 34..38 (aliased into raw1_u32 iff packed_tok_pub)
    AlignedSlab<u16> priv_extra;  // [B, 39, 16]  BF16 raw uint16 bits
    AlignedSlab<u16> tok_ext;  // [B, 39, 16]  BF16 raw uint16 bits (aliased iff wire_version >= 7)
    AlignedSlab<u16>
        cand_feat;  // [B, 32, 16]  BF16 raw uint16 bits (aliased iff wire_version >= 7)
    AlignedSlab<u32> events_u32;  // [B, max_events]
    AlignedSlab<i32> event_lens;  // [B]
    AlignedSlab<i8> desc_compact;  // [max_tc, 16]
    AlignedSlab<i8> desc_bk;  // [B, 32, 16] dense per-game descriptors (zero TPU gather_fusion.9!)
    AlignedSlab<i32>
        cand_action_id_bk;  // [B, 32] dense per-game external action IDs (-1 for padded slots)
    AlignedSlab<i32> cand_game_id;  // [max_tc] (padded slots = B sentinel)
    AlignedSlab<u8> cand_action_id;  // [max_tc] (0..124 external action id)
    AlignedSlab<i32> cand_offsets;  // [B]
    AlignedSlab<i32> legal_counts;  // [B]
    AlignedSlab<u8> b1_cd1_u8;  // [B, 4, 37]
    AlignedSlab<u64> b2_wait_u64;  // [B, 3]
    AlignedSlab<u64> b2_danger_u64;  // [B, 3]

    // Per-step metadata & rewards (computed before auto-reset!)
    AlignedSlab<i32> actor_seat;  // [B] seat taking the NEW observation's action
    AlignedSlab<i32> prev_actor_seat;  // [B] seat that took the action just stepped
    AlignedSlab<u8> term_done;  // [B] 1 if hanchan ended on step
    AlignedSlab<u8> kyoku_done;  // [B] 1 if kyoku ended on step
    AlignedSlab<u8>
        kyoku_open_mask;  // [B] 4-bit mask (1<<p) of !is_hand_concealed[p] on kyoku_done
    AlignedSlab<u8>
        kyoku_dama_win_mask;  // [B, 4] 1 iff seat p won concealed non-riichi on kyoku_done
    AlignedSlab<u8>
        kyoku_open_win_mask;  // [B, 4] 1 iff seat p won with open hand (!is_hand_concealed) on kyoku_done
    AlignedSlab<i8> term_rank4;  // [B, 4] final placement 0..3 per abs seat when term_done=1
    AlignedSlab<float> rewards4;  // [B, 4] terminal placement utility (arena PL) per abs seat
    AlignedSlab<float>
        ds4_pts;  // [B, 4] round score delta in raw 100-pt MahCu units per abs seat (* SCORE_UNIT_PTS=100.0 in Python)
    AlignedSlab<i32> scores4;  // [B, 4] raw score (in 100-pt units) of current state
    AlignedSlab<u64>
        game_wall_seed;  // [B] active hanchan wall seed (shared across CRN quad when crn_group==4)
    AlignedSlab<i32> quad_gen;  // [B] low 31-bit per-lane hanchan counter (matches across CRN quad)
    AlignedSlab<i32> round_key;  // [B] (round << 8) | min(honba, 255)
    AlignedSlab<i32> round_dealer;  // [B] current kyoku dealer seat (0..3)
    AlignedSlab<i32> init_dealer;  // [B] initial East-1 dealer seat (0..3, init_wind[d]==0)
    AlignedSlab<i32> kyotaku;  // [B] current riichi sticks on table

    // Per-step combat & style telemetry (exact parity with clearml_v72_tailer.py!)
    AlignedSlab<u8>
        step_call_opp;  // [B] 1 if any meld call (chi/pon/open-kan) was legal before step
    AlignedSlab<u8> step_call_chosen;  // [B] 1 if actor chose chi/pon/open-kan
    AlignedSlab<u8> step_riichi_opp;  // [B] 1 if riichi was legal before step
    AlignedSlab<u8> step_riichi_ch;  // [B] 1 if actor chose riichi
    AlignedSlab<u8> step_win_legal;  // [B] 1 if ron or tsumo was legal before step
    AlignedSlab<u8> step_win_chosen;  // [B] 1 if actor chose ron or tsumo
    AlignedSlab<u8> step_ron;  // [B] 1 if actor chose ron (deal-in by discarder)
    AlignedSlab<u8> step_tsumo;  // [B] 1 if actor chose tsumo
    AlignedSlab<u8> is_terminated;  // [B] 1 if lane is currently terminated (when auto_reset=false)
    AlignedSlab<u8> dead_cleared;  // [B] 1 once post-termination one-shot step flags are zeroed
    AlignedSlab<u8>
        fork_frozen;  // [B] 1 if lane froze on kyoku_done/term_done when stop_at_kyoku=true
    AlignedSlab<u8>
        call_opp_u8;  // [B] 1 if current state has legal chi/pon/open-kan (zero Python scan!)
    AlignedSlab<u8> riichi_opp_u8;  // [B] 1 if current state has legal riichi
    AlignedSlab<u8> win_opp_u8;  // [B] 1 if current state has legal ron/tsumo
    AlignedSlab<float> tv_weight_f32;  // [B] L1-cached G1-TV stratified capture weight in [1, 8]
    // Per-step cohort scalar sums: [call_opp, call_ch, riichi_opp, riichi_ch, win_leg, win_ch, ron, tsumo, kyoku, term]
    AlignedSlab<u32> step_stats_u32;  // [10]
    // Extended per-step telemetry: [0..9] + ev_trunc_cnt + 15 Hero step/kyoku/terminal counters
    AlignedSlab<u32> step_stats_ext_u32;  // [26]

    // VR-2 20-channel Tier-0++ AIVAT slabs (allocated ONLY when enable_aivat_vr2=true; zero overhead otherwise!)
    AlignedSlab<float> aivat_step_delta;  // [B, 4, 20] exact 1:1 CUDA VR-2 per-step scaled deltas
    AlignedSlab<float>
        aivat_kyoku_ch20;  // [B, 4, 20] per-kyoku accumulated scaled deltas (non-zero on kyoku_done)

    // VR-3 AIVAT-28 slabs (allocated lazily ONLY when set_aivat_v28(true) is called)
    AlignedSlab<float> aivat_delta28;  // [B, 4, 28] strictly zero-mean AIVAT-28 per-step deltas
    AlignedSlab<float> aivat_kyoku_ch28;  // [B, 4, 28] per-kyoku accumulated AIVAT-28 deltas
    AlignedSlab<float> aivat_kyoku_accum28;  // [B, 4, 28] running per-kyoku AIVAT-28 accumulator

    // VR-3 DrawCV-37 exact 37-tile draw emission slabs (allocated lazily ONLY when set_emit_draw_cv37(true))
    AlignedSlab<u8> draw_u37_u8;  // [B, 37] exact U_k[0..36] = (unseen_at_k) U {obs_tile37}
    AlignedSlab<i8> draw_obs_tile37;  // [B] 0..36 when draw_is_new==1, else -1
    AlignedSlab<u8>
        draw_is_new;  // [B] 1 iff !term_done && !kyoku_done && real draw happened on tick t
    AlignedSlab<u8> draw_seat;  // [B] 0..3 absolute seat that drew draw_obs_tile37
    AlignedSlab<u8> draw_is_rinshan;  // [B] 1 iff draw on tick t was dead-wall rinshan

    void allocate_aivat_v28() {
        const std::size_t n28 =
            static_cast<std::size_t>(batch) * 4U * static_cast<std::size_t>(kAivat28Channels);
        aivat_delta28.allocate(n28);
        aivat_kyoku_ch28.allocate(n28);
        aivat_kyoku_accum28.allocate(n28);
    }

    void release_aivat_v28() noexcept {
        aivat_delta28.reset();
        aivat_kyoku_ch28.reset();
        aivat_kyoku_accum28.reset();
    }

    void allocate_draw_cv37() {
        const std::size_t bu = static_cast<std::size_t>(batch);
        draw_u37_u8.allocate(bu * static_cast<std::size_t>(kTileTypesWithRed));
        draw_obs_tile37.allocate(bu);
        std::fill_n(draw_obs_tile37.ptr, bu, static_cast<i8>(-1));
        draw_is_new.allocate(bu);
        draw_seat.allocate(bu);
        draw_is_rinshan.allocate(bu);
    }

    void release_draw_cv37() noexcept {
        draw_u37_u8.reset();
        draw_obs_tile37.reset();
        draw_is_new.reset();
        draw_seat.reset();
        draw_is_rinshan.reset();
    }

    // Per-game scratch for parallel encode -> prefix-sum compact scatter
    std::vector<i8> scratch_desc;  // [B * 125 * 16]
    AlignedSlab<i32>
        work_gids;  // [B] compacted active lane indices for step_and_encode / encode_priv_only

    // Wave-8.5C reusable flat 1D u32 partition buffers keyed by (b_maj, b_min) (zero realloc on eval tail switch!)
    std::vector<std::unique_ptr<FlatPartBuffer>> flat_part_cache;

    FlatPartBuffer& get_flat_part_buf(int b_maj, int b_min) {
        for (auto& entry : flat_part_cache) {
            if (entry->layout.b_maj == b_maj && entry->layout.b_min == b_min &&
                entry->layout.wire_version == wire_version &&
                entry->layout.packed_tok_pub == packed_tok_pub) {
                return *entry;
            }
        }
        auto buf = std::make_unique<FlatPartBuffer>();
        buf->init(b_maj, b_min, wire_version, packed_tok_pub);
        FlatPartBuffer& ref = *buf;
        flat_part_cache.push_back(std::move(buf));
        return ref;
    }

    std::vector<std::unique_ptr<FlatPart4Buffer>> flat_part4_cache;

    FlatPart4Buffer& get_flat_part4_buf(int b_h, int b_o0, int b_o1, int b_o2) {
        for (auto& entry : flat_part4_cache) {
            if (entry->layout.b[0] == b_h && entry->layout.b[1] == b_o0 &&
                entry->layout.b[2] == b_o1 && entry->layout.b[3] == b_o2 &&
                entry->layout.wire_version == wire_version &&
                entry->layout.packed_tok_pub == packed_tok_pub) {
                return *entry;
            }
        }
        auto buf = std::make_unique<FlatPart4Buffer>();
        buf->init(b_h, b_o0, b_o1, b_o2, wire_version, packed_tok_pub);
        FlatPart4Buffer& ref = *buf;
        flat_part4_cache.push_back(std::move(buf));
        return ref;
    }

    // Wave-8 lazily allocated host maj/min partition slabs (eliminates TPU gather_fusion.{38..42}!)
    struct PartitionBuffers {
        int b_maj = 0;
        int b_min = 0;
        int n_maj = 0;
        int n_min = 0;
        int wire_version = kWireVersionV72;
        int max_events = kMaxEventsV72;
        bool fits = true;

        AlignedSlab<u16> maj_tok_u16;  // [b_maj, 39, 128] (aliases maj_tok_pad128_u16)
        AlignedSlab<u16> maj_tok_pad128_u16;  // [b_maj, 39, 128]
        AlignedSlab<u16> maj_tok_ext_u16;  // [b_maj, 39, 16] (iff wire_version >= 7)
        AlignedSlab<u16> maj_cand_feat_u16;  // [b_maj, 32, 16] (iff wire_version >= 7)
        AlignedSlab<u32> maj_events_u32;  // [b_maj, max_events]
        AlignedSlab<i32> maj_event_lens;  // [b_maj]
        AlignedSlab<i8> maj_desc_bk;  // [b_maj, 32, 16]
        AlignedSlab<i32> maj_legal_counts;  // [b_maj]
        AlignedSlab<i32> maj_cand_offsets;  // [b_maj]
        AlignedSlab<i32> maj_idx;  // [b_maj] (game id in 0..B-1, or B sentinel)

        AlignedSlab<u16> min_tok_u16;  // [b_min, 39, 128] (aliases min_tok_pad128_u16)
        AlignedSlab<u16> min_tok_pad128_u16;  // [b_min, 39, 128]
        AlignedSlab<u16> min_tok_ext_u16;  // [b_min, 39, 16] (iff wire_version >= 7)
        AlignedSlab<u16> min_cand_feat_u16;  // [b_min, 32, 16] (iff wire_version >= 7)
        AlignedSlab<u32> min_events_u32;  // [b_min, max_events]
        AlignedSlab<i32> min_event_lens;  // [b_min]
        AlignedSlab<i8> min_desc_bk;  // [b_min, 32, 16]
        AlignedSlab<i32> min_legal_counts;  // [b_min]
        AlignedSlab<i32> min_cand_offsets;  // [b_min]
        AlignedSlab<i32> min_idx;  // [b_min] (game id in 0..B-1, or B sentinel)

        AlignedSlab<i32> inv_slot;  // [B] slot in maj (!use_minor) or min (use_minor)
        AlignedSlab<u8> use_minor_u8;  // [B] exact 0/1 partition mask

        void ensure(int b_total, int bm, int bn, int wv = kWireVersionV72) {
            static_assert(
                kTpuTokenWidthV72 == 128 && kTpuTokenFloatsV72 == 39 * 128,
                "PartitionBuffers expects 128-wide v7.2 public wire"
            );
            if (bm < 0 || bn < 0) {
                throw std::invalid_argument(
                    "pack_partitioned_step: b_maj and b_min must be non-negative"
                );
            }
            const int vwv = validate_wire_version(wv);
            const int mev = max_events_for_wire(vwv);
            if (b_maj == bm && b_min == bn && wire_version == vwv &&
                static_cast<int>(inv_slot.count) == b_total) {
                return;
            }
            b_maj = bm;
            b_min = bn;
            wire_version = vwv;
            max_events = mev;
            const std::size_t evu = static_cast<std::size_t>(mev);
            maj_tok_pad128_u16.allocate(static_cast<std::size_t>(bm) * 39U * 128U);
            maj_tok_u16.alias(
                maj_tok_pad128_u16.owner,
                maj_tok_pad128_u16.ptr,
                static_cast<std::size_t>(bm) * static_cast<std::size_t>(kTpuTokenFloatsV72)
            );
            maj_events_u32.allocate(static_cast<std::size_t>(bm) * evu);
            maj_event_lens.allocate(static_cast<std::size_t>(bm));
            maj_desc_bk.allocate(static_cast<std::size_t>(bm) * 32U * 16U);
            maj_legal_counts.allocate(static_cast<std::size_t>(bm));
            maj_cand_offsets.allocate(static_cast<std::size_t>(bm));
            maj_idx.allocate(static_cast<std::size_t>(bm));

            min_tok_pad128_u16.allocate(static_cast<std::size_t>(bn) * 39U * 128U);
            min_tok_u16.alias(
                min_tok_pad128_u16.owner,
                min_tok_pad128_u16.ptr,
                static_cast<std::size_t>(bn) * static_cast<std::size_t>(kTpuTokenFloatsV72)
            );
            min_events_u32.allocate(static_cast<std::size_t>(bn) * evu);
            min_event_lens.allocate(static_cast<std::size_t>(bn));
            min_desc_bk.allocate(static_cast<std::size_t>(bn) * 32U * 16U);
            min_legal_counts.allocate(static_cast<std::size_t>(bn));
            min_cand_offsets.allocate(static_cast<std::size_t>(bn));
            min_idx.allocate(static_cast<std::size_t>(bn));

            if (wire_has_tok_ext(vwv)) {
                maj_tok_ext_u16.allocate(
                    static_cast<std::size_t>(bm) * static_cast<std::size_t>(kTpuTokExtFloatsV73)
                );
                min_tok_ext_u16.allocate(
                    static_cast<std::size_t>(bn) * static_cast<std::size_t>(kTpuTokExtFloatsV73)
                );
            } else {
                maj_tok_ext_u16.reset();
                min_tok_ext_u16.reset();
            }
            if (wire_has_cand_feat(vwv)) {
                maj_cand_feat_u16.allocate(
                    static_cast<std::size_t>(bm) * static_cast<std::size_t>(kTpuCandFeatFloatsV73)
                );
                min_cand_feat_u16.allocate(
                    static_cast<std::size_t>(bn) * static_cast<std::size_t>(kTpuCandFeatFloatsV73)
                );
            } else {
                maj_cand_feat_u16.reset();
                min_cand_feat_u16.reset();
            }

            inv_slot.allocate(static_cast<std::size_t>(b_total));
            use_minor_u8.allocate(static_cast<std::size_t>(b_total));
        }
    };

    PartitionBuffers part;

    void init(
        int b,
        int tc_mult = 16,
        bool enable_aivat_vr2 = false,
        int wv = kWireVersionV72,
        bool packed = false
    ) {
        static_assert(
            kTpuTokenWidthV72 == 128 && kTpuTokenFloatsV72 == 39 * 128,
            "CohortBuffers expects 128-wide v7.2 public wire"
        );
        wire_version = validate_wire_version(wv);
        validate_packed_tok_pub(wire_version, packed);
        packed_tok_pub = packed;
        max_events = max_events_for_wire(wire_version);
        batch = b;
        max_tc = b * tc_mult;
        const std::size_t bu = static_cast<std::size_t>(b);
        const std::size_t evu = static_cast<std::size_t>(max_events);

        // Back all rollout/training fields directly in ONE 4 KiB-aligned raw1_u32 slab
        // (exact flat_raw_k_slices(1, b, wire_version, packed_tok_pub) layout, 512-byte aligned).
        raw1_layout = compute_flat_raw_k_layout(1, b, wire_version, packed_tok_pub);
        raw1_u32.allocate(raw1_layout.total_words);
        auto bind_raw1 = [&](auto& slab, const SliceU32& sl, std::size_t elem_count) {
            using ElemT = std::remove_pointer_t<decltype(slab.ptr)>;
            slab.alias(
                raw1_u32.owner,
                static_cast<ElemT*>(static_cast<void*>(raw1_u32.ptr + sl.start)),
                elem_count
            );
        };
        if (packed_tok_pub) {
            tok_pub_pad128.reset();
            tok_pub.reset();
            bind_raw1(
                tok_meta_u16,
                raw1_layout.tok_meta_u16,
                bu * static_cast<std::size_t>(kTokMetaU16Elems)
            );
            bind_raw1(
                tok_tile_u32,
                raw1_layout.tok_tile_u32,
                bu * static_cast<std::size_t>(kTokTileU32Words)
            );
        } else {
            tok_meta_u16.reset();
            tok_tile_u32.reset();
            bind_raw1(tok_pub_pad128, raw1_layout.tok_pub_pad128_u16, bu * 39U * 128U);
            tok_pub.alias(
                tok_pub_pad128.owner,
                tok_pub_pad128.ptr,
                bu * static_cast<std::size_t>(kTpuTokenFloatsV72)
            );
        }
        bind_raw1(
            priv_extra,
            raw1_layout.priv_extra_u16,
            bu * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72)
        );
        if (wire_has_tok_ext(wire_version)) {
            bind_raw1(
                tok_ext,
                raw1_layout.tok_ext_u16,
                bu * static_cast<std::size_t>(kTpuTokExtFloatsV73)
            );
        } else {
            tok_ext.reset();
        }
        if (wire_has_cand_feat(wire_version)) {
            bind_raw1(
                cand_feat,
                raw1_layout.cand_feat_u16,
                bu * static_cast<std::size_t>(kTpuCandFeatFloatsV73)
            );
        } else {
            cand_feat.reset();
        }
        bind_raw1(events_u32, raw1_layout.events_u32, bu * evu);
        bind_raw1(event_lens, raw1_layout.event_lens, bu);
        desc_compact.allocate(static_cast<std::size_t>(max_tc) * 16U);
        bind_raw1(desc_bk, raw1_layout.desc_bk, bu * 32U * 16U);
        cand_action_id_bk.allocate(bu * 32U);
        std::fill_n(cand_action_id_bk.ptr, bu * 32U, -1);
        cand_game_id.allocate(static_cast<std::size_t>(max_tc));
        cand_action_id.allocate(static_cast<std::size_t>(max_tc));
        cand_offsets.allocate(bu);
        bind_raw1(legal_counts, raw1_layout.legal_counts, bu);
        bind_raw1(b1_cd1_u8, raw1_layout.b1_cd1_u8, bu * 4U * 37U);
        bind_raw1(b2_wait_u64, raw1_layout.b2_wait_u32, bu * 3U);
        bind_raw1(b2_danger_u64, raw1_layout.b2_danger_u32, bu * 3U);

        bind_raw1(actor_seat, raw1_layout.actor_seat, bu);
        prev_actor_seat.allocate(bu);
        term_done.allocate(static_cast<std::size_t>(b));
        kyoku_done.allocate(static_cast<std::size_t>(b));
        kyoku_open_mask.allocate(static_cast<std::size_t>(b));
        kyoku_dama_win_mask.allocate(static_cast<std::size_t>(b) * 4U);
        kyoku_open_win_mask.allocate(static_cast<std::size_t>(b) * 4U);
        term_rank4.allocate(static_cast<std::size_t>(b) * 4U);
        rewards4.allocate(static_cast<std::size_t>(b) * 4U);
        ds4_pts.allocate(static_cast<std::size_t>(b) * 4U);
        scores4.allocate(static_cast<std::size_t>(b) * 4U);
        game_wall_seed.allocate(static_cast<std::size_t>(b));
        quad_gen.allocate(static_cast<std::size_t>(b));
        round_key.allocate(static_cast<std::size_t>(b));
        round_dealer.allocate(static_cast<std::size_t>(b));
        init_dealer.allocate(static_cast<std::size_t>(b));
        kyotaku.allocate(static_cast<std::size_t>(b));

        step_call_opp.allocate(static_cast<std::size_t>(b));
        step_call_chosen.allocate(static_cast<std::size_t>(b));
        step_riichi_opp.allocate(static_cast<std::size_t>(b));
        step_riichi_ch.allocate(static_cast<std::size_t>(b));
        step_win_legal.allocate(static_cast<std::size_t>(b));
        step_win_chosen.allocate(static_cast<std::size_t>(b));
        step_ron.allocate(static_cast<std::size_t>(b));
        step_tsumo.allocate(static_cast<std::size_t>(b));
        is_terminated.allocate(static_cast<std::size_t>(b));
        dead_cleared.allocate(static_cast<std::size_t>(b));
        fork_frozen.allocate(static_cast<std::size_t>(b));
        call_opp_u8.allocate(bu);
        riichi_opp_u8.allocate(bu);
        win_opp_u8.allocate(bu);
        tv_weight_f32.allocate(bu);
        std::fill_n(tv_weight_f32.ptr, bu, 1.0F);
        step_stats_u32.allocate(10U);
        step_stats_ext_u32.allocate(kStepStatsExtCount);
        if (enable_aivat_vr2) {
            aivat_step_delta.allocate(
                static_cast<std::size_t>(b) * 4U * static_cast<std::size_t>(kAivatChannels)
            );
            aivat_kyoku_ch20.allocate(
                static_cast<std::size_t>(b) * 4U * static_cast<std::size_t>(kAivatChannels)
            );
        }

        scratch_desc.assign(static_cast<std::size_t>(b) * 125U * 16U, 0);
        work_gids.allocate(bu);
    }
};

// Pure Plackett-Luce RiichiDev / Arena utility vector (mean-zero, matched to Hydra3 --utility-mode arena)
// Matches hydra3_cpp/cuda/v72/common/v72_rl_ops.cu: (+90, +50, -10, -130) / 120.
// Note: Host emits exact final ranks (0..3) and raw score deltas; Python/JAX maps ranks -> exact u4!

class WorkPool {
public:
    explicit WorkPool(int n_threads)
        : n_(std::max(1, n_threads)),
          slots_(
              n_ > 1 ? std::make_unique<WorkerSlot[]>(static_cast<std::size_t>(n_ - 1)) : nullptr
          ) {
        if (n_ > 1) {
            workers_.reserve(static_cast<std::size_t>(n_ - 1));
            for (int w = 0; w < n_ - 1; ++w) {
                workers_.emplace_back([this, w] {
                    worker_main(w);
                });
            }
        }
    }

    ~WorkPool() {
        if (n_ > 1) {
            stop_.store(true, std::memory_order_release);
            const std::uint64_t gen = job_gen_.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
            for (int w = 0; w < n_ - 1; ++w) {
                WorkerSlot& slot = slots_[static_cast<std::size_t>(w)];
                slot.wake_gen.store(gen, std::memory_order_seq_cst);
                if (slot.parked.load(std::memory_order_seq_cst)) {
                    slot.wake_gen.notify_one();
                }
            }
            for (auto& w : workers_) {
                if (w.joinable()) {
                    w.join();
                }
            }
        }
    }

    WorkPool(const WorkPool&) = delete;
    WorkPool& operator=(const WorkPool&) = delete;

    template <typename Fn>
    void parallel_for_dynamic(int total, int chunk, const Fn& fn) {
        const BusyGuard busy_guard(busy_);
        if (total <= 0) {
            return;
        }
        const int eff_chunk = std::max(1, chunk);
        const int max_workers = n_ - 1;
        const std::int64_t n_chunks =
            (static_cast<std::int64_t>(total) + static_cast<std::int64_t>(eff_chunk) - 1) /
            static_cast<std::int64_t>(eff_chunk);
        const int want_workers =
            static_cast<int>(std::clamp<std::int64_t>(n_chunks - 1, 0, max_workers));
        if (want_workers == 0) {
            fn(0, total);
            return;
        }

        run_all_mode_ = false;
        job_ctx_ = static_cast<const void*>(&fn);
        job_trampoline_ = [](const void* ctx, int lo, int hi) {
            (*static_cast<const Fn*>(ctx))(lo, hi);
        };
        total_ = total;
        chunk_ = eff_chunk;
        first_exc_ = nullptr;
        next_.store(0, std::memory_order_relaxed);
        active_workers_.store(want_workers, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_relaxed);

        const std::uint64_t gen = job_gen_.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
        for (int w = 0; w < want_workers; ++w) {
            WorkerSlot& slot = slots_[static_cast<std::size_t>(w)];
            slot.wake_gen.store(gen, std::memory_order_seq_cst);
            if (slot.parked.load(std::memory_order_seq_cst)) {
                slot.wake_gen.notify_one();
            }
        }

        run_loop();
        wait_workers(want_workers);
    }

    // Launch `total_threads = clamp(requested_threads, 1, n_)` threads where EVERY thread
    // `tid in [0, total_threads)` (tid 0 = caller, tid 1..total_threads-1 = pool workers)
    // is guaranteed to invoke `fn(tid, total_threads)` exactly once. Supports deadlock-free
    // in-pool spin barriers between multi-phase parallel passes within ONE WorkPool dispatch.
    template <typename Fn>
    void parallel_run_all(int requested_threads, const Fn& fn) {
        const BusyGuard busy_guard(busy_);
        const int total_threads = std::clamp(requested_threads, 1, n_);
        const int want_workers = total_threads - 1;
        if (want_workers == 0) {
            fn(0, 1);
            return;
        }

        run_all_mode_ = true;
        run_all_threads_ = total_threads;
        job_ctx_ = static_cast<const void*>(&fn);
        run_all_trampoline_ = [](const void* ctx, int tid, int n_thr) {
            (*static_cast<const Fn*>(ctx))(tid, n_thr);
        };
        first_exc_ = nullptr;
        active_workers_.store(want_workers, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_relaxed);

        const std::uint64_t gen = job_gen_.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
        for (int w = 0; w < want_workers; ++w) {
            WorkerSlot& slot = slots_[static_cast<std::size_t>(w)];
            slot.wake_gen.store(gen, std::memory_order_seq_cst);
            if (slot.parked.load(std::memory_order_seq_cst)) {
                slot.wake_gen.notify_one();
            }
        }

        run_all_once(0);
        wait_workers(want_workers);
    }

    static void spin_pause() noexcept {
        cpu_pause();
    }

    // Rollout-scoped adaptive busy-spin window in microseconds (clamped [0, 5000]).
    // When 0 (default for update/eval/tests/idle), workers keep the short 512-iter pause spin
    // then park via futex. When > 0 during tight rollout loops, workers spin in 64-pause batches
    // checking steady_clock once per batch to bridge inter-tick gaps without kernel futex stalls.
    void set_rollout_spin_us(int us) noexcept {
        rollout_spin_us_.store(std::clamp(us, 0, kMaxRolloutSpinUs), std::memory_order_release);
    }

    [[nodiscard]] int rollout_spin_us() const noexcept {
        return rollout_spin_us_.load(std::memory_order_acquire);
    }

    [[nodiscard]] int num_threads() const noexcept {
        return n_;
    }

private:
    struct BusyGuard {
        std::atomic<bool>& flag;

        explicit BusyGuard(std::atomic<bool>& f) : flag(f) {
            bool expected = false;
            if (!flag.compare_exchange_strong(
                    expected,
                    true,
                    std::memory_order_acq_rel,
                    std::memory_order_acquire
                )) {
                throw std::logic_error("WorkPool: concurrent or nested reentrancy detected");
            }
        }

        ~BusyGuard() {
            flag.store(false, std::memory_order_release);
        }

        BusyGuard(const BusyGuard&) = delete;
        BusyGuard& operator=(const BusyGuard&) = delete;
    };

    struct alignas(64) WorkerSlot {
        std::atomic<std::uint64_t> wake_gen{0ULL};
        std::atomic<bool> parked{false};
    };

    static constexpr int kWorkerSpinPauseIters = 512;
    static constexpr int kWorkerSpinYieldIters = 2;
    static constexpr int kMainSpinPauseIters = 512;
    static constexpr int kAdaptiveSpinBatchIters = 64;
    static constexpr int kMaxRolloutSpinUs = 5000;

    static void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
        __asm__ __volatile__("yield" ::: "memory");
#else
        std::this_thread::yield();
#endif
    }

    void wait_workers(int want_workers) {
        int done = done_count_.load(std::memory_order_acquire);
        if (done < want_workers) {
            const int spin_us = rollout_spin_us_.load(std::memory_order_acquire);
            if (spin_us <= 0) {
                for (int spin = 0; spin < kMainSpinPauseIters && done < want_workers; ++spin) {
                    cpu_pause();
                    done = done_count_.load(std::memory_order_acquire);
                }
            } else {
                for (int spin = 0; spin < kAdaptiveSpinBatchIters && done < want_workers; ++spin) {
                    cpu_pause();
                    done = done_count_.load(std::memory_order_acquire);
                }
                if (done < want_workers) {
                    const auto t_start = std::chrono::steady_clock::now();
                    while (done < want_workers) {
                        const int cur_spin_us = rollout_spin_us_.load(std::memory_order_relaxed);
                        if (cur_spin_us <= 0) {
                            break;
                        }
                        for (int spin = 0; spin < kAdaptiveSpinBatchIters && done < want_workers;
                             ++spin) {
                            cpu_pause();
                            done = done_count_.load(std::memory_order_acquire);
                        }
                        if (done >= want_workers) {
                            break;
                        }
                        const auto elapsed_us =
                            std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t_start
                            )
                                .count();
                        if (elapsed_us >= static_cast<std::int64_t>(cur_spin_us)) {
                            break;
                        }
                    }
                }
            }
            if (done < want_workers) {
                main_parked_.store(true, std::memory_order_seq_cst);
                while ((done = done_count_.load(std::memory_order_seq_cst)) < want_workers) {
                    done_count_.wait(done, std::memory_order_acquire);
                }
                main_parked_.store(false, std::memory_order_relaxed);
            }
        }
        if (first_exc_) {
            std::exception_ptr ex = first_exc_;
            first_exc_ = nullptr;
            std::rethrow_exception(ex);
        }
    }

    void worker_main(int w) {
        WorkerSlot& slot = slots_[static_cast<std::size_t>(w)];
        std::uint64_t seen_gen = 0ULL;
        while (true) {
            std::uint64_t cur = slot.wake_gen.load(std::memory_order_acquire);
            if (cur == seen_gen) {
                const int spin_us = rollout_spin_us_.load(std::memory_order_acquire);
                if (spin_us <= 0) {
                    for (int spin = 0; spin < kWorkerSpinPauseIters && cur == seen_gen; ++spin) {
                        cpu_pause();
                        cur = slot.wake_gen.load(std::memory_order_acquire);
                    }
                    if constexpr (kWorkerSpinYieldIters > 0) {
                        for (int y = 0; y < kWorkerSpinYieldIters && cur == seen_gen; ++y) {
                            std::this_thread::yield();
                            cur = slot.wake_gen.load(std::memory_order_acquire);
                        }
                    }
                } else {
                    for (int spin = 0; spin < kAdaptiveSpinBatchIters && cur == seen_gen; ++spin) {
                        cpu_pause();
                        cur = slot.wake_gen.load(std::memory_order_acquire);
                    }
                    if (cur == seen_gen && !stop_.load(std::memory_order_acquire)) {
                        const auto t_start = std::chrono::steady_clock::now();
                        while (cur == seen_gen) {
                            const int cur_spin_us =
                                rollout_spin_us_.load(std::memory_order_relaxed);
                            if (cur_spin_us <= 0 || stop_.load(std::memory_order_acquire)) {
                                break;
                            }
                            for (int spin = 0; spin < kAdaptiveSpinBatchIters && cur == seen_gen;
                                 ++spin) {
                                cpu_pause();
                                cur = slot.wake_gen.load(std::memory_order_acquire);
                            }
                            if (cur != seen_gen || stop_.load(std::memory_order_acquire)) {
                                break;
                            }
                            const auto elapsed_us =
                                std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now() - t_start
                                )
                                    .count();
                            if (elapsed_us >= static_cast<std::int64_t>(cur_spin_us)) {
                                break;
                            }
                        }
                    }
                }
                if (cur == seen_gen && !stop_.load(std::memory_order_acquire)) {
                    slot.parked.store(true, std::memory_order_seq_cst);
                    while ((cur = slot.wake_gen.load(std::memory_order_seq_cst)) == seen_gen &&
                           !stop_.load(std::memory_order_acquire)) {
                        slot.wake_gen.wait(seen_gen, std::memory_order_acquire);
                    }
                    slot.parked.store(false, std::memory_order_relaxed);
                }
            }
            seen_gen = cur;
            if (stop_.load(std::memory_order_acquire)) {
                break;
            }
            const int target = active_workers_.load(std::memory_order_relaxed);
            if (run_all_mode_) {
                run_all_once(w + 1);
            } else {
                run_loop();
            }
            if (done_count_.fetch_add(1, std::memory_order_seq_cst) + 1 == target) {
                if (main_parked_.load(std::memory_order_seq_cst)) {
                    done_count_.notify_one();
                }
            }
        }
    }

    void run_all_once(int tid) noexcept {
        const int n_thr = run_all_threads_;
        const void* ctx = job_ctx_;
        auto tramp = run_all_trampoline_;
        try {
            tramp(ctx, tid, n_thr);
        } catch (...) {
            const std::lock_guard<std::mutex> lock(exc_mu_);
            if (!first_exc_) {
                first_exc_ = std::current_exception();
            }
        }
    }

    void run_loop() noexcept {
        const int tot = total_;
        const int ch = chunk_;
        const void* ctx = job_ctx_;
        auto tramp = job_trampoline_;
        try {
            while (true) {
                const int lo = next_.fetch_add(ch, std::memory_order_relaxed);
                if (lo >= tot) {
                    break;
                }
                const int hi = std::min(lo + ch, tot);
                tramp(ctx, lo, hi);
            }
        } catch (...) {
            next_.store(tot, std::memory_order_relaxed);
            const std::lock_guard<std::mutex> lock(exc_mu_);
            if (!first_exc_) {
                first_exc_ = std::current_exception();
            }
        }
    }

    int n_ = 1;
    std::unique_ptr<WorkerSlot[]> slots_;
    std::vector<std::thread> workers_;
    alignas(64) std::atomic<std::uint64_t> job_gen_{0ULL};
    alignas(64) std::atomic<int> active_workers_{0};
    alignas(64) std::atomic<int> done_count_{0};
    alignas(64) std::atomic<bool> main_parked_{false};
    alignas(64) std::atomic<int> next_{0};
    alignas(64) std::atomic<int> rollout_spin_us_{0};
    std::atomic<bool> stop_{false};
    std::atomic<bool> busy_{false};
    std::mutex exc_mu_;
    std::exception_ptr first_exc_{};
    bool run_all_mode_ = false;
    int run_all_threads_ = 1;
    int total_ = 0;
    int chunk_ = 8;
    const void* job_ctx_ = nullptr;
    void (*job_trampoline_)(const void*, int, int) = nullptr;
    void (*run_all_trampoline_)(const void*, int, int) = nullptr;
};

class MahCuTpuPool {
public:
    MahCuTpuPool(
        const std::string& tables_dir,
        int batch_per_cohort,
        int num_cohorts,
        int num_threads,
        u64 seed,
        int rank = 0,
        int tc_mult = 16,
        bool privq_factorization_a = false,
        int crn_group = 1,
        bool fork_per_seat_draw_queues = true,
        bool enable_aivat_vr2 = false,
        int wire_version = kWireVersionV72,
        bool packed_tok_pub = false
    )
        : batch_(validate_positive("batch_per_cohort", batch_per_cohort)),
          num_cohorts_(validate_positive("num_cohorts", num_cohorts)),
          tc_mult_(validate_positive("tc_mult", tc_mult)),
          base_seed_(seed),
          rank_(rank),
          crn_group_(crn_group),
          fork_per_seat_draw_queues_(fork_per_seat_draw_queues),
          enable_aivat_vr2_(enable_aivat_vr2),
          wire_version_(validate_wire_version(wire_version)),
          max_events_(max_events_for_wire(wire_version_)),
          packed_tok_pub_(packed_tok_pub),
          pool_(
              num_threads > 0 ? num_threads
                              : std::max(1, static_cast<int>(std::thread::hardware_concurrency()))
          ) {
        validate_packed_tok_pub(wire_version_, packed_tok_pub_);
        if (static_cast<std::int64_t>(batch_) * static_cast<std::int64_t>(tc_mult_) >
            static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("MahCuTpuPool: batch_per_cohort * tc_mult overflows int");
        }
        if (crn_group_ != 1 && crn_group_ != 4) {
            throw std::invalid_argument("MahCuTpuPool: crn_group must be 1 or 4");
        }
        if (crn_group_ == 4 && (batch_ % 4) != 0) {
            throw std::invalid_argument(
                "MahCuTpuPool: crn_group=4 requires batch_per_cohort divisible by 4"
            );
        }
        std::string err;
        if (!load_tables(tables_dir, table_set_, err)) {
            throw std::runtime_error("Failed to load MahCu tables from " + tables_dir + ": " + err);
        }
        tables_ = table_set_.view;
        rules_ = RuleConfig::tenhou_houou();
        ecfg_.rules = rules_;
        ecfg_.fused_riichi = true;
        ecfg_.crn_round_wall_key = true;
        ecfg_.per_seat_draw_queues = false;
        meta_ = V72EncodeMeta{};
        meta_.privq_factorization_a = privq_factorization_a;
        aivat_v28_cfg_.vgrp = nullptr;
        aivat_v28_cfg_.vgrp_rules = vr2_detail::vgrp_rules_from_rule_config(rules_, 7);
        aivat_v28_cfg_.use_red_fives = rules_.use_red_fives;
        aivat_v28_cfg_.vgrp_gen = 0U;
        aivat_v28_cfg_.refresh_u4_bits();

        states_.resize(static_cast<std::size_t>(num_cohorts_));
        seeds_.resize(static_cast<std::size_t>(num_cohorts_));
        deals_.resize(static_cast<std::size_t>(num_cohorts_));
        game_gen_.resize(static_cast<std::size_t>(num_cohorts_));
        bufs_.resize(static_cast<std::size_t>(num_cohorts_));
        if (enable_aivat_vr2_) {
            aivat_states_.resize(static_cast<std::size_t>(num_cohorts_));
            aivat_kyoku_accum_.resize(static_cast<std::size_t>(num_cohorts_));
            aivat_util_cache_.resize(static_cast<std::size_t>(num_cohorts_));
        }

        for (int c = 0; c < num_cohorts_; ++c) {
            states_[c].resize(static_cast<std::size_t>(batch_));
            seeds_[c].resize(static_cast<std::size_t>(batch_));
            deals_[c].assign(static_cast<std::size_t>(batch_), 0U);
            game_gen_[c].assign(static_cast<std::size_t>(batch_), 0ULL);
            bufs_[c].init(batch_, tc_mult_, enable_aivat_vr2_, wire_version_, packed_tok_pub_);
            if (enable_aivat_vr2_) {
                aivat_states_[c].resize(static_cast<std::size_t>(batch_) * 4U);
                aivat_kyoku_accum_[c].assign(
                    static_cast<std::size_t>(batch_) * 4U *
                        static_cast<std::size_t>(kAivatChannels),
                    0.0F
                );
                aivat_util_cache_[c].assign(
                    static_cast<std::size_t>(batch_),
                    vr2_detail::AivatScoreUtilCache{}
                );
            }
        }
    }

    void reset_cohort(
        int cohort,
        bool encode_priv = true,
        bool skip_compact = false,
        bool encode_belief = true
    ) {
        check_cohort(cohort);
        auto& st = states_[cohort];
        auto& sd = seeds_[cohort];
        auto& dl = deals_[cohort];
        auto& gg = game_gen_[cohort];
        auto& bf = bufs_[cohort];
        std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
        if (encode_priv && !encode_belief) {
            // Keep belief slabs deterministically zeroed on cohort reset if reused, while skipping
            // all per-step belief target scanning and writes in step_and_encode.
            std::memset(bf.b1_cd1_u8.ptr, 0, static_cast<std::size_t>(batch_) * 4U * 37U);
            std::memset(bf.b2_wait_u64.ptr, 0, static_cast<std::size_t>(batch_) * 3U * sizeof(u64));
            std::memset(
                bf.b2_danger_u64.ptr,
                0,
                static_cast<std::size_t>(batch_) * 3U * sizeof(u64)
            );
        }
        std::atomic<int> total_tc{0};

        pool_.parallel_for_dynamic(batch_, 8, [&](int lo, int hi) {
            int chunk_tc = 0;
            for (int g = lo; g < hi; ++g) {
                reset_lane_crn(cohort, g, st[g], sd[g], dl[g], gg[g]);
                bf.prev_actor_seat.ptr[g] = static_cast<i32>(st[g].current_player);
                bf.term_done.ptr[g] = 0U;
                bf.kyoku_done.ptr[g] = 0U;
                bf.kyoku_open_mask.ptr[g] = 0U;
                bf.is_terminated.ptr[g] = 0U;
                bf.dead_cleared.ptr[g] = 0U;
                bf.fork_frozen.ptr[g] = 0U;
                bf.step_call_opp.ptr[g] = 0U;
                bf.step_call_chosen.ptr[g] = 0U;
                bf.step_riichi_opp.ptr[g] = 0U;
                bf.step_riichi_ch.ptr[g] = 0U;
                bf.step_win_legal.ptr[g] = 0U;
                bf.step_win_chosen.ptr[g] = 0U;
                bf.step_ron.ptr[g] = 0U;
                bf.step_tsumo.ptr[g] = 0U;
                for (int p = 0; p < 4; ++p) {
                    bf.kyoku_dama_win_mask.ptr[g * 4 + p] = 0U;
                    bf.kyoku_open_win_mask.ptr[g * 4 + p] = 0U;
                    bf.term_rank4.ptr[g * 4 + p] = 0;
                    bf.rewards4.ptr[g * 4 + p] = 0.0F;
                    bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
                }
                if (enable_aivat_vr2_ || aivat_v28_) {
                    reset_aivat_lane(cohort, g);
                }
                if (emit_draw_cv37_) {
                    zero_draw_cv37_lane(bf, g);
                }
                encode_game_into_scratch(cohort, g, encode_priv, nullptr, nullptr, encode_belief);
                chunk_tc += bf.legal_counts.ptr[g];
            }
            total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
        });
        if (!skip_compact) {
            compact_descriptors(cohort);
        } else {
            bf.actual_tc = total_tc.load(std::memory_order_relaxed);
            bf.overflow_count = 0;
        }
    }

    // Duplicate-deal quad reset for low-variance held-out evaluation (4 games per quad
    // share identical wall seed and crn_round_wall_key across seat rotations 0..3).
    // Exact 1:1 CUDA eval_quad_seed parity (v72_eval_stats.hpp:16-25) with ADR-V72-038 indep_dir_seeds.
    void reset_eval_quads(
        int cohort,
        u64 eval_seed,
        u64 quad_offset,
        bool encode_priv = false,
        bool skip_compact = false,
        bool swap_seats = false,
        bool indep_dir_seeds = true
    ) {
        check_cohort(cohort);
        if ((batch_ % 4) != 0) {
            throw std::invalid_argument(
                "reset_eval_quads: batch_per_cohort must be a multiple of 4"
            );
        }
        auto& st = states_[cohort];
        auto& sd = seeds_[cohort];
        auto& dl = deals_[cohort];
        auto& bf = bufs_[cohort];
        std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
        std::atomic<int> total_tc{0};
        const u64 dir_salt =
            (indep_dir_seeds && swap_seats) ? 0x3F1B72D19E3779B9ULL : 0x00000000E7A172D1ULL;
        const u64 base_mixed = mix_u64(eval_seed ^ dir_salt);

        pool_.parallel_for_dynamic(batch_, 8, [&](int lo, int hi) {
            int chunk_tc = 0;
            for (int g = lo; g < hi; ++g) {
                const int quad_1based = static_cast<int>(quad_offset + static_cast<u64>(g / 4)) + 1;
                sd[g] = lane_seed(base_mixed, quad_1based);
                dl[g] = 0U;
                reset_with_seed(tables_, st[g], sd[g], dl[g], ecfg_);
                bf.prev_actor_seat.ptr[g] = static_cast<i32>(st[g].current_player);
                bf.term_done.ptr[g] = 0U;
                bf.kyoku_done.ptr[g] = 0U;
                bf.kyoku_open_mask.ptr[g] = 0U;
                bf.is_terminated.ptr[g] = 0U;
                bf.dead_cleared.ptr[g] = 0U;
                bf.fork_frozen.ptr[g] = 0U;
                bf.step_call_opp.ptr[g] = 0U;
                bf.step_call_chosen.ptr[g] = 0U;
                bf.step_riichi_opp.ptr[g] = 0U;
                bf.step_riichi_ch.ptr[g] = 0U;
                bf.step_win_legal.ptr[g] = 0U;
                bf.step_win_chosen.ptr[g] = 0U;
                bf.step_ron.ptr[g] = 0U;
                bf.step_tsumo.ptr[g] = 0U;
                for (int p = 0; p < 4; ++p) {
                    bf.kyoku_dama_win_mask.ptr[g * 4 + p] = 0U;
                    bf.kyoku_open_win_mask.ptr[g * 4 + p] = 0U;
                    bf.term_rank4.ptr[g * 4 + p] = 0;
                    bf.rewards4.ptr[g * 4 + p] = 0.0F;
                    bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
                }
                if (enable_aivat_vr2_ || aivat_v28_) {
                    reset_aivat_lane(cohort, g);
                }
                if (emit_draw_cv37_) {
                    zero_draw_cv37_lane(bf, g);
                }
                encode_game_into_scratch(cohort, g, encode_priv);
                chunk_tc += bf.legal_counts.ptr[g];
            }
            total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
        });
        if (!skip_compact) {
            compact_descriptors(cohort);
        } else {
            bf.actual_tc = total_tc.load(std::memory_order_relaxed);
            bf.overflow_count = 0;
        }
    }

    struct KyokuSpecArrays {
        const i32* round_idx = nullptr;  // [N] grand kyoku 0..11
        const i32* honba = nullptr;  // [N] >= 0
        const i32* riichi_sticks = nullptr;  // [N] kyotaku sticks >= 0
        const i32* scores_4 = nullptr;  // [N, 4] 100-pt MahCu units (or 1-pt if scores_in_pts)
        const i32* init_dealer = nullptr;  // [N] East-1 initial dealer seat 0..3
        const u64* seeds = nullptr;  // [N] per-lane fresh wall RNG seeds
        bool scores_in_pts = false;
    };

    // Reset every lane in `cohort` to the exact start of the specified kyoku with a fresh
    // shuffled wall for H3GRP2 v2 Stage-2 Markov Fresh-Wall Branching.
    void reset_cohort_from_kyoku_specs(
        int cohort,
        const KyokuSpecArrays& specs,
        bool encode_priv = false,
        bool skip_compact = true
    ) {
        check_cohort(cohort);
        validate_kyoku_specs(specs);
        auto& bf = bufs_[cohort];
        std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
        std::atomic<int> total_tc{0};
        pool_.parallel_for_dynamic(batch_, 8, [&](int lo, int hi) {
            int chunk_tc = 0;
            for (int g = lo; g < hi; ++g) {
                reset_single_lane_from_kyoku_spec(cohort, g, g, specs, encode_priv);
                chunk_tc += bf.legal_counts.ptr[g];
            }
            total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
        });
        if (!skip_compact) {
            compact_descriptors(cohort);
        } else {
            bf.actual_tc = total_tc.load(std::memory_order_relaxed);
            bf.overflow_count = 0;
        }
    }

    // Reset a subset of lanes `lane_ids[0..n_specs-1]` in `cohort` to fresh kyoku specs so
    // finished Stage-2 Markov branches immediately refill with 100% lane utilization.
    void reset_lanes_from_kyoku_specs(
        int cohort,
        const i32* lane_ids,
        int n_specs,
        const KyokuSpecArrays& specs,
        bool encode_priv = false,
        bool skip_compact = true
    ) {
        check_cohort(cohort);
        if (n_specs <= 0) {
            return;
        }
        if (lane_ids == nullptr) {
            throw std::invalid_argument("reset_lanes_from_kyoku_specs: lane_ids must not be null");
        }
        validate_kyoku_specs(specs);
        for (int i = 0; i < n_specs; ++i) {
            const int g = lane_ids[i];
            if (g < 0 || g >= batch_) {
                throw std::out_of_range("reset_lanes_from_kyoku_specs: lane_id out of range");
            }
        }
        auto& bf = bufs_[cohort];
        auto run_range = [&](int lo, int hi) {
            for (int i = lo; i < hi; ++i) {
                reset_single_lane_from_kyoku_spec(cohort, lane_ids[i], i, specs, encode_priv);
            }
        };
        if (n_specs >= 16) {
            pool_.parallel_for_dynamic(n_specs, 4, run_range);
        } else {
            run_range(0, n_specs);
        }
        if (!skip_compact) {
            compact_descriptors(cohort);
        } else {
            int tot = 0;
            for (int g = 0; g < batch_; ++g) {
                tot += bf.legal_counts.ptr[g];
            }
            bf.actual_tc = tot;
            bf.overflow_count = 0;
        }
    }

    // Step all games in `cohort` using external action IDs (0..124) in `actions_ext[batch_]`,
    // recording terminal/kyoku outcomes and combat style telemetry BEFORE auto-reset.
    // Wave-8.5C:
    //   - `skip_compact=true` skips serial `compact_descriptors()` while keeping `desc_bk` +
    //     `cand_action_id_bk[B, 32]` + `call_opp_u8/riichi_opp_u8/win_opp_u8` 100% populated.
    //   - Tracks per-lane `dead_cleared` so already-terminated lanes skip encoding AND skip
    //     redundant 512 B `memset(desc_bk, 0, 512)` on every subsequent eval/fork tail step.
    int step_and_encode(
        int cohort,
        const i32* actions_ext,
        bool encode_priv = true,
        bool auto_reset = true,
        bool skip_compact = false,
        bool stop_at_kyoku = false,
        bool compute_aivat = true,
        bool encode_belief = true,
        bool ch_local_input = false,
        const u8* hero_seat_mask = nullptr,
        StepStatsOut* out_stats = nullptr
    ) {
        return step_and_encode_impl(
            cohort,
            actions_ext,
            StepEncodeOpts{
                encode_priv,
                auto_reset,
                skip_compact,
                stop_at_kyoku,
                compute_aivat,
                encode_belief,
                ch_local_input
            },
            RawKStageSpec{},
            nullptr,
            hero_seat_mask,
            out_stats
        );
    }

    // Single GIL-released step + optional in-L1d raw-K staging + deterministic 2-bucket flat pack.
    // - When seat_is_minor == nullptr && replacement_seat_is_minor == nullptr &&
    //   b_maj >= batch_ && b_min == 0, fuses step, raw-K staging, and flat pack in ONE WorkPool
    //   dispatch (direct_maj).
    // - When seat_is_minor != nullptr (league mode, including per_seat_mask [B, 4] and optional
    //   replacement_seat_is_minor [B, 4] for auto-reset term_done lanes), runs a TRUE single-
    //   WorkPool-dispatch 2-phase pipeline with an in-pool spin barrier (0 extra futex wakes,
    //   ~0.2 us thread-0 prefix sum, 0-byte parity with separate calls).
    StepPackFlatResult step_encode_and_pack_flat_u32(
        int cohort,
        const i32* actions_ext,
        const u8* seat_is_minor,
        bool per_seat_mask,
        int b_maj,
        int b_min,
        const StepEncodeOpts& step_opts = {},
        const RawKStageSpec& stage = {},
        i32* comb_out = nullptr,
        const u8* replacement_seat_is_minor = nullptr,
        const u8* hero_seat_mask = nullptr,
        StepStatsOut* out_stats = nullptr
    ) {
        check_cohort(cohort);
        if (seat_is_minor == nullptr && replacement_seat_is_minor != nullptr) {
            throw std::invalid_argument(
                "step_encode_and_pack_flat_u32: replacement_seat_is_minor requires seat_is_minor"
            );
        }
        auto& bf = bufs_[cohort];
        auto& fb = bf.get_flat_part_buf(b_maj, b_min);
        const bool direct_maj = (seat_is_minor == nullptr) &&
            (replacement_seat_is_minor == nullptr) && (b_maj >= batch_) && (b_min == 0);
        if (direct_maj) {
            const int actual_tc = step_and_encode_impl(
                cohort,
                actions_ext,
                step_opts,
                stage,
                &fb,
                hero_seat_mask,
                out_stats
            );
            if (comb_out != nullptr) {
                for (int g = 0; g < batch_; ++g) {
                    comb_out[g] = static_cast<i32>(g);
                }
            }
            return StepPackFlatResult{actual_tc, &fb};
        }

        const int actual_tc = step_and_encode_two_phase_flat_part_impl(
            cohort,
            actions_ext,
            seat_is_minor,
            replacement_seat_is_minor,
            per_seat_mask,
            fb,
            step_opts,
            stage,
            comb_out,
            hero_seat_mask,
            out_stats
        );
        return StepPackFlatResult{actual_tc, &fb};
    }

    StepPackFlatSplitResult step_encode_and_pack_flat_split(
        int cohort,
        const i32* actions_ext,
        const u8* seat_is_minor,
        bool per_seat_mask,
        int b_maj,
        int b_min,
        const StepEncodeOpts& step_opts = {},
        const RawKStageSpec& stage = {},
        i32* comb_out = nullptr,
        const u8* replacement_seat_is_minor = nullptr,
        const u8* hero_seat_mask = nullptr,
        StepStatsOut* out_stats = nullptr
    ) {
        const StepPackFlatResult r = step_encode_and_pack_flat_u32(
            cohort,
            actions_ext,
            seat_is_minor,
            per_seat_mask,
            b_maj,
            b_min,
            step_opts,
            stage,
            comb_out,
            replacement_seat_is_minor,
            hero_seat_mask,
            out_stats
        );
        return StepPackFlatSplitResult{r.actual_tc, make_flat_part_split_view(r.fb)};
    }

    // Single-barrier 2-phase step + in-L1d raw-K staging + deterministic 4-bucket (3-opp) flat
    // pack matching _try_pack_flat_part_3opp_host bit-for-bit (eliminates the 2nd WorkPool barrier
    // and Python np.flatnonzero/sorted overhead once multi-opponent FCP league activates).
    StepPackFlat4Result step_encode_and_pack_flat_3opp_u32(
        int cohort,
        const StepPack3OppArgs& args
    ) {
        check_cohort(cohort);
        auto& bf = bufs_[cohort];
        auto& fb = bf.get_flat_part4_buf(args.b_h, args.b_o0, args.b_o1, args.b_o2);
        std::array<i32, 3> b_slots = args.default_palette;
        int n_strag = 0;
        const int actual_tc =
            step_and_encode_two_phase_flat_part4_impl(cohort, fb, args, b_slots, n_strag);
        return StepPackFlat4Result{actual_tc, &fb, b_slots, n_strag};
    }

    StepPackFlat4SplitResult step_encode_and_pack_flat_3opp_split(
        int cohort,
        const StepPack3OppArgs& args
    ) {
        const StepPackFlat4Result r = step_encode_and_pack_flat_3opp_u32(cohort, args);
        return StepPackFlat4SplitResult{
            r.actual_tc,
            make_flat_part4_split_view(r.fb),
            r.b_slots,
            r.n_strag
        };
    }

private:
    struct StepLaneCtx {
        int cohort = 0;
        const i32* actions_ext = nullptr;
        const u8* hero_seat_mask = nullptr;
        StepEncodeOpts opts{};
        bool do_aivat20 = false;
        bool do_aivat28 = false;
        bool do_aivat = false;
        bool do_draw37 = false;
    };

    void step_one_lane_impl(
        const StepLaneCtx& ctx,
        int g,
        u32 (&loc_stats)[kStepStatsExtCount],
        int& chunk_tc
    ) {
        const int cohort = ctx.cohort;
        auto& st = states_[cohort];
        auto& sd = seeds_[cohort];
        auto& dl = deals_[cohort];
        auto& gg = game_gen_[cohort];
        auto& bf = bufs_[cohort];
        const bool encode_priv = ctx.opts.encode_priv;
        const bool auto_reset = ctx.opts.auto_reset;
        const bool stop_at_kyoku = ctx.opts.stop_at_kyoku;
        const bool encode_belief = ctx.opts.encode_belief;
        const bool ch_local_input = ctx.opts.ch_local_input;
        const bool do_aivat20 = ctx.do_aivat20;
        const bool do_aivat28 = ctx.do_aivat28;
        const bool do_aivat = ctx.do_aivat;
        const bool do_draw37 = ctx.do_draw37;
        const u8* hero_seat_mask = ctx.hero_seat_mask;

        State& s = st[g];
        // Keep already-terminated games frozen cleanly when auto_reset=false (eval/forks)
        if (s.terminated) {
            if (bf.dead_cleared.ptr[g] != 0U) {
                // Already cleared on an earlier dead tick: zero writes, zero desc_bk memset!
                return;
            }
            bf.term_done.ptr[g] = 0U;
            bf.kyoku_done.ptr[g] = 0U;
            bf.kyoku_open_mask.ptr[g] = 0U;
            bf.is_terminated.ptr[g] = 1U;
            bf.step_call_opp.ptr[g] = 0U;
            bf.step_call_chosen.ptr[g] = 0U;
            bf.step_riichi_opp.ptr[g] = 0U;
            bf.step_riichi_ch.ptr[g] = 0U;
            bf.step_win_legal.ptr[g] = 0U;
            bf.step_win_chosen.ptr[g] = 0U;
            bf.step_ron.ptr[g] = 0U;
            bf.step_tsumo.ptr[g] = 0U;
            bf.legal_counts.ptr[g] = 0;
            for (int p = 0; p < 4; ++p) {
                bf.kyoku_dama_win_mask.ptr[g * 4 + p] = 0U;
                bf.kyoku_open_win_mask.ptr[g * 4 + p] = 0U;
                bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
            }
            if (enable_aivat_vr2_ || aivat_v28_) {
                zero_aivat_lane_outputs(bf, g);
            }
            if (do_draw37) {
                zero_draw_cv37_lane(bf, g);
            }
            bf.dead_cleared.ptr[g] = 1U;
            return;
        }
        // Wave-9 Bet #1 Layer-2: keep post-kyoku frozen lanes intact without stepping or re-encoding
        if (stop_at_kyoku && bf.fork_frozen.ptr[g] != 0U) {
            chunk_tc += bf.legal_counts.ptr[g];
            if (bf.dead_cleared.ptr[g] != 0U) {
                return;
            }
            bf.term_done.ptr[g] = 0U;
            bf.kyoku_done.ptr[g] = 0U;
            bf.kyoku_open_mask.ptr[g] = 0U;
            bf.step_call_opp.ptr[g] = 0U;
            bf.step_call_chosen.ptr[g] = 0U;
            bf.step_riichi_opp.ptr[g] = 0U;
            bf.step_riichi_ch.ptr[g] = 0U;
            bf.step_win_legal.ptr[g] = 0U;
            bf.step_win_chosen.ptr[g] = 0U;
            bf.step_ron.ptr[g] = 0U;
            bf.step_tsumo.ptr[g] = 0U;
            for (int p = 0; p < 4; ++p) {
                bf.kyoku_dama_win_mask.ptr[g * 4 + p] = 0U;
                bf.kyoku_open_win_mask.ptr[g * 4 + p] = 0U;
                bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
            }
            if (enable_aivat_vr2_ || aivat_v28_) {
                zero_aivat_lane_outputs(bf, g);
            }
            if (do_draw37) {
                zero_draw_cv37_lane(bf, g);
            }
            bf.dead_cleared.ptr[g] = 1U;
            return;
        }

        // Pre-step opportunity flags were computed in L1 cache during encode_game_into_scratch!
        const u8 has_call = bf.call_opp_u8.ptr[g];
        const u8 has_riichi = bf.riichi_opp_u8.ptr[g];
        const u8 has_win = bf.win_opp_u8.ptr[g];

        const int pre_actor = static_cast<int>(s.current_player);
        const int pre_round = static_cast<int>(s.round.round);
        const int pre_honba = static_cast<int>(s.round.honba);
        const int pre_live_wall = vr2_detail::compute_live_wall(s);
        const int pre_next_deck_ix = static_cast<int>(s.round.next_deck_ix);
        const int pre_total_kans = static_cast<int>(s.players.n_kan[0]) +
            static_cast<int>(s.players.n_kan[1]) + static_cast<int>(s.players.n_kan[2]) +
            static_cast<int>(s.players.n_kan[3]);
        int pre_scores[4];
        u8 pre_open_mask = 0U;
        u8 pre_conc_mask = 0U;
        u8 pre_rii_mask = 0U;
        u8 pre_pend_mask = 0U;
        for (int p = 0; p < 4; ++p) {
            const u8 bit = static_cast<u8>(1U << static_cast<unsigned int>(p));
            pre_scores[p] = s.round.score[p];
            const bool is_conc = s.players.is_hand_concealed[p];
            if (!is_conc) {
                pre_open_mask = static_cast<u8>(pre_open_mask | bit);
            } else {
                pre_conc_mask = static_cast<u8>(pre_conc_mask | bit);
            }
            if (s.players.riichi[p] || s.players.riichi_declared[p]) {
                pre_rii_mask = static_cast<u8>(pre_rii_mask | bit);
            }
            if (s.pending_winners[p]) {
                pre_pend_mask = static_cast<u8>(pre_pend_mask | bit);
            }
        }

        int act = ctx.actions_ext[g];
        if (ch_local_input) {
            if (act < 0 || act >= 32) {
                throw std::out_of_range(
                    "step_and_encode: ch_local action index must be in [0, 32)"
                );
            }
            act = bf.cand_action_id_bk
                      .ptr[static_cast<std::size_t>(g) * 32U + static_cast<std::size_t>(act)];
        }
        const u8 c_ch = (is_chi_action(act) || act == kActionPon || act == kActionPonRed ||
                         act == kActionOpenKan)
            ? 1U
            : 0U;
        const u8 r_ch = (is_fused_riichi_action(act) || act == kActionRiichi) ? 1U : 0U;
        const u8 w_ch = (act == kActionRon || act == kActionTsumo) ? 1U : 0U;
        const u8 ron_ch = (act == kActionRon) ? 1U : 0U;
        const u8 tsu_ch = (act == kActionTsumo) ? 1U : 0U;

        bf.step_call_opp.ptr[g] = has_call;
        bf.step_call_chosen.ptr[g] = c_ch;
        bf.step_riichi_opp.ptr[g] = has_riichi;
        bf.step_riichi_ch.ptr[g] = r_ch;
        bf.step_win_legal.ptr[g] = has_win;
        bf.step_win_chosen.ptr[g] = w_ch;
        bf.step_ron.ptr[g] = ron_ch;
        bf.step_tsumo.ptr[g] = tsu_ch;

        bool pre_ura_wrote = false;
        float pre_v28[4][kAivat28Channels] = {};
        if (do_aivat) {
            AivatLaneState* av4_pre = aivat_states_[cohort].data() +
                static_cast<std::size_t>(g) * static_cast<std::size_t>(kPlayers);
            pre_ura_wrote = vr2_detail::aivat_pre_action_ura_4p(
                s,
                dl[g],
                act,
                av4_pre,
                do_aivat28 ? &aivat_v28_cfg_ : nullptr,
                do_aivat28 ? pre_v28 : nullptr
            );
        }

        step_with_seed(tables_, s, act, sd[g], dl[g], ecfg_);

        const int post_live_wall = vr2_detail::compute_live_wall(s);
        const bool td = s.terminated;
        const bool kd = vr2_detail::detect_kyoku_boundary(
            td,
            pre_round,
            pre_honba,
            pre_live_wall,
            static_cast<int>(s.round.round),
            static_cast<int>(s.round.honba),
            post_live_wall
        );
        const int post_next_deck_ix = static_cast<int>(s.round.next_deck_ix);
        const int post_total_kans = static_cast<int>(s.players.n_kan[0]) +
            static_cast<int>(s.players.n_kan[1]) + static_cast<int>(s.players.n_kan[2]) +
            static_cast<int>(s.players.n_kan[3]);
        const bool drew_live = (!td && !kd) && (post_next_deck_ix < pre_next_deck_ix);
        const bool drew_rinshan = (!td && !kd) && (post_total_kans > pre_total_kans);
        const int post_last_draw = static_cast<int>(s.round.last_draw);
        const bool step_drew_tile = (drew_live || drew_rinshan) && (post_last_draw >= 0) &&
            (post_last_draw < kTileTypesWithRed);

        bf.prev_actor_seat.ptr[g] = pre_actor;
        bf.term_done.ptr[g] = td ? 1U : 0U;
        bf.kyoku_done.ptr[g] = kd ? 1U : 0U;
        bf.kyoku_open_mask.ptr[g] = kd ? pre_open_mask : 0U;

        loc_stats[kStepStatCallOpp] += has_call;
        loc_stats[kStepStatCallCh] += c_ch;
        loc_stats[kStepStatRiichiOpp] += has_riichi;
        loc_stats[kStepStatRiichiCh] += r_ch;
        loc_stats[kStepStatWinLegal] += has_win;
        loc_stats[kStepStatWinCh] += w_ch;
        loc_stats[kStepStatRon] += ron_ch;
        loc_stats[kStepStatTsumo] += tsu_ch;
        loc_stats[kStepStatKyokuDone] += kd ? 1U : 0U;
        loc_stats[kStepStatTermDone] += td ? 1U : 0U;

        const bool pre_is_hero = (hero_seat_mask == nullptr)
            ? true
            : (hero_seat_mask
                   [static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(pre_actor & 3)] !=
               0U);
        if (pre_is_hero) {
            loc_stats[kStepStatHeroRiichiDecl] += r_ch;
            loc_stats[kStepStatHeroWins] += w_ch;
            loc_stats[kStepStatHeroRon] += ron_ch;
            loc_stats[kStepStatHeroTsumo] += tsu_ch;
            loc_stats[kStepStatHeroCallCh] += c_ch;
        }

        for (int p = 0; p < 4; ++p) {
            bf.ds4_pts.ptr[g * 4 + p] = static_cast<float>(s.round.score[p] - pre_scores[p]);
            const u8 bit = static_cast<u8>(1U << static_cast<unsigned int>(p));
            const bool is_winner = kd &&
                (((pre_pend_mask & bit) != 0U) ||
                 (p == pre_actor && (act == kActionRon || act == kActionTsumo))) &&
                (s.round.score[p] > pre_scores[p]);
            bf.kyoku_dama_win_mask.ptr[g * 4 + p] =
                (is_winner && ((pre_conc_mask & bit) != 0U) && ((pre_rii_mask & bit) == 0U)) ? 1U
                                                                                             : 0U;
            bf.kyoku_open_win_mask.ptr[g * 4 + p] =
                (is_winner && ((pre_open_mask & bit) != 0U)) ? 1U : 0U;
        }

        if (kd) {
            int n_hero_g = 0;
            int n_pos = 0;
            int n_neg = 0;
            u32 hero_fuuro_g = 0U;
            u32 hero_dama_g = 0U;
            u32 hero_open_win_g = 0U;
            for (int p = 0; p < 4; ++p) {
                const bool is_h = (hero_seat_mask == nullptr)
                    ? true
                    : (hero_seat_mask
                           [static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(p)] != 0U);
                const u8 bit = static_cast<u8>(1U << static_cast<unsigned int>(p));
                const float dsp = bf.ds4_pts.ptr[g * 4 + p];
                if (dsp > 0.0F) {
                    ++n_pos;
                } else if (dsp < 0.0F) {
                    ++n_neg;
                }
                if (is_h) {
                    ++n_hero_g;
                    if ((pre_open_mask & bit) != 0U) {
                        ++hero_fuuro_g;
                    }
                    if (bf.kyoku_dama_win_mask.ptr[g * 4 + p] != 0U) {
                        ++hero_dama_g;
                    }
                    if (bf.kyoku_open_win_mask.ptr[g * 4 + p] != 0U) {
                        ++hero_open_win_g;
                    }
                }
            }
            loc_stats[kStepStatHeroKyoku] += static_cast<u32>(n_hero_g);
            loc_stats[kStepStatHeroFuuro] += hero_fuuro_g;
            loc_stats[kStepStatHeroDamaWins] += hero_dama_g;
            loc_stats[kStepStatHeroOpenWins] += hero_open_win_g;
            const bool is_ron_settle =
                (n_neg == 1) && ((n_pos == 1) || (n_pos == 2) || (n_pos == 3 && (ron_ch != 0U)));
            if (is_ron_settle) {
                for (int p = 0; p < 4; ++p) {
                    const bool is_h = (hero_seat_mask == nullptr)
                        ? true
                        : (hero_seat_mask
                               [static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(p)] !=
                           0U);
                    if (is_h && bf.ds4_pts.ptr[g * 4 + p] < 0.0F) {
                        loc_stats[kStepStatHeroDealinX4] += 4U;
                    }
                }
            } else if (ron_ch != 0U && n_pos == 0 && n_neg == 0) {
                loc_stats[kStepStatHeroDealinX4] += static_cast<u32>(n_hero_g);
            }
        }

        constexpr std::size_t kAivatLaneFloats = 4U * static_cast<std::size_t>(kAivatChannels);
        constexpr std::size_t kAivatLaneBytes = kAivatLaneFloats * sizeof(float);
        constexpr std::size_t kAivat28LaneFloats = 4U * static_cast<std::size_t>(kAivat28Channels);
        constexpr std::size_t kAivat28LaneBytes = kAivat28LaneFloats * sizeof(float);
        float pre_scaled[4][kAivatChannels];
        AivatLaneState* av4 = nullptr;
        float* kacc = nullptr;
        float* dst_step = nullptr;
        float* kacc28 = nullptr;
        float* dst_step28 = nullptr;
        if (do_aivat) {
            av4 = aivat_states_[cohort].data() +
                static_cast<std::size_t>(g) * static_cast<std::size_t>(kPlayers);
            if (do_aivat20) {
                const std::size_t g4c = static_cast<std::size_t>(g) * kAivatLaneFloats;
                kacc = aivat_kyoku_accum_[cohort].data() + g4c;
                dst_step = bf.aivat_step_delta.ptr + g4c;
                float* dst_kyoku = bf.aivat_kyoku_ch20.ptr + g4c;
                if (pre_ura_wrote) {
                    for (int seat = 0; seat < kPlayers; ++seat) {
                        for (int c = 0; c < kAivatChannels; ++c) {
                            const float sc = av4[seat].accum[c] * kAivatRlChanScale[c];
                            av4[seat].accum[c] = 0.0F;
                            pre_scaled[seat][c] = sc;
                            const std::size_t sc_idx =
                                static_cast<std::size_t>(seat) * kAivatChannels +
                                static_cast<std::size_t>(c);
                            kacc[sc_idx] += sc;
                            if (kd) {
                                dst_kyoku[sc_idx] = kacc[sc_idx];
                                kacc[sc_idx] = 0.0F;
                            } else {
                                dst_kyoku[sc_idx] = 0.0F;
                            }
                        }
                    }
                } else if (kd) {
                    std::memcpy(dst_kyoku, kacc, kAivatLaneBytes);
                    std::memset(kacc, 0, kAivatLaneBytes);
                } else {
                    std::memset(dst_kyoku, 0, kAivatLaneBytes);
                }
            } else if (pre_ura_wrote) {
                for (int seat = 0; seat < kPlayers; ++seat) {
                    std::memset(av4[seat].accum, 0, sizeof(av4[seat].accum));
                }
            }
            if (do_aivat28) {
                const std::size_t g4c28 = static_cast<std::size_t>(g) * kAivat28LaneFloats;
                kacc28 = bf.aivat_kyoku_accum28.ptr + g4c28;
                dst_step28 = bf.aivat_delta28.ptr + g4c28;
                float* dst_kyoku28 = bf.aivat_kyoku_ch28.ptr + g4c28;
                if (pre_ura_wrote) {
                    for (int seat = 0; seat < kPlayers; ++seat) {
                        for (int c = 0; c < kAivat28Channels; ++c) {
                            const std::size_t sc_idx =
                                static_cast<std::size_t>(seat) * kAivat28Channels +
                                static_cast<std::size_t>(c);
                            kacc28[sc_idx] += pre_v28[seat][c];
                            if (kd) {
                                dst_kyoku28[sc_idx] = kacc28[sc_idx];
                                kacc28[sc_idx] = 0.0F;
                            } else {
                                dst_kyoku28[sc_idx] = 0.0F;
                            }
                        }
                    }
                } else if (kd) {
                    std::memcpy(dst_kyoku28, kacc28, kAivat28LaneBytes);
                    std::memset(kacc28, 0, kAivat28LaneBytes);
                } else {
                    std::memset(dst_kyoku28, 0, kAivat28LaneBytes);
                }
            }
        } else if (enable_aivat_vr2_ || aivat_v28_) {
            reset_aivat_lane(cohort, g);
        }

        if (!td && !(stop_at_kyoku && kd)) {
            bf.is_terminated.ptr[g] = 0U;
            bf.dead_cleared.ptr[g] = 0U;
            for (int p = 0; p < 4; ++p) {
                bf.term_rank4.ptr[g * 4 + p] = 0;
            }
            // Encode post-step wire FIRST so aivat_observe_post_step_4p reuses post_sh
            // and exact genbutsu_full[0..2]!
            ShantenOutV71 post_sh{};
            u64 post_genb[3] = {};
            encode_game_into_scratch(
                cohort,
                g,
                encode_priv,
                do_aivat ? &post_sh : nullptr,
                do_aivat28 ? post_genb : nullptr,
                encode_belief
            );
            chunk_tc += bf.legal_counts.ptr[g];

            bool u37_filled = false;
            u8* u37_dst = (do_draw37 && step_drew_tile)
                ? (bf.draw_u37_u8.ptr +
                   static_cast<std::size_t>(g) * static_cast<std::size_t>(kTileTypesWithRed))
                : nullptr;
            if (do_aivat) {
                float post_v28[4][kAivat28Channels] = {};
                const bool post_wrote = vr2_detail::aivat_observe_post_step_4p(
                    tables_,
                    s,
                    dl[g],
                    av4,
                    &aivat_util_cache_[cohort][static_cast<std::size_t>(g)],
                    &post_sh,
                    do_aivat28 ? &aivat_v28_cfg_ : nullptr,
                    do_aivat28 ? post_v28 : nullptr,
                    do_aivat28 ? post_genb : nullptr,
                    u37_dst,
                    &u37_filled
                );
                if (post_wrote) {
                    if (do_aivat20) {
                        for (int seat = 0; seat < kPlayers; ++seat) {
                            for (int c = 0; c < kAivatChannels; ++c) {
                                const float post_sc = av4[seat].accum[c] * kAivatRlChanScale[c];
                                av4[seat].accum[c] = 0.0F;
                                const std::size_t sc_idx =
                                    static_cast<std::size_t>(seat) * kAivatChannels +
                                    static_cast<std::size_t>(c);
                                dst_step[sc_idx] =
                                    (pre_ura_wrote ? pre_scaled[seat][c] : 0.0F) + post_sc;
                                kacc[sc_idx] += post_sc;
                            }
                        }
                    } else {
                        for (int seat = 0; seat < kPlayers; ++seat) {
                            std::memset(av4[seat].accum, 0, sizeof(av4[seat].accum));
                        }
                    }
                    if (do_aivat28) {
                        for (int seat = 0; seat < kPlayers; ++seat) {
                            for (int c = 0; c < kAivat28Channels; ++c) {
                                const float pv = post_v28[seat][c];
                                const std::size_t sc_idx =
                                    static_cast<std::size_t>(seat) * kAivat28Channels +
                                    static_cast<std::size_t>(c);
                                dst_step28[sc_idx] = (pre_ura_wrote ? pre_v28[seat][c] : 0.0F) + pv;
                                kacc28[sc_idx] += pv;
                            }
                        }
                    }
                } else {
                    if (do_aivat20) {
                        if (pre_ura_wrote) {
                            std::memcpy(dst_step, &pre_scaled[0][0], kAivatLaneBytes);
                        } else {
                            std::memset(dst_step, 0, kAivatLaneBytes);
                        }
                    }
                    if (do_aivat28) {
                        if (pre_ura_wrote) {
                            std::memcpy(dst_step28, &pre_v28[0][0], kAivat28LaneBytes);
                        } else {
                            std::memset(dst_step28, 0, kAivat28LaneBytes);
                        }
                    }
                }
            }

            if (do_draw37) {
                if (step_drew_tile) {
                    const int obs_t37 =
                        rules_.use_red_fives ? post_last_draw : to_tile_type(post_last_draw);
                    if (!u37_filled) {
                        (void)vr2_detail::compute_draw_u37_post_step(s, rules_, obs_t37, u37_dst);
                    }
                    bf.draw_obs_tile37.ptr[g] = static_cast<i8>(obs_t37);
                    bf.draw_is_new.ptr[g] = 1U;
                    bf.draw_seat.ptr[g] = static_cast<u8>(s.current_player & 3);
                    bf.draw_is_rinshan.ptr[g] = drew_rinshan ? 1U : 0U;
                } else {
                    zero_draw_cv37_lane(bf, g);
                }
            }
        } else {
            if (do_aivat20) {
                if (pre_ura_wrote) {
                    std::memcpy(dst_step, &pre_scaled[0][0], kAivatLaneBytes);
                } else {
                    std::memset(dst_step, 0, kAivatLaneBytes);
                }
            }
            if (do_aivat28) {
                if (pre_ura_wrote) {
                    std::memcpy(dst_step28, &pre_v28[0][0], kAivat28LaneBytes);
                } else {
                    std::memset(dst_step28, 0, kAivat28LaneBytes);
                }
            }
            if (do_draw37) {
                zero_draw_cv37_lane(bf, g);
            }

            if (td) {
                int order[4];
                rank_order(s.round, order);
                for (int r = 0; r < 4; ++r) {
                    bf.term_rank4.ptr[g * 4 + order[r]] = static_cast<i8>(r);
                }
                for (int p = 0; p < 4; ++p) {
                    const bool is_h = (hero_seat_mask == nullptr)
                        ? true
                        : (hero_seat_mask
                               [static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(p)] !=
                           0U);
                    if (is_h) {
                        ++loc_stats[kStepStatHeroTermSeats];
                        const int rk = static_cast<int>(bf.term_rank4.ptr[g * 4 + p]);
                        if (rk >= 0 && rk < 4) {
                            ++loc_stats[kStepStatHeroS1 + rk];
                        }
                    }
                }
                if (auto_reset) {
                    reset_lane_crn(cohort, g, s, sd[g], dl[g], gg[g]);
                    bf.is_terminated.ptr[g] = 0U;
                    bf.dead_cleared.ptr[g] = 0U;
                    bf.fork_frozen.ptr[g] = 0U;
                    if (enable_aivat_vr2_ || aivat_v28_) {
                        // Sync keys to the freshly reset hanchan's opening deal so East-1's
                        // pre-action deal never fires as post-action luck, while keeping
                        // this tick's emitted aivat_step_delta & aivat_kyoku_ch20 intact!
                        AivatLaneState* av4_rst = aivat_states_[cohort].data() +
                            static_cast<std::size_t>(g) * static_cast<std::size_t>(kPlayers);
                        vr2_detail::sync_aivat_lane_state(s, dl[g], av4_rst);
                        if (enable_aivat_vr2_) {
                            const std::size_t g4c_rst =
                                static_cast<std::size_t>(g) * kAivatLaneFloats;
                            std::memset(
                                aivat_kyoku_accum_[cohort].data() + g4c_rst,
                                0,
                                kAivatLaneBytes
                            );
                        }
                        if (aivat_v28_ && bf.aivat_kyoku_accum28.ptr != nullptr) {
                            const std::size_t g4c28_rst =
                                static_cast<std::size_t>(g) * kAivat28LaneFloats;
                            std::memset(
                                bf.aivat_kyoku_accum28.ptr + g4c28_rst,
                                0,
                                kAivat28LaneBytes
                            );
                        }
                    }
                    encode_game_into_scratch(
                        cohort,
                        g,
                        encode_priv,
                        nullptr,
                        nullptr,
                        encode_belief
                    );
                    chunk_tc += bf.legal_counts.ptr[g];
                } else {
                    bf.is_terminated.ptr[g] = 1U;
                    bf.dead_cleared.ptr[g] = 0U;
                    if (stop_at_kyoku) {
                        bf.fork_frozen.ptr[g] = 1U;
                    }
                    // Zero dense descriptors + action IDs ONCE at termination transition
                    bf.legal_counts.ptr[g] = 0;
                    bf.call_opp_u8.ptr[g] = 0U;
                    bf.riichi_opp_u8.ptr[g] = 0U;
                    bf.win_opp_u8.ptr[g] = 0U;
                    std::memset(
                        bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U,
                        0,
                        32U * 16U
                    );
                    if (bf.cand_feat.ptr != nullptr) {
                        std::memset(
                            bf.cand_feat.ptr +
                                static_cast<std::size_t>(g) *
                                    static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                            0,
                            static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                        );
                    }
                    std::fill_n(
                        bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U,
                        32U,
                        -1
                    );
                    for (int p = 0; p < 4; ++p) {
                        bf.scores4.ptr[g * 4 + p] = s.round.score[p];
                    }
                }
            } else {
                // B-1b pre-deal freeze contract: step_with_seed already advanced round
                // scores/winds/dealer/honba/kyotaku into kyoku k+1 AND dealt kyoku k+1's
                // random wall and private hands. Scrub all kyoku k+1 dealt private hands,
                // wall, and dora/ura indicators so frozen kyoku-end bootstrap reads ONLY
                // the pre-deal kyoku-end public match state (scores, round, honba,
                // kyotaku, winds, dealer) and NEVER leaks kyoku k+1's random deal.
                bf.is_terminated.ptr[g] = 0U;
                bf.dead_cleared.ptr[g] = 0U;
                for (int p = 0; p < 4; ++p) {
                    bf.term_rank4.ptr[g * 4 + p] = 0;
                }
                bf.fork_frozen.ptr[g] = 1U;
                scrub_pre_deal_kyoku_state(s);
                encode_pre_deal_kyoku_frozen(cohort, g);
            }
        }
    }

    int step_and_encode_impl(
        int cohort,
        const i32* actions_ext,
        const StepEncodeOpts& opts,
        const RawKStageSpec& stage,
        FlatPartBuffer* direct_maj_fb,
        const u8* hero_seat_mask = nullptr,
        StepStatsOut* out_stats = nullptr
    ) {
        check_cohort(cohort);
        if (actions_ext == nullptr) {
            throw std::invalid_argument("step_and_encode: actions_ext must not be null");
        }
        const bool skip_compact = opts.skip_compact;
        const bool stop_at_kyoku = opts.stop_at_kyoku;
        const bool compute_aivat = opts.compute_aivat;

        RawKFlatBuffer* rk = (stage.buf_slot >= 0) ? prepare_raw_k_slot(stage) : nullptr;
        u32* rk_base = (rk != nullptr) ? rk->flat_u32.ptr : nullptr;
        const FlatRawKLayout* rk_layout = (rk != nullptr) ? &rk->layout : nullptr;
        const std::size_t tick_base_g = (rk != nullptr)
            ? static_cast<std::size_t>(stage.tick_in_k) * static_cast<std::size_t>(batch_)
            : 0U;

        auto& bf = bufs_[cohort];
        StepLaneCtx ctx{};
        ctx.cohort = cohort;
        ctx.actions_ext = actions_ext;
        ctx.hero_seat_mask = hero_seat_mask;
        ctx.opts = opts;
        ctx.do_aivat20 = enable_aivat_vr2_ && compute_aivat;
        ctx.do_aivat28 = aivat_v28_ && compute_aivat;
        ctx.do_aivat = ctx.do_aivat20 || ctx.do_aivat28;
        ctx.do_draw37 = emit_draw_cv37_;

        int n_work = 0;
        int frozen_tc = 0;
        u32 skipped_ev_trunc = 0U;
        i32* work_gids = bf.work_gids.ptr;
        const u8* dead_clr = bf.dead_cleared.ptr;
        const u8* is_term = bf.is_terminated.ptr;
        const u8* f_froz = bf.fork_frozen.ptr;
        const i32* lc_ptr = bf.legal_counts.ptr;
        for (int g = 0; g < batch_; ++g) {
            if (dead_clr[g] != 0U) {
                if (is_term[g] != 0U) {
                    if (bf.event_lens.ptr[g] >= max_events_) {
                        ++skipped_ev_trunc;
                    }
                    if (rk_base != nullptr) {
                        const std::size_t gu = static_cast<std::size_t>(g);
                        stage_single_game_into_raw_k(
                            bf,
                            rk_base,
                            *rk_layout,
                            tick_base_g + gu,
                            gu,
                            stage.skip_belief_targets
                        );
                    }
                    if (direct_maj_fb != nullptr && direct_maj_fb->flat_u32.ptr != nullptr) {
                        const std::size_t gu = static_cast<std::size_t>(g);
                        pack_single_game_into_flat_maj(bf, *direct_maj_fb, gu, gu);
                    }
                    continue;
                }
                if (stop_at_kyoku && f_froz[g] != 0U) {
                    frozen_tc += lc_ptr[g];
                    if (bf.event_lens.ptr[g] >= max_events_) {
                        ++skipped_ev_trunc;
                    }
                    if (rk_base != nullptr) {
                        const std::size_t gu = static_cast<std::size_t>(g);
                        stage_single_game_into_raw_k(
                            bf,
                            rk_base,
                            *rk_layout,
                            tick_base_g + gu,
                            gu,
                            stage.skip_belief_targets
                        );
                    }
                    if (direct_maj_fb != nullptr && direct_maj_fb->flat_u32.ptr != nullptr) {
                        const std::size_t gu = static_cast<std::size_t>(g);
                        pack_single_game_into_flat_maj(bf, *direct_maj_fb, gu, gu);
                    }
                    continue;
                }
            }
            work_gids[n_work++] = g;
        }
        if (n_work == 0) {
            std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
            std::memset(bf.step_stats_ext_u32.ptr, 0, kStepStatsExtCount * sizeof(u32));
            bf.step_stats_ext_u32.ptr[kStepStatEvTrunc] = skipped_ev_trunc;
            if (out_stats != nullptr) {
                out_stats->load_from_u32(bf.step_stats_ext_u32.ptr);
            }
            if (!skip_compact) {
                compact_descriptors(cohort);
            } else {
                bf.actual_tc = frozen_tc;
                bf.overflow_count = 0;
            }
            if (direct_maj_fb != nullptr) {
                finalize_direct_maj_flat_part(*direct_maj_fb);
            }
            return bf.actual_tc;
        }

        std::atomic<u32> sum_stats[kStepStatsExtCount];
        for (std::size_t i = 0; i < kStepStatsExtCount; ++i) {
            sum_stats[i].store(0U, std::memory_order_relaxed);
        }
        if (skipped_ev_trunc != 0U) {
            sum_stats[kStepStatEvTrunc].store(skipped_ev_trunc, std::memory_order_relaxed);
        }
        std::atomic<int> total_tc{frozen_tc};
        const int work_chunk =
            (n_work <= 128) ? 2 : std::clamp(n_work / std::max(1, pool_.num_threads() * 4), 2, 4);

        pool_.parallel_for_dynamic(n_work, work_chunk, [&](int lo, int hi) {
            u32 loc_stats[kStepStatsExtCount] = {};
            int chunk_tc = 0;
            for (int idx = lo; idx < hi; ++idx) {
                const int g = work_gids[idx];
                step_one_lane_impl(ctx, g, loc_stats, chunk_tc);
                if (bf.event_lens.ptr[g] >= max_events_) {
                    ++loc_stats[kStepStatEvTrunc];
                }
                if (direct_maj_fb != nullptr && direct_maj_fb->flat_u32.ptr != nullptr) {
                    const std::size_t gu = static_cast<std::size_t>(g);
                    pack_single_game_into_flat_maj(bf, *direct_maj_fb, gu, gu);
                }
                if (rk_base != nullptr) {
                    const std::size_t gu = static_cast<std::size_t>(g);
                    stage_single_game_into_raw_k(
                        bf,
                        rk_base,
                        *rk_layout,
                        tick_base_g + gu,
                        gu,
                        stage.skip_belief_targets
                    );
                }
            }
            for (std::size_t i = 0; i < kStepStatsExtCount; ++i) {
                if (loc_stats[i] != 0U) {
                    sum_stats[i].fetch_add(loc_stats[i], std::memory_order_relaxed);
                }
            }
            if (chunk_tc != 0) {
                total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
            }
        });

        for (std::size_t i = 0; i < kStepStatsExtCount; ++i) {
            bf.step_stats_ext_u32.ptr[i] = sum_stats[i].load(std::memory_order_relaxed);
        }
        for (int i = 0; i < 10; ++i) {
            bf.step_stats_u32.ptr[i] = bf.step_stats_ext_u32.ptr[i];
        }
        if (out_stats != nullptr) {
            out_stats->load_from_u32(bf.step_stats_ext_u32.ptr);
        }
        if (!skip_compact) {
            compact_descriptors(cohort);
        } else {
            bf.actual_tc = total_tc.load(std::memory_order_relaxed);
            bf.overflow_count = 0;
        }
        if (direct_maj_fb != nullptr) {
            finalize_direct_maj_flat_part(*direct_maj_fb);
        }
        return bf.actual_tc;
    }

    // TRUE single-WorkPool-dispatch 2-phase step + stage + league 2-bucket flat pack:
    //   Phase 1 (dynamic chunks across all awake threads): step + encode + raw-K stage + stats
    //   In-pool spin barrier (0 futex syscalls, ~0.2 us): thread 0 computes deterministic
    //     maj/min prefix sum (with optional replacement_seat_is_minor on term_done lanes)
    //   Phase 2 (same awake threads, L2/L3-hot bf): pack fb.flat_u32 if !overflow
    int step_and_encode_two_phase_flat_part_impl(
        int cohort,
        const i32* actions_ext,
        const u8* seat_is_minor,
        const u8* replacement_seat_is_minor,
        bool per_seat_mask,
        FlatPartBuffer& fb,
        const StepEncodeOpts& opts,
        const RawKStageSpec& stage,
        i32* comb_out,
        const u8* hero_seat_mask,
        StepStatsOut* out_stats
    ) {
        if (actions_ext == nullptr) {
            throw std::invalid_argument("step_and_encode: actions_ext must not be null");
        }
        const bool skip_compact = opts.skip_compact;
        const bool stop_at_kyoku = opts.stop_at_kyoku;
        const bool compute_aivat = opts.compute_aivat;

        RawKFlatBuffer* rk = (stage.buf_slot >= 0) ? prepare_raw_k_slot(stage) : nullptr;
        u32* rk_base = (rk != nullptr) ? rk->flat_u32.ptr : nullptr;
        const FlatRawKLayout* rk_layout = (rk != nullptr) ? &rk->layout : nullptr;
        const std::size_t tick_base_g = (rk != nullptr)
            ? static_cast<std::size_t>(stage.tick_in_k) * static_cast<std::size_t>(batch_)
            : 0U;

        auto& bf = bufs_[cohort];
        const int b_maj = fb.layout.b_maj;
        const int b_min = fb.layout.b_min;

        StepLaneCtx ctx{};
        ctx.cohort = cohort;
        ctx.actions_ext = actions_ext;
        ctx.hero_seat_mask = hero_seat_mask;
        ctx.opts = opts;
        ctx.do_aivat20 = enable_aivat_vr2_ && compute_aivat;
        ctx.do_aivat28 = aivat_v28_ && compute_aivat;
        ctx.do_aivat = ctx.do_aivat20 || ctx.do_aivat28;
        ctx.do_draw37 = emit_draw_cv37_;

        int n_work = 0;
        int frozen_tc = 0;
        u32 skipped_ev_trunc = 0U;
        i32* work_gids = bf.work_gids.ptr;
        const u8* dead_clr = bf.dead_cleared.ptr;
        const u8* is_term = bf.is_terminated.ptr;
        const u8* f_froz = bf.fork_frozen.ptr;
        const i32* lc_ptr = bf.legal_counts.ptr;
        for (int g = 0; g < batch_; ++g) {
            if (dead_clr[g] != 0U) {
                if (is_term[g] != 0U) {
                    if (bf.event_lens.ptr[g] >= max_events_) {
                        ++skipped_ev_trunc;
                    }
                    if (rk_base != nullptr) {
                        const std::size_t gu = static_cast<std::size_t>(g);
                        stage_single_game_into_raw_k(
                            bf,
                            rk_base,
                            *rk_layout,
                            tick_base_g + gu,
                            gu,
                            stage.skip_belief_targets
                        );
                    }
                    continue;
                }
                if (stop_at_kyoku && f_froz[g] != 0U) {
                    frozen_tc += lc_ptr[g];
                    if (bf.event_lens.ptr[g] >= max_events_) {
                        ++skipped_ev_trunc;
                    }
                    if (rk_base != nullptr) {
                        const std::size_t gu = static_cast<std::size_t>(g);
                        stage_single_game_into_raw_k(
                            bf,
                            rk_base,
                            *rk_layout,
                            tick_base_g + gu,
                            gu,
                            stage.skip_belief_targets
                        );
                    }
                    continue;
                }
            }
            work_gids[n_work++] = g;
        }

        auto run_prefix_sum = [&]() noexcept -> bool {
            int n_maj = 0;
            int n_min = 0;
            for (int g = 0; g < batch_; ++g) {
                const u8* active_mask =
                    (replacement_seat_is_minor != nullptr && bf.term_done.ptr[g] != 0U)
                    ? replacement_seat_is_minor
                    : seat_is_minor;
                u8 is_min = 0U;
                if (active_mask != nullptr) {
                    if (per_seat_mask) {
                        const int seat = static_cast<int>(bf.actor_seat.ptr[g]) & 3;
                        is_min = active_mask
                            [static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(seat)];
                    } else {
                        is_min = active_mask[g];
                    }
                }
                if (is_min == 0U) {
                    const int j = n_maj++;
                    if (j < b_maj) {
                        fb.maj_gids.ptr[j] = g;
                    }
                } else {
                    const int j = n_min++;
                    if (j < b_min) {
                        fb.min_gids.ptr[j] = g;
                    }
                }
            }
            const bool overflow = (n_maj > b_maj) || (n_min > b_min);
            fb.last_n_maj = n_maj;
            fb.last_n_min = n_min;
            fb.last_n_alive = batch_;
            fb.last_overflow = overflow;
            if (!overflow && comb_out != nullptr) {
                for (int j = 0; j < n_maj; ++j) {
                    comb_out[fb.maj_gids.ptr[j]] = static_cast<i32>(j);
                }
                for (int j = 0; j < n_min; ++j) {
                    comb_out[fb.min_gids.ptr[j]] = static_cast<i32>(b_maj + j);
                }
            }
            return overflow;
        };

        if (n_work == 0) {
            std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
            std::memset(bf.step_stats_ext_u32.ptr, 0, kStepStatsExtCount * sizeof(u32));
            bf.step_stats_ext_u32.ptr[kStepStatEvTrunc] = skipped_ev_trunc;
            if (out_stats != nullptr) {
                out_stats->load_from_u32(bf.step_stats_ext_u32.ptr);
            }
            if (!skip_compact) {
                compact_descriptors(cohort);
            } else {
                bf.actual_tc = frozen_tc;
                bf.overflow_count = 0;
            }
            if (!run_prefix_sum()) {
                pack_flat_part_payload(bf, fb, fb.last_n_maj, fb.last_n_min);
            }
            return bf.actual_tc;
        }

        const int work_chunk_p1 =
            (n_work <= 128) ? 2 : std::clamp(n_work / std::max(1, pool_.num_threads() * 4), 2, 4);
        const int n_chunks_p1 = (n_work + work_chunk_p1 - 1) / work_chunk_p1;
        const int est_pack_chunks = std::max(1, (b_maj + b_min + 3) / 4);
        const int n_thr =
            std::clamp(std::max(n_chunks_p1, est_pack_chunks), 1, pool_.num_threads());

        alignas(64) std::atomic<int> p1_next{0};
        alignas(64) std::atomic<int> p1_arrived{0};
        alignas(64) std::atomic<int> p2_go{0};  // 0: wait, 1: run Phase 2, -1: skip/abort
        alignas(64) std::atomic<int> p2_next{0};
        alignas(64) std::atomic<bool> p1_aborted{false};

        std::atomic<u32> sum_stats[kStepStatsExtCount];
        for (std::size_t i = 0; i < kStepStatsExtCount; ++i) {
            sum_stats[i].store(0U, std::memory_order_relaxed);
        }
        if (skipped_ev_trunc != 0U) {
            sum_stats[kStepStatEvTrunc].store(skipped_ev_trunc, std::memory_order_relaxed);
        }
        std::atomic<int> total_tc{frozen_tc};

        std::mutex err_mu;
        std::exception_ptr saved_exc = nullptr;
        int p2_n_maj = 0;
        int p2_n_min = 0;
        int p2_work_maj = 0;
        int p2_total_work = 0;
        int p2_chunk = 4;

        pool_.parallel_run_all(n_thr, [&](int tid, int active_thr) {
            u32 loc_stats[kStepStatsExtCount] = {};
            int chunk_tc = 0;
            try {
                while (true) {
                    const int lo = p1_next.fetch_add(work_chunk_p1, std::memory_order_relaxed);
                    if (lo >= n_work) {
                        break;
                    }
                    const int hi = std::min(lo + work_chunk_p1, n_work);
                    for (int idx = lo; idx < hi; ++idx) {
                        const int g = work_gids[idx];
                        step_one_lane_impl(ctx, g, loc_stats, chunk_tc);
                        if (bf.event_lens.ptr[g] >= max_events_) {
                            ++loc_stats[kStepStatEvTrunc];
                        }
                        if (rk_base != nullptr) {
                            const std::size_t gu = static_cast<std::size_t>(g);
                            stage_single_game_into_raw_k(
                                bf,
                                rk_base,
                                *rk_layout,
                                tick_base_g + gu,
                                gu,
                                stage.skip_belief_targets
                            );
                        }
                    }
                }
                for (std::size_t i = 0; i < kStepStatsExtCount; ++i) {
                    if (loc_stats[i] != 0U) {
                        sum_stats[i].fetch_add(loc_stats[i], std::memory_order_relaxed);
                    }
                }
                if (chunk_tc != 0) {
                    total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
                }
            } catch (...) {
                p1_next.store(n_work, std::memory_order_relaxed);
                {
                    const std::lock_guard<std::mutex> lock(err_mu);
                    if (!saved_exc) {
                        saved_exc = std::current_exception();
                    }
                }
                p1_aborted.store(true, std::memory_order_release);
            }

            // Guarantee EVERY active thread arrives before tid == 0 releases Phase 2.
            p1_arrived.fetch_add(1, std::memory_order_acq_rel);

            int go = 0;
            if (tid == 0) {
                int spin = 0;
                while (p1_arrived.load(std::memory_order_acquire) < active_thr) {
                    WorkPool::spin_pause();
                    if ((++spin & 4095) == 0) {
                        std::this_thread::yield();
                    }
                }
                if (p1_aborted.load(std::memory_order_acquire)) {
                    p2_go.store(-1, std::memory_order_release);
                    return;
                }
                try {
                    for (std::size_t i = 0; i < kStepStatsExtCount; ++i) {
                        bf.step_stats_ext_u32.ptr[i] = sum_stats[i].load(std::memory_order_relaxed);
                    }
                    for (int i = 0; i < 10; ++i) {
                        bf.step_stats_u32.ptr[i] = bf.step_stats_ext_u32.ptr[i];
                    }
                    if (out_stats != nullptr) {
                        out_stats->load_from_u32(bf.step_stats_ext_u32.ptr);
                    }
                    if (!skip_compact) {
                        compact_descriptors(cohort);
                    } else {
                        bf.actual_tc = total_tc.load(std::memory_order_relaxed);
                        bf.overflow_count = 0;
                    }

                    const bool overflow = run_prefix_sum();
                    if (!overflow) {
                        const int n_maj = fb.last_n_maj;
                        const int n_min = fb.last_n_min;
                        for (int j = n_maj; j < b_maj; ++j) {
                            fb.maj_gids.ptr[j] = batch_;
                        }
                        for (int j = n_min; j < b_min; ++j) {
                            fb.min_gids.ptr[j] = batch_;
                        }
                        u32* flat = fb.flat_u32.ptr;
                        if (flat != nullptr) {
                            p2_n_maj = n_maj;
                            p2_n_min = n_min;
                            p2_work_maj = std::max(n_maj, fb.dirty_maj);
                            const int p2_work_min = std::max(n_min, fb.dirty_min);
                            p2_total_work = p2_work_maj + p2_work_min;
                            p2_chunk = mem_copy_chunk(p2_total_work);

                            // Pad tail metadata once on thread 0 (zero NaN on unused slots).
                            u32* meta = flat + fb.layout.meta_i32.start;
                            u32* maj_el = meta;
                            u32* maj_lc = meta + static_cast<std::size_t>(b_maj);
                            u32* min_el = meta + static_cast<std::size_t>(2 * b_maj);
                            u32* min_lc = meta + static_cast<std::size_t>(2 * b_maj + b_min);
                            for (int j = n_maj; j < b_maj; ++j) {
                                maj_el[static_cast<std::size_t>(j)] = 0U;
                                maj_lc[static_cast<std::size_t>(j)] = 1U;
                            }
                            for (int j = n_min; j < b_min; ++j) {
                                min_el[static_cast<std::size_t>(j)] = 0U;
                                min_lc[static_cast<std::size_t>(j)] = 1U;
                            }
                            fb.dirty_maj = n_maj;
                            fb.dirty_min = n_min;
                            go = (p2_total_work > 0) ? 1 : -1;
                        } else {
                            fb.dirty_maj = 0;
                            fb.dirty_min = 0;
                            go = -1;
                        }
                    } else {
                        go = -1;
                    }
                    p2_go.store(go, std::memory_order_release);
                } catch (...) {
                    {
                        const std::lock_guard<std::mutex> lock(err_mu);
                        if (!saved_exc) {
                            saved_exc = std::current_exception();
                        }
                    }
                    p2_go.store(-1, std::memory_order_release);
                    return;
                }
            } else {
                int spin = 0;
                while ((go = p2_go.load(std::memory_order_acquire)) == 0) {
                    WorkPool::spin_pause();
                    if ((++spin & 4095) == 0) {
                        std::this_thread::yield();
                    }
                }
            }

            if (go <= 0) {
                return;
            }

            // Phase 2: same awake workers pack L2/L3-hot CohortBuffers into fb.flat_u32!
            while (true) {
                const int lo = p2_next.fetch_add(p2_chunk, std::memory_order_relaxed);
                if (lo >= p2_total_work) {
                    break;
                }
                const int hi = std::min(lo + p2_chunk, p2_total_work);
                pack_flat_part_slot_range_no_stage(bf, fb, p2_n_maj, p2_n_min, p2_work_maj, lo, hi);
            }
        });

        if (saved_exc) {
            std::rethrow_exception(saved_exc);
        }
        return bf.actual_tc;
    }

    // TRUE single-WorkPool-dispatch 2-phase step + stage + 4-bucket (3-opponent) flat pack:
    //   Phase 1 (dynamic chunks across all awake threads): step + encode + raw-K stage + stats
    //   In-pool spin barrier (0 futex syscalls): thread 0 resolves post-step opponent slot per
    //     lane (with replacement_seat_opp_slot on term_done), sorts distinct opp slots descending
    //     by (count, slot_id), and assigns buckets 0..3 / 255 bit-identically to Python.
    //   Phase 2 (same awake threads, L2/L3-hot bf): packs buckets 0..3 into fb.flat_u32 if !overflow
    int step_and_encode_two_phase_flat_part4_impl(
        int cohort,
        FlatPart4Buffer& fb,
        const StepPack3OppArgs& args,
        std::array<i32, 3>& out_b_slots,
        int& out_n_strag
    ) {
        if (args.actions_ext == nullptr) {
            throw std::invalid_argument(
                "step_encode_and_pack_flat_3opp: actions_ext must not be null"
            );
        }
        if (args.seat_opp_slot == nullptr) {
            throw std::invalid_argument(
                "step_encode_and_pack_flat_3opp: seat_opp_slot must not be null"
            );
        }
        const bool skip_compact = args.step_opts.skip_compact;
        const bool stop_at_kyoku = args.step_opts.stop_at_kyoku;
        const bool compute_aivat = args.step_opts.compute_aivat;

        RawKFlatBuffer* rk = (args.stage.buf_slot >= 0) ? prepare_raw_k_slot(args.stage) : nullptr;
        u32* rk_base = (rk != nullptr) ? rk->flat_u32.ptr : nullptr;
        const FlatRawKLayout* rk_layout = (rk != nullptr) ? &rk->layout : nullptr;
        const std::size_t tick_base_g = (rk != nullptr)
            ? static_cast<std::size_t>(args.stage.tick_in_k) * static_cast<std::size_t>(batch_)
            : 0U;

        auto& bf = bufs_[cohort];
        const int b_caps[4] = {fb.layout.b[0], fb.layout.b[1], fb.layout.b[2], fb.layout.b[3]};

        StepLaneCtx ctx{};
        ctx.cohort = cohort;
        ctx.actions_ext = args.actions_ext;
        ctx.hero_seat_mask = args.hero_seat_mask;
        ctx.opts = args.step_opts;
        ctx.do_aivat20 = enable_aivat_vr2_ && compute_aivat;
        ctx.do_aivat28 = aivat_v28_ && compute_aivat;
        ctx.do_aivat = ctx.do_aivat20 || ctx.do_aivat28;
        ctx.do_draw37 = emit_draw_cv37_;

        int n_work = 0;
        int frozen_tc = 0;
        u32 skipped_ev_trunc = 0U;
        i32* work_gids = bf.work_gids.ptr;
        const u8* dead_clr = bf.dead_cleared.ptr;
        const u8* is_term = bf.is_terminated.ptr;
        const u8* f_froz = bf.fork_frozen.ptr;
        const i32* lc_ptr = bf.legal_counts.ptr;
        for (int g = 0; g < batch_; ++g) {
            if (dead_clr[g] != 0U) {
                if (is_term[g] != 0U) {
                    if (bf.event_lens.ptr[g] >= max_events_) {
                        ++skipped_ev_trunc;
                    }
                    if (rk_base != nullptr) {
                        const std::size_t gu = static_cast<std::size_t>(g);
                        stage_single_game_into_raw_k(
                            bf,
                            rk_base,
                            *rk_layout,
                            tick_base_g + gu,
                            gu,
                            args.stage.skip_belief_targets
                        );
                    }
                    continue;
                }
                if (stop_at_kyoku && f_froz[g] != 0U) {
                    frozen_tc += lc_ptr[g];
                    if (bf.event_lens.ptr[g] >= max_events_) {
                        ++skipped_ev_trunc;
                    }
                    if (rk_base != nullptr) {
                        const std::size_t gu = static_cast<std::size_t>(g);
                        stage_single_game_into_raw_k(
                            bf,
                            rk_base,
                            *rk_layout,
                            tick_base_g + gu,
                            gu,
                            args.stage.skip_belief_targets
                        );
                    }
                    continue;
                }
            }
            work_gids[n_work++] = g;
        }

        constexpr int kStackBatchCap = 1024;
        i32 stack_seat_slot[kStackBatchCap];
        std::vector<i32> heap_seat_slot;
        i32* seat_slot_tmp = stack_seat_slot;
        if (batch_ > kStackBatchCap) {
            heap_seat_slot.resize(static_cast<std::size_t>(batch_));
            seat_slot_tmp = heap_seat_slot.data();
        }

        auto run_prefix_sum_4 = [&]() -> bool {
            struct OppSlotCount {
                i32 sk = 0;
                int cnt = 0;
            };
            constexpr int kStackDistinctCap = 32;
            OppSlotCount stack_slots[kStackDistinctCap];
            std::vector<OppSlotCount> heap_slots;
            int n_distinct = 0;

            for (int g = 0; g < batch_; ++g) {
                const i32* active_slots =
                    (args.replacement_seat_opp_slot != nullptr && bf.term_done.ptr[g] != 0U)
                    ? args.replacement_seat_opp_slot
                    : args.seat_opp_slot;
                const int seat = static_cast<int>(bf.actor_seat.ptr[g]) & 3;
                const i32 sk =
                    active_slots[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(seat)];
                seat_slot_tmp[g] = sk;
                if (args.out_seat_slot_i32 != nullptr) {
                    args.out_seat_slot_i32[g] = sk;
                }
                if (sk == -1) {
                    continue;
                }
                bool found = false;
                if (heap_slots.empty()) {
                    for (int i = 0; i < n_distinct; ++i) {
                        if (stack_slots[i].sk == sk) {
                            ++stack_slots[i].cnt;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        if (n_distinct < kStackDistinctCap) {
                            stack_slots[n_distinct++] = OppSlotCount{sk, 1};
                        } else {
                            heap_slots.assign(stack_slots, stack_slots + kStackDistinctCap);
                            heap_slots.push_back(OppSlotCount{sk, 1});
                            n_distinct = static_cast<int>(heap_slots.size());
                        }
                    }
                } else {
                    for (auto& e : heap_slots) {
                        if (e.sk == sk) {
                            ++e.cnt;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        heap_slots.push_back(OppSlotCount{sk, 1});
                        n_distinct = static_cast<int>(heap_slots.size());
                    }
                }
            }

            OppSlotCount* slot_arr = heap_slots.empty() ? stack_slots : heap_slots.data();
            if (n_distinct > 1) {
                std::sort(
                    slot_arr,
                    slot_arr + n_distinct,
                    [](const OppSlotCount& a, const OppSlotCount& b) noexcept {
                        return (a.cnt != b.cnt) ? (a.cnt > b.cnt) : (a.sk > b.sk);
                    }
                );
            }

            std::array<i32, 3> b_slots = args.default_palette;
            if (n_distinct == 1) {
                b_slots = {slot_arr[0].sk, slot_arr[0].sk, slot_arr[0].sk};
            } else if (n_distinct == 2) {
                b_slots = {slot_arr[0].sk, slot_arr[1].sk, slot_arr[0].sk};
            } else if (n_distinct >= 3) {
                b_slots = {slot_arr[0].sk, slot_arr[1].sk, slot_arr[2].sk};
            }

            int n[4] = {0, 0, 0, 0};
            int n_strag = 0;
            int m0 = 0;
            for (int g = 0; g < batch_; ++g) {
                const i32 sk = seat_slot_tmp[g];
                u8 bid = 0U;
                if (sk == -1) {
                    const int j = n[0]++;
                    if (j < b_caps[0]) {
                        fb.gids[0].ptr[j] = g;
                    }
                    bid = 0U;
                } else if (n_distinct == 1) {
                    int bk = 1 + (m0 % 3);
                    ++m0;
                    if (n[bk] >= b_caps[bk]) {
                        const int alt1 = (bk % 3) + 1;
                        const int alt2 = ((bk + 1) % 3) + 1;
                        if (n[alt1] < b_caps[alt1]) {
                            bk = alt1;
                        } else if (n[alt2] < b_caps[alt2]) {
                            bk = alt2;
                        }
                    }
                    if (n[bk] < b_caps[bk]) {
                        fb.gids[bk].ptr[n[bk]++] = g;
                        bid = static_cast<u8>(bk);
                    } else {
                        bid = 255U;
                        ++n_strag;
                    }
                } else if (n_distinct == 2) {
                    if (sk == b_slots[0]) {
                        int bk = ((m0 & 1) == 0) ? 1 : 3;
                        ++m0;
                        if (n[bk] >= b_caps[bk]) {
                            bk = (bk == 1) ? 3 : 1;
                        }
                        if (n[bk] < b_caps[bk]) {
                            fb.gids[bk].ptr[n[bk]++] = g;
                            bid = static_cast<u8>(bk);
                        } else {
                            bid = 255U;
                            ++n_strag;
                        }
                    } else {
                        if (n[2] < b_caps[2]) {
                            fb.gids[2].ptr[n[2]++] = g;
                            bid = 2U;
                        } else {
                            bid = 255U;
                            ++n_strag;
                        }
                    }
                } else {
                    int bk = -1;
                    if (sk == b_slots[0]) {
                        bk = 1;
                    } else if (sk == b_slots[1]) {
                        bk = 2;
                    } else if (sk == b_slots[2]) {
                        bk = 3;
                    }
                    if (bk > 0 && n[bk] < b_caps[bk]) {
                        fb.gids[bk].ptr[n[bk]++] = g;
                        bid = static_cast<u8>(bk);
                    } else {
                        bid = 255U;
                        ++n_strag;
                    }
                }
                if (args.out_bucket_id_u8 != nullptr) {
                    args.out_bucket_id_u8[g] = bid;
                }
            }

            const bool overflow = (n[0] > b_caps[0]) || (n[1] > b_caps[1]) || (n[2] > b_caps[2]) ||
                (n[3] > b_caps[3]);
            for (int k = 0; k < 4; ++k) {
                fb.last_counts[k] = n[k];
                fb.counts.ptr[k] = static_cast<i32>(n[k]);
                const int fill_from = std::min(n[k], b_caps[k]);
                for (int j = fill_from; j < b_caps[k]; ++j) {
                    fb.gids[k].ptr[j] = -1;
                }
            }
            fb.last_n_alive = batch_ - n_strag;
            fb.last_overflow = overflow;
            out_b_slots = b_slots;
            out_n_strag = n_strag;
            if (!overflow && args.comb_out != nullptr) {
                std::fill_n(args.comb_out, static_cast<std::size_t>(batch_), static_cast<i32>(0));
                const int base_off[4] =
                    {0, b_caps[0], b_caps[0] + b_caps[1], b_caps[0] + b_caps[1] + b_caps[2]};
                for (int k = 0; k < 4; ++k) {
                    for (int j = 0; j < n[k]; ++j) {
                        args.comb_out[fb.gids[k].ptr[j]] = static_cast<i32>(base_off[k] + j);
                    }
                }
            }
            return overflow;
        };

        if (n_work == 0) {
            std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
            std::memset(bf.step_stats_ext_u32.ptr, 0, kStepStatsExtCount * sizeof(u32));
            bf.step_stats_ext_u32.ptr[kStepStatEvTrunc] = skipped_ev_trunc;
            if (args.out_stats != nullptr) {
                args.out_stats->load_from_u32(bf.step_stats_ext_u32.ptr);
            }
            if (!skip_compact) {
                compact_descriptors(cohort);
            } else {
                bf.actual_tc = frozen_tc;
                bf.overflow_count = 0;
            }
            if (!run_prefix_sum_4()) {
                pack_flat_part4_payload(bf, fb, fb.last_counts);
            }
            return bf.actual_tc;
        }

        const int work_chunk_p1 =
            (n_work <= 128) ? 2 : std::clamp(n_work / std::max(1, pool_.num_threads() * 4), 2, 4);
        const int n_chunks_p1 = (n_work + work_chunk_p1 - 1) / work_chunk_p1;
        const int est_pack_chunks =
            std::max(1, (b_caps[0] + b_caps[1] + b_caps[2] + b_caps[3] + 3) / 4);
        const int n_thr =
            std::clamp(std::max(n_chunks_p1, est_pack_chunks), 1, pool_.num_threads());

        alignas(64) std::atomic<int> p1_next{0};
        alignas(64) std::atomic<int> p1_arrived{0};
        alignas(64) std::atomic<int> p2_go{0};
        alignas(64) std::atomic<int> p2_next{0};
        alignas(64) std::atomic<bool> p1_aborted{false};

        std::atomic<u32> sum_stats[kStepStatsExtCount];
        for (std::size_t i = 0; i < kStepStatsExtCount; ++i) {
            sum_stats[i].store(0U, std::memory_order_relaxed);
        }
        if (skipped_ev_trunc != 0U) {
            sum_stats[kStepStatEvTrunc].store(skipped_ev_trunc, std::memory_order_relaxed);
        }
        std::atomic<int> total_tc{frozen_tc};

        std::mutex err_mu;
        std::exception_ptr saved_exc = nullptr;
        int p2_n[4] = {0, 0, 0, 0};
        int p2_off[4] = {0, 0, 0, 0};
        int p2_total_work = 0;
        int p2_chunk = 4;

        pool_.parallel_run_all(n_thr, [&](int tid, int active_thr) {
            u32 loc_stats[kStepStatsExtCount] = {};
            int chunk_tc = 0;
            try {
                while (true) {
                    const int lo = p1_next.fetch_add(work_chunk_p1, std::memory_order_relaxed);
                    if (lo >= n_work) {
                        break;
                    }
                    const int hi = std::min(lo + work_chunk_p1, n_work);
                    for (int idx = lo; idx < hi; ++idx) {
                        const int g = work_gids[idx];
                        step_one_lane_impl(ctx, g, loc_stats, chunk_tc);
                        if (bf.event_lens.ptr[g] >= max_events_) {
                            ++loc_stats[kStepStatEvTrunc];
                        }
                        if (rk_base != nullptr) {
                            const std::size_t gu = static_cast<std::size_t>(g);
                            stage_single_game_into_raw_k(
                                bf,
                                rk_base,
                                *rk_layout,
                                tick_base_g + gu,
                                gu,
                                args.stage.skip_belief_targets
                            );
                        }
                    }
                }
                for (std::size_t i = 0; i < kStepStatsExtCount; ++i) {
                    if (loc_stats[i] != 0U) {
                        sum_stats[i].fetch_add(loc_stats[i], std::memory_order_relaxed);
                    }
                }
                if (chunk_tc != 0) {
                    total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
                }
            } catch (...) {
                p1_next.store(n_work, std::memory_order_relaxed);
                {
                    const std::lock_guard<std::mutex> lock(err_mu);
                    if (!saved_exc) {
                        saved_exc = std::current_exception();
                    }
                }
                p1_aborted.store(true, std::memory_order_release);
            }

            p1_arrived.fetch_add(1, std::memory_order_acq_rel);

            int go = 0;
            if (tid == 0) {
                int spin = 0;
                while (p1_arrived.load(std::memory_order_acquire) < active_thr) {
                    WorkPool::spin_pause();
                    if ((++spin & 4095) == 0) {
                        std::this_thread::yield();
                    }
                }
                if (p1_aborted.load(std::memory_order_acquire)) {
                    p2_go.store(-1, std::memory_order_release);
                    return;
                }
                try {
                    for (std::size_t i = 0; i < kStepStatsExtCount; ++i) {
                        bf.step_stats_ext_u32.ptr[i] = sum_stats[i].load(std::memory_order_relaxed);
                    }
                    for (int i = 0; i < 10; ++i) {
                        bf.step_stats_u32.ptr[i] = bf.step_stats_ext_u32.ptr[i];
                    }
                    if (args.out_stats != nullptr) {
                        args.out_stats->load_from_u32(bf.step_stats_ext_u32.ptr);
                    }
                    if (!skip_compact) {
                        compact_descriptors(cohort);
                    } else {
                        bf.actual_tc = total_tc.load(std::memory_order_relaxed);
                        bf.overflow_count = 0;
                    }

                    const bool overflow = run_prefix_sum_4();
                    if (!overflow) {
                        u32* flat = fb.flat_u32.ptr;
                        if (flat != nullptr) {
                            int total_pack = 0;
                            u32* meta = flat + fb.layout.meta_i32.start;
                            std::size_t moff = 0U;
                            for (int k = 0; k < 4; ++k) {
                                const int nk = fb.last_counts[k];
                                p2_n[k] = nk;
                                p2_off[k] = total_pack;
                                total_pack += std::max(nk, fb.dirty[k]);
                                const auto bk = static_cast<std::size_t>(b_caps[k]);
                                u32* el_k = meta + moff;
                                u32* lc_k = meta + moff + bk;
                                moff += 2U * bk;
                                for (int j = nk; j < b_caps[k]; ++j) {
                                    const std::size_t ju = static_cast<std::size_t>(j);
                                    el_k[ju] = 0U;
                                    lc_k[ju] = 1U;
                                }
                                fb.dirty[k] = nk;
                            }
                            p2_total_work = total_pack;
                            p2_chunk = mem_copy_chunk(p2_total_work);
                            go = (p2_total_work > 0) ? 1 : -1;
                        } else {
                            for (int k = 0; k < 4; ++k) {
                                fb.dirty[k] = 0;
                            }
                            go = -1;
                        }
                    } else {
                        go = -1;
                    }
                    p2_go.store(go, std::memory_order_release);
                } catch (...) {
                    {
                        const std::lock_guard<std::mutex> lock(err_mu);
                        if (!saved_exc) {
                            saved_exc = std::current_exception();
                        }
                    }
                    p2_go.store(-1, std::memory_order_release);
                    return;
                }
            } else {
                int spin = 0;
                while ((go = p2_go.load(std::memory_order_acquire)) == 0) {
                    WorkPool::spin_pause();
                    if ((++spin & 4095) == 0) {
                        std::this_thread::yield();
                    }
                }
            }

            if (go <= 0) {
                return;
            }

            // Phase 2: same awake workers pack L2/L3-hot CohortBuffers into 4-bucket fb.flat_u32!
            while (true) {
                const int lo = p2_next.fetch_add(p2_chunk, std::memory_order_relaxed);
                if (lo >= p2_total_work) {
                    break;
                }
                const int hi = std::min(lo + p2_chunk, p2_total_work);
                pack_flat_part4_slot_range_no_stage(bf, fb, p2_n, p2_off, lo, hi);
            }
        });

        if (saved_exc) {
            std::rethrow_exception(saved_exc);
        }
        return bf.actual_tc;
    }

public:
    // Encode only privileged + belief targets for the current state (used when rolling out with
    // encode_priv=false on low-vCPU containers and filling priv/belief asynchronously later).
    // Pre-deal frozen kyoku-end lanes (fork_frozen[g] != 0, B-1b) are strictly zeroed so PrivQ
    // fork bootstrap cannot read any kyoku k+1 dealt private hand, wall, or dora state.
    void encode_priv_only(int cohort, bool encode_belief = true) {
        check_cohort(cohort);
        const auto& st = states_[cohort];
        auto& bf = bufs_[cohort];
        int n_work = 0;
        i32* work_gids = bf.work_gids.ptr;
        const u8* is_term = bf.is_terminated.ptr;
        for (int g = 0; g < batch_; ++g) {
            if (is_term[g] != 0U) {
                continue;
            }
            work_gids[n_work++] = g;
        }
        if (n_work == 0) {
            return;
        }
        const int work_chunk = std::clamp(n_work / std::max(1, pool_.num_threads() * 4), 1, 8);
        pool_.parallel_for_dynamic(n_work, work_chunk, [&](int lo, int hi) {
            for (int idx = lo; idx < hi; ++idx) {
                const int g = work_gids[idx];
                if (st[g].terminated) {
                    continue;
                }
                if (bf.fork_frozen.ptr[g] != 0U) {
                    zero_priv_lane_outputs(bf, g);
                    continue;
                }
                encode_priv_extra_v72(
                    tables_,
                    st[g],
                    bf.priv_extra.ptr +
                        static_cast<std::size_t>(g) *
                            static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                    encode_belief ? (bf.b1_cd1_u8.ptr + static_cast<std::size_t>(g) * 4U * 37U)
                                  : nullptr,
                    encode_belief ? (bf.b2_wait_u64.ptr + static_cast<std::size_t>(g) * 3U)
                                  : nullptr,
                    encode_belief ? (bf.b2_danger_u64.ptr + static_cast<std::size_t>(g) * 3U)
                                  : nullptr,
                    &rules_,
                    meta_.privq_factorization_a
                );
            }
        });
    }

    // Commit-E P0.1 Cross-Kyoku CRN Fork Clone:
    // Copies `num_pairs` source games from `src_cohort` into `dst_cohort` as paired lanes
    // `(2*p, 2*p+1)` sharing the EXACT SAME fresh continuation seed so future kyoku walls match!
    // `per_seat_draw_queues`: <0 inherits `fork_per_seat_draw_queues_` (default true), 0=off, >0=on.
    void clone_crn_pairs(
        int src_cohort,
        int dst_cohort,
        const i32* src_indices,
        int num_pairs,
        u64 pair_seed_base,
        bool skip_compact = false,
        int per_seat_draw_queues = -1
    ) {
        check_cohort(src_cohort);
        check_cohort(dst_cohort);
        if (src_cohort == dst_cohort) {
            throw std::invalid_argument("clone_crn_pairs: src_cohort and dst_cohort must differ");
        }
        if (num_pairs < 0 || num_pairs > batch_ / 2) {
            throw std::invalid_argument(
                "clone_crn_pairs: num_pairs must be in [0, batch_per_cohort / 2]"
            );
        }
        if (num_pairs > 0 && src_indices == nullptr) {
            throw std::invalid_argument("clone_crn_pairs: src_indices must not be null");
        }
        for (int p = 0; p < num_pairs; ++p) {
            const int sg = src_indices[p];
            if (sg < 0 || sg >= batch_) {
                throw std::out_of_range("clone_crn_pairs: src_indices element out of range");
            }
        }
        const bool use_ps =
            (per_seat_draw_queues < 0) ? fork_per_seat_draw_queues_ : (per_seat_draw_queues != 0);
        const auto& sst = states_[src_cohort];
        const auto& sdl = deals_[src_cohort];
        auto& dst = states_[dst_cohort];
        auto& dsd = seeds_[dst_cohort];
        auto& ddl = deals_[dst_cohort];
        auto& bf = bufs_[dst_cohort];
        std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
        std::memset(bf.fork_frozen.ptr, 0, static_cast<std::size_t>(batch_));
        std::atomic<int> total_tc{0};

        pool_.parallel_for_dynamic(num_pairs, 4, [&](int lo, int hi) {
            int chunk_tc = 0;
            for (int p = lo; p < hi; ++p) {
                const int sg = src_indices[p];
                const u64 pseed = splitmix64(pair_seed_base ^ static_cast<u64>(p));
                const int d0 = 2 * p;
                const int d1 = 2 * p + 1;
                dst[d0] = sst[sg];
                if (use_ps) {
                    vr2_detail::enable_per_seat_queues_on_state(tables_, rules_, dst[d0]);
                }
                dst[d1] = dst[d0];
                dsd[d0] = pseed;
                dsd[d1] = pseed;
                ddl[d0] = sdl[sg];
                ddl[d1] = sdl[sg];
                bf.is_terminated.ptr[d0] = dst[d0].terminated ? 1U : 0U;
                bf.is_terminated.ptr[d1] = dst[d1].terminated ? 1U : 0U;
                bf.dead_cleared.ptr[d0] = dst[d0].terminated ? 1U : 0U;
                bf.dead_cleared.ptr[d1] = dst[d1].terminated ? 1U : 0U;
                bf.term_done.ptr[d0] = 0U;
                bf.term_done.ptr[d1] = 0U;
                bf.kyoku_done.ptr[d0] = 0U;
                bf.kyoku_done.ptr[d1] = 0U;
                bf.kyoku_open_mask.ptr[d0] = 0U;
                bf.kyoku_open_mask.ptr[d1] = 0U;
                for (int seat = 0; seat < 4; ++seat) {
                    bf.kyoku_dama_win_mask.ptr[d0 * 4 + seat] = 0U;
                    bf.kyoku_dama_win_mask.ptr[d1 * 4 + seat] = 0U;
                    bf.kyoku_open_win_mask.ptr[d0 * 4 + seat] = 0U;
                    bf.kyoku_open_win_mask.ptr[d1 * 4 + seat] = 0U;
                }
                if (enable_aivat_vr2_ || aivat_v28_) {
                    reset_aivat_lane(dst_cohort, d0);
                    reset_aivat_lane(dst_cohort, d1);
                }
                if (emit_draw_cv37_) {
                    zero_draw_cv37_lane(bf, d0);
                    zero_draw_cv37_lane(bf, d1);
                }
                encode_game_into_scratch(dst_cohort, d0, false);
                copy_encoded_lane(bf, d0, d1, false);
                bf.quad_gen.ptr[d1] = static_cast<i32>(game_gen_[dst_cohort][d1] & 0x7FFFFFFFULL);
                chunk_tc += bf.legal_counts.ptr[d0] + bf.legal_counts.ptr[d1];
            }
            total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
        });
        // Zero unused lanes if 2*num_pairs < batch_
        for (int g = 2 * num_pairs; g < batch_; ++g) {
            bf.legal_counts.ptr[g] = 0;
            bf.call_opp_u8.ptr[g] = 0U;
            bf.riichi_opp_u8.ptr[g] = 0U;
            bf.win_opp_u8.ptr[g] = 0U;
            bf.term_done.ptr[g] = 0U;
            bf.kyoku_done.ptr[g] = 0U;
            bf.kyoku_open_mask.ptr[g] = 0U;
            bf.step_call_opp.ptr[g] = 0U;
            bf.step_call_chosen.ptr[g] = 0U;
            bf.step_riichi_opp.ptr[g] = 0U;
            bf.step_riichi_ch.ptr[g] = 0U;
            bf.step_win_legal.ptr[g] = 0U;
            bf.step_win_chosen.ptr[g] = 0U;
            bf.step_ron.ptr[g] = 0U;
            bf.step_tsumo.ptr[g] = 0U;
            for (int p = 0; p < 4; ++p) {
                bf.kyoku_dama_win_mask.ptr[g * 4 + p] = 0U;
                bf.kyoku_open_win_mask.ptr[g * 4 + p] = 0U;
                bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
            }
            std::memset(bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U, 0, 32U * 16U);
            if (bf.cand_feat.ptr != nullptr) {
                std::memset(
                    bf.cand_feat.ptr +
                        static_cast<std::size_t>(g) *
                            static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                    0,
                    static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
            }
            std::fill_n(bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U, 32U, -1);
            bf.is_terminated.ptr[g] = 1U;
            bf.dead_cleared.ptr[g] = 1U;
            dst[g].terminated = true;
            if (enable_aivat_vr2_ || aivat_v28_) {
                zero_aivat_lane_outputs(bf, g);
            }
            if (emit_draw_cv37_) {
                zero_draw_cv37_lane(bf, g);
            }
        }
        if (!skip_compact) {
            compact_descriptors(dst_cohort);
        } else {
            bf.actual_tc = total_tc.load(std::memory_order_relaxed);
            bf.overflow_count = 0;
        }
    }

    // Rollout-wide multi-wave fork snapshot staging (Commit B + E + Wave-9 Bet #2 ASI):
    // Captures `count` live game states from `src_cohort` into staging slots
    // `[dst_offset, dst_offset + count)` across multiple rollout ticks, recording
    // live-wall remaining counts + (src_cohort, game_idx, tick_meta, live_wall)
    // metadata so Python ASI can compute exact cost c(x_i) in < 0.05 ms.
    void clear_fork_snaps() noexcept {
        fork_snaps_.clear();
        fork_snap_deals_.clear();
        fork_snap_live_walls_.clear();
        fork_snap_meta_.clear();
    }

    int fork_snap_count() const noexcept {
        return static_cast<int>(fork_snaps_.size());
    }

    void save_fork_snaps(
        int src_cohort,
        const i32* src_indices,
        int dst_offset,
        int count,
        int tick_meta = -1
    ) {
        check_cohort(src_cohort);
        if (dst_offset < 0 || count < 0) {
            throw std::invalid_argument(
                "save_fork_snaps: dst_offset and count must be non-negative"
            );
        }
        if (count > 0 && src_indices == nullptr) {
            throw std::invalid_argument("save_fork_snaps: null src_indices");
        }
        for (int i = 0; i < count; ++i) {
            const int sg = src_indices[i];
            if (sg < 0 || sg >= batch_) {
                throw std::out_of_range(
                    "save_fork_snaps: src_indices out of [0, batch_per_cohort)"
                );
            }
        }
        const std::size_t need =
            static_cast<std::size_t>(dst_offset) + static_cast<std::size_t>(count);
        if (fork_snaps_.size() < need) {
            fork_snaps_.resize(need);
            fork_snap_deals_.resize(need);
            fork_snap_live_walls_.resize(need, 0);
            fork_snap_meta_.resize(need * 4U, 0);
        }
        const auto& sst = states_[src_cohort];
        const auto& sdl = deals_[src_cohort];
        for (int i = 0; i < count; ++i) {
            const int sg = src_indices[i];
            const std::size_t slot =
                static_cast<std::size_t>(dst_offset) + static_cast<std::size_t>(i);
            const State& s = sst[sg];
            fork_snaps_[slot] = s;
            fork_snap_deals_[slot] = sdl[sg];
            const i32 lw = static_cast<i32>(clamp_int(
                static_cast<int>(s.round.next_deck_ix) - static_cast<int>(s.round.last_deck_ix) + 1,
                0,
                70
            ));
            fork_snap_live_walls_[slot] = lw;
            fork_snap_meta_[slot * 4U + 0U] = static_cast<i32>(src_cohort);
            fork_snap_meta_[slot * 4U + 1U] = static_cast<i32>(sg);
            fork_snap_meta_[slot * 4U + 2U] = static_cast<i32>(tick_meta);
            fork_snap_meta_[slot * 4U + 3U] = lw;
        }
    }

    std::vector<i32> get_fork_snap_live_walls(int count = -1) const {
        const std::size_t total = fork_snap_live_walls_.size();
        const std::size_t n = (count < 0) ? total : static_cast<std::size_t>(count);
        if (n > total) {
            throw std::out_of_range(
                "get_fork_snap_live_walls: count exceeds buffered snapshot count"
            );
        }
        return std::vector<i32>(
            fork_snap_live_walls_.begin(),
            fork_snap_live_walls_.begin() + static_cast<std::ptrdiff_t>(n)
        );
    }

    const std::vector<i32>& fork_snap_live_walls() const noexcept {
        return fork_snap_live_walls_;
    }

    const std::vector<i32>& fork_snap_meta() const noexcept {
        return fork_snap_meta_;
    }

    void materialize_crn_forks(
        int dst_cohort,
        int num_pairs,
        u64 pair_seed_base,
        bool encode_priv = true,
        int src_pair_offset = 0,
        bool skip_compact = false,
        int per_seat_draw_queues = -1,
        bool encode_belief = true
    ) {
        check_cohort(dst_cohort);
        if (src_pair_offset < 0 || num_pairs < 0 || num_pairs > batch_ / 2 ||
            fork_snaps_.size() <
                static_cast<std::size_t>(src_pair_offset) + static_cast<std::size_t>(num_pairs)) {
            throw std::invalid_argument(
                "materialize_crn_forks: invalid num_pairs or src_pair_offset"
            );
        }
        const bool use_ps =
            (per_seat_draw_queues < 0) ? fork_per_seat_draw_queues_ : (per_seat_draw_queues != 0);
        auto& dst = states_[dst_cohort];
        auto& dsd = seeds_[dst_cohort];
        auto& ddl = deals_[dst_cohort];
        auto& bf = bufs_[dst_cohort];
        std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
        std::memset(bf.fork_frozen.ptr, 0, static_cast<std::size_t>(batch_));
        if (encode_priv && !encode_belief) {
            std::memset(bf.b1_cd1_u8.ptr, 0, static_cast<std::size_t>(batch_) * 4U * 37U);
            std::memset(bf.b2_wait_u64.ptr, 0, static_cast<std::size_t>(batch_) * 3U * sizeof(u64));
            std::memset(
                bf.b2_danger_u64.ptr,
                0,
                static_cast<std::size_t>(batch_) * 3U * sizeof(u64)
            );
        }
        std::atomic<int> total_tc{0};

        pool_.parallel_for_dynamic(num_pairs, 4, [&](int lo, int hi) {
            int chunk_tc = 0;
            for (int p = lo; p < hi; ++p) {
                const int src_p = src_pair_offset + p;
                const u64 pseed = splitmix64(pair_seed_base ^ static_cast<u64>(src_p));
                const int d0 = 2 * p;
                const int d1 = 2 * p + 1;
                dst[d0] = fork_snaps_[static_cast<std::size_t>(src_p)];
                if (use_ps) {
                    vr2_detail::enable_per_seat_queues_on_state(tables_, rules_, dst[d0]);
                }
                dst[d1] = dst[d0];
                dsd[d0] = pseed;
                dsd[d1] = pseed;
                ddl[d0] = fork_snap_deals_[static_cast<std::size_t>(src_p)];
                ddl[d1] = fork_snap_deals_[static_cast<std::size_t>(src_p)];
                bf.is_terminated.ptr[d0] = dst[d0].terminated ? 1U : 0U;
                bf.is_terminated.ptr[d1] = dst[d1].terminated ? 1U : 0U;
                bf.dead_cleared.ptr[d0] = dst[d0].terminated ? 1U : 0U;
                bf.dead_cleared.ptr[d1] = dst[d1].terminated ? 1U : 0U;
                bf.term_done.ptr[d0] = 0U;
                bf.term_done.ptr[d1] = 0U;
                bf.kyoku_done.ptr[d0] = 0U;
                bf.kyoku_done.ptr[d1] = 0U;
                bf.kyoku_open_mask.ptr[d0] = 0U;
                bf.kyoku_open_mask.ptr[d1] = 0U;
                for (int seat = 0; seat < 4; ++seat) {
                    bf.kyoku_dama_win_mask.ptr[d0 * 4 + seat] = 0U;
                    bf.kyoku_dama_win_mask.ptr[d1 * 4 + seat] = 0U;
                    bf.kyoku_open_win_mask.ptr[d0 * 4 + seat] = 0U;
                    bf.kyoku_open_win_mask.ptr[d1 * 4 + seat] = 0U;
                }
                if (enable_aivat_vr2_ || aivat_v28_) {
                    reset_aivat_lane(dst_cohort, d0);
                    reset_aivat_lane(dst_cohort, d1);
                }
                if (emit_draw_cv37_) {
                    zero_draw_cv37_lane(bf, d0);
                    zero_draw_cv37_lane(bf, d1);
                }
                encode_game_into_scratch(
                    dst_cohort,
                    d0,
                    encode_priv,
                    nullptr,
                    nullptr,
                    encode_belief
                );
                copy_encoded_lane(bf, d0, d1, encode_priv, encode_belief);
                bf.quad_gen.ptr[d1] = static_cast<i32>(game_gen_[dst_cohort][d1] & 0x7FFFFFFFULL);
                chunk_tc += bf.legal_counts.ptr[d0] + bf.legal_counts.ptr[d1];
            }
            total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
        });
        for (int g = 2 * num_pairs; g < batch_; ++g) {
            bf.legal_counts.ptr[g] = 0;
            bf.call_opp_u8.ptr[g] = 0U;
            bf.riichi_opp_u8.ptr[g] = 0U;
            bf.win_opp_u8.ptr[g] = 0U;
            bf.term_done.ptr[g] = 0U;
            bf.kyoku_done.ptr[g] = 0U;
            bf.kyoku_open_mask.ptr[g] = 0U;
            bf.step_call_opp.ptr[g] = 0U;
            bf.step_call_chosen.ptr[g] = 0U;
            bf.step_riichi_opp.ptr[g] = 0U;
            bf.step_riichi_ch.ptr[g] = 0U;
            bf.step_win_legal.ptr[g] = 0U;
            bf.step_win_chosen.ptr[g] = 0U;
            bf.step_ron.ptr[g] = 0U;
            bf.step_tsumo.ptr[g] = 0U;
            for (int p = 0; p < 4; ++p) {
                bf.kyoku_dama_win_mask.ptr[g * 4 + p] = 0U;
                bf.kyoku_open_win_mask.ptr[g * 4 + p] = 0U;
                bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
            }
            std::memset(bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U, 0, 32U * 16U);
            if (bf.cand_feat.ptr != nullptr) {
                std::memset(
                    bf.cand_feat.ptr +
                        static_cast<std::size_t>(g) *
                            static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                    0,
                    static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
            }
            std::fill_n(bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U, 32U, -1);
            bf.is_terminated.ptr[g] = 1U;
            bf.dead_cleared.ptr[g] = 1U;
            dst[g].terminated = true;
            if (enable_aivat_vr2_ || aivat_v28_) {
                zero_aivat_lane_outputs(bf, g);
            }
            if (emit_draw_cv37_) {
                zero_draw_cv37_lane(bf, g);
            }
        }
        if (!skip_compact) {
            compact_descriptors(dst_cohort);
        } else {
            bf.actual_tc = total_tc.load(std::memory_order_relaxed);
            bf.overflow_count = 0;
        }
    }

    // Wave-9 Bet #1 Triangle (K=3) & Bet #2 Indexed ASI Fork Materialization:
    // For i in [0, num_roots), clones `fork_snaps_[snap_indices[i]]` into `k_branches`
    // consecutive lanes `[i * k_branches .. i * k_branches + k_branches - 1]` of `dst_cohort`
    // with identical CRN continuation seed derived from `pair_seed_base + i` (`crn_round_wall_key`
    // locked across all `k_branches` of root `i`), zeroes `fork_frozen` on `dst_cohort`, and
    // encodes initial obs (encoding branch 0 once per root and cloning encoded slabs to branches 1..k-1).
    void materialize_crn_forks_indexed(
        int dst_cohort,
        const i32* snap_indices,
        int num_roots,
        int k_branches,
        u64 pair_seed_base,
        bool encode_priv = true,
        bool skip_compact = false,
        int per_seat_draw_queues = -1,
        bool encode_belief = true
    ) {
        check_cohort(dst_cohort);
        if (num_roots < 0 || k_branches < 1 ||
            static_cast<std::int64_t>(num_roots) * static_cast<std::int64_t>(k_branches) >
                static_cast<std::int64_t>(batch_)) {
            throw std::invalid_argument(
                "materialize_crn_forks_indexed: invalid num_roots/k_branches or N*k_branches > "
                "batch_per_cohort"
            );
        }
        if (num_roots > 0 && snap_indices == nullptr) {
            throw std::invalid_argument("materialize_crn_forks_indexed: null snap_indices");
        }
        const int snap_count = static_cast<int>(fork_snaps_.size());
        for (int i = 0; i < num_roots; ++i) {
            const int sidx = snap_indices[i];
            if (sidx < 0 || sidx >= snap_count) {
                throw std::out_of_range(
                    "materialize_crn_forks_indexed: snap_indices out of [0, snap_count)"
                );
            }
        }
        const bool use_ps =
            (per_seat_draw_queues < 0) ? fork_per_seat_draw_queues_ : (per_seat_draw_queues != 0);

        auto& dst = states_[dst_cohort];
        auto& dsd = seeds_[dst_cohort];
        auto& ddl = deals_[dst_cohort];
        auto& bf = bufs_[dst_cohort];
        std::memset(bf.step_stats_u32.ptr, 0, 10U * sizeof(u32));
        std::memset(bf.fork_frozen.ptr, 0, static_cast<std::size_t>(batch_));
        if (encode_priv && !encode_belief) {
            std::memset(bf.b1_cd1_u8.ptr, 0, static_cast<std::size_t>(batch_) * 4U * 37U);
            std::memset(bf.b2_wait_u64.ptr, 0, static_cast<std::size_t>(batch_) * 3U * sizeof(u64));
            std::memset(
                bf.b2_danger_u64.ptr,
                0,
                static_cast<std::size_t>(batch_) * 3U * sizeof(u64)
            );
        }
        std::atomic<int> total_tc{0};

        pool_.parallel_for_dynamic(num_roots, 4, [&](int lo, int hi) {
            int chunk_tc = 0;
            for (int i = lo; i < hi; ++i) {
                const int sidx = snap_indices[i];
                const u64 pseed = splitmix64(pair_seed_base + static_cast<u64>(i));
                const State& snap_st = fork_snaps_[static_cast<std::size_t>(sidx)];
                const u32 snap_dl = fork_snap_deals_[static_cast<std::size_t>(sidx)];
                const int lane0 = i * k_branches;
                for (int b = 0; b < k_branches; ++b) {
                    const int lane = lane0 + b;
                    if (b == 0) {
                        dst[lane0] = snap_st;
                        if (use_ps) {
                            vr2_detail::enable_per_seat_queues_on_state(
                                tables_,
                                rules_,
                                dst[lane0]
                            );
                        }
                    } else {
                        dst[lane] = dst[lane0];
                    }
                    dsd[lane] = pseed;
                    ddl[lane] = snap_dl;
                    bf.prev_actor_seat.ptr[lane] = static_cast<i32>(snap_st.current_player);
                    bf.is_terminated.ptr[lane] = snap_st.terminated ? 1U : 0U;
                    bf.dead_cleared.ptr[lane] = snap_st.terminated ? 1U : 0U;
                    bf.fork_frozen.ptr[lane] = 0U;
                    bf.term_done.ptr[lane] = 0U;
                    bf.kyoku_done.ptr[lane] = 0U;
                    bf.kyoku_open_mask.ptr[lane] = 0U;
                    bf.step_call_opp.ptr[lane] = 0U;
                    bf.step_call_chosen.ptr[lane] = 0U;
                    bf.step_riichi_opp.ptr[lane] = 0U;
                    bf.step_riichi_ch.ptr[lane] = 0U;
                    bf.step_win_legal.ptr[lane] = 0U;
                    bf.step_win_chosen.ptr[lane] = 0U;
                    bf.step_ron.ptr[lane] = 0U;
                    bf.step_tsumo.ptr[lane] = 0U;
                    for (int p = 0; p < 4; ++p) {
                        bf.kyoku_dama_win_mask.ptr[lane * 4 + p] = 0U;
                        bf.kyoku_open_win_mask.ptr[lane * 4 + p] = 0U;
                        bf.term_rank4.ptr[lane * 4 + p] = 0;
                        bf.rewards4.ptr[lane * 4 + p] = 0.0F;
                        bf.ds4_pts.ptr[lane * 4 + p] = 0.0F;
                    }
                    if (enable_aivat_vr2_ || aivat_v28_) {
                        reset_aivat_lane(dst_cohort, lane);
                    }
                    if (emit_draw_cv37_) {
                        zero_draw_cv37_lane(bf, lane);
                    }
                    if (b == 0) {
                        encode_game_into_scratch(
                            dst_cohort,
                            lane0,
                            encode_priv,
                            nullptr,
                            nullptr,
                            encode_belief
                        );
                    } else {
                        copy_encoded_lane(bf, lane0, lane, encode_priv, encode_belief);
                        bf.quad_gen.ptr[lane] =
                            static_cast<i32>(game_gen_[dst_cohort][lane] & 0x7FFFFFFFULL);
                    }
                    chunk_tc += bf.legal_counts.ptr[lane];
                }
            }
            total_tc.fetch_add(chunk_tc, std::memory_order_relaxed);
        });

        const int active_lanes = num_roots * k_branches;
        for (int g = active_lanes; g < batch_; ++g) {
            bf.legal_counts.ptr[g] = 0;
            bf.call_opp_u8.ptr[g] = 0U;
            bf.riichi_opp_u8.ptr[g] = 0U;
            bf.win_opp_u8.ptr[g] = 0U;
            bf.term_done.ptr[g] = 0U;
            bf.kyoku_done.ptr[g] = 0U;
            bf.kyoku_open_mask.ptr[g] = 0U;
            bf.step_call_opp.ptr[g] = 0U;
            bf.step_call_chosen.ptr[g] = 0U;
            bf.step_riichi_opp.ptr[g] = 0U;
            bf.step_riichi_ch.ptr[g] = 0U;
            bf.step_win_legal.ptr[g] = 0U;
            bf.step_win_chosen.ptr[g] = 0U;
            bf.step_ron.ptr[g] = 0U;
            bf.step_tsumo.ptr[g] = 0U;
            for (int p = 0; p < 4; ++p) {
                bf.kyoku_dama_win_mask.ptr[g * 4 + p] = 0U;
                bf.kyoku_open_win_mask.ptr[g * 4 + p] = 0U;
                bf.term_rank4.ptr[g * 4 + p] = 0;
                bf.rewards4.ptr[g * 4 + p] = 0.0F;
                bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
            }
            std::memset(bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U, 0, 32U * 16U);
            if (bf.cand_feat.ptr != nullptr) {
                std::memset(
                    bf.cand_feat.ptr +
                        static_cast<std::size_t>(g) *
                            static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                    0,
                    static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
            }
            std::fill_n(bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U, 32U, -1);
            bf.is_terminated.ptr[g] = 1U;
            bf.dead_cleared.ptr[g] = 1U;
            bf.fork_frozen.ptr[g] = 0U;
            dst[g].terminated = true;
            if (enable_aivat_vr2_ || aivat_v28_) {
                zero_aivat_lane_outputs(bf, g);
            }
            if (emit_draw_cv37_) {
                zero_draw_cv37_lane(bf, g);
            }
        }
        if (!skip_compact) {
            compact_descriptors(dst_cohort);
        } else {
            bf.actual_tc = total_tc.load(std::memory_order_relaxed);
            bf.overflow_count = 0;
        }
    }

    // VR-2 Channel-20 Imaginary Opening-Deal Reshuffle & PrivQ Packet Encoder:
    // Reshuffles every newly-started kyoku in `cohort` (kyoku_done != 0 && term_done == 0, or all
    // valid opening-deal lanes when only_kyoku_done=false) into `imag_deal_m` i.i.d. Philox-4x32-10
    // 136-tile opening deals (or paired 68-swap antithetic deals when imag_deal_anti=true) and
    // encodes [N_imag, 39, 128] (tok_pub / pad128 alias), [N_imag, 39, 16] (priv_extra),
    // [N_imag, 72] events_u32, and [N_imag] event_lens in parallel.
    void materialize_imag_deals_into(
        int cohort,
        int imag_deal_m,
        u64 seed,
        ImagDealBatch& out,
        bool include_real = false,
        bool only_kyoku_done = true,
        bool store_states = false,
        int antithetic_override = -1
    ) {
        check_cohort(cohort);
        if (imag_deal_m < 0 || (imag_deal_m == 0 && !include_real)) {
            throw std::invalid_argument(
                "materialize_imag_deals: imag_deal_m must be positive (or >= 0 with include_real)"
            );
        }
        const bool use_anti =
            (antithetic_override < 0) ? imag_deal_anti_ : (antithetic_override != 0);
        const auto& st = states_[cohort];
        const auto& bf = bufs_[cohort];
        std::vector<i32> gids;
        gids.reserve(static_cast<std::size_t>(batch_));
        for (int g = 0; g < batch_; ++g) {
            if (only_kyoku_done && (bf.kyoku_done.ptr[g] == 0U || bf.term_done.ptr[g] != 0U)) {
                continue;
            }
            if (!vr2_detail::is_valid_opening_deal_state(st[g])) {
                continue;
            }
            gids.push_back(g);
        }
        const int n_kyoku = static_cast<int>(gids.size());
        const std::int64_t stride64 =
            static_cast<std::int64_t>(imag_deal_m) + (include_real ? 1LL : 0LL);
        const std::int64_t n_imag64 = static_cast<std::int64_t>(n_kyoku) * stride64;
        if (n_imag64 > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
            throw std::overflow_error("materialize_imag_deals: n_kyoku * stride overflows int");
        }
        const int stride = static_cast<int>(stride64);
        const int n_imag = static_cast<int>(n_imag64);
        out.n_kyoku = n_kyoku;
        out.n_imag = n_imag;
        out.imag_deal_m = imag_deal_m;
        out.include_real = include_real;
        out.ensure(n_imag, wire_version_);
        if (store_states) {
            out.states.resize(static_cast<std::size_t>(n_imag));
        } else {
            out.states.clear();
        }
        if (n_imag == 0) {
            return;
        }
        const u64 step_salt =
            (static_cast<u64>(static_cast<u32>(cohort)) << 32U) ^ static_cast<u64>(n_kyoku);
        pool_.parallel_for_dynamic(n_imag, 8, [&](int lo, int hi) {
            for (int row = lo; row < hi; ++row) {
                const int k = row / stride;
                const int d = row - k * stride;
                const int g = gids[static_cast<std::size_t>(k)];
                const State& real_st = st[g];
                const bool is_real = include_real && (d == 0);
                const u32 draw_m = static_cast<u32>(include_real ? d : (d + 1));

                State local_st;
                const State* enc_st = &real_st;
                if (!is_real) {
                    vr2_detail::reshuffle_opening_deal_state(
                        tables_,
                        rules_,
                        real_st,
                        seed,
                        step_salt,
                        k,
                        draw_m,
                        local_st,
                        use_anti
                    );
                    enc_st = &local_st;
                }
                if (store_states) {
                    out.states[static_cast<std::size_t>(row)] = *enc_st;
                }
                encode_imag_row(
                    *enc_st,
                    out,
                    row,
                    cohort,
                    -1,
                    g,
                    static_cast<i32>(real_st.round.dealer),
                    is_real ? 0 : static_cast<i32>(draw_m)
                );
            }
        });
    }

    std::unique_ptr<ImagDealBatch> materialize_imag_deals(
        int cohort,
        int imag_deal_m,
        u64 seed,
        bool include_real = false,
        bool only_kyoku_done = true,
        bool store_states = false,
        int antithetic_override = -1
    ) {
        auto out = std::make_unique<ImagDealBatch>();
        materialize_imag_deals_into(
            cohort,
            imag_deal_m,
            seed,
            *out,
            include_real,
            only_kyoku_done,
            store_states,
            antithetic_override
        );
        return out;
    }

    // Rollout-wide lightweight kyoku-start capture for a single end-of-rollout TPU privq_ema pass.
    void clear_imag_deals() noexcept {
        imag_snaps_.clear();
        imag_snap_meta_.clear();
    }

    int imag_deal_snap_count() const noexcept {
        return static_cast<int>(imag_snaps_.size());
    }

    int capture_imag_deals(int cohort, int tick_meta = -1) {
        check_cohort(cohort);
        const auto& st = states_[cohort];
        const auto& bf = bufs_[cohort];
        int added = 0;
        for (int g = 0; g < batch_; ++g) {
            if (bf.kyoku_done.ptr[g] == 0U || bf.term_done.ptr[g] != 0U) {
                continue;
            }
            const State& s = st[g];
            if (!vr2_detail::is_valid_opening_deal_state(s)) {
                continue;
            }
            imag_snaps_.push_back(s);
            imag_snap_meta_.push_back(static_cast<i32>(cohort));
            imag_snap_meta_.push_back(static_cast<i32>(g));
            imag_snap_meta_.push_back(static_cast<i32>(tick_meta));
            imag_snap_meta_.push_back(static_cast<i32>(s.round.dealer));
            ++added;
        }
        return added;
    }

    ImagDealBatch& materialize_captured_imag_deals(
        int imag_deal_m,
        u64 seed,
        bool include_real = true,
        bool store_states = false,
        int antithetic_override = -1
    ) {
        if (imag_deal_m < 0 || (imag_deal_m == 0 && !include_real)) {
            throw std::invalid_argument(
                "materialize_captured_imag_deals: imag_deal_m must be positive (or >= 0 with "
                "include_real)"
            );
        }
        const bool use_anti =
            (antithetic_override < 0) ? imag_deal_anti_ : (antithetic_override != 0);
        const int n_kyoku = static_cast<int>(imag_snaps_.size());
        const std::int64_t stride64 =
            static_cast<std::int64_t>(imag_deal_m) + (include_real ? 1LL : 0LL);
        const std::int64_t n_imag64 = static_cast<std::int64_t>(n_kyoku) * stride64;
        if (n_imag64 > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
            throw std::overflow_error(
                "materialize_captured_imag_deals: n_kyoku * stride overflows int"
            );
        }
        const int stride = static_cast<int>(stride64);
        const int n_imag = static_cast<int>(n_imag64);
        auto& out = captured_imag_buf_;
        out.n_kyoku = n_kyoku;
        out.n_imag = n_imag;
        out.imag_deal_m = imag_deal_m;
        out.include_real = include_real;
        out.ensure(n_imag, wire_version_);
        if (store_states) {
            out.states.resize(static_cast<std::size_t>(n_imag));
        } else {
            out.states.clear();
        }
        if (n_imag == 0) {
            return out;
        }
        const u64 step_salt = 0x1A6DEA1ULL ^ static_cast<u64>(n_kyoku);
        pool_.parallel_for_dynamic(n_imag, 8, [&](int lo, int hi) {
            for (int row = lo; row < hi; ++row) {
                const int k = row / stride;
                const int d = row - k * stride;
                const std::size_t ku = static_cast<std::size_t>(k);
                const State& real_st = imag_snaps_[ku];
                const i32 src_c = imag_snap_meta_[ku * 4U + 0U];
                const i32 src_g = imag_snap_meta_[ku * 4U + 1U];
                const i32 src_t = imag_snap_meta_[ku * 4U + 2U];
                const i32 dealer = imag_snap_meta_[ku * 4U + 3U];
                const bool is_real = include_real && (d == 0);
                const u32 draw_m = static_cast<u32>(include_real ? d : (d + 1));

                State local_st;
                const State* enc_st = &real_st;
                if (!is_real) {
                    vr2_detail::reshuffle_opening_deal_state(
                        tables_,
                        rules_,
                        real_st,
                        seed,
                        step_salt,
                        k,
                        draw_m,
                        local_st,
                        use_anti
                    );
                    enc_st = &local_st;
                }
                if (store_states) {
                    out.states[static_cast<std::size_t>(row)] = *enc_st;
                }
                encode_imag_row(
                    *enc_st,
                    out,
                    row,
                    src_c,
                    src_t,
                    src_g,
                    dealer,
                    is_real ? 0 : static_cast<i32>(draw_m)
                );
            }
        });
        return out;
    }

    // Wave-8 Host-side maj/min partition pack (AVX-512 memcpy in ~30us vs 235us/step TPU gather_fusion!).
    // Partitions cohort games into contiguous pre-padded [b_maj, ...] and [b_min, ...] slabs with
    // full 128-wide [39, 128] tokens (tok_u16 aliases tok_pad128_u16) + dense [32, 16] desc_bk.
    bool pack_partitioned_step(
        int cohort,
        const u8* use_minor,
        int b_maj,
        int b_min,
        bool include_tok96 = true
    ) {
        (void)include_tok96;
        check_cohort(cohort);
        if (packed_tok_pub_) {
            throw std::logic_error(
                "pack_partitioned_step: unsupported with packed_tok_pub=true; use flat pack methods"
            );
        }
        if (use_minor == nullptr) {
            throw std::invalid_argument("pack_partitioned_step: use_minor must not be null");
        }
        auto& bf = bufs_[cohort];
        auto& pt = bf.part;
        pt.ensure(batch_, b_maj, b_min, wire_version_);

        int n_maj = 0;
        int n_min = 0;
        for (int g = 0; g < batch_; ++g) {
            const u8 is_min = (use_minor[g] != 0U) ? 1U : 0U;
            pt.use_minor_u8.ptr[g] = is_min;
            if (is_min == 0U) {
                const int j = n_maj++;
                if (j < b_maj) {
                    pt.maj_idx.ptr[j] = g;
                    pt.inv_slot.ptr[g] = j;
                } else {
                    pt.inv_slot.ptr[g] = 0;
                }
            } else {
                const int j = n_min++;
                if (j < b_min) {
                    pt.min_idx.ptr[j] = g;
                    pt.inv_slot.ptr[g] = j;
                } else {
                    pt.inv_slot.ptr[g] = 0;
                }
            }
        }
        for (int j = n_maj; j < b_maj; ++j) {
            pt.maj_idx.ptr[j] = batch_;
        }
        for (int j = n_min; j < b_min; ++j) {
            pt.min_idx.ptr[j] = batch_;
        }
        pt.n_maj = n_maj;
        pt.n_min = n_min;
        pt.fits = (n_maj <= b_maj) && (n_min <= b_min);

        const std::size_t evu = static_cast<std::size_t>(max_events_);
        const bool has_ext = wire_has_tok_ext(wire_version_);
        const bool has_cf = wire_has_cand_feat(wire_version_);
        const int total_slots = b_maj + b_min;
        pool_.parallel_for_dynamic(total_slots, 16, [&](int lo, int hi) {
            for (int slot = lo; slot < hi; ++slot) {
                if (slot < b_maj) {
                    const int j = slot;
                    const std::size_t ju = static_cast<std::size_t>(j);
                    if (j < n_maj) {
                        const std::size_t gu = static_cast<std::size_t>(pt.maj_idx.ptr[j]);
                        std::memcpy(
                            pt.maj_tok_pad128_u16.ptr + ju * 39U * 128U,
                            bf.tok_pub_pad128.ptr + gu * 39U * 128U,
                            39U * 128U * sizeof(u16)
                        );
                        if (has_ext) {
                            std::memcpy(
                                pt.maj_tok_ext_u16.ptr +
                                    ju * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                                bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                                static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                            );
                        }
                        if (has_cf) {
                            std::memcpy(
                                pt.maj_cand_feat_u16.ptr +
                                    ju * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                                bf.cand_feat.ptr +
                                    gu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                                static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                            );
                        }
                        std::memcpy(
                            pt.maj_events_u32.ptr + ju * evu,
                            bf.events_u32.ptr + gu * evu,
                            evu * sizeof(u32)
                        );
                        pt.maj_event_lens.ptr[j] = bf.event_lens.ptr[gu];
                        std::memcpy(
                            pt.maj_desc_bk.ptr + ju * 32U * 16U,
                            bf.desc_bk.ptr + gu * 32U * 16U,
                            32U * 16U
                        );
                        pt.maj_legal_counts.ptr[j] = bf.legal_counts.ptr[gu];
                        pt.maj_cand_offsets.ptr[j] = bf.cand_offsets.ptr[gu];
                    } else {
                        std::memset(
                            pt.maj_tok_pad128_u16.ptr + ju * 39U * 128U,
                            0,
                            39U * 128U * sizeof(u16)
                        );
                        if (has_ext) {
                            std::memset(
                                pt.maj_tok_ext_u16.ptr +
                                    ju * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                                0,
                                static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                            );
                        }
                        if (has_cf) {
                            std::memset(
                                pt.maj_cand_feat_u16.ptr +
                                    ju * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                                0,
                                static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                            );
                        }
                        std::memset(pt.maj_events_u32.ptr + ju * evu, 0, evu * sizeof(u32));
                        pt.maj_event_lens.ptr[j] = 0;
                        std::memset(pt.maj_desc_bk.ptr + ju * 32U * 16U, 0, 32U * 16U);
                        pt.maj_legal_counts.ptr[j] = 0;
                        pt.maj_cand_offsets.ptr[j] = 0;
                    }
                } else {
                    const int j = slot - b_maj;
                    const std::size_t ju = static_cast<std::size_t>(j);
                    if (j < n_min) {
                        const std::size_t gu = static_cast<std::size_t>(pt.min_idx.ptr[j]);
                        std::memcpy(
                            pt.min_tok_pad128_u16.ptr + ju * 39U * 128U,
                            bf.tok_pub_pad128.ptr + gu * 39U * 128U,
                            39U * 128U * sizeof(u16)
                        );
                        if (has_ext) {
                            std::memcpy(
                                pt.min_tok_ext_u16.ptr +
                                    ju * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                                bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                                static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                            );
                        }
                        if (has_cf) {
                            std::memcpy(
                                pt.min_cand_feat_u16.ptr +
                                    ju * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                                bf.cand_feat.ptr +
                                    gu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                                static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                            );
                        }
                        std::memcpy(
                            pt.min_events_u32.ptr + ju * evu,
                            bf.events_u32.ptr + gu * evu,
                            evu * sizeof(u32)
                        );
                        pt.min_event_lens.ptr[j] = bf.event_lens.ptr[gu];
                        std::memcpy(
                            pt.min_desc_bk.ptr + ju * 32U * 16U,
                            bf.desc_bk.ptr + gu * 32U * 16U,
                            32U * 16U
                        );
                        pt.min_legal_counts.ptr[j] = bf.legal_counts.ptr[gu];
                        pt.min_cand_offsets.ptr[j] = bf.cand_offsets.ptr[gu];
                    } else {
                        std::memset(
                            pt.min_tok_pad128_u16.ptr + ju * 39U * 128U,
                            0,
                            39U * 128U * sizeof(u16)
                        );
                        if (has_ext) {
                            std::memset(
                                pt.min_tok_ext_u16.ptr +
                                    ju * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                                0,
                                static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                            );
                        }
                        if (has_cf) {
                            std::memset(
                                pt.min_cand_feat_u16.ptr +
                                    ju * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                                0,
                                static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                            );
                        }
                        std::memset(pt.min_events_u32.ptr + ju * evu, 0, evu * sizeof(u32));
                        pt.min_event_lens.ptr[j] = 0;
                        std::memset(pt.min_desc_bk.ptr + ju * 32U * 16U, 0, 32U * 16U);
                        pt.min_legal_counts.ptr[j] = 0;
                        pt.min_cand_offsets.ptr[j] = 0;
                    }
                }
            }
        });
        return pt.fits;
    }

    // Wave-8.5C Method 1: Flat 1D uint32 zero-transpose H2D rollout partitioner.
    // Packs cohort `c` directly into reusable per-(b_maj, b_min) 128-u32-aligned 1D uint32 buffer
    // matching `flat_part_slices(b_maj, b_min)` with zero maj_tok_u16 copy and el=0, lc=1 on pad lanes.
    FlatPartBuffer& pack_rollout_step_flat_u32(
        int cohort,
        const u8* use_minor,
        int b_maj,
        int b_min
    ) {
        check_cohort(cohort);
        auto& bf = bufs_[cohort];
        auto& fb = bf.get_flat_part_buf(b_maj, b_min);

        int n_maj = 0;
        int n_min = 0;
        for (int g = 0; g < batch_; ++g) {
            if (use_minor[g] == 0U) {
                const int j = n_maj++;
                if (j < b_maj) {
                    fb.maj_gids.ptr[j] = g;
                }
            } else {
                const int j = n_min++;
                if (j < b_min) {
                    fb.min_gids.ptr[j] = g;
                }
            }
        }
        const bool overflow = (n_maj > b_maj) || (n_min > b_min);
        fb.last_n_maj = n_maj;
        fb.last_n_min = n_min;
        fb.last_n_alive = batch_;
        fb.last_overflow = overflow;
        if (overflow) {
            return fb;
        }
        pack_flat_part_payload(bf, fb, n_maj, n_min);
        return fb;
    }

    // 4-bucket flat 1D uint32 zero-transpose H2D rollout packer for [Bc, 4] mixed-opponent tables.
    // bucket_id_u8[g] in {0=hero, 1=o0, 2=o1, 3=o2, 255=skip/straggler}; padded gids are -1.
    FlatPart4Buffer& pack_rollout_step_flat_3opp_u32(
        int cohort,
        const u8* bucket_id_u8,
        int b_h,
        int b_o0,
        int b_o1,
        int b_o2
    ) {
        check_cohort(cohort);
        auto& bf = bufs_[cohort];
        auto& fb = bf.get_flat_part4_buf(b_h, b_o0, b_o1, b_o2);

        int n[4] = {0, 0, 0, 0};
        int n_alive = 0;
        for (int g = 0; g < batch_; ++g) {
            const u8 bid = bucket_id_u8[g];
            if (bid == 255U) {
                continue;
            }
            if (bid >= 4U) {
                throw std::invalid_argument(
                    "pack_rollout_step_flat_3opp_u32: bucket_id_u8 must be in {0, 1, 2, 3, 255}"
                );
            }
            ++n_alive;
            const int k = static_cast<int>(bid);
            const int j = n[k]++;
            if (j < fb.layout.b[k]) {
                fb.gids[k].ptr[j] = g;
            }
        }
        const bool overflow = (n[0] > b_h) || (n[1] > b_o0) || (n[2] > b_o1) || (n[3] > b_o2);
        for (int k = 0; k < 4; ++k) {
            fb.last_counts[k] = n[k];
            fb.counts.ptr[k] = static_cast<i32>(n[k]);
            const int fill_from = std::min(n[k], fb.layout.b[k]);
            for (int j = fill_from; j < fb.layout.b[k]; ++j) {
                fb.gids[k].ptr[j] = -1;
            }
        }
        fb.last_n_alive = n_alive;
        fb.last_overflow = overflow;
        if (overflow) {
            return fb;
        }
        pack_flat_part4_payload(bf, fb, n);
        return fb;
    }

    // Wave-52 Seam 1: Single-barrier fused 2-bucket flat packer + L1d-hot raw-K tick stager.
    // Packs fb.flat_u32 and simultaneously stages all batch_ games into raw_k_bufs_[stage.buf_slot]
    // in ONE WorkPool pass (eliminating Python _stage_worker + 8-12 np.copyto calls per tick).
    // Even on pack overflow, stages raw_k cleanly so staging stays 100% consistent.
    FlatPartBuffer& pack_and_stage_flat_u32(
        int cohort,
        const u8* use_minor,
        int b_maj,
        int b_min,
        const RawKStageSpec& stage = {},
        i32* comb_out = nullptr
    ) {
        check_cohort(cohort);
        if (use_minor == nullptr) {
            throw std::invalid_argument("pack_and_stage_flat_u32: use_minor must not be null");
        }
        auto& bf = bufs_[cohort];
        auto& fb = bf.get_flat_part_buf(b_maj, b_min);
        RawKFlatBuffer* rk = (stage.buf_slot >= 0) ? prepare_raw_k_slot(stage) : nullptr;
        const std::size_t tick_base_g = (rk != nullptr)
            ? static_cast<std::size_t>(stage.tick_in_k) * static_cast<std::size_t>(batch_)
            : 0U;

        int n_maj = 0;
        int n_min = 0;
        for (int g = 0; g < batch_; ++g) {
            if (use_minor[g] == 0U) {
                const int j = n_maj++;
                if (j < b_maj) {
                    fb.maj_gids.ptr[j] = g;
                }
            } else {
                const int j = n_min++;
                if (j < b_min) {
                    fb.min_gids.ptr[j] = g;
                }
            }
        }
        const bool overflow = (n_maj > b_maj) || (n_min > b_min);
        fb.last_n_maj = n_maj;
        fb.last_n_min = n_min;
        fb.last_n_alive = batch_;
        fb.last_overflow = overflow;
        if (overflow) {
            if (rk != nullptr) {
                stage_raw_tick_into(bf, *rk, tick_base_g, stage.skip_belief_targets);
            }
            return fb;
        }
        if (comb_out != nullptr) {
            for (int j = 0; j < n_maj; ++j) {
                comb_out[fb.maj_gids.ptr[j]] = static_cast<i32>(j);
            }
            for (int j = 0; j < n_min; ++j) {
                comb_out[fb.min_gids.ptr[j]] = static_cast<i32>(b_maj + j);
            }
        }
        if (rk != nullptr) {
            pack_flat_part_payload_impl<true>(
                bf,
                fb,
                n_maj,
                n_min,
                rk,
                tick_base_g,
                stage.skip_belief_targets
            );
        } else {
            pack_flat_part_payload_impl<false>(bf, fb, n_maj, n_min, nullptr, 0U, false);
        }
        return fb;
    }

    FlatPartSplitView pack_and_stage_flat_split(
        int cohort,
        const u8* use_minor,
        int b_maj,
        int b_min,
        const RawKStageSpec& stage = {},
        i32* comb_out = nullptr
    ) {
        FlatPartBuffer& fb =
            pack_and_stage_flat_u32(cohort, use_minor, b_maj, b_min, stage, comb_out);
        return make_flat_part_split_view(&fb);
    }

    // Wave-52 Seam 1 (4-bucket 3-opp): Single-barrier fused 4-bucket flat packer + raw-K stager.
    // Stages ALL batch_ games (including any bucket_id_u8[g]==255 stragglers) in the same pass.
    FlatPart4Buffer& pack_and_stage_flat_3opp_u32(
        int cohort,
        const u8* bucket_id_u8,
        int b_h,
        int b_o0,
        int b_o1,
        int b_o2,
        const RawKStageSpec& stage = {},
        i32* comb_out = nullptr
    ) {
        check_cohort(cohort);
        if (bucket_id_u8 == nullptr) {
            throw std::invalid_argument(
                "pack_and_stage_flat_3opp_u32: bucket_id_u8 must not be null"
            );
        }
        auto& bf = bufs_[cohort];
        auto& fb = bf.get_flat_part4_buf(b_h, b_o0, b_o1, b_o2);
        RawKFlatBuffer* rk = (stage.buf_slot >= 0) ? prepare_raw_k_slot(stage) : nullptr;
        const std::size_t tick_base_g = (rk != nullptr)
            ? static_cast<std::size_t>(stage.tick_in_k) * static_cast<std::size_t>(batch_)
            : 0U;

        int n[4] = {0, 0, 0, 0};
        int n_alive = 0;
        int n_skip = 0;
        i32* skip_gids = bf.work_gids.ptr;
        for (int g = 0; g < batch_; ++g) {
            const u8 bid = bucket_id_u8[g];
            if (bid == 255U) {
                skip_gids[n_skip++] = static_cast<i32>(g);
                continue;
            }
            if (bid >= 4U) {
                throw std::invalid_argument(
                    "pack_and_stage_flat_3opp_u32: bucket_id_u8 must be in {0, 1, 2, 3, 255}"
                );
            }
            ++n_alive;
            const int k = static_cast<int>(bid);
            const int j = n[k]++;
            if (j < fb.layout.b[k]) {
                fb.gids[k].ptr[j] = g;
            }
        }
        const bool overflow = (n[0] > b_h) || (n[1] > b_o0) || (n[2] > b_o1) || (n[3] > b_o2);
        for (int k = 0; k < 4; ++k) {
            fb.last_counts[k] = n[k];
            fb.counts.ptr[k] = static_cast<i32>(n[k]);
            const int fill_from = std::min(n[k], fb.layout.b[k]);
            for (int j = fill_from; j < fb.layout.b[k]; ++j) {
                fb.gids[k].ptr[j] = -1;
            }
        }
        fb.last_n_alive = n_alive;
        fb.last_overflow = overflow;
        if (overflow) {
            if (rk != nullptr) {
                stage_raw_tick_into(bf, *rk, tick_base_g, stage.skip_belief_targets);
            }
            return fb;
        }
        if (comb_out != nullptr) {
            std::fill_n(comb_out, static_cast<std::size_t>(batch_), static_cast<i32>(0));
            const int base_off[4] = {0, b_h, b_h + b_o0, b_h + b_o0 + b_o1};
            for (int k = 0; k < 4; ++k) {
                for (int j = 0; j < n[k]; ++j) {
                    comb_out[fb.gids[k].ptr[j]] = static_cast<i32>(base_off[k] + j);
                }
            }
        }
        if (rk != nullptr) {
            pack_flat_part4_payload_impl<
                true>(bf, fb, n, skip_gids, n_skip, rk, tick_base_g, stage.skip_belief_targets);
        } else {
            pack_flat_part4_payload_impl<false>(bf, fb, n, nullptr, 0, nullptr, 0U, false);
        }
        return fb;
    }

    FlatPart4SplitView pack_and_stage_flat_3opp_split(
        int cohort,
        const u8* bucket_id_u8,
        int b_h,
        int b_o0,
        int b_o1,
        int b_o2,
        const RawKStageSpec& stage = {},
        i32* comb_out = nullptr
    ) {
        FlatPart4Buffer& fb = pack_and_stage_flat_3opp_u32(
            cohort,
            bucket_id_u8,
            b_h,
            b_o0,
            b_o1,
            b_o2,
            stage,
            comb_out
        );
        return make_flat_part4_split_view(&fb);
    }

    // Wave-8.5C Method 2: Flat 1D uint32 zero-transpose H2D eval partitioner with dead-game skipping.
    // Skips games where `done_mask[g] != 0 || legal_counts[g] <= 0`. Returns immediately with
    // `overflow = true` (zero OOB writes) if `n_maj > b_maj || n_min > b_min`.
    FlatPartBuffer& pack_eval_step_flat_u32(
        int cohort,
        const u8* use_minor,
        const u8* done_mask,
        int b_maj,
        int b_min
    ) {
        check_cohort(cohort);
        auto& bf = bufs_[cohort];
        auto& fb = bf.get_flat_part_buf(b_maj, b_min);

        int n_maj = 0;
        int n_min = 0;
        int n_alive = 0;
        for (int g = 0; g < batch_; ++g) {
            if (done_mask[g] != 0U || bf.legal_counts.ptr[g] <= 0) {
                continue;
            }
            ++n_alive;
            if (use_minor[g] == 0U) {
                const int j = n_maj++;
                if (j < b_maj) {
                    fb.maj_gids.ptr[j] = g;
                }
            } else {
                const int j = n_min++;
                if (j < b_min) {
                    fb.min_gids.ptr[j] = g;
                }
            }
        }
        const bool overflow = (n_maj > b_maj) || (n_min > b_min);
        fb.last_n_maj = n_maj;
        fb.last_n_min = n_min;
        fb.last_n_alive = n_alive;
        fb.last_overflow = overflow;
        if (overflow) {
            return fb;
        }
        pack_flat_part_payload(bf, fb, n_maj, n_min);
        return fb;
    }

    // Convenience helper for single-policy flat 1D u32 H2D (e.g. fork actor steps [0..b_len))
    // using the exact `flat_part_slices(b_len, 0)` layout (no padding modification on active lanes).
    FlatPartBuffer& pack_slice_actor_flat_u32(int cohort, int b_len) {
        check_cohort(cohort);
        if (b_len < 0 || b_len > batch_) {
            throw std::invalid_argument(
                "pack_slice_actor_flat_u32: b_len out of [0, batch_per_cohort]"
            );
        }
        auto& bf = bufs_[cohort];
        auto& fb = bf.get_flat_part_buf(b_len, 0);
        for (int g = 0; g < b_len; ++g) {
            fb.maj_gids.ptr[g] = g;
        }
        fb.last_n_maj = b_len;
        fb.last_n_min = 0;
        fb.last_n_alive = b_len;
        fb.last_overflow = false;
        pack_flat_part_payload(bf, fb, b_len, 0);
        return fb;
    }

    // Fast L1-cached G1-TV Bernoulli capture selector (stratified or uniform_train=true).
    // Eliminates ~21-33 ms/gen Python/NumPy per-step allocation + cold tok_pub cache scans.
    std::vector<i32> select_tv_capture(
        int cohort,
        float c_tv,
        float p_calib,
        int crn_group,
        int total_lanes,
        u64 step_seed,
        const u8* hero_mask = nullptr,
        bool uniform_train = false
    ) const {
        check_cohort(cohort);
        const auto& bf = bufs_[cohort];
        std::vector<i32> selected;
        selected.reserve(16U);
        const int base = cohort * batch_;
        const int ho_mode = tv_heldout_mode(crn_group, total_lanes);
        for (int g = 0; g < batch_; ++g) {
            float lane_w = 1.0F;
            if (tv_lane_selected(
                    bf,
                    g,
                    base,
                    ho_mode,
                    c_tv,
                    p_calib,
                    step_seed,
                    hero_mask,
                    uniform_train,
                    &lane_w
                )) {
                selected.push_back(static_cast<i32>(g));
            }
        }
        return selected;
    }

    // Wave-52 Seam 2: Zero-allocation C++ TV capture (uniform_train or stratified) writing
    // selected indices, weights, and wire payloads directly into caller's preallocated buffers.
    int select_tv_capture_into(
        int cohort,
        const TvCaptureParams& params,
        const TvCaptureOutBufs& out
    ) const {
        check_cohort(cohort);
        if (out.capacity < 0) {
            throw std::invalid_argument("select_tv_capture_into: capacity must be non-negative");
        }
        const bool has_ext = wire_has_tok_ext(wire_version_);
        const bool has_cf = wire_has_cand_feat(wire_version_);
        const bool need_ch =
            (out.out_ch_desc != nullptr) || (out.out_ch_cand_feat != nullptr && has_cf);
        if (need_ch && out.ch_local == nullptr) {
            throw std::invalid_argument(
                "select_tv_capture_into: ch_local is required when out_ch_desc or out_ch_cand_feat "
                "is set"
            );
        }

        const auto& bf = bufs_[cohort];
        if ((out.out_tok_tile_u32 != nullptr || out.out_tok_meta_u16 != nullptr) &&
            !bf.packed_tok_pub) {
            throw std::invalid_argument(
                "select_tv_capture_into: out_tok_tile_u32/out_tok_meta_u16 require "
                "packed_tok_pub=true pool"
            );
        }
        const int base = cohort * batch_;
        const int ho_mode = tv_heldout_mode(params.crn_group, params.total_lanes);
        const std::size_t evu = static_cast<std::size_t>(max_events_);
        int n_sel = 0;
        for (int g = 0; g < batch_; ++g) {
            float lane_w = 1.0F;
            if (!tv_lane_selected(
                    bf,
                    g,
                    base,
                    ho_mode,
                    params.c_tv,
                    params.p_calib,
                    params.step_seed,
                    params.hero_mask,
                    params.uniform_train,
                    &lane_w
                )) {
                continue;
            }
            if (n_sel >= out.capacity) {
                throw std::length_error(
                    "select_tv_capture_into: output buffer capacity exceeded (use capacity >= "
                    "batch_per_cohort)"
                );
            }
            const std::size_t ku = static_cast<std::size_t>(n_sel);
            const std::size_t gu = static_cast<std::size_t>(g);
            int ch = 0;
            if (need_ch) {
                ch = static_cast<int>(out.ch_local[g]);
                if (ch < 0 || ch >= 32) {
                    throw std::out_of_range(
                        "select_tv_capture_into: ch_local[g] must be in [0, 32)"
                    );
                }
            }
            if (out.out_game_id != nullptr) {
                out.out_game_id[ku] = static_cast<i32>(g);
            }
            if (out.out_tok_pub != nullptr) {
                if (bf.packed_tok_pub) {
                    unpack_actor_tokens_v72_packed_ref(
                        bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words),
                        bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems),
                        out.out_tok_pub + ku * static_cast<std::size_t>(kTpuTokenFloatsV72),
                        false
                    );
                } else {
                    std::memcpy(
                        out.out_tok_pub + ku * static_cast<std::size_t>(kTpuTokenFloatsV72),
                        bf.tok_pub.ptr + gu * static_cast<std::size_t>(kTpuTokenFloatsV72),
                        static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                    );
                }
            }
            if (out.out_tok_tile_u32 != nullptr) {
                copy_packed_row_256b<static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)>(
                    out.out_tok_tile_u32 + ku * static_cast<std::size_t>(kTokTileU32Words),
                    bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words)
                );
            }
            if (out.out_tok_meta_u16 != nullptr) {
                copy_packed_row_256b<static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)>(
                    out.out_tok_meta_u16 + ku * static_cast<std::size_t>(kTokMetaU16Elems),
                    bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems)
                );
            }
            if (out.out_priv_extra != nullptr) {
                std::memcpy(
                    out.out_priv_extra +
                        ku * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                    bf.priv_extra.ptr +
                        gu * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                    static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
                );
            }
            if (out.out_events != nullptr) {
                std::memcpy(
                    out.out_events + ku * evu,
                    bf.events_u32.ptr + gu * evu,
                    evu * sizeof(u32)
                );
            }
            if (out.out_event_lens != nullptr) {
                out.out_event_lens[ku] = bf.event_lens.ptr[gu];
            }
            if (out.out_ch_desc != nullptr) {
                std::memcpy(
                    out.out_ch_desc + ku * 16U,
                    bf.desc_bk.ptr + (gu * 32U + static_cast<std::size_t>(ch)) * 16U,
                    16U
                );
            }
            if (out.out_seat_i8 != nullptr) {
                out.out_seat_i8[ku] = static_cast<i8>(bf.actor_seat.ptr[gu]);
            }
            if (out.out_seat_i32 != nullptr) {
                out.out_seat_i32[ku] = bf.actor_seat.ptr[gu];
            }
            if (out.out_weight != nullptr) {
                out.out_weight[ku] = lane_w;
            }
            if (out.out_tok_ext != nullptr) {
                if (has_ext && bf.tok_ext.ptr != nullptr) {
                    std::memcpy(
                        out.out_tok_ext + ku * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    );
                } else {
                    std::memset(
                        out.out_tok_ext + ku * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        0,
                        static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    );
                }
            }
            if (out.out_ch_cand_feat != nullptr) {
                const std::size_t cf_cols = static_cast<std::size_t>(kTpuCandFeatColsV73);
                if (has_cf && bf.cand_feat.ptr != nullptr) {
                    std::memcpy(
                        out.out_ch_cand_feat + ku * cf_cols,
                        bf.cand_feat.ptr + (gu * 32U + static_cast<std::size_t>(ch)) * cf_cols,
                        cf_cols * sizeof(u16)
                    );
                } else {
                    std::memset(out.out_ch_cand_feat + ku * cf_cols, 0, cf_cols * sizeof(u16));
                }
            }
            ++n_sel;
        }
        return n_sel;
    }

    static int tv_heldout_mode(int crn_group, int total_lanes) noexcept {
        return (crn_group == 4) ? ((total_lanes >= 32) ? 1 : ((total_lanes >= 8) ? 2 : 0))
                                : ((total_lanes >= 8) ? 3 : ((total_lanes >= 2) ? 4 : 0));
    }

    static bool tv_lane_selected(
        const CohortBuffers& bf,
        int g,
        int base,
        int ho_mode,
        float c_tv,
        float p_calib,
        u64 step_seed,
        const u8* hero_mask,
        bool uniform_train,
        float* out_weight
    ) noexcept {
        if (bf.legal_counts.ptr[g] < 2) {
            return false;
        }
        if (hero_mask != nullptr && hero_mask[g] == 0U) {
            return false;
        }
        const int gl = base + g;
        bool is_ho = false;
        if (ho_mode == 1) {
            is_ho = (((gl >> 2) & 7) == 0);
        } else if (ho_mode == 2) {
            is_ho = ((gl >> 2) == 0);
        } else if (ho_mode == 3) {
            is_ho = ((gl & 7) == 0);
        } else if (ho_mode == 4) {
            is_ho = (gl == 0);
        }
        const float w_t = uniform_train ? 1.0F : bf.tv_weight_f32.ptr[g];
        const float p_t = is_ho ? p_calib : std::min(1.0F, c_tv * w_t);
        if (p_t <= 0.0F) {
            return false;
        }
        u64 z = step_seed + (static_cast<u64>(g) + 1ULL) * 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31U);
        const float u = static_cast<float>(z >> 40U) * (1.0F / 16777216.0F);
        if (u < p_t) {
            if (out_weight != nullptr) {
                *out_weight = w_t;
            }
            return true;
        }
        return false;
    }

    int select_tv_uniform_into(
        int cohort,
        TvCaptureParams params,
        const TvCaptureOutBufs& out
    ) const {
        params.uniform_train = true;
        return select_tv_capture_into(cohort, params, out);
    }

    // Wave-8.5C Method 3: C++ double-buffered raw-K rollout staging into 1D uint32 flat slabs.
    void init_raw_k_staging(int k_steps, int num_slots = 4) {
        if (k_steps <= 0 || num_slots <= 0 || num_slots > 64) {
            throw std::invalid_argument("init_raw_k_staging: invalid k_steps or num_slots");
        }
        raw_k_default_k_ = k_steps;
        if (static_cast<int>(raw_k_bufs_.size()) < num_slots) {
            raw_k_bufs_.resize(static_cast<std::size_t>(num_slots));
        }
        for (int s = 0; s < num_slots; ++s) {
            if (!raw_k_bufs_[static_cast<std::size_t>(s)]) {
                raw_k_bufs_[static_cast<std::size_t>(s)] = std::make_unique<RawKFlatBuffer>();
            }
            raw_k_bufs_[static_cast<std::size_t>(s)]
                ->ensure(k_steps, batch_, wire_version_, packed_tok_pub_);
        }
    }

    void stage_raw_tick(
        int cohort,
        int buf_slot,
        int tick_in_k,
        int k_steps = 0,
        bool skip_belief_targets = false
    ) {
        check_cohort(cohort);
        RawKFlatBuffer* rk =
            prepare_raw_k_slot(RawKStageSpec{buf_slot, tick_in_k, k_steps, skip_belief_targets});
        const std::size_t tick_base_g =
            static_cast<std::size_t>(tick_in_k) * static_cast<std::size_t>(batch_);
        stage_raw_tick_into(bufs_[cohort], *rk, tick_base_g, skip_belief_targets);
    }

    RawKFlatBuffer& raw_k_buffer(int buf_slot) {
        if (buf_slot < 0 || buf_slot >= static_cast<int>(raw_k_bufs_.size()) ||
            !raw_k_bufs_[static_cast<std::size_t>(buf_slot)] ||
            raw_k_bufs_[static_cast<std::size_t>(buf_slot)]->flat_u32.ptr == nullptr) {
            throw std::out_of_range(
                "get_raw_k_flat_u32: buf_slot not initialized (call stage_raw_tick first)"
            );
        }
        return *raw_k_bufs_[static_cast<std::size_t>(buf_slot)];
    }

    CohortBuffers& buffers(int cohort) {
        check_cohort(cohort);
        return bufs_[cohort];
    }

    const CohortBuffers& buffers(int cohort) const {
        check_cohort(cohort);
        return bufs_[cohort];
    }

    const State& state(int cohort, int g) const {
        check_cohort(cohort);
        if (g < 0 || g >= batch_) {
            throw std::out_of_range("Invalid game index");
        }
        return states_[cohort][g];
    }

    const Tables& tables() const noexcept {
        return tables_;
    }

    const RuleConfig& rules() const noexcept {
        return rules_;
    }

    const V72EncodeMeta& meta() const noexcept {
        return meta_;
    }

    int batch_per_cohort() const noexcept {
        return batch_;
    }

    int num_cohorts() const noexcept {
        return num_cohorts_;
    }

    int num_threads() const noexcept {
        return pool_.num_threads();
    }

    void set_rollout_spin_us(int us) noexcept {
        pool_.set_rollout_spin_us(us);
    }

    [[nodiscard]] int rollout_spin_us() const noexcept {
        return pool_.rollout_spin_us();
    }

    bool privq_factorization_a() const noexcept {
        return meta_.privq_factorization_a;
    }

    int crn_group() const noexcept {
        return crn_group_;
    }

    bool fork_per_seat_draw_queues() const noexcept {
        return fork_per_seat_draw_queues_;
    }

    bool enable_aivat_vr2() const noexcept {
        return enable_aivat_vr2_;
    }

    void set_imag_deal_anti(bool on) noexcept {
        imag_deal_anti_ = on;
    }

    bool imag_deal_anti() const noexcept {
        return imag_deal_anti_;
    }

    void set_aivat_v28(bool on, const std::string& vgrp_path = "") {
        if (!on) {
            aivat_v28_ = false;
            aivat_use_vgrp_ = false;
            aivat_v28_cfg_.vgrp = nullptr;
            ++aivat_v28_cfg_.vgrp_gen;
            for (int c = 0; c < num_cohorts_; ++c) {
                bufs_[c].release_aivat_v28();
            }
            return;
        }
        if (!vgrp_path.empty()) {
            hydra3::vgrp::H3Grp2Mlp tmp;
            tmp.load_file(vgrp_path);
            vgrp_mlp_ = std::move(tmp);
            aivat_use_vgrp_ = true;
            aivat_v28_cfg_.vgrp = &vgrp_mlp_;
        } else {
            vgrp_mlp_.reset();
            aivat_use_vgrp_ = false;
            aivat_v28_cfg_.vgrp = nullptr;
        }
        aivat_v28_cfg_.vgrp_rules = vr2_detail::vgrp_rules_from_rule_config(rules_, 7);
        aivat_v28_cfg_.use_red_fives = rules_.use_red_fives;
        ++aivat_v28_cfg_.vgrp_gen;

        const bool first_alloc = !aivat_v28_;
        aivat_v28_ = true;
        if (aivat_states_.empty()) {
            aivat_states_.resize(static_cast<std::size_t>(num_cohorts_));
            aivat_util_cache_.resize(static_cast<std::size_t>(num_cohorts_));
            for (int c = 0; c < num_cohorts_; ++c) {
                aivat_states_[c].resize(static_cast<std::size_t>(batch_) * 4U);
                aivat_util_cache_[c].assign(
                    static_cast<std::size_t>(batch_),
                    vr2_detail::AivatScoreUtilCache{}
                );
            }
        }
        if (first_alloc && !enable_aivat_vr2_) {
            for (int c = 0; c < num_cohorts_; ++c) {
                for (int g = 0; g < batch_; ++g) {
                    AivatLaneState* av4 = aivat_states_[c].data() +
                        static_cast<std::size_t>(g) * static_cast<std::size_t>(kPlayers);
                    vr2_detail::sync_aivat_lane_state(states_[c][g], deals_[c][g], av4);
                }
            }
        }
        if (first_alloc) {
            for (int c = 0; c < num_cohorts_; ++c) {
                bufs_[c].allocate_aivat_v28();
            }
        }
    }

    void set_aivat_u4(const float u4_4[4]) {
        if (u4_4 == nullptr) {
            throw std::invalid_argument("set_aivat_u4: u4_4 must not be null");
        }
        for (int r = 0; r < 4; ++r) {
            if (!std::isfinite(u4_4[r])) {
                throw std::invalid_argument("set_aivat_u4: non-finite payoff");
            }
        }
        aivat_v28_cfg_.set_uniform_u4(u4_4);
    }

    void set_aivat_u4_per_seat(const float u4_4x4[4][4]) {
        if (u4_4x4 == nullptr) {
            throw std::invalid_argument("set_aivat_u4_per_seat: u4_4x4 must not be null");
        }
        for (int s = 0; s < 4; ++s) {
            for (int r = 0; r < 4; ++r) {
                if (!std::isfinite(u4_4x4[s][r])) {
                    throw std::invalid_argument("set_aivat_u4_per_seat: non-finite payoff");
                }
            }
        }
        aivat_v28_cfg_.set_per_seat_u4(u4_4x4);
    }

    bool aivat_v28() const noexcept {
        return aivat_v28_;
    }

    bool aivat_use_vgrp() const noexcept {
        return aivat_use_vgrp_;
    }

    void set_emit_draw_cv37(bool on) {
        if (!on) {
            emit_draw_cv37_ = false;
            for (int c = 0; c < num_cohorts_; ++c) {
                bufs_[c].release_draw_cv37();
            }
            return;
        }
        if (!meta_.privq_factorization_a) {
            throw std::logic_error(
                "DrawCV-37 requires privq_factorization_a=true to prevent live/dead wall "
                "filtration bias"
            );
        }
        if (!emit_draw_cv37_) {
            for (int c = 0; c < num_cohorts_; ++c) {
                bufs_[c].allocate_draw_cv37();
            }
        }
        emit_draw_cv37_ = true;
    }

    bool emit_draw_cv37() const noexcept {
        return emit_draw_cv37_;
    }

    int wire_version() const noexcept {
        return wire_version_;
    }

    int max_events() const noexcept {
        return max_events_;
    }

    bool packed_tok_pub() const noexcept {
        return packed_tok_pub_;
    }

private:
    static void zero_draw_cv37_lane(CohortBuffers& bf, int g) noexcept {
        if (bf.draw_u37_u8.ptr != nullptr) {
            std::memset(
                bf.draw_u37_u8.ptr +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(kTileTypesWithRed),
                0,
                static_cast<std::size_t>(kTileTypesWithRed)
            );
            bf.draw_obs_tile37.ptr[g] = static_cast<i8>(-1);
            bf.draw_is_new.ptr[g] = 0U;
            bf.draw_seat.ptr[g] = 0U;
            bf.draw_is_rinshan.ptr[g] = 0U;
        }
    }

    static void zero_aivat_lane_outputs(CohortBuffers& bf, int g) noexcept {
        const std::size_t off =
            static_cast<std::size_t>(g) * 4U * static_cast<std::size_t>(kAivatChannels);
        const std::size_t bytes = 4U * static_cast<std::size_t>(kAivatChannels) * sizeof(float);
        if (bf.aivat_step_delta.ptr != nullptr) {
            std::memset(bf.aivat_step_delta.ptr + off, 0, bytes);
        }
        if (bf.aivat_kyoku_ch20.ptr != nullptr) {
            std::memset(bf.aivat_kyoku_ch20.ptr + off, 0, bytes);
        }
        if (bf.aivat_delta28.ptr != nullptr) {
            const std::size_t off28 =
                static_cast<std::size_t>(g) * 4U * static_cast<std::size_t>(kAivat28Channels);
            const std::size_t bytes28 =
                4U * static_cast<std::size_t>(kAivat28Channels) * sizeof(float);
            std::memset(bf.aivat_delta28.ptr + off28, 0, bytes28);
            std::memset(bf.aivat_kyoku_ch28.ptr + off28, 0, bytes28);
        }
    }

    void reset_aivat_lane(int cohort, int g) noexcept {
        if (!aivat_states_.empty()) {
            AivatLaneState* av4 = aivat_states_[cohort].data() +
                static_cast<std::size_t>(g) * static_cast<std::size_t>(kPlayers);
            vr2_detail::sync_aivat_lane_state(states_[cohort][g], deals_[cohort][g], av4);
        }
        if (enable_aivat_vr2_ && !aivat_kyoku_accum_.empty()) {
            const std::size_t off =
                static_cast<std::size_t>(g) * 4U * static_cast<std::size_t>(kAivatChannels);
            std::memset(
                aivat_kyoku_accum_[cohort].data() + off,
                0,
                4U * static_cast<std::size_t>(kAivatChannels) * sizeof(float)
            );
        }
        if (aivat_v28_ && bufs_[cohort].aivat_kyoku_accum28.ptr != nullptr) {
            const std::size_t off28 =
                static_cast<std::size_t>(g) * 4U * static_cast<std::size_t>(kAivat28Channels);
            std::memset(
                bufs_[cohort].aivat_kyoku_accum28.ptr + off28,
                0,
                4U * static_cast<std::size_t>(kAivat28Channels) * sizeof(float)
            );
        }
        zero_aivat_lane_outputs(bufs_[cohort], g);
    }

    void encode_imag_row(
        const State& s,
        ImagDealBatch& out,
        int row,
        i32 cohort_id,
        i32 tick_id,
        i32 game_id,
        i32 seat_id,
        i32 draw_idx_val
    ) const noexcept {
        const std::size_t ru = static_cast<std::size_t>(row);
        out.cohort_ids.ptr[ru] = cohort_id;
        out.tick_ids.ptr[ru] = tick_id;
        out.game_ids.ptr[ru] = game_id;
        out.seat_ids.ptr[ru] = seat_id;
        out.draw_idx.ptr[ru] = draw_idx_val;

        ShantenOutV71 sh{};
        V72SharedForV73 v73_shared{};
        V72SharedForV73* v73_shared_ptr =
            (out.wire_version == kWireVersionV73) ? &v73_shared : nullptr;
        u16* v8_ext_dst = (out.wire_version == kTpuWireVersionV8 && out.tok_ext_u16.ptr != nullptr)
            ? (out.tok_ext_u16.ptr + ru * static_cast<std::size_t>(kTpuTokExtFloatsV8))
            : nullptr;
        u16* pub_dst = out.tok_pub_u16.ptr + ru * static_cast<std::size_t>(kTpuTokenFloatsV72);
        encode_actor_tokens_v72_fast(
            tables_,
            s,
            rules_,
            meta_,
            false,
            pub_dst,
            &sh,
            v73_shared_ptr,
            v8_ext_dst
        );
        u16* pad_dst = out.tok_pub_pad128_u16.ptr + ru * 39U * 128U;
        if (pad_dst != pub_dst) {
            std::memcpy(
                pad_dst,
                pub_dst,
                static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
            );
        }
        encode_priv_extra_v72(
            tables_,
            s,
            out.priv_extra_u16.ptr +
                ru * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
            nullptr,
            nullptr,
            nullptr,
            &rules_,
            meta_.privq_factorization_a
        );
        const std::size_t evu = static_cast<std::size_t>(out.max_events);
        u32* ev_dst = out.events_u32.ptr + ru * evu;
        int ev_len = 0;
        if (out.wire_version == kWireVersionV73) {
            PublicEventV72 ev_tmp[kMaxEventsV73];
            ev_len = encode_public_events_v73(s, ev_tmp);
            for (int i = 0; i < ev_len; ++i) {
                u32 bits = 0U;
                std::memcpy(&bits, &ev_tmp[i], sizeof(u32));
                ev_dst[i] = bits;
            }
            for (int i = ev_len; i < kMaxEventsV73; ++i) {
                ev_dst[i] = 0U;
            }
            if (out.tok_ext_u16.ptr != nullptr) {
                encode_v73_ext_and_cand_feat(
                    tables_,
                    s,
                    rules_,
                    meta_,
                    sh,
                    nullptr,
                    0,
                    ev_len,
                    false,
                    out.tok_ext_u16.ptr + ru * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                    nullptr,
                    v73_shared_ptr
                );
            }
        } else {
            PublicEventV72 ev_tmp[kMaxEventsV72];
            ev_len = encode_public_events_v72(s, ev_tmp);
            for (int i = 0; i < ev_len; ++i) {
                u32 bits = 0U;
                std::memcpy(&bits, &ev_tmp[i], sizeof(u32));
                ev_dst[i] = bits;
            }
            for (int i = ev_len; i < kMaxEventsV72; ++i) {
                ev_dst[i] = 0U;
            }
        }
        out.event_lens.ptr[ru] = ev_len;
    }

    void reset_lane_crn(
        int cohort,
        int g,
        State& s,
        u64& sd_g,
        u32& dl_g,
        u64& gg_g
    ) const noexcept {
        gg_g += 1ULL;
        dl_g = 0U;
        if (crn_group_ == 4) {
            const int q = g / 4;
            sd_g = derive_game_seed(base_seed_, rank_, cohort, q, gg_g);
            WallRng rng = dealer_rng_init(sd_g);
            const int dealer0 = static_cast<int>(rng_below(rng, kPlayers));
            WallSlot slot;
            const u32 wall_key = ecfg_.crn_round_wall_key ? crn_wall_key(0, 0) : dl_g;
            prepare_next_wall(tables_, ecfg_.rules, sd_g, wall_key, slot);
            ++dl_g;
            reset_with_dealer<false>(tables_, s, dealer0, slot.round, ecfg_);
        } else {
            sd_g = derive_game_seed(base_seed_, rank_, cohort, g, gg_g);
            reset_with_seed(tables_, s, sd_g, dl_g, ecfg_);
        }
    }

    static void validate_kyoku_specs(const KyokuSpecArrays& specs) {
        if (specs.round_idx == nullptr || specs.honba == nullptr ||
            specs.riichi_sticks == nullptr || specs.scores_4 == nullptr ||
            specs.init_dealer == nullptr || specs.seeds == nullptr) {
            throw std::invalid_argument("reset_cohort_from_kyoku_specs: null spec pointer");
        }
    }

    void reset_single_lane_from_kyoku_spec(
        int cohort,
        int g,
        int spec_idx,
        const KyokuSpecArrays& specs,
        bool encode_priv
    ) noexcept {
        auto& st = states_[cohort];
        auto& sd = seeds_[cohort];
        auto& dl = deals_[cohort];
        auto& gg = game_gen_[cohort];
        auto& bf = bufs_[cohort];

        const int max_rk = static_cast<int>(ecfg_.round_limit) +
            (ecfg_.rules.enable_west_round ? kSuddenDeathRounds : 0);
        const int rk = clamp_int(specs.round_idx[spec_idx], 0, max_rk);
        const int hb = std::max(0, specs.honba[spec_idx]);
        const int ky = clamp_int(specs.riichi_sticks[spec_idx], 0, 127);
        const int init_d = specs.init_dealer[spec_idx] & 3;
        const int cur_d = (init_d + rk) & 3;

        gg[g] += 1ULL;
        sd[g] = specs.seeds[spec_idx];
        dl[g] = 0U;
        WallSlot slot;
        const u32 wall_key = ecfg_.crn_round_wall_key ? crn_wall_key(rk, hb) : dl[g];
        prepare_next_wall(tables_, ecfg_.rules, sd[g], wall_key, slot);
        ++dl[g];

        State& s = st[g];
        reset_state(s);
        s.current_player = static_cast<i8>(cur_d);
        s.round.dealer = static_cast<i8>(cur_d);
        s.round.round = static_cast<i8>(rk);
        s.round.round_limit = ecfg_.round_limit;
        s.round.honba = hb;
        s.round.kyotaku = static_cast<i8>(ky);
        s.round.per_seat_queues = ecfg_.per_seat_draw_queues ? 1U : 0U;
        calc_wind(init_d, s.round.init_wind);
        calc_wind(cur_d, s.round.seat_wind);
        const i32* sc_src = specs.scores_4 + static_cast<std::size_t>(spec_idx) * 4U;
        for (int p = 0; p < kPlayers; ++p) {
            const i32 raw = sc_src[p];
            s.round.score[p] =
                specs.scores_in_pts ? ((raw >= 0) ? ((raw + 50) / 100) : ((raw - 50) / 100)) : raw;
        }
        init_round_from_prepared<false>(tables_, s, slot.round, ecfg_.rules);

        bf.prev_actor_seat.ptr[g] = static_cast<i32>(s.current_player);
        bf.term_done.ptr[g] = 0U;
        bf.kyoku_done.ptr[g] = 0U;
        bf.kyoku_open_mask.ptr[g] = 0U;
        bf.is_terminated.ptr[g] = 0U;
        bf.dead_cleared.ptr[g] = 0U;
        bf.fork_frozen.ptr[g] = 0U;
        bf.step_call_opp.ptr[g] = 0U;
        bf.step_call_chosen.ptr[g] = 0U;
        bf.step_riichi_opp.ptr[g] = 0U;
        bf.step_riichi_ch.ptr[g] = 0U;
        bf.step_win_legal.ptr[g] = 0U;
        bf.step_win_chosen.ptr[g] = 0U;
        bf.step_ron.ptr[g] = 0U;
        bf.step_tsumo.ptr[g] = 0U;
        for (int p = 0; p < 4; ++p) {
            bf.kyoku_dama_win_mask.ptr[g * 4 + p] = 0U;
            bf.kyoku_open_win_mask.ptr[g * 4 + p] = 0U;
            bf.term_rank4.ptr[g * 4 + p] = 0;
            bf.rewards4.ptr[g * 4 + p] = 0.0F;
            bf.ds4_pts.ptr[g * 4 + p] = 0.0F;
        }
        if (enable_aivat_vr2_ || aivat_v28_) {
            reset_aivat_lane(cohort, g);
        }
        if (emit_draw_cv37_) {
            zero_draw_cv37_lane(bf, g);
        }
        encode_game_into_scratch(cohort, g, encode_priv);
    }

    [[nodiscard]] int mem_copy_chunk(int total_work) const noexcept {
        return std::clamp(total_work / std::max(1, pool_.num_threads() * 4), 4, 32);
    }

    static FlatPartSplitView make_flat_part_split_view(FlatPartBuffer* fb) noexcept {
        if (fb == nullptr) {
            return FlatPartSplitView{};
        }
        const std::size_t s_tail = fb->layout.split_tail_u32();
        const std::size_t total = fb->layout.total_words;
        u32* flat = fb->flat_u32.ptr;
        return FlatPartSplitView{
            (flat != nullptr && s_tail > 0U) ? reinterpret_cast<u16*>(flat) : nullptr,
            s_tail * 2U,
            (flat != nullptr && total > s_tail) ? (flat + s_tail) : nullptr,
            total - s_tail,
            fb
        };
    }

    static FlatPart4SplitView make_flat_part4_split_view(FlatPart4Buffer* fb) noexcept {
        if (fb == nullptr) {
            return FlatPart4SplitView{};
        }
        const std::size_t s_tail = fb->layout.split_tail_u32();
        const std::size_t total = fb->layout.total_words;
        u32* flat = fb->flat_u32.ptr;
        return FlatPart4SplitView{
            (flat != nullptr && s_tail > 0U) ? reinterpret_cast<u16*>(flat) : nullptr,
            s_tail * 2U,
            (flat != nullptr && total > s_tail) ? (flat + s_tail) : nullptr,
            total - s_tail,
            fb
        };
    }

    RawKFlatBuffer* prepare_raw_k_slot(const RawKStageSpec& stage) {
        if (stage.buf_slot < 0 || stage.buf_slot >= 64) {
            throw std::out_of_range("stage_raw_tick: buf_slot out of [0, 64)");
        }
        const int k = (stage.k_steps > 0) ? stage.k_steps : raw_k_default_k_;
        if (k <= 0) {
            throw std::invalid_argument("stage_raw_tick: k_steps must be positive");
        }
        if (stage.tick_in_k < 0 || stage.tick_in_k >= k) {
            throw std::out_of_range("stage_raw_tick: tick_in_k out of [0, k_steps)");
        }
        if (static_cast<int>(raw_k_bufs_.size()) <= stage.buf_slot) {
            raw_k_bufs_.resize(static_cast<std::size_t>(stage.buf_slot + 1));
        }
        auto& slot_ptr = raw_k_bufs_[static_cast<std::size_t>(stage.buf_slot)];
        if (!slot_ptr) {
            slot_ptr = std::make_unique<RawKFlatBuffer>();
        }
        slot_ptr->ensure(k, batch_, wire_version_, packed_tok_pub_);
        return slot_ptr.get();
    }

    static void stage_single_game_into_raw_k(
        const CohortBuffers& bf,
        u32* base,
        const FlatRawKLayout& RL,
        std::size_t dst_g,
        std::size_t gu,
        bool skip_belief_targets
    ) noexcept {
        const std::size_t evu = static_cast<std::size_t>(RL.max_events);
        const bool has_ext = wire_has_tok_ext(RL.wire_version);
        const bool has_cf = wire_has_cand_feat(RL.wire_version);
        if (RL.packed_tok_pub) {
            std::memcpy(
                base + RL.tok_meta_u16.start + dst_g * static_cast<std::size_t>(kTokMetaU32Words),
                bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems),
                static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
            );
            std::memcpy(
                base + RL.tok_tile_u32.start + dst_g * static_cast<std::size_t>(kTokTileU32Words),
                bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words),
                static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
            );
        } else {
            std::memcpy(
                base + RL.tok_pub_pad128_u16.start + dst_g * 39U * 64U,
                bf.tok_pub_pad128.ptr + gu * 39U * 128U,
                39U * 128U * sizeof(u16)
            );
        }
        std::memcpy(
            base + RL.priv_extra_u16.start +
                dst_g * 39U * static_cast<std::size_t>(kTpuPrivExtraColsV72 / 2),
            bf.priv_extra.ptr +
                gu * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
            static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
        );
        if (has_ext) {
            std::memcpy(
                base + RL.tok_ext_u16.start +
                    dst_g * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
            );
        }
        if (has_cf) {
            std::memcpy(
                base + RL.cand_feat_u16.start +
                    dst_g * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                bf.cand_feat.ptr + gu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
            );
        }
        std::memcpy(
            base + RL.events_u32.start + dst_g * evu,
            bf.events_u32.ptr + gu * evu,
            evu * sizeof(u32)
        );
        base[RL.event_lens.start + dst_g] = static_cast<u32>(bf.event_lens.ptr[gu]);
        std::memcpy(
            base + RL.desc_bk.start + dst_g * 32U * 4U,
            bf.desc_bk.ptr + gu * 32U * 16U,
            32U * 16U
        );
        base[RL.legal_counts.start + dst_g] = static_cast<u32>(bf.legal_counts.ptr[gu]);
        if (!skip_belief_targets) {
            std::memcpy(
                base + RL.b1_cd1_u8.start + dst_g * 37U,
                bf.b1_cd1_u8.ptr + gu * 4U * 37U,
                4U * 37U
            );
            std::memcpy(
                base + RL.b2_wait_u32.start + dst_g * 6U,
                bf.b2_wait_u64.ptr + gu * 3U,
                3U * sizeof(u64)
            );
            std::memcpy(
                base + RL.b2_danger_u32.start + dst_g * 6U,
                bf.b2_danger_u64.ptr + gu * 3U,
                3U * sizeof(u64)
            );
            base[RL.actor_seat.start + dst_g] = static_cast<u32>(bf.actor_seat.ptr[gu]);
        } else {
            base[RL.lean_actor_seat_start() + dst_g] = static_cast<u32>(bf.actor_seat.ptr[gu]);
        }
    }

    static void pack_single_game_into_flat_maj(
        const CohortBuffers& bf,
        FlatPartBuffer& fb,
        std::size_t ju,
        std::size_t gu
    ) noexcept {
        const auto& L = fb.layout;
        u32* flat = fb.flat_u32.ptr;
        const std::size_t evu = static_cast<std::size_t>(L.max_events);
        const bool has_ext = wire_has_tok_ext(L.wire_version);
        const bool has_cf = wire_has_cand_feat(L.wire_version);
        if (L.packed_tok_pub) {
            std::memcpy(
                flat + L.maj_tok_meta_u16.start + ju * static_cast<std::size_t>(kTokMetaU32Words),
                bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems),
                static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
            );
            std::memcpy(
                flat + L.maj_tok_tile_u32.start + ju * static_cast<std::size_t>(kTokTileU32Words),
                bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words),
                static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
            );
        } else {
            std::memcpy(
                flat + L.maj_tok_u16.start + ju * 39U * 64U,
                bf.tok_pub_pad128.ptr + gu * 39U * 128U,
                39U * 128U * sizeof(u16)
            );
        }
        if (has_ext) {
            std::memcpy(
                flat + L.maj_tok_ext_u16.start +
                    ju * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
            );
        }
        if (has_cf) {
            std::memcpy(
                flat + L.maj_cand_feat_u16.start +
                    ju * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                bf.cand_feat.ptr + gu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
            );
        }
        std::memcpy(
            flat + L.maj_ev_u32.start + ju * evu,
            bf.events_u32.ptr + gu * evu,
            evu * sizeof(u32)
        );
        std::memcpy(
            flat + L.maj_desc_bk_i8.start + ju * 32U * 4U,
            bf.desc_bk.ptr + gu * 32U * 16U,
            32U * 16U
        );
        u32* meta = flat + L.meta_i32.start;
        meta[ju] = static_cast<u32>(bf.event_lens.ptr[gu]);
        meta[static_cast<std::size_t>(L.b_maj) + ju] = static_cast<u32>(bf.legal_counts.ptr[gu]);
    }

    void finalize_direct_maj_flat_part(FlatPartBuffer& fb) noexcept {
        const auto& L = fb.layout;
        const int b_maj = L.b_maj;
        const std::size_t evu = static_cast<std::size_t>(L.max_events);
        const bool has_ext = wire_has_tok_ext(L.wire_version);
        const bool has_cf = wire_has_cand_feat(L.wire_version);
        for (int g = 0; g < batch_; ++g) {
            fb.maj_gids.ptr[g] = g;
        }
        for (int j = batch_; j < b_maj; ++j) {
            fb.maj_gids.ptr[j] = batch_;
        }
        u32* flat = fb.flat_u32.ptr;
        if (flat != nullptr) {
            const int work_maj = std::max(batch_, fb.dirty_maj);
            for (int j = batch_; j < work_maj; ++j) {
                const std::size_t ju = static_cast<std::size_t>(j);
                if (L.packed_tok_pub) {
                    std::memset(
                        flat + L.maj_tok_meta_u16.start +
                            ju * static_cast<std::size_t>(kTokMetaU32Words),
                        0,
                        static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                    );
                    std::memset(
                        flat + L.maj_tok_tile_u32.start +
                            ju * static_cast<std::size_t>(kTokTileU32Words),
                        0,
                        static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                    );
                } else {
                    std::memset(
                        flat + L.maj_tok_u16.start + ju * 39U * 64U,
                        0,
                        39U * 128U * sizeof(u16)
                    );
                }
                if (has_ext) {
                    std::memset(
                        flat + L.maj_tok_ext_u16.start +
                            ju * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                        0,
                        static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    );
                }
                if (has_cf) {
                    std::memset(
                        flat + L.maj_cand_feat_u16.start +
                            ju * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                        0,
                        static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                    );
                }
                std::memset(flat + L.maj_ev_u32.start + ju * evu, 0, evu * sizeof(u32));
                std::memset(flat + L.maj_desc_bk_i8.start + ju * 32U * 4U, 0, 32U * 16U);
            }
            u32* meta = flat + L.meta_i32.start;
            u32* maj_el = meta;
            u32* maj_lc = meta + static_cast<std::size_t>(b_maj);
            for (int j = batch_; j < b_maj; ++j) {
                const std::size_t ju = static_cast<std::size_t>(j);
                maj_el[ju] = 0U;
                maj_lc[ju] = 1U;
            }
        }
        fb.dirty_maj = batch_;
        fb.dirty_min = 0;
        fb.last_n_maj = batch_;
        fb.last_n_min = 0;
        fb.last_n_alive = batch_;
        fb.last_overflow = false;
    }

    void stage_raw_tick_into(
        const CohortBuffers& bf,
        RawKFlatBuffer& rk,
        std::size_t tick_base_g,
        bool skip_belief_targets
    ) {
        const auto& L = rk.layout;
        u32* base = rk.flat_u32.ptr;
        const std::size_t evu = static_cast<std::size_t>(max_events_);
        const bool has_ext = wire_has_tok_ext(wire_version_);
        const bool has_cf = wire_has_cand_feat(wire_version_);

        pool_.parallel_for_dynamic(batch_, mem_copy_chunk(batch_), [&](int lo, int hi) {
            const std::size_t lo_u = static_cast<std::size_t>(lo);
            const std::size_t cnt = static_cast<std::size_t>(hi - lo);
            const std::size_t dst_g = tick_base_g + lo_u;

            if (L.packed_tok_pub) {
                std::memcpy(
                    base + L.tok_meta_u16.start +
                        dst_g * static_cast<std::size_t>(kTokMetaU32Words),
                    bf.tok_meta_u16.ptr + lo_u * static_cast<std::size_t>(kTokMetaU16Elems),
                    cnt * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                );
                std::memcpy(
                    base + L.tok_tile_u32.start +
                        dst_g * static_cast<std::size_t>(kTokTileU32Words),
                    bf.tok_tile_u32.ptr + lo_u * static_cast<std::size_t>(kTokTileU32Words),
                    cnt * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                );
            } else {
                std::memcpy(
                    base + L.tok_pub_pad128_u16.start + dst_g * 39U * 64U,
                    bf.tok_pub_pad128.ptr + lo_u * 39U * 128U,
                    cnt * 39U * 128U * sizeof(u16)
                );
            }
            std::memcpy(
                base + L.priv_extra_u16.start +
                    dst_g * 39U * static_cast<std::size_t>(kTpuPrivExtraColsV72 / 2),
                bf.priv_extra.ptr +
                    lo_u * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                cnt * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                    sizeof(u16)
            );
            if (has_ext) {
                std::memcpy(
                    base + L.tok_ext_u16.start +
                        dst_g * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                    bf.tok_ext.ptr + lo_u * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                    cnt * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                );
            }
            if (has_cf) {
                std::memcpy(
                    base + L.cand_feat_u16.start +
                        dst_g * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                    bf.cand_feat.ptr + lo_u * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                    cnt * static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
            }
            std::memcpy(
                base + L.events_u32.start + dst_g * evu,
                bf.events_u32.ptr + lo_u * evu,
                cnt * evu * sizeof(u32)
            );
            std::memcpy(
                base + L.event_lens.start + dst_g,
                bf.event_lens.ptr + lo_u,
                cnt * sizeof(i32)
            );
            std::memcpy(
                base + L.desc_bk.start + dst_g * 32U * 4U,
                bf.desc_bk.ptr + lo_u * 32U * 16U,
                cnt * 32U * 16U
            );
            std::memcpy(
                base + L.legal_counts.start + dst_g,
                bf.legal_counts.ptr + lo_u,
                cnt * sizeof(i32)
            );
            if (!skip_belief_targets) {
                std::memcpy(
                    base + L.b1_cd1_u8.start + dst_g * 37U,
                    bf.b1_cd1_u8.ptr + lo_u * 4U * 37U,
                    cnt * 4U * 37U
                );
                std::memcpy(
                    base + L.b2_wait_u32.start + dst_g * 6U,
                    bf.b2_wait_u64.ptr + lo_u * 3U,
                    cnt * 3U * sizeof(u64)
                );
                std::memcpy(
                    base + L.b2_danger_u32.start + dst_g * 6U,
                    bf.b2_danger_u64.ptr + lo_u * 3U,
                    cnt * 3U * sizeof(u64)
                );
                std::memcpy(
                    base + L.actor_seat.start + dst_g,
                    bf.actor_seat.ptr + lo_u,
                    cnt * sizeof(i32)
                );
            } else {
                std::memcpy(
                    base + L.lean_actor_seat_start() + dst_g,
                    bf.actor_seat.ptr + lo_u,
                    cnt * sizeof(i32)
                );
            }
        });
    }

    static void pack_flat_part_slot_range_no_stage(
        const CohortBuffers& bf,
        FlatPartBuffer& fb,
        int n_maj,
        int n_min,
        int work_maj,
        int lo,
        int hi
    ) noexcept {
        const auto& L = fb.layout;
        u32* flat = fb.flat_u32.ptr;
        const std::size_t evu = static_cast<std::size_t>(L.max_events);
        const bool has_ext = wire_has_tok_ext(L.wire_version);
        const bool has_cf = wire_has_cand_feat(L.wire_version);
        const int b_maj = L.b_maj;
        const int b_min = L.b_min;

        u32* meta = flat + L.meta_i32.start;
        u32* maj_el = meta;
        u32* maj_lc = meta + static_cast<std::size_t>(b_maj);
        u32* min_el = meta + static_cast<std::size_t>(2 * b_maj);
        u32* min_lc = meta + static_cast<std::size_t>(2 * b_maj + b_min);

        auto copy_lane = [&](std::size_t gu,
                             std::size_t ju,
                             std::size_t tok_start,
                             std::size_t tok_meta_start,
                             std::size_t tok_tile_start,
                             std::size_t ext_start,
                             std::size_t cf_start,
                             std::size_t ev_start,
                             std::size_t dbk_start,
                             u32* el_dst,
                             u32* lc_dst) noexcept {
            if (L.packed_tok_pub) {
                std::memcpy(
                    flat + tok_meta_start + ju * static_cast<std::size_t>(kTokMetaU32Words),
                    bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems),
                    static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                );
                std::memcpy(
                    flat + tok_tile_start + ju * static_cast<std::size_t>(kTokTileU32Words),
                    bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words),
                    static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                );
            } else {
                std::memcpy(
                    flat + tok_start + ju * 39U * 64U,
                    bf.tok_pub_pad128.ptr + gu * 39U * 128U,
                    39U * 128U * sizeof(u16)
                );
            }
            if (has_ext) {
                std::memcpy(
                    flat + ext_start + ju * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                    bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                    static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                );
            }
            if (has_cf) {
                std::memcpy(
                    flat + cf_start + ju * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                    bf.cand_feat.ptr + gu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                    static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
            }
            std::memcpy(
                flat + ev_start + ju * evu,
                bf.events_u32.ptr + gu * evu,
                evu * sizeof(u32)
            );
            std::memcpy(
                flat + dbk_start + ju * 32U * 4U,
                bf.desc_bk.ptr + gu * 32U * 16U,
                32U * 16U
            );
            el_dst[ju] = static_cast<u32>(bf.event_lens.ptr[gu]);
            lc_dst[ju] = static_cast<u32>(bf.legal_counts.ptr[gu]);
        };

        auto zero_lane = [&](std::size_t ju,
                             std::size_t tok_start,
                             std::size_t tok_meta_start,
                             std::size_t tok_tile_start,
                             std::size_t ext_start,
                             std::size_t cf_start,
                             std::size_t ev_start,
                             std::size_t dbk_start) noexcept {
            if (L.packed_tok_pub) {
                std::memset(
                    flat + tok_meta_start + ju * static_cast<std::size_t>(kTokMetaU32Words),
                    0,
                    static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                );
                std::memset(
                    flat + tok_tile_start + ju * static_cast<std::size_t>(kTokTileU32Words),
                    0,
                    static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                );
            } else {
                std::memset(flat + tok_start + ju * 39U * 64U, 0, 39U * 128U * sizeof(u16));
            }
            if (has_ext) {
                std::memset(
                    flat + ext_start + ju * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                    0,
                    static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                );
            }
            if (has_cf) {
                std::memset(
                    flat + cf_start + ju * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                    0,
                    static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                );
            }
            std::memset(flat + ev_start + ju * evu, 0, evu * sizeof(u32));
            std::memset(flat + dbk_start + ju * 32U * 4U, 0, 32U * 16U);
        };

        for (int slot = lo; slot < hi; ++slot) {
            if (slot < work_maj) {
                const int j = slot;
                const std::size_t ju = static_cast<std::size_t>(j);
                if (j < n_maj) {
                    const std::size_t gu = static_cast<std::size_t>(fb.maj_gids.ptr[j]);
                    copy_lane(
                        gu,
                        ju,
                        L.maj_tok_u16.start,
                        L.maj_tok_meta_u16.start,
                        L.maj_tok_tile_u32.start,
                        L.maj_tok_ext_u16.start,
                        L.maj_cand_feat_u16.start,
                        L.maj_ev_u32.start,
                        L.maj_desc_bk_i8.start,
                        maj_el,
                        maj_lc
                    );
                } else {
                    zero_lane(
                        ju,
                        L.maj_tok_u16.start,
                        L.maj_tok_meta_u16.start,
                        L.maj_tok_tile_u32.start,
                        L.maj_tok_ext_u16.start,
                        L.maj_cand_feat_u16.start,
                        L.maj_ev_u32.start,
                        L.maj_desc_bk_i8.start
                    );
                }
            } else {
                const int j = slot - work_maj;
                const std::size_t ju = static_cast<std::size_t>(j);
                if (j < n_min) {
                    const std::size_t gu = static_cast<std::size_t>(fb.min_gids.ptr[j]);
                    copy_lane(
                        gu,
                        ju,
                        L.min_tok_u16.start,
                        L.min_tok_meta_u16.start,
                        L.min_tok_tile_u32.start,
                        L.min_tok_ext_u16.start,
                        L.min_cand_feat_u16.start,
                        L.min_ev_u32.start,
                        L.min_desc_bk_i8.start,
                        min_el,
                        min_lc
                    );
                } else {
                    zero_lane(
                        ju,
                        L.min_tok_u16.start,
                        L.min_tok_meta_u16.start,
                        L.min_tok_tile_u32.start,
                        L.min_tok_ext_u16.start,
                        L.min_cand_feat_u16.start,
                        L.min_ev_u32.start,
                        L.min_desc_bk_i8.start
                    );
                }
            }
        }
    }

    template <bool HasStage>
    void pack_flat_part_payload_impl(
        const CohortBuffers& bf,
        FlatPartBuffer& fb,
        int n_maj,
        int n_min,
        RawKFlatBuffer* rk,
        std::size_t tick_base_g,
        bool skip_belief_targets
    ) {
        const auto& L = fb.layout;
        const int b_maj = L.b_maj;
        const int b_min = L.b_min;
        for (int j = n_maj; j < b_maj; ++j) {
            fb.maj_gids.ptr[j] = batch_;
        }
        for (int j = n_min; j < b_min; ++j) {
            fb.min_gids.ptr[j] = batch_;
        }

        u32* flat = fb.flat_u32.ptr;
        if (flat == nullptr) {
            fb.dirty_maj = 0;
            fb.dirty_min = 0;
            if constexpr (HasStage) {
                stage_raw_tick_into(bf, *rk, tick_base_g, skip_belief_targets);
            }
            return;
        }

        const int work_maj = std::max(n_maj, fb.dirty_maj);
        const int work_min = std::max(n_min, fb.dirty_min);
        const int total_work = work_maj + work_min;

        u32* meta = flat + L.meta_i32.start;
        u32* maj_el = meta;
        u32* maj_lc = meta + static_cast<std::size_t>(b_maj);
        u32* min_el = meta + static_cast<std::size_t>(2 * b_maj);
        u32* min_lc = meta + static_cast<std::size_t>(2 * b_maj + b_min);

        if constexpr (!HasStage) {
            (void)rk;
            (void)tick_base_g;
            (void)skip_belief_targets;
            if (total_work > 0) {
                pool_.parallel_for_dynamic(
                    total_work,
                    mem_copy_chunk(total_work),
                    [&](int lo, int hi) {
                        pack_flat_part_slot_range_no_stage(bf, fb, n_maj, n_min, work_maj, lo, hi);
                    }
                );
            }
        } else {
            const std::size_t evu = static_cast<std::size_t>(L.max_events);
            const bool has_ext = wire_has_tok_ext(L.wire_version);
            const bool has_cf = wire_has_cand_feat(L.wire_version);
            u32* rk_base = rk->flat_u32.ptr;
            const FlatRawKLayout* RL = &rk->layout;

            auto copy_active_lane = [&](std::size_t gu,
                                        std::size_t ju,
                                        std::size_t tok_start,
                                        std::size_t tok_meta_start,
                                        std::size_t tok_tile_start,
                                        std::size_t ext_start,
                                        std::size_t cf_start,
                                        std::size_t ev_start,
                                        std::size_t dbk_start,
                                        u32* el_dst,
                                        u32* lc_dst) noexcept {
                const std::size_t dst_g = tick_base_g + gu;
                if (L.packed_tok_pub) {
                    const u16* src_meta =
                        bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems);
                    const u32* src_tile =
                        bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words);
                    std::memcpy(
                        flat + tok_meta_start + ju * static_cast<std::size_t>(kTokMetaU32Words),
                        src_meta,
                        static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                    );
                    std::memcpy(
                        rk_base + RL->tok_meta_u16.start +
                            dst_g * static_cast<std::size_t>(kTokMetaU32Words),
                        src_meta,
                        static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                    );
                    std::memcpy(
                        flat + tok_tile_start + ju * static_cast<std::size_t>(kTokTileU32Words),
                        src_tile,
                        static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                    );
                    std::memcpy(
                        rk_base + RL->tok_tile_u32.start +
                            dst_g * static_cast<std::size_t>(kTokTileU32Words),
                        src_tile,
                        static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                    );
                } else {
                    const u16* src_tok = bf.tok_pub_pad128.ptr + gu * 39U * 128U;
                    std::memcpy(
                        flat + tok_start + ju * 39U * 64U,
                        src_tok,
                        39U * 128U * sizeof(u16)
                    );
                    std::memcpy(
                        rk_base + RL->tok_pub_pad128_u16.start + dst_g * 39U * 64U,
                        src_tok,
                        39U * 128U * sizeof(u16)
                    );
                }
                std::memcpy(
                    rk_base + RL->priv_extra_u16.start +
                        dst_g * 39U * static_cast<std::size_t>(kTpuPrivExtraColsV72 / 2),
                    bf.priv_extra.ptr +
                        gu * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                    static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
                );
                if (has_ext) {
                    const u16* src_ext =
                        bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73);
                    std::memcpy(
                        flat + ext_start +
                            ju * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                        src_ext,
                        static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    );
                    std::memcpy(
                        rk_base + RL->tok_ext_u16.start +
                            dst_g * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                        src_ext,
                        static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    );
                }
                if (has_cf) {
                    const u16* src_cf =
                        bf.cand_feat.ptr + gu * static_cast<std::size_t>(kTpuCandFeatFloatsV73);
                    std::memcpy(
                        flat + cf_start +
                            ju * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                        src_cf,
                        static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                    );
                    std::memcpy(
                        rk_base + RL->cand_feat_u16.start +
                            dst_g * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                        src_cf,
                        static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                    );
                }
                const u32* src_ev = bf.events_u32.ptr + gu * evu;
                std::memcpy(flat + ev_start + ju * evu, src_ev, evu * sizeof(u32));
                std::memcpy(
                    rk_base + RL->events_u32.start + dst_g * evu,
                    src_ev,
                    evu * sizeof(u32)
                );
                const i8* src_dbk = bf.desc_bk.ptr + gu * 32U * 16U;
                std::memcpy(flat + dbk_start + ju * 32U * 4U, src_dbk, 32U * 16U);
                std::memcpy(rk_base + RL->desc_bk.start + dst_g * 32U * 4U, src_dbk, 32U * 16U);
                const u32 el_val = static_cast<u32>(bf.event_lens.ptr[gu]);
                const u32 lc_val = static_cast<u32>(bf.legal_counts.ptr[gu]);
                el_dst[ju] = el_val;
                lc_dst[ju] = lc_val;
                rk_base[RL->event_lens.start + dst_g] = el_val;
                rk_base[RL->legal_counts.start + dst_g] = lc_val;
                if (!skip_belief_targets) {
                    std::memcpy(
                        rk_base + RL->b1_cd1_u8.start + dst_g * 37U,
                        bf.b1_cd1_u8.ptr + gu * 4U * 37U,
                        4U * 37U
                    );
                    std::memcpy(
                        rk_base + RL->b2_wait_u32.start + dst_g * 6U,
                        bf.b2_wait_u64.ptr + gu * 3U,
                        3U * sizeof(u64)
                    );
                    std::memcpy(
                        rk_base + RL->b2_danger_u32.start + dst_g * 6U,
                        bf.b2_danger_u64.ptr + gu * 3U,
                        3U * sizeof(u64)
                    );
                    rk_base[RL->actor_seat.start + dst_g] = static_cast<u32>(bf.actor_seat.ptr[gu]);
                } else {
                    rk_base[RL->lean_actor_seat_start() + dst_g] =
                        static_cast<u32>(bf.actor_seat.ptr[gu]);
                }
            };

            if (total_work > 0) {
                pool_.parallel_for_dynamic(
                    total_work,
                    mem_copy_chunk(total_work),
                    [&](int lo, int hi) {
                        for (int slot = lo; slot < hi; ++slot) {
                            if (slot < work_maj) {
                                const int j = slot;
                                const std::size_t ju = static_cast<std::size_t>(j);
                                if (j < n_maj) {
                                    const std::size_t gu =
                                        static_cast<std::size_t>(fb.maj_gids.ptr[j]);
                                    copy_active_lane(
                                        gu,
                                        ju,
                                        L.maj_tok_u16.start,
                                        L.maj_tok_meta_u16.start,
                                        L.maj_tok_tile_u32.start,
                                        L.maj_tok_ext_u16.start,
                                        L.maj_cand_feat_u16.start,
                                        L.maj_ev_u32.start,
                                        L.maj_desc_bk_i8.start,
                                        maj_el,
                                        maj_lc
                                    );
                                } else {
                                    if (L.packed_tok_pub) {
                                        std::memset(
                                            flat + L.maj_tok_meta_u16.start +
                                                ju * static_cast<std::size_t>(kTokMetaU32Words),
                                            0,
                                            static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                                        );
                                        std::memset(
                                            flat + L.maj_tok_tile_u32.start +
                                                ju * static_cast<std::size_t>(kTokTileU32Words),
                                            0,
                                            static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                                        );
                                    } else {
                                        std::memset(
                                            flat + L.maj_tok_u16.start + ju * 39U * 64U,
                                            0,
                                            39U * 128U * sizeof(u16)
                                        );
                                    }
                                    if (has_ext) {
                                        std::memset(
                                            flat + L.maj_tok_ext_u16.start +
                                                ju * 39U *
                                                    static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                                            0,
                                            static_cast<std::size_t>(kTpuTokExtFloatsV73) *
                                                sizeof(u16)
                                        );
                                    }
                                    if (has_cf) {
                                        std::memset(
                                            flat + L.maj_cand_feat_u16.start +
                                                ju * 32U *
                                                    static_cast<std::size_t>(
                                                        kTpuCandFeatColsV73 / 2
                                                    ),
                                            0,
                                            static_cast<std::size_t>(kTpuCandFeatFloatsV73) *
                                                sizeof(u16)
                                        );
                                    }
                                    std::memset(
                                        flat + L.maj_ev_u32.start + ju * evu,
                                        0,
                                        evu * sizeof(u32)
                                    );
                                    std::memset(
                                        flat + L.maj_desc_bk_i8.start + ju * 32U * 4U,
                                        0,
                                        32U * 16U
                                    );
                                }
                            } else {
                                const int j = slot - work_maj;
                                const std::size_t ju = static_cast<std::size_t>(j);
                                if (j < n_min) {
                                    const std::size_t gu =
                                        static_cast<std::size_t>(fb.min_gids.ptr[j]);
                                    copy_active_lane(
                                        gu,
                                        ju,
                                        L.min_tok_u16.start,
                                        L.min_tok_meta_u16.start,
                                        L.min_tok_tile_u32.start,
                                        L.min_tok_ext_u16.start,
                                        L.min_cand_feat_u16.start,
                                        L.min_ev_u32.start,
                                        L.min_desc_bk_i8.start,
                                        min_el,
                                        min_lc
                                    );
                                } else {
                                    if (L.packed_tok_pub) {
                                        std::memset(
                                            flat + L.min_tok_meta_u16.start +
                                                ju * static_cast<std::size_t>(kTokMetaU32Words),
                                            0,
                                            static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                                        );
                                        std::memset(
                                            flat + L.min_tok_tile_u32.start +
                                                ju * static_cast<std::size_t>(kTokTileU32Words),
                                            0,
                                            static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                                        );
                                    } else {
                                        std::memset(
                                            flat + L.min_tok_u16.start + ju * 39U * 64U,
                                            0,
                                            39U * 128U * sizeof(u16)
                                        );
                                    }
                                    if (has_ext) {
                                        std::memset(
                                            flat + L.min_tok_ext_u16.start +
                                                ju * 39U *
                                                    static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                                            0,
                                            static_cast<std::size_t>(kTpuTokExtFloatsV73) *
                                                sizeof(u16)
                                        );
                                    }
                                    if (has_cf) {
                                        std::memset(
                                            flat + L.min_cand_feat_u16.start +
                                                ju * 32U *
                                                    static_cast<std::size_t>(
                                                        kTpuCandFeatColsV73 / 2
                                                    ),
                                            0,
                                            static_cast<std::size_t>(kTpuCandFeatFloatsV73) *
                                                sizeof(u16)
                                        );
                                    }
                                    std::memset(
                                        flat + L.min_ev_u32.start + ju * evu,
                                        0,
                                        evu * sizeof(u32)
                                    );
                                    std::memset(
                                        flat + L.min_desc_bk_i8.start + ju * 32U * 4U,
                                        0,
                                        32U * 16U
                                    );
                                }
                            }
                        }
                    }
                );
            }
        }

        // Pad metadata on tail lanes [n_maj..b_maj) and [n_min..b_min) with el=0, lc=1 (zero NaN!)
        for (int j = n_maj; j < b_maj; ++j) {
            maj_el[static_cast<std::size_t>(j)] = 0U;
            maj_lc[static_cast<std::size_t>(j)] = 1U;
        }
        for (int j = n_min; j < b_min; ++j) {
            min_el[static_cast<std::size_t>(j)] = 0U;
            min_lc[static_cast<std::size_t>(j)] = 1U;
        }

        fb.dirty_maj = n_maj;
        fb.dirty_min = n_min;
    }

    void pack_flat_part_payload(const CohortBuffers& bf, FlatPartBuffer& fb, int n_maj, int n_min) {
        pack_flat_part_payload_impl<false>(bf, fb, n_maj, n_min, nullptr, 0U, false);
    }

    static void pack_flat_part4_slot_range_no_stage(
        const CohortBuffers& bf,
        FlatPart4Buffer& fb,
        const int n[4],
        const int off[4],
        int lo,
        int hi
    ) noexcept {
        const auto& L = fb.layout;
        u32* flat = fb.flat_u32.ptr;
        const std::size_t evu = static_cast<std::size_t>(L.max_events);
        const bool has_ext = wire_has_tok_ext(L.wire_version);
        const bool has_cf = wire_has_cand_feat(L.wire_version);

        u32* meta = flat + L.meta_i32.start;
        u32* el_ptr[4] = {};
        u32* lc_ptr[4] = {};
        std::size_t moff = 0U;
        for (int k = 0; k < 4; ++k) {
            const auto bk = static_cast<std::size_t>(L.b[k]);
            el_ptr[k] = meta + moff;
            lc_ptr[k] = meta + moff + bk;
            moff += 2U * bk;
        }

        for (int slot = lo; slot < hi; ++slot) {
            int k = 0;
            while (k < 3 && slot >= off[k + 1]) {
                ++k;
            }
            const int j = slot - off[k];
            const std::size_t ju = static_cast<std::size_t>(j);
            if (j < n[k]) {
                const std::size_t gu = static_cast<std::size_t>(fb.gids[k].ptr[j]);
                if (L.packed_tok_pub) {
                    std::memcpy(
                        flat + L.tok_meta_u16[k].start +
                            ju * static_cast<std::size_t>(kTokMetaU32Words),
                        bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems),
                        static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                    );
                    std::memcpy(
                        flat + L.tok_tile_u32[k].start +
                            ju * static_cast<std::size_t>(kTokTileU32Words),
                        bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words),
                        static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                    );
                } else {
                    std::memcpy(
                        flat + L.tok_u16[k].start + ju * 39U * 64U,
                        bf.tok_pub_pad128.ptr + gu * 39U * 128U,
                        39U * 128U * sizeof(u16)
                    );
                }
                if (has_ext) {
                    std::memcpy(
                        flat + L.tok_ext_u16[k].start +
                            ju * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                        bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    );
                }
                if (has_cf) {
                    std::memcpy(
                        flat + L.cand_feat_u16[k].start +
                            ju * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                        bf.cand_feat.ptr + gu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                        static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                    );
                }
                std::memcpy(
                    flat + L.ev_u32[k].start + ju * evu,
                    bf.events_u32.ptr + gu * evu,
                    evu * sizeof(u32)
                );
                std::memcpy(
                    flat + L.desc_bk_i8[k].start + ju * 32U * 4U,
                    bf.desc_bk.ptr + gu * 32U * 16U,
                    32U * 16U
                );
                el_ptr[k][ju] = static_cast<u32>(bf.event_lens.ptr[gu]);
                lc_ptr[k][ju] = static_cast<u32>(bf.legal_counts.ptr[gu]);
            } else {
                if (L.packed_tok_pub) {
                    std::memset(
                        flat + L.tok_meta_u16[k].start +
                            ju * static_cast<std::size_t>(kTokMetaU32Words),
                        0,
                        static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                    );
                    std::memset(
                        flat + L.tok_tile_u32[k].start +
                            ju * static_cast<std::size_t>(kTokTileU32Words),
                        0,
                        static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                    );
                } else {
                    std::memset(
                        flat + L.tok_u16[k].start + ju * 39U * 64U,
                        0,
                        39U * 128U * sizeof(u16)
                    );
                }
                if (has_ext) {
                    std::memset(
                        flat + L.tok_ext_u16[k].start +
                            ju * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                        0,
                        static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    );
                }
                if (has_cf) {
                    std::memset(
                        flat + L.cand_feat_u16[k].start +
                            ju * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                        0,
                        static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                    );
                }
                std::memset(flat + L.ev_u32[k].start + ju * evu, 0, evu * sizeof(u32));
                std::memset(flat + L.desc_bk_i8[k].start + ju * 32U * 4U, 0, 32U * 16U);
            }
        }
    }

    template <bool HasStage>
    void pack_flat_part4_payload_impl(
        const CohortBuffers& bf,
        FlatPart4Buffer& fb,
        const int n[4],
        const i32* skip_gids,
        int n_skip,
        RawKFlatBuffer* rk,
        std::size_t tick_base_g,
        bool skip_belief_targets
    ) {
        const auto& L = fb.layout;
        u32* flat = fb.flat_u32.ptr;
        if (flat == nullptr) {
            for (int k = 0; k < 4; ++k) {
                fb.dirty[k] = 0;
            }
            if constexpr (HasStage) {
                stage_raw_tick_into(bf, *rk, tick_base_g, skip_belief_targets);
            }
            return;
        }

        int work[4] = {};
        int off[4] = {};
        int total_pack = 0;
        for (int k = 0; k < 4; ++k) {
            work[k] = std::max(n[k], fb.dirty[k]);
            off[k] = total_pack;
            total_pack += work[k];
        }
        const int total_work = total_pack + (HasStage ? n_skip : 0);

        u32* meta = flat + L.meta_i32.start;
        u32* el_ptr[4] = {};
        u32* lc_ptr[4] = {};
        std::size_t moff = 0;
        for (int k = 0; k < 4; ++k) {
            const auto bk = static_cast<std::size_t>(L.b[k]);
            el_ptr[k] = meta + moff;
            lc_ptr[k] = meta + moff + bk;
            moff += 2U * bk;
        }

        const std::size_t evu = static_cast<std::size_t>(L.max_events);
        const bool has_ext = wire_has_tok_ext(L.wire_version);
        const bool has_cf = wire_has_cand_feat(L.wire_version);
        [[maybe_unused]] u32* rk_base = nullptr;
        [[maybe_unused]] const FlatRawKLayout* RL = nullptr;
        if constexpr (HasStage) {
            rk_base = rk->flat_u32.ptr;
            RL = &rk->layout;
        } else {
            (void)skip_gids;
            (void)rk;
            (void)tick_base_g;
            (void)skip_belief_targets;
        }

        if (total_work > 0) {
            pool_.parallel_for_dynamic(total_work, mem_copy_chunk(total_work), [&](int lo, int hi) {
                for (int slot = lo; slot < hi; ++slot) {
                    if constexpr (HasStage) {
                        if (slot >= total_pack) {
                            const std::size_t gu =
                                static_cast<std::size_t>(skip_gids[slot - total_pack]);
                            stage_single_game_into_raw_k(
                                bf,
                                rk_base,
                                *RL,
                                tick_base_g + gu,
                                gu,
                                skip_belief_targets
                            );
                            continue;
                        }
                    }
                    int k = 0;
                    while (k < 3 && slot >= off[k + 1]) {
                        ++k;
                    }
                    const int j = slot - off[k];
                    const std::size_t ju = static_cast<std::size_t>(j);
                    if (j < n[k]) {
                        const std::size_t gu = static_cast<std::size_t>(fb.gids[k].ptr[j]);
                        [[maybe_unused]] const std::size_t dst_g =
                            HasStage ? (tick_base_g + gu) : 0U;
                        if (L.packed_tok_pub) {
                            const u16* src_meta = bf.tok_meta_u16.ptr +
                                gu * static_cast<std::size_t>(kTokMetaU16Elems);
                            const u32* src_tile = bf.tok_tile_u32.ptr +
                                gu * static_cast<std::size_t>(kTokTileU32Words);
                            std::memcpy(
                                flat + L.tok_meta_u16[k].start +
                                    ju * static_cast<std::size_t>(kTokMetaU32Words),
                                src_meta,
                                static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                            );
                            std::memcpy(
                                flat + L.tok_tile_u32[k].start +
                                    ju * static_cast<std::size_t>(kTokTileU32Words),
                                src_tile,
                                static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                            );
                            if constexpr (HasStage) {
                                std::memcpy(
                                    rk_base + RL->tok_meta_u16.start +
                                        dst_g * static_cast<std::size_t>(kTokMetaU32Words),
                                    src_meta,
                                    static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                                );
                                std::memcpy(
                                    rk_base + RL->tok_tile_u32.start +
                                        dst_g * static_cast<std::size_t>(kTokTileU32Words),
                                    src_tile,
                                    static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                                );
                            }
                        } else {
                            const u16* src_tok = bf.tok_pub_pad128.ptr + gu * 39U * 128U;
                            std::memcpy(
                                flat + L.tok_u16[k].start + ju * 39U * 64U,
                                src_tok,
                                39U * 128U * sizeof(u16)
                            );
                            if constexpr (HasStage) {
                                std::memcpy(
                                    rk_base + RL->tok_pub_pad128_u16.start + dst_g * 39U * 64U,
                                    src_tok,
                                    39U * 128U * sizeof(u16)
                                );
                            }
                        }
                        if constexpr (HasStage) {
                            std::memcpy(
                                rk_base + RL->priv_extra_u16.start +
                                    dst_g * 39U *
                                        static_cast<std::size_t>(kTpuPrivExtraColsV72 / 2),
                                bf.priv_extra.ptr +
                                    gu *
                                        static_cast<std::size_t>(
                                            kTpuTokenCountV72 * kTpuPrivExtraColsV72
                                        ),
                                static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                                    sizeof(u16)
                            );
                        }
                        if (has_ext) {
                            const u16* src_ext =
                                bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73);
                            std::memcpy(
                                flat + L.tok_ext_u16[k].start +
                                    ju * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                                src_ext,
                                static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                            );
                            if constexpr (HasStage) {
                                std::memcpy(
                                    rk_base + RL->tok_ext_u16.start +
                                        dst_g * 39U *
                                            static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                                    src_ext,
                                    static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                                );
                            }
                        }
                        if (has_cf) {
                            const u16* src_cf = bf.cand_feat.ptr +
                                gu * static_cast<std::size_t>(kTpuCandFeatFloatsV73);
                            std::memcpy(
                                flat + L.cand_feat_u16[k].start +
                                    ju * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                                src_cf,
                                static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                            );
                            if constexpr (HasStage) {
                                std::memcpy(
                                    rk_base + RL->cand_feat_u16.start +
                                        dst_g * 32U *
                                            static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                                    src_cf,
                                    static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                                );
                            }
                        }
                        const u32* src_ev = bf.events_u32.ptr + gu * evu;
                        std::memcpy(flat + L.ev_u32[k].start + ju * evu, src_ev, evu * sizeof(u32));
                        if constexpr (HasStage) {
                            std::memcpy(
                                rk_base + RL->events_u32.start + dst_g * evu,
                                src_ev,
                                evu * sizeof(u32)
                            );
                        }
                        const i8* src_dbk = bf.desc_bk.ptr + gu * 32U * 16U;
                        std::memcpy(
                            flat + L.desc_bk_i8[k].start + ju * 32U * 4U,
                            src_dbk,
                            32U * 16U
                        );
                        if constexpr (HasStage) {
                            std::memcpy(
                                rk_base + RL->desc_bk.start + dst_g * 32U * 4U,
                                src_dbk,
                                32U * 16U
                            );
                        }
                        const u32 el_val = static_cast<u32>(bf.event_lens.ptr[gu]);
                        const u32 lc_val = static_cast<u32>(bf.legal_counts.ptr[gu]);
                        el_ptr[k][ju] = el_val;
                        lc_ptr[k][ju] = lc_val;
                        if constexpr (HasStage) {
                            rk_base[RL->event_lens.start + dst_g] = el_val;
                            rk_base[RL->legal_counts.start + dst_g] = lc_val;
                            if (!skip_belief_targets) {
                                std::memcpy(
                                    rk_base + RL->b1_cd1_u8.start + dst_g * 37U,
                                    bf.b1_cd1_u8.ptr + gu * 4U * 37U,
                                    4U * 37U
                                );
                                std::memcpy(
                                    rk_base + RL->b2_wait_u32.start + dst_g * 6U,
                                    bf.b2_wait_u64.ptr + gu * 3U,
                                    3U * sizeof(u64)
                                );
                                std::memcpy(
                                    rk_base + RL->b2_danger_u32.start + dst_g * 6U,
                                    bf.b2_danger_u64.ptr + gu * 3U,
                                    3U * sizeof(u64)
                                );
                                rk_base[RL->actor_seat.start + dst_g] =
                                    static_cast<u32>(bf.actor_seat.ptr[gu]);
                            } else {
                                rk_base[RL->lean_actor_seat_start() + dst_g] =
                                    static_cast<u32>(bf.actor_seat.ptr[gu]);
                            }
                        }
                    } else {
                        if (L.packed_tok_pub) {
                            std::memset(
                                flat + L.tok_meta_u16[k].start +
                                    ju * static_cast<std::size_t>(kTokMetaU32Words),
                                0,
                                static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                            );
                            std::memset(
                                flat + L.tok_tile_u32[k].start +
                                    ju * static_cast<std::size_t>(kTokTileU32Words),
                                0,
                                static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                            );
                        } else {
                            std::memset(
                                flat + L.tok_u16[k].start + ju * 39U * 64U,
                                0,
                                39U * 128U * sizeof(u16)
                            );
                        }
                        if (has_ext) {
                            std::memset(
                                flat + L.tok_ext_u16[k].start +
                                    ju * 39U * static_cast<std::size_t>(kTpuTokExtColsV73 / 2),
                                0,
                                static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                            );
                        }
                        if (has_cf) {
                            std::memset(
                                flat + L.cand_feat_u16[k].start +
                                    ju * 32U * static_cast<std::size_t>(kTpuCandFeatColsV73 / 2),
                                0,
                                static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                            );
                        }
                        std::memset(flat + L.ev_u32[k].start + ju * evu, 0, evu * sizeof(u32));
                        std::memset(flat + L.desc_bk_i8[k].start + ju * 32U * 4U, 0, 32U * 16U);
                    }
                }
            });
        }

        for (int k = 0; k < 4; ++k) {
            for (int j = n[k]; j < L.b[k]; ++j) {
                const std::size_t ju = static_cast<std::size_t>(j);
                el_ptr[k][ju] = 0U;
                lc_ptr[k][ju] = 1U;
            }
            fb.dirty[k] = n[k];
        }
    }

    void pack_flat_part4_payload(const CohortBuffers& bf, FlatPart4Buffer& fb, const int n[4]) {
        pack_flat_part4_payload_impl<false>(bf, fb, n, nullptr, 0, nullptr, 0U, false);
    }

    static int validate_positive(const char* name, int val) {
        if (val <= 0) {
            throw std::invalid_argument(std::string("MahCuTpuPool: ") + name + " must be positive");
        }
        return val;
    }

    void check_cohort(int c) const {
        if (c < 0 || c >= num_cohorts_) {
            throw std::out_of_range("Invalid cohort index");
        }
    }

    static void scrub_pre_deal_kyoku_state(State& s) noexcept {
        std::memset(s.players.hand, 0, sizeof(s.players.hand));
        std::memset(s.players.hand_with_red, 0, sizeof(s.players.hand_with_red));
        std::fill_n(
            &s.players.hand_ids[0][0],
            static_cast<std::size_t>(kPlayers * kMaxHandTiles),
            static_cast<i8>(-1)
        );
        std::memset(s.players.can_win, 0, sizeof(s.players.can_win));
        std::memset(s.players.has_yaku, 0, sizeof(s.players.has_yaku));
        std::memset(s.players.fan, 0, sizeof(s.players.fan));
        std::memset(s.players.fu, 0, sizeof(s.players.fu));
        std::memset(s.players.legal_action_mask, 0, sizeof(s.players.legal_action_mask));
        std::memset(s.legal_action_mask, 0, sizeof(s.legal_action_mask));
        std::fill_n(s.round.deck, static_cast<std::size_t>(kPhysicalTiles), static_cast<i8>(-1));
        std::fill_n(
            s.round.dora_indicators,
            static_cast<std::size_t>(kMaxDoraIndicators),
            static_cast<i8>(-1)
        );
        std::fill_n(
            s.round.ura_dora_indicators,
            static_cast<std::size_t>(kMaxDoraIndicators),
            static_cast<i8>(-1)
        );
        s.round.round_step = 0;
        s.round.next_deck_ix = kFirstDrawIndex;
        s.round.last_deck_ix = kDeadWallTiles;
        s.round.n_kan_doras = 0;
        s.round.last_draw = -1;
        s.round.last_player = -1;
        s.round.target = -1;
    }

    static void zero_priv_lane_outputs(CohortBuffers& bf, int g) noexcept {
        const std::size_t gu = static_cast<std::size_t>(g);
        std::memset(
            bf.priv_extra.ptr +
                gu * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
            0,
            static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
        );
        std::memset(bf.b1_cd1_u8.ptr + gu * 4U * 37U, 0, 4U * 37U);
        std::memset(bf.b2_wait_u64.ptr + gu * 3U, 0, 3U * sizeof(u64));
        std::memset(bf.b2_danger_u64.ptr + gu * 3U, 0, 3U * sizeof(u64));
    }

    void encode_pre_deal_kyoku_frozen(int cohort, int g) noexcept {
        const State& s = states_[cohort][g];
        auto& bf = bufs_[cohort];
        const std::size_t gu = static_cast<std::size_t>(g);

        bf.actor_seat.ptr[g] = static_cast<i32>(s.current_player);
        for (int p = 0; p < 4; ++p) {
            bf.scores4.ptr[g * 4 + p] = s.round.score[p];
        }
        bf.game_wall_seed.ptr[g] = seeds_[cohort][g];
        bf.quad_gen.ptr[g] = static_cast<i32>(game_gen_[cohort][g] & 0x7FFFFFFFULL);
        bf.round_key.ptr[g] =
            (static_cast<i32>(s.round.round) << 8) | std::min(static_cast<int>(s.round.honba), 255);
        bf.round_dealer.ptr[g] = static_cast<i32>(s.round.dealer);
        int init_d = 0;
        for (int p = 0; p < 4; ++p) {
            if (s.round.init_wind[p] == 0) {
                init_d = p;
                break;
            }
        }
        bf.init_dealer.ptr[g] = init_d;
        bf.kyotaku.ptr[g] = static_cast<i32>(s.round.kyotaku);

        ShantenOutV71 sh_zero{};
        V72SharedForV73 v73_shared{};
        V72SharedForV73* v73_shared_ptr =
            (wire_version_ == kWireVersionV73) ? &v73_shared : nullptr;
        u16* v8_ext_dst = (wire_version_ == kTpuWireVersionV8)
            ? (bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV8))
            : nullptr;
        if (packed_tok_pub_) {
            encode_actor_tokens_v72_packed(
                tables_,
                s,
                rules_,
                meta_,
                true,
                bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words),
                bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems),
                &sh_zero,
                v73_shared_ptr,
                v8_ext_dst
            );
        } else {
            u16* pub_dst = bf.tok_pub.ptr + gu * static_cast<std::size_t>(kTpuTokenFloatsV72);
            encode_actor_tokens_v72_fast(
                tables_,
                s,
                rules_,
                meta_,
                true,
                pub_dst,
                &sh_zero,
                v73_shared_ptr,
                v8_ext_dst
            );
            u16* pad_dst = bf.tok_pub_pad128.ptr + gu * 39U * 128U;
            if (pad_dst != pub_dst) {
                std::memcpy(
                    pad_dst,
                    pub_dst,
                    static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                );
            }
        }

        zero_priv_lane_outputs(bf, g);

        const std::size_t evu = static_cast<std::size_t>(max_events_);
        std::memset(bf.events_u32.ptr + gu * evu, 0, evu * sizeof(u32));
        bf.event_lens.ptr[g] = 0;

        bf.legal_counts.ptr[g] = 0;
        bf.call_opp_u8.ptr[g] = 0U;
        bf.riichi_opp_u8.ptr[g] = 0U;
        bf.win_opp_u8.ptr[g] = 0U;
        bf.tv_weight_f32.ptr[g] = 1.0F;
        std::memset(bf.desc_bk.ptr + gu * 32U * 16U, 0, 32U * 16U);
        std::fill_n(bf.cand_action_id_bk.ptr + gu * 32U, 32U, -1);
        if (wire_version_ == kWireVersionV73) {
            encode_v73_ext_and_cand_feat(
                tables_,
                s,
                rules_,
                meta_,
                sh_zero,
                nullptr,
                0,
                0,
                true,
                bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                bf.cand_feat.ptr + gu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                v73_shared_ptr
            );
        }
    }

    void encode_game_into_scratch(
        int cohort,
        int g,
        bool encode_priv,
        ShantenOutV71* sh_out = nullptr,
        u64* genbutsu_out3 = nullptr,
        bool encode_belief = true
    ) noexcept {
        const State& s = states_[cohort][g];
        auto& bf = bufs_[cohort];

        bf.actor_seat.ptr[g] = static_cast<i32>(s.current_player);
        for (int p = 0; p < 4; ++p) {
            bf.scores4.ptr[g * 4 + p] = s.round.score[p];
        }
        bf.game_wall_seed.ptr[g] = seeds_[cohort][g];
        bf.quad_gen.ptr[g] = static_cast<i32>(game_gen_[cohort][g] & 0x7FFFFFFFULL);
        bf.round_key.ptr[g] =
            (static_cast<i32>(s.round.round) << 8) | std::min(static_cast<int>(s.round.honba), 255);
        bf.round_dealer.ptr[g] = static_cast<i32>(s.round.dealer);
        int init_d = 0;
        for (int p = 0; p < 4; ++p) {
            if (s.round.init_wind[p] == 0) {
                init_d = p;
                break;
            }
        }
        bf.init_dealer.ptr[g] = init_d;
        bf.kyotaku.ptr[g] = static_cast<i32>(s.round.kyotaku);

        ShantenOutV71 sh{};
        V72SharedForV73 v73_shared{};
        V72SharedForV73* v73_shared_ptr =
            (wire_version_ == kWireVersionV73 || genbutsu_out3 != nullptr) ? &v73_shared : nullptr;
        u16* v8_ext_dst = (wire_version_ == kTpuWireVersionV8)
            ? (bf.tok_ext.ptr +
               static_cast<std::size_t>(g) * static_cast<std::size_t>(kTpuTokExtFloatsV8))
            : nullptr;
        const u16* meta_rows = nullptr;
        if (packed_tok_pub_) {
            u32* tile_dst = bf.tok_tile_u32.ptr +
                static_cast<std::size_t>(g) * static_cast<std::size_t>(kTokTileU32Words);
            u16* meta_dst = bf.tok_meta_u16.ptr +
                static_cast<std::size_t>(g) * static_cast<std::size_t>(kTokMetaU16Elems);
            encode_actor_tokens_v72_packed(
                tables_,
                s,
                rules_,
                meta_,
                false,
                tile_dst,
                meta_dst,
                &sh,
                v73_shared_ptr,
                v8_ext_dst
            );
            meta_rows = meta_dst;
        } else {
            u16* pub_dst = bf.tok_pub.ptr +
                static_cast<std::size_t>(g) * static_cast<std::size_t>(kTpuTokenFloatsV72);
            encode_actor_tokens_v72_fast(
                tables_,
                s,
                rules_,
                meta_,
                false,
                pub_dst,
                &sh,
                v73_shared_ptr,
                v8_ext_dst
            );
            // Full 128-wide public wire aliases directly into raw1_u32 (tok_pub_pad128 == tok_pub).
            u16* pad_dst = bf.tok_pub_pad128.ptr + static_cast<std::size_t>(g) * 39U * 128U;
            if (pad_dst != pub_dst) {
                std::memcpy(
                    pad_dst,
                    pub_dst,
                    static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                );
            }
            meta_rows = pub_dst + 34U * static_cast<std::size_t>(kTpuTokenWidthV72);
        }
        if (sh_out != nullptr) {
            *sh_out = sh;
        }
        if (genbutsu_out3 != nullptr) {
            genbutsu_out3[0] = v73_shared.genbutsu_full[0];
            genbutsu_out3[1] = v73_shared.genbutsu_full[1];
            genbutsu_out3[2] = v73_shared.genbutsu_full[2];
        }

        if (encode_priv) {
            encode_priv_extra_v72(
                tables_,
                s,
                bf.priv_extra.ptr +
                    static_cast<std::size_t>(g) *
                        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                encode_belief ? (bf.b1_cd1_u8.ptr + static_cast<std::size_t>(g) * 4U * 37U)
                              : nullptr,
                encode_belief ? (bf.b2_wait_u64.ptr + static_cast<std::size_t>(g) * 3U) : nullptr,
                encode_belief ? (bf.b2_danger_u64.ptr + static_cast<std::size_t>(g) * 3U) : nullptr,
                &rules_,
                meta_.privq_factorization_a
            );
        }

        const std::size_t evu = static_cast<std::size_t>(max_events_);
        u32* ev_dst = bf.events_u32.ptr + static_cast<std::size_t>(g) * evu;
        int ev_len = 0;
        if (wire_version_ == kWireVersionV73) {
            PublicEventV72 ev_tmp[kMaxEventsV73];
            ev_len = encode_public_events_v73(s, ev_tmp);
            for (int i = 0; i < ev_len; ++i) {
                u32 bits = 0U;
                std::memcpy(&bits, &ev_tmp[i], sizeof(u32));
                ev_dst[i] = bits;
            }
            for (int i = ev_len; i < kMaxEventsV73; ++i) {
                ev_dst[i] = 0U;
            }
        } else {
            PublicEventV72 ev_tmp[kMaxEventsV72];
            ev_len = encode_public_events_v72(s, ev_tmp);
            for (int i = 0; i < ev_len; ++i) {
                u32 bits = 0U;
                std::memcpy(&bits, &ev_tmp[i], sizeof(u32));
                ev_dst[i] = bits;
            }
            for (int i = ev_len; i < kMaxEventsV72; ++i) {
                ev_dst[i] = 0U;
            }
        }
        bf.event_lens.ptr[g] = ev_len;

        i8* d_tmp = bf.scratch_desc.data() + static_cast<std::size_t>(g) * 125U * 16U;
        const int lc = encode_action_descriptors_v71(s, sh.riichi_tenpai_mask, nullptr, d_tmp);
        bf.legal_counts.ptr[g] = lc;
        // Wave-8: populate dense [B, 32, 16] desc_bk directly in parallel (zero TPU gather_fusion.9!)
        const int lc_copy = std::min(std::max(lc, 0), 32);
        i8* bk_dst = bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U;
        if (lc_copy > 0) {
            std::memcpy(bk_dst, d_tmp, static_cast<std::size_t>(lc_copy) * 16U);
        }
        if (lc_copy < 32) {
            std::memset(
                bk_dst + static_cast<std::size_t>(lc_copy) * 16U,
                0,
                static_cast<std::size_t>(32 - lc_copy) * 16U
            );
        }
        if (wire_version_ == kWireVersionV73) {
            const std::size_t gu = static_cast<std::size_t>(g);
            encode_v73_ext_and_cand_feat(
                tables_,
                s,
                rules_,
                meta_,
                sh,
                bk_dst,
                lc_copy,
                ev_len,
                false,
                bf.tok_ext.ptr + gu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                bf.cand_feat.ptr + gu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                v73_shared_ptr
            );
        }
        // Wave-8.5C: populate dense [B, 32] cand_action_id_bk + pre-step opportunity flags in L1!
        i32* aid_bk_dst = bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
        for (int i = 0; i < lc_copy; ++i) {
            aid_bk_dst[i] = static_cast<i32>(static_cast<u8>(d_tmp[i * 16]));
        }
        for (int i = lc_copy; i < 32; ++i) {
            aid_bk_dst[i] = -1;
        }
        u8 has_call = 0U;
        u8 has_meld_or_kan = 0U;
        u8 has_riichi = 0U;
        u8 has_win = 0U;
        for (int i = 0; i < lc; ++i) {
            const int knd = static_cast<int>(d_tmp[i * 16 + 1]);
            if (knd >= 4 && knd <= 6) {  // Chi=4, Pon=5, OpenKan=6
                has_call = 1U;
                has_meld_or_kan = 1U;
            } else if (knd == 7 || knd == 8) {  // Ankan=7, Kakan=8
                has_meld_or_kan = 1U;
            } else if (knd == 3) {  // RiichiDiscard=3
                has_riichi = 1U;
            } else if (knd == 9 || knd == 10) {  // Ron=9, Tsumo=10
                has_win = 1U;
            }
        }
        bf.call_opp_u8.ptr[g] = has_call;
        bf.riichi_opp_u8.ptr[g] = has_riichi;
        bf.win_opp_u8.ptr[g] = has_win;

        // L1-hot G1-TV stratified capture weight matching CUDA v72_rl_ops.cu:146-150 (Chi..Kakan)!
        float tv_w = 1.0F;
        if (has_riichi != 0U) {
            tv_w += 7.0F;
        } else if (has_meld_or_kan != 0U) {
            tv_w += 5.0F;
        }
        bool opp_threat = false;
        constexpr std::size_t kTokW = static_cast<std::size_t>(kTpuTokenWidthV72);
        for (std::size_t r = 1U; r < 4U; ++r) {
            const u16* row_ptr = meta_rows + r * kTokW;
            if (row_ptr[26U] != 0U || row_ptr[33U] >= 0x3F00U) {
                opp_threat = true;
                break;
            }
        }
        if (opp_threat) {
            tv_w += 5.0F;
        }
        const int rnd_id = static_cast<int>(s.round.round);
        if (rnd_id >= 6) {
            tv_w += 5.0F;
        } else if (rnd_id >= 4) {
            const int seat_tv = static_cast<int>(s.current_player) & 3;
            const int hs_tv = s.round.score[seat_tv];
            int min_diff = 100000;
            for (int p = 0; p < 4; ++p) {
                if (p != seat_tv) {
                    const int d = std::abs(s.round.score[p] - hs_tv);
                    if (d < min_diff) {
                        min_diff = d;
                    }
                }
            }
            if (min_diff <= 40) {
                tv_w += 3.0F;
            }
        }
        if (tv_w > 8.0F) {
            tv_w = 8.0F;
        }
        // P1-06: Preserve Oorasu tv_w (6..8) on win-legal turns where winning ends in 4th
        // (cert_bottom = Match[38, 114] > 0.5 or still_4th_ends = Match[38, 116] > 0.5).
        const bool oorasu_suicide_win =
            (v72_detail::bf16_bits_to_float(meta_rows[4U * kTokW + 114U]) > 0.5F) ||
            (v72_detail::bf16_bits_to_float(meta_rows[4U * kTokW + 116U]) > 0.5F);
        if (meta_rows[0U * kTokW + 56U] != 0U) {
            if (oorasu_suicide_win) {
                tv_w = std::max(tv_w, 6.0F);
            } else {
                tv_w = 1.0F;
            }
        }
        bf.tv_weight_f32.ptr[g] = tv_w;
    }

    static void copy_encoded_lane(
        CohortBuffers& bf,
        int src_g,
        int dst_g,
        bool encode_priv,
        bool encode_belief = true
    ) noexcept {
        if (src_g == dst_g) {
            return;
        }
        const std::size_t su = static_cast<std::size_t>(src_g);
        const std::size_t du = static_cast<std::size_t>(dst_g);

        bf.actor_seat.ptr[du] = bf.actor_seat.ptr[su];
        std::memcpy(bf.scores4.ptr + du * 4U, bf.scores4.ptr + su * 4U, 4U * sizeof(i32));
        bf.game_wall_seed.ptr[du] = bf.game_wall_seed.ptr[su];
        bf.quad_gen.ptr[du] = bf.quad_gen.ptr[su];
        bf.round_key.ptr[du] = bf.round_key.ptr[su];
        bf.round_dealer.ptr[du] = bf.round_dealer.ptr[su];
        bf.init_dealer.ptr[du] = bf.init_dealer.ptr[su];
        bf.kyotaku.ptr[du] = bf.kyotaku.ptr[su];
        if (bf.packed_tok_pub) {
            std::memcpy(
                bf.tok_meta_u16.ptr + du * static_cast<std::size_t>(kTokMetaU16Elems),
                bf.tok_meta_u16.ptr + su * static_cast<std::size_t>(kTokMetaU16Elems),
                static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
            );
            std::memcpy(
                bf.tok_tile_u32.ptr + du * static_cast<std::size_t>(kTokTileU32Words),
                bf.tok_tile_u32.ptr + su * static_cast<std::size_t>(kTokTileU32Words),
                static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
            );
        } else {
            std::memcpy(
                bf.tok_pub_pad128.ptr + du * 39U * 128U,
                bf.tok_pub_pad128.ptr + su * 39U * 128U,
                39U * 128U * sizeof(u16)
            );
            if (bf.tok_pub.ptr != bf.tok_pub_pad128.ptr) {
                std::memcpy(
                    bf.tok_pub.ptr + du * static_cast<std::size_t>(kTpuTokenFloatsV72),
                    bf.tok_pub.ptr + su * static_cast<std::size_t>(kTpuTokenFloatsV72),
                    static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                );
            }
        }
        if (encode_priv) {
            std::memcpy(
                bf.priv_extra.ptr +
                    du * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                bf.priv_extra.ptr +
                    su * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72),
                static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
            );
            if (encode_belief) {
                std::memcpy(
                    bf.b1_cd1_u8.ptr + du * 4U * 37U,
                    bf.b1_cd1_u8.ptr + su * 4U * 37U,
                    4U * 37U
                );
                std::memcpy(
                    bf.b2_wait_u64.ptr + du * 3U,
                    bf.b2_wait_u64.ptr + su * 3U,
                    3U * sizeof(u64)
                );
                std::memcpy(
                    bf.b2_danger_u64.ptr + du * 3U,
                    bf.b2_danger_u64.ptr + su * 3U,
                    3U * sizeof(u64)
                );
            }
        }
        if (wire_has_tok_ext(bf.wire_version)) {
            std::memcpy(
                bf.tok_ext.ptr + du * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                bf.tok_ext.ptr + su * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
            );
        }
        if (wire_has_cand_feat(bf.wire_version)) {
            std::memcpy(
                bf.cand_feat.ptr + du * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                bf.cand_feat.ptr + su * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
            );
        }
        const std::size_t evu = static_cast<std::size_t>(bf.max_events);
        std::memcpy(bf.events_u32.ptr + du * evu, bf.events_u32.ptr + su * evu, evu * sizeof(u32));
        bf.event_lens.ptr[du] = bf.event_lens.ptr[su];

        const int lc = bf.legal_counts.ptr[su];
        bf.legal_counts.ptr[du] = lc;
        if (lc > 0) {
            std::memcpy(
                bf.scratch_desc.data() + du * 125U * 16U,
                bf.scratch_desc.data() + su * 125U * 16U,
                static_cast<std::size_t>(lc) * 16U
            );
        }
        std::memcpy(bf.desc_bk.ptr + du * 32U * 16U, bf.desc_bk.ptr + su * 32U * 16U, 32U * 16U);
        std::memcpy(
            bf.cand_action_id_bk.ptr + du * 32U,
            bf.cand_action_id_bk.ptr + su * 32U,
            32U * sizeof(i32)
        );
        bf.call_opp_u8.ptr[du] = bf.call_opp_u8.ptr[su];
        bf.riichi_opp_u8.ptr[du] = bf.riichi_opp_u8.ptr[su];
        bf.win_opp_u8.ptr[du] = bf.win_opp_u8.ptr[su];
        bf.tv_weight_f32.ptr[du] = bf.tv_weight_f32.ptr[su];
    }

    void compact_descriptors(int cohort) noexcept {
        auto& bf = bufs_[cohort];
        int running = 0;
        int written = 0;
        int overflows = 0;
        for (int g = 0; g < batch_; ++g) {
            const int lc = bf.legal_counts.ptr[g];
            if (lc <= 0) {
                bf.cand_offsets.ptr[g] = written;
                bf.legal_counts.ptr[g] = 0;
            } else if (running + lc <= bf.max_tc) {
                bf.cand_offsets.ptr[g] = written;
                const i8* src_d = bf.scratch_desc.data() + static_cast<std::size_t>(g) * 125U * 16U;
                std::memcpy(
                    bf.desc_compact.ptr + static_cast<std::size_t>(written) * 16U,
                    src_d,
                    static_cast<std::size_t>(lc) * 16U
                );
                for (int i = 0; i < lc; ++i) {
                    bf.cand_action_id.ptr[written + i] = static_cast<u8>(src_d[i * 16]);
                    bf.cand_game_id.ptr[written + i] = g;
                }
                written += lc;
                running += lc;
            } else {
                // Overflow: keep offset in [0, max_tc], clamp dropped game cleanly to 0 legal slots
                // so no caller reads OOB, and record true candidate demand in actual_tc.
                bf.cand_offsets.ptr[g] = written;
                bf.legal_counts.ptr[g] = 0;
                std::memset(bf.desc_bk.ptr + static_cast<std::size_t>(g) * 32U * 16U, 0, 32U * 16U);
                if (bf.cand_feat.ptr != nullptr) {
                    std::memset(
                        bf.cand_feat.ptr +
                            static_cast<std::size_t>(g) *
                                static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                        0,
                        static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                    );
                }
                std::fill_n(bf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U, 32U, -1);
                ++overflows;
                running += lc;
            }
        }
        bf.actual_tc = running;
        bf.overflow_count = overflows;

        // Pad all unused tail slots [written, max_tc) to sentinel game_id = batch_
        // (masked out by segment_max/sum on TPU!), clearing stale data even after overflow.
        if (written < bf.max_tc) {
            const std::size_t rem = static_cast<std::size_t>(bf.max_tc - written);
            std::memset(
                bf.desc_compact.ptr + static_cast<std::size_t>(written) * 16U,
                0,
                rem * 16U
            );
            std::memset(bf.cand_action_id.ptr + static_cast<std::size_t>(written), 0, rem);
            for (int i = written; i < bf.max_tc; ++i) {
                bf.cand_game_id.ptr[i] = batch_;
            }
        }
    }

    TableSet table_set_;
    Tables tables_;
    RuleConfig rules_;
    EngineConfig ecfg_;
    V72EncodeMeta meta_;
    int batch_ = 0;
    int num_cohorts_ = 2;
    int tc_mult_ = 16;
    u64 base_seed_ = 1ULL;
    int rank_ = 0;
    int crn_group_ = 1;
    bool fork_per_seat_draw_queues_ = true;
    bool enable_aivat_vr2_ = false;
    bool imag_deal_anti_ = false;
    bool aivat_v28_ = false;
    bool aivat_use_vgrp_ = false;
    bool emit_draw_cv37_ = false;
    int wire_version_ = kWireVersionV72;
    int max_events_ = kMaxEventsV72;
    bool packed_tok_pub_ = false;
    WorkPool pool_;
    hydra3::vgrp::H3Grp2Mlp vgrp_mlp_;
    vr2_detail::AivatV28Config aivat_v28_cfg_{};

    std::vector<std::vector<State>> states_;
    std::vector<std::vector<u64>> seeds_;
    std::vector<std::vector<u32>> deals_;
    std::vector<std::vector<u64>> game_gen_;
    std::vector<CohortBuffers> bufs_;
    std::vector<std::vector<AivatLaneState>> aivat_states_;  // [C][B * 4] when vr2 or v28 enabled
    std::vector<std::vector<float>> aivat_kyoku_accum_;  // [C][B * 4 * 20] when enable_aivat_vr2_
    std::vector<std::vector<vr2_detail::AivatScoreUtilCache>> aivat_util_cache_;
    std::vector<State> fork_snaps_;
    std::vector<u32> fork_snap_deals_;
    std::vector<i32> fork_snap_live_walls_;
    std::vector<i32> fork_snap_meta_;  // [N * 4]: (src_cohort, game_idx, tick_meta, live_wall)
    std::vector<State> imag_snaps_;
    std::vector<i32> imag_snap_meta_;  // [N * 4]: (src_cohort, game_idx, tick_meta, dealer)
    ImagDealBatch captured_imag_buf_;
    int raw_k_default_k_ = 4;
    std::vector<std::unique_ptr<RawKFlatBuffer>> raw_k_bufs_;
};

// Thin direct-pointer C++ TV Host Ring bridge (W57-2):
// Binds caller-owned pending pool and verified train/calib ring buffers ONCE (and on _grow_pool)
// so capture_uniform_direct() performs 1 direct memcpy from CohortBuffers -> pending pool slot
// (0 scratch arrays, 0 NumPy fancy-index scatters) and commit_slots_direct() performs 1 direct
// memcpy from pending pool slot -> verified ring row (0 mmap/munmap gather, 0 take_along_axis).
class TvHostRingBridge {
public:
    explicit TvHostRingBridge(const float* default_u4 = nullptr) {
        if (default_u4 != nullptr) {
            set_default_u4(default_u4);
        }
    }

    void set_default_u4(const float u4[4]) noexcept {
        for (int i = 0; i < 4; ++i) {
            default_u4_[static_cast<std::size_t>(i)] = u4[i];
        }
    }

    void unbind() noexcept {
        pool_ = TvPendingPoolPointers{};
        v_ring_ = TvVerifiedRingPointers{};
        u_ring_ = TvVerifiedRingPointers{};
        pool_bound_ = false;
        rings_bound_ = false;
    }

    void bind_pending_pool(const TvPendingPoolPointers& ptrs) {
        if (ptrs.cap <= 0 || ptrs.max_events <= 0) {
            throw std::invalid_argument(
                "TvHostRingBridge::bind_pending_pool: cap and max_events must be positive"
            );
        }
        const bool tok_ok = ptrs.packed_tok_pub
            ? (ptrs.tok_tile_u32 != nullptr && ptrs.tok_meta_u16 != nullptr)
            : (ptrs.tok_pub != nullptr);
        if (!tok_ok || ptrs.priv_extra == nullptr || ptrs.events == nullptr ||
            ptrs.event_lens == nullptr || ptrs.ch_desc == nullptr || ptrs.seat == nullptr) {
            throw std::invalid_argument(
                "TvHostRingBridge::bind_pending_pool: core pending pool pointers must not be null"
            );
        }
        if (rings_bound_ && ptrs.max_events != v_ring_.max_events) {
            throw std::invalid_argument(
                "TvHostRingBridge::bind_pending_pool: max_events mismatch with bound verified rings"
            );
        }
        if (rings_bound_ && ptrs.packed_tok_pub != v_ring_.packed_tok_pub) {
            throw std::invalid_argument(
                "TvHostRingBridge::bind_pending_pool: packed_tok_pub mismatch with bound verified "
                "rings"
            );
        }
        const std::size_t capu = static_cast<std::size_t>(ptrs.cap);
        const std::size_t evu = static_cast<std::size_t>(ptrs.max_events);
        if (ptrs.packed_tok_pub) {
            advise_hugepage(
                ptrs.tok_tile_u32,
                capu * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
            );
            advise_hugepage(
                ptrs.tok_meta_u16,
                capu * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
            );
        } else {
            advise_hugepage(
                ptrs.tok_pub,
                capu * static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
            );
        }
        advise_hugepage(
            ptrs.priv_extra,
            capu * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
        );
        advise_hugepage(ptrs.events, capu * evu * sizeof(u32));
        advise_hugepage(ptrs.event_lens, capu * sizeof(i32));
        advise_hugepage(ptrs.ch_desc, capu * 16U * sizeof(i8));
        advise_hugepage(ptrs.seat, capu * sizeof(i8));
        if (ptrs.weight != nullptr) {
            advise_hugepage(ptrs.weight, capu * sizeof(float));
        }
        if (ptrs.u4 != nullptr) {
            advise_hugepage(ptrs.u4, capu * 4U * sizeof(float));
        }
        if (ptrs.tok_ext != nullptr) {
            advise_hugepage(
                ptrs.tok_ext,
                capu * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
            );
        }
        if (ptrs.ch_cand_feat != nullptr) {
            advise_hugepage(
                ptrs.ch_cand_feat,
                capu * static_cast<std::size_t>(kTpuCandFeatColsV73) * sizeof(u16)
            );
        }
        pool_ = ptrs;
        pool_bound_ = true;
    }

    void bind_verified_rings(
        const TvVerifiedRingPointers& v_ptrs,
        const TvVerifiedRingPointers& u_ptrs,
        const float* default_u4 = nullptr
    ) {
        auto validate_ring = [](const TvVerifiedRingPointers& r, const char* tag) {
            if (r.cap <= 0 || r.max_events <= 0) {
                throw std::invalid_argument(
                    std::string("TvHostRingBridge::bind_verified_rings: ") + tag +
                    " cap and max_events must be positive"
                );
            }
            const bool tok_ok = r.packed_tok_pub
                ? (r.tok_tile_u32 != nullptr && r.tok_meta_u16 != nullptr)
                : (r.tok_pub != nullptr);
            if (!tok_ok || r.priv_extra == nullptr || r.events == nullptr ||
                r.event_lens == nullptr || r.ch_desc == nullptr) {
                throw std::invalid_argument(
                    std::string("TvHostRingBridge::bind_verified_rings: ") + tag +
                    " core ring pointers must not be null"
                );
            }
        };
        validate_ring(v_ptrs, "v_ring");
        validate_ring(u_ptrs, "u_ring");
        if (v_ptrs.max_events != u_ptrs.max_events) {
            throw std::invalid_argument(
                "TvHostRingBridge::bind_verified_rings: v_ring and u_ring max_events must match"
            );
        }
        if (v_ptrs.packed_tok_pub != u_ptrs.packed_tok_pub) {
            throw std::invalid_argument(
                "TvHostRingBridge::bind_verified_rings: v_ring and u_ring packed_tok_pub must "
                "match"
            );
        }
        if (pool_bound_ && v_ptrs.max_events != pool_.max_events) {
            throw std::invalid_argument(
                "TvHostRingBridge::bind_verified_rings: max_events mismatch with bound pending pool"
            );
        }
        if (pool_bound_ && v_ptrs.packed_tok_pub != pool_.packed_tok_pub) {
            throw std::invalid_argument(
                "TvHostRingBridge::bind_verified_rings: packed_tok_pub mismatch with bound pending "
                "pool"
            );
        }
        auto advise_ring = [](const TvVerifiedRingPointers& r) noexcept {
            const std::size_t capu = static_cast<std::size_t>(r.cap);
            const std::size_t evu = static_cast<std::size_t>(r.max_events);
            if (r.packed_tok_pub) {
                advise_hugepage(
                    r.tok_tile_u32,
                    capu * static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)
                );
                advise_hugepage(
                    r.tok_meta_u16,
                    capu * static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
                );
            } else {
                advise_hugepage(
                    r.tok_pub,
                    capu * static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16)
                );
            }
            advise_hugepage(
                r.priv_extra,
                capu * static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) *
                    sizeof(u16)
            );
            advise_hugepage(r.events, capu * evu * sizeof(u32));
            advise_hugepage(r.event_lens, capu * sizeof(i32));
            advise_hugepage(r.ch_desc, capu * 16U * sizeof(i8));
            if (r.ret != nullptr) {
                advise_hugepage(r.ret, capu * sizeof(float));
            }
            if (r.rk4 != nullptr) {
                advise_hugepage(r.rk4, capu * 16U * sizeof(float));
            }
            if (r.seat != nullptr) {
                advise_hugepage(r.seat, capu * sizeof(i8));
            }
            if (r.rank4 != nullptr) {
                advise_hugepage(r.rank4, capu * 4U * sizeof(i8));
            }
            if (r.weight != nullptr) {
                advise_hugepage(r.weight, capu * sizeof(float));
            }
            if (r.u4 != nullptr) {
                advise_hugepage(r.u4, capu * 4U * sizeof(float));
            }
            if (r.tok_ext != nullptr) {
                advise_hugepage(
                    r.tok_ext,
                    capu * static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                );
            }
            if (r.ch_cand_feat != nullptr) {
                advise_hugepage(
                    r.ch_cand_feat,
                    capu * static_cast<std::size_t>(kTpuCandFeatColsV73) * sizeof(u16)
                );
            }
        };
        advise_ring(v_ptrs);
        advise_ring(u_ptrs);
        v_ring_ = v_ptrs;
        u_ring_ = u_ptrs;
        rings_bound_ = true;
        if (default_u4 != nullptr) {
            set_default_u4(default_u4);
        }
    }

    // Direct 1-copy capture from MahCuTpuPool::buffers(cohort) -> bound pending pool slots.
    // `run_copy(n_sel, do_copy)` allows Python bindings to keep the GIL held for small captures
    // (avoiding GIL-hijack stalls from background H2D threads) while releasing it for large batches.
    template <typename CopyRunner>
    [[nodiscard]] int capture_direct_with_runner(
        const MahCuTpuPool& pool,
        const TvDirectCaptureArgs& args,
        CopyRunner&& run_copy
    ) const {
        if (!pool_bound_) {
            throw std::logic_error(
                "TvHostRingBridge::capture_direct: pending pool must be bound first"
            );
        }
        const CohortBuffers& bf = pool.buffers(args.cohort);
        if (pool_.packed_tok_pub && !bf.packed_tok_pub) {
            throw std::invalid_argument(
                "TvHostRingBridge::capture_direct: packed pending pool requires "
                "packed_tok_pub=true MahCuTpuPool"
            );
        }
        const int batch = pool.batch_per_cohort();
        if (pool.max_events() != pool_.max_events) {
            throw std::invalid_argument(
                "TvHostRingBridge::capture_direct: pool max_events does not match bound pending "
                "pool"
            );
        }
        if (args.ch_local == nullptr) {
            throw std::invalid_argument(
                "TvHostRingBridge::capture_direct: ch_local must not be null"
            );
        }
        if (args.n_free_avail < 0) {
            throw std::invalid_argument(
                "TvHostRingBridge::capture_direct: n_free_avail must be non-negative"
            );
        }
        if (args.n_free_avail > 0 && args.free_slots == nullptr) {
            throw std::invalid_argument(
                "TvHostRingBridge::capture_direct: free_slots must not be null when n_free_avail > "
                "0"
            );
        }
        if (args.out_gids == nullptr || args.out_used_slots == nullptr) {
            throw std::invalid_argument(
                "TvHostRingBridge::capture_direct: out_gids and out_used_slots must not be null"
            );
        }

        const int base = args.cohort * batch;
        const int ho_mode = MahCuTpuPool::tv_heldout_mode(args.crn_group, args.total_lanes);

        // Pass 1: exact selection into small stack buffer (atomic -1 return on slot exhaustion).
        constexpr int kStackCap = 1024;
        int stack_g[kStackCap];
        float stack_w[kStackCap];
        std::vector<int> heap_g;
        std::vector<float> heap_w;
        int* sel_g = stack_g;
        float* sel_w = stack_w;
        if (batch > kStackCap) {
            heap_g.resize(static_cast<std::size_t>(batch));
            heap_w.resize(static_cast<std::size_t>(batch));
            sel_g = heap_g.data();
            sel_w = heap_w.data();
        }

        int n_sel = 0;
        for (int g = 0; g < batch; ++g) {
            float lane_w = 1.0F;
            if (MahCuTpuPool::tv_lane_selected(
                    bf,
                    g,
                    base,
                    ho_mode,
                    args.c_tv,
                    args.p_calib,
                    args.step_seed,
                    args.hero_mask,
                    args.uniform_train,
                    &lane_w
                )) {
                sel_g[n_sel] = g;
                sel_w[n_sel] = lane_w;
                ++n_sel;
            }
        }
        if (n_sel == 0) {
            return 0;
        }
        if (n_sel > args.n_free_avail) {
            return -1;
        }
        if (args.out_cap >= 0 && n_sel > args.out_cap) {
            throw std::length_error(
                "TvHostRingBridge::capture_direct: out_gids/out_used_slots capacity exceeded"
            );
        }

        // Pass 2: direct 1-copy bf.* -> pool_*[slot] (0 intermediate scratch buffers).
        const bool has_ext = wire_has_tok_ext(pool.wire_version());
        const bool has_cf = wire_has_cand_feat(pool.wire_version());
        const std::size_t evu = static_cast<std::size_t>(pool_.max_events);
        constexpr std::size_t kTokFloats = static_cast<std::size_t>(kTpuTokenFloatsV72);
        constexpr std::size_t kPrivFloats =
            static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
        constexpr std::size_t kExtFloats = static_cast<std::size_t>(kTpuTokExtFloatsV73);
        constexpr std::size_t kCfCols = static_cast<std::size_t>(kTpuCandFeatColsV73);

        auto do_copy = [&]() {
            for (int k = 0; k < n_sel; ++k) {
                const int g = sel_g[k];
                const int slot_pos = args.pop_from_back ? (args.n_free_avail - 1 - k) : k;
                const i32 slot = args.free_slots[slot_pos];
                if (slot < 0 || slot >= pool_.cap) {
                    throw std::out_of_range(
                        "TvHostRingBridge::capture_direct: free_slots entry out of [0, pool_cap)"
                    );
                }
                const int ch = static_cast<int>(args.ch_local[g]);
                if (ch < 0 || ch >= 32) {
                    throw std::out_of_range(
                        "TvHostRingBridge::capture_direct: ch_local[g] must be in [0, 32)"
                    );
                }
                const std::size_t gu = static_cast<std::size_t>(g);
                const std::size_t su = static_cast<std::size_t>(slot);
                const std::size_t chu = static_cast<std::size_t>(ch);

                if (pool_.packed_tok_pub) {
                    copy_packed_row_256b<static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)>(
                        pool_.tok_tile_u32 + su * static_cast<std::size_t>(kTokTileU32Words),
                        bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words)
                    );
                    copy_packed_row_256b<static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)>(
                        pool_.tok_meta_u16 + su * static_cast<std::size_t>(kTokMetaU16Elems),
                        bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems)
                    );
                } else if (bf.packed_tok_pub) {
                    unpack_actor_tokens_v72_packed_ref(
                        bf.tok_tile_u32.ptr + gu * static_cast<std::size_t>(kTokTileU32Words),
                        bf.tok_meta_u16.ptr + gu * static_cast<std::size_t>(kTokMetaU16Elems),
                        pool_.tok_pub + su * kTokFloats,
                        false
                    );
                } else {
                    std::memcpy(
                        pool_.tok_pub + su * kTokFloats,
                        bf.tok_pub.ptr + gu * kTokFloats,
                        kTokFloats * sizeof(u16)
                    );
                }
                std::memcpy(
                    pool_.priv_extra + su * kPrivFloats,
                    bf.priv_extra.ptr + gu * kPrivFloats,
                    kPrivFloats * sizeof(u16)
                );
                std::memcpy(
                    pool_.events + su * evu,
                    bf.events_u32.ptr + gu * evu,
                    evu * sizeof(u32)
                );
                pool_.event_lens[su] = bf.event_lens.ptr[gu];
                std::memcpy(pool_.ch_desc + su * 16U, bf.desc_bk.ptr + (gu * 32U + chu) * 16U, 16U);
                const i8 seat_i8 = static_cast<i8>(bf.actor_seat.ptr[gu]);
                pool_.seat[su] = seat_i8;
                if (pool_.weight != nullptr) {
                    pool_.weight[su] = sel_w[k];
                }
                if (pool_.u4 != nullptr) {
                    if (args.u4_act != nullptr) {
                        std::memcpy(pool_.u4 + su * 4U, args.u4_act + gu * 4U, 4U * sizeof(float));
                    } else if (
                        args.u4_seat_prof != nullptr && args.mu_u4_table != nullptr && args.mu_k > 0
                    ) {
                        const int seat_mod = static_cast<int>(seat_i8) & 3;
                        const int prof = static_cast<int>(
                            args.u4_seat_prof[gu * 4U + static_cast<std::size_t>(seat_mod)]
                        );
                        if (prof < 0 || prof >= args.mu_k) {
                            throw std::out_of_range(
                                "TvHostRingBridge::capture_direct: u4_seat_prof out of [0, mu_k)"
                            );
                        }
                        std::memcpy(
                            pool_.u4 + su * 4U,
                            args.mu_u4_table + static_cast<std::size_t>(prof) * 4U,
                            4U * sizeof(float)
                        );
                    } else {
                        std::memcpy(pool_.u4 + su * 4U, default_u4_.data(), 4U * sizeof(float));
                    }
                }
                if (pool_.tok_ext != nullptr) {
                    if (has_ext && bf.tok_ext.ptr != nullptr) {
                        std::memcpy(
                            pool_.tok_ext + su * kExtFloats,
                            bf.tok_ext.ptr + gu * kExtFloats,
                            kExtFloats * sizeof(u16)
                        );
                    } else {
                        std::memset(pool_.tok_ext + su * kExtFloats, 0, kExtFloats * sizeof(u16));
                    }
                }
                if (pool_.ch_cand_feat != nullptr) {
                    if (has_cf && bf.cand_feat.ptr != nullptr) {
                        std::memcpy(
                            pool_.ch_cand_feat + su * kCfCols,
                            bf.cand_feat.ptr + (gu * 32U + chu) * kCfCols,
                            kCfCols * sizeof(u16)
                        );
                    } else {
                        std::memset(pool_.ch_cand_feat + su * kCfCols, 0, kCfCols * sizeof(u16));
                    }
                }
                args.out_gids[k] = static_cast<i32>(g);
                args.out_used_slots[k] = slot;
            }
        };
        run_copy(n_sel, do_copy);
        return n_sel;
    }

    // Direct 1-copy capture from MahCuTpuPool::buffers(cohort) -> bound pending pool slots.
    // Returns number of captured lanes `n_sel >= 0`, or `-1` (with ZERO pool mutations) if
    // `n_sel > args.n_free_avail` so the caller can grow + rebind the pending pool and retry.
    [[nodiscard]] int capture_direct(
        const MahCuTpuPool& pool,
        const TvDirectCaptureArgs& args
    ) const {
        return capture_direct_with_runner(pool, args, [](int, auto&& do_copy) {
            do_copy();
        });
    }

    [[nodiscard]] int capture_uniform_direct(
        const MahCuTpuPool& pool,
        TvDirectCaptureArgs args
    ) const {
        args.uniform_train = true;
        return capture_direct(pool, args);
    }

    // Direct 1-copy commit from pending pool slots -> verified train (v_*) or calib (u_*) ring.
    // Supports explicit `dst_indices[n_rows]` OR sequential ring wrap via `dst_indices == nullptr`
    // and `dst_start_ptr >= 0` (matching _write_ring_batch wrap-around semantics identically).
    // Returns number of rows actually written into the destination ring.
    int commit_slots_direct(
        const i32* src_slots,
        const i32* dst_indices,
        int n_rows,
        bool to_calib,
        const i8* rank4_per_row,
        int dst_start_ptr = -1
    ) const {
        if (n_rows < 0) {
            throw std::invalid_argument(
                "TvHostRingBridge::commit_slots_direct: n_rows must be non-negative"
            );
        }
        if (n_rows == 0) {
            return 0;
        }
        if (!pool_bound_ || !rings_bound_) {
            throw std::logic_error(
                "TvHostRingBridge::commit_slots_direct: pending pool and verified rings must be "
                "bound first"
            );
        }
        if (src_slots == nullptr || rank4_per_row == nullptr) {
            throw std::invalid_argument(
                "TvHostRingBridge::commit_slots_direct: src_slots and rank4_per_row must not be "
                "null"
            );
        }
        if (dst_indices == nullptr && dst_start_ptr < 0) {
            throw std::invalid_argument(
                "TvHostRingBridge::commit_slots_direct: dst_indices or non-negative dst_start_ptr "
                "is required"
            );
        }

        const TvVerifiedRingPointers& dst = to_calib ? u_ring_ : v_ring_;
        if (dst.packed_tok_pub != pool_.packed_tok_pub) {
            throw std::logic_error(
                "TvHostRingBridge::commit_slots_direct: packed_tok_pub mismatch between pending "
                "pool and verified ring"
            );
        }
        const int k_begin = (dst_indices == nullptr && n_rows > dst.cap) ? (n_rows - dst.cap) : 0;
        const std::size_t evu = static_cast<std::size_t>(dst.max_events);
        constexpr std::size_t kTokFloats = static_cast<std::size_t>(kTpuTokenFloatsV72);
        constexpr std::size_t kPrivFloats =
            static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72);
        constexpr std::size_t kExtFloats = static_cast<std::size_t>(kTpuTokExtFloatsV73);
        constexpr std::size_t kCfCols = static_cast<std::size_t>(kTpuCandFeatColsV73);

        for (int k = k_begin; k < n_rows; ++k) {
            const i32 s = src_slots[k];
            if (s < 0 || s >= pool_.cap) {
                throw std::out_of_range(
                    "TvHostRingBridge::commit_slots_direct: src_slots entry out of [0, pool_cap)"
                );
            }
            const i32 d = (dst_indices != nullptr)
                ? dst_indices[k]
                : static_cast<i32>(
                      (static_cast<std::int64_t>(dst_start_ptr) + static_cast<std::int64_t>(k)) %
                      static_cast<std::int64_t>(dst.cap)
                  );
            if (d < 0 || d >= dst.cap) {
                throw std::out_of_range(
                    "TvHostRingBridge::commit_slots_direct: dst index out of [0, ring_cap)"
                );
            }
            const std::size_t su = static_cast<std::size_t>(s);
            const std::size_t du = static_cast<std::size_t>(d);

            if (dst.packed_tok_pub) {
                copy_packed_row_256b<static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32)>(
                    dst.tok_tile_u32 + du * static_cast<std::size_t>(kTokTileU32Words),
                    pool_.tok_tile_u32 + su * static_cast<std::size_t>(kTokTileU32Words)
                );
                copy_packed_row_256b<static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)>(
                    dst.tok_meta_u16 + du * static_cast<std::size_t>(kTokMetaU16Elems),
                    pool_.tok_meta_u16 + su * static_cast<std::size_t>(kTokMetaU16Elems)
                );
            } else {
                std::memcpy(
                    dst.tok_pub + du * kTokFloats,
                    pool_.tok_pub + su * kTokFloats,
                    kTokFloats * sizeof(u16)
                );
            }
            std::memcpy(
                dst.priv_extra + du * kPrivFloats,
                pool_.priv_extra + su * kPrivFloats,
                kPrivFloats * sizeof(u16)
            );
            std::memcpy(dst.events + du * evu, pool_.events + su * evu, evu * sizeof(u32));
            dst.event_lens[du] = pool_.event_lens[su];
            std::memcpy(dst.ch_desc + du * 16U, pool_.ch_desc + su * 16U, 16U);

            if (dst.tok_ext != nullptr) {
                if (pool_.tok_ext != nullptr) {
                    std::memcpy(
                        dst.tok_ext + du * kExtFloats,
                        pool_.tok_ext + su * kExtFloats,
                        kExtFloats * sizeof(u16)
                    );
                } else {
                    std::memset(dst.tok_ext + du * kExtFloats, 0, kExtFloats * sizeof(u16));
                }
            }
            if (dst.ch_cand_feat != nullptr) {
                if (pool_.ch_cand_feat != nullptr) {
                    std::memcpy(
                        dst.ch_cand_feat + du * kCfCols,
                        pool_.ch_cand_feat + su * kCfCols,
                        kCfCols * sizeof(u16)
                    );
                } else {
                    std::memset(dst.ch_cand_feat + du * kCfCols, 0, kCfCols * sizeof(u16));
                }
            }

            const i8 seat_raw = pool_.seat[su];
            if (dst.seat != nullptr) {
                dst.seat[du] = seat_raw;
            }
            if (dst.weight != nullptr) {
                dst.weight[du] = (pool_.weight != nullptr) ? pool_.weight[su] : 1.0F;
            }

            const i8* r4 = rank4_per_row + static_cast<std::size_t>(k) * 4U;
            if (dst.rank4 != nullptr) {
                std::memcpy(dst.rank4 + du * 4U, r4, 4U);
            }

            const int seat = static_cast<int>(seat_raw) & 3;
            int rel_r[4];
            for (int j = 0; j < 4; ++j) {
                rel_r[j] = std::clamp<int>(static_cast<int>(r4[(seat + j) & 3]), 0, 3);
            }
            if (dst.rk4 != nullptr) {
                float* rk_dst = dst.rk4 + du * 16U;
                std::memset(rk_dst, 0, 16U * sizeof(float));
                for (int j = 0; j < 4; ++j) {
                    rk_dst[j * 4 + rel_r[j]] = 1.0F;
                }
            }
            if (pool_.u4 != nullptr && dst.u4 != nullptr) {
                const float* u4_row = pool_.u4 + su * 4U;
                std::memcpy(dst.u4 + du * 4U, u4_row, 4U * sizeof(float));
                if (dst.ret != nullptr) {
                    dst.ret[du] = u4_row[rel_r[0]];
                }
            } else {
                if (dst.u4 != nullptr) {
                    std::memcpy(dst.u4 + du * 4U, default_u4_.data(), 4U * sizeof(float));
                }
                if (dst.ret != nullptr) {
                    dst.ret[du] = default_u4_[static_cast<std::size_t>(rel_r[0])];
                }
            }
        }
        return n_rows - k_begin;
    }

    [[nodiscard]] int pool_cap() const noexcept {
        return pool_.cap;
    }

    [[nodiscard]] int v_cap() const noexcept {
        return v_ring_.cap;
    }

    [[nodiscard]] int u_cap() const noexcept {
        return u_ring_.cap;
    }

    [[nodiscard]] int max_events() const noexcept {
        return pool_bound_ ? pool_.max_events : (rings_bound_ ? v_ring_.max_events : 0);
    }

    [[nodiscard]] bool is_pool_bound() const noexcept {
        return pool_bound_;
    }

    [[nodiscard]] bool is_rings_bound() const noexcept {
        return rings_bound_;
    }

    [[nodiscard]] bool is_packed_tok_pub() const noexcept {
        return pool_bound_ ? pool_.packed_tok_pub : (rings_bound_ && v_ring_.packed_tok_pub);
    }

private:
    TvPendingPoolPointers pool_{};
    TvVerifiedRingPointers v_ring_{};
    TvVerifiedRingPointers u_ring_{};
    bool pool_bound_ = false;
    bool rings_bound_ = false;
    std::array<float, 4> default_u4_ = {
        hydra3::vgrp::kDefaultPayoffPl120[0],
        hydra3::vgrp::kDefaultPayoffPl120[1],
        hydra3::vgrp::kDefaultPayoffPl120[2],
        hydra3::vgrp::kDefaultPayoffPl120[3]
    };
};

}  // namespace hydra3::tpu_host
