// Hydra3 v7.2 lossless [39, 128] public wire, strictly public 4-byte
// PublicEventV72[<=72] buffer (ZERO PASS_call leakage), stem-privileged
// [39, 144] critic extension (unordered wall bag only), and Ryuuiisou-guarded
// 6x S_3 suit-permutation helpers.
// Canonical contract: v7/v7.2/plan/HYDRA3_V72_MASTER_PLAN.md (§2.1).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "mahcu/common.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/state.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire.hpp"
#include "mahcu/token_wire_v71.hpp"
#include "mahcu/unseen_pool.hpp"
#include "mahcu/v72_wire_features_v2.hpp"

namespace mahcu {

inline constexpr int kWireVersionV72 = 6;
inline constexpr int kTokenCountV72 = 39;
inline constexpr int kTokenWidthV72 = 128;
inline constexpr int kTokenFloatsV72 = kTokenCountV72 * kTokenWidthV72;
inline constexpr int kPrivExtraColsV72 = 16;
inline constexpr int kPrivTokenWidthV72 = kTokenWidthV72 + kPrivExtraColsV72;  // 144
inline constexpr int kPrivTokenFloatsV72 = kTokenCountV72 * kPrivTokenWidthV72;
inline constexpr int kMaxEventsV72 = 72;
inline constexpr int kWireVersionV73 = 7;
inline constexpr int kMaxEventsV73 = 96;
inline constexpr int kTokExtColsV73 = 16;
inline constexpr int kCandFeatColsV73 = 16;
inline constexpr int kLambdaChoicesV72 = 5;

inline constexpr float kLambdaGridV72[kLambdaChoicesV72] = {2.5F, 7.4F, 8.5F, 10.0F, 12.0F};

// Exact 6 permutations of the 3 numbered suits {Man=0, Pin=1, Sou=2}.
inline constexpr int kS3SuitPerm[6][3] = {
    {0, 1, 2},
    {1, 0, 2},
    {0, 2, 1},
    {2, 1, 0},
    {1, 2, 0},
    {2, 0, 1},
};

// Public event kinds (NEVER contains PASS_call — zero hidden-hand leakage!).
inline constexpr u32 kPubEvPad = 0U;
inline constexpr u32 kPubEvDiscTed = 1U;
inline constexpr u32 kPubEvDiscTsumo = 2U;
inline constexpr u32 kPubEvChi = 3U;
inline constexpr u32 kPubEvPon = 4U;
inline constexpr u32 kPubEvDaiminkan = 5U;
inline constexpr u32 kPubEvKakan = 6U;
inline constexpr u32 kPubEvAnkan = 7U;
inline constexpr u32 kPubEvRiichi = 8U;
inline constexpr u32 kPubEvDoraReveal = 9U;
inline constexpr int kPubEvKindCount = 10;

struct alignas(4) PublicEventV72 {
    u32 rel_seat : 2;  // 0=hero, 1=shimo, 2=toimen, 3=kami
    u32 kind : 4;  // kPubEv* (0..9, NEVER PASS_call)
    u32 tile37 : 6;  // 0..33 face, 34=0m, 35=0p, 36=0s
    u32 post_riichi : 1;  // any seat already in Riichi when event occurred
    u32 turn_bucket : 3;  // floor(turn / 3), clamped [0..7]
    u32 meld_tile_lo : 6;  // lowest face of called meld (for Chi/Pon/Kan), 0 otherwise
    u32 reserved : 10;  // zero-initialized
};

static_assert(sizeof(PublicEventV72) == 4U, "PublicEventV72 must be 4 bytes");

struct V72EncodeMeta {
    RuleMeta rule_meta{};
    int lambda_id{2};  // index into kLambdaGridV72 (default 2 -> 8.5)
    float lambda_val{8.5F};
    // ADR-V72-038 (VR-1B): strip face-down ura-dora & unify live+dead wall into unseen pool U.
    bool privq_factorization_a{false};
};

namespace v72_detail {

MAHCU_HD inline bool is_green_face(int f) noexcept {
    // Ryuuiisou green tiles: 2s(19), 3s(20), 4s(21), 6s(23), 8s(25), Hatsu(32).
    return f == 19 || f == 20 || f == 21 || f == 23 || f == 25 || f == 32;
}

MAHCU_HD inline int permute_face_s3(int face, int perm_id) noexcept {
    if (face < 0 || face >= 27 || perm_id <= 0 || perm_id >= 6) {
        return face;
    }
    const int s = face / 9;
    const int r = face % 9;
    return kS3SuitPerm[perm_id][s] * 9 + r;
}

MAHCU_HD inline int permute_tile37_s3(int tile37, int perm_id) noexcept {
    if (perm_id <= 0 || perm_id >= 6) {
        return tile37;
    }
    if (tile37 >= 0 && tile37 < 27) {
        return permute_face_s3(tile37, perm_id);
    }
    if (tile37 >= 34 && tile37 <= 36) {
        return 34 + kS3SuitPerm[perm_id][tile37 - 34];
    }
    return tile37;
}

MAHCU_HD inline PublicEventV72 make_pub_event(
    u32 rel_seat,
    u32 kind,
    u32 tile37,
    u32 post_riichi,
    u32 turn_bucket,
    u32 meld_tile_lo
) noexcept {
    PublicEventV72 ev{};
    ev.rel_seat = rel_seat & 3U;
    ev.kind = kind & 15U;
    ev.tile37 = tile37 & 63U;
    ev.post_riichi = post_riichi & 1U;
    ev.turn_bucket = turn_bucket & 7U;
    ev.meld_tile_lo = meld_tile_lo & 63U;
    ev.reserved = 0U;
    return ev;
}

MAHCU_HD inline int dora_next_face(int ind_face) noexcept {
    if (ind_face < 0 || ind_face >= kTileTypes) {
        return 0;
    }
    if (ind_face < 27) {
        return (ind_face / 9) * 9 + ((ind_face % 9) + 1) % 9;
    }
    if (ind_face < 31) {
        return 27 + ((ind_face - 27 + 1) % 4);
    }
    return 31 + ((ind_face - 31 + 1) % 3);
}

MAHCU_HD inline float bf16_bits_to_float(u16 b) noexcept {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(static_cast<u32>(b) << 16U);
#else
    const u32 bits = static_cast<u32>(b) << 16U;
    float out = 0.0F;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

MAHCU_HD inline int popcnt64_v72(u64 x) noexcept {
#if defined(__CUDA_ARCH__)
    return __popcll(static_cast<unsigned long long>(x));
#else
    return __builtin_popcountll(static_cast<unsigned long long>(x));
#endif
}

MAHCU_HD inline int ceil100(int x) noexcept {
    return ((x + 99) / 100) * 100;
}

// Discrete Riichi Mahjong score thresholds grade in {0..13}.
// Written as an unrolled immediate comparison ladder so nvcc keeps STACK: 0 (no local array spill).
MAHCU_HD inline int ron_pass_grade(int req, bool is_dealer) noexcept {
    if (req <= 0) {
        return 0;
    }
    if (is_dealer) {
        if (req <= 1500) {
            return 1;
        }
        if (req <= 2900) {
            return 2;
        }
        if (req <= 4800) {
            return 3;
        }
        if (req <= 5800) {
            return 4;
        }
        if (req <= 7700) {
            return 5;
        }
        if (req <= 9600) {
            return 6;
        }
        if (req <= 12000) {
            return 7;
        }
        if (req <= 18000) {
            return 8;
        }
        if (req <= 24000) {
            return 9;
        }
        if (req <= 36000) {
            return 10;
        }
        if (req <= 48000) {
            return 11;
        }
        if (req <= 96000) {
            return 12;
        }
        return 13;
    }
    if (req <= 1000) {
        return 1;
    }
    if (req <= 2000) {
        return 2;
    }
    if (req <= 3200) {
        return 3;
    }
    if (req <= 3900) {
        return 4;
    }
    if (req <= 5200) {
        return 5;
    }
    if (req <= 6400) {
        return 6;
    }
    if (req <= 8000) {
        return 7;
    }
    if (req <= 12000) {
        return 8;
    }
    if (req <= 16000) {
        return 9;
    }
    if (req <= 24000) {
        return 10;
    }
    if (req <= 32000) {
        return 11;
    }
    if (req <= 64000) {
        return 12;
    }
    return 13;
}

MAHCU_HD inline int tsumo_net_swing(
    int basic_pts,
    bool is_dealer_w,
    bool is_dealer_o,
    int kyotaku,
    int honba
) noexcept {
    const int c1 = ceil100(basic_pts);
    const int c2 = ceil100(2 * basic_pts);
    const int base = is_dealer_w ? (4 * c2) : (is_dealer_o ? (2 * c2 + 2 * c1) : (c2 + 3 * c1));
    return base + kyotaku * 1000 + 400 * honba;
}

MAHCU_HD inline int tsumo_pass_grade(
    int gap,
    bool is_dealer_w,
    bool is_dealer_o,
    int kyotaku,
    int honba
) noexcept {
    if (gap <= 0) {
        return 0;
    }
    const int need = gap - kyotaku * 1000 - 400 * honba;
    if (is_dealer_w) {
        if (need <= 2000)
            return 1;
        if (need <= 4000)
            return 2;
        if (need <= 6400)
            return 3;
        if (need <= 8000)
            return 4;
        if (need <= 10400)
            return 5;
        if (need <= 12800)
            return 6;
        if (need <= 16000)
            return 7;
        if (need <= 24000)
            return 8;
        if (need <= 32000)
            return 9;
        if (need <= 48000)
            return 10;
        if (need <= 64000)
            return 11;
        if (need <= 128000)
            return 12;
        return 13;
    }
    if (is_dealer_o) {
        if (need <= 1600)
            return 1;
        if (need <= 3000)
            return 2;
        if (need <= 4800)
            return 3;
        if (need <= 6000)
            return 4;
        if (need <= 7800)
            return 5;
        if (need <= 9600)
            return 6;
        if (need <= 12000)
            return 7;
        if (need <= 18000)
            return 8;
        if (need <= 24000)
            return 9;
        if (need <= 36000)
            return 10;
        if (need <= 48000)
            return 11;
        if (need <= 96000)
            return 12;
        return 13;
    }
    if (need <= 1400)
        return 1;
    if (need <= 2500)
        return 2;
    if (need <= 4000)
        return 3;
    if (need <= 5000)
        return 4;
    if (need <= 6500)
        return 5;
    if (need <= 8000)
        return 6;
    if (need <= 10000)
        return 7;
    if (need <= 15000)
        return 8;
    if (need <= 20000)
        return 9;
    if (need <= 30000)
        return 10;
    if (need <= 40000)
        return 11;
    if (need <= 80000)
        return 12;
    return 13;
}

struct ScoreLadderGrades {
    int by_direct_ron = 0;
    int by_other_ron = 0;
    int by_tsumo = 0;
    int passed_by_ron = 0;
    int passed_by_tsumo = 0;
};

MAHCU_HD inline ScoreLadderGrades compute_score_ladder(
    const i32 score[kPlayers],
    const i8 init_wind[kPlayers],
    int dealer,
    int kyotaku,
    int honba,
    int hero,
    int op
) noexcept {
    ScoreLadderGrades g{};
    const int s_hero = static_cast<int>(score[hero]) * 100;
    const int s_op = static_cast<int>(score[op]) * 100;
    const bool d_hero = (hero == dealer);
    const bool d_op = (op == dealer);

    const int tb_ho = (init_wind[hero] < init_wind[op]) ? 0 : 100;
    const int gap_ho = s_op - s_hero + tb_ho;
    if (gap_ho > 0) {
        const int rem_dir = gap_ho - kyotaku * 1000 - 2 * honba * 300;
        const int req_dir = (rem_dir > 0) ? ((rem_dir + 1) / 2) : 1;
        g.by_direct_ron = ron_pass_grade(req_dir, d_hero);

        const int rem_oth = gap_ho - kyotaku * 1000 - honba * 300;
        const int req_oth = (rem_oth > 0) ? rem_oth : 1;
        g.by_other_ron = ron_pass_grade(req_oth, d_hero);

        g.by_tsumo = tsumo_pass_grade(gap_ho, d_hero, d_op, kyotaku, honba);
    }

    const int tb_oh = (init_wind[op] < init_wind[hero]) ? 0 : 100;
    const int gap_oh = s_hero - s_op + tb_oh;
    if (gap_oh > 0) {
        const int rem_oth_oh = gap_oh - kyotaku * 1000 - honba * 300;
        const int req_oth_oh = (rem_oth_oh > 0) ? rem_oth_oh : 1;
        g.passed_by_ron = ron_pass_grade(req_oth_oh, d_op);
        g.passed_by_tsumo = tsumo_pass_grade(gap_oh, d_op, d_hero, kyotaku, honba);
    }
    return g;
}

MAHCU_HD inline int seat_rank_exact(
    const i32 score[kPlayers],
    const i8 init_wind[kPlayers],
    int seat
) noexcept {
    int r = 0;
    const i32 s_me = score[seat];
    const i8 w_me = init_wind[seat];
    for (int q = 0; q < kPlayers; ++q) {
        if (q == seat) {
            continue;
        }
        const i32 s_q = score[q];
        const i8 w_q = init_wind[q];
        if (s_q > s_me || (s_q == s_me && (w_q < w_me || (w_q == w_me && q < seat)))) {
            ++r;
        }
    }
    return r;
}

// Zero-stack exact equivalent of `config.enable_pao && pao_info(state, actor, config).active`
// operating strictly on a player's 4 meld words (shared by CPU, CUDA State, and CUDA FastBatch).
MAHCU_HD inline bool v72_pao_active_from_melds(
    const u16* melds,
    int meld_count,
    const RuleConfig& config
) noexcept {
    if (!config.enable_pao) {
        return false;
    }
    u32 dragon_mask = 0U;
    u32 wind_mask = 0U;
    int last_dragon_slot = -1;
    int last_wind_slot = -1;
    int kan_count = 0;
    int last_kan_slot = -1;
    for (int slot = 0; slot < kMaxMelds; ++slot) {
        if (slot >= meld_count) {
            break;
        }
        const u16 meld = melds[slot];
        if (meld_is_empty(meld)) {
            continue;
        }
        const int target = meld_target_type(meld);
        if (target >= 31 && target <= 33) {
            dragon_mask |= 1U << static_cast<u32>(target - 31);
            last_dragon_slot = slot;
        } else if (target >= 27 && target <= 30) {
            wind_mask |= 1U << static_cast<u32>(target - 27);
            last_wind_slot = slot;
        }
        if (meld_is_kan(meld)) {
            ++kan_count;
            last_kan_slot = slot;
        }
    }
    const bool big_three_dragons = (dragon_mask == 7U);
    const bool big_four_winds = (wind_mask == 15U);
    const bool four_kans = config.enable_suukantsu_pao && (kan_count == kMaxMelds);
    int last_index = -1;
    if (big_three_dragons) {
        last_index = last_dragon_slot;
    } else if (big_four_winds) {
        last_index = last_wind_slot;
    } else if (four_kans) {
        last_index = last_kan_slot;
    }
    if (last_index < 0) {
        return false;
    }
    const u16 confirming = melds[last_index];
    const int act = meld_action(confirming);
    const int src = meld_src(confirming);
    return act == kActionPon || act == kActionPonRed || act == kActionOpenKan ||
        (is_self_kan_action(act) && src != 0);
}

// Zero-stack 34-bit Kokushi wait mask from SWAR-packed 13-tile concealed hand words.
MAHCU_HD inline u64 v72_kokushi_wait_mask(u32 hm, u32 hp, u32 hs, u32 hz) noexcept {
    if (!swar::fast_kokushi_candidate(hm, hp, hs)) {
        return 0ULL;
    }
    int present = 0;
    int pairs = 0;
    int total = 0;
    int missing_face = -1;
    auto acc = [&](u32 c, int face) {
        total += static_cast<int>(c);
        if (c > 0U) {
            ++present;
            if (c == 2U) {
                ++pairs;
            }
        } else {
            missing_face = face;
        }
    };
    acc(hm & 7U, 0);
    acc((hm >> 24U) & 7U, 8);
    acc(hp & 7U, 9);
    acc((hp >> 24U) & 7U, 17);
    acc(hs & 7U, 18);
    acc((hs >> 24U) & 7U, 26);
    acc(hz & 7U, 27);
    acc((hz >> 3U) & 7U, 28);
    acc((hz >> 6U) & 7U, 29);
    acc((hz >> 9U) & 7U, 30);
    acc((hz >> 12U) & 7U, 31);
    acc((hz >> 15U) & 7U, 32);
    acc((hz >> 18U) & 7U, 33);
    if (total != 13) {
        return 0ULL;
    }
    if (present == 13) {
        return (1ULL << 0U) | (1ULL << 8U) | (1ULL << 9U) | (1ULL << 17U) | (1ULL << 18U) |
            (1ULL << 26U) | (0x7FULL << 27U);
    }
    if (present == 12 && pairs == 1 && missing_face >= 0) {
        return 1ULL << static_cast<u32>(missing_face);
    }
    return 0ULL;
}

// Exact 34-bit structural wait mask for a (3n+1)-tile red-aware hand (standard + chiitoi + kokushi).
MAHCU_HD inline u64 v72_wait_mask_13(
    const Tables& tables,
    const i8 hand37_13[kTileTypesWithRed],
    int meld_count
) noexcept {
    u32 hm = 0U;
    u32 hp = 0U;
    u32 hs = 0U;
    u32 hz = 0U;
    int tot = 0;
    if (!swar::pack_hand37(hand37_13, hm, hp, hs, hz, tot)) {
        return 0ULL;
    }
    if (tot != 1 && tot != 4 && tot != 7 && tot != 10 && tot != 13) {
        return 0ULL;
    }
    u64 wm = swar::fast_can_win_mask(tables, hm, hp, hs, hz);
    if (meld_count == 0) {
        wm |= v72_kokushi_wait_mask(hm, hp, hs, hz);
    }
    return wm;
}

// Adds a player's melds (Chi=+1 each, Pon=+3, Open/Added/Closed Kan=+4) into face34[34].
MAHCU_HD inline void v72_add_melds_face34(
    const u16* melds,
    int meld_count,
    int face34[kTileTypes]
) noexcept {
    for (int m = 0; m < kMaxMelds; ++m) {
        if (m >= meld_count) {
            break;
        }
        const u16 mw = melds[m];
        if (meld_is_empty(mw)) {
            continue;
        }
        const int tf = meld_target_type(mw);
        if (meld_is_chi(mw)) {
            const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
            ++face34[lo];
            ++face34[lo + 1];
            ++face34[lo + 2];
        } else if (tf >= 0 && tf < kTileTypes) {
            face34[tf] += meld_is_kan(mw) ? 4 : 3;
        }
    }
}

}  // namespace v72_detail

// Strictly public Ryuuiisou Guard (§2.4.5, B-2c): before applying any S_3
// permutation moving Souzu, inspect ONLY hero's hand + public melds + public
// rivers (NEVER hidden opponent hands) so S_3 canonicalization cannot leak
// opponent hidden hands. Restricts to the 2x m<->p subgroup when hero holds
// >= 6 green tiles (hand + melds), or any opponent displays >= 6 green tiles
// in public melds or a pure-green open meld (>= 3 green, 0 non-green melds)
// with >= 6 exclusively non-green river discards.
MAHCU_HD inline bool v72_s3_full_perm_allowed(const State& state) noexcept {
    const int actor = clamp_int(static_cast<int>(state.current_player), 0, kPlayers - 1);
    for (int p = 0; p < kPlayers; ++p) {
        int meld_green = 0;
        int meld_non_green = 0;
        const int mc = static_cast<int>(state.players.meld_counts[p]);
        for (int m = 0; m < mc && m < kMaxMelds; ++m) {
            const u16 mw = state.players.melds[p][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            const int tf = meld_target_type(mw);
            if (meld_is_chi(mw)) {
                const int idx = chi_index(meld_action(mw));
                const int lo = clamp_int(tf - idx, 0, 31);
                for (int k = 0; k < 3; ++k) {
                    if (v72_detail::is_green_face(lo + k)) {
                        ++meld_green;
                    } else {
                        ++meld_non_green;
                    }
                }
            } else {
                const int mult = meld_is_kan(mw) ? 4 : 3;
                if (v72_detail::is_green_face(tf)) {
                    meld_green += mult;
                } else {
                    meld_non_green += mult;
                }
            }
        }
        if (p == actor) {
            int hero_green = meld_green;
            for (int f = 0; f < kTileTypes; ++f) {
                if (v72_detail::is_green_face(f)) {
                    hero_green += static_cast<int>(state.players.hand[actor][f]);
                }
            }
            if (hero_green >= 6) {
                return false;
            }
        } else {
            if (meld_green >= 6) {
                return false;
            }
            if (meld_green >= 3 && meld_non_green == 0) {
                int river_green = 0;
                int river_non_green = 0;
                const int dc = static_cast<int>(state.players.discard_counts[p]);
                for (int s = 0; s < dc && s < kMaxRiverTiles; ++s) {
                    const int tile = river_tile(state.players.river[p][s]);
                    if (tile < 0) {
                        continue;
                    }
                    if (v72_detail::is_green_face(to_tile_type(tile))) {
                        ++river_green;
                    } else {
                        ++river_non_green;
                    }
                }
                if (river_green == 0 && river_non_green >= 6) {
                    return false;
                }
            }
        }
    }
    return true;
}

// Encodes lossless [39, 128] public spatial tokens (BF16) cleanly extending v7.1 [39, 64].
// Zero hidden-hand leakage: reads only hero hand (when !public_view) and strictly public table
// state (rivers, melds, dora indicators, scores, rules, discrete lambda conditioning).
inline void encode_actor_tokens_v72(
    const Tables& tables,
    const State& state,
    const RuleConfig& rules,
    const V72EncodeMeta& meta,
    bool public_view,
    u16* out_bf16,
    ShantenOutV71* shanten_out_opt = nullptr
) noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;

    u16 base64[kTokenFloatsV71];
    encode_actor_tokens_v71(tables, state, rules, public_view, base64, shanten_out_opt);
    std::memset(out_bf16, 0, static_cast<std::size_t>(kTokenFloatsV72) * sizeof(u16));
    for (int row = 0; row < kTokenCountV72; ++row) {
        std::memcpy(
            out_bf16 + static_cast<std::size_t>(row) * kTokenWidthV72,
            base64 + static_cast<std::size_t>(row) * kTokenWidthV71,
            static_cast<std::size_t>(kTokenWidthV71) * sizeof(u16)
        );
    }

    auto put = [&](int row, int col, float v) {
        out_bf16[row * kTokenWidthV72 + col] = float_to_bfloat16_bits(v);
    };

    const int actor = static_cast<int>(state.current_player);
    const int dealer = static_cast<int>(state.round.dealer);
    const int round_idx = static_cast<int>(state.round.round);
    const int round_wind = (round_idx / 4) % 4;
    const int n_dora =
        clamp_int(1 + static_cast<int>(state.round.n_kan_doras), 1, kMaxDoraIndicators);
    const int rstep = clamp_int(static_cast<int>(state.round.round_step), 0, kActionHistoryLength);

    // Precompute seen[0..33], hero_is_tenpai_now from v7.1 base tokens (respects public_view!).
    int seen[kTileTypes] = {};
    bool hero_is_tenpai_now = false;
    const u16 bf_sh0 = float_to_bfloat16_bits(1.0F);
    const u16 bf_sh1 = float_to_bfloat16_bits(fdiv_exact(6.0F, 7.0F));
    for (int f = 0; f < kTileTypes; ++f) {
        const u16* r71 = base64 + f * kTokenWidthV71;
        seen[f] = static_cast<int>(v72_detail::bf16_bits_to_float(r71[4]) * 4.0F + 0.5F);
        if (r71[16] != 0U || r71[18] == bf_sh0) {
            hero_is_tenpai_now = true;
        }
    }

    u64 dora_mask = 0ULL;
    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(state.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            dora_mask |= 1ULL << static_cast<u32>(v72_detail::dora_next_face(to_tile_type(di)));
        }
    }

    // Precompute per-player river analytics (strictly public!).
    int opp_disc_cnt[3][kTileTypes] = {};
    int opp_first_slot[3][kTileTypes];
    int opp_post_riichi_ted[3][kTileTypes] = {};
    int opp_post_riichi_tsumo[3][kTileTypes] = {};
    u8 opp_disc_red5[3][kTileTypes] = {};
    u8 opp_post_call_disc[3][kTileTypes] = {};
    int opp_riichi_decl_face[3] = {-1, -1, -1};
    int uncalled_pon_cnt[3][kTileTypes] = {};
    int uncalled_chi_cnt[3][kTileTypes] = {};
    float uncalled_recency[3][kTileTypes] = {};

    for (int r = 0; r < 3; ++r) {
        for (int f = 0; f < kTileTypes; ++f) {
            opp_first_slot[r][f] = -1;
        }
    }

    // Single backward scan of action_history[0..rstep-1]:
    // PASSED_THIS_CYCLE[0..2], riichi_step[0..3], post_riichi_disc[0..3],
    // post_call_tsumogiri_streak[0..3], has_pf_ted[0..3], pf_ted_mask[0..3],
    // and exact per-seat causal first_pr_slot[0..3] (captures same-turn ippatsu
    // pushes and Pon/Chi-desynchronized rivers; B-2a).
    int r_idx[kPlayers] = {
        static_cast<int>(state.players.discard_counts[0]),
        static_cast<int>(state.players.discard_counts[1]),
        static_cast<int>(state.players.discard_counts[2]),
        static_cast<int>(state.players.discard_counts[3])
    };
    u32 passed_done = 0U;
    u64 passed_mask[3] = {0ULL, 0ULL, 0ULL};
    u64 seen_discs = 0ULL;
    int riichi_step[kPlayers] = {-1, -1, -1, -1};
    u64 post_riichi_disc[kPlayers] = {0ULL, 0ULL, 0ULL, 0ULL};
    u8 seen_call[kPlayers] = {0U, 0U, 0U, 0U};
    u8 streak_done[kPlayers] = {0U, 0U, 0U, 0U};
    int pc_tsumo_streak[kPlayers] = {0, 0, 0, 0};
    u8 has_pf_ted[kPlayers] = {0U, 0U, 0U, 0U};
    u64 pf_ted_mask[kPlayers] = {0ULL, 0ULL, 0ULL, 0ULL};
    int first_pr_slot[kPlayers] = {999, 999, 999, 999};
    bool found_hist_riichi = false;

    const bool claim_disc_win =
        (state.round.target >= 0 && !state.round.kan_declared && state.round.last_player >= 0 &&
         state.round.last_player < kPlayers);
    const int claim_last_p = claim_disc_win ? static_cast<int>(state.round.last_player) : -1;
    const int claim_dist_actor = claim_disc_win ? ((actor - claim_last_p) & 3) : 0;

    for (int stp = rstep - 1; stp >= 0; --stp) {
        const int a = static_cast<int>(state.round.action_history[0][stp]);
        if (a < 0 || a >= kPlayers) {
            continue;
        }
        const int act = static_cast<int>(state.round.action_history[1][stp]) & 0x7F;
        const int tg = static_cast<int>(state.round.action_history[2][stp]);
        const bool is_disc = (act >= 0 && act < kTileTypesWithRed) || act == kActionTsumogiri;
        const bool is_call =
            (act >= kActionPon && act <= kActionChiRRed) || is_self_kan_action(act);
        if (is_disc) {
            int tile = -1;
            bool is_tsumo = (tg == 1 || act == kActionTsumogiri);
            if (r_idx[a] > 0) {
                --r_idx[a];
                if (r_idx[a] < kMaxRiverTiles) {
                    const u16 rv = state.players.river[a][r_idx[a]];
                    tile = river_tile(rv);
                    if (tile >= 0) {
                        is_tsumo = river_is_tsumogiri(rv);
                    }
                }
            }
            if (tile < 0 && act >= 0 && act < kTileTypesWithRed) {
                tile = act;
            }
            const bool is_live_claim_disc =
                claim_disc_win && (stp == rstep - 1) && (a == claim_last_p);
            if (a != actor) {
                const int o_a = (a - actor + 3) & 3;
                passed_done |= 1U << static_cast<u32>(o_a);
            }
            if (tile >= 0 && tile < kTileTypesWithRed) {
                const int face = to_tile_type(tile);
                const u64 fbit = 1ULL << static_cast<u32>(face);
                for (int o = 0; o < 3; ++o) {
                    if (((passed_done >> static_cast<u32>(o)) & 1U) == 0U) {
                        if (is_live_claim_disc) {
                            const int op = (actor + 1 + o) & 3;
                            const int dist_op = (op - claim_last_p) & 3;
                            if (dist_op > 0 && dist_op < claim_dist_actor) {
                                passed_mask[o] |= fbit;
                            }
                        } else {
                            passed_mask[o] |= fbit;
                        }
                    }
                }
                if (!is_live_claim_disc) {
                    seen_discs |= fbit;
                }
                if (seen_call[a] == 0U) {
                    if (is_tsumo) {
                        if (streak_done[a] == 0U) {
                            ++pc_tsumo_streak[a];
                        }
                    } else {
                        streak_done[a] = 1U;
                        has_pf_ted[a] = 1U;
                        pf_ted_mask[a] |= fbit;
                    }
                }
            }
        } else if (is_call) {
            if (a != actor) {
                const int o_a = (a - actor + 3) & 3;
                passed_done |= 1U << static_cast<u32>(o_a);
            }
            seen_call[a] = 1U;
            streak_done[a] = 1U;
        } else if (act == kActionRiichi) {
            if (riichi_step[a] < 0) {
                riichi_step[a] = stp;
                post_riichi_disc[a] = seen_discs;
            }
            found_hist_riichi = true;
            for (int q = 0; q < kPlayers; ++q) {
                first_pr_slot[q] = r_idx[q] + ((q == a) ? 1 : 0);
            }
        }
    }
    if (!found_hist_riichi) {
        int best_rt = 999;
        int best_off = kPlayers;
        for (int off = 0; off < kPlayers; ++off) {
            const int p = (dealer + off) % kPlayers;
            const int dc = static_cast<int>(state.players.discard_counts[p]);
            for (int s = 0; s < dc && s < kMaxRiverTiles; ++s) {
                if (river_is_riichi(state.players.river[p][s])) {
                    if (s < best_rt) {
                        best_rt = s;
                        best_off = off;
                    }
                    break;
                }
            }
        }
        if (best_rt < 999) {
            for (int off = 0; off < kPlayers; ++off) {
                const int p = (dealer + off) % kPlayers;
                first_pr_slot[p] = (off > best_off) ? best_rt : (best_rt + 1);
            }
        }
    }

    // Per-opponent river scan + strictly public Uncalled-Tile Exposure.
    int seat_tsumo_streak[kPlayers] = {};
    int seat_post_call_streak[kPlayers] = {};
    int seat_post_riichi_push[kPlayers] = {};
    int seat_red5_disc_cnt[kPlayers] = {};
    u64 own_disc_mask[kPlayers] = {};
    int riichi_disc_slot[kPlayers] = {-1, -1, -1, -1};
    int suit_disc_cnt[kPlayers][4] = {};
    u64 early_soto_mask = 0ULL;
    int open_mc[kPlayers] = {};

    for (int rel = 0; rel < kPlayers; ++rel) {
        const int p = (actor + rel) % kPlayers;
        const int dc = static_cast<int>(state.players.discard_counts[p]);
        const int mc = static_cast<int>(state.players.meld_counts[p]);
        for (int m = 0; m < mc && m < kMaxMelds; ++m) {
            const u16 mw = state.players.melds[p][m];
            if (!meld_is_empty(mw) && !meld_is_closed_kan(mw)) {
                ++open_mc[p];
            }
        }
        int last_ted = -1;
        for (int s = 0; s < dc && s < kMaxRiverTiles; ++s) {
            const u16 rv = state.players.river[p][s];
            const int tile = river_tile(rv);
            if (tile < 0) {
                continue;
            }
            const int f = to_tile_type(tile);
            const bool tsumo = river_is_tsumogiri(rv);
            const bool rii = river_is_riichi(rv);
            const bool red = is_red_tile(tile);
            const bool called = river_is_called_away(rv);
            own_disc_mask[p] |= 1ULL << static_cast<u32>(f);
            ++suit_disc_cnt[p][f < 27 ? (f / 9) : 3];
            if (rii) {
                riichi_disc_slot[p] = s;
            }
            if (!tsumo) {
                last_ted = s;
            }
            if (red) {
                ++seat_red5_disc_cnt[p];
            }
            if (s >= first_pr_slot[p] && !tsumo) {
                ++seat_post_riichi_push[p];
            }

            if (rel >= 1) {
                const int o = rel - 1;
                ++opp_disc_cnt[o][f];
                if (opp_first_slot[o][f] < 0) {
                    opp_first_slot[o][f] = s;
                }
                if (s < 6 && f < 27 && (state.players.riichi[p] || open_mc[p] >= 2)) {
                    const int rd = f % 9;
                    const int base = f - rd;
                    if (rd == 2 || rd == 3) {
                        for (int rr = 0; rr < rd; ++rr) {
                            early_soto_mask |= 1ULL << static_cast<u32>(base + rr);
                        }
                    } else if (rd == 5 || rd == 6) {
                        for (int rr = rd + 1; rr <= 8; ++rr) {
                            early_soto_mask |= 1ULL << static_cast<u32>(base + rr);
                        }
                    }
                }
                if (s >= first_pr_slot[p]) {
                    if (tsumo) {
                        ++opp_post_riichi_tsumo[o][f];
                    } else {
                        ++opp_post_riichi_ted[o][f];
                    }
                }
                if (red) {
                    opp_disc_red5[o][f] = 1U;
                }
                if (rii) {
                    opp_riichi_decl_face[o] = f;
                }
                if (mc > 0 && s + 4 >= dc) {
                    opp_post_call_disc[o][f] = 1U;
                }
            }

            // Strictly public Uncalled-Tile Exposure: if this discard was NOT called away,
            // every other opponent who was NOT in Riichi could publicly have Pon'd it,
            // and shimocha (p+1)%4 could publicly have Chi'd it (if suited).
            if (!called) {
                const float rec = clampf(1.0F - static_cast<float>(dc - 1 - s) / 18.0F, 0.0F, 1.0F);
                const int shimo = (p + 1) % kPlayers;
                for (int orel = 1; orel < kPlayers; ++orel) {
                    const int op = (actor + orel) % kPlayers;
                    if (op == p || state.players.riichi[op]) {
                        continue;
                    }
                    ++uncalled_pon_cnt[orel - 1][f];
                    if (rec > uncalled_recency[orel - 1][f]) {
                        uncalled_recency[orel - 1][f] = rec;
                    }
                    if (op == shimo && f < 27) {
                        ++uncalled_chi_cnt[orel - 1][f];
                    }
                }
            }
        }
        seat_tsumo_streak[p] = (last_ted < 0) ? dc : (dc - 1 - last_ted);
        seat_post_call_streak[p] = (mc > 0) ? seat_tsumo_streak[p] : 0;
    }

    for (int p = 0; p < kPlayers; ++p) {
        if (open_mc[p] == 0) {
            pc_tsumo_streak[p] = 0;
            has_pf_ted[p] = 0U;
            pf_ted_mask[p] = 0ULL;
        }
    }

    u64 genbutsu_full[3] = {};
    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) & 3;
        genbutsu_full[o] = own_disc_mask[op] |
            (state.players.riichi[op] ? post_riichi_disc[op] : 0ULL) | passed_mask[o];
    }

    // 1. Tile tokens 0..33: cols 64..111.
    for (int f = 0; f < kTileTypes; ++f) {
        for (int o = 0; o < 3; ++o) {
            put(f, 64 + o, static_cast<float>(opp_disc_cnt[o][f]) * 0.25F);
            const int fs = opp_first_slot[o][f];
            put(f,
                67 + o,
                fs >= 0 ? clampf(1.0F - static_cast<float>(fs) / 18.0F, 0.0F, 1.0F) : 0.0F);
            put(f,
                70 + 2 * o,
                clampf(static_cast<float>(opp_post_riichi_ted[o][f]) * 0.25F, 0.0F, 1.0F));
            put(f,
                71 + 2 * o,
                clampf(static_cast<float>(opp_post_riichi_tsumo[o][f]) * 0.25F, 0.0F, 1.0F));
            put(f, 76 + o, opp_disc_red5[o][f] != 0U ? 1.0F : 0.0F);
            // Cols 79..84: strictly public Uncalled-Tile Exposure (Pon+Chi count & recency).
            const float exp_cnt = clampf(
                static_cast<float>(uncalled_pon_cnt[o][f] + uncalled_chi_cnt[o][f]) * 0.25F,
                0.0F,
                1.0F
            );
            put(f, 79 + 2 * o, exp_cnt);
            put(f, 80 + 2 * o, uncalled_recency[o][f]);
            // Cols 85..90: outer-suji & matagi-suji of opp's Riichi declaration tile.
            const int rf = opp_riichi_decl_face[o];
            float is_outer = 0.0F;
            float is_matagi = 0.0F;
            if (rf >= 0 && rf < 27 && f < 27 && (rf / 9) == (f / 9)) {
                const int rr = rf % 9;
                const int fr = f % 9;
                const int diff = fr - rr;
                if ((rr <= 4 && fr < rr) || (rr >= 4 && fr > rr)) {
                    is_outer = 1.0F;
                }
                if (diff == -2 || diff == -1 || diff == 1 || diff == 2) {
                    is_matagi = 1.0F;
                }
            }
            put(f, 85 + 2 * o, is_outer);
            put(f, 86 + 2 * o, is_matagi);
            // Cols 91..93: post-call discard flags.
            put(f, 91 + o, opp_post_call_disc[o][f] != 0U ? 1.0F : 0.0F);
        }
        // Cols 94..95: tile-order-relative-to-last-meld summary.
        put(f,
            94,
            (opp_post_call_disc[0][f] | opp_post_call_disc[1][f] | opp_post_call_disc[2][f])
                ? 1.0F
                : 0.0F);
        put(f, 95, v72_detail::is_green_face(f) ? 1.0F : 0.0F);

        // Cols 96..98: PASSED_THIS_CYCLE[0..2][f].
        const u64 fbit = 1ULL << static_cast<u32>(f);
        for (int o = 0; o < 3; ++o) {
            put(f, 96 + o, (passed_mask[o] & fbit) != 0ULL ? 1.0F : 0.0F);
        }

        // Cols 99..101: ADJ_RYANMEN_KABE, NO_CHANCE_OUTER_KABE, ONE_CHANCE_KABE.
        float adj_kabe = 0.0F;
        float no_chance = 0.0F;
        float one_chance = 0.0F;
        if (f < 27) {
            const int r = f % 9;
            int n_sh = 0;
            int sum_sc = 0;
            if (r >= 2) {
                ++n_sh;
                const int s1 = seen[f - 2];
                const int s2 = seen[f - 1];
                sum_sc += (s1 >= 4 || s2 >= 4) ? 2 : ((s1 >= 3 || s2 >= 3) ? 1 : 0);
            }
            if (r <= 6) {
                ++n_sh;
                const int s1 = seen[f + 1];
                const int s2 = seen[f + 2];
                sum_sc += (s1 >= 4 || s2 >= 4) ? 2 : ((s1 >= 3 || s2 >= 3) ? 1 : 0);
            }
            adj_kabe = fdiv_exact(static_cast<float>(sum_sc), static_cast<float>(2 * n_sh));
            if (r <= 2 || r >= 6) {
                int k_min = 4;
                if (r >= 2) {
                    const int s_lo = seen[f - 2];
                    const int s_hi = seen[f - 1];
                    const int b = (s_lo > s_hi) ? s_lo : s_hi;
                    if (b < k_min) {
                        k_min = b;
                    }
                }
                if (r >= 1 && r <= 7) {
                    const int s_lo = seen[f - 1];
                    const int s_hi = seen[f + 1];
                    const int b = (s_lo > s_hi) ? s_lo : s_hi;
                    if (b < k_min) {
                        k_min = b;
                    }
                }
                if (r <= 6) {
                    const int s_lo = seen[f + 1];
                    const int s_hi = seen[f + 2];
                    const int b = (s_lo > s_hi) ? s_lo : s_hi;
                    if (b < k_min) {
                        k_min = b;
                    }
                }
                no_chance = (k_min >= 4) ? 1.0F : 0.0F;
                one_chance = (k_min == 3) ? 1.0F : 0.0F;
            }
        } else {
            adj_kabe = (seen[f] >= 3) ? 1.0F : ((seen[f] == 2) ? 0.5F : 0.0F);
        }
        put(f, 99, adj_kabe);
        put(f, 100, no_chance);
        put(f, 101, one_chance);

        // Col 102: EARLY_SOTOGAWA[f].
        put(f, 102, (early_soto_mask & fbit) != 0ULL ? 1.0F : 0.0F);

        // Col 103: POST_FUURO_TEDASHI_DANGER[f].
        float pf_danger = 0.0F;
        if (f < 27) {
            const int r = f % 9;
            u64 adj_m = 0ULL;
            if (r >= 2) {
                adj_m |= 1ULL << static_cast<u32>(f - 2);
            }
            if (r >= 1) {
                adj_m |= 1ULL << static_cast<u32>(f - 1);
            }
            if (r <= 7) {
                adj_m |= 1ULL << static_cast<u32>(f + 1);
            }
            if (r <= 6) {
                adj_m |= 1ULL << static_cast<u32>(f + 2);
            }
            int pf_cnt = 0;
            for (int o = 0; o < 3; ++o) {
                const int op = (actor + 1 + o) & 3;
                if (open_mc[op] > 0 && (pf_ted_mask[op] & adj_m) != 0ULL) {
                    ++pf_cnt;
                }
            }
            pf_danger = fdiv_exact(static_cast<float>(pf_cnt), 3.0F);
        }
        put(f, 103, pf_danger);

        // Cols 104..106: HERO_TENPAI_OR_LIVE_WAIT, HERO_DISC_SHANTEN_KEEP, HERO_DISC_UKEIRE_NORM.
        const u16* r71 = base64 + f * kTokenWidthV71;
        float v104 = 0.0F;
        if (r71[16] != 0U && seen[f] < 4) {
            v104 = 1.0F;
        } else if (r71[24] != 0U) {
            if (r71[18] == bf_sh0) {
                v104 = 1.0F;
            } else if (r71[18] == bf_sh1) {
                v104 = 0.5F;
            }
        }
        put(f, 104, v104);
        out_bf16[f * kTokenWidthV72 + 105] = r71[22];
        put(f, 106, clampf(v72_detail::bf16_bits_to_float(r71[24]), 0.0F, 1.0F));

        // Col 107: TILE_DORA_PROXIMITY[f].
        float dora_prox = 0.0F;
        if ((dora_mask & fbit) != 0ULL) {
            dora_prox = 1.0F;
        } else if (f < 27) {
            const int r = f % 9;
            const bool lo = (r > 0) && ((dora_mask & (1ULL << static_cast<u32>(f - 1))) != 0ULL);
            const bool hi = (r < 8) && ((dora_mask & (1ULL << static_cast<u32>(f + 1))) != 0ULL);
            if (lo || hi) {
                dora_prox = 0.5F;
            }
        }
        put(f, 107, dora_prox);

        // Col 108: OPP_SUJI_DANGER_MAX[f].
        float max_suji_d = 0.0F;
        for (int o = 0; o < 3; ++o) {
            const int op = (actor + 1 + o) & 3;
            if (!state.players.riichi[op] && open_mc[op] < 2) {
                continue;
            }
            const u64 gm = genbutsu_full[o];
            float d = 0.0F;
            if ((gm & fbit) != 0ULL) {
                d = 0.0F;
            } else if (f >= 27) {
                const int sf = seen[f];
                d = (sf >= 4) ? 0.0F : ((sf == 3) ? 0.15F : ((sf == 2) ? 0.5F : 1.0F));
            } else {
                const int r = f % 9;
                const int b = f - r;
                if (r <= 2) {
                    d = ((gm >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL ? 0.25F : 1.0F;
                } else if (r >= 6) {
                    d = ((gm >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL ? 0.25F : 1.0F;
                } else {
                    const bool lo = ((gm >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL;
                    const bool hi = ((gm >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL;
                    d = (lo && hi) ? 0.25F : ((lo || hi) ? 0.5F : 1.0F);
                }
            }
            if (d > max_suji_d) {
                max_suji_d = d;
            }
        }
        put(f, 108, max_suji_d);
        // Cols 109..111 reserved (0.0F).
    }

    const int wall_rem = clamp_int(
        static_cast<int>(state.round.next_deck_ix) - static_cast<int>(state.round.last_deck_ix) + 1,
        0,
        70
    );
    const int next_draw_seat = (state.round.target >= 0 && state.round.last_player >= 0)
        ? ((static_cast<int>(state.round.last_player) + 1) & 3)
        : ((actor + 1) & 3);
    const int hero_draws_left = (wall_rem + 3 - ((actor - next_draw_seat) & 3)) / 4;
    const float hero_draws_norm =
        clampf(fdiv_exact(static_cast<float>(hero_draws_left), 18.0F), 0.0F, 1.0F);

    // 2. Seat tokens 34..37: cols 61..111.
    for (int rel = 0; rel < kPlayers; ++rel) {
        const int row = kTileTypes + rel;
        const int p = (actor + rel) % kPlayers;
        const float ts_norm = clampf(static_cast<float>(seat_tsumo_streak[p]) / 18.0F, 0.0F, 1.0F);
        const float pc_norm =
            clampf(static_cast<float>(seat_post_call_streak[p]) / 18.0F, 0.0F, 1.0F);
        put(row, 61, ts_norm);
        put(row, 62, pc_norm);
        put(row, 63, clampf(static_cast<float>(seat_post_riichi_push[p]) / 6.0F, 0.0F, 1.0F));
        put(row, 64, clampf(static_cast<float>(seat_red5_disc_cnt[p]) / 3.0F, 0.0F, 1.0F));

        // Cols 65..88: 4 compact melds x 6 features {kind, suit, rank, has_aka5, from_rel, is_outside}.
        const int mc = static_cast<int>(state.players.meld_counts[p]);
        int yakuhai_melds = 0;
        int dw_yakuhai_han = 0;
        bool tanyao_possible = true;
        int suit_mask = 0;
        bool has_honor_meld = false;
        int n_chi = 0;
        int n_pon_kan = 0;
        int chi_pos_sum = 0;
        const int p_sw = static_cast<int>(state.round.seat_wind[p]);
        for (int m = 0; m < kMaxMelds; ++m) {
            const int c0 = 65 + m * 6;
            if (m >= mc || meld_is_empty(state.players.melds[p][m])) {
                continue;
            }
            const u16 mw = state.players.melds[p][m];
            const int tf = meld_target_type(mw);
            const bool is_chi_m = meld_is_chi(mw);
            const float kind_v = is_chi_m
                ? 0.25F
                : (meld_is_pon(mw) ? 0.50F : (meld_is_closed_kan(mw) ? 0.75F : 1.0F));
            const int suit = (tf < 27) ? (tf / 9) : 3;
            const int rank = (tf < 27) ? (tf % 9) : (tf - 27);
            const bool has_red = meld_contains_red(mw);
            const int src = meld_src(mw);
            const bool out_m = meld_has_outside(mw);
            put(row, c0 + 0, kind_v);
            put(row, c0 + 1, static_cast<float>(suit) / 3.0F);
            put(row, c0 + 2, static_cast<float>(rank) / 8.0F);
            put(row, c0 + 3, has_red ? 1.0F : 0.0F);
            put(row, c0 + 4, static_cast<float>(src) / 3.0F);
            put(row, c0 + 5, out_m ? 1.0F : 0.0F);
            if (out_m) {
                tanyao_possible = false;
            }
            if (suit < 3) {
                suit_mask |= (1 << suit);
            } else {
                has_honor_meld = true;
            }
            if (is_chi_m) {
                ++n_chi;
                chi_pos_sum += chi_index(meld_action(mw)) + 1;
            } else {
                ++n_pon_kan;
            }
            if (tf >= 31 || (tf >= 27 && ((tf - 27) == round_wind || (tf - 27) == p_sw))) {
                ++yakuhai_melds;
            }
            if (tf >= 31 && tf <= 33) {
                ++dw_yakuhai_han;
            } else if (tf >= 27 && tf < 31) {
                if ((tf - 27) == round_wind) {
                    ++dw_yakuhai_han;
                }
                if ((tf - 27) == p_sw) {
                    ++dw_yakuhai_han;
                }
            }
        }
        // Cols 89..95: open-yaku indicators.
        put(row, 89, clampf(static_cast<float>(yakuhai_melds) * 0.25F, 0.0F, 1.0F));
        put(row, 90, (mc > 0 && tanyao_possible) ? 1.0F : 0.0F);
        const int n_suits =
            ((suit_mask & 1) != 0) + ((suit_mask & 2) != 0) + ((suit_mask & 4) != 0);
        put(row, 91, (mc > 0 && n_suits == 1) ? 1.0F : 0.0F);
        put(row,
            92,
            (mc > 0 && n_suits == 1 && yakuhai_melds == 0 && !tanyao_possible) ? 1.0F : 0.0F);
        put(row, 93, clampf(static_cast<float>(mc) * 0.25F, 0.0F, 1.0F));
        put(row, 94, state.players.riichi[p] ? 1.0F : 0.0F);
        put(row, 95, state.players.is_hand_concealed[p] ? 1.0F : 0.0F);

        // Shared open-flush / toitoi signals for both Hero (rel==0) and Opponents (rel>=1).
        const int omc = open_mc[p];
        const int dcp = static_cast<int>(state.players.discard_counts[p]);
        const int suited_discs = suit_disc_cnt[p][0] + suit_disc_cnt[p][1] + suit_disc_cnt[p][2];
        float other_suit_ratio = 0.0F;
        if (dcp > 0 && n_suits <= 1) {
            int keep_cnt = 0;
            if (n_suits == 1) {
                const int ts = ((suit_mask & 1) != 0) ? 0 : (((suit_mask & 2) != 0) ? 1 : 2);
                keep_cnt = suit_disc_cnt[p][ts];
            } else {
                keep_cnt = suit_disc_cnt[p][0];
                if (suit_disc_cnt[p][1] < keep_cnt) {
                    keep_cnt = suit_disc_cnt[p][1];
                }
                if (suit_disc_cnt[p][2] < keep_cnt) {
                    keep_cnt = suit_disc_cnt[p][2];
                }
            }
            other_suit_ratio =
                fdiv_exact(static_cast<float>(suited_discs - keep_cnt), static_cast<float>(dcp));
        }
        const float chinitsu_sig =
            ((omc >= 2 && n_suits == 1 && !has_honor_meld) ||
             (omc >= 1 && n_suits == 1 && !has_honor_meld && other_suit_ratio >= 0.70F))
            ? 1.0F
            : 0.0F;
        const float honitsu_sig =
            ((omc >= 2 && n_suits == 1 && has_honor_meld) ||
             (omc >= 1 && has_honor_meld && n_suits <= 1 && other_suit_ratio >= 0.65F))
            ? 1.0F
            : 0.0F;
        const float toitoi_sig =
            (omc >= 1 && n_chi == 0 && (omc >= 2 || n_pon_kan >= 1)) ? 1.0F : 0.0F;
        const float pc_tsumo_norm = omc > 0
            ? clampf(fdiv_exact(static_cast<float>(pc_tsumo_streak[p]), 12.0F), 0.0F, 1.0F)
            : 0.0F;
        const float dw_yak_norm = clampf(static_cast<float>(dw_yakuhai_han) * 0.25F, 0.0F, 1.0F);

        if (rel == 0) {
            // Hero Seat Row 34 cols 96..111.
            const int hrk =
                v72_detail::seat_rank_exact(state.round.score, state.round.init_wind, actor);
            float gap_ahead = 0.0F;
            float gap_behind = 0.0F;
            for (int q = 0; q < kPlayers; ++q) {
                const int qr =
                    v72_detail::seat_rank_exact(state.round.score, state.round.init_wind, q);
                if (hrk > 0 && qr == hrk - 1) {
                    gap_ahead = clampf(
                        fdiv_exact(
                            static_cast<float>(state.round.score[q] - state.round.score[actor]),
                            300.0F
                        ),
                        0.0F,
                        1.0F
                    );
                }
                if (hrk < 3 && qr == hrk + 1) {
                    gap_behind = clampf(
                        fdiv_exact(
                            static_cast<float>(state.round.score[actor] - state.round.score[q]),
                            300.0F
                        ),
                        0.0F,
                        1.0F
                    );
                }
            }
            const float hero_live_w = clampf(
                v72_detail::bf16_bits_to_float(base64[38 * kTokenWidthV71 + 55]),
                0.0F,
                1.0F
            );
            const bool hero_fur = (base64[34 * kTokenWidthV71 + 53] != 0U) ||
                (base64[34 * kTokenWidthV71 + 54] != 0U) ||
                (base64[34 * kTokenWidthV71 + 55] != 0U);
            put(row, 96, hero_draws_norm);
            put(row, 97, fdiv_exact(static_cast<float>(hrk), 3.0F));
            put(row, 98, gap_ahead);
            put(row, 99, gap_behind);
            put(row, 100, hero_live_w);
            put(row, 101, pc_tsumo_norm);
            put(row, 102, dw_yak_norm);
            put(row, 103, chinitsu_sig);
            put(row, 104, honitsu_sig);
            put(row, 105, toitoi_sig);
            put(row, 106, hero_is_tenpai_now ? 1.0F : 0.0F);
            put(row, 107, hero_fur ? 1.0F : 0.0F);
        } else {
            // Opponent Seat Rows 35..37 cols 96..111.
            const int o = rel - 1;
            const auto sl = v72_detail::compute_score_ladder(
                state.round.score,
                state.round.init_wind,
                dealer,
                static_cast<int>(state.round.kyotaku),
                static_cast<int>(state.round.honba),
                actor,
                p
            );
            put(row, 96, fdiv_exact(static_cast<float>(sl.by_direct_ron), 13.0F));
            put(row, 97, fdiv_exact(static_cast<float>(sl.by_other_ron), 13.0F));
            put(row, 98, fdiv_exact(static_cast<float>(sl.by_tsumo), 13.0F));
            put(row, 99, fdiv_exact(static_cast<float>(sl.passed_by_ron), 13.0F));
            put(row, 100, fdiv_exact(static_cast<float>(sl.passed_by_tsumo), 13.0F));

            const int rslot = riichi_disc_slot[p];
            const bool r_ok = state.players.riichi[p] && rslot >= 0;
            put(row,
                101,
                r_ok ? clampf(fdiv_exact(static_cast<float>(rslot + 1), 18.0F), 0.0F, 1.0F) : 0.0F);
            put(row,
                102,
                r_ok ? (river_is_tsumogiri(state.players.river[p][rslot]) ? -1.0F : 1.0F) : 0.0F);
            put(row,
                103,
                (state.players.riichi[p] && riichi_step[p] >= 0)
                    ? clampf(
                          fdiv_exact(static_cast<float>(rstep - riichi_step[p]), 72.0F),
                          0.0F,
                          1.0F
                      )
                    : 0.0F);
            const int gcnt = v72_detail::popcnt64_v72(genbutsu_full[o] & 0x3FFFFFFFFULL);
            put(row, 104, fdiv_exact(static_cast<float>(gcnt), 34.0F));
            put(row, 105, pc_tsumo_norm);
            put(row, 106, dw_yak_norm);
            put(row, 107, chinitsu_sig);
            put(row, 108, honitsu_sig);
            put(row, 109, toitoi_sig);
            put(row,
                110,
                n_chi > 0
                    ? fdiv_exact(static_cast<float>(chi_pos_sum), 3.0F * static_cast<float>(n_chi))
                    : 0.0F);
            put(row, 111, (omc > 0 && has_pf_ted[p] != 0U) ? 1.0F : 0.0F);
        }
    }

    // 3. Match token 38: cols 64..111.
    float rv12[kRuleVector12Width];
    float rv5[kRuleVectorExt5Width];
    encode_rule_vector_12(rules, meta.rule_meta, rv12);
    encode_rule_vector_ext5(rules, rv5);
    for (int i = 0; i < kRuleVector12Width; ++i) {
        put(38, 64 + i, rv12[i]);
    }
    for (int i = 0; i < kRuleVectorExt5Width; ++i) {
        put(38, 76 + i, rv5[i]);
    }
    const int lid = clamp_int(meta.lambda_id, 0, kLambdaChoicesV72 - 1);
    for (int i = 0; i < kLambdaChoicesV72; ++i) {
        put(38, 81 + i, (i == lid) ? 1.0F : 0.0F);
    }
    put(38, 86, clampf(meta.lambda_val / 12.0F, 0.0F, 1.5F));
    put(38, 87, meta.rule_meta.era_year_norm);
    put(38, 88, meta.rule_meta.lobby_skill_tier);
    put(38, 89, static_cast<float>(wall_rem) / 70.0F);
    put(38, 90, clampf(static_cast<float>(state.round.kyotaku) / 8.0F, 0.0F, 1.0F));

    // Match cols 96..111.
    i32 sc_sorted[4] = {};
    int dealer_rank = 0;
    int n_open_callers = 0;
    int total_kans = 0;
    for (int p = 0; p < kPlayers; ++p) {
        const int r = v72_detail::seat_rank_exact(state.round.score, state.round.init_wind, p);
        sc_sorted[r] = state.round.score[p];
        if (p == dealer) {
            dealer_rank = r;
        }
        if (open_mc[p] > 0) {
            ++n_open_callers;
        }
        total_kans += static_cast<int>(state.players.n_kan[p]);
    }
    int max_opp_omc = 0;
    int opp_rii_cnt = 0;
    int min_opp_rt_slot = 999;
    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) & 3;
        if (open_mc[op] > max_opp_omc) {
            max_opp_omc = open_mc[op];
        }
        if (state.players.riichi[op]) {
            ++opp_rii_cnt;
            if (riichi_disc_slot[op] >= 0 && riichi_disc_slot[op] < min_opp_rt_slot) {
                min_opp_rt_slot = riichi_disc_slot[op];
            }
        }
    }
    put(38, 96, hero_draws_norm);
    put(38, 97, (rules.enable_west_round && round_idx >= 7 && sc_sorted[0] < 300) ? 1.0F : 0.0F);
    put(38, 98, (rules.enable_agariyame && round_idx >= 7 && dealer_rank == 0) ? 1.0F : 0.0F);
    put(38, 99, static_cast<float>(n_open_callers) * 0.25F);
    put(38, 100, clampf(static_cast<float>(max_opp_omc) * 0.25F, 0.0F, 1.0F));
    put(38, 101, fdiv_exact(static_cast<float>(opp_rii_cnt), 3.0F));
    put(38, 102, opp_rii_cnt > 0 ? 1.0F : 0.0F);
    put(38,
        103,
        min_opp_rt_slot < 999
            ? clampf(fdiv_exact(static_cast<float>(min_opp_rt_slot + 1), 18.0F), 0.0F, 1.0F)
            : 0.0F);
    put(38, 104, (state.round.kan_declared || state.round.can_after_kan) ? 1.0F : 0.0F);
    put(38, 105, clampf(static_cast<float>(total_kans) * 0.25F, 0.0F, 1.0F));
    put(38,
        106,
        clampf(fdiv_exact(static_cast<float>(sc_sorted[0] - sc_sorted[3]), 300.0F), 0.0F, 2.0F));
    put(38, 107, round_idx >= 7 ? 1.0F : 0.0F);
    put(38, 108, round_idx >= 4 ? 1.0F : 0.0F);
    put(38, 109, (round_idx >= 7 && (sc_sorted[2] - sc_sorted[3]) <= 80) ? 1.0F : 0.0F);
    put(38, 110, (round_idx >= 7 && (sc_sorted[0] - sc_sorted[1]) <= 80) ? 1.0F : 0.0F);

    // 4. Stage 2B / 2B+ (wire_version=6, cols 112..127): leak-free offered-win, Dama-vs-Riichi
    // placement utility, Ryukyoku tenpai-vs-noten swing, and 13-tile post-call lookahead.
    // Strictly zeroed when public_view == true or terminal/truncated (guaranteed by memset above).
    const bool active = (state.terminated == 0 && state.truncated == 0);
    if (!public_view && active) {
        const bool can_tsumo = (state.legal_action_mask[kActionTsumo] != 0U);
        const bool can_ron = (state.legal_action_mask[kActionRon] != 0U);
        const int actor_mc = static_cast<int>(state.players.meld_counts[actor]);
        const AgariCertRuleParams cert_rules = agari_cert_rules_from_rule_config(
            rules,
            static_cast<int>(state.round.round_limit),
            kTargetScore * 100
        );

        int live_or_unseen[kTileTypes];
        int unseen_total = 0;
        for (int f = 0; f < kTileTypes; ++f) {
            const int lv = clamp_int(4 - seen[f], 0, 4);
            live_or_unseen[f] = lv;
            unseen_total += lv;
        }

        // 4a. Ryukyoku tenpai-vs-noten placement swing (Match[38] 118..125, Seat[35..37] 112..114).
        {
            RyukyokuV72In ry_in{};
            for (int p = 0; p < kPlayers; ++p) {
                ry_in.scores_pts[p] = static_cast<std::int32_t>(state.round.score[p]) * 100;
                ry_in.init_wind[p] = static_cast<std::uint8_t>(state.round.init_wind[p] & 3);
            }
            ry_in.actor = actor;
            ry_in.dealer = dealer;
            ry_in.round_num = round_idx;
            ry_in.cert_rules = cert_rules;
            const RyukyokuV72Out ry = compute_v72_ryukyoku_swing(ry_in);
            put(38, 118, ry.match38_118_tenpai_1v3_gain);
            put(38, 119, ry.match38_119_tenpai_2v2_gain);
            put(38, 120, ry.match38_120_tenpai_3v1_gain);
            put(38, 121, ry.match38_121_noten_1v3_loss);
            put(38, 122, ry.match38_122_noten_2v2_loss);
            put(38, 123, ry.match38_123_noten_3v1_loss);
            put(38, 124, ry.match38_124_noten_ends_4th);
            put(38, 125, ry.match38_125_noten_locks_1st_ends);
            put(35, 112, ry.opp0_noten_drops_below_hero);
            put(35, 113, ry.opp0_tenpai_passes_hero);
            put(35, 114, ry.opp0_is_dealer_renchan_risk);
            put(36, 112, ry.opp1_noten_drops_below_hero);
            put(36, 113, ry.opp1_tenpai_passes_hero);
            put(36, 114, ry.opp1_is_dealer_renchan_risk);
            put(37, 112, ry.opp2_noten_drops_below_hero);
            put(37, 113, ry.opp2_tenpai_passes_hero);
            put(37, 114, ry.opp2_is_dealer_renchan_risk);
        }

        // 4b. Offered-win value/post-rank/CertBottom/CertTop (Seat[34] 112..115, Match[38] 112..116).
        if (can_ron || can_tsumo) {
            int hero_full[kTileTypes];
            for (int f = 0; f < kTileTypes; ++f) {
                hero_full[f] = static_cast<int>(state.players.hand[actor][f]);
            }
            v72_detail::v72_add_melds_face34(state.players.melds[actor], actor_mc, hero_full);
            const int target_t = static_cast<int>(state.round.target);
            const int win_face =
                (target_t >= 0 && target_t < kTileTypesWithRed) ? to_tile_type(target_t) : -1;
            if (!can_tsumo && win_face >= 0 && win_face < kTileTypes) {
                ++hero_full[win_face];
            }

            const bool actor_rii = (state.players.riichi[actor] != 0);
            int num_omote_dora = 0;
            int obs_ura_k = 0;
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                const int di = static_cast<int>(state.round.dora_indicators[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    ++num_omote_dora;
                    if (actor_rii && rules.enable_ura_dora) {
                        const int ui = static_cast<int>(state.round.ura_dora_indicators[d]);
                        if (ui >= 0 && ui < kTileTypesWithRed) {
                            const int df = v72_detail::dora_next_face(to_tile_type(ui));
                            obs_ura_k += hero_full[df];
                        }
                    }
                }
            }

            int total_melds = 0;
            for (int p = 0; p < kPlayers; ++p) {
                total_melds += static_cast<int>(state.players.meld_counts[p]);
            }
            const int live_draws_made =
                kFirstDrawIndex - static_cast<int>(state.round.next_deck_ix);
            const bool pure_first_turn = (live_draws_made <= kPlayers) && (total_melds == 0);

            OfferedWinV72In ow_in{};
            for (int p = 0; p < kPlayers; ++p) {
                ow_in.scores_pts[p] = static_cast<std::int32_t>(state.round.score[p]) * 100;
                ow_in.init_wind[p] = static_cast<std::uint8_t>(state.round.init_wind[p] & 3);
            }
            ow_in.actor = actor;
            ow_in.dealer = dealer;
            ow_in.round_num = round_idx;
            ow_in.honba = static_cast<int>(state.round.honba);
            ow_in.kyotaku = static_cast<int>(state.round.kyotaku);
            ow_in.live_wall = wall_rem;
            ow_in.can_ron = can_ron;
            ow_in.can_tsumo = can_tsumo;
            ow_in.ron_target_seat = static_cast<int>(state.round.last_player);
            ow_in.fan_raw = static_cast<int>(state.players.fan[actor][kWinCurrentTile]);
            ow_in.fu_raw = static_cast<int>(state.players.fu[actor][kWinCurrentTile]);
            ow_in.obs_ura_k = obs_ura_k;
            ow_in.actor_riichi = actor_rii;
            ow_in.actor_ippatsu = (state.players.ippatsu[actor] != 0);
            ow_in.actor_double_riichi = (state.players.double_riichi[actor] != 0);
            ow_in.after_kan = (state.round.can_after_kan != 0);
            ow_in.robbing_kan = (state.round.kan_declared != 0);
            ow_in.is_haitei = (state.round.is_haitei != 0);
            ow_in.pure_first_turn = pure_first_turn;
            ow_in.pao_active =
                v72_detail::v72_pao_active_from_melds(state.players.melds[actor], actor_mc, rules);
            ow_in.num_ura_slots = rules.enable_ura_dora ? num_omote_dora : 0;
            ow_in.cert_rules = cert_rules;

            const OfferedWinV72Out ow =
                compute_v72_offered_win_features(ow_in, live_or_unseen, hero_full);
            put(34, 112, ow.seat34_112_han_norm);
            put(34, 113, ow.seat34_113_pts_norm);
            put(34, 114, ow.seat34_114_post_rank);
            put(34, 115, ow.seat34_115_rank_gain);
            put(38, 112, ow.match38_112_ends_game);
            put(38, 113, ow.match38_113_escapes_4th);
            put(38, 114, ow.match38_114_is_cert_bottom);
            put(38, 115, ow.match38_115_wins_1st);
            put(38, 116, ow.match38_116_still_4th_ends);
        }

        // 4c. Per-discard / 13-tile-wait Dama-vs-Riichi yaku & placement utility + 4d. Claim lookahead.
        u64 tenpai_disc_mask = 0ULL;
        u64 own_wait_mask = 0ULL;
        if (state.players.riichi[actor] == 0 && tables.valid()) {
            for (int f = 0; f < kTileTypes; ++f) {
                const u16* r71 = base64 + f * kTokenWidthV71;
                if (r71[23] != 0U) {
                    tenpai_disc_mask |= 1ULL << static_cast<u32>(f);
                }
                if (r71[16] != 0U) {
                    own_wait_mask |= 1ULL << static_cast<u32>(f);
                }
            }
        }
        const bool need_dama = (tenpai_disc_mask != 0ULL) || (own_wait_mask != 0ULL);

        const bool can_pon = (state.legal_action_mask[kActionPon] != 0U);
        const bool can_pon_red = (state.legal_action_mask[kActionPonRed] != 0U);
        const bool can_chi_l = (state.legal_action_mask[kActionChiL] != 0U);
        const bool can_chi_l_red = (state.legal_action_mask[kActionChiLRed] != 0U);
        const bool can_chi_m = (state.legal_action_mask[kActionChiM] != 0U);
        const bool can_chi_m_red = (state.legal_action_mask[kActionChiMRed] != 0U);
        const bool can_chi_r = (state.legal_action_mask[kActionChiR] != 0U);
        const bool can_chi_r_red = (state.legal_action_mask[kActionChiRRed] != 0U);
        const bool any_claim = can_pon || can_pon_red || can_chi_l || can_chi_l_red || can_chi_m ||
            can_chi_m_red || can_chi_r || can_chi_r_red;
        const int claim_target = static_cast<int>(state.round.target);
        const bool need_claim = any_claim && claim_target >= 0 &&
            claim_target < kTileTypesWithRed && actor_mc < kMaxMelds && tables.valid();

        if (need_dama || need_claim) {
            i8 omote_dora[kTileTypes] = {};
            for (int d = 0; d < kMaxDoraIndicators; ++d) {
                const int di = static_cast<int>(state.round.dora_indicators[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    ++omote_dora[v72_detail::dora_next_face(to_tile_type(di))];
                }
            }
            i8 h37[kTileTypesWithRed];
            for (int f = 0; f < kTileTypesWithRed; ++f) {
                h37[f] = state.players.hand_with_red[actor][f];
            }
            const bool actor_concealed = (state.players.is_hand_concealed[actor] != 0);
            const int actor_sw = static_cast<int>(state.round.seat_wind[actor]) & 3;

            if (need_dama) {
                DamaScoreCtxV72 sctx{};
                for (int p = 0; p < kPlayers; ++p) {
                    sctx.scores_pts[p] = static_cast<std::int32_t>(state.round.score[p]) * 100;
                    sctx.init_wind[p] = static_cast<std::uint8_t>(state.round.init_wind[p] & 3);
                }
                sctx.actor = actor;
                sctx.dealer = dealer;
                sctx.round_num = round_idx;
                sctx.honba = static_cast<int>(state.round.honba);
                sctx.kyotaku = static_cast<int>(state.round.kyotaku);
                sctx.live_wall = wall_rem;
                sctx.unseen_total = unseen_total;
                sctx.cert_rules = cert_rules;

                auto emit_dama_row = [&](int row_idx, const DamaWaitV72Out& dw) {
                    put(row_idx, 112, dw.dama_yaku_live_frac);
                    put(row_idx, 113, dw.dama_han_live_avg);
                    put(row_idx, 114, dw.riichi_han_live_avg);
                    put(row_idx, 115, dw.dama_ron_avg_rank_gain);
                    put(row_idx, 116, dw.dama_tsumo_avg_rank_gain);
                    put(row_idx, 117, dw.riichi_minus_dama_rank_gain);
                    put(row_idx, 118, dw.dama_win_ends_game_frac);
                    put(row_idx, 119, dw.dama_win_still_4th_ends_frac);
                    put(row_idx, 120, dw.riichi_stick_rank_risk);
                    put(row_idx, 121, dw.hit_within_1_draw);
                    put(row_idx, 122, dw.hit_within_3_draws);
                };

                float best_dama_han = 0.0F;
                if (tenpai_disc_mask != 0ULL) {
                    // Discard node (concealed or open): remove one copy of face `d` using the
                    // deterministic red-5 convention (black 5 first if held, else red 5).
                    u64 rem = tenpai_disc_mask;
                    while (rem != 0ULL) {
                        const int d = __builtin_ctzll(rem);
                        rem &= (rem - 1ULL);
                        const int rm_idx = (is_five_type(d) && h37[d] <= 0) ? to_red(d) : d;
                        if (h37[rm_idx] <= 0) {
                            continue;
                        }
                        h37[rm_idx] = static_cast<i8>(h37[rm_idx] - 1);
                        const u64 wm = v72_detail::v72_wait_mask_13(tables, h37, actor_mc);
                        const DamaWaitV72Out dw = compute_v72_dama_yaku_for_waits(
                            tables,
                            h37,
                            state.players.melds[actor],
                            actor_mc,
                            actor_concealed,
                            wm,
                            live_or_unseen,
                            round_wind,
                            actor_sw,
                            omote_dora,
                            rules.use_red_fives,
                            rules.enable_single_double_yakuman,
                            &sctx
                        );
                        h37[rm_idx] = static_cast<i8>(h37[rm_idx] + 1);
                        emit_dama_row(d, dw);
                        if (dw.dama_han_live_avg > best_dama_han) {
                            best_dama_han = dw.dama_han_live_avg;
                        }
                    }
                } else {
                    // 13-tile claim/non-discard node: unit yaku weight preserves 4th-copy Ron yaku
                    // (seen[w] == 4) while live_or_unseen drives true 0/u..4/u draw probabilities.
                    u64 rem = own_wait_mask;
                    while (rem != 0ULL) {
                        const int w = __builtin_ctzll(rem);
                        rem &= (rem - 1ULL);
                        const DamaWaitV72Out dw = compute_v72_dama_yaku_for_waits(
                            tables,
                            h37,
                            state.players.melds[actor],
                            actor_mc,
                            actor_concealed,
                            1ULL << static_cast<u32>(w),
                            live_or_unseen,
                            round_wind,
                            actor_sw,
                            omote_dora,
                            rules.use_red_fives,
                            rules.enable_single_double_yakuman,
                            &sctx,
                            true
                        );
                        emit_dama_row(w, dw);
                        if (dw.dama_han_live_avg > best_dama_han) {
                            best_dama_han = dw.dama_han_live_avg;
                        }
                    }
                }
                put(38, 117, best_dama_han);
            }

            if (need_claim) {
                ClaimLookaheadV72In cl_in{};
                cl_in.actor = actor;
                cl_in.last_player = static_cast<int>(state.round.last_player);
                cl_in.target = claim_target;
                cl_in.actor_mc = actor_mc;
                cl_in.round_wind = round_wind;
                cl_in.seat_wind = actor_sw;
                cl_in.use_red_fives = rules.use_red_fives;
                cl_in.single_double_yakuman = rules.enable_single_double_yakuman;
                cl_in.can_pon = can_pon;
                cl_in.can_pon_red = can_pon_red;
                cl_in.can_chi_l = can_chi_l;
                cl_in.can_chi_l_red = can_chi_l_red;
                cl_in.can_chi_m = can_chi_m;
                cl_in.can_chi_m_red = can_chi_m_red;
                cl_in.can_chi_r = can_chi_r;
                cl_in.can_chi_r_red = can_chi_r_red;

                u16 cl_melds[kMaxMelds];
                u8 cl_tile_uke[kTileTypes];
                const ClaimLookaheadV72Out cl = compute_v72_claim_lookahead(
                    tables,
                    cl_in,
                    h37,
                    state.players.melds[actor],
                    cl_melds,
                    live_or_unseen,
                    omote_dora,
                    cl_tile_uke
                );
                put(34, 116, cl.slot0.shanten_gain);
                put(34, 117, cl.slot0.best_ukeire_norm);
                put(34, 118, cl.slot0.yaku_ready);
                put(34, 119, cl.slot1.shanten_gain);
                put(34, 120, cl.slot1.best_ukeire_norm);
                put(34, 121, cl.slot1.yaku_ready);
                put(34, 122, cl.slot2.shanten_gain);
                put(34, 123, cl.slot2.best_ukeire_norm);
                put(34, 124, cl.slot2.yaku_ready);
                put(34, 125, cl.slot3.shanten_gain);
                put(34, 126, cl.slot3.best_ukeire_norm);
                put(34, 127, cl.slot3.yaku_ready);
                u64 pm = cl.best_pon_mask;
                while (pm != 0ULL) {
                    const int f = stage2b_detail::ctz64(pm);
                    pm &= (pm - 1ULL);
                    if (f >= 0 && f < kTileTypes) {
                        put(f, 123, 1.0F);
                    }
                }
                u64 cm = cl.best_chi_mask;
                while (cm != 0ULL) {
                    const int f = stage2b_detail::ctz64(cm);
                    cm &= (cm - 1ULL);
                    if (f >= 0 && f < kTileTypes) {
                        put(f, 124, 1.0F);
                    }
                }
                for (int f = 0; f < kTileTypes; ++f) {
                    if (cl_tile_uke[f] > 0U) {
                        put(f,
                            125,
                            v72_clamp_f32(
                                static_cast<float>(cl_tile_uke[f]) * (1.0F / 32.0F),
                                0.0F,
                                2.0F
                            ));
                    }
                }
            }
        }
    }
}

// Extracts strictly public compact event stream PublicEventV72[<=kMaxEv] from state.
// Reconstructed in deterministic round-turn order from rivers, melds, and kan-dora reveals.
// Preserves index 0 (initial dora indicator) and slides 1..kMaxEv-1 on overflow.
// NEVER emits PASS_call events. Returns event count in [0, kMaxEv].
template <int kMaxEv>
MAHCU_HD inline int encode_public_events_impl(
    const State& state,
    PublicEventV72* out_events
) noexcept {
    static_assert(kMaxEv > 1, "kMaxEv must be > 1");
    std::memset(out_events, 0, sizeof(PublicEventV72) * static_cast<std::size_t>(kMaxEv));
    const int actor = static_cast<int>(state.current_player);
    int n_ev = 0;
    auto push = [&](PublicEventV72 ev) {
        if (n_ev < kMaxEv) {
            out_events[n_ev++] = ev;
        } else {
            for (int k = 1; k + 1 < kMaxEv; ++k) {
                out_events[k] = out_events[k + 1];
            }
            out_events[kMaxEv - 1] = ev;
        }
    };

    const int n_dora =
        clamp_int(1 + static_cast<int>(state.round.n_kan_doras), 1, kMaxDoraIndicators);
    const int rstep = clamp_int(static_cast<int>(state.round.round_step), 0, kActionHistoryLength);

    if (rstep > 0) {
        if (n_dora > 0 && state.round.dora_indicators[0] >= 0 &&
            state.round.dora_indicators[0] < kTileTypesWithRed) {
            push(
                v72_detail::make_pub_event(
                    0U,
                    kPubEvDoraReveal,
                    static_cast<u32>(state.round.dora_indicators[0]),
                    0U,
                    0U,
                    0U
                )
            );
        }
        int dora_emitted = 1;
        int m_idx[kPlayers] = {0, 0, 0, 0};
        u32 any_rii = 0U;
        int disc_cnt = 0;
        bool pending_kan_dora = false;
        for (int stp = 0; stp < rstep; ++stp) {
            const int p = static_cast<int>(state.round.action_history[0][stp]) & 3;
            const int act = static_cast<int>(state.round.action_history[1][stp]) & 0x7F;
            const int tg = static_cast<int>(state.round.action_history[2][stp]);
            const u32 rel = static_cast<u32>((p - actor + kPlayers) & 3);
            const u32 tb = static_cast<u32>(clamp_int(disc_cnt / 12, 0, 7));
            if (act >= 0 && act < kTileTypesWithRed) {
                const u32 kd = (tg == 1) ? kPubEvDiscTsumo : kPubEvDiscTed;
                push(v72_detail::make_pub_event(rel, kd, static_cast<u32>(act), any_rii, tb, 0U));
                ++disc_cnt;
                if (pending_kan_dora && dora_emitted < n_dora) {
                    const int di = static_cast<int>(state.round.dora_indicators[dora_emitted++]);
                    if (di >= 0 && di < kTileTypesWithRed) {
                        push(
                            v72_detail::make_pub_event(
                                0U,
                                kPubEvDoraReveal,
                                static_cast<u32>(di),
                                any_rii,
                                tb,
                                0U
                            )
                        );
                    }
                    pending_kan_dora = false;
                }
            } else if (act == kActionRiichi) {
                u32 decl_t = 0U;
                if (stp + 1 < rstep) {
                    const int np = static_cast<int>(state.round.action_history[0][stp + 1]) & 3;
                    const int nact =
                        static_cast<int>(state.round.action_history[1][stp + 1]) & 0x7F;
                    if (np == p && nact >= 0 && nact < kTileTypesWithRed) {
                        decl_t = static_cast<u32>(nact);
                    }
                }
                push(v72_detail::make_pub_event(rel, kPubEvRiichi, decl_t, any_rii, tb, 0U));
                any_rii = 1U;
            } else if (is_self_kan_action(act) || (act >= kActionPon && act <= kActionChiRRed)) {
                u32 kd = kPubEvPon;
                u32 t37 = 0U;
                u32 lo = 0U;
                bool is_kakan_upgrade = false;
                if (is_self_kan_action(act)) {
                    const int kf = act - kTileTypesWithRed;
                    const int mc = static_cast<int>(state.players.meld_counts[p]);
                    const int scan_lim = (m_idx[p] < mc) ? m_idx[p] : mc;
                    for (int sm = 0; sm < scan_lim && sm < kMaxMelds; ++sm) {
                        const u16 prev_mw = state.players.melds[p][sm];
                        if (meld_is_added_kan(prev_mw) && meld_target_type(prev_mw) == kf) {
                            is_kakan_upgrade = true;
                            kd = kPubEvKakan;
                            t37 = static_cast<u32>(kf);
                            lo = static_cast<u32>(kf);
                            break;
                        }
                    }
                }
                if (!is_kakan_upgrade) {
                    if (m_idx[p] < static_cast<int>(state.players.meld_counts[p]) &&
                        m_idx[p] < kMaxMelds) {
                        const u16 mw = state.players.melds[p][m_idx[p]++];
                        if (!meld_is_empty(mw)) {
                            const int tf = meld_target_type(mw);
                            t37 = static_cast<u32>(meld_target_tile(mw));
                            lo = static_cast<u32>(tf);
                            if (meld_is_chi(mw)) {
                                kd = kPubEvChi;
                                lo = static_cast<u32>(
                                    clamp_int(tf - chi_index(meld_action(mw)), 0, 33)
                                );
                            } else if (meld_is_closed_kan(mw)) {
                                kd = kPubEvAnkan;
                            } else if (meld_is_added_kan(mw)) {
                                // Meld was upgraded in-place by a later Kakan; emit Pon at Pon step.
                                kd = (act == kActionPon || act == kActionPonRed) ? kPubEvPon
                                                                                 : kPubEvKakan;
                            } else if (meld_is_kan(mw)) {
                                kd = kPubEvDaiminkan;
                            }
                        }
                    } else if (is_self_kan_action(act)) {
                        kd = kPubEvAnkan;
                        t37 = static_cast<u32>(act - kTileTypesWithRed);
                        lo = t37;
                    } else if (act == kActionOpenKan) {
                        kd = kPubEvDaiminkan;
                    } else if (is_chi_action(act)) {
                        kd = kPubEvChi;
                    }
                }
                push(v72_detail::make_pub_event(rel, kd, t37, any_rii, tb, lo));
                if (kd == kPubEvAnkan) {
                    if (dora_emitted < n_dora) {
                        const int di =
                            static_cast<int>(state.round.dora_indicators[dora_emitted++]);
                        if (di >= 0 && di < kTileTypesWithRed) {
                            push(
                                v72_detail::make_pub_event(
                                    0U,
                                    kPubEvDoraReveal,
                                    static_cast<u32>(di),
                                    any_rii,
                                    tb,
                                    0U
                                )
                            );
                        }
                    }
                } else if (kd == kPubEvKakan || kd == kPubEvDaiminkan) {
                    pending_kan_dora = true;
                }
            }
        }
        while (dora_emitted < n_dora) {
            const int di = static_cast<int>(state.round.dora_indicators[dora_emitted++]);
            if (di >= 0 && di < kTileTypesWithRed) {
                const u32 tb = static_cast<u32>(clamp_int(disc_cnt / 12, 0, 7));
                push(
                    v72_detail::make_pub_event(
                        0U,
                        kPubEvDoraReveal,
                        static_cast<u32>(di),
                        any_rii,
                        tb,
                        0U
                    )
                );
            }
        }
        return n_ev;
    }

    // Fallback for synthetic test States constructed without action_history.
    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(state.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            push(
                v72_detail::make_pub_event(0U, kPubEvDoraReveal, static_cast<u32>(di), 0U, 0U, 0U)
            );
        }
    }

    // Interleave players' public rivers by turn slot (0..max_dc-1) from dealer order.
    const int dealer = static_cast<int>(state.round.dealer);
    int max_dc = 0;
    for (int p = 0; p < kPlayers; ++p) {
        const int dc = static_cast<int>(state.players.discard_counts[p]);
        if (dc > max_dc) {
            max_dc = dc;
        }
    }
    u32 any_rii = 0U;
    for (int s = 0; s < max_dc && s < kMaxRiverTiles; ++s) {
        const u32 tb = static_cast<u32>(clamp_int(s / 3, 0, 7));
        for (int off = 0; off < kPlayers; ++off) {
            const int p = (dealer + off) % kPlayers;
            if (s >= static_cast<int>(state.players.discard_counts[p])) {
                continue;
            }
            const u16 rv = state.players.river[p][s];
            const int tile = river_tile(rv);
            if (tile < 0) {
                continue;
            }
            const u32 rel = static_cast<u32>((p - actor + kPlayers) % kPlayers);
            if (river_is_riichi(rv)) {
                push(
                    v72_detail::make_pub_event(
                        rel,
                        kPubEvRiichi,
                        static_cast<u32>(tile),
                        any_rii,
                        tb,
                        0U
                    )
                );
                any_rii = 1U;
            }
            const u32 kind = river_is_tsumogiri(rv) ? kPubEvDiscTsumo : kPubEvDiscTed;
            push(v72_detail::make_pub_event(rel, kind, static_cast<u32>(tile), any_rii, tb, 0U));
        }
    }

    // Append public melds (Chi/Pon/Kan) if buffer space remains.
    for (int off = 0; off < kPlayers; ++off) {
        const int p = (dealer + off) % kPlayers;
        const u32 rel = static_cast<u32>((p - actor + kPlayers) % kPlayers);
        const int mc = static_cast<int>(state.players.meld_counts[p]);
        for (int m = 0; m < mc && m < kMaxMelds; ++m) {
            const u16 mw = state.players.melds[p][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            const int tf = meld_target_type(mw);
            const u32 t37 = static_cast<u32>(meld_target_tile(mw));
            u32 kind = kPubEvPon;
            u32 lo = static_cast<u32>(tf);
            if (meld_is_chi(mw)) {
                kind = kPubEvChi;
                lo = static_cast<u32>(clamp_int(tf - chi_index(meld_action(mw)), 0, 33));
            } else if (meld_is_closed_kan(mw)) {
                kind = kPubEvAnkan;
            } else if (meld_is_added_kan(mw)) {
                kind = kPubEvKakan;
            } else if (meld_is_kan(mw)) {
                kind = kPubEvDaiminkan;
            }
            push(v72_detail::make_pub_event(rel, kind, t37, any_rii, 7U, lo));
        }
    }
    return n_ev;
}

MAHCU_HD inline int encode_public_events_v72(
    const State& state,
    PublicEventV72 out_events[kMaxEventsV72]
) noexcept {
    return encode_public_events_impl<kMaxEventsV72>(state, out_events);
}

MAHCU_HD inline int encode_public_events_v73(
    const State& state,
    PublicEventV72 out_events[kMaxEventsV73]
) noexcept {
    return encode_public_events_impl<kMaxEventsV73>(state, out_events);
}

// Encodes stem-privileged [39, 144] tokens = [39, 128] public + 16 privileged columns (cols 128..143).
// Strictly unordered wall multiset only (never ordered deck, per Baisero & Amato arXiv:2105.11674).
inline void encode_priv_tokens_v72(
    const Tables& tables,
    const State& state,
    const RuleConfig& rules,
    const V72EncodeMeta& meta,
    u16* out_priv_bf16
) noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;

    u16 pub128[kTokenFloatsV72];
    encode_actor_tokens_v72(tables, state, rules, meta, false, pub128, nullptr);
    std::memset(out_priv_bf16, 0, static_cast<std::size_t>(kPrivTokenFloatsV72) * sizeof(u16));
    for (int row = 0; row < kTokenCountV72; ++row) {
        std::memcpy(
            out_priv_bf16 + static_cast<std::size_t>(row) * kPrivTokenWidthV72,
            pub128 + static_cast<std::size_t>(row) * kTokenWidthV72,
            static_cast<std::size_t>(kTokenWidthV72) * sizeof(u16)
        );
    }

    auto put = [&](int row, int col, float v) {
        out_priv_bf16[row * kPrivTokenWidthV72 + col] = float_to_bfloat16_bits(v);
    };

    const int actor = static_cast<int>(state.current_player);
    const bool fact_a = meta.privq_factorization_a;
    const int ld = static_cast<int>(state.round.last_deck_ix);
    const int nd = static_cast<int>(state.round.next_deck_ix);
    const int wall_rem = clamp_int(nd - ld + 1, 0, 70);
    const int n_kan_doras = static_cast<int>(state.round.n_kan_doras);
    const int n_dora = revealed_omote_dora_count(n_kan_doras, rules.enable_kan_dora);
    // Unordered wall multiset counts (never order-dependent!).
    // When privq_factorization_a is enabled (VR-1B), emit strictly the unified unseen wall pool U
    // (live wall + unseen dead wall, excluding revealed omote dora & drawn rinshan tiles) so the
    // live-vs-dead wall partition is never leaked.
    int wall_bag[kTileTypes] = {};
    int wall_red5 = 0;
    if (fact_a) {
        int total_kans = 0;
        for (int p = 0; p < kPlayers; ++p) {
            total_kans += static_cast<int>(state.players.n_kan[p]);
        }
        if (total_kans > kMaxKansPerRound) {
            total_kans = kMaxKansPerRound;
        }
        u32 unseen_red_mask = 0U;
        const int raw_hi = (state.round.per_seat_queues != 0U) ? kFirstDrawIndex : nd;
        const int hi_c = (raw_hi < kPhysicalTiles) ? raw_hi : (kPhysicalTiles - 1);
        for (int ix = 0; ix <= hi_c; ++ix) {
            if (!deck_slot_is_unseen(ix, hi_c, n_kan_doras, total_kans, rules.enable_kan_dora)) {
                continue;
            }
            const int tile = static_cast<int>(state.round.deck[ix]);
            if (tile >= 0 && tile < kTileTypesWithRed) {
                ++wall_bag[to_tile_type(tile)];
                if (is_red_tile(tile)) {
                    unseen_red_mask |= static_cast<u32>(1U << static_cast<u32>(tile - 34));
                }
            }
        }
        wall_red5 = ((unseen_red_mask & 1U) ? 1 : 0) + ((unseen_red_mask & 2U) ? 1 : 0) +
            ((unseen_red_mask & 4U) ? 1 : 0);
    } else {
        const int hi_ix = (state.round.per_seat_queues != 0U)
            ? kFirstDrawIndex
            : ((nd < kPhysicalTiles) ? nd : (kPhysicalTiles - 1));
        const int lo_ix = (ld > 0) ? ld : 0;
        int live_left = wall_rem;
        for (int ix = hi_ix; ix >= lo_ix && live_left > 0; --ix) {
            const int tile = static_cast<int>(state.round.deck[ix]);
            if (tile >= 0 && tile < kTileTypesWithRed) {
                ++wall_bag[to_tile_type(tile)];
                if (is_red_tile(tile)) {
                    ++wall_red5;
                }
                --live_left;
            }
        }
    }

    // Dora & optional Ura-dora tile counts (VR-1B Factorization-A strips face-down ura-dora!).
    int dora_mult[kTileTypes] = {};
    int ura_mult[kTileTypes] = {};
    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(state.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            ++dora_mult[v72_detail::dora_next_face(to_tile_type(di))];
        }
        if (!fact_a) {
            const int ui = static_cast<int>(state.round.ura_dora_indicators[d]);
            if (ui >= 0 && ui < kTileTypesWithRed) {
                ++ura_mult[v72_detail::dora_next_face(to_tile_type(ui))];
            }
        }
    }

    // Extract opponent waits & tenpai via v7.1 exact belief helper.
    BeliefTargetsV71 bel{};
    extract_belief_targets_v71(state, bel, &tables);

    // Precompute per-opponent summary stats first so tile col 124 and Hero/Match rows can read them.
    int opp_sh_arr[3] = {};
    int opp_dora_arr[3] = {};
    int opp_red_arr[3] = {};
    int opp_ura_arr[3] = {};
    int opp_wait_live_arr[3] = {};
    bool opp_fur_arr[3] = {};
    bool opp_tenpai_arr[3] = {};
    int hero_deal_in_to_opp[3] = {};
    int total_opp_tenpai = 0;
    int n_opps_iishanten = 0;
    int n_opps_dama_tenpai = 0;
    bool any_opp_furiten_tenpai = false;
    int sum_opp_dora_plus_red = 0;
    int max_opp_dora_plus_red = 0;
    int min_opp_shanten = 14;
    int sum_opp_live_waits = 0;
    int sum_opp_red5 = 0;

    const bool use_red = rules.use_red_fives;
    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) % kPlayers;
        int cnt34[kTileTypes];
        int red_cnt = 0;
        int opp_dora = 0;
        int ura_cnt = 0;
        for (int f = 0; f < kTileTypes; ++f) {
            cnt34[f] = static_cast<int>(state.players.hand[op][f]);
            opp_dora += cnt34[f] * dora_mult[f];
            ura_cnt += cnt34[f] * ura_mult[f];
        }
        for (int r = 34; r < kTileTypesWithRed; ++r) {
            red_cnt += static_cast<int>(state.players.hand_with_red[op][r]);
        }
        const int op_mc = static_cast<int>(state.players.meld_counts[op]);
        for (int m = 0; m < op_mc && m < kMaxMelds; ++m) {
            const u16 mw = state.players.melds[op][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            const int tf = meld_target_type(mw);
            if (meld_is_chi(mw)) {
                const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                opp_dora += dora_mult[lo] + dora_mult[lo + 1] + dora_mult[lo + 2];
                ura_cnt += ura_mult[lo] + ura_mult[lo + 1] + ura_mult[lo + 2];
            } else if (tf >= 0 && tf < kTileTypes) {
                const int mult = meld_is_kan(mw) ? 4 : 3;
                opp_dora += mult * dora_mult[tf];
                ura_cnt += mult * ura_mult[tf];
            }
            if (use_red && meld_contains_red(mw)) {
                ++red_cnt;
            }
        }
        int sn = 8;
        int sp = 8;
        int so = 8;
        const int opp_sh = shanten_shapes_v71(
            tables,
            cnt34,
            static_cast<int>(state.players.meld_counts[op]),
            &sn,
            &sp,
            &so
        );
        const bool tenpai = bel.b2a_tenpai[o] != 0U;
        const bool fur = is_furiten(state.players, op);
        int opp_wait_live = 0;
        int deal_in_o = 0;
        for (int f = 0; f < kTileTypes; ++f) {
            if (((bel.b2b_waits[o] >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                opp_wait_live += wall_bag[f];
                if (!fur) {
                    deal_in_o += static_cast<int>(state.players.hand[actor][f]);
                }
            }
        }
        opp_sh_arr[o] = opp_sh;
        opp_dora_arr[o] = opp_dora;
        opp_red_arr[o] = red_cnt;
        opp_ura_arr[o] = ura_cnt;
        opp_wait_live_arr[o] = opp_wait_live;
        opp_fur_arr[o] = fur;
        opp_tenpai_arr[o] = tenpai;
        hero_deal_in_to_opp[o] = deal_in_o;

        if (tenpai) {
            ++total_opp_tenpai;
            if (!state.players.riichi[op] && state.players.is_hand_concealed[op]) {
                ++n_opps_dama_tenpai;
            }
            if (fur) {
                any_opp_furiten_tenpai = true;
            }
        }
        if (opp_sh == 1) {
            ++n_opps_iishanten;
        }
        const int dr = opp_dora + red_cnt;
        sum_opp_dora_plus_red += dr;
        if (dr > max_opp_dora_plus_red) {
            max_opp_dora_plus_red = dr;
        }
        if (opp_sh < min_opp_shanten) {
            min_opp_shanten = opp_sh;
        }
        sum_opp_live_waits += opp_wait_live;
        sum_opp_red5 += red_cnt;
    }

    // Tile rows 0..33: privileged extra cols kP+0..kP+15 (cols 128..143).
    constexpr int kP = kTokenWidthV72;
    int hero_deal_in_cnt = 0;
    int hero_nonfuriten_deal_in_cnt = 0;
    for (int f = 0; f < kTileTypes; ++f) {
        bool any_opp_wait = false;
        bool any_nf_danger = false;
        bool any_rii_wait = false;
        bool any_dama_wait = false;
        int max_dora_wait = 0;
        for (int o = 0; o < 3; ++o) {
            const int op = (actor + 1 + o) % kPlayers;
            put(f, kP + o, static_cast<float>(state.players.hand[op][f]) * 0.25F);
            const bool w = ((bel.b2b_waits[o] >> static_cast<u32>(f)) & 1ULL) != 0ULL;
            put(f, kP + 4 + o, w ? 1.0F : 0.0F);
            const bool nfd = w && !opp_fur_arr[o];
            put(f, kP + 8 + o, nfd ? 1.0F : 0.0F);
            if (w) {
                any_opp_wait = true;
                if (state.players.riichi[op]) {
                    any_rii_wait = true;
                } else if (state.players.is_hand_concealed[op]) {
                    any_dama_wait = true;
                }
            }
            if (nfd) {
                any_nf_danger = true;
                const int dr = opp_dora_arr[o] + opp_red_arr[o];
                if (dr > max_dora_wait) {
                    max_dora_wait = dr;
                }
            }
        }
        put(f, kP + 3, static_cast<float>(wall_bag[f]) * 0.25F);
        put(f, kP + 7, static_cast<float>(ura_mult[f]) * 0.25F);
        put(f, kP + 11, any_nf_danger ? 1.0F : 0.0F);
        put(f, kP + 12, clampf(static_cast<float>(max_dora_wait) * 0.125F, 0.0F, 1.0F));
        put(f, kP + 13, any_rii_wait ? 1.0F : 0.0F);
        put(f, kP + 14, any_dama_wait ? 1.0F : 0.0F);
        if (any_opp_wait) {
            hero_deal_in_cnt += static_cast<int>(state.players.hand[actor][f]);
        }
        if (any_nf_danger) {
            hero_nonfuriten_deal_in_cnt += static_cast<int>(state.players.hand[actor][f]);
        }
    }

    // Opponent seat rows 35..37: cols kP+0..kP+15 (cols 128..143).
    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) % kPlayers;
        const int row = 35 + o;
        put(row, kP + 0, clampf(fdiv_exact(static_cast<float>(opp_sh_arr[o]), 7.0F), 0.0F, 1.0F));
        put(row,
            kP + 1,
            clampf(static_cast<float>(opp_wait_live_arr[o]) * (1.0F / 32.0F), 0.0F, 1.0F));
        put(row, kP + 2, opp_tenpai_arr[o] ? 1.0F : 0.0F);
        put(row, kP + 3, opp_fur_arr[o] ? 1.0F : 0.0F);
        put(row, kP + 4, clampf(fdiv_exact(static_cast<float>(opp_red_arr[o]), 3.0F), 0.0F, 1.0F));
        put(row, kP + 5, clampf(static_cast<float>(opp_dora_arr[o]) * 0.125F, 0.0F, 1.0F));
        put(row, kP + 6, clampf(static_cast<float>(opp_ura_arr[o]) * 0.125F, 0.0F, 1.0F));
        put(row,
            kP + 7,
            clampf(fdiv_exact(static_cast<float>(hero_deal_in_cnt), 14.0F), 0.0F, 1.0F));
        put(row,
            kP + 8,
            clampf(fdiv_exact(static_cast<float>(hero_deal_in_to_opp[o]), 14.0F), 0.0F, 1.0F));
        put(row, kP + 9, opp_sh_arr[o] == 1 ? 1.0F : 0.0F);
        put(row,
            kP + 10,
            (opp_tenpai_arr[o] && !state.players.riichi[op] && state.players.is_hand_concealed[op])
                ? 1.0F
                : 0.0F);
        put(row,
            kP + 11,
            clampf(static_cast<float>(opp_dora_arr[o] + opp_red_arr[o]) * 0.125F, 0.0F, 1.0F));
        put(row,
            kP + 12,
            !opp_fur_arr[o]
                ? clampf(static_cast<float>(opp_wait_live_arr[o]) * (1.0F / 32.0F), 0.0F, 1.0F)
                : 0.0F);
    }

    // Hero seat row 34 & Match row 38: cols kP+0..kP+15 (cols 128..143).
    put(34, kP + 0, clampf(fdiv_exact(static_cast<float>(hero_deal_in_cnt), 14.0F), 0.0F, 1.0F));
    put(34, kP + 4, fdiv_exact(static_cast<float>(total_opp_tenpai), 3.0F));
    put(34, kP + 8, hero_nonfuriten_deal_in_cnt > 0 ? 1.0F : 0.0F);
    put(34, kP + 9, fdiv_exact(static_cast<float>(n_opps_iishanten), 3.0F));
    put(34, kP + 10, clampf(static_cast<float>(sum_opp_dora_plus_red) * 0.125F, 0.0F, 1.0F));
    put(34,
        kP + 11,
        clampf(fdiv_exact(static_cast<float>(max_opp_dora_plus_red), 6.0F), 0.0F, 1.0F));
    put(34, kP + 12, fdiv_exact(static_cast<float>(n_opps_dama_tenpai), 3.0F));
    put(34, kP + 13, any_opp_furiten_tenpai ? 1.0F : 0.0F);

    put(38, kP + 0, clampf(fdiv_exact(static_cast<float>(wall_red5), 3.0F), 0.0F, 1.0F));
    put(38, kP + 1, fdiv_exact(static_cast<float>(total_opp_tenpai), 3.0F));
    put(38, kP + 2, fdiv_exact(static_cast<float>(wall_rem), 70.0F));
    put(38, kP + 8, clampf(fdiv_exact(static_cast<float>(min_opp_shanten), 7.0F), 0.0F, 1.0F));
    put(38, kP + 9, clampf(static_cast<float>(sum_opp_live_waits) * (1.0F / 32.0F), 0.0F, 1.0F));
    put(38, kP + 10, clampf(fdiv_exact(static_cast<float>(sum_opp_red5), 3.0F), 0.0F, 1.0F));
    put(38, kP + 11, fdiv_exact(static_cast<float>(n_opps_dama_tenpai), 3.0F));
    put(38, kP + 12, fdiv_exact(static_cast<float>(n_opps_iishanten), 3.0F));
    put(38, kP + 13, any_opp_furiten_tenpai ? 1.0F : 0.0F);
}

}  // namespace mahcu
