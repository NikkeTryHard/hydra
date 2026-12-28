#pragma once
// Bit-exact shared packed Hydra3 v7.2 public token wire (2,816 B/lane = 384 u32 + 640 u16).
// Encodes directly from mahcu::State into word-major S0/S1/S2 bitfields + 5 raw BF16 meta rows
// without allocating a 10 KB [39, 128] scratch buffer, and mirrors the Pallas VMEM F32 unpacker.

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "mahcu_tpu_wire.hpp"

namespace hydra3::tpu_host {

inline constexpr int kTokTileU32Words = 384;
inline constexpr int kTokTileS0Offset = 0;
inline constexpr int kTokTileS1Offset = 128;
inline constexpr int kTokTileS2Offset = 256;
inline constexpr int kTokTileS2HiRowsOff = 0;
inline constexpr int kTokTileS2DamaOff = 16;
inline constexpr int kTokTileS2DamaStride = 16;
inline constexpr int kTokTileS2DamaRowIdsOff = 96;
inline constexpr int kTokTileS2InvDuOff = 100;
inline constexpr int kTokTileS2Col112Off = 104;
inline constexpr int kTokDamaMaxSlots = 16;
inline constexpr int kTokMetaRows = 5;
inline constexpr int kTokMetaU16Elems = kTokMetaRows * kTpuTokenWidthV72;
inline constexpr std::size_t kTokPackedLaneBytes =
    static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32) +
    static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16);

static_assert(kTokTileU32Words == 384, "tok_tile_u32 must be 384 u32 words (1,536 B)");
static_assert(kTokMetaU16Elems == 640, "tok_meta_u16 must be 640 u16 elems (1,280 B)");
static_assert(kTokPackedLaneBytes == 2816U, "TokPubPacked lane size must be 2,816 B");

inline constexpr std::array<u8, 32> kTokPackedW1Cols = {
    2,  3,  6,  10, 11, 14, 15, 17, 23, 26, 27, 28, 32, 33, 34, 38,
    39, 40, 44, 45, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 76, 77,
};
inline constexpr std::array<u8, 15> kTokPackedW2FlagCols = {
    78,
    85,
    86,
    87,
    88,
    89,
    90,
    96,
    97,
    98,
    100,
    101,
    102,
    123,
    124,
};

// Exact IEEE-754 F32 factors for binary-exp recency multiply chains (0-ULP vs kRecency*Lut).
inline constexpr std::array<u32, 5> kRecencyTurnExpBits = {
    0x3F5C575CU,
    0x3F3DA643U,
    0x3F0C7EEBU,
    0x3E9A3621U,
    0x3DB9CA56U,
};
inline constexpr std::array<u32, 8> kRecencyStepExpBits = {
    0x3F6C515AU,
    0x3F5A2618U,
    0x3F39E4E7U,
    0x3F06FCA3U,
    0x3E8E5AE8U,
    0x3D9E51F3U,
    0x3BC3D283U,
    0x3815CA61U,
};
inline constexpr std::array<float, 5> kCol108LutF32 = {0.0F, 0.15F, 0.25F, 0.5F, 1.0F};

inline constexpr int tok_tile_word_index(int w, int r) noexcept {
    if (r < 32) {
        return (w < 4) ? (kTokTileS0Offset + w * 32 + r) : (kTokTileS1Offset + (w - 4) * 32 + r);
    }
    return kTokTileS2Offset + kTokTileS2HiRowsOff + w * 2 + (r - 32);
}

inline u16 read_tok_packed_col112_bf16(const u32* tok_tile_u32, int row) noexcept {
    const u32 pair = tok_tile_u32[kTokTileS2Offset + kTokTileS2Col112Off + (row >> 1)];
    return static_cast<u16>((row & 1) != 0 ? (pair >> 16U) : (pair & 0xFFFFU));
}

namespace tok_packed_detail {

inline float flt(int v) noexcept {
    return static_cast<float>(v);
}

inline u16 bf16(float v) noexcept {
    return token_wire_detail::float_to_bfloat16_bits(v);
}

inline u16 bf16_b(bool cond) noexcept {
    return cond ? kBf16One : kBf16Zero;
}

inline u32 bit_u(bool cond, u32 shift) noexcept {
    return cond ? (1U << shift) : 0U;
}

inline u32 suji_code(u64 genbutsu_mask, int face) noexcept {
    if (face >= 27) {
        return 0U;
    }
    const int r = face % 9;
    const int b = face - r;
    if (r <= 2) {
        return ((genbutsu_mask >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL ? 2U : 0U;
    }
    if (r >= 6) {
        return ((genbutsu_mask >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL ? 2U : 0U;
    }
    const u32 lo = ((genbutsu_mask >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL ? 1U : 0U;
    const u32 hi = ((genbutsu_mask >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL ? 1U : 0U;
    return lo + hi;
}

inline u32 adj_kabe_q4(int f, const int seen[kTileTypes]) noexcept {
    if (f < 0 || f >= kTileTypes) {
        return 0U;
    }
    if (f >= 27) {
        return (seen[f] >= 3) ? 4U : ((seen[f] == 2) ? 2U : 0U);
    }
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
    return static_cast<u32>((n_sh == 1) ? (sum_sc * 2) : sum_sc);
}

inline u32 col108_code(float d) noexcept {
    if (d <= 0.0F) {
        return 0U;
    }
    if (d < 0.20F) {
        return 1U;
    }
    if (d < 0.375F) {
        return 2U;
    }
    return (d < 0.75F) ? 3U : 4U;
}

inline u32 turn_recency_code(int dcnt, u8 slot) noexcept {
    if (slot == 0xFFU) {
        return 0U;
    }
    return static_cast<u32>(clamp_int(dcnt - 1 - static_cast<int>(slot), 0, 31) + 1);
}

inline float unpack_recency_turn_f32(u32 code) noexcept {
    if (code == 0U) {
        return 0.0F;
    }
    const u32 age = (code - 1U) & 31U;
    float v = 1.0F;
    for (int b = 0; b < 5; ++b) {
        if (((age >> static_cast<u32>(b)) & 1U) != 0U) {
            v *= std::bit_cast<float>(kRecencyTurnExpBits[static_cast<std::size_t>(b)]);
        }
    }
    return v;
}

inline float unpack_recency_step_f32(u32 code) noexcept {
    if (code == 0U) {
        return 0.0F;
    }
    const u32 age = (code - 1U) & 255U;
    float v = 1.0F;
    for (int b = 0; b < 8; ++b) {
        if (((age >> static_cast<u32>(b)) & 1U) != 0U) {
            v *= std::bit_cast<float>(kRecencyStepExpBits[static_cast<std::size_t>(b)]);
        }
    }
    return v;
}

struct RiverHistPacked {
    int rstep = 0;
    u64 passed_mask[3] = {};
    u64 post_riichi_disc[kPlayers] = {};
    int riichi_step[kPlayers] = {-1, -1, -1, -1};
    int pc_tsumo_streak[kPlayers] = {};
    u8 has_pf_ted[kPlayers] = {};
    u64 pf_ted_mask[kPlayers] = {};
    int first_pr_slot[kPlayers] = {999, 999, 999, 999};
    int opp_disc_cnt[3][kTileTypes] = {};
    int opp_first_slot[3][kTileTypes] = {};
    int opp_post_riichi_ted[3][kTileTypes] = {};
    int opp_post_riichi_tsumo[3][kTileTypes] = {};
    u8 opp_disc_red5[3][kTileTypes] = {};
    u8 opp_post_call_disc[3][kTileTypes] = {};
    int opp_riichi_decl_face[3] = {-1, -1, -1};
    int uncalled_pon_cnt[3][kTileTypes] = {};
    int uncalled_chi_cnt[3][kTileTypes] = {};
    int uncalled_rec_i[3][kTileTypes] = {};
    int seat_tsumo_streak[kPlayers] = {};
    int seat_post_call_streak[kPlayers] = {};
    int seat_post_riichi_push[kPlayers] = {};
    int seat_red5_disc_cnt[kPlayers] = {};
    int open_mc[kPlayers] = {};
    u64 early_soto_mask = 0ULL;
    u64 genbutsu_full[3] = {};
    u32 active_threat_mask = 0U;
};

inline void scan_action_history(const State& state, int actor, RiverHistPacked& rh) noexcept {
    const int dealer = static_cast<int>(state.round.dealer);
    rh.rstep = clamp_int(static_cast<int>(state.round.round_step), 0, kActionHistoryLength);
    int r_idx[kPlayers] = {
        static_cast<int>(state.players.discard_counts[0]),
        static_cast<int>(state.players.discard_counts[1]),
        static_cast<int>(state.players.discard_counts[2]),
        static_cast<int>(state.players.discard_counts[3]),
    };
    u32 passed_done = 0U;
    u64 seen_discs = 0ULL;
    u8 seen_call[kPlayers] = {};
    u8 streak_done[kPlayers] = {};
    bool found_hist_riichi = false;
    const bool claim_win = state.round.target >= 0 && !state.round.kan_declared &&
        state.round.last_player >= 0 && state.round.last_player < kPlayers;
    const int claim_p = claim_win ? static_cast<int>(state.round.last_player) : -1;
    const int claim_dist = claim_win ? ((actor - claim_p) & 3) : 0;

    for (int stp = rh.rstep - 1; stp >= 0; --stp) {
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
            const bool live_claim = claim_win && (stp == rh.rstep - 1) && (a == claim_p);
            if (a != actor) {
                passed_done |= 1U << static_cast<u32>((a - actor + 3) & 3);
            }
            if (tile >= 0 && tile < kTileTypesWithRed) {
                const u64 fbit = 1ULL << static_cast<u32>(to_tile_type(tile));
                for (int o = 0; o < 3; ++o) {
                    if (((passed_done >> static_cast<u32>(o)) & 1U) == 0U) {
                        const int d_op = (((actor + 1 + o) & 3) - claim_p) & 3;
                        if (!live_claim || (d_op > 0 && d_op < claim_dist)) {
                            rh.passed_mask[o] |= fbit;
                        }
                    }
                }
                if (!live_claim) {
                    seen_discs |= fbit;
                }
                if (seen_call[a] == 0U) {
                    if (is_tsumo) {
                        if (streak_done[a] == 0U) {
                            ++rh.pc_tsumo_streak[a];
                        }
                    } else {
                        streak_done[a] = 1U;
                        rh.has_pf_ted[a] = 1U;
                        rh.pf_ted_mask[a] |= fbit;
                    }
                }
            }
        } else if (is_call) {
            if (a != actor) {
                passed_done |= 1U << static_cast<u32>((a - actor + 3) & 3);
            }
            seen_call[a] = 1U;
            streak_done[a] = 1U;
        } else if (act == kActionRiichi) {
            if (rh.riichi_step[a] < 0) {
                rh.riichi_step[a] = stp;
                rh.post_riichi_disc[a] = seen_discs;
            }
            found_hist_riichi = true;
            for (int q = 0; q < kPlayers; ++q) {
                rh.first_pr_slot[q] = r_idx[q] + ((q == a) ? 1 : 0);
            }
        }
    }
    if (!found_hist_riichi) {
        int best_rt = 999;
        int best_off = kPlayers;
        for (int off = 0; off < kPlayers; ++off) {
            const int p = (dealer + off) & 3;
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
                const int p = (dealer + off) & 3;
                rh.first_pr_slot[p] = (off > best_off) ? best_rt : (best_rt + 1);
            }
        }
    }
}

inline void scan_rivers_packed(
    const State& state,
    const v71_detail::ContextV71& ctx,
    RiverHistPacked& rh
) noexcept {
    const int actor = ctx.actor;
    for (int o = 0; o < 3; ++o) {
        std::fill_n(rh.opp_first_slot[o], kTileTypes, -1);
    }
    scan_action_history(state, actor, rh);

    for (int rel = 0; rel < kPlayers; ++rel) {
        const int p = (actor + rel) & 3;
        const int dc = static_cast<int>(state.players.discard_counts[p]);
        const int mc = static_cast<int>(state.players.meld_counts[p]);
        for (int m = 0; m < mc && m < kMaxMelds; ++m) {
            const u16 mw = state.players.melds[p][m];
            if (!meld_is_empty(mw) && !meld_is_closed_kan(mw)) {
                ++rh.open_mc[p];
            }
        }
        const bool soto_th = (rel >= 1) && (state.players.riichi[p] || rh.open_mc[p] >= 2);
        int last_ted = -1;
        for (int s = 0; s < dc && s < kMaxRiverTiles; ++s) {
            const u16 rv = state.players.river[p][s];
            const int tile = river_tile(rv);
            if (tile < 0) {
                continue;
            }
            const int f = to_tile_type(tile);
            const bool tsumo = river_is_tsumogiri(rv);
            if (!tsumo) {
                last_ted = s;
            }
            if (is_red_tile(tile)) {
                ++rh.seat_red5_disc_cnt[p];
            }
            if (s >= rh.first_pr_slot[p] && !tsumo) {
                ++rh.seat_post_riichi_push[p];
            }
            if (rel >= 1) {
                const int o = rel - 1;
                ++rh.opp_disc_cnt[o][f];
                if (rh.opp_first_slot[o][f] < 0) {
                    rh.opp_first_slot[o][f] = s;
                }
                if (s >= rh.first_pr_slot[p]) {
                    ++(tsumo ? rh.opp_post_riichi_tsumo[o][f] : rh.opp_post_riichi_ted[o][f]);
                }
                if (is_red_tile(tile)) {
                    rh.opp_disc_red5[o][f] = 1U;
                }
                if (river_is_riichi(rv)) {
                    rh.opp_riichi_decl_face[o] = f;
                }
                if (mc > 0 && s + 4 >= dc) {
                    rh.opp_post_call_disc[o][f] = 1U;
                }
                if (soto_th && s < 6 && f < 27) {
                    const int rd = f % 9;
                    const int base = f - rd;
                    if (rd == 2 || rd == 3) {
                        for (int rr = 0; rr < rd; ++rr) {
                            rh.early_soto_mask |= 1ULL << static_cast<u32>(base + rr);
                        }
                    } else if (rd == 5 || rd == 6) {
                        for (int rr = rd + 1; rr <= 8; ++rr) {
                            rh.early_soto_mask |= 1ULL << static_cast<u32>(base + rr);
                        }
                    }
                }
            }
            if (!river_is_called_away(rv)) {
                const int rec_i = clamp_int(18 - (dc - 1 - s), 0, 18);
                const int shimo = (p + 1) & 3;
                for (int orel = 1; orel < kPlayers; ++orel) {
                    const int op = (actor + orel) & 3;
                    if (op == p || state.players.riichi[op]) {
                        continue;
                    }
                    ++rh.uncalled_pon_cnt[orel - 1][f];
                    if (rec_i > rh.uncalled_rec_i[orel - 1][f]) {
                        rh.uncalled_rec_i[orel - 1][f] = rec_i;
                    }
                    if (op == shimo && f < 27) {
                        ++rh.uncalled_chi_cnt[orel - 1][f];
                    }
                }
            }
        }
        rh.seat_tsumo_streak[p] = (last_ted < 0) ? dc : (dc - 1 - last_ted);
        rh.seat_post_call_streak[p] = (mc > 0) ? rh.seat_tsumo_streak[p] : 0;
    }

    for (int p = 0; p < kPlayers; ++p) {
        if (rh.open_mc[p] == 0) {
            rh.pc_tsumo_streak[p] = 0;
            rh.has_pf_ted[p] = 0U;
            rh.pf_ted_mask[p] = 0ULL;
        }
    }
    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) & 3;
        rh.genbutsu_full[o] = ctx.own_disc_mask[op] |
            (state.players.riichi[op] ? rh.post_riichi_disc[op] : 0ULL) | rh.passed_mask[o];
        if (state.players.riichi[op] || rh.open_mc[op] >= 2) {
            rh.active_threat_mask |= 1U << static_cast<u32>(o);
        }
    }
}

struct TilePassOut {
    bool hero_is_tenpai_now = false;
    u64 tenpai_disc_mask = 0ULL;
    u64 own_wait_mask = 0ULL;
    float tile_danger34[kTileTypes] = {};
    float opp_danger[3][kTileTypes] = {};
};

inline void encode_tile_words_0_to_108(
    const State& state,
    const v71_detail::ContextV71& ctx,
    const ShantenOutV71& sh,
    const RiverHistPacked& rh,
    const int seen[kTileTypes],
    u64 dora_mask,
    bool public_view,
    bool want_v8_opp_danger,
    u32* out_tok_tile_u32,
    TilePassOut& tpo
) noexcept {
    using namespace token_wire_detail;
    const int actor = ctx.actor;
    const int round_wind = (static_cast<int>(state.round.round) / 4) % 4;
    const int actor_sw = static_cast<int>(state.round.seat_wind[actor]);
    const int actor_mc = static_cast<int>(state.players.meld_counts[actor]);
    const int target = static_cast<int>(state.round.target);
    const int target_face = tile_face(target);
    const int s0 = actor;
    const int s1 = (actor + 1) & 3;
    const int s2 = (actor + 2) & 3;
    const int s3 = (actor + 3) & 3;
    const int dc0 = static_cast<int>(state.players.discard_counts[s0]);
    const int dc1 = static_cast<int>(state.players.discard_counts[s1]);
    const int dc2 = static_cast<int>(state.players.discard_counts[s2]);
    const int dc3 = static_cast<int>(state.players.discard_counts[s3]);

    for (int f = 0; f < kTileTypes; ++f) {
        const u64 fbit = 1ULL << static_cast<u32>(f);
        const int hc = public_view ? 0 : static_cast<int>(state.players.hand[actor][f]);
        const bool own_red = !public_view && is_five_face(f) &&
            (((ctx.own_red_mask >> static_cast<u32>(f / 9)) & 1U) != 0U);
        const bool drawn_f = ctx.drawn_present && ctx.drawn_face == f;
        const bool pub_red =
            is_five_face(f) && (((ctx.pub_red_mask >> static_cast<u32>(f / 9)) & 1U) != 0U);
        const u32 yak = (f >= 31) ? 1U
                                  : ((f >= 27) ? (static_cast<u32>((f - 27) == round_wind) +
                                                  static_cast<u32>((f - 27) == actor_sw))
                                               : 0U);
        const bool disc_legal = !public_view && ctx.active &&
            (state.legal_action_mask[f] != 0U ||
             (is_five_face(f) && state.legal_action_mask[red_tile(f)] != 0U) ||
             (drawn_f && state.legal_action_mask[kActionTsumogiri] != 0U));
        const bool held_disc = !public_view && ctx.is_discard_node && hc > 0;
        const bool c16 = !public_view && ((sh.is_own_wait_mask & fbit) != 0ULL);
        const bool c23 = held_disc && ((sh.riichi_tenpai_mask & fbit) != 0ULL);
        const u32 c18 = held_disc ? static_cast<u32>(clamp_int(7 - sh.d_min[f], 0, 7)) : 0U;
        if (c16 || c18 == 7U) {
            tpo.hero_is_tenpai_now = true;
        }
        if (c23) {
            tpo.tenpai_disc_mask |= fbit;
        }
        if (c16) {
            tpo.own_wait_mask |= fbit;
        }

        const u32 w0 = 1U | (static_cast<u32>(seen[f]) << 1U) |
            (static_cast<u32>(held_disc ? sh.ukeire_live[f] : 0U) << 4U) | (c18 << 12U) |
            bit_u(c16, 15U) | bit_u(held_disc && sh.d_min[f] == sh.min_d_sh, 16U) |
            bit_u(rh.opp_post_call_disc[0][f] != 0U, 17U) |
            bit_u(rh.opp_post_call_disc[1][f] != 0U, 18U) |
            bit_u(rh.opp_post_call_disc[2][f] != 0U, 19U) |
            (static_cast<u32>(clamp_int(hc, 0, 4)) << 20U) |
            (static_cast<u32>(clamp_int(ctx.dora_mult[f], 0, 5)) << 23U) |
            (static_cast<u32>(clamp_int(ctx.dora_ind_cnt[f], 0, 5)) << 26U) | (yak << 29U) |
            bit_u(own_red, 31U);

        const bool max_uke = held_disc && sh.d_min[f] == sh.min_d_sh && sh.max_best_ukeire > 0U &&
            sh.ukeire_live[f] == sh.max_best_ukeire;
        const u32 w1 = bit_u(drawn_f, 0U) | bit_u(drawn_f && ctx.drawn_red, 1U) |
            bit_u(pub_red, 2U) |
            bit_u(!ctx.is_discard_node && ctx.active && target >= 0 && target_face == f, 3U) |
            bit_u(held_disc && !disc_legal, 4U) |
            bit_u((ctx.own_disc_mask[actor] & fbit) != 0ULL, 5U) | bit_u(disc_legal, 6U) |
            bit_u(!public_view && ((sh.is_effective_mask & fbit) != 0ULL), 7U) | bit_u(c23, 8U) |
            bit_u(max_uke, 9U) |
            bit_u(held_disc && ((sh.disc_tenpai_furiten_mask & fbit) != 0ULL), 10U) |
            bit_u((ctx.genbutsu[s1] & fbit) != 0ULL, 11U) |
            bit_u(ctx.riichi_decl_face[s1] == f, 12U) | bit_u(ctx.last_tedashi_face[s1] == f, 13U) |
            bit_u((ctx.genbutsu[s2] & fbit) != 0ULL, 14U) |
            bit_u(ctx.riichi_decl_face[s2] == f, 15U) | bit_u(ctx.last_tedashi_face[s2] == f, 16U) |
            bit_u((ctx.genbutsu[s3] & fbit) != 0ULL, 17U) |
            bit_u(ctx.riichi_decl_face[s3] == f, 18U) | bit_u(ctx.last_tedashi_face[s3] == f, 19U) |
            bit_u((ctx.meld_kind_flags[f] & 1U) != 0U, 20U) |
            bit_u((ctx.meld_kind_flags[f] & 2U) != 0U, 21U) |
            bit_u((ctx.meld_kind_flags[f] & 4U) != 0U, 22U) |
            bit_u((ctx.meld_kind_flags[f] & 8U) != 0U, 23U) | bit_u(ctx.meld_was_called[f], 24U) |
            bit_u(ctx.meld_called_tsumo[f], 25U) |
            bit_u(((ctx.meld_src_abs_mask[f] >> static_cast<u32>(s0)) & 1U) != 0U, 26U) |
            bit_u(((ctx.meld_src_abs_mask[f] >> static_cast<u32>(s1)) & 1U) != 0U, 27U) |
            bit_u(((ctx.meld_src_abs_mask[f] >> static_cast<u32>(s2)) & 1U) != 0U, 28U) |
            bit_u(((ctx.meld_src_abs_mask[f] >> static_cast<u32>(s3)) & 1U) != 0U, 29U) |
            bit_u(rh.opp_disc_red5[0][f] != 0U, 30U) | bit_u(rh.opp_disc_red5[1][f] != 0U, 31U);

        bool no_ch = false;
        bool one_ch = false;
        u32 pf_cnt = 0U;
        if (f < 27) {
            const int r = f % 9;
            if (r <= 2 || r >= 6) {
                int k_min = 4;
                if (r >= 2) {
                    k_min = std::min(k_min, std::max(seen[f - 2], seen[f - 1]));
                }
                if (r >= 1 && r <= 7) {
                    k_min = std::min(k_min, std::max(seen[f - 1], seen[f + 1]));
                }
                if (r <= 6) {
                    k_min = std::min(k_min, std::max(seen[f + 1], seen[f + 2]));
                }
                no_ch = (k_min >= 4);
                one_ch = (k_min == 3);
            }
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
            for (int o = 0; o < 3; ++o) {
                const int op = (actor + 1 + o) & 3;
                if (rh.open_mc[op] > 0 && (rh.pf_ted_mask[op] & adj_m) != 0ULL) {
                    ++pf_cnt;
                }
            }
        }

        const u32 c19 = held_disc ? static_cast<u32>(clamp_int(7 - sh.d_norm[f], 0, 7)) : 0U;
        const u32 c20 = (held_disc && actor_mc == 0)
            ? static_cast<u32>(clamp_int(7 - sh.d_pairs[f], 0, 7))
            : 0U;
        const u32 c21 =
            (held_disc && actor_mc == 0) ? static_cast<u32>(clamp_int(7 - sh.d_orph[f], 0, 7)) : 0U;
        const u32 c25 = held_disc ? static_cast<u32>(clamp_int(sh.ukeire_kinds[f], 0, 16)) : 0U;
        u32 w2 = bit_u(rh.opp_disc_red5[2][f] != 0U, 0U) |
            bit_u((rh.passed_mask[0] & fbit) != 0ULL, 7U) |
            bit_u((rh.passed_mask[1] & fbit) != 0ULL, 8U) |
            bit_u((rh.passed_mask[2] & fbit) != 0ULL, 9U) | bit_u(no_ch, 10U) | bit_u(one_ch, 11U) |
            bit_u((rh.early_soto_mask & fbit) != 0ULL, 12U) | (c19 << 15U) | (c20 << 18U) |
            (c21 << 21U) | (c25 << 24U) | (adj_kabe_q4(f, seen) << 29U);
        for (int o = 0; o < 3; ++o) {
            const int rf = rh.opp_riichi_decl_face[o];
            if (rf >= 0 && rf < 27 && f < 27 && (rf / 9) == (f / 9)) {
                const int rr = rf % 9;
                const int fr = f % 9;
                const int diff = fr - rr;
                if ((rr <= 4 && fr < rr) || (rr >= 4 && fr > rr)) {
                    w2 |= 1U << static_cast<u32>(1 + 2 * o);
                }
                if (diff == -2 || diff == -1 || diff == 1 || diff == 2) {
                    w2 |= 1U << static_cast<u32>(2 + 2 * o);
                }
            }
        }

        u32 dprox = 0U;
        if ((dora_mask & fbit) != 0ULL) {
            dprox = 2U;
        } else if (f < 27) {
            const int r = f % 9;
            if ((r > 0 && ((dora_mask >> static_cast<u32>(f - 1)) & 1ULL) != 0ULL) ||
                (r < 8 && ((dora_mask >> static_cast<u32>(f + 1)) & 1ULL) != 0ULL)) {
                dprox = 1U;
            }
        }
        const u32 w3 = suji_code(ctx.genbutsu[s1], f) | (suji_code(ctx.genbutsu[s2], f) << 2U) |
            (suji_code(ctx.genbutsu[s3], f) << 4U) |
            (static_cast<u32>(clamp_int(ctx.meld_cnt_seat[s0][f], 0, 4)) << 6U) |
            (static_cast<u32>(clamp_int(ctx.meld_cnt_seat[s1][f], 0, 4)) << 9U) |
            (static_cast<u32>(clamp_int(ctx.meld_cnt_seat[s2][f], 0, 4)) << 12U) |
            (static_cast<u32>(clamp_int(ctx.meld_cnt_seat[s3][f], 0, 4)) << 15U) |
            (static_cast<u32>(clamp_int(rh.opp_disc_cnt[0][f], 0, 4)) << 18U) |
            (static_cast<u32>(clamp_int(rh.opp_disc_cnt[1][f], 0, 4)) << 21U) |
            (static_cast<u32>(clamp_int(rh.opp_disc_cnt[2][f], 0, 4)) << 24U) | (pf_cnt << 27U) |
            (dprox << 29U);

        const u32 uc0 = static_cast<u32>(
            clamp_int(rh.uncalled_pon_cnt[0][f] + rh.uncalled_chi_cnt[0][f], 0, 4)
        );
        const u32 uc1 = static_cast<u32>(
            clamp_int(rh.uncalled_pon_cnt[1][f] + rh.uncalled_chi_cnt[1][f], 0, 4)
        );
        const u32 uc2 = static_cast<u32>(
            clamp_int(rh.uncalled_pon_cnt[2][f] + rh.uncalled_chi_cnt[2][f], 0, 4)
        );
        const u32 c62 = held_disc ? static_cast<u32>(clamp_int(sh.ukeire_dora[f], 0, 16)) : 0U;
        const u32 w4 = static_cast<u32>(clamp_int(rh.opp_post_riichi_ted[0][f], 0, 4)) |
            (static_cast<u32>(clamp_int(rh.opp_post_riichi_tsumo[0][f], 0, 4)) << 3U) |
            (static_cast<u32>(clamp_int(rh.opp_post_riichi_ted[1][f], 0, 4)) << 6U) |
            (static_cast<u32>(clamp_int(rh.opp_post_riichi_tsumo[1][f], 0, 4)) << 9U) |
            (static_cast<u32>(clamp_int(rh.opp_post_riichi_ted[2][f], 0, 4)) << 12U) |
            (static_cast<u32>(clamp_int(rh.opp_post_riichi_tsumo[2][f], 0, 4)) << 15U) |
            (uc0 << 18U) | (uc1 << 21U) | (uc2 << 24U) | (c62 << 27U);

        const auto fs_code = [&](int o) noexcept -> u32 {
            const int fs = rh.opp_first_slot[o][f];
            return (fs >= 0) ? static_cast<u32>(clamp_int(18 - fs, 0, 18)) : 0U;
        };
        const u32 w5 = fs_code(0) | (fs_code(1) << 5U) | (fs_code(2) << 10U) |
            (static_cast<u32>(rh.uncalled_rec_i[0][f]) << 15U) |
            (static_cast<u32>(rh.uncalled_rec_i[1][f]) << 20U) |
            (static_cast<u32>(rh.uncalled_rec_i[2][f]) << 25U);

        const u32 w6 = turn_recency_code(dc1, ctx.last_disc_slot[s1][f]) |
            (turn_recency_code(dc1, ctx.last_ted_slot[s1][f]) << 6U) |
            (turn_recency_code(dc2, ctx.last_disc_slot[s2][f]) << 12U) |
            (turn_recency_code(dc2, ctx.last_ted_slot[s2][f]) << 18U) |
            (turn_recency_code(dc3, ctx.last_disc_slot[s3][f]) << 24U);

        float max_suji_d = 0.0F;
        const bool stash_v8 = want_v8_opp_danger && (state.players.hand[actor][f] > 0);
        for (int o = 0; o < 3; ++o) {
            const bool opp_act = ((rh.active_threat_mask >> static_cast<u32>(o)) & 1U) != 0U;
            if (!opp_act && !stash_v8) {
                continue;
            }
            const float d = v8_opp_tile_suji_danger(f, rh.genbutsu_full[o], seen[f]);
            if (stash_v8) {
                tpo.opp_danger[o][f] = d;
            }
            if (opp_act && d > max_suji_d) {
                max_suji_d = d;
            }
        }
        tpo.tile_danger34[f] = max_suji_d;
        const u32 c60 = (ctx.meld_max_call_pos[f] > 0)
            ? static_cast<u32>(clamp_int(ctx.cur_step - ctx.meld_max_call_pos[f], 0, 255) + 1)
            : 0U;
        const u32 w7 = turn_recency_code(dc3, ctx.last_ted_slot[s3][f]) |
            (turn_recency_code(dc0, ctx.last_disc_slot[s0][f]) << 6U) | (c60 << 12U) |
            (col108_code(max_suji_d) << 21U);

        const u32 words[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
        for (int w = 0; w < 8; ++w) {
            out_tok_tile_u32[tok_tile_word_index(w, f)] = words[w];
        }
    }
}

inline void encode_meta_v71_seats(
    const State& state,
    const v71_detail::ContextV71& ctx,
    const ShantenOutV71& sh,
    bool public_view,
    const int rank_of[kPlayers],
    u16* meta_u16
) noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;
    const int actor = ctx.actor;
    const int round_wind = (static_cast<int>(state.round.round) / 4) % 4;
    const int actor_pts = state.round.score[actor] * 100;
    const bool any_call = state.legal_action_mask[kActionPon] != 0U ||
        state.legal_action_mask[kActionPonRed] != 0U ||
        state.legal_action_mask[kActionOpenKan] != 0U ||
        any_action_legal(state, kActionChiL, kActionChiRRed) ||
        any_action_legal(state, kTileTypesWithRed, kActionTsumogiri - 1);
    bool any_rii = false;
    if (!public_view && ctx.active && state.legal_action_mask[kActionRiichi] != 0U) {
        for (int t37 = 0; t37 < kTileTypesWithRed; ++t37) {
            if (state.legal_action_mask[t37] != 0U &&
                ((sh.riichi_tenpai_mask >> static_cast<u32>(tile_face(t37))) & 1ULL) != 0ULL) {
                any_rii = true;
                break;
            }
        }
        const int ld = static_cast<int>(state.round.last_draw);
        if (!any_rii && state.legal_action_mask[kActionTsumogiri] != 0U && ld >= 0 &&
            ld < kTileTypesWithRed &&
            ((sh.riichi_tenpai_mask >> static_cast<u32>(tile_face(ld))) & 1ULL) != 0ULL) {
            any_rii = true;
        }
    }

    for (int rel = 0; rel < kPlayers; ++rel) {
        const int seat = (actor + rel) & 3;
        u16* const r = meta_u16 + static_cast<std::size_t>(rel) * kTpuTokenWidthV72;
        const int s_pts = state.round.score[seat] * 100;
        const int dcnt = static_cast<int>(state.players.discard_counts[seat]);
        const int dden = dcnt > 0 ? dcnt : 1;
        r[rel] = kBf16One;
        r[4 + (static_cast<int>(state.round.seat_wind[seat]) & 3)] = kBf16One;
        r[8 + (static_cast<int>(state.round.init_wind[seat]) & 3)] = kBf16One;
        r[12] = bf16(clampf(fdiv_exact(flt(s_pts), 100000.0F), -0.5F, 1.5F));
        r[13] = bf16(clampf(flt(s_pts - 25000) * (1.0F / 8192.0F), -4.0F, 8.0F));
        r[14] = bf16(clampf(flt(s_pts - 30000) * (1.0F / 8192.0F), -4.0F, 6.0F));
        r[15] = bf16(clampf(flt(s_pts - actor_pts) * (1.0F / 8192.0F), -8.0F, 8.0F));
        r[16] = bf16(clampf(flt(s_pts - actor_pts) * (1.0F / 2048.0F), -1.0F, 1.0F));
        r[17] = bf16(clampf(flt(s_pts) * (1.0F / 8192.0F), -1.0F, 1.0F));
        r[18] = bf16_b(s_pts >= 30000);
        r[19] = bf16_b(s_pts < 1000);
        r[20 + (rank_of[seat] - 1)] = kBf16One;
        r[24] = bf16_b(rel != 0 && state.round.init_wind[seat] < state.round.init_wind[actor]);
        r[25] = bf16_b(static_cast<int>(state.round.seat_wind[seat]) == round_wind);
        r[26] = bf16_b(state.players.riichi[seat] != 0);
        r[27] = bf16_b(state.players.riichi_declared[seat] != 0);
        r[28] = bf16_b(state.players.double_riichi[seat] != 0);
        r[29] = bf16_b(state.players.ippatsu[seat] != 0);
        r[30] = bf16_b(ctx.riichi_tile_called[seat]);
        r[31] = bf16_b(state.players.is_hand_concealed[seat] != 0);
        r[32] = bf16(flt(state.players.meld_counts[seat]) * 0.25F);
        r[33] = bf16(flt(state.players.meld_counts[seat] - ctx.ankan_cnt[seat]) * 0.25F);
        r[34] = bf16(flt(state.players.n_kan[seat]) * 0.25F);
        r[35] = bf16(fmin_f32(2.0F, flt(ctx.doras_owned[seat]) * 0.125F));
        r[36] = bf16(fdiv_exact(flt(ctx.aka_owned[seat]), 3.0F));
        r[37] = bf16(fdiv_exact(flt(dcnt), 24.0F));
        r[38] = bf16(fdiv_exact(flt(ctx.tedashi_cnt[seat]), flt(dden)));
        if (state.players.riichi[seat] && ctx.riichi_disc_slot[seat] >= 0) {
            const int r_age = clamp_int(dcnt - 1 - ctx.riichi_disc_slot[seat], 0, 18);
            r[39] = bf16(fdiv_exact(flt(r_age), 18.0F));
        }
        r[40] = bf16_b(static_cast<int>(state.round.last_player) == seat);
        r[41] = bf16_b(ctx.last_disc_tedashi[seat]);
        r[42] = bf16_b(ctx.last_disc_dora[seat]);
        if (ctx.last_public[seat] > 0) {
            r[43] = kRecencyStepLut[clamp_int(ctx.cur_step - ctx.last_public[seat], 0, 255)];
        }
        if (ctx.last_call[seat] > 0) {
            r[44] = kRecencyStepLut[clamp_int(ctx.cur_step - ctx.last_call[seat], 0, 255)];
        }
        for (int g = 0; g < 4; ++g) {
            r[45 + g] = bf16(fdiv_exact(flt(ctx.suit_disc_cnt[seat][g]), flt(dden)));
        }
        r[49] = bf16_b(ctx.melds_all_tanyao[seat]);
        r[50] = bf16_b(ctx.melds_has_yakuhai[seat]);
        r[51] = bf16_b(ctx.melds_single_suit[seat]);
        if (rel != 0 && !public_view) {
            int gh = 0;
            for (int f = 0; f < kTileTypes; ++f) {
                if (((ctx.genbutsu[seat] >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                    gh += static_cast<int>(state.players.hand[actor][f]);
                }
            }
            r[52] = bf16(fdiv_exact(flt(gh), 14.0F));
        }
        if (rel == 0 && !public_view) {
            const bool fur_p = state.players.furiten_by_pass[actor] != 0;
            const bool act_r = state.players.riichi[actor] != 0;
            const bool can_win = state.legal_action_mask[kActionTsumo] != 0U ||
                state.legal_action_mask[kActionRon] != 0U;
            r[53] = bf16_b(state.players.furiten_by_discard[actor] != 0);
            r[54] = bf16_b(fur_p && !act_r);
            r[55] = bf16_b(fur_p && act_r);
            r[56] = bf16_b(ctx.active && can_win);
            r[57] = bf16_b(any_rii);
            r[58] = bf16_b(ctx.active && state.legal_action_mask[kActionKyuushu] != 0U);
            r[59] = bf16_b(ctx.active && any_call);
        }
        r[60] = bf16_b(ctx.nagashi_intact[seat]);
    }
}

inline void encode_meta_match_row(
    const State& state,
    const RuleConfig& rules,
    const V72EncodeMeta& meta,
    const v71_detail::ContextV71& ctx,
    const ShantenOutV71& sh,
    const RiverHistPacked& rh,
    bool public_view,
    const int order[kPlayers],
    const int rank_of[kPlayers],
    float hero_draws_norm,
    u16* m
) noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;
    const int actor = ctx.actor;
    const int dealer = static_cast<int>(state.round.dealer);
    const int round_idx = static_cast<int>(state.round.round);
    const int round_wind = (round_idx / 4) % 4;
    const int rlim = static_cast<int>(state.round.round_limit);
    const int wall_rem =
        clamp_int(state.round.next_deck_ix - static_cast<int>(state.round.last_deck_ix) + 1, 0, 70);
    int tot_kan = 0;
    int p_kan = 0;
    int tot_meld = 0;
    int n_riichi = 0;
    int n_open_callers = 0;
    for (int p = 0; p < kPlayers; ++p) {
        tot_kan += static_cast<int>(state.players.n_kan[p]);
        p_kan += state.players.n_kan[p] > 0 ? 1 : 0;
        tot_meld += static_cast<int>(state.players.meld_counts[p]);
        n_riichi += state.players.riichi[p] ? 1 : 0;
        n_open_callers += rh.open_mc[p] > 0 ? 1 : 0;
    }
    int doras_seen = 0;
    for (int f = 0; f < kTileTypes; ++f) {
        doras_seen += static_cast<int>(ctx.tiles_seen[f]) * static_cast<int>(ctx.dora_mult[f]);
    }
    for (int r = 0; r < 3; ++r) {
        doras_seen += (((ctx.own_red_mask | ctx.pub_red_mask) >> static_cast<u32>(r)) & 1U) ? 1 : 0;
    }
    const int actor_pts = state.round.score[actor] * 100;
    const int s1_pts = state.round.score[order[0]] * 100;
    const int s4_pts = state.round.score[order[3]] * 100;
    const int ar = rank_of[actor] - 1;
    const int s_abv = ar > 0 ? state.round.score[order[ar - 1]] * 100 : actor_pts;
    const int s_blw = ar < 3 ? state.round.score[order[ar + 1]] * 100 : actor_pts;
    const int tbonus = static_cast<int>(state.round.kyotaku) * 1000 + state.round.honba * 300;
    const bool is_dlr = actor == dealer;

    m[round_wind < 2 ? round_wind : 2] = kBf16One;
    m[3 + (round_idx & 3)] = kBf16One;
    m[7] = bf16(clampf(fdiv_exact(flt(round_idx), flt(rlim > 0 ? rlim : 1)), 0.0F, 1.5F));
    m[8] = bf16_b(rlim >= 7);
    m[9] = bf16_b(round_idx == rlim);
    m[10] = bf16_b(round_idx > rlim);
    m[11] = bf16_b(round_idx >= rlim + 4);
    m[12] = bf16(clampf(flt(state.round.honba) * 0.125F, 0.0F, 2.0F));
    m[13] = bf16(clampf(flt(state.round.kyotaku) * 0.25F, 0.0F, 2.5F));
    m[14] = bf16(clampf(flt(tbonus) * (1.0F / 4096.0F), 0.0F, 4.0F));
    m[15] = bf16(fdiv_exact(flt(wall_rem), 70.0F));
    m[16] = bf16_b(wall_rem < 4);
    m[17] = bf16_b(wall_rem == 0 && !state.round.can_after_kan);
    m[18] = bf16_b(state.round.can_after_kan != 0);
    m[19] = bf16_b(tot_meld == 0 && state.players.discard_counts[actor] == 0 && wall_rem >= 66);
    m[20] = bf16(flt(tot_kan) * 0.25F);
    m[21] = bf16_b(tot_kan == 4 && p_kan >= 2);
    if (ctx.active) {
        const int ph =
            (ctx.is_discard_node || (!public_view && state.legal_action_mask[kActionTsumo] != 0U))
            ? 22
            : (state.round.kan_declared ? 24 : 23);
        m[ph] = kBf16One;
    }
    m[25] = bf16(flt(n_riichi) * 0.25F);
    m[26] = bf16(fdiv_exact(flt(ctx.dora_count), 5.0F));
    m[27] = bf16(clampf(fdiv_exact(flt(ctx.dora_count * 4 + 3 - doras_seen), 23.0F), 0.0F, 1.0F));
    m[28] = bf16(clampf(flt(actor_pts - 25000) * (1.0F / 8192.0F), -4.0F, 8.0F));
    m[29] = bf16(clampf(flt(actor_pts - 30000) * (1.0F / 8192.0F), -4.0F, 6.0F));
    m[30] = bf16(clampf(flt(s1_pts - 30000) * (1.0F / 8192.0F), -3.0F, 6.0F));
    m[31] = bf16_b(s1_pts >= 30000);
    m[32] = bf16(clampf(flt(s4_pts) * (1.0F / 8192.0F), -1.0F, 3.0F));
    m[33] = bf16(clampf(flt(s1_pts - s4_pts) * (1.0F / 32768.0F), 0.0F, 3.0F));
    m[34] = bf16(clampf(flt(s1_pts - actor_pts) * (1.0F / 8192.0F), 0.0F, 8.0F));
    m[35] = bf16(clampf(flt(s1_pts - actor_pts) * (1.0F / 2048.0F), 0.0F, 1.0F));
    m[36] = bf16(clampf(flt(s_abv - actor_pts) * (1.0F / 8192.0F), 0.0F, 8.0F));
    m[37] = bf16(clampf(flt(s_abv - actor_pts) * (1.0F / 2048.0F), 0.0F, 1.0F));
    m[38] = bf16(clampf(flt(actor_pts - s_blw) * (1.0F / 8192.0F), 0.0F, 8.0F));
    m[39] = bf16(clampf(flt(actor_pts - s_blw) * (1.0F / 2048.0F), 0.0F, 1.0F));
    m[40] = bf16(clampf(flt(actor_pts - s4_pts) * (1.0F / 8192.0F), 0.0F, 8.0F));
    m[41] = bf16(clampf(flt(actor_pts - s4_pts) * (1.0F / 2048.0F), 0.0F, 1.0F));
    m[42] = bf16_b(ar > 0 && (s_abv - actor_pts) <= 1000 + tbonus);
    m[43] = bf16_b(ar > 0 && (s_abv - actor_pts) <= (is_dlr ? 12000 : 8000) + tbonus);
    m[44] = bf16_b(ar > 0 && (s_abv - actor_pts) <= (is_dlr ? 18000 : 12000) + tbonus);
    m[45] = bf16_b(ar < 3 && (actor_pts - s4_pts) <= 8000);
    if (!public_view) {
        m[46 + clamp_int(static_cast<int>(sh.full_sh), -1, 6) + 1] = kBf16One;
        m[54] = bf16(fmin_f32(1.5F, flt(sh.max_best_ukeire) * (1.0F / 32.0F)));
        m[55] = bf16(fmin_f32(1.5F, flt(sh.best_tenpai_wait_live) * (1.0F / 16.0F)));
        m[56] = bf16_b(ctx.is_discard_node && sh.riichi_tenpai_mask != 0ULL);
        m[57] = bf16_b(ctx.is_discard_node && sh.has_clean_tenpai != 0U);
    }
    const int target = static_cast<int>(state.round.target);
    m[58] = bf16_b(!ctx.is_discard_node && ctx.active && target >= 0 && is_red_tile_id(target));
    m[59] = bf16_b(rules.enable_kiriage_mangan);
    m[60] = bf16_b(rules.enable_west_round);
    m[61] = bf16_b(rules.enable_tobi);
    m[62] = bf16_b(rules.enable_agariyame);
    m[63] = bf16_b(public_view);

    float rv12[kRuleVector12Width];
    float rv5[kRuleVectorExt5Width];
    encode_rule_vector_12(rules, meta.rule_meta, rv12);
    encode_rule_vector_ext5(rules, rv5);
    for (int i = 0; i < kRuleVector12Width; ++i) {
        m[64 + i] = bf16(rv12[i]);
    }
    for (int i = 0; i < kRuleVectorExt5Width; ++i) {
        m[76 + i] = bf16(rv5[i]);
    }
    m[81 + clamp_int(meta.lambda_id, 0, kLambdaChoicesV72 - 1)] = kBf16One;
    m[86] = bf16(clampf(meta.lambda_val / 12.0F, 0.0F, 1.5F));
    m[87] = bf16(meta.rule_meta.era_year_norm);
    m[88] = bf16(meta.rule_meta.lobby_skill_tier);
    m[89] = bf16(flt(wall_rem) / 70.0F);
    m[90] = bf16(clampf(flt(state.round.kyotaku) / 8.0F, 0.0F, 1.0F));

    int max_opp_omc = 0;
    int opp_rii_cnt = 0;
    int min_opp_rt = 999;
    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) & 3;
        max_opp_omc = std::max(max_opp_omc, rh.open_mc[op]);
        if (state.players.riichi[op]) {
            ++opp_rii_cnt;
            if (ctx.riichi_disc_slot[op] >= 0 && ctx.riichi_disc_slot[op] < min_opp_rt) {
                min_opp_rt = ctx.riichi_disc_slot[op];
            }
        }
    }
    const i32 sc0 = state.round.score[order[0]];
    const i32 sc1 = state.round.score[order[1]];
    const i32 sc2 = state.round.score[order[2]];
    const i32 sc3 = state.round.score[order[3]];
    m[96] = bf16(hero_draws_norm);
    m[97] = bf16_b(rules.enable_west_round && round_idx >= 7 && sc0 < 300);
    m[98] = bf16_b(rules.enable_agariyame && round_idx >= 7 && (rank_of[dealer] - 1) == 0);
    m[99] = bf16(flt(n_open_callers) * 0.25F);
    m[100] = bf16(clampf(flt(max_opp_omc) * 0.25F, 0.0F, 1.0F));
    m[101] = bf16(fdiv_exact(flt(opp_rii_cnt), 3.0F));
    m[102] = bf16_b(opp_rii_cnt > 0);
    m[103] = min_opp_rt < 999 ? bf16(clampf(fdiv_exact(flt(min_opp_rt + 1), 18.0F), 0.0F, 1.0F))
                              : kBf16Zero;
    m[104] = bf16_b(state.round.kan_declared != 0 || state.round.can_after_kan != 0);
    m[105] = bf16(clampf(flt(tot_kan) * 0.25F, 0.0F, 1.0F));
    m[106] = bf16(clampf(fdiv_exact(flt(sc0 - sc3), 300.0F), 0.0F, 2.0F));
    m[107] = bf16_b(round_idx >= 7);
    m[108] = bf16_b(round_idx >= 4);
    m[109] = bf16_b(round_idx >= 7 && (sc2 - sc3) <= 80);
    m[110] = bf16_b(round_idx >= 7 && (sc0 - sc1) <= 80);
}

inline void encode_meta_v72_seats(
    const State& state,
    const v71_detail::ContextV71& ctx,
    const RiverHistPacked& rh,
    bool hero_is_tenpai_now,
    const int order[kPlayers],
    const int rank_of[kPlayers],
    float hero_draws_norm,
    u16* meta_u16,
    v72_detail::ScoreLadderGrades sl_opp_out[3]
) noexcept {
    using namespace v71_detail;
    const int actor = ctx.actor;
    const int dealer = static_cast<int>(state.round.dealer);
    const int round_wind = (static_cast<int>(state.round.round) / 4) % 4;
    const int ar = rank_of[actor] - 1;

    for (int rel = 0; rel < kPlayers; ++rel) {
        u16* const r = meta_u16 + static_cast<std::size_t>(rel) * kTpuTokenWidthV72;
        const int p = (actor + rel) & 3;
        r[61] = bf16(clampf(flt(rh.seat_tsumo_streak[p]) / 18.0F, 0.0F, 1.0F));
        r[62] = bf16(clampf(flt(rh.seat_post_call_streak[p]) / 18.0F, 0.0F, 1.0F));
        r[63] = bf16(clampf(flt(rh.seat_post_riichi_push[p]) / 6.0F, 0.0F, 1.0F));
        r[64] = bf16(clampf(flt(rh.seat_red5_disc_cnt[p]) / 3.0F, 0.0F, 1.0F));

        const int mc = static_cast<int>(state.players.meld_counts[p]);
        const int p_sw = static_cast<int>(state.round.seat_wind[p]);
        int yak_m = 0;
        int dw_yak = 0;
        bool tanyao_ok = true;
        int suit_mask = 0;
        bool has_hon_m = false;
        int n_chi = 0;
        int n_pk = 0;
        int chi_pos_sum = 0;
        for (int m = 0; m < mc && m < kMaxMelds; ++m) {
            const u16 mw = state.players.melds[p][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            const int tf = meld_target_type(mw);
            const bool is_cm = meld_is_chi(mw);
            const float kind_v =
                is_cm ? 0.25F : (meld_is_pon(mw) ? 0.50F : (meld_is_closed_kan(mw) ? 0.75F : 1.0F));
            const int suit = (tf < 27) ? (tf / 9) : 3;
            const int rank = (tf < 27) ? (tf % 9) : (tf - 27);
            const bool out_m = meld_has_outside(mw);
            const int c0 = 65 + m * 6;
            r[c0 + 0] = bf16(kind_v);
            r[c0 + 1] = bf16(flt(suit) / 3.0F);
            r[c0 + 2] = bf16(flt(rank) / 8.0F);
            r[c0 + 3] = bf16_b(meld_contains_red(mw));
            r[c0 + 4] = bf16(flt(meld_src(mw)) / 3.0F);
            r[c0 + 5] = bf16_b(out_m);
            tanyao_ok = tanyao_ok && !out_m;
            if (suit < 3) {
                suit_mask |= (1 << suit);
            } else {
                has_hon_m = true;
            }
            if (is_cm) {
                ++n_chi;
                chi_pos_sum += chi_index(meld_action(mw)) + 1;
            } else {
                ++n_pk;
            }
            if (tf >= 31 || (tf >= 27 && ((tf - 27) == round_wind || (tf - 27) == p_sw))) {
                ++yak_m;
            }
            if (tf >= 31 && tf <= 33) {
                ++dw_yak;
            } else if (tf >= 27 && tf < 31) {
                dw_yak +=
                    static_cast<int>((tf - 27) == round_wind) + static_cast<int>((tf - 27) == p_sw);
            }
        }
        const int n_suits =
            ((suit_mask & 1) != 0) + ((suit_mask & 2) != 0) + ((suit_mask & 4) != 0);
        r[89] = bf16(clampf(flt(yak_m) * 0.25F, 0.0F, 1.0F));
        r[90] = bf16_b(mc > 0 && tanyao_ok);
        r[91] = bf16_b(mc > 0 && n_suits == 1);
        r[92] = bf16_b(mc > 0 && n_suits == 1 && yak_m == 0 && !tanyao_ok);
        r[93] = bf16(clampf(flt(mc) * 0.25F, 0.0F, 1.0F));
        r[94] = bf16_b(state.players.riichi[p] != 0);
        r[95] = bf16_b(state.players.is_hand_concealed[p] != 0);

        const int omc = rh.open_mc[p];
        const int dcp = static_cast<int>(state.players.discard_counts[p]);
        const int s_discs =
            ctx.suit_disc_cnt[p][0] + ctx.suit_disc_cnt[p][1] + ctx.suit_disc_cnt[p][2];
        float other_r = 0.0F;
        if (dcp > 0 && n_suits <= 1) {
            const int keep = (n_suits == 1)
                ? ctx.suit_disc_cnt[p]
                                   [((suit_mask & 1) != 0) ? 0 : (((suit_mask & 2) != 0) ? 1 : 2)]
                : std::min(
                      {ctx.suit_disc_cnt[p][0], ctx.suit_disc_cnt[p][1], ctx.suit_disc_cnt[p][2]}
                  );
            other_r = fdiv_exact(flt(s_discs - keep), flt(dcp));
        }
        const bool chin = (omc >= 2 && n_suits == 1 && !has_hon_m) ||
            (omc >= 1 && n_suits == 1 && !has_hon_m && other_r >= 0.70F);
        const bool hon = (omc >= 2 && n_suits == 1 && has_hon_m) ||
            (omc >= 1 && has_hon_m && n_suits <= 1 && other_r >= 0.65F);
        const bool toi = omc >= 1 && n_chi == 0 && (omc >= 2 || n_pk >= 1);
        const float pc_n =
            omc > 0 ? clampf(fdiv_exact(flt(rh.pc_tsumo_streak[p]), 12.0F), 0.0F, 1.0F) : 0.0F;
        const float dw_y = clampf(flt(dw_yak) * 0.25F, 0.0F, 1.0F);

        if (rel == 0) {
            const int d_a =
                ar > 0 ? (state.round.score[order[ar - 1]] - state.round.score[actor]) : 0;
            const int d_b =
                ar < 3 ? (state.round.score[actor] - state.round.score[order[ar + 1]]) : 0;
            const float h_lw = clampf(
                v72_detail::bf16_bits_to_float(meta_u16[4 * kTpuTokenWidthV72 + 55]),
                0.0F,
                1.0F
            );
            r[96] = bf16(hero_draws_norm);
            r[97] = bf16(fdiv_exact(flt(ar), 3.0F));
            r[98] = ar > 0 ? bf16(clampf(fdiv_exact(flt(d_a), 300.0F), 0.0F, 1.0F)) : kBf16Zero;
            r[99] = ar < 3 ? bf16(clampf(fdiv_exact(flt(d_b), 300.0F), 0.0F, 1.0F)) : kBf16Zero;
            r[100] = bf16(h_lw);
            r[101] = bf16(pc_n);
            r[102] = bf16(dw_y);
            r[103] = bf16_b(chin);
            r[104] = bf16_b(hon);
            r[105] = bf16_b(toi);
            r[106] = bf16_b(hero_is_tenpai_now);
            r[107] = bf16_b((meta_u16[53] != 0U) || (meta_u16[54] != 0U) || (meta_u16[55] != 0U));
        } else {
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
            sl_opp_out[o] = sl;
            r[96] = bf16(fdiv_exact(flt(sl.by_direct_ron), 13.0F));
            r[97] = bf16(fdiv_exact(flt(sl.by_other_ron), 13.0F));
            r[98] = bf16(fdiv_exact(flt(sl.by_tsumo), 13.0F));
            r[99] = bf16(fdiv_exact(flt(sl.passed_by_ron), 13.0F));
            r[100] = bf16(fdiv_exact(flt(sl.passed_by_tsumo), 13.0F));
            const int rslot = ctx.riichi_disc_slot[p];
            const bool r_ok = state.players.riichi[p] && rslot >= 0;
            r[101] = r_ok ? bf16(clampf(fdiv_exact(flt(rslot + 1), 18.0F), 0.0F, 1.0F)) : kBf16Zero;
            r[102] = r_ok ? bf16(river_is_tsumogiri(state.players.river[p][rslot]) ? -1.0F : 1.0F)
                          : kBf16Zero;
            const bool r_st = state.players.riichi[p] && rh.riichi_step[p] >= 0;
            r[103] = r_st
                ? bf16(clampf(fdiv_exact(flt(rh.rstep - rh.riichi_step[p]), 72.0F), 0.0F, 1.0F))
                : kBf16Zero;
            const int gcnt = v72_detail::popcnt64_v72(rh.genbutsu_full[o] & kMask34);
            r[104] = bf16(fdiv_exact(flt(gcnt), 34.0F));
            r[105] = bf16(pc_n);
            r[106] = bf16(dw_y);
            r[107] = bf16_b(chin);
            r[108] = bf16_b(hon);
            r[109] = bf16_b(toi);
            r[110] = n_chi > 0 ? bf16(fdiv_exact(flt(chi_pos_sum), 3.0F * flt(n_chi))) : kBf16Zero;
            r[111] = bf16_b(omc > 0 && rh.has_pf_ted[p] != 0U);
        }
    }
}

inline void encode_stage2b_ryukyoku_and_win(
    const State& state,
    const RuleConfig& rules,
    int actor,
    int wall_rem,
    const AgariCertRuleParams& cert_rules,
    const int live_or_unseen[kTileTypes],
    bool dora_match_v73,
    u16* meta_u16,
    V72SharedForV73* v73_shared_opt
) noexcept {
    const int dealer = static_cast<int>(state.round.dealer);
    const int round_idx = static_cast<int>(state.round.round);
    const int actor_mc = static_cast<int>(state.players.meld_counts[actor]);
    const int target = static_cast<int>(state.round.target);
    u16* const m38 = meta_u16 + 4 * kTpuTokenWidthV72;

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
    if (v73_shared_opt != nullptr) {
        v73_shared_opt->ryukyoku = ry;
        v73_shared_opt->has_ryukyoku = true;
    }
    m38[118] = bf16(ry.match38_118_tenpai_1v3_gain);
    m38[119] = bf16(ry.match38_119_tenpai_2v2_gain);
    m38[120] = bf16(ry.match38_120_tenpai_3v1_gain);
    m38[121] = bf16(ry.match38_121_noten_1v3_loss);
    m38[122] = bf16(ry.match38_122_noten_2v2_loss);
    m38[123] = bf16(ry.match38_123_noten_3v1_loss);
    m38[124] = bf16(ry.match38_124_noten_ends_4th);
    m38[125] = bf16(ry.match38_125_noten_locks_1st_ends);
    const float opp_ry[3][3] = {
        {ry.opp0_noten_drops_below_hero,
         ry.opp0_tenpai_passes_hero,
         ry.opp0_is_dealer_renchan_risk},
        {ry.opp1_noten_drops_below_hero,
         ry.opp1_tenpai_passes_hero,
         ry.opp1_is_dealer_renchan_risk},
        {ry.opp2_noten_drops_below_hero,
         ry.opp2_tenpai_passes_hero,
         ry.opp2_is_dealer_renchan_risk},
    };
    for (int o = 0; o < 3; ++o) {
        u16* const ro = meta_u16 + static_cast<std::size_t>(o + 1) * kTpuTokenWidthV72;
        ro[112] = bf16(opp_ry[o][0]);
        ro[113] = bf16(opp_ry[o][1]);
        ro[114] = bf16(opp_ry[o][2]);
    }

    const bool can_tsumo = (state.legal_action_mask[kActionTsumo] != 0U);
    const bool can_ron = (state.legal_action_mask[kActionRon] != 0U);
    if (!can_ron && !can_tsumo) {
        return;
    }
    int hero_full[kTileTypes];
    for (int f = 0; f < kTileTypes; ++f) {
        hero_full[f] = static_cast<int>(state.players.hand[actor][f]);
    }
    v72_detail::v72_add_melds_face34(state.players.melds[actor], actor_mc, hero_full);
    const int win_face = (target >= 0 && target < kTileTypesWithRed) ? to_tile_type(target) : -1;
    if (!can_tsumo && win_face >= 0 && win_face < kTileTypes) {
        ++hero_full[win_face];
    }
    i8 state_ind[kMaxDoraIndicators];
    i8 state_ura[kMaxDoraIndicators];
    dora_indicators_for_state(state, state_ind, state_ura);
    const bool actor_rii = (state.players.riichi[actor] != 0);
    int num_omote = 0;
    int obs_ura_k = 0;
    for (int d = 0; d < kMaxDoraIndicators; ++d) {
        const int di = static_cast<int>(state_ind[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            ++num_omote;
            if (actor_rii && rules.enable_ura_dora) {
                const int ui = static_cast<int>(state_ura[d]);
                if (ui >= 0 && ui < kTileTypesWithRed) {
                    obs_ura_k += hero_full[v72_detail::dora_next_face(to_tile_type(ui))];
                }
            }
        }
    }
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
    ow_in.pure_first_turn = is_uninterrupted_first_turn(state, state.round.next_deck_ix);
    ow_in.pao_active =
        v72_detail::v72_pao_active_from_melds(state.players.melds[actor], actor_mc, rules);
    ow_in.num_ura_slots = rules.enable_ura_dora ? num_omote : 0;
    ow_in.cert_rules = cert_rules;
    const OfferedWinV72Out ow = compute_v72_offered_win_features(ow_in, live_or_unseen, hero_full);
    if (v73_shared_opt != nullptr && dora_match_v73) {
        v73_shared_opt->offered_win = ow;
        v73_shared_opt->has_offered_win = true;
    }
    meta_u16[112] = bf16(ow.seat34_112_han_norm);
    meta_u16[113] = bf16(ow.seat34_113_pts_norm);
    meta_u16[114] = bf16(ow.seat34_114_post_rank);
    meta_u16[115] = bf16(ow.seat34_115_rank_gain);
    m38[112] = bf16(ow.match38_112_ends_game);
    m38[113] = bf16(ow.match38_113_escapes_4th);
    m38[114] = bf16(ow.match38_114_is_cert_bottom);
    m38[115] = bf16(ow.match38_115_wins_1st);
    m38[116] = bf16(ow.match38_116_still_4th_ends);
}

inline void encode_stage2b_dama_and_claim(
    const Tables& tables,
    const State& state,
    const RuleConfig& rules,
    const v71_detail::ContextV71& ctx,
    const ShantenOutV71& sh,
    const RiverHistPacked& rh,
    const TilePassOut& tpo,
    const int live_or_unseen[kTileTypes],
    int unseen_total,
    int wall_rem,
    int hero_draws_left,
    bool dora_match_v73,
    const AgariCertRuleParams& cert_rules,
    u32* out_tok_tile_u32,
    u16* meta_u16,
    V72SharedForV73* v73_shared_opt,
    u16* out_v8_ext_bf16
) noexcept {
    const int actor = ctx.actor;
    const int round_idx = static_cast<int>(state.round.round);
    const int round_wind = (round_idx / 4) % 4;
    const int sw_actor = static_cast<int>(state.round.seat_wind[actor]) & 3;
    const int actor_mc = static_cast<int>(state.players.meld_counts[actor]);
    const int target = static_cast<int>(state.round.target);
    const u64 tenpai_disc_mask =
        (state.players.riichi[actor] == 0 && tables.valid()) ? tpo.tenpai_disc_mask : 0ULL;
    const u64 own_wait_mask =
        (state.players.riichi[actor] == 0 && tables.valid()) ? tpo.own_wait_mask : 0ULL;
    const bool need_dama = (tenpai_disc_mask != 0ULL) || (own_wait_mask != 0ULL);
    const bool can_pon = (state.legal_action_mask[kActionPon] != 0U);
    const bool can_pon_red = (state.legal_action_mask[kActionPonRed] != 0U);
    const bool can_chi_l = (state.legal_action_mask[kActionChiL] != 0U);
    const bool can_chi_l_red = (state.legal_action_mask[kActionChiLRed] != 0U);
    const bool can_chi_m = (state.legal_action_mask[kActionChiM] != 0U);
    const bool can_chi_m_red = (state.legal_action_mask[kActionChiMRed] != 0U);
    const bool can_chi_r = (state.legal_action_mask[kActionChiR] != 0U);
    const bool can_chi_r_red = (state.legal_action_mask[kActionChiRRed] != 0U);
    const bool need_claim = (can_pon || can_pon_red || can_chi_l || can_chi_l_red || can_chi_m ||
                             can_chi_m_red || can_chi_r || can_chi_r_red) &&
        target >= 0 && target < kTileTypesWithRed && actor_mc < kMaxMelds && tables.valid();
    if (!need_dama && !need_claim) {
        return;
    }

    i8 omote_dora[kTileTypes] = {};
    for (int d = 0; d < kMaxDoraIndicators; ++d) {
        const int di = static_cast<int>(state.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            ++omote_dora[v72_detail::dora_next_face(to_tile_type(di))];
        }
    }
    i8 h37[kTileTypesWithRed];
    std::memcpy(h37, state.players.hand_with_red[actor], sizeof(h37));
    const bool actor_conc = (state.players.is_hand_concealed[actor] != 0);
    u32* const s2 = out_tok_tile_u32 + kTokTileS2Offset;

    if (need_dama) {
        DamaScoreCtxV72 sctx{};
        for (int p = 0; p < kPlayers; ++p) {
            sctx.scores_pts[p] = static_cast<std::int32_t>(state.round.score[p]) * 100;
            sctx.init_wind[p] = static_cast<std::uint8_t>(state.round.init_wind[p] & 3);
        }
        sctx.actor = actor;
        sctx.dealer = static_cast<int>(state.round.dealer);
        sctx.round_num = round_idx;
        sctx.honba = static_cast<int>(state.round.honba);
        sctx.kyotaku = static_cast<int>(state.round.kyotaku);
        sctx.live_wall = wall_rem;
        sctx.unseen_total = unseen_total;
        sctx.cert_rules = cert_rules;

        int dama_slots = 0;
        auto emit_dama = [&](int row_idx, const DamaWaitV72Out& dw) noexcept {
            const u16 c112 = bf16(dw.dama_yaku_live_frac);
            const u32 c120 = static_cast<u32>(
                clamp_int(static_cast<int>(dw.riichi_stick_rank_risk * 3.0F + 0.5F), 0, 3)
            );
            out_tok_tile_u32[tok_tile_word_index(5, row_idx)] |= c120 << 30U;
            if (dama_slots < kTokDamaMaxSlots) {
                const int k = dama_slots++;
                const auto pack2 = [](float lo, float hi) noexcept -> u32 {
                    return static_cast<u32>(bf16(lo)) | (static_cast<u32>(bf16(hi)) << 16U);
                };
                s2[kTokTileS2DamaOff + 0 * kTokTileS2DamaStride + k] =
                    static_cast<u32>(c112) | (static_cast<u32>(bf16(dw.dama_han_live_avg)) << 16U);
                s2[kTokTileS2DamaOff + 1 * kTokTileS2DamaStride + k] =
                    pack2(dw.riichi_han_live_avg, dw.dama_ron_avg_rank_gain);
                s2[kTokTileS2DamaOff + 2 * kTokTileS2DamaStride + k] =
                    pack2(dw.dama_tsumo_avg_rank_gain, dw.riichi_minus_dama_rank_gain);
                s2[kTokTileS2DamaOff + 3 * kTokTileS2DamaStride + k] =
                    pack2(dw.dama_win_ends_game_frac, dw.dama_win_still_4th_ends_frac);
                s2[kTokTileS2DamaOff + 4 * kTokTileS2DamaStride + k] =
                    pack2(dw.hit_within_1_draw, dw.hit_within_3_draws);
                const int id_w = kTokTileS2DamaRowIdsOff + (k >> 2);
                const u32 id_sh = static_cast<u32>((k & 3) * 8);
                s2[id_w] = (s2[id_w] & ~(0xFFU << id_sh)) | (static_cast<u32>(row_idx) << id_sh);
            }
            s2[kTokTileS2Col112Off + (row_idx >> 1)] |= static_cast<u32>(c112)
                << ((row_idx & 1) != 0 ? 16U : 0U);
            if (out_v8_ext_bf16 != nullptr) {
                v8_put_ext_bf16(out_v8_ext_bf16, row_idx, 0, dw.eff_ron_rank_gain_rel[0]);
                v8_put_ext_bf16(out_v8_ext_bf16, row_idx, 1, dw.eff_ron_rank_gain_rel[1]);
                v8_put_ext_bf16(out_v8_ext_bf16, row_idx, 2, dw.eff_ron_rank_gain_rel[2]);
            }
        };

        float best_dama_han = 0.0F;
        if (tenpai_disc_mask != 0ULL) {
            const bool fuse_v73 = (v73_shared_opt != nullptr) && (out_v8_ext_bf16 == nullptr) &&
                dora_match_v73 && actor_conc && (state.players.riichi[actor] == 0);
            const int n_th = fuse_v73 ? std::popcount(rh.active_threat_mask) : 0;
            for (u64 rem = tenpai_disc_mask; rem != 0ULL; rem &= rem - 1ULL) {
                const int d = std::countr_zero(rem);
                const int rm_idx = (is_five_type(d) && h37[d] <= 0) ? to_red(d) : d;
                if (h37[rm_idx] <= 0) {
                    continue;
                }
                h37[rm_idx] = static_cast<i8>(h37[rm_idx] - 1);
                const u64 wm = v72_detail::v72_wait_mask_13(tables, h37, actor_mc);
                DamaWaitV72Out dw{};
                if (fuse_v73) {
                    const bool fur_d =
                        ((sh.disc_tenpai_furiten_mask >> static_cast<u32>(d)) & 1ULL) != 0ULL;
                    DamaRiichiEvV73Out ev_v73{};
                    v73_fast::compute_v72_and_v73_dama_for_waits(
                        tables,
                        h37,
                        state.players.melds[actor],
                        actor_mc,
                        true,
                        wm,
                        live_or_unseen,
                        round_wind,
                        sw_actor,
                        omote_dora,
                        rules.use_red_fives,
                        rules.enable_single_double_yakuman,
                        sctx,
                        hero_draws_left,
                        fur_d,
                        n_th,
                        dw,
                        ev_v73
                    );
                    v73_shared_opt->tenpai_ev_mask |= 1ULL << static_cast<u32>(d);
                    v73_shared_opt->tenpai_ev_rm_idx[d] = static_cast<u8>(rm_idx);
                    v73_shared_opt->tenpai_wm[d] = wm;
                    v73_shared_opt->tenpai_ev[d] = ev_v73;
                } else {
                    dw = compute_v72_dama_yaku_for_waits(
                        tables,
                        h37,
                        state.players.melds[actor],
                        actor_mc,
                        actor_conc,
                        wm,
                        live_or_unseen,
                        round_wind,
                        sw_actor,
                        omote_dora,
                        rules.use_red_fives,
                        rules.enable_single_double_yakuman,
                        &sctx
                    );
                }
                h37[rm_idx] = static_cast<i8>(h37[rm_idx] + 1);
                emit_dama(d, dw);
                best_dama_han = std::max(best_dama_han, dw.dama_han_live_avg);
            }
        } else {
            for (u64 rem = own_wait_mask; rem != 0ULL; rem &= rem - 1ULL) {
                const int w = std::countr_zero(rem);
                const DamaWaitV72Out dw = compute_v72_dama_yaku_for_waits(
                    tables,
                    h37,
                    state.players.melds[actor],
                    actor_mc,
                    actor_conc,
                    1ULL << static_cast<u32>(w),
                    live_or_unseen,
                    round_wind,
                    sw_actor,
                    omote_dora,
                    rules.use_red_fives,
                    rules.enable_single_double_yakuman,
                    &sctx,
                    true
                );
                emit_dama(w, dw);
                best_dama_han = std::max(best_dama_han, dw.dama_han_live_avg);
            }
        }
        meta_u16[4 * kTpuTokenWidthV72 + 117] = bf16(best_dama_han);
    }

    if (need_claim) {
        ClaimLookaheadV72In cl_in{};
        cl_in.actor = actor;
        cl_in.last_player = static_cast<int>(state.round.last_player);
        cl_in.target = target;
        cl_in.actor_mc = actor_mc;
        cl_in.round_wind = round_wind;
        cl_in.seat_wind = sw_actor;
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
            cl_tile_uke,
            (out_v8_ext_bf16 != nullptr) ? tpo.tile_danger34 : nullptr
        );
        const ClaimSlotV72Out slots[4] = {cl.slot0, cl.slot1, cl.slot2, cl.slot3};
        for (int s = 0; s < 4; ++s) {
            meta_u16[116 + s * 3 + 0] = bf16(slots[s].shanten_gain);
            meta_u16[116 + s * 3 + 1] = bf16(slots[s].best_ukeire_norm);
            meta_u16[116 + s * 3 + 2] = bf16(slots[s].yaku_ready);
        }
        if (out_v8_ext_bf16 != nullptr) {
            for (int s = 0; s < 4; ++s) {
                v8_put_ext_bf16(out_v8_ext_bf16, 34, s, cl.slot_opt_safety[s]);
                v8_put_ext_bf16(out_v8_ext_bf16, 34, 4 + s, cl.slot_min_exit_risk[s]);
            }
            for (int ci = 0; ci < 3; ++ci) {
                for (u64 sm = cl.slot_best_mask[1 + ci]; sm != 0ULL; sm &= sm - 1ULL) {
                    const int f = std::countr_zero(sm);
                    if (f < kTileTypes) {
                        v8_put_ext_bf16(out_v8_ext_bf16, f, 13 + ci, 1.0F);
                    }
                }
            }
        }
        for (u64 pm = cl.best_pon_mask; pm != 0ULL; pm &= pm - 1ULL) {
            const int f = std::countr_zero(pm);
            if (f < kTileTypes) {
                out_tok_tile_u32[tok_tile_word_index(2, f)] |= 1U << 13U;
            }
        }
        for (u64 cm = cl.best_chi_mask; cm != 0ULL; cm &= cm - 1ULL) {
            const int f = std::countr_zero(cm);
            if (f < kTileTypes) {
                out_tok_tile_u32[tok_tile_word_index(2, f)] |= 1U << 14U;
            }
        }
        for (int f = 0; f < kTileTypes; ++f) {
            if (cl_tile_uke[f] > 0U) {
                const u32 u7 = static_cast<u32>(clamp_int(static_cast<int>(cl_tile_uke[f]), 0, 64));
                out_tok_tile_u32[tok_tile_word_index(7, f)] |= u7 << 24U;
            }
        }
    }
}

}  // namespace tok_packed_detail

inline void encode_actor_tokens_v72_packed(
    const Tables& tables,
    const State& state,
    const RuleConfig& rules,
    const V72EncodeMeta& meta,
    bool public_view,
    u32* out_tok_tile_u32,
    u16* out_tok_meta_u16,
    ShantenOutV71* shanten_out_opt = nullptr,
    V72SharedForV73* v73_shared_opt = nullptr,
    u16* out_v8_ext_bf16 = nullptr
) noexcept {
    using namespace tok_packed_detail;
    using namespace v71_detail;

    std::memset(out_tok_tile_u32, 0, static_cast<std::size_t>(kTokTileU32Words) * sizeof(u32));
    std::memset(out_tok_meta_u16, 0, static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16));
    if (out_v8_ext_bf16 != nullptr) {
        std::memset(out_v8_ext_bf16, 0, static_cast<std::size_t>(kTpuTokExtFloatsV8) * sizeof(u16));
    }
    u32* const s2 = out_tok_tile_u32 + kTokTileS2Offset;
    for (int k = 0; k < 4; ++k) {
        s2[kTokTileS2DamaRowIdsOff + k] = 0xFFFFFFFFU;
    }

    ContextV71 ctx;
    prepare_context_v71(state, public_view, ctx);
    ShantenOutV71 sh;
    compute_shanten_v71_fast_cpu(tables, state, ctx, public_view, sh);
    if (shanten_out_opt != nullptr) {
        *shanten_out_opt = sh;
    }
    const int du = sh.max_best_ukeire > 0U ? static_cast<int>(sh.max_best_ukeire) : 1;
    s2[kTokTileS2InvDuOff] = std::bit_cast<u32>(1.0F / flt(du));

    int seen[kTileTypes];
    for (int f = 0; f < kTileTypes; ++f) {
        seen[f] = static_cast<int>(ctx.tiles_seen[f]);
    }
    const int n_dora =
        clamp_int(1 + static_cast<int>(state.round.n_kan_doras), 1, kMaxDoraIndicators);
    u64 dora_mask = 0ULL;
    i8 omote_dora_n[kTileTypes] = {};
    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(state.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            const int df = v72_detail::dora_next_face(to_tile_type(di));
            dora_mask |= 1ULL << static_cast<u32>(df);
            ++omote_dora_n[df];
        }
    }
    bool dora_match_v73 = true;
    if (v73_shared_opt != nullptr) {
        for (int d = n_dora; d < kMaxDoraIndicators; ++d) {
            if (state.round.dora_indicators[d] >= 0) {
                dora_match_v73 = false;
                break;
            }
        }
    }

    RiverHistPacked rh{};
    scan_rivers_packed(state, ctx, rh);
    const bool want_v8_opp =
        (out_v8_ext_bf16 != nullptr) && !public_view && ctx.active && ctx.is_discard_node;
    TilePassOut tpo{};
    encode_tile_words_0_to_108(
        state,
        ctx,
        sh,
        rh,
        seen,
        dora_mask,
        public_view,
        want_v8_opp,
        out_tok_tile_u32,
        tpo
    );

    int order[kPlayers];
    rank_order(state.round, order);
    int rank_of[kPlayers] = {};
    for (int r = 0; r < kPlayers; ++r) {
        rank_of[order[r]] = r + 1;
    }
    const int wall_rem =
        clamp_int(state.round.next_deck_ix - static_cast<int>(state.round.last_deck_ix) + 1, 0, 70);
    const int next_draw_seat = (state.round.target >= 0 && state.round.last_player >= 0)
        ? ((static_cast<int>(state.round.last_player) + 1) & 3)
        : ((ctx.actor + 1) & 3);
    const int hero_draws_left = (wall_rem + 3 - ((ctx.actor - next_draw_seat) & 3)) / 4;
    const float hero_draws_norm = clampf(fdiv_exact(flt(hero_draws_left), 18.0F), 0.0F, 1.0F);

    encode_meta_v71_seats(state, ctx, sh, public_view, rank_of, out_tok_meta_u16);
    encode_meta_match_row(
        state,
        rules,
        meta,
        ctx,
        sh,
        rh,
        public_view,
        order,
        rank_of,
        hero_draws_norm,
        out_tok_meta_u16 + 4 * kTpuTokenWidthV72
    );
    v72_detail::ScoreLadderGrades sl_opp[3] = {};
    encode_meta_v72_seats(
        state,
        ctx,
        rh,
        tpo.hero_is_tenpai_now,
        order,
        rank_of,
        hero_draws_norm,
        out_tok_meta_u16,
        sl_opp
    );

    if (v73_shared_opt != nullptr) {
        v73_shared_opt->valid = true;
        v73_shared_opt->public_view = public_view;
        v73_shared_opt->seen_exact = dora_match_v73;
        v73_shared_opt->has_ryukyoku = false;
        v73_shared_opt->has_offered_win = false;
        v73_shared_opt->actor = ctx.actor;
        v73_shared_opt->pub_red_mask =
            rules.use_red_fives ? static_cast<u32>(ctx.pub_red_mask) : 0U;
        v73_shared_opt->dora_mask = dora_mask;
        std::memcpy(v73_shared_opt->seen, seen, sizeof(seen));
        std::memcpy(v73_shared_opt->omote_dora, omote_dora_n, sizeof(omote_dora_n));
        std::memcpy(v73_shared_opt->passed_mask, rh.passed_mask, sizeof(rh.passed_mask));
        std::memcpy(
            v73_shared_opt->post_riichi_disc,
            rh.post_riichi_disc,
            sizeof(rh.post_riichi_disc)
        );
        std::memcpy(
            v73_shared_opt->pc_tsumo_streak,
            rh.pc_tsumo_streak,
            sizeof(rh.pc_tsumo_streak)
        );
        std::memcpy(v73_shared_opt->first_pr_slot, rh.first_pr_slot, sizeof(rh.first_pr_slot));
        std::memcpy(v73_shared_opt->own_disc_mask, ctx.own_disc_mask, sizeof(ctx.own_disc_mask));
        std::memcpy(
            v73_shared_opt->riichi_disc_slot,
            ctx.riichi_disc_slot,
            sizeof(ctx.riichi_disc_slot)
        );
        std::memcpy(v73_shared_opt->suit_disc_cnt, ctx.suit_disc_cnt, sizeof(ctx.suit_disc_cnt));
        std::memcpy(
            v73_shared_opt->seat_post_riichi_push,
            rh.seat_post_riichi_push,
            sizeof(rh.seat_post_riichi_push)
        );
        std::memcpy(v73_shared_opt->open_mc, rh.open_mc, sizeof(rh.open_mc));
        std::memcpy(v73_shared_opt->genbutsu_full, rh.genbutsu_full, sizeof(rh.genbutsu_full));
        std::memcpy(v73_shared_opt->sl_opp, sl_opp, sizeof(sl_opp));
        std::memcpy(v73_shared_opt->order, order, sizeof(order));
        v73_shared_opt->hero_rank = rank_of[ctx.actor] - 1;
        v73_shared_opt->tenpai_ev_mask = 0ULL;
    }

    if (!public_view && ctx.active) {
        if (want_v8_opp) {
            encode_v8_ext16_reversibility(
                state,
                ctx.actor,
                tpo.opp_danger,
                rh.active_threat_mask,
                out_v8_ext_bf16
            );
        }
        int live_or_unseen[kTileTypes];
        int unseen_total = 0;
        for (int f = 0; f < kTileTypes; ++f) {
            const int lv = clamp_int(4 - seen[f], 0, 4);
            live_or_unseen[f] = lv;
            unseen_total += lv;
        }
        const AgariCertRuleParams cert_rules = agari_cert_rules_from_rule_config(
            rules,
            static_cast<int>(state.round.round_limit),
            kTargetScore * 100
        );
        encode_stage2b_ryukyoku_and_win(
            state,
            rules,
            ctx.actor,
            wall_rem,
            cert_rules,
            live_or_unseen,
            dora_match_v73,
            out_tok_meta_u16,
            v73_shared_opt
        );
        encode_stage2b_dama_and_claim(
            tables,
            state,
            rules,
            ctx,
            sh,
            rh,
            tpo,
            live_or_unseen,
            unseen_total,
            wall_rem,
            hero_draws_left,
            dora_match_v73,
            cert_rules,
            out_tok_tile_u32,
            out_tok_meta_u16,
            v73_shared_opt,
            out_v8_ext_bf16
        );
    }
}

inline void encode_v8_ext16_tokens_packed(
    const Tables& tables,
    const State& state,
    const RuleConfig& rules,
    const V72EncodeMeta& meta,
    bool public_view,
    u32* out_tok_tile_u32,
    u16* out_tok_meta_u16,
    u16* out_tok_ext_39x16,
    ShantenOutV71* shanten_out_opt = nullptr
) noexcept {
    encode_actor_tokens_v72_packed(
        tables,
        state,
        rules,
        meta,
        public_view,
        out_tok_tile_u32,
        out_tok_meta_u16,
        shanten_out_opt,
        nullptr,
        out_tok_ext_39x16
    );
}

// Reference F32 bit-op unpacker matching the Pallas VMEM kernel bit-for-bit.
inline void unpack_actor_tokens_v72_packed_ref(
    const u32* tok_tile_u32,
    const u16* tok_meta_u16,
    u16* out_39x128_u16,
    bool s3_zero_suited_green = false
) noexcept {
    using tok_packed_detail::bf16;
    using tok_packed_detail::bf16_b;
    using tok_packed_detail::unpack_recency_step_f32;
    using tok_packed_detail::unpack_recency_turn_f32;
    using v71_detail::fmin_f32;

    std::memset(out_39x128_u16, 0, static_cast<std::size_t>(kTpuTokenFloatsV72) * sizeof(u16));
    std::memcpy(
        out_39x128_u16 + static_cast<std::size_t>(kTileTypes) * kTpuTokenWidthV72,
        tok_meta_u16,
        static_cast<std::size_t>(kTokMetaU16Elems) * sizeof(u16)
    );

    const u32* const s2 = tok_tile_u32 + kTokTileS2Offset;
    const float inv_du = std::bit_cast<float>(s2[kTokTileS2InvDuOff]);
    constexpr float kInv7 = 1.0F / 7.0F;
    constexpr float kInv3 = 1.0F / 3.0F;
    constexpr float kInv18 = 1.0F / 18.0F;

    for (int r = 0; r < kTileTypes; ++r) {
        u16* const row = out_39x128_u16 + static_cast<std::size_t>(r) * kTpuTokenWidthV72;
        const u32 w0 = tok_tile_u32[tok_tile_word_index(0, r)];
        const u32 w1 = tok_tile_u32[tok_tile_word_index(1, r)];
        const u32 w2 = tok_tile_u32[tok_tile_word_index(2, r)];
        const u32 w3 = tok_tile_u32[tok_tile_word_index(3, r)];
        const u32 w4 = tok_tile_u32[tok_tile_word_index(4, r)];
        const u32 w5 = tok_tile_u32[tok_tile_word_index(5, r)];
        const u32 w6 = tok_tile_u32[tok_tile_word_index(6, r)];
        const u32 w7 = tok_tile_u32[tok_tile_word_index(7, r)];

        const bool valid = (w0 & 1U) != 0U;
        const u32 seen = (w0 >> 1U) & 7U;
        const u32 uke = (w0 >> 4U) & 0xFFU;
        const u32 c18 = (w0 >> 12U) & 7U;
        const u32 c16 = (w0 >> 15U) & 1U;
        const u32 c22 = (w0 >> 16U) & 1U;
        const u32 c91_93 = (w0 >> 17U) & 7U;

        row[0] = bf16(static_cast<float>((w0 >> 20U) & 7U));
        row[1] = bf16_b(((w0 >> 31U) & 1U) != 0U);
        row[4] = bf16(static_cast<float>(seen) * 0.25F);
        row[5] = valid ? bf16(1.0F - static_cast<float>(seen) * 0.25F) : kBf16Zero;
        row[7] = bf16(static_cast<float>((w0 >> 23U) & 7U) * 0.25F);
        row[8] = bf16(static_cast<float>((w0 >> 26U) & 7U) * 0.25F);
        row[9] = bf16(static_cast<float>((w0 >> 29U) & 3U) * 0.5F);
        row[12] = bf16_b(seen == 4U);
        row[13] = bf16_b(seen == 3U);
        row[16] = bf16_b(c16 != 0U);
        row[18] = bf16(static_cast<float>(c18) * kInv7);
        row[22] = bf16_b(c22 != 0U);
        row[24] = bf16(fmin_f32(1.5F, static_cast<float>(uke) * (1.0F / 32.0F)));
        row[63] = bf16(fmin_f32(1.5F, static_cast<float>(uke) * inv_du));
        row[91] = bf16_b((c91_93 & 1U) != 0U);
        row[92] = bf16_b((c91_93 & 2U) != 0U);
        row[93] = bf16_b((c91_93 & 4U) != 0U);
        row[94] = bf16_b(c91_93 != 0U);
        const bool green = s3_zero_suited_green ? (r == 32) : v72_detail::is_green_face(r);
        row[95] = bf16_b(valid && green);
        const float v104 = (c16 != 0U && seen < 4U)
            ? 1.0F
            : ((uke > 0U && c18 == 7U) ? 1.0F : ((uke > 0U && c18 == 6U) ? 0.5F : 0.0F));
        row[104] = bf16(v104);
        row[105] = row[22];
        row[106] = bf16(fmin_f32(1.0F, static_cast<float>(uke) * (1.0F / 32.0F)));

        for (std::size_t b = 0; b < kTokPackedW1Cols.size(); ++b) {
            row[kTokPackedW1Cols[b]] = bf16_b(((w1 >> static_cast<u32>(b)) & 1U) != 0U);
        }
        for (std::size_t b = 0; b < kTokPackedW2FlagCols.size(); ++b) {
            row[kTokPackedW2FlagCols[b]] = bf16_b(((w2 >> static_cast<u32>(b)) & 1U) != 0U);
        }
        row[19] = bf16(static_cast<float>((w2 >> 15U) & 7U) * kInv7);
        row[20] = bf16(static_cast<float>((w2 >> 18U) & 7U) * kInv7);
        row[21] = bf16(static_cast<float>((w2 >> 21U) & 7U) * kInv7);
        row[25] = bf16(static_cast<float>((w2 >> 24U) & 31U) * (1.0F / 16.0F));
        row[99] = bf16(static_cast<float>((w2 >> 29U) & 7U) * 0.25F);

        row[29] = bf16(static_cast<float>((w3 >> 0U) & 3U) * 0.5F);
        row[35] = bf16(static_cast<float>((w3 >> 2U) & 3U) * 0.5F);
        row[41] = bf16(static_cast<float>((w3 >> 4U) & 3U) * 0.5F);
        row[46] = bf16(static_cast<float>((w3 >> 6U) & 7U) * 0.25F);
        row[47] = bf16(static_cast<float>((w3 >> 9U) & 7U) * 0.25F);
        row[48] = bf16(static_cast<float>((w3 >> 12U) & 7U) * 0.25F);
        row[49] = bf16(static_cast<float>((w3 >> 15U) & 7U) * 0.25F);
        row[64] = bf16(static_cast<float>((w3 >> 18U) & 7U) * 0.25F);
        row[65] = bf16(static_cast<float>((w3 >> 21U) & 7U) * 0.25F);
        row[66] = bf16(static_cast<float>((w3 >> 24U) & 7U) * 0.25F);
        row[103] = bf16(static_cast<float>((w3 >> 27U) & 3U) * kInv3);
        row[107] = bf16(static_cast<float>((w3 >> 29U) & 3U) * 0.5F);

        row[70] = bf16(static_cast<float>((w4 >> 0U) & 7U) * 0.25F);
        row[71] = bf16(static_cast<float>((w4 >> 3U) & 7U) * 0.25F);
        row[72] = bf16(static_cast<float>((w4 >> 6U) & 7U) * 0.25F);
        row[73] = bf16(static_cast<float>((w4 >> 9U) & 7U) * 0.25F);
        row[74] = bf16(static_cast<float>((w4 >> 12U) & 7U) * 0.25F);
        row[75] = bf16(static_cast<float>((w4 >> 15U) & 7U) * 0.25F);
        row[79] = bf16(static_cast<float>((w4 >> 18U) & 7U) * 0.25F);
        row[81] = bf16(static_cast<float>((w4 >> 21U) & 7U) * 0.25F);
        row[83] = bf16(static_cast<float>((w4 >> 24U) & 7U) * 0.25F);
        row[62] = bf16(static_cast<float>((w4 >> 27U) & 31U) * 0.125F);

        row[67] = bf16(static_cast<float>((w5 >> 0U) & 31U) * kInv18);
        row[68] = bf16(static_cast<float>((w5 >> 5U) & 31U) * kInv18);
        row[69] = bf16(static_cast<float>((w5 >> 10U) & 31U) * kInv18);
        row[80] = bf16(static_cast<float>((w5 >> 15U) & 31U) * kInv18);
        row[82] = bf16(static_cast<float>((w5 >> 20U) & 31U) * kInv18);
        row[84] = bf16(static_cast<float>((w5 >> 25U) & 31U) * kInv18);
        row[120] = bf16(static_cast<float>((w5 >> 30U) & 3U) * kInv3);

        row[30] = bf16(unpack_recency_turn_f32((w6 >> 0U) & 63U));
        row[31] = bf16(unpack_recency_turn_f32((w6 >> 6U) & 63U));
        row[36] = bf16(unpack_recency_turn_f32((w6 >> 12U) & 63U));
        row[37] = bf16(unpack_recency_turn_f32((w6 >> 18U) & 63U));
        row[42] = bf16(unpack_recency_turn_f32((w6 >> 24U) & 63U));

        row[43] = bf16(unpack_recency_turn_f32((w7 >> 0U) & 63U));
        row[61] = bf16(unpack_recency_turn_f32((w7 >> 6U) & 63U));
        row[60] = bf16(unpack_recency_step_f32((w7 >> 12U) & 0x1FFU));
        row[108] = bf16(kCol108LutF32[std::min((w7 >> 21U) & 7U, 4U)]);
        row[125] = bf16(static_cast<float>((w7 >> 24U) & 0x7FU) * (1.0F / 32.0F));
    }

    for (int k = 0; k < kTokDamaMaxSlots; ++k) {
        const u32 id_word = s2[kTokTileS2DamaRowIdsOff + (k >> 2)];
        const u32 rid = (id_word >> static_cast<u32>((k & 3) * 8)) & 0xFFU;
        if (rid < static_cast<u32>(kTileTypes)) {
            u16* const drow = out_39x128_u16 + static_cast<std::size_t>(rid) * kTpuTokenWidthV72;
            const u32 d0 = s2[kTokTileS2DamaOff + 0 * kTokTileS2DamaStride + k];
            const u32 d1 = s2[kTokTileS2DamaOff + 1 * kTokTileS2DamaStride + k];
            const u32 d2 = s2[kTokTileS2DamaOff + 2 * kTokTileS2DamaStride + k];
            const u32 d3 = s2[kTokTileS2DamaOff + 3 * kTokTileS2DamaStride + k];
            const u32 d4 = s2[kTokTileS2DamaOff + 4 * kTokTileS2DamaStride + k];
            drow[112] = static_cast<u16>(d0 & 0xFFFFU);
            drow[113] = static_cast<u16>(d0 >> 16U);
            drow[114] = static_cast<u16>(d1 & 0xFFFFU);
            drow[115] = static_cast<u16>(d1 >> 16U);
            drow[116] = static_cast<u16>(d2 & 0xFFFFU);
            drow[117] = static_cast<u16>(d2 >> 16U);
            drow[118] = static_cast<u16>(d3 & 0xFFFFU);
            drow[119] = static_cast<u16>(d3 >> 16U);
            drow[121] = static_cast<u16>(d4 & 0xFFFFU);
            drow[122] = static_cast<u16>(d4 >> 16U);
        }
    }
}

}  // namespace hydra3::tpu_host
