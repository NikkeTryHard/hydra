// Hydra3 v7.1 lossless [39, 64] BF16 wire, 125-action fused-Riichi descriptors,
// exact shanten/ukeire reference, order-invariant 160-float privileged critic
// extractor, and B1/B2/B3 belief ground-truth helpers.
// Canonical contract: /home/cachybtw/tmp/v71/plans/v71_wire_abi.txt
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/token_wire.hpp"

// Exact IEEE f64 exp(-0.08 * i) -> f32 -> bf16_rne (i in 0..255).
// CRC32 = 0x1C8E9FF5, SHA256[:16] = 7443c9ee1918c40e.
#define MAHCU_V71_RECENCY_STEP_LUT_INIT                                                        \
    {0x3F80U, 0x3F6CU, 0x3F5AU, 0x3F49U, 0x3F3AU, 0x3F2CU, 0x3F1EU, 0x3F12U, 0x3F07U, 0x3EF9U, \
     0x3EE6U, 0x3ED4U, 0x3EC4U, 0x3EB5U, 0x3EA7U, 0x3E9AU, 0x3E8EU, 0x3E83U, 0x3E73U, 0x3E60U, \
     0x3E4FU, 0x3E3FU, 0x3E30U, 0x3E23U, 0x3E16U, 0x3E0BU, 0x3E00U, 0x3DECU, 0x3DDAU, 0x3DC9U, \
     0x3DBAU, 0x3DACU, 0x3D9EU, 0x3D92U, 0x3D87U, 0x3D79U, 0x3D66U, 0x3D54U, 0x3D44U, 0x3D35U, \
     0x3D27U, 0x3D1AU, 0x3D0EU, 0x3D03U, 0x3CF2U, 0x3CE0U, 0x3CCFU, 0x3CBFU, 0x3CB0U, 0x3CA3U, \
     0x3C96U, 0x3C8BU, 0x3C80U, 0x3C6CU, 0x3C5AU, 0x3C49U, 0x3C3AU, 0x3C2BU, 0x3C1EU, 0x3C12U, \
     0x3C07U, 0x3BF9U, 0x3BE6U, 0x3BD4U, 0x3BC4U, 0x3BB5U, 0x3BA7U, 0x3B9AU, 0x3B8EU, 0x3B83U, \
     0x3B72U, 0x3B60U, 0x3B4FU, 0x3B3FU, 0x3B30U, 0x3B22U, 0x3B16U, 0x3B0AU, 0x3B00U, 0x3AECU, \
     0x3ADAU, 0x3AC9U, 0x3ABAU, 0x3AABU, 0x3A9EU, 0x3A92U, 0x3A87U, 0x3A79U, 0x3A66U, 0x3A54U, \
     0x3A44U, 0x3A35U, 0x3A27U, 0x3A1AU, 0x3A0EU, 0x3A03U, 0x39F2U, 0x39E0U, 0x39CEU, 0x39BFU, \
     0x39B0U, 0x39A2U, 0x3996U, 0x398AU, 0x397FU, 0x396CU, 0x395AU, 0x3949U, 0x3939U, 0x392BU, \
     0x391EU, 0x3912U, 0x3907U, 0x38F9U, 0x38E6U, 0x38D4U, 0x38C4U, 0x38B5U, 0x38A7U, 0x389AU, \
     0x388EU, 0x3883U, 0x3872U, 0x385FU, 0x384EU, 0x383EU, 0x3830U, 0x3822U, 0x3816U, 0x380AU, \
     0x37FFU, 0x37ECU, 0x37DAU, 0x37C9U, 0x37B9U, 0x37ABU, 0x379EU, 0x3792U, 0x3787U, 0x3779U, \
     0x3765U, 0x3754U, 0x3743U, 0x3734U, 0x3727U, 0x371AU, 0x370EU, 0x3703U, 0x36F2U, 0x36DFU, \
     0x36CEU, 0x36BEU, 0x36B0U, 0x36A2U, 0x3696U, 0x368AU, 0x367FU, 0x366CU, 0x3659U, 0x3649U, \
     0x3639U, 0x362BU, 0x361EU, 0x3612U, 0x3607U, 0x35F8U, 0x35E5U, 0x35D4U, 0x35C3U, 0x35B4U, \
     0x35A6U, 0x359AU, 0x358EU, 0x3583U, 0x3572U, 0x355FU, 0x354EU, 0x353EU, 0x3530U, 0x3522U, \
     0x3516U, 0x350AU, 0x34FFU, 0x34EBU, 0x34D9U, 0x34C9U, 0x34B9U, 0x34ABU, 0x349EU, 0x3492U, \
     0x3486U, 0x3478U, 0x3465U, 0x3454U, 0x3443U, 0x3434U, 0x3426U, 0x341AU, 0x340EU, 0x3403U, \
     0x33F2U, 0x33DFU, 0x33CEU, 0x33BEU, 0x33AFU, 0x33A2U, 0x3396U, 0x338AU, 0x337FU, 0x336BU, \
     0x3359U, 0x3348U, 0x3339U, 0x332BU, 0x331EU, 0x3312U, 0x3306U, 0x32F8U, 0x32E5U, 0x32D3U, \
     0x32C3U, 0x32B4U, 0x32A6U, 0x329AU, 0x328EU, 0x3283U, 0x3272U, 0x325FU, 0x324EU, 0x323EU, \
     0x322FU, 0x3222U, 0x3215U, 0x320AU, 0x31FFU, 0x31EBU, 0x31D9U, 0x31C8U, 0x31B9U, 0x31ABU, \
     0x319EU, 0x3191U, 0x3186U, 0x3178U, 0x3165U, 0x3153U, 0x3143U, 0x3134U, 0x3126U, 0x3119U, \
     0x310EU, 0x3103U, 0x30F1U, 0x30DFU, 0x30CEU, 0x30BEU}

// Exact IEEE f64 exp(-0.15 * i) -> f32 -> bf16_rne (i in 0..31).
// CRC32 = 0x7E7CD969, SHA256[:16] = 7afb32a89bc0ff46.
#define MAHCU_V71_RECENCY_TURN_LUT_INIT                                      \
    {0x3F80U, 0x3F5CU, 0x3F3EU, 0x3F23U, 0x3F0CU, 0x3EF2U, 0x3ED0U, 0x3EB3U, \
     0x3E9AU, 0x3E85U, 0x3E64U, 0x3E45U, 0x3E29U, 0x3E12U, 0x3DFBU, 0x3DD8U, \
     0x3DBAU, 0x3DA0U, 0x3D8AU, 0x3D6DU, 0x3D4CU, 0x3D30U, 0x3D17U, 0x3D02U, \
     0x3CE0U, 0x3CC1U, 0x3CA6U, 0x3C8FU, 0x3C76U, 0x3C53U, 0x3C36U, 0x3C1DU}

namespace mahcu {

inline constexpr int kWireVersionV71 = 4;
inline constexpr int kTokenCountV71 = 39;
inline constexpr int kTokenWidthV71 = 64;
inline constexpr int kTokenFloatsV71 = kTokenCountV71 * kTokenWidthV71;
inline constexpr int kActionWidthV71 = 16;
inline constexpr int kActionKindCountV71 = 13;
inline constexpr int kActionDescriptorCountV71 = kNumActionsV71;
inline constexpr int kActionDescriptorIntsV71 = kActionDescriptorCountV71 * kActionWidthV71;
inline constexpr int kPrivFeatDimV71 = 160;

inline constexpr u16 kRecencyStepLut[256] = MAHCU_V71_RECENCY_STEP_LUT_INIT;
inline constexpr u16 kRecencyTurnLut[32] = MAHCU_V71_RECENCY_TURN_LUT_INIT;

// L2-resident handoff between `packet_v71_shanten` and `packet_v71_core` (288 B = 18 x uint4).
struct alignas(16) ShantenOutV71 {
    u64 riichi_tenpai_mask;
    u64 disc_tenpai_furiten_mask;
    u64 is_own_wait_mask;
    u64 is_effective_mask;
    i8 d_min[kTileTypes];
    i8 d_norm[kTileTypes];
    i8 d_pairs[kTileTypes];
    i8 d_orph[kTileTypes];
    u8 ukeire_live[kTileTypes];
    u8 ukeire_kinds[kTileTypes];
    u8 ukeire_dora[kTileTypes];
    i8 full_sh;
    i8 min_d_sh;
    u8 max_best_ukeire;
    u8 best_tenpai_wait_live;
    u8 has_clean_tenpai;
    u8 pad[13];
};

static_assert(sizeof(ShantenOutV71) == 288U, "ShantenOutV71 must be 288 bytes");

struct BeliefTargetsV71 {
    u8 b1_owner[kTileTypes];  // 0=wall, 1..3=opp rel, 255=all 4 copies visible
    u8 b2a_tenpai[3];  // rel 1..3 tenpai flag
    u64 b2b_waits[3];  // rel 1..3 34-bit wait bitmask
};

namespace v71_detail {

MAHCU_HD inline float fdiv_exact(float num, float den) noexcept {
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(num, den);
#else
    return num / den;
#endif
}

MAHCU_HD inline float fmin_f32(float a, float b) noexcept {
    return a < b ? a : b;
}

MAHCU_HD inline float clampf(float x, float lo, float hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}

MAHCU_HD inline float suji_value(u64 genbutsu_mask, int face) noexcept {
    if (face >= 27) {
        return 0.0F;
    }
    const int r = face % 9;
    const int b = face - r;
    if (r <= 2) {
        return ((genbutsu_mask >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL ? 1.0F : 0.0F;
    }
    if (r >= 6) {
        return ((genbutsu_mask >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL ? 1.0F : 0.0F;
    }
    const float lo = ((genbutsu_mask >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL ? 0.5F : 0.0F;
    const float hi = ((genbutsu_mask >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL ? 0.5F : 0.0F;
    return lo + hi;
}

MAHCU_HD inline int shanten_group_delta(int face) noexcept {
    const int g = face >= 27 ? 3 : face / 9;
    const int idx = face - g * 9;
    return g < 3 ? pow5(idx) : pow5(idx + 2);
}

MAHCU_HD inline void unpack_sh_row_u8(u32 packed, u8 w0[5], u8 w1[5]) noexcept {
    w0[0] = 0U;
    w1[0] = static_cast<u8>((packed >> 8U) & 3U);
    for (int s = 1; s <= 4; ++s) {
        w0[s] = static_cast<u8>(w0[s - 1] + ((packed >> static_cast<u32>((s - 1) * 2)) & 3U));
        w1[s] = static_cast<u8>(w1[s - 1] + ((packed >> static_cast<u32>((4 + s) * 2)) & 3U));
    }
}

MAHCU_HD inline void merge_sh_dp_u8(
    const u8 a0[5],
    const u8 a1[5],
    const u8 b0[5],
    const u8 b1[5],
    u8 o0[5],
    u8 o1[5]
) noexcept {
    for (int s = 0; s <= 4; ++s) {
        u32 best0 = 255U;
        u32 best1 = 255U;
        for (int k = 0; k <= s; ++k) {
            const u32 c0 = static_cast<u32>(a0[s - k]) + static_cast<u32>(b0[k]);
            best0 = c0 < best0 ? c0 : best0;
            const u32 c1a = static_cast<u32>(a1[s - k]) + static_cast<u32>(b0[k]);
            const u32 c1b = static_cast<u32>(a0[s - k]) + static_cast<u32>(b1[k]);
            const u32 c1 = c1a < c1b ? c1a : c1b;
            best1 = c1 < best1 ? c1 : best1;
        }
        o0[s] = static_cast<u8>(best0);
        o1[s] = static_cast<u8>(best1);
    }
}

MAHCU_HD inline int combine_sh_dp_u8(
    const u8 a0[5],
    const u8 a1[5],
    const u8 b0[5],
    const u8 b1[5],
    int target_sets
) noexcept {
    u32 best = 255U;
    for (int k = 0; k <= target_sets; ++k) {
        const u32 c1a = static_cast<u32>(a1[target_sets - k]) + static_cast<u32>(b0[k]);
        const u32 c1b = static_cast<u32>(a0[target_sets - k]) + static_cast<u32>(b1[k]);
        const u32 c1 = c1a < c1b ? c1a : c1b;
        best = c1 < best ? c1 : best;
    }
    return static_cast<int>(best);
}

inline int shanten_shapes_v71(
    const Tables& tables,
    const int* cnt34,
    int meld_count,
    int* out_norm,
    int* out_pairs,
    int* out_orph
) noexcept {
    int codes[4] = {0, 0, 0, static_cast<int>(kSuitCodeCount)};
    int total = 0;
    int pairs = 0;
    int kinds = 0;
    int opairs = 0;
    int okinds = 0;
    for (int f = 0; f < kTileTypes; ++f) {
        const int c = cnt34[f];
        total += c;
        codes[f < 27 ? f / 9 : 3] += c * pow5(f < 27 ? (f % 9) : (f - 27 + 2));
        pairs += c >= 2 ? 1 : 0;
        kinds += c > 0 ? 1 : 0;
        if (is_orphan_tile(f)) {
            opairs += c >= 2 ? 1 : 0;
            okinds += c > 0 ? 1 : 0;
        }
    }
    u8 g0[4][5];
    u8 g1[4][5];
    u8 m01_0[5];
    u8 m01_1[5];
    u8 m23_0[5];
    u8 m23_1[5];
    for (int g = 0; g < 4; ++g) {
        unpack_sh_row_u8(shanten_word(tables, codes[g]), g0[g], g1[g]);
    }
    merge_sh_dp_u8(g0[0], g1[0], g0[1], g1[1], m01_0, m01_1);
    merge_sh_dp_u8(g0[2], g1[2], g0[3], g1[3], m23_0, m23_1);
    const int tsets = clamp_int(4 - meld_count, 0, 4);
    (void)total;
    const int dn = combine_sh_dp_u8(m01_0, m01_1, m23_0, m23_1, tsets) - 1;
    const int mk = 7 - kinds;
    const int dp = (meld_count == 0) ? (7 - pairs + (mk > 0 ? mk : 0) - 1) : 14;
    const int dor = (meld_count == 0) ? (14 - okinds - (opairs > 0 ? 1 : 0) - 1) : 14;
    if (out_norm != nullptr) {
        *out_norm = dn;
    }
    if (out_pairs != nullptr) {
        *out_pairs = dp;
    }
    if (out_orph != nullptr) {
        *out_orph = dor;
    }
    int best = dn < dp ? dn : dp;
    return dor < best ? dor : best;
}

struct ContextV71 {
    int actor = 0;
    bool active = false;
    bool is_discard_node = false;
    bool holds_draw = false;
    bool drawn_present = false;
    int drawn_face = -1;
    bool drawn_red = false;
    int cur_step = 0;
    int dora_count = 0;
    u8 dora_mult[kTileTypes] = {};
    u8 dora_ind_cnt[kTileTypes] = {};
    u8 pub_cnt[kTileTypes] = {};
    u8 tiles_seen[kTileTypes] = {};
    u8 pub_red_mask = 0U;
    u8 own_red_mask = 0U;
    u64 genbutsu[kPlayers] = {};
    u64 own_disc_mask[kPlayers] = {};
    int discard_pos[kPlayers][kMaxRiverTiles] = {};
    u8 last_disc_slot[kPlayers][kTileTypes] = {};
    u8 last_ted_slot[kPlayers][kTileTypes] = {};
    int riichi_disc_slot[kPlayers] = {-1, -1, -1, -1};
    int riichi_disc_pos[kPlayers] = {};
    int riichi_decl_face[kPlayers] = {-1, -1, -1, -1};
    bool riichi_tile_called[kPlayers] = {};
    int last_tedashi_face[kPlayers] = {-1, -1, -1, -1};
    int tedashi_cnt[kPlayers] = {};
    bool last_disc_tedashi[kPlayers] = {};
    bool last_disc_dora[kPlayers] = {};
    int suit_disc_cnt[kPlayers][4] = {};
    bool nagashi_intact[kPlayers] = {true, true, true, true};
    int last_public[kPlayers] = {};
    int last_call[kPlayers] = {};
    u8 meld_cnt_seat[kPlayers][kTileTypes] = {};
    u8 meld_kind_flags[kTileTypes] = {};
    bool meld_was_called[kTileTypes] = {};
    bool meld_called_tsumo[kTileTypes] = {};
    u8 meld_src_abs_mask[kTileTypes] = {};
    int meld_max_call_pos[kTileTypes] = {};
    int ankan_cnt[kPlayers] = {};
    int doras_owned[kPlayers] = {};
    int aka_owned[kPlayers] = {};
    bool melds_all_tanyao[kPlayers] = {};
    bool melds_has_yakuhai[kPlayers] = {};
    bool melds_single_suit[kPlayers] = {};
    token_wire_detail::MeldInfo melds[kPlayers][kMaxMelds] = {};
};

inline void prepare_context_v71(const State& state, bool public_view, ContextV71& ctx) noexcept {
    using namespace token_wire_detail;
    ctx.actor = static_cast<int>(state.current_player);
    ctx.active = state.terminated == 0 && state.truncated == 0;
    ctx.is_discard_node = ctx.active &&
        (any_action_legal(state, 0, kTileTypesWithRed - 1) ||
         state.legal_action_mask[kActionTsumogiri] != 0);
    ctx.holds_draw =
        ctx.active && (ctx.is_discard_node || state.legal_action_mask[kActionTsumo] != 0);
    const int last_draw = static_cast<int>(state.round.last_draw);
    ctx.drawn_present =
        !public_view && ctx.holds_draw && last_draw >= 0 && last_draw < kTileTypesWithRed;
    ctx.drawn_face = ctx.drawn_present ? tile_face(last_draw) : -1;
    ctx.drawn_red = ctx.drawn_present && last_draw >= kTileTypes;

    std::memset(ctx.last_disc_slot, 0xFF, sizeof(ctx.last_disc_slot));
    std::memset(ctx.last_ted_slot, 0xFF, sizeof(ctx.last_ted_slot));
    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        const int ind = static_cast<int>(state.round.dora_indicators[i]);
        if (ind < 0) {
            continue;
        }
        ++ctx.dora_count;
        const int iface = tile_face(ind);
        if (iface >= 0 && iface < kTileTypes) {
            ++ctx.dora_ind_cnt[iface];
            ++ctx.pub_cnt[iface];
            if (is_red_tile_id(ind)) {
                ctx.pub_red_mask |= static_cast<u8>(1U << static_cast<u32>(iface / 9));
            }
            ++ctx.dora_mult[dora_of_indicator(iface)];
        }
    }
    if (!public_view) {
        for (int r = 0; r < 3; ++r) {
            if (state.players.hand_with_red[ctx.actor][kTileTypes + r] > 0) {
                ctx.own_red_mask |= static_cast<u8>(1U << static_cast<u32>(r));
            }
        }
    }
    for (int s = 0; s < kPlayers; ++s) {
        for (int slot = 0; slot < kMaxMelds; ++slot) {
            decode_meld(state, s, slot, ctx.melds[s][slot]);
        }
    }

    bool kakan_occ[kActionHistoryLength] = {};
    for (int s = 0; s < kActionHistoryLength; ++s) {
        const int pl = static_cast<int>(state.round.action_history[0][s]);
        const int act = static_cast<int>(state.round.action_history[1][s]);
        if (pl < 0 || pl >= kPlayers) {
            continue;
        }
        ctx.cur_step = s + 1;
        for (int slot = 0; slot < kMaxMelds; ++slot) {
            const MeldInfo& m = ctx.melds[pl][slot];
            if (!m.empty && m.kakan && m.action == act) {
                kakan_occ[s] = true;
            }
        }
    }
    int disc_seen[kPlayers] = {};
    int crea_seen[kPlayers] = {};
    int crea_pos[kPlayers][kMaxMelds] = {};
    int kakan_pos[kPlayers][kMaxMelds] = {};
    for (int s = 0; s < kActionHistoryLength; ++s) {
        const int pl = static_cast<int>(state.round.action_history[0][s]);
        const int act = static_cast<int>(state.round.action_history[1][s]);
        if (pl < 0 || pl >= kPlayers) {
            continue;
        }
        const int pos = s + 1;
        ctx.last_public[pl] = pos;
        const bool is_disc = act >= 0 && act < kTileTypesWithRed;
        const bool is_chi = act >= kActionChiL && act <= kActionChiRRed;
        const bool is_pon = act == kActionPon || act == kActionPonRed;
        const bool is_okan = act == kActionOpenKan;
        const bool is_skan = act >= kTileTypesWithRed && act < kActionTsumogiri;
        if (is_disc) {
            if (disc_seen[pl] < kMaxRiverTiles) {
                ctx.discard_pos[pl][disc_seen[pl]] = pos;
            }
            ++disc_seen[pl];
        }
        if (is_chi || is_pon || is_okan || is_skan) {
            ctx.last_call[pl] = pos;
        }
        if (is_chi || is_pon || is_okan || (is_skan && !kakan_occ[s])) {
            if (crea_seen[pl] < kMaxMelds) {
                crea_pos[pl][crea_seen[pl]] = pos;
            }
            ++crea_seen[pl];
        }
        if (is_skan) {
            for (int slot = 0; slot < kMaxMelds; ++slot) {
                const MeldInfo& m = ctx.melds[pl][slot];
                if (!m.empty && m.kakan && m.action == act && pos > kakan_pos[pl][slot]) {
                    kakan_pos[pl][slot] = pos;
                }
            }
        }
    }

    const int round_wind = (static_cast<int>(state.round.round) / 4) % 4;
    for (int seat = 0; seat < kPlayers; ++seat) {
        int open_cnt = 0;
        bool open_all_simple = true;
        u32 open_suit_mask = 0U;
        for (int slot = 0; slot < kMaxMelds; ++slot) {
            MeldInfo& m = ctx.melds[seat][slot];
            if (m.empty) {
                continue;
            }
            m.call = (m.kakan && kakan_pos[seat][slot] > 0) ? kakan_pos[seat][slot]
                                                            : crea_pos[seat][slot];
            ctx.ankan_cnt[seat] += m.ankan ? 1 : 0;
            open_cnt += m.ankan ? 0 : 1;
            int source_abs = kAbsentSeat;
            bool called_drawn = false;
            if ((m.chi || m.pon || m.open_kan || m.kakan) && m.src >= 0 && m.src < kPlayers) {
                source_abs = (seat + m.src) & 3;
                const int target_tile = m.target_red ? red_tile(m.target) : m.target;
                const int expected_type =
                    m.chi ? (3 + m.chi_index) : ((m.pon || m.kakan) ? 1 : (m.open_kan ? 2 : 0));
                int best_slot = -1;
                int best_pos = 0;
                const int dcnt = static_cast<int>(state.players.discard_counts[source_abs]);
                for (int rs = 0; rs < dcnt && rs < kMaxRiverTiles; ++rs) {
                    const u16 e = state.players.river[source_abs][rs];
                    if (e == kEmptyRiver || (e & kRiverGrayBit) == 0U) {
                        continue;
                    }
                    const int rt = static_cast<int>(e & kRiverTileMask);
                    const int rtype = static_cast<int>((e >> kRiverMeldTypeShift) & 7U);
                    const int pos = ctx.discard_pos[source_abs][rs];
                    // Match kakan river by 34-face because MahJax _added_kan clears bit 15.
                    const bool ok = m.kakan ? (tile_face(rt) == m.target) : (rt == target_tile);
                    if (ok && rtype == expected_type && pos > 0 && (m.call <= 0 || pos < m.call) &&
                        pos > best_pos) {
                        best_pos = pos;
                        best_slot = rs;
                    }
                }
                if (best_slot >= 0) {
                    called_drawn =
                        (state.players.river[source_abs][best_slot] & kRiverTsumogiriBit) != 0U;
                }
            }
            if ((m.pon || m.kan) && m.target >= 27) {
                const int w = m.target - 27;
                if (m.target >= 31 || w == round_wind ||
                    w == static_cast<int>(state.round.seat_wind[seat])) {
                    ctx.melds_has_yakuhai[seat] = true;
                }
            }
            for (int ts = 0; ts < 4; ++ts) {
                if (!m.present[ts]) {
                    continue;
                }
                const int f = m.face[ts];
                ++ctx.pub_cnt[f];
                ++ctx.meld_cnt_seat[seat][f];
                ctx.doras_owned[seat] += static_cast<int>(ctx.dora_mult[f]);
                if (m.red[ts]) {
                    if (f < 27) {
                        ctx.pub_red_mask |= static_cast<u8>(1U << static_cast<u32>(f / 9));
                    }
                    ++ctx.doras_owned[seat];
                    ++ctx.aka_owned[seat];
                }
                ctx.meld_kind_flags[f] |= static_cast<u8>(
                    m.chi ? 1U : (m.pon ? 2U : ((m.open_kan || m.kakan) ? 4U : (m.ankan ? 8U : 0U)))
                );
                if (m.called[ts]) {
                    ctx.meld_was_called[f] = true;
                    ctx.meld_called_tsumo[f] = ctx.meld_called_tsumo[f] || called_drawn;
                    if (source_abs < kPlayers) {
                        ctx.meld_src_abs_mask[f] |=
                            static_cast<u8>(1U << static_cast<u32>(source_abs));
                    }
                }
                if (m.call > ctx.meld_max_call_pos[f]) {
                    ctx.meld_max_call_pos[f] = m.call;
                }
                if (!m.ankan) {
                    open_all_simple = open_all_simple && is_tanyao_tile(f);
                    if (f < 27) {
                        open_suit_mask |= 1U << static_cast<u32>(f / 9);
                    }
                }
            }
        }
        ctx.melds_all_tanyao[seat] = open_cnt > 0 && open_all_simple;
        ctx.melds_single_suit[seat] =
            open_cnt > 0 && open_suit_mask != 0U && (open_suit_mask & (open_suit_mask - 1U)) == 0U;
    }

    for (int seat = 0; seat < kPlayers; ++seat) {
        const int dcnt = static_cast<int>(state.players.discard_counts[seat]);
        for (int s = 0; s < dcnt && s < kMaxRiverTiles; ++s) {
            const u16 e = state.players.river[seat][s];
            if (e == kEmptyRiver) {
                continue;
            }
            const int tile = static_cast<int>(e & kRiverTileMask);
            const int f = tile_face(tile);
            if (f < 0 || f >= kTileTypes) {
                continue;
            }
            const bool riichi = (e & kRiverRiichiBit) != 0U;
            const bool gray = (e & kRiverGrayBit) != 0U;
            const bool tsumo_d = (e & kRiverTsumogiriBit) != 0U;
            // Accumulate genbutsu / river metadata BEFORE skipping gray tiles!
            ctx.own_disc_mask[seat] |= 1ULL << static_cast<u32>(f);
            ctx.last_disc_slot[seat][f] = static_cast<u8>(s);
            if (!tsumo_d) {
                ++ctx.tedashi_cnt[seat];
                ctx.last_ted_slot[seat][f] = static_cast<u8>(s);
                ctx.last_tedashi_face[seat] = f;
            }
            ++ctx.suit_disc_cnt[seat][f >= 27 ? 3 : f / 9];
            if (riichi) {
                ctx.riichi_disc_slot[seat] = s;
                ctx.riichi_disc_pos[seat] = ctx.discard_pos[seat][s];
                ctx.riichi_decl_face[seat] = f;
                ctx.riichi_tile_called[seat] = ctx.riichi_tile_called[seat] || gray;
            }
            if (gray || !is_terminal_or_honor(f)) {
                ctx.nagashi_intact[seat] = false;
            }
            if (s == dcnt - 1) {
                ctx.last_disc_tedashi[seat] = !tsumo_d;
                ctx.last_disc_dora[seat] = ctx.dora_mult[f] > 0U || is_red_tile_id(tile);
            }
            if (!gray) {
                ++ctx.pub_cnt[f];
                if (is_red_tile_id(tile)) {
                    ctx.pub_red_mask |= static_cast<u8>(1U << static_cast<u32>(f / 9));
                }
            }
        }
    }
    for (int opp = 0; opp < kPlayers; ++opp) {
        u64 g = ctx.own_disc_mask[opp];
        if ((state.players.riichi[opp] || state.players.riichi_declared[opp]) &&
            ctx.riichi_disc_pos[opp] > 0) {
            const int rpos = ctx.riichi_disc_pos[opp];
            for (int p = 0; p < kPlayers; ++p) {
                const int dcnt = static_cast<int>(state.players.discard_counts[p]);
                for (int s = 0; s < dcnt && s < kMaxRiverTiles; ++s) {
                    if (ctx.discard_pos[p][s] > rpos && state.players.river[p][s] != kEmptyRiver) {
                        const int f =
                            tile_face(static_cast<int>(state.players.river[p][s] & kRiverTileMask));
                        if (f >= 0 && f < kTileTypes) {
                            g |= 1ULL << static_cast<u32>(f);
                        }
                    }
                }
            }
        }
        ctx.genbutsu[opp] = g;
    }
    for (int f = 0; f < kTileTypes; ++f) {
        const int hc = public_view ? 0 : static_cast<int>(state.players.hand[ctx.actor][f]);
        const int seen = hc + static_cast<int>(ctx.pub_cnt[f]);
        ctx.tiles_seen[f] = static_cast<u8>(seen > 4 ? 4 : seen);
        ctx.doras_owned[ctx.actor] += hc * static_cast<int>(ctx.dora_mult[f]);
    }
    for (int r = 0; r < 3; ++r) {
        if (((ctx.own_red_mask >> static_cast<u32>(r)) & 1U) != 0U) {
            ++ctx.doras_owned[ctx.actor];
            ++ctx.aka_owned[ctx.actor];
        }
    }
}

}  // namespace v71_detail

inline void compute_shanten_v71_cpu(
    const Tables& tables,
    const State& state,
    const v71_detail::ContextV71& ctx,
    bool public_view,
    ShantenOutV71& out
) noexcept {
    std::memset(&out, 0, sizeof(out));
    std::memset(out.d_min, 14, kTileTypes);
    std::memset(out.d_norm, 14, kTileTypes);
    std::memset(out.d_pairs, 14, kTileTypes);
    std::memset(out.d_orph, 14, kTileTypes);
    out.full_sh = 14;
    out.min_d_sh = 14;
    if (public_view) {
        return;
    }
    const int actor = ctx.actor;
    const int meld_count = static_cast<int>(state.players.meld_counts[actor]);
    int hand[kTileTypes];
    for (int f = 0; f < kTileTypes; ++f) {
        hand[f] = static_cast<int>(state.players.hand[actor][f]);
    }
    const int full_sh =
        v71_detail::shanten_shapes_v71(tables, hand, meld_count, nullptr, nullptr, nullptr);
    out.full_sh = static_cast<i8>(full_sh);

    if (!ctx.is_discard_node) {
        int full_uke = 0;
        int live_waits = 0;
        for (int a = 0; a < kTileTypes; ++a) {
            if (hand[a] >= 4) {
                continue;
            }
            ++hand[a];
            const int nsh =
                v71_detail::shanten_shapes_v71(tables, hand, meld_count, nullptr, nullptr, nullptr);
            --hand[a];
            const int live = 4 - static_cast<int>(ctx.tiles_seen[a]);
            if (nsh == -1) {
                out.is_own_wait_mask |= 1ULL << static_cast<u32>(a);
                live_waits += (full_sh == 0 && live > 0) ? live : 0;
            }
            if (nsh < full_sh) {
                out.is_effective_mask |= 1ULL << static_cast<u32>(a);
                full_uke += live > 0 ? live : 0;
            }
        }
        out.max_best_ukeire = static_cast<u8>(full_uke > 255 ? 255 : full_uke);
        out.best_tenpai_wait_live = static_cast<u8>(live_waits > 255 ? 255 : live_waits);
        return;
    }

    int min_d_sh = 14;
    for (int d = 0; d < kTileTypes; ++d) {
        if (hand[d] <= 0) {
            continue;
        }
        --hand[d];
        int dn = 14;
        int dp = 14;
        int dor = 14;
        const int dm = v71_detail::shanten_shapes_v71(tables, hand, meld_count, &dn, &dp, &dor);
        ++hand[d];
        out.d_norm[d] = static_cast<i8>(dn);
        out.d_pairs[d] = static_cast<i8>(dp);
        out.d_orph[d] = static_cast<i8>(dor);
        out.d_min[d] = static_cast<i8>(dm);
        min_d_sh = dm < min_d_sh ? dm : min_d_sh;
    }
    out.min_d_sh = static_cast<i8>(min_d_sh);

    const u64 own_river = ctx.own_disc_mask[actor];
    int max_best_uke = 0;
    int best_tenpai_live = 0;
    for (int d = 0; d < kTileTypes; ++d) {
        if (hand[d] <= 0) {
            continue;
        }
        --hand[d];
        const int dm = static_cast<int>(out.d_min[d]);
        int u_live = 0;
        int u_kinds = 0;
        int u_dora = 0;
        bool has_wait = false;
        bool has_fur = false;
        for (int a = 0; a < kTileTypes; ++a) {
            if (hand[a] >= 4) {
                continue;
            }
            int nsh = full_sh;
            if (a != d) {
                ++hand[a];
                nsh = v71_detail::shanten_shapes_v71(
                    tables,
                    hand,
                    meld_count,
                    nullptr,
                    nullptr,
                    nullptr
                );
                --hand[a];
            }
            if (nsh < dm) {
                const int live = 4 - static_cast<int>(ctx.tiles_seen[a]);
                if (live > 0) {
                    u_live += live;
                    ++u_kinds;
                    int db = static_cast<int>(ctx.dora_mult[a]) * live;
                    if (is_five_type(a) &&
                        (((ctx.own_red_mask | ctx.pub_red_mask) >> static_cast<u32>(a / 9)) & 1U) ==
                            0U) {
                        ++db;
                    }
                    u_dora += db;
                }
                if (dm == min_d_sh) {
                    out.is_effective_mask |= 1ULL << static_cast<u32>(a);
                }
            }
            if (dm == 0 && nsh == -1) {
                has_wait = true;
                if (a == d || ((own_river >> static_cast<u32>(a)) & 1ULL) != 0ULL) {
                    has_fur = true;
                }
            }
        }
        ++hand[d];
        out.ukeire_live[d] = static_cast<u8>(u_live > 255 ? 255 : u_live);
        out.ukeire_kinds[d] = static_cast<u8>(u_kinds);
        out.ukeire_dora[d] = static_cast<u8>(u_dora > 255 ? 255 : u_dora);
        if (dm == min_d_sh && u_live > max_best_uke) {
            max_best_uke = u_live;
        }
        if (has_wait) {
            out.riichi_tenpai_mask |= 1ULL << static_cast<u32>(d);
            if (has_fur) {
                out.disc_tenpai_furiten_mask |= 1ULL << static_cast<u32>(d);
            }
            best_tenpai_live = u_live > best_tenpai_live ? u_live : best_tenpai_live;
        }
    }
    out.max_best_ukeire = static_cast<u8>(max_best_uke > 255 ? 255 : max_best_uke);
    out.best_tenpai_wait_live = static_cast<u8>(best_tenpai_live > 255 ? 255 : best_tenpai_live);
    out.has_clean_tenpai =
        ((out.riichi_tenpai_mask & ~out.disc_tenpai_furiten_mask) != 0ULL) ? 1U : 0U;
}

inline void encode_actor_tokens_v71(
    const Tables& tables,
    const State& state,
    const RuleConfig& rules,
    bool public_view,
    u16* out_bf16,
    ShantenOutV71* shanten_out_opt = nullptr
) noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;

    ContextV71 ctx;
    prepare_context_v71(state, public_view, ctx);
    ShantenOutV71 sh;
    compute_shanten_v71_cpu(tables, state, ctx, public_view, sh);
    if (shanten_out_opt != nullptr) {
        *shanten_out_opt = sh;
    }

    auto put = [&](int row, int col, float v) {
        out_bf16[row * kTokenWidthV71 + col] = float_to_bfloat16_bits(v);
    };
    auto put_u16 = [&](int row, int col, u16 b) {
        out_bf16[row * kTokenWidthV71 + col] = b;
    };
    std::memset(out_bf16, 0, static_cast<std::size_t>(kTokenFloatsV71) * sizeof(u16));

    const int actor = ctx.actor;
    const int round_idx = static_cast<int>(state.round.round);
    const int round_wind = (round_idx / 4) % 4;
    const int actor_sw = static_cast<int>(state.round.seat_wind[actor]);
    const int actor_mc = static_cast<int>(state.players.meld_counts[actor]);
    const int target = static_cast<int>(state.round.target);
    const int target_face = tile_face(target);

    for (int f = 0; f < kTileTypes; ++f) {
        const int hc = public_view ? 0 : static_cast<int>(state.players.hand[actor][f]);
        const bool own_red =
            !public_view && is_five_face(f) && ((ctx.own_red_mask >> static_cast<u32>(f / 9)) & 1U);
        const bool drawn_f = ctx.drawn_present && ctx.drawn_face == f;
        const int seen = static_cast<int>(ctx.tiles_seen[f]);
        const bool pub_red =
            is_five_face(f) && ((ctx.pub_red_mask >> static_cast<u32>(f / 9)) & 1U) != 0U;
        float yakuhai = 0.0F;
        if (f >= 31) {
            yakuhai = 0.5F;
        } else if (f >= 27) {
            const int w = f - 27;
            if (w == round_wind) {
                yakuhai += 0.5F;
            }
            if (w == actor_sw) {
                yakuhai += 0.5F;
            }
        }
        const bool disc_legal = !public_view && ctx.active &&
            (state.legal_action_mask[f] != 0U ||
             (is_five_face(f) && state.legal_action_mask[red_tile(f)] != 0U) ||
             (drawn_f && state.legal_action_mask[kActionTsumogiri] != 0U));
        const bool held_disc = !public_view && ctx.is_discard_node && hc > 0;

        put(f, 0, static_cast<float>(hc));
        put(f, 1, own_red ? 1.0F : 0.0F);
        put(f, 2, drawn_f ? 1.0F : 0.0F);
        put(f, 3, (drawn_f && ctx.drawn_red) ? 1.0F : 0.0F);
        put(f, 4, static_cast<float>(seen) * 0.25F);
        put(f, 5, static_cast<float>(4 - seen) * 0.25F);
        put(f, 6, pub_red ? 1.0F : 0.0F);
        put(f, 7, fmin_f32(1.25F, static_cast<float>(ctx.dora_mult[f]) * 0.25F));
        put(f, 8, static_cast<float>(ctx.dora_ind_cnt[f]) * 0.25F);
        put(f, 9, yakuhai);
        put(f,
            10,
            (!ctx.is_discard_node && ctx.active && target >= 0 && target_face == f) ? 1.0F : 0.0F);
        put(f, 11, (held_disc && !disc_legal) ? 1.0F : 0.0F);
        put(f, 12, seen == 4 ? 1.0F : 0.0F);
        put(f, 13, seen == 3 ? 1.0F : 0.0F);
        put(f,
            14,
            ((ctx.own_disc_mask[actor] >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F : 0.0F);
        put(f, 15, disc_legal ? 1.0F : 0.0F);
        put(f,
            16,
            (!public_view && ((sh.is_own_wait_mask >> static_cast<u32>(f)) & 1ULL)) ? 1.0F : 0.0F);
        put(f,
            17,
            (!public_view && ((sh.is_effective_mask >> static_cast<u32>(f)) & 1ULL)) ? 1.0F : 0.0F);
        if (held_disc) {
            const int bm = 7 - static_cast<int>(sh.d_min[f]);
            const int bn = 7 - static_cast<int>(sh.d_norm[f]);
            put(f, 18, fdiv_exact(static_cast<float>(bm > 0 ? bm : 0), 7.0F));
            put(f, 19, fdiv_exact(static_cast<float>(bn > 0 ? bn : 0), 7.0F));
            if (actor_mc == 0) {
                const int bp = 7 - static_cast<int>(sh.d_pairs[f]);
                const int bo = 7 - static_cast<int>(sh.d_orph[f]);
                put(f, 20, fdiv_exact(static_cast<float>(bp > 0 ? bp : 0), 7.0F));
                put(f, 21, fdiv_exact(static_cast<float>(bo > 0 ? bo : 0), 7.0F));
            }
            put(f, 22, sh.d_min[f] == sh.min_d_sh ? 1.0F : 0.0F);
            put(f,
                23,
                ((sh.riichi_tenpai_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F : 0.0F);
            put(f, 24, fmin_f32(1.5F, static_cast<float>(sh.ukeire_live[f]) * (1.0F / 32.0F)));
            put(f, 25, fmin_f32(1.0F, static_cast<float>(sh.ukeire_kinds[f]) * (1.0F / 16.0F)));
            put(f,
                26,
                (sh.d_min[f] == sh.min_d_sh && sh.max_best_ukeire > 0U &&
                 sh.ukeire_live[f] == sh.max_best_ukeire)
                    ? 1.0F
                    : 0.0F);
            put(f,
                27,
                ((sh.disc_tenpai_furiten_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F
                                                                                      : 0.0F);
            put(f, 62, fmin_f32(2.0F, static_cast<float>(sh.ukeire_dora[f]) * 0.125F));
            const int du = sh.max_best_ukeire > 0U ? static_cast<int>(sh.max_best_ukeire) : 1;
            put(f,
                63,
                fmin_f32(
                    1.5F,
                    fdiv_exact(static_cast<float>(sh.ukeire_live[f]), static_cast<float>(du))
                ));
        }
        for (int rel = 1; rel <= 3; ++rel) {
            const int opp = (actor + rel) & 3;
            const int c0 = 28 + (rel - 1) * 6;
            const int dcnt = static_cast<int>(state.players.discard_counts[opp]);
            put(f,
                c0 + 0,
                ((ctx.genbutsu[opp] >> static_cast<u32>(f)) & 1ULL) != 0ULL ? 1.0F : 0.0F);
            put(f, c0 + 1, suji_value(ctx.genbutsu[opp], f));
            if (ctx.last_disc_slot[opp][f] != 0xFFU) {
                put_u16(
                    f,
                    c0 + 2,
                    kRecencyTurnLut
                        [clamp_int(dcnt - 1 - static_cast<int>(ctx.last_disc_slot[opp][f]), 0, 31)]
                );
            }
            if (ctx.last_ted_slot[opp][f] != 0xFFU) {
                put_u16(
                    f,
                    c0 + 3,
                    kRecencyTurnLut
                        [clamp_int(dcnt - 1 - static_cast<int>(ctx.last_ted_slot[opp][f]), 0, 31)]
                );
            }
            put(f, c0 + 4, ctx.riichi_decl_face[opp] == f ? 1.0F : 0.0F);
            put(f, c0 + 5, ctx.last_tedashi_face[opp] == f ? 1.0F : 0.0F);
        }
        for (int rel = 0; rel < kPlayers; ++rel) {
            const int seat = (actor + rel) & 3;
            put(f, 46 + rel, static_cast<float>(ctx.meld_cnt_seat[seat][f]) * 0.25F);
            put(f,
                56 + rel,
                ((ctx.meld_src_abs_mask[f] >> static_cast<u32>(seat)) & 1U) != 0U ? 1.0F : 0.0F);
        }
        put(f, 50, (ctx.meld_kind_flags[f] & 1U) != 0U ? 1.0F : 0.0F);
        put(f, 51, (ctx.meld_kind_flags[f] & 2U) != 0U ? 1.0F : 0.0F);
        put(f, 52, (ctx.meld_kind_flags[f] & 4U) != 0U ? 1.0F : 0.0F);
        put(f, 53, (ctx.meld_kind_flags[f] & 8U) != 0U ? 1.0F : 0.0F);
        put(f, 54, ctx.meld_was_called[f] ? 1.0F : 0.0F);
        put(f, 55, ctx.meld_called_tsumo[f] ? 1.0F : 0.0F);
        if (ctx.meld_max_call_pos[f] > 0) {
            put_u16(
                f,
                60,
                kRecencyStepLut[clamp_int(ctx.cur_step - ctx.meld_max_call_pos[f], 0, 255)]
            );
        }
        if (ctx.last_disc_slot[actor][f] != 0xFFU) {
            const int dcnt = static_cast<int>(state.players.discard_counts[actor]);
            put_u16(
                f,
                61,
                kRecencyTurnLut
                    [clamp_int(dcnt - 1 - static_cast<int>(ctx.last_disc_slot[actor][f]), 0, 31)]
            );
        }
    }

    int order[kPlayers];
    rank_order(state.round, order);
    int rank_of[kPlayers] = {};
    for (int r = 0; r < kPlayers; ++r) {
        rank_of[order[r]] = r + 1;
    }

    const int actor_pts = state.round.score[actor] * 100;
    const bool any_call = state.legal_action_mask[kActionPon] != 0U ||
        state.legal_action_mask[kActionPonRed] != 0U ||
        state.legal_action_mask[kActionOpenKan] != 0U ||
        any_action_legal(state, kActionChiL, kActionChiRRed) ||
        any_action_legal(state, kTileTypesWithRed, kActionTsumogiri - 1);
    bool any_riichi_v71 = false;
    if (!public_view && ctx.active && state.legal_action_mask[kActionRiichi] != 0U) {
        for (int t37 = 0; t37 < kTileTypesWithRed; ++t37) {
            if (state.legal_action_mask[t37] != 0U &&
                ((sh.riichi_tenpai_mask >> static_cast<u32>(tile_face(t37))) & 1ULL) != 0ULL) {
                any_riichi_v71 = true;
                break;
            }
        }
        const int ld = static_cast<int>(state.round.last_draw);
        if (!any_riichi_v71 && state.legal_action_mask[kActionTsumogiri] != 0U && ld >= 0 &&
            ld < kTileTypesWithRed &&
            ((sh.riichi_tenpai_mask >> static_cast<u32>(tile_face(ld))) & 1ULL) != 0ULL) {
            any_riichi_v71 = true;
        }
    }
    for (int rel = 0; rel < kPlayers; ++rel) {
        const int seat = (actor + rel) & 3;
        const int row = 34 + rel;
        const int s_pts = state.round.score[seat] * 100;
        const int dcnt = static_cast<int>(state.players.discard_counts[seat]);
        const int dden = dcnt > 0 ? dcnt : 1;
        put(row, rel, 1.0F);
        put(row, 4 + (static_cast<int>(state.round.seat_wind[seat]) & 3), 1.0F);
        put(row, 8 + (static_cast<int>(state.round.init_wind[seat]) & 3), 1.0F);
        put(row, 12, clampf(fdiv_exact(static_cast<float>(s_pts), 100000.0F), -0.5F, 1.5F));
        put(row, 13, clampf(static_cast<float>(s_pts - 25000) * (1.0F / 8192.0F), -4.0F, 8.0F));
        put(row, 14, clampf(static_cast<float>(s_pts - 30000) * (1.0F / 8192.0F), -4.0F, 6.0F));
        put(row, 15, clampf(static_cast<float>(s_pts - actor_pts) * (1.0F / 8192.0F), -8.0F, 8.0F));
        put(row, 16, clampf(static_cast<float>(s_pts - actor_pts) * (1.0F / 2048.0F), -1.0F, 1.0F));
        put(row, 17, clampf(static_cast<float>(s_pts) * (1.0F / 8192.0F), -1.0F, 1.0F));
        put(row, 18, s_pts >= 30000 ? 1.0F : 0.0F);
        put(row, 19, s_pts < 1000 ? 1.0F : 0.0F);
        put(row, 20 + (rank_of[seat] - 1), 1.0F);
        put(row,
            24,
            (rel != 0 && state.round.init_wind[seat] < state.round.init_wind[actor]) ? 1.0F : 0.0F);
        put(row, 25, static_cast<int>(state.round.seat_wind[seat]) == round_wind ? 1.0F : 0.0F);
        put(row, 26, state.players.riichi[seat] ? 1.0F : 0.0F);
        put(row, 27, state.players.riichi_declared[seat] ? 1.0F : 0.0F);
        put(row, 28, state.players.double_riichi[seat] ? 1.0F : 0.0F);
        put(row, 29, state.players.ippatsu[seat] ? 1.0F : 0.0F);
        put(row, 30, ctx.riichi_tile_called[seat] ? 1.0F : 0.0F);
        put(row, 31, state.players.is_hand_concealed[seat] ? 1.0F : 0.0F);
        put(row, 32, static_cast<float>(state.players.meld_counts[seat]) * 0.25F);
        put(row,
            33,
            static_cast<float>(
                static_cast<int>(state.players.meld_counts[seat]) - ctx.ankan_cnt[seat]
            ) * 0.25F);
        put(row, 34, static_cast<float>(state.players.n_kan[seat]) * 0.25F);
        put(row, 35, fmin_f32(2.0F, static_cast<float>(ctx.doras_owned[seat]) * 0.125F));
        put(row, 36, fdiv_exact(static_cast<float>(ctx.aka_owned[seat]), 3.0F));
        put(row, 37, fdiv_exact(static_cast<float>(dcnt), 24.0F));
        put(row,
            38,
            fdiv_exact(static_cast<float>(ctx.tedashi_cnt[seat]), static_cast<float>(dden)));
        if (state.players.riichi[seat] && ctx.riichi_disc_slot[seat] >= 0) {
            put(row,
                39,
                fdiv_exact(
                    static_cast<float>(clamp_int(dcnt - 1 - ctx.riichi_disc_slot[seat], 0, 18)),
                    18.0F
                ));
        }
        put(row, 40, static_cast<int>(state.round.last_player) == seat ? 1.0F : 0.0F);
        put(row, 41, ctx.last_disc_tedashi[seat] ? 1.0F : 0.0F);
        put(row, 42, ctx.last_disc_dora[seat] ? 1.0F : 0.0F);
        if (ctx.last_public[seat] > 0) {
            put_u16(
                row,
                43,
                kRecencyStepLut[clamp_int(ctx.cur_step - ctx.last_public[seat], 0, 255)]
            );
        }
        if (ctx.last_call[seat] > 0) {
            put_u16(
                row,
                44,
                kRecencyStepLut[clamp_int(ctx.cur_step - ctx.last_call[seat], 0, 255)]
            );
        }
        for (int g = 0; g < 4; ++g) {
            put(
                row,
                45 + g,
                fdiv_exact(static_cast<float>(ctx.suit_disc_cnt[seat][g]), static_cast<float>(dden))
            );
        }
        put(row, 49, ctx.melds_all_tanyao[seat] ? 1.0F : 0.0F);
        put(row, 50, ctx.melds_has_yakuhai[seat] ? 1.0F : 0.0F);
        put(row, 51, ctx.melds_single_suit[seat] ? 1.0F : 0.0F);
        if (rel != 0 && !public_view) {
            int gh = 0;
            for (int f = 0; f < kTileTypes; ++f) {
                gh += (((ctx.genbutsu[seat] >> static_cast<u32>(f)) & 1ULL) != 0ULL)
                    ? static_cast<int>(state.players.hand[actor][f])
                    : 0;
            }
            put(row, 52, fdiv_exact(static_cast<float>(gh), 14.0F));
        }
        if (rel == 0 && !public_view) {
            put(row, 53, state.players.furiten_by_discard[actor] ? 1.0F : 0.0F);
            put(row,
                54,
                (state.players.furiten_by_pass[actor] && !state.players.riichi[actor]) ? 1.0F
                                                                                       : 0.0F);
            put(row,
                55,
                (state.players.furiten_by_pass[actor] && state.players.riichi[actor]) ? 1.0F
                                                                                      : 0.0F);
            put(row,
                56,
                (ctx.active &&
                 (state.legal_action_mask[kActionTsumo] != 0U ||
                  state.legal_action_mask[kActionRon] != 0U))
                    ? 1.0F
                    : 0.0F);
            put(row, 57, any_riichi_v71 ? 1.0F : 0.0F);
            put(row,
                58,
                (ctx.active && state.legal_action_mask[kActionKyuushu] != 0U) ? 1.0F : 0.0F);
            put(row, 59, (ctx.active && any_call) ? 1.0F : 0.0F);
        }
        put(row, 60, ctx.nagashi_intact[seat] ? 1.0F : 0.0F);
    }

    const int mrow = 38;
    const int rlim = static_cast<int>(state.round.round_limit);
    const int live_wall =
        clamp_int(state.round.next_deck_ix - static_cast<int>(state.round.last_deck_ix) + 1, 0, 70);
    int tot_kan = 0;
    int p_kan = 0;
    int tot_meld = 0;
    int n_riichi = 0;
    for (int p = 0; p < kPlayers; ++p) {
        tot_kan += static_cast<int>(state.players.n_kan[p]);
        p_kan += state.players.n_kan[p] > 0 ? 1 : 0;
        tot_meld += static_cast<int>(state.players.meld_counts[p]);
        n_riichi += state.players.riichi[p] ? 1 : 0;
    }
    int doras_seen = 0;
    for (int f = 0; f < kTileTypes; ++f) {
        doras_seen += static_cast<int>(ctx.tiles_seen[f]) * static_cast<int>(ctx.dora_mult[f]);
    }
    for (int r = 0; r < 3; ++r) {
        doras_seen += (((ctx.own_red_mask | ctx.pub_red_mask) >> static_cast<u32>(r)) & 1U) ? 1 : 0;
    }
    const int s1_pts = state.round.score[order[0]] * 100;
    const int s4_pts = state.round.score[order[3]] * 100;
    const int ar = rank_of[actor] - 1;
    const int s_abv = ar > 0 ? state.round.score[order[ar - 1]] * 100 : actor_pts;
    const int s_blw = ar < 3 ? state.round.score[order[ar + 1]] * 100 : actor_pts;
    const int tbonus = static_cast<int>(state.round.kyotaku) * 1000 + state.round.honba * 300;
    const bool is_dlr = actor == static_cast<int>(state.round.dealer);

    put(mrow, round_wind < 2 ? round_wind : 2, 1.0F);
    put(mrow, 3 + (round_idx & 3), 1.0F);
    put(mrow,
        7,
        clampf(
            fdiv_exact(static_cast<float>(round_idx), static_cast<float>(rlim > 0 ? rlim : 1)),
            0.0F,
            1.5F
        ));
    put(mrow, 8, rlim >= 7 ? 1.0F : 0.0F);
    put(mrow, 9, round_idx == rlim ? 1.0F : 0.0F);
    put(mrow, 10, round_idx > rlim ? 1.0F : 0.0F);
    put(mrow, 11, round_idx >= rlim + 4 ? 1.0F : 0.0F);
    put(mrow, 12, clampf(static_cast<float>(state.round.honba) * 0.125F, 0.0F, 2.0F));
    put(mrow, 13, clampf(static_cast<float>(state.round.kyotaku) * 0.25F, 0.0F, 2.5F));
    put(mrow, 14, clampf(static_cast<float>(tbonus) * (1.0F / 4096.0F), 0.0F, 4.0F));
    put(mrow, 15, fdiv_exact(static_cast<float>(live_wall), 70.0F));
    put(mrow, 16, live_wall < 4 ? 1.0F : 0.0F);
    put(mrow, 17, (live_wall == 0 && !state.round.can_after_kan) ? 1.0F : 0.0F);
    put(mrow, 18, state.round.can_after_kan ? 1.0F : 0.0F);
    put(mrow,
        19,
        (tot_meld == 0 && state.players.discard_counts[actor] == 0 && live_wall >= 66) ? 1.0F
                                                                                       : 0.0F);
    put(mrow, 20, static_cast<float>(tot_kan) * 0.25F);
    put(mrow, 21, (tot_kan == 4 && p_kan >= 2) ? 1.0F : 0.0F);
    if (ctx.active) {
        const int ph =
            (ctx.is_discard_node || (!public_view && state.legal_action_mask[kActionTsumo] != 0U))
            ? 22
            : (state.round.kan_declared ? 24 : 23);
        put(mrow, ph, 1.0F);
    }
    put(mrow, 25, static_cast<float>(n_riichi) * 0.25F);
    put(mrow, 26, fdiv_exact(static_cast<float>(ctx.dora_count), 5.0F));
    put(mrow,
        27,
        clampf(
            fdiv_exact(static_cast<float>(ctx.dora_count * 4 + 3 - doras_seen), 23.0F),
            0.0F,
            1.0F
        ));
    put(mrow, 28, clampf(static_cast<float>(actor_pts - 25000) * (1.0F / 8192.0F), -4.0F, 8.0F));
    put(mrow, 29, clampf(static_cast<float>(actor_pts - 30000) * (1.0F / 8192.0F), -4.0F, 6.0F));
    put(mrow, 30, clampf(static_cast<float>(s1_pts - 30000) * (1.0F / 8192.0F), -3.0F, 6.0F));
    put(mrow, 31, s1_pts >= 30000 ? 1.0F : 0.0F);
    put(mrow, 32, clampf(static_cast<float>(s4_pts) * (1.0F / 8192.0F), -1.0F, 3.0F));
    put(mrow, 33, clampf(static_cast<float>(s1_pts - s4_pts) * (1.0F / 32768.0F), 0.0F, 3.0F));
    put(mrow, 34, clampf(static_cast<float>(s1_pts - actor_pts) * (1.0F / 8192.0F), 0.0F, 8.0F));
    put(mrow, 35, clampf(static_cast<float>(s1_pts - actor_pts) * (1.0F / 2048.0F), 0.0F, 1.0F));
    put(mrow, 36, clampf(static_cast<float>(s_abv - actor_pts) * (1.0F / 8192.0F), 0.0F, 8.0F));
    put(mrow, 37, clampf(static_cast<float>(s_abv - actor_pts) * (1.0F / 2048.0F), 0.0F, 1.0F));
    put(mrow, 38, clampf(static_cast<float>(actor_pts - s_blw) * (1.0F / 8192.0F), 0.0F, 8.0F));
    put(mrow, 39, clampf(static_cast<float>(actor_pts - s_blw) * (1.0F / 2048.0F), 0.0F, 1.0F));
    put(mrow, 40, clampf(static_cast<float>(actor_pts - s4_pts) * (1.0F / 8192.0F), 0.0F, 8.0F));
    put(mrow, 41, clampf(static_cast<float>(actor_pts - s4_pts) * (1.0F / 2048.0F), 0.0F, 1.0F));
    put(mrow, 42, (ar > 0 && (s_abv - actor_pts) <= 1000 + tbonus) ? 1.0F : 0.0F);
    put(mrow,
        43,
        (ar > 0 && (s_abv - actor_pts) <= (is_dlr ? 12000 : 8000) + tbonus) ? 1.0F : 0.0F);
    put(mrow,
        44,
        (ar > 0 && (s_abv - actor_pts) <= (is_dlr ? 18000 : 12000) + tbonus) ? 1.0F : 0.0F);
    put(mrow, 45, (ar < 3 && (actor_pts - s4_pts) <= 8000) ? 1.0F : 0.0F);
    if (!public_view) {
        put(mrow, 46 + clamp_int(static_cast<int>(sh.full_sh), -1, 6) + 1, 1.0F);
        put(mrow, 54, fmin_f32(1.5F, static_cast<float>(sh.max_best_ukeire) * (1.0F / 32.0F)));
        put(mrow,
            55,
            fmin_f32(1.5F, static_cast<float>(sh.best_tenpai_wait_live) * (1.0F / 16.0F)));
        put(mrow, 56, (ctx.is_discard_node && sh.riichi_tenpai_mask != 0ULL) ? 1.0F : 0.0F);
        put(mrow, 57, (ctx.is_discard_node && sh.has_clean_tenpai != 0U) ? 1.0F : 0.0F);
    }
    put(mrow,
        58,
        (!ctx.is_discard_node && ctx.active && target >= 0 && is_red_tile_id(target)) ? 1.0F
                                                                                      : 0.0F);
    put(mrow, 59, rules.enable_kiriage_mangan ? 1.0F : 0.0F);
    put(mrow, 60, rules.enable_west_round ? 1.0F : 0.0F);
    put(mrow, 61, rules.enable_tobi ? 1.0F : 0.0F);
    put(mrow, 62, rules.enable_agariyame ? 1.0F : 0.0F);
    put(mrow, 63, public_view ? 1.0F : 0.0F);
}

// Writes dense [125, 16] i8 descriptors (-1 for illegal) and optional compact CSR rows.
// Uses canonical codebase layout: [2]=source(4), [3]=face, [4]=red, [5]=from_draw, [6]=declare_riichi.
inline int encode_action_descriptors_v71(
    const State& state,
    u64 riichi_tenpai_mask,
    i8* dense_out_125x16,
    i8* compact_out_opt = nullptr
) noexcept {
    using namespace token_wire_detail;
    std::int32_t legacy[kActionDescriptorInts];
    encode_action_descriptors(state, legacy);
    if (dense_out_125x16 != nullptr) {
        std::memset(dense_out_125x16, -1, static_cast<std::size_t>(kActionDescriptorIntsV71));
    }
    int count = 0;
    auto emit_row = [&](int act, const i8 row16[16]) {
        if (dense_out_125x16 != nullptr) {
            std::memcpy(dense_out_125x16 + act * kActionWidthV71, row16, 16U);
        }
        if (compact_out_opt != nullptr) {
            std::memcpy(compact_out_opt + count * kActionWidthV71, row16, 16U);
        }
        ++count;
    };
    for (int act = 0; act < kMaxActions; ++act) {
        if (act == kActionRiichi || state.legal_action_mask[act] == 0U) {
            continue;
        }
        i8 row[16];
        for (int c = 0; c < 16; ++c) {
            row[c] = static_cast<i8>(legacy[act * 16 + c]);
        }
        emit_row(act, row);
    }
    const bool active = state.terminated == 0 && state.truncated == 0;
    if (active && state.legal_action_mask[kActionRiichi] != 0U) {
        auto emit_riichi = [&](int act_id, int tile37, i8 from_draw) {
            const int f = tile_face(tile37);
            const i8 red = is_red_tile_id(tile37) ? static_cast<i8>(1) : static_cast<i8>(0);
            const i8 row[16] = {
                static_cast<i8>(act_id),
                static_cast<i8>(kKindRiichiDiscard),
                static_cast<i8>(kAbsentSeat),
                static_cast<i8>(f),
                red,
                from_draw,
                static_cast<i8>(1),
                static_cast<i8>(f),
                static_cast<i8>(-1),
                static_cast<i8>(-1),
                static_cast<i8>(-1),
                red,
                static_cast<i8>(0),
                static_cast<i8>(0),
                static_cast<i8>(0),
                static_cast<i8>(0)
            };
            emit_row(act_id, row);
        };
        for (int t37 = 0; t37 < kTileTypesWithRed; ++t37) {
            const int f = tile_face(t37);
            if (state.legal_action_mask[t37] != 0U &&
                ((riichi_tenpai_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                emit_riichi(kActionRiichiDiscardFirst + t37, t37, static_cast<i8>(0));
            }
        }
        const int ld = static_cast<int>(state.round.last_draw);
        if (state.legal_action_mask[kActionTsumogiri] != 0U && ld >= 0 && ld < kTileTypesWithRed &&
            ((riichi_tenpai_mask >> static_cast<u32>(tile_face(ld))) & 1ULL) != 0ULL) {
            emit_riichi(kActionRiichiTsumogiri, ld, static_cast<i8>(1));
        }
    }
    return count;
}

// Strictly order-invariant 160-float privileged critic features + B1/B2a/B2b ground truth.
inline void extract_priv_and_belief_v71(
    const State& state,
    float* priv_out_160,
    BeliefTargetsV71* belief_out,
    const Tables* tables_opt = nullptr
) noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;
    const int actor = static_cast<int>(state.current_player);
    bool opp_cw[kPlayers][kTileTypes] = {};
    for (int p = 0; p < kPlayers; ++p) {
        if (tables_opt != nullptr && state.round.kan_declared != 0 &&
            p == static_cast<int>(state.round.last_player)) {
            hand_can_win_all(*tables_opt, state.players.hand_with_red[p], opp_cw[p]);
        } else {
            for (int f = 0; f < kTileTypes; ++f) {
                opp_cw[p][f] = state.players.can_win[p][f];
            }
        }
    }
    int pub_cnt[kTileTypes] = {};
    int pub_red[3] = {};
    int dora_mult[kTileTypes] = {};
    int ura_mult[kTileTypes] = {};
    int ura_cnt = 0;
    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        const int ind = static_cast<int>(state.round.dora_indicators[i]);
        if (ind >= 0) {
            const int f = tile_face(ind);
            ++pub_cnt[f];
            if (is_red_tile_id(ind)) {
                pub_red[f / 9] = 1;
            }
            ++dora_mult[dora_of_indicator(f)];
        }
        const int ura = static_cast<int>(state.round.ura_dora_indicators[i]);
        if (ura >= 0) {
            ++ura_cnt;
            ++ura_mult[dora_of_indicator(tile_face(ura))];
        }
    }
    for (int p = 0; p < kPlayers; ++p) {
        const int dcnt = static_cast<int>(state.players.discard_counts[p]);
        for (int s = 0; s < dcnt && s < kMaxRiverTiles; ++s) {
            const u16 e = state.players.river[p][s];
            if (e != kEmptyRiver && (e & kRiverGrayBit) == 0U) {
                const int t = static_cast<int>(e & kRiverTileMask);
                const int f = tile_face(t);
                ++pub_cnt[f];
                if (is_red_tile_id(t)) {
                    pub_red[f / 9] = 1;
                }
            }
        }
        for (int s = 0; s < kMaxMelds; ++s) {
            MeldInfo m;
            decode_meld(state, p, s, m);
            for (int ts = 0; !m.empty && ts < 4; ++ts) {
                if (m.present[ts]) {
                    ++pub_cnt[m.face[ts]];
                    if (m.red[ts]) {
                        pub_red[m.face[ts] / 9] = 1;
                    }
                }
            }
        }
    }
    if (priv_out_160 != nullptr) {
        std::memset(priv_out_160, 0, static_cast<std::size_t>(kPrivFeatDimV71) * sizeof(float));
        int all_hand_red = 0;
        for (int p = 0; p < kPlayers; ++p) {
            for (int r = 0; r < 3; ++r) {
                all_hand_red += static_cast<int>(state.players.hand_with_red[p][kTileTypes + r]);
            }
        }
        for (int rel = 1; rel <= 3; ++rel) {
            const int opp = (actor + rel) & 3;
            for (int f = 0; f < kTileTypes; ++f) {
                priv_out_160[(rel - 1) * kTileTypes + f] =
                    static_cast<float>(state.players.hand[opp][f]) * 0.25F;
            }
        }
        for (int f = 0; f < kTileTypes; ++f) {
            int sh = 0;
            for (int p = 0; p < kPlayers; ++p) {
                sh += static_cast<int>(state.players.hand[p][f]);
            }
            priv_out_160[102 + f] =
                static_cast<float>(clamp_int(4 - sh - pub_cnt[f], 0, 4)) * 0.25F;
        }
        for (int rel = 0; rel < kPlayers; ++rel) {
            const int seat = (actor + rel) & 3;
            int uh = 0;
            for (int f = 0; f < kTileTypes; ++f) {
                uh += static_cast<int>(state.players.hand[seat][f]) * ura_mult[f];
            }
            for (int s = 0; s < kMaxMelds; ++s) {
                MeldInfo m;
                decode_meld(state, seat, s, m);
                for (int ts = 0; !m.empty && ts < 4; ++ts) {
                    uh += m.present[ts] ? ura_mult[m.face[ts]] : 0;
                }
            }
            priv_out_160[136 + rel] = fmin_f32(2.0F, static_cast<float>(uh) * 0.125F);
        }
        priv_out_160[140] = fdiv_exact(static_cast<float>(ura_cnt), 5.0F);
        for (int rel = 1; rel <= 3; ++rel) {
            const int opp = (actor + rel) & 3;
            const int base = 141 + (rel - 1) * 6;
            const int opp_reds = static_cast<int>(state.players.hand_with_red[opp][34]) +
                static_cast<int>(state.players.hand_with_red[opp][35]) +
                static_cast<int>(state.players.hand_with_red[opp][36]);
            int opp_dora = 0;
            bool tenpai = false;
            int live_waits = 0;
            int deal_in = 0;
            for (int f = 0; f < kTileTypes; ++f) {
                opp_dora += static_cast<int>(state.players.hand[opp][f]) * dora_mult[f];
                if (opp_cw[opp][f]) {
                    tenpai = true;
                    live_waits += 4 -
                        clamp_int(static_cast<int>(state.players.hand[actor][f]) + pub_cnt[f],
                                  0,
                                  4);
                    deal_in += static_cast<int>(state.players.hand[actor][f]);
                }
            }
            priv_out_160[base + 0] = fdiv_exact(static_cast<float>(opp_reds), 3.0F);
            priv_out_160[base + 1] = fmin_f32(2.0F, static_cast<float>(opp_dora) * 0.125F);
            priv_out_160[base + 2] = tenpai ? 1.0F : 0.0F;
            priv_out_160[base + 3] =
                fmin_f32(1.5F, static_cast<float>(live_waits) * (1.0F / 16.0F));
            priv_out_160[base + 4] = is_furiten(state.players, opp) ? 1.0F : 0.0F;
            priv_out_160[base + 5] = fdiv_exact(static_cast<float>(deal_in), 14.0F);
        }
        priv_out_160[159] = fdiv_exact(
            static_cast<float>(
                clamp_int(3 - all_hand_red - pub_red[0] - pub_red[1] - pub_red[2], 0, 3)
            ),
            3.0F
        );
    }
    if (belief_out != nullptr) {
        for (int f = 0; f < kTileTypes; ++f) {
            const int seen =
                clamp_int(static_cast<int>(state.players.hand[actor][f]) + pub_cnt[f], 0, 4);
            if (seen >= 4) {
                belief_out->b1_owner[f] = 255U;
            } else {
                const int c1 = static_cast<int>(state.players.hand[(actor + 1) & 3][f]);
                const int c2 = static_cast<int>(state.players.hand[(actor + 2) & 3][f]);
                const int c3 = static_cast<int>(state.players.hand[(actor + 3) & 3][f]);
                if (c1 == 0 && c2 == 0 && c3 == 0) {
                    belief_out->b1_owner[f] = 0U;
                } else {
                    u8 best = 1U;
                    int bc = c1;
                    if (c2 > bc) {
                        best = 2U;
                        bc = c2;
                    }
                    if (c3 > bc) {
                        best = 3U;
                    }
                    belief_out->b1_owner[f] = best;
                }
            }
        }
        for (int rel = 1; rel <= 3; ++rel) {
            const int opp = (actor + rel) & 3;
            u64 wmask = 0ULL;
            for (int f = 0; f < kTileTypes; ++f) {
                if (opp_cw[opp][f]) {
                    wmask |= 1ULL << static_cast<u32>(f);
                }
            }
            belief_out->b2b_waits[rel - 1] = wmask;
            belief_out->b2a_tenpai[rel - 1] = wmask != 0ULL ? 1U : 0U;
        }
    }
}

inline void extract_priv_features_v71(
    const State& state,
    float* priv_out_160,
    const Tables* tables_opt = nullptr
) noexcept {
    extract_priv_and_belief_v71(state, priv_out_160, nullptr, tables_opt);
}

inline void extract_belief_targets_v71(
    const State& state,
    BeliefTargetsV71& out,
    const Tables* tables_opt = nullptr
) noexcept {
    extract_priv_and_belief_v71(state, nullptr, &out, tables_opt);
}

MAHCU_HD inline void encode_b3_target_v71(
    int delta_pts,
    bool actor_won,
    bool actor_dealt_in,
    bool any_won,
    float& out_delta,
    u8& out_outcome
) noexcept {
    out_delta = v71_detail::clampf(
        v71_detail::fdiv_exact(static_cast<float>(delta_pts), 24000.0F),
        -1.0F,
        1.0F
    );
    out_outcome = actor_won ? 0U : (actor_dealt_in ? 1U : (any_won ? 2U : 3U));
}

struct CompactArchiveViews;
struct PacketV71DenseViews;
struct PrivBeliefV71Views;

namespace fast {
struct DeviceBatch;
}

namespace cuda_detail {

void launch_packet_v71_shanten_fast(
    const fast::DeviceBatch& batch,
    Tables tables,
    ShantenOutV71* out,
    const u8* public_view_mask,
    void* stream
);

void launch_packet_v71_shanten_state(
    const State* states,
    int games,
    Tables tables,
    ShantenOutV71* out,
    const u8* public_view_mask,
    void* stream
);

void launch_packet_v71_core_compact_fast(
    const fast::DeviceBatch& batch,
    const ShantenOutV71* shanten_in,
    const CompactArchiveViews& archive,
    const RuleConfig& rules,
    const u8* public_view_mask,
    void* stream
);

void launch_packet_v71_core_dense_fast(
    const fast::DeviceBatch& batch,
    const ShantenOutV71* shanten_in,
    const PacketV71DenseViews& views,
    const RuleConfig& rules,
    void* stream
);

void launch_packet_v71_core_dense_state(
    const State* states,
    int games,
    const ShantenOutV71* shanten_in,
    const PacketV71DenseViews& views,
    const RuleConfig& rules,
    void* stream
);

void launch_extract_v71_priv_and_belief_fast(
    const fast::DeviceBatch& batch,
    Tables tables,
    const PrivBeliefV71Views& views,
    void* stream
);

void launch_extract_v71_priv_and_belief_state(
    const State* states,
    int games,
    Tables tables,
    const PrivBeliefV71Views& views,
    void* stream
);

}  // namespace cuda_detail

}  // namespace mahcu
