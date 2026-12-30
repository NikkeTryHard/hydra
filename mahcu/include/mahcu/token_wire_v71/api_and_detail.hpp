
#pragma once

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

}  // namespace mahcu
