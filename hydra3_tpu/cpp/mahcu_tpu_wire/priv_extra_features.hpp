#pragma once

#include "priv_extra_v72_work.hpp"

namespace hydra3::tpu_host {

HYDRA3_TPU_ALWAYS_INLINE void EncodePrivExtraV72Work::stage1() noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;
    std::memset(
        out_extra_39x16,
        0,
        static_cast<std::size_t>(kTpuTokenCountV72 * kTpuPrivExtraColsV72) * sizeof(u16)
    );
    auto put = [&](int row, int col16, float v) noexcept {
        out_extra_39x16[row * kTpuPrivExtraColsV72 + col16] = float_to_bfloat16_bits(v);
    };
    auto put_u16 = [&](int row, int col16, u16 b) noexcept {
        out_extra_39x16[row * kTpuPrivExtraColsV72 + col16] = b;
    };

    actor = static_cast<int>(state.current_player) & 3;
    op_seat[0] = (actor + 1) & 3;
    op_seat[1] = (actor + 2) & 3;
    op_seat[2] = (actor + 3) & 3;
    const bool fact_a = privq_factorization_a;
    const int ld = static_cast<int>(state.round.last_deck_ix);
    const int nd = static_cast<int>(state.round.next_deck_ix);
    wall_rem = clamp_int(nd - ld + 1, 0, 70);
    const int hi_ix = (state.round.per_seat_queues != 0U)
        ? kFirstDrawIndex
        : ((nd < kPhysicalTiles) ? nd : (kPhysicalTiles - 1));
    const bool enable_kan_dora = (rules_opt != nullptr) ? rules_opt->enable_kan_dora : true;
    const int n_kan_doras = static_cast<int>(state.round.n_kan_doras);
    const int n_dora = revealed_omote_dora_count(n_kan_doras, enable_kan_dora);

    // Accumulate raw 37-tile counts directly in a single 64-byte cache line (zero to_tile_type
    // or is_red_tile branches inside the deck loop; fold 34..36 into {4, 13, 22} once after).
    u8 wall_bag37[kTileTypesWithRed] = {};
    const i8* deck = state.round.deck;
    if (fact_a) {
        int total_kans = static_cast<int>(state.players.n_kan[0]) +
            static_cast<int>(state.players.n_kan[1]) + static_cast<int>(state.players.n_kan[2]) +
            static_cast<int>(state.players.n_kan[3]);
        if (total_kans > kMaxKansPerRound) {
            total_kans = kMaxKansPerRound;
        }
        const int hi_c = (hi_ix < kPhysicalTiles) ? hi_ix : (kPhysicalTiles - 1);
        for (int ix = 0; ix <= hi_c; ++ix) {
            if (!deck_slot_is_unseen(ix, hi_c, n_kan_doras, total_kans, enable_kan_dora)) {
                continue;
            }
            const u32 tile = static_cast<u32>(static_cast<int>(deck[ix]));
            if (tile < static_cast<u32>(kTileTypesWithRed)) {
                ++wall_bag37[tile];
            }
        }
    } else {
        const int lo_ix = (ld > 0) ? ld : 0;
        int live_left = wall_rem;
        for (int ix = hi_ix; ix >= lo_ix && live_left > 0; --ix) {
            const u32 tile = static_cast<u32>(static_cast<int>(deck[ix]));
            if (tile < static_cast<u32>(kTileTypesWithRed)) {
                ++wall_bag37[tile];
                --live_left;
            }
        }
    }
    const int wall_red5 = fact_a
        ? ((wall_bag37[34] != 0U ? 1 : 0) + (wall_bag37[35] != 0U ? 1 : 0) +
           (wall_bag37[36] != 0U ? 1 : 0))
        : (static_cast<int>(wall_bag37[34]) + static_cast<int>(wall_bag37[35]) +
           static_cast<int>(wall_bag37[36]));
    wall_bag37[4] = static_cast<u8>(wall_bag37[4] + wall_bag37[34]);
    wall_bag37[13] = static_cast<u8>(wall_bag37[13] + wall_bag37[35]);
    wall_bag37[22] = static_cast<u8>(wall_bag37[22] + wall_bag37[36]);

    // Track sparse dora (1..5 faces) and only touch ura when !fact_a.
    u8 dora_mult[kTileTypes] = {};
    u8 ura_mult[kTileTypes] = {};

    int dora_faces[kMaxDoraIndicators];
    int ura_faces[kMaxDoraIndicators];
    int n_dora_faces = 0;
    int n_ura_faces = 0;
    u64 ura_nz_mask = 0ULL;
    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(state.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            const int df = v72_detail::dora_next_face(to_tile_type(di));
            dora_faces[n_dora_faces++] = df;
            ++dora_mult[df];
            ++dora_i8[df];
        }
        if (!fact_a) {
            const int ui = static_cast<int>(state.round.ura_dora_indicators[d]);
            if (ui >= 0 && ui < kTileTypesWithRed) {
                const int uf = v72_detail::dora_next_face(to_tile_type(ui));
                ura_faces[n_ura_faces++] = uf;
                ++ura_mult[uf];
                ura_nz_mask |= 1ULL << static_cast<u32>(uf);
            }
        }
    }

    // Extract opponent waits via SSE2 movemask (6 ops instead of 68-iter copy/loop).
    // W-01 P0 fix: use hand_with_red[op] (i8[37], NEVER hand[op] i8[34]) in hand_can_win_all on Chankan!

    const bool kan_decl = (state.round.kan_declared != 0);
    const int kan_lp = static_cast<int>(state.round.last_player);
    for (int o = 0; o < 3; ++o) {
        const int op = op_seat[o];
        if (kan_decl && op == kan_lp) {
            bool cw[kTileTypes] = {};
            hand_can_win_all(tables, state.players.hand_with_red[op], cw);
            u64 wmask = 0ULL;
            for (int f = 0; f < kTileTypes; ++f) {
                if (cw[f]) {
                    wmask |= 1ULL << static_cast<u32>(f);
                }
            }
            opp_waits[o] = wmask;
        } else {
            const bool* cw = state.players.can_win[op];
#if defined(__SSE2__)
            static_assert(sizeof(bool) == 1U, "bool must be 1 byte");
            const __m128i z = _mm_setzero_si128();
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cw));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cw + 16));
            const u32 m0 = static_cast<u32>(~_mm_movemask_epi8(_mm_cmpeq_epi8(b0, z))) & 0xFFFFU;
            const u32 m1 = static_cast<u32>(~_mm_movemask_epi8(_mm_cmpeq_epi8(b1, z))) & 0xFFFFU;
            opp_waits[o] = static_cast<u64>(m0) | (static_cast<u64>(m1) << 16U) |
                (cw[32] ? (1ULL << 32U) : 0ULL) | (cw[33] ? (1ULL << 33U) : 0ULL);
#else
            u64 wmask = 0ULL;
            for (int f = 0; f < kTileTypes; ++f) {
                if (cw[f]) {
                    wmask |= 1ULL << static_cast<u32>(f);
                }
            }
            opp_waits[o] = wmask;
#endif
        }
    }

    int opp_sh_arr[3] = {};
    int opp_dora_arr[3] = {};
    int opp_red_arr[3] = {};
    int opp_ura_arr[3] = {};
    int opp_wait_live_arr[3] = {};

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

    use_red = (rules_opt == nullptr) || rules_opt->use_red_fives;
    const i8* hero_h34 = state.players.hand[actor];
    for (int o = 0; o < 3; ++o) {
        const int op = op_seat[o];
        const i8* h_op = state.players.hand[op];
        int opp_dora = 0;
        for (int i = 0; i < n_dora_faces; ++i) {
            opp_dora += static_cast<int>(h_op[dora_faces[i]]);
        }
        int ura_cnt = 0;
        if (!fact_a) {
            for (int i = 0; i < n_ura_faces; ++i) {
                ura_cnt += static_cast<int>(h_op[ura_faces[i]]);
            }
        }
        const i8* h37_op = state.players.hand_with_red[op];
        int red_cnt = static_cast<int>(h37_op[34]) + static_cast<int>(h37_op[35]) +
            static_cast<int>(h37_op[36]);
        const int op_mc = static_cast<int>(state.players.meld_counts[op]);
        if (op_mc > 0) {
            const int mc_lim = (op_mc < kMaxMelds) ? op_mc : kMaxMelds;
            for (int m = 0; m < mc_lim; ++m) {
                const u16 mw = state.players.melds[op][m];
                if (meld_is_empty(mw)) {
                    continue;
                }
                const int tf = meld_target_type(mw);
                if (meld_is_chi(mw)) {
                    const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                    opp_dora += static_cast<int>(dora_mult[lo]) +
                        static_cast<int>(dora_mult[lo + 1]) + static_cast<int>(dora_mult[lo + 2]);
                    if (!fact_a) {
                        ura_cnt += static_cast<int>(ura_mult[lo]) +
                            static_cast<int>(ura_mult[lo + 1]) + static_cast<int>(ura_mult[lo + 2]);
                    }
                } else if (tf >= 0 && tf < kTileTypes) {
                    const int mult = meld_is_kan(mw) ? 4 : 3;
                    opp_dora += mult * static_cast<int>(dora_mult[tf]);
                    if (!fact_a) {
                        ura_cnt += mult * static_cast<int>(ura_mult[tf]);
                    }
                }
                if (use_red && meld_contains_red(mw)) {
                    ++red_cnt;
                }
            }
        }
        const int opp_sh = shanten_cnt34_i8_fast_cpu(tables, h_op, op_mc);
        const u64 wmask_o = opp_waits[o] & kMask34;
        const bool tenpai = (opp_waits[o] != 0ULL);
        const bool fur = is_furiten(state.players, op);
        int opp_wait_live = 0;
        int deal_in_o = 0;
        if (wmask_o != 0ULL) {
            u64 wrem = wmask_o;
            while (wrem != 0ULL) {
                const int f = std::countr_zero(wrem);
                wrem &= wrem - 1ULL;
                opp_wait_live += static_cast<int>(wall_bag37[f]);
                if (!fur) {
                    deal_in_o += static_cast<int>(hero_h34[f]);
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

    // Tile rows 0..33: dense cols 0..3 via LUTs; sparse col 7 (ura, skipped when fact_a) and
    // sparse cols 4..6, 8..14 ONLY over set bits of any_wait_mask (0 bits on ~75-85% of turns).
    const i8* h_op0 = state.players.hand[op_seat[0]];
    const i8* h_op1 = state.players.hand[op_seat[1]];
    const i8* h_op2 = state.players.hand[op_seat[2]];
    for (int f = 0; f < kTileTypes; ++f) {
        u16* row_out = out_extra_39x16 + static_cast<std::size_t>(f) * kTpuPrivExtraColsV72;
        row_out[0] = bf16_quarter_bits(static_cast<int>(h_op0[f]));
        row_out[1] = bf16_quarter_bits(static_cast<int>(h_op1[f]));
        row_out[2] = bf16_quarter_bits(static_cast<int>(h_op2[f]));
        row_out[3] = bf16_quarter_bits(static_cast<int>(wall_bag37[f]));
    }
    if (!fact_a) {
        u64 urem = ura_nz_mask;
        while (urem != 0ULL) {
            const int f = std::countr_zero(urem);
            urem &= urem - 1ULL;
            put_u16(f, 7, bf16_quarter_bits(static_cast<int>(ura_mult[f])));
        }
    }

    int hero_deal_in_cnt = 0;
    int hero_nonfuriten_deal_in_cnt = 0;
    const u64 w0_m = opp_waits[0] & kMask34;
    const u64 w1_m = opp_waits[1] & kMask34;
    const u64 w2_m = opp_waits[2] & kMask34;
    u64 any_wait_rem = w0_m | w1_m | w2_m;
    if (any_wait_rem != 0ULL) {
        const bool op_rii[3] = {
            state.players.riichi[op_seat[0]],
            state.players.riichi[op_seat[1]],
            state.players.riichi[op_seat[2]],
        };
        const bool op_conc[3] = {
            state.players.is_hand_concealed[op_seat[0]],
            state.players.is_hand_concealed[op_seat[1]],
            state.players.is_hand_concealed[op_seat[2]],
        };
        const int opp_dr[3] = {
            opp_dora_arr[0] + opp_red_arr[0],
            opp_dora_arr[1] + opp_red_arr[1],
            opp_dora_arr[2] + opp_red_arr[2],
        };
        const u64 nf_m[3] = {
            opp_fur_arr[0] ? 0ULL : w0_m,
            opp_fur_arr[1] ? 0ULL : w1_m,
            opp_fur_arr[2] ? 0ULL : w2_m,
        };
        while (any_wait_rem != 0ULL) {
            const int f = std::countr_zero(any_wait_rem);
            any_wait_rem &= any_wait_rem - 1ULL;
            const u64 fbit = 1ULL << static_cast<u32>(f);
            u16* row_out = out_extra_39x16 + static_cast<std::size_t>(f) * kTpuPrivExtraColsV72;
            bool any_nf = false;
            bool any_rii = false;
            bool any_dama = false;
            int max_dora_wait = 0;
            for (int o = 0; o < 3; ++o) {
                if ((opp_waits[o] & fbit) != 0ULL) {
                    row_out[4 + o] = kBf16One;
                    if (op_rii[o]) {
                        any_rii = true;
                    } else if (op_conc[o]) {
                        any_dama = true;
                    }
                    if ((nf_m[o] & fbit) != 0ULL) {
                        row_out[8 + o] = kBf16One;
                        any_nf = true;
                        if (opp_dr[o] > max_dora_wait) {
                            max_dora_wait = opp_dr[o];
                        }
                    }
                }
            }
            const int h_cnt = static_cast<int>(hero_h34[f]);
            hero_deal_in_cnt += h_cnt;
            if (any_nf) {
                row_out[11] = kBf16One;
                if (max_dora_wait > 0) {
                    row_out[12] = bf16_eighth_clamped_bits(max_dora_wait);
                }
                hero_nonfuriten_deal_in_cnt += h_cnt;
            }
            if (any_rii) {
                row_out[13] = kBf16One;
            }
            if (any_dama) {
                row_out[14] = kBf16One;
            }
        }
    }

    for (int o = 0; o < 3; ++o) {
        const int op = op_seat[o];
        const int row = 35 + o;
        put(row, 0, clampf(fdiv_exact(static_cast<float>(opp_sh_arr[o]), 7.0F), 0.0F, 1.0F));
        put(row, 1, clampf(static_cast<float>(opp_wait_live_arr[o]) * (1.0F / 32.0F), 0.0F, 1.0F));
        if (opp_tenpai_arr[o]) {
            put_u16(row, 2, kBf16One);
            if (!state.players.riichi[op] && state.players.is_hand_concealed[op]) {
                put_u16(row, 10, kBf16One);
            }
        }
        if (opp_fur_arr[o]) {
            put_u16(row, 3, kBf16One);
        } else if (opp_wait_live_arr[o] > 0) {
            put(row,
                12,
                clampf(static_cast<float>(opp_wait_live_arr[o]) * (1.0F / 32.0F), 0.0F, 1.0F));
        }
        put(row, 4, clampf(fdiv_exact(static_cast<float>(opp_red_arr[o]), 3.0F), 0.0F, 1.0F));
        put_u16(row, 5, bf16_eighth_clamped_bits(opp_dora_arr[o]));
        if (!fact_a && opp_ura_arr[o] > 0) {
            put_u16(row, 6, bf16_eighth_clamped_bits(opp_ura_arr[o]));
        }
        if (hero_deal_in_cnt > 0) {
            put(row,
                7,
                clampf(fdiv_exact(static_cast<float>(hero_deal_in_cnt), 14.0F), 0.0F, 1.0F));
        }
        if (hero_deal_in_to_opp[o] > 0) {
            put(row,
                8,
                clampf(fdiv_exact(static_cast<float>(hero_deal_in_to_opp[o]), 14.0F), 0.0F, 1.0F));
        }
        if (opp_sh_arr[o] == 1) {
            put_u16(row, 9, kBf16One);
        }
        put_u16(row, 11, bf16_eighth_clamped_bits(opp_dora_arr[o] + opp_red_arr[o]));
    }

    if (hero_deal_in_cnt > 0) {
        put(34, 0, clampf(fdiv_exact(static_cast<float>(hero_deal_in_cnt), 14.0F), 0.0F, 1.0F));
    }
    put(34, 4, fdiv_exact(static_cast<float>(total_opp_tenpai), 3.0F));
    if (hero_nonfuriten_deal_in_cnt > 0) {
        put_u16(34, 8, kBf16One);
    }
    put(34, 9, fdiv_exact(static_cast<float>(n_opps_iishanten), 3.0F));
    put_u16(34, 10, bf16_eighth_clamped_bits(sum_opp_dora_plus_red));
    put(34, 11, clampf(fdiv_exact(static_cast<float>(max_opp_dora_plus_red), 6.0F), 0.0F, 1.0F));
    put(34, 12, fdiv_exact(static_cast<float>(n_opps_dama_tenpai), 3.0F));
    if (any_opp_furiten_tenpai) {
        put_u16(34, 13, kBf16One);
    }

    put(38, 0, clampf(fdiv_exact(static_cast<float>(wall_red5), 3.0F), 0.0F, 1.0F));
    put(38, 1, fdiv_exact(static_cast<float>(total_opp_tenpai), 3.0F));
    put(38, 2, fdiv_exact(static_cast<float>(wall_rem), 70.0F));
    put(38, 8, clampf(fdiv_exact(static_cast<float>(min_opp_shanten), 7.0F), 0.0F, 1.0F));
    put(38, 9, clampf(static_cast<float>(sum_opp_live_waits) * (1.0F / 32.0F), 0.0F, 1.0F));
    put(38, 10, clampf(fdiv_exact(static_cast<float>(sum_opp_red5), 3.0F), 0.0F, 1.0F));
    put(38, 11, fdiv_exact(static_cast<float>(n_opps_dama_tenpai), 3.0F));
    put(38, 12, fdiv_exact(static_cast<float>(n_opps_iishanten), 3.0F));
    if (any_opp_furiten_tenpai) {
        put_u16(38, 13, kBf16One);
    }
}

}  // namespace hydra3::tpu_host
