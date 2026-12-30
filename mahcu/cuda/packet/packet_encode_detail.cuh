// Shared packet row/descriptor encoders for the warp-cooperative token kernel.
#pragma once

#include "packet_state_detail.cuh"

namespace mahcu::cuda_detail {

// Writes one half of a 48-column face row. Two lanes of a warp encode the same
// row in lockstep over disjoint copy records, so they touch disjoint u16 columns
// with no read-modify-write and no race. When half is 0 it writes columns 0..28
// (header, dora indicators, and copy records 0 and 1); when half is 1 it writes
// columns 29..47 (copy records 2 and 3 plus the reserved feature column).
template <bool kUseSideband>
__device__ __forceinline__ void encode_tile_row_half(
    const KeptState& k,
    int face,
    int pub_cnt,
    int pub_red,
    u64 t0,
    u64 t1,
    u64 t2,
    u64 t3,
    int half,
    u16* row
) {
    using namespace token_wire_detail;
    const bool priv = !kUseSideband || ((k.flags & kKeptPublicView) == 0U);
    const int actor = static_cast<int>(k.cur);
    const int hand_count = priv ? kept_hand_count(k, face) : 0;
    const bool own_red = priv && is_five_face(face) && k.red[face / 9] > 0U;
    const bool is_drawn_face =
        priv && ((k.flags & kKeptDrawnPresent) != 0U) && (static_cast<int>(k.drawn_face) == face);
    const bool drawn_red = (k.flags & kKeptDrawnRed) != 0U;
    const int held = hand_count < 4 ? hand_count : 4;

    if (half == 0) {
        row[0] = f32_to_bf16(static_cast<float>(hand_count));
        row[1] = f32_to_bf16(own_red ? 1.0F : 0.0F);
        row[2] = f32_to_bf16(is_drawn_face ? 1.0F : 0.0F);
        row[3] = f32_to_bf16((drawn_red && is_drawn_face) ? 1.0F : 0.0F);
        row[4] = f32_to_bf16(static_cast<float>(pub_cnt));
        row[5] = f32_to_bf16(static_cast<float>(pub_red));
#pragma unroll
        for (int i = 0; i < kMaxDoraIndicators; ++i) {
            const int ind = static_cast<int>(k.dora[i]);
            const bool vis = (ind >= 0) && (tile_face(ind) == face);
            row[kTokenIndicatorFirst + i] = f32_to_bf16(vis ? 1.0F : 0.0F);
        }
    }

    const bool has_concealed_red =
        own_red && (is_drawn_face ? (!drawn_red && held >= 2) : (held >= 1));
    const int concealed_red_slot = is_drawn_face ? (held - 2) : (held - 1);

    const int rec_begin = half != 0 ? 2 : 0;
    const int rec_end = half != 0 ? kTokenCopyRecords : 2;
#pragma unroll 1
    for (int rec = rec_begin; rec < rec_end; ++rec) {
        const int off = kTokenCopyRecordFirst + rec * kTokenCopyRecordWidth;
        if (rec < held) {
            const bool own_drawn = is_drawn_face && (rec == held - 1);
            const int origin = own_drawn ? 2 : 1;
            const bool red = (own_drawn && own_red && drawn_red) ||
                (has_concealed_red && rec == concealed_red_slot);
            row[off + 0] = f32_to_bf16(1.0F);
            row[off + 1] = f32_to_bf16(static_cast<float>(origin));
            row[off + 2] = 0U;
            row[off + 3] = f32_to_bf16(static_cast<float>(kAbsentSeat));
            row[off + 4] = 0U;
            row[off + 5] = 0U;
            row[off + 6] = f32_to_bf16(red ? 1.0F : 0.0F);
            row[off + 7] = f32_to_bf16(own_drawn ? 1.0F : 0.0F);
            row[off + 8] = 0U;
        } else {
            const u64 key = pick_top4(rec - held, t0, t1, t2, t3);
            if (key != kEmptyTopKey) {
                const int exp = static_cast<int>((key >> 31U) & 0xFFU);
                const int call = static_cast<int>((key >> 23U) & 0xFFU);
                const int origin = static_cast<int>((key >> 20U) & 7U);
                const int owner_abs = static_cast<int>((key >> 17U) & 7U);
                const int source_abs = static_cast<int>((key >> 14U) & 7U);
                const int kind = static_cast<int>((key >> 10U) & 0xFU);
                const bool drawn = ((key >> 9U) & 1U) != 0U;
                const bool red = ((key >> 8U) & 1U) != 0U;
                const int owner = owner_abs < kPlayers ? ((owner_abs - actor) & 3) : kAbsentSeat;
                const int source = source_abs < kPlayers ? ((source_abs - actor) & 3) : kAbsentSeat;
                row[off + 0] = f32_to_bf16(1.0F);
                row[off + 1] = f32_to_bf16(static_cast<float>(origin));
                row[off + 2] = f32_to_bf16(static_cast<float>(owner));
                row[off + 3] = f32_to_bf16(static_cast<float>(source));
                row[off + 4] =
                    exp > 0 ? f32_to_bf16(static_cast<float>(exp) * kInvHistoryScale) : 0U;
                row[off + 5] =
                    call > 0 ? f32_to_bf16(static_cast<float>(call) * kInvHistoryScale) : 0U;
                row[off + 6] = f32_to_bf16(red ? 1.0F : 0.0F);
                row[off + 7] = f32_to_bf16(drawn ? 1.0F : 0.0F);
                row[off + 8] = f32_to_bf16(static_cast<float>(kind));
            } else {
#pragma unroll
                for (int f = 0; f < kTokenCopyRecordWidth; ++f) {
                    row[off + f] = 0U;
                }
            }
        }
    }
    if (half != 0) {
        bool has_riichi_disc = false;
        for (int s = 0; s < kPlayers; ++s) {
            const int rd = static_cast<int>(k.riichi_decl[s]);
            if (rd >= 0 && (rd & 0x3F) == face) {
                has_riichi_disc = true;
            }
        }
        row[kTokenReservedFeature] = f32_to_bf16(has_riichi_disc ? 1.0F : 0.0F);
    }
}

// Single-lane fallback: encoded rows 32..33 (faces 32..33) in Phase 2b, where
// one lane owns the whole row and there is no partner to split the columns
// with.
template <bool kUseSideband>
__device__ __forceinline__ void encode_tile_row(
    const KeptState& k,
    int face,
    int pub_cnt,
    int pub_red,
    u64 t0,
    u64 t1,
    u64 t2,
    u64 t3,
    u16* row
) {
    encode_tile_row_half<kUseSideband>(k, face, pub_cnt, pub_red, t0, t1, t2, t3, 0, row);
    encode_tile_row_half<kUseSideband>(k, face, pub_cnt, pub_red, t0, t1, t2, t3, 1, row);
}

__device__ __forceinline__ int compute_seat_rank(const KeptState& k, int seat) {
    const i32 s = k.score[seat];
    const i8 w = k.init_wind[seat];
    int better = 0;
#pragma unroll
    for (int other = 0; other < kPlayers; ++other) {
        if (k.score[other] > s || (k.score[other] == s && k.init_wind[other] < w)) {
            ++better;
        }
    }
    return 1 + better;
}

template <bool kUseSideband>
__device__ __forceinline__ void encode_seat_row(const KeptState& k, int relative, u16* row) {
    const bool public_view = kUseSideband && ((k.flags & kKeptPublicView) != 0U);
    const int actor = static_cast<int>(k.cur);
    const int seat = (actor + relative) & 3;
    const u32 su = static_cast<u32>(seat);
    const u32 au = static_cast<u32>(actor);
    const int round_wind = static_cast<int>(k.round) / 4;
    const int dealer = static_cast<int>(k.dealer);
    const bool furiten =
        !public_view && ((((k.flags0 >> (16U + au)) | (k.flags0 >> (20U + au))) & 1U) != 0U);
    const bool actor_riichi = ((k.flags0 >> au) & 1U) != 0U;
    const int furiten_ordinal = furiten ? (actor_riichi ? 2 : 1) : 0;
    const bool seat_riichi = ((k.flags0 >> su) & 1U) != 0U;
    const bool seat_decl = ((k.flags0 >> (4U + su)) & 1U) != 0U;
    const int riichi_state = seat_riichi ? 2 : (seat_decl ? 1 : 0);
    const u32 seat_ippatsu = (k.flags0 >> (12U + su)) & 1U;
    const int rank = compute_seat_rank(k, seat);

    const int lp = static_cast<int>(k.last_public[seat]);
    const int ld = static_cast<int>(k.last_discard[seat]);
    const int lc = static_cast<int>(k.last_call[seat]);
    const int lr = static_cast<int>(k.last_riichi[seat]);

    row[0] = f32_to_bf16(1.0F);
    row[1] = f32_to_bf16(static_cast<float>(relative) * kInvThree);
    row[2] = f32_to_bf16(static_cast<float>(k.seat_wind[seat]) * kInvThree);
    row[3] = f32_to_bf16(dealer == seat ? 1.0F : 0.0F);
    row[4] = f32_to_bf16(scale_score(k.score[seat]));
    row[5] = f32_to_bf16(static_cast<float>(rank - 1) * kInvThree);
    row[6] = f32_to_bf16(static_cast<float>(riichi_state) * kInvTwo);
    row[7] = f32_to_bf16(static_cast<float>(seat_ippatsu));
    row[8] = f32_to_bf16(static_cast<float>(k.meld_counts[seat]) * kInvFour);
    row[9] = lp > 0 ? f32_to_bf16(static_cast<float>(lp) * kInvHistoryScale) : 0U;
    row[10] = ld > 0 ? f32_to_bf16(static_cast<float>(ld) * kInvHistoryScale) : 0U;
    row[11] = lc > 0 ? f32_to_bf16(static_cast<float>(lc) * kInvHistoryScale) : 0U;
    row[12] = lr > 0 ? f32_to_bf16(static_cast<float>(lr) * kInvHistoryScale) : 0U;
    row[13] = f32_to_bf16(static_cast<float>(k.init_wind[seat]) * kInvThree);
    row[14] = f32_to_bf16(actor == seat ? 1.0F : 0.0F);
    row[15] = relative == 0 ? f32_to_bf16(static_cast<float>(furiten_ordinal) * kInvThree) : 0U;
    const bool is_self = relative == 0;
    const bool can_tsumo =
        !public_view && is_self && ((k.flags & kKeptActive) != 0U) && kept_legal(k, kActionTsumo);
    const bool can_riichi =
        !public_view && is_self && ((k.flags & kKeptActive) != 0U) && kept_legal(k, kActionRiichi);
    row[16] = f32_to_bf16(can_tsumo ? 1.0F : 0.0F);
    row[17] = f32_to_bf16(can_riichi ? 1.0F : 0.0F);
    row[18] = f32_to_bf16(static_cast<float>((dealer - seat) & 3) * kInvThree);
    row[19] = f32_to_bf16(
        static_cast<float>((static_cast<int>(k.seat_wind[seat]) - round_wind) & 3) * kInvThree
    );
    const int rd_seat = static_cast<int>(k.riichi_decl[seat]);
    row[20] = f32_to_bf16((rd_seat >= 0 && (rd_seat & 0x40) != 0) ? 1.0F : 0.0F);
#pragma unroll
    for (int col = 21; col < kTokenWidth; ++col) {
        row[col] = 0U;
    }
}

template <bool kUseSideband>
__device__ __forceinline__ void encode_match_row(const KeptState& k, u16* row) {
    const bool public_view = kUseSideband && ((k.flags & kKeptPublicView) != 0U);
    const int actor = static_cast<int>(k.cur);
    const int round_index = static_cast<int>(k.round);
    const int round_wind = round_index / 4;
    const int dealer = static_cast<int>(k.dealer);
    const int live_wall_raw = k.next_deck_ix - static_cast<int>(k.last_deck_ix) + 1;
    const int live_wall = live_wall_raw > 0 ? live_wall_raw : 0;
    const int kan_count = static_cast<int>(k.n_kan[0]) + static_cast<int>(k.n_kan[1]) +
        static_cast<int>(k.n_kan[2]) + static_cast<int>(k.n_kan[3]);
    int phase = 0;
    if ((k.flags & kKeptActive) != 0U) {
        if (((k.flags & kKeptDiscardNode) != 0U) || (!public_view && kept_legal(k, kActionTsumo))) {
            phase = 1;
        } else if ((k.flags & kKeptKanDeclared) != 0U) {
            phase = 3;
        } else {
            phase = 2;
        }
    }
    i32 smax = k.score[0];
    i32 smin = k.score[0];
#pragma unroll
    for (int s = 1; s < kPlayers; ++s) {
        if (k.score[s] > smax) {
            smax = k.score[s];
        }
        if (k.score[s] < smin) {
            smin = k.score[s];
        }
    }
    const int actor_rank = compute_seat_rank(k, actor);

    row[0] = f32_to_bf16(1.0F);
    row[1] = f32_to_bf16(static_cast<float>(round_wind) * kInvThree);
    row[2] = f32_to_bf16(static_cast<float>(((round_index % 4 + 4) % 4) + 1) * kInvSixteen);
    row[3] = f32_to_bf16(static_cast<float>(k.honba) * kInvEight);
    row[4] = f32_to_bf16(static_cast<float>(k.kyotaku) * kInvFour);
    row[5] = f32_to_bf16(static_cast<float>((dealer - actor) & 3) * kInvThree);
    row[6] = f32_to_bf16(static_cast<float>(live_wall) * kInvSeventy);
    row[7] = f32_to_bf16(static_cast<float>(kan_count) * kInvFour);
    row[8] = f32_to_bf16(static_cast<float>(phase) * kInvFive);
    row[9] = f32_to_bf16(dealer == actor ? 1.0F : 0.0F);
    row[10] = f32_to_bf16(static_cast<float>(k.seat_wind[actor]) * kInvThree);
    row[11] = f32_to_bf16(static_cast<float>(round_index) * kInvSixteen);
    row[12] = f32_to_bf16(scale_score(smax - smin));
    row[13] = f32_to_bf16(scale_score(k.score[actor]));
    row[14] = f32_to_bf16(static_cast<float>(actor_rank - 1) * kInvThree);
    row[15] = 0U;
#pragma unroll
    for (int col = 16; col < kTokenWidth; ++col) {
        row[col] = 0U;
    }
}

__device__ __forceinline__ int4 encode_descriptor_quad(const KeptState& k, int action, int sub) {
    using namespace token_wire_detail;
    if (!kept_legal(k, action)) {
        return make_int4(-1, -1, -1, -1);
    }
    const int actor = static_cast<int>(k.cur);
    const int target = static_cast<int>(k.target);
    const int last_player = static_cast<int>(k.last_player);
    const int last_draw = static_cast<int>(k.last_draw);
    const bool kan_declared = (k.flags & kKeptKanDeclared) != 0U;
    const bool riichi_discard_phase = ((k.flags0 >> static_cast<u32>(4 + actor)) & 1U) != 0U;
    const int target_face = tile_face(target);
    const bool target_red = is_red_tile_id(target);

    const bool hand_discard = action < kTileTypesWithRed;
    const bool tsumogiri = action == kActionTsumogiri;
    const bool self_kan = action >= kTileTypesWithRed && action < kActionTsumogiri;
    const int kan_face = action - kTileTypesWithRed;
    const bool riichi = action == kActionRiichi;
    const bool tsumo = action == kActionTsumo;
    const bool ron = action == kActionRon;
    const bool pon = action == kActionPon || action == kActionPonRed;
    const bool open_kan = action == kActionOpenKan;
    const bool chi = action >= kActionChiL && action <= kActionChiRRed;
    const bool pass = action == kActionPass;
    const bool kyuushu = action == kActionKyuushu;
    const bool claim = pon || open_kan || chi || ron;
    const bool discard_family = hand_discard || tsumogiri;

    const bool has_pon = (kan_face >= 0 && kan_face < kTileTypes) &&
        (((kan_face < 32 ? (k.pon_lo >> static_cast<u32>(kan_face))
                         : (k.pon_hi >> static_cast<u32>(kan_face - 32))) &
          1U) != 0U);
    int kind = kKindAcceptAbortiveDraw;
    if (kyuushu) {
        kind = kKindAbortNineTerminals;
    }
    if (pass) {
        kind = kKindPass;
    }
    if (chi) {
        kind = kKindChi;
    }
    if (open_kan) {
        kind = kKindDaiminkan;
    }
    if (pon) {
        kind = kKindPon;
    }
    if (ron) {
        kind = kKindRon;
    }
    if (tsumo) {
        kind = kKindTsumo;
    }
    if (riichi) {
        kind = kKindRiichiDiscard;
    }
    if (self_kan) {
        kind = has_pon ? kKindKakan : kKindAnkan;
    }
    if (discard_family) {
        kind =
            riichi_discard_phase ? kKindRiichiDiscard : (tsumogiri ? kKindTsumogiri : kKindDiscard);
    }

    if (sub == 0) {
        const int source = claim ? ((last_player - actor) & 3) : kAbsentSeat;
        const bool kakan = self_kan && kind == kKindKakan;
        int primary = -1;
        if (hand_discard) {
            primary = action;
        }
        if (tsumogiri) {
            primary = last_draw;
        }
        if (kakan) {
            primary = kan_face;
        }
        if (claim) {
            primary = target;
        }
        if (tsumo) {
            primary = last_draw;
        }
        return make_int4(action, kind, source, tile_face(primary));
    }

    const bool kakan = self_kan && kind == kKindKakan;
    const bool ankan = self_kan && kind == kKindAnkan;
    const int chi_slot = chi ? (action - kActionChiL) : 0;
    const int chi_first = target_face + chi_first_offset(chi_slot);
    const int chi_second = target_face + chi_second_offset(chi_slot);

    if (sub == 1) {
        const bool kakan_red = is_five_face(kan_face) && kept_own_red(k, kan_face) > 0 &&
            kept_own_black(k, kan_face) == 0;
        int primary_red = 0;
        if (hand_discard) {
            primary_red = is_red_tile_id(action) ? 1 : 0;
        }
        if (tsumogiri) {
            primary_red = is_red_tile_id(last_draw) ? 1 : 0;
        }
        if (kakan) {
            primary_red = kakan_red ? 1 : 0;
        }
        if (claim) {
            primary_red = target_red ? 1 : 0;
        }
        if (tsumo) {
            primary_red = is_red_tile_id(last_draw) ? 1 : 0;
        }
        int from_draw = 0;
        if (tsumogiri) {
            from_draw = 1;
        } else if (claim) {
            from_draw =
                (ron && kan_declared) ? 0 : static_cast<int>((k.flags & kKeptOfferedDrawn) != 0U);
        }
        const int declare_riichi = kind == kKindRiichiDiscard ? 1 : 0;
        int removal0 = -1;
        if (hand_discard) {
            removal0 = tile_face(action);
        }
        if (tsumogiri) {
            removal0 = tile_face(last_draw);
        }
        if (self_kan) {
            removal0 = kan_face;
        }
        if (chi) {
            removal0 = chi_first;
        }
        if (pon || open_kan) {
            removal0 = target_face;
        }
        return make_int4(primary_red, from_draw, declare_riichi, removal0);
    }

    const bool chi_red_action =
        action == kActionChiLRed || action == kActionChiMRed || action == kActionChiRRed;

    if (sub == 2) {
        int removal1 = -1;
        int removal2 = -1;
        int removal3 = -1;
        if (ankan) {
            removal1 = kan_face;
        }
        if (chi) {
            removal1 = chi_second;
        }
        if (pon || open_kan) {
            removal1 = target_face;
        }
        if (ankan) {
            removal2 = kan_face;
        }
        if (open_kan) {
            removal2 = target_face;
        }
        if (ankan) {
            removal3 = kan_face;
        }
        const bool kakan_red = is_five_face(kan_face) && kept_own_red(k, kan_face) > 0 &&
            kept_own_black(k, kan_face) == 0;
        const bool ankan_red = is_five_face(kan_face) && kept_own_red(k, kan_face) > 0;
        const bool chi_red_first =
            chi_red_action && is_five_face(chi_first) && kept_own_red(k, chi_first) > 0;
        const bool pon_red = action == kActionPonRed && is_five_face(target_face) &&
            kept_own_red(k, target_face) > 0;
        const bool open_kan_red =
            is_five_face(target_face) && !target_red && kept_own_red(k, target_face) > 0;
        int removal_red0 = 0;
        if (hand_discard) {
            removal_red0 = is_red_tile_id(action) ? 1 : 0;
        }
        if (tsumogiri) {
            removal_red0 = is_red_tile_id(last_draw) ? 1 : 0;
        }
        if (kakan) {
            removal_red0 = kakan_red ? 1 : 0;
        }
        if (ankan) {
            removal_red0 = ankan_red ? 1 : 0;
        }
        if (chi) {
            removal_red0 = chi_red_first ? 1 : 0;
        }
        if (pon) {
            removal_red0 = pon_red ? 1 : 0;
        }
        if (open_kan) {
            removal_red0 = open_kan_red ? 1 : 0;
        }
        return make_int4(removal1, removal2, removal3, removal_red0);
    }

    const bool chi_red_second =
        chi_red_action && is_five_face(chi_second) && kept_own_red(k, chi_second) > 0;
    const int removal_red1 = (chi && chi_red_second) ? 1 : 0;
    const int claim_intent =
        (kind == kKindChi || kind == kKindPon || kind == kKindDaiminkan || kind == kKindRon) ? 1
                                                                                             : 0;
    return make_int4(removal_red1, 0, 0, claim_intent);
}

}  // namespace mahcu::cuda_detail
