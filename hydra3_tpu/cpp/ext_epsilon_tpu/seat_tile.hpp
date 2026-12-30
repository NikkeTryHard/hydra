#pragma once

namespace hydra3::tpu_ext {
namespace detail {
inline void eps_encode_seat_tile_and_rel(
    const EpsParsedState& ps,
    const RowWritePointers& dst,
    ThreadScratch& sc_ws,
    const EpsHistoryOut& hist,
    int E_stored,
    int E,
    const mahcu::State& st,
    int self,
    const u8* riichi_lvl,
    const u8* cur_wait,
    const u8* cur_ukeire
) noexcept {
    const auto& riichi_pos = hist.riichi_pos;
    const auto& last_disc_pos = hist.last_disc_pos;
    const auto& disc_cnt = hist.disc_cnt;
    const auto& meld_cnt_p = hist.meld_cnt_p;
    const auto& kan_cnt_p = hist.kan_cnt_p;
    const auto& open_yakuhai = hist.open_yakuhai;
    const auto& open_suit_mask = hist.open_suit_mask;
    const auto& open_has_term = hist.open_has_term;
    const auto& open_has_chi = hist.open_has_chi;
    const auto& open_dora = hist.open_dora;
    const auto& nagashi_ok = hist.nagashi_ok;
    const auto& menzen_p = hist.menzen_p;
    const auto& safety = hist.safety;
    // Write SEAT tokens (4 x 21 cats + 4 x 2 scalars + relation_attr[1..4])
    for (int r = 0; r < 4; ++r) {
        i32* sc = dst.seat_cat + static_cast<std::size_t>(r) * kEpsSeatCatW;
        int rk = 0;
        for (int q = 0; q < 4; ++q) {
            if (q != r && eps_above(ps.scores[q], ps.abs_seat[q], ps.scores[r], ps.abs_seat[r])) {
                ++rk;
            }
        }
        int open_suit = 0;
        if (meld_cnt_p[r] > 0U) {
            const u32 smask = static_cast<u32>(open_suit_mask[r]);
            if (smask == 0U) {
                open_suit = 4;  // HONORS
            } else if (std::popcount(smask) == 1) {
                const int s_phys = std::countr_zero(smask);
                open_suit = static_cast<int>(ps.canon_suit[s_phys]) + 1;
            }
        }
        sc[0] = r + 1;
        sc[1] = ((r - static_cast<int>(ps.rel_dealer) + 4) & 3) + 1;
        sc[2] = rk + 1;
        sc[3] = static_cast<i32>(riichi_lvl[r]) + 1;
        sc[4] = st.players.ippatsu[(self + r) & 3] ? 1 : 0;
        sc[5] = static_cast<i32>(menzen_p[r]);
        sc[6] = (disc_cnt[r] == 0U) ? 1 : 0;
        sc[7] = mahcu::clamp_int(static_cast<int>(meld_cnt_p[r]), 0, 4);
        sc[8] = mahcu::clamp_int(static_cast<int>(kan_cnt_p[r]), 0, 4);
        sc[9] = mahcu::clamp_int(static_cast<int>(disc_cnt[r]), 0, 86);
        sc[10] = mahcu::clamp_int(static_cast<int>(open_yakuhai[r]), 0, 5);
        sc[11] = open_suit;
        sc[12] = (meld_cnt_p[r] > 0U && open_has_term[r] == 0U) ? 1 : 0;
        sc[13] = (meld_cnt_p[r] > 0U && open_has_chi[r] == 0U) ? 1 : 0;
        sc[14] = mahcu::clamp_int(static_cast<int>(open_dora[r]), 0, 23);
        sc[15] = static_cast<i32>(nagashi_ok[r]);
        if (r == 0) {
            for (int k = 16; k < 21; ++k) {
                sc[k] = 0;
            }
        } else {
            sc[16] = eps_score_ladder_grade(
                ps.scores,
                ps.abs_seat,
                ps.rel_dealer,
                ps.honba,
                ps.kyotaku,
                0,
                r,
                false,
                true
            );
            sc[17] = eps_score_ladder_grade(
                ps.scores,
                ps.abs_seat,
                ps.rel_dealer,
                ps.honba,
                ps.kyotaku,
                0,
                r,
                false,
                false
            );
            sc[18] = eps_score_ladder_grade(
                ps.scores,
                ps.abs_seat,
                ps.rel_dealer,
                ps.honba,
                ps.kyotaku,
                0,
                r,
                true,
                true
            );
            sc[19] = eps_score_ladder_grade(
                ps.scores,
                ps.abs_seat,
                ps.rel_dealer,
                ps.honba,
                ps.kyotaku,
                r,
                0,
                false,
                true
            );
            sc[20] = eps_score_ladder_grade(
                ps.scores,
                ps.abs_seat,
                ps.rel_dealer,
                ps.honba,
                ps.kyotaku,
                r,
                0,
                true,
                true
            );
        }
        float* ss = dst.seat_scalar + static_cast<std::size_t>(r) * kEpsSeatScalarW;
        ss[0] = bf16_pre(static_cast<float>(ps.scores[r]) / 100000.0F);
        ss[1] = bf16_pre(static_cast<float>(ps.scores[r] - ps.scores[0]) / 10000.0F);

        i32* rp_row = sc_ws.rel_attr[1 + r];
        std::memset(rp_row, 0, kEpsRelAttrW * sizeof(i32));
        rp_row[1] = r + 1;
        rp_row[3] = static_cast<i32>(riichi_pos[r]) + 1;
        rp_row[4] = static_cast<i32>(last_disc_pos[r]) + 1;
    }

    // Write TILE tokens (34 x 18 + relation_attr[5..38])
    const int rw_t = 27 + static_cast<int>(ps.round_wind);
    for (int c = 0; c < 34; ++c) {
        const int p = static_cast<int>(ps.phys_tile[c]);
        const int suit5 = suit_of_five(p);
        i32* tc = dst.tile_cat + static_cast<std::size_t>(c) * kEpsTileCatW;
        tc[0] = c + 1;
        tc[1] = static_cast<i32>(ps.hand[p]);
        tc[2] =
            (suit5 >= 0 && (((ps.hand_aka_mask >> static_cast<u32>(suit5)) & 1U) != 0U)) ? 1 : 0;
        tc[3] = (ps.last_ev_kind == 1U && ps.last_ev_seat == 0 && ps.last_ev_tile == p) ? 1 : 0;
        tc[4] = mahcu::clamp_int(static_cast<int>(ps.visible[p]), 0, 4);
        tc[5] = mahcu::clamp_int(static_cast<int>(ps.unseen[p]), 0, 4);
        tc[6] = mahcu::clamp_int(static_cast<int>(ps.dora_mult[p]), 0, 4);
        tc[7] =
            (suit5 >= 0 && (((ps.unseen_aka_mask >> static_cast<u32>(suit5)) & 1U) != 0U)) ? 1 : 0;
        tc[8] = (((ps.own_river_mask >> static_cast<u32>(p)) & 1ULL) != 0ULL) ? 1 : 0;
        tc[9] = static_cast<i32>(safety[1][p]);
        tc[10] = static_cast<i32>(safety[2][p]);
        tc[11] = static_cast<i32>(safety[3][p]);
        for (int r = 0; r < 4; ++r) {
            const int sw_t = 27 + ((r - static_cast<int>(ps.rel_dealer) + 4) & 3);
            tc[12 + r] = (p >= 31) ? 1 : (((p == sw_t) ? 1 : 0) + ((p == rw_t) ? 1 : 0));
        }
        tc[16] = static_cast<i32>(cur_wait[p]);
        tc[17] = static_cast<i32>(cur_ukeire[p]);

        i32* rt = sc_ws.rel_attr[5 + c];
        rt[0] = c + 1;
        rt[1] = 0;
        rt[2] = 0;
        rt[3] = 0;
        rt[4] = 0;
        rt[5] = 0;
        rt[6] = static_cast<i32>(safety[1][p]);
        rt[7] = static_cast<i32>(safety[2][p]);
        rt[8] = static_cast<i32>(safety[3][p]);
    }

    // Write EVENT tokens (E_stored x 12 + E_stored scalars + relation_attr[39..39+E_stored-1])
    for (int pos = 0; pos < E_stored; ++pos) {
        const PubEv& pe = sc_ws.pub[pos];
        const bool is_ind = (pe.kind == 6U);
        const bool is_disc = (pe.kind == 0U);
        const bool is_meld = (!is_ind && !is_disc);
        i32* ec = dst.event_cat + static_cast<std::size_t>(pos) * kEpsEventCatW;
        ec[0] = static_cast<i32>(pe.kind) + 1;
        ec[1] = is_ind ? 0 : (static_cast<i32>(pe.author) + 1);
        ec[2] = static_cast<i32>(ps.canon_tile[pe.tile]) + 1;
        ec[3] = (is_disc && ((pe.flags & 1U) != 0U)) ? 1 : 0;
        ec[4] = (is_disc && ((pe.flags & 2U) != 0U)) ? 1 : 0;
        ec[5] = (is_disc && ((pe.flags & 4U) != 0U)) ? 1 : 0;
        ec[6] = (is_disc && pe.called_by >= 0) ? (static_cast<i32>(pe.called_by) + 1) : 0;
        ec[7] = (is_meld && pe.called_tile >= 0)
            ? (static_cast<i32>(ps.canon_tile[pe.called_tile]) + 1)
            : 0;
        ec[8] = (is_meld && pe.source >= 0) ? (static_cast<i32>(pe.source) + 1) : 0;
        ec[9] = is_meld ? (static_cast<i32>(pe.aka_src) + 1) : 0;
        ec[10] = is_disc ? (mahcu::clamp_int(static_cast<int>(pe.disc_idx), 0, 87) + 1) : 0;
        ec[11] = (!is_ind && riichi_pos[pe.author] >= 0 && riichi_pos[pe.author] < pos) ? 1 : 0;

        dst.event_scalar[pos] = bf16_pre(static_cast<float>(E - 1 - pos) / 128.0F);

        i32* re = sc_ws.rel_attr[kEpsFixed + pos];
        re[0] = static_cast<i32>(ps.canon_tile[pe.tile]) + 1;
        re[1] = is_ind ? 0 : (static_cast<i32>(pe.author) + 1);
        re[2] = pos + 1;
        re[3] = is_ind ? 0 : (static_cast<i32>(riichi_pos[pe.author]) + 1);
        re[4] = is_ind ? 0 : (static_cast<i32>(last_disc_pos[pe.author]) + 1);
        re[5] = static_cast<i32>(pe.link_pos) + 1;
        re[6] = 0;
        re[7] = 0;
        re[8] = 0;
    }
    if (E_stored < dst.max_ev) {
        std::memset(
            dst.event_cat + static_cast<std::size_t>(E_stored) * kEpsEventCatW,
            0,
            static_cast<std::size_t>(dst.max_ev - E_stored) * kEpsEventCatW * sizeof(i32)
        );
        std::memset(
            dst.event_scalar + static_cast<std::size_t>(E_stored),
            0,
            static_cast<std::size_t>(dst.max_ev - E_stored) * sizeof(float)
        );
    }

    // Emit compact int16[S, 9] rel_attr directly (33.6x smaller, skips O(S^2) matrix build on CPU)
    // OR materialize full 7-nibble pairwise relation bias matrix [S, S, 2] for legacy callers.
    const int valid_seq = kEpsFixed + E_stored;
    if (dst.emit_rel_attr_only && dst.rel_attr != nullptr) {
        const int s_lim = std::min(valid_seq, dst.rel_stride);
        for (int q = 0; q < s_lim; ++q) {
            const i32* src_row = sc_ws.rel_attr[q];
            i16* dst_row = dst.rel_attr + static_cast<std::size_t>(q) * kEpsRelAttrW;
            for (int c = 0; c < kEpsRelAttrW; ++c) {
                dst_row[c] = static_cast<i16>(src_row[c]);
            }
        }
        if (s_lim < dst.rel_stride) {
            std::memset(
                dst.rel_attr + static_cast<std::size_t>(s_lim) * kEpsRelAttrW,
                0,
                static_cast<std::size_t>(dst.rel_stride - s_lim) * kEpsRelAttrW * sizeof(i16)
            );
        }
    } else if (dst.rel_codes != nullptr) {
        build_rel_codes_matrix(sc_ws.rel_attr, valid_seq, dst.rel_stride, dst.rel_codes);
    }
}
}  // namespace detail
}  // namespace hydra3::tpu_ext
