#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "epsilon_obs_parse_events_detail.cuh"

namespace hydra3::ext::epsilon_detail {

__device__ __forceinline__ void eps_parse_write_tokens(
    const EpsParseAndStateArgs& a,
    int b,
    ObsWorkSmem& sm,
    const EpsParseScratch& s
) noexcept {
    EpsParsedState& ps = sm.ps;
    const u32 f0 = s.f0;
    const u32 hm = s.hm;
    const u32 hp = s.hp;
    const u32 hs = s.hs;
    const u32 hz = s.hz;
    const int self = s.self;
    const int target = s.target;
    const int last_p = s.last_p;
    const int last_draw = s.last_draw;
    const bool robbing = s.robbing;
    const bool after_kan = s.after_kan;
    const int n_ind = s.n_ind;
    const int n_kans_total = s.n_kans_total;
    const int n_raw = s.n_raw;
    const int discarded_seat_mask = s.discarded_seat_mask;
    const int E = s.E;
    // Decision kind & last event fields
    const bool can_disc_turn = (target < 0);
    if (can_disc_turn) {
        if (last_draw >= 0) {
            ps.decision_kind = 0U;  // TURN
            ps.last_ev_kind = 1U;  // DRAW
            ps.last_ev_seat = 0;
            ps.last_ev_tile = static_cast<i8>(to_tile_type(last_draw));
            ps.last_ev_aka = (last_draw >= 34) ? 1U : 0U;
            ps.last_ev_rinshan = after_kan ? 1U : 0U;
            ps.last_kan_kind = 0U;
        } else {
            ps.decision_kind = 3U;  // POST_CALL_DAHAI
            ps.last_ev_kind = 0U;
            ps.last_ev_seat = -1;
            ps.last_ev_tile = -1;
            ps.last_ev_aka = 0U;
            ps.last_ev_rinshan = 0U;
            ps.last_kan_kind = 0U;
        }
    } else {
        ps.decision_kind = robbing ? 2U : 1U;  // CHANKAN vs RESPONSE
        ps.last_ev_kind = robbing ? 3U : 2U;  // KAN_ATTEMPT vs DISCARD
        ps.last_ev_seat = (last_p >= 0) ? static_cast<i8>((last_p - self + 4) & 3) : -1;
        ps.last_ev_tile = static_cast<i8>(to_tile_type(target));
        ps.last_ev_aka = (target >= 34) ? 1U : 0U;
        ps.last_ev_rinshan = 0U;
        if (robbing) {
            // Distinguish Kokushi Ankan Chankan (4U -> 1U=ANKAN) from Kakan Chankan
            // (5U -> 2U=KAKAN) using the actual recorded kan event kind.
            const u8 lk = (n_kans_total > 0) ? sm.kan_kind_list[n_kans_total - 1]
                                             : ((n_raw > 0) ? sm.raw[n_raw - 1].kind : 5U);
            ps.last_kan_kind = (lk == 4U) ? 1U : ((lk == 3U) ? 3U : 2U);
        } else {
            ps.last_kan_kind = 0U;
        }
    }

    // Current 13-tile hand waits / ukeire (when hand_size + 3*melds == 13)
    int h_sum = 0;
    for (int f = 0; f < 34; ++f)
        h_sum += static_cast<int>(ps.hand[f]);
    const bool is_13 = (h_sum + static_cast<int>(ps.meld_cnt) * 3 == 13);
    int cur_sh_13 = 9;
    for (int f = 0; f < 34; ++f)
        sm.fixed_self[f] = 0U;
    for (int mi = 0; mi < static_cast<int>(ps.meld_cnt); ++mi) {
        const int f = static_cast<int>(ps.meld_base[mi]);
        if (ps.meld_kind[mi] == 0U) {
            ++sm.fixed_self[f];
            ++sm.fixed_self[f + 1];
            ++sm.fixed_self[f + 2];
        } else {
            sm.fixed_self[f] =
                static_cast<u8>(sm.fixed_self[f] + ((ps.meld_kind[mi] == 1U) ? 3U : 4U));
        }
    }
    bool fur_disc = false;
    if (is_13) {
        cur_sh_13 = mortal_detail::mortal_shanten_swar(
            a.tables,
            hm,
            hp,
            hs,
            hz,
            4 - static_cast<int>(ps.meld_cnt)
        );
        for (int f = 0; f < 34; ++f) {
            if (static_cast<int>(ps.hand[f]) + static_cast<int>(sm.fixed_self[f]) >= 4)
                continue;
            u32 tm = hm, tp = hp, ts = hs, tz = hz;
            mortal_detail::mortal_swar_add(tm, tp, ts, tz, f, 1);
            const int nsh = mortal_detail::mortal_shanten_swar(
                a.tables,
                tm,
                tp,
                ts,
                tz,
                4 - static_cast<int>(ps.meld_cnt)
            );
            if (nsh < cur_sh_13) {
                sm.cur_ukeire[f] = 1U;
                if (cur_sh_13 == 0 && nsh == -1) {
                    sm.cur_wait[f] = 1U;
                    if (((ps.own_river_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                        fur_disc = true;
                    }
                }
            }
        }
    }

    // Write ROUND token (21 cats + 1 scalar + relation[0])
    i32* rc = a.buf.round_cat + static_cast<std::size_t>(b) * kRoundCatW;
    const int w_dl = static_cast<int>(ps.remaining_wall) - ((ps.decision_kind == 2U) ? 1 : 0);
    const int ahead = (ps.decision_kind == 1U || ps.decision_kind == 2U)
        ? ((4 - static_cast<int>(ps.last_ev_seat)) & 3)
        : 4;
    const int draws_left = (w_dl < ahead) ? 0 : ((w_dl - ahead) / 4 + 1);
    const bool west_poss =
        (ps.kyoku >= 7U && ps.kyoku < 11U && ps.scores[0] < 30000 && ps.scores[1] < 30000 &&
         ps.scores[2] < 30000 && ps.scores[3] < 30000);
    rc[0] = static_cast<i32>(ps.decision_kind) + 1;
    rc[1] = static_cast<i32>(ps.round_wind) + 1;
    rc[2] = static_cast<i32>(ps.kyoku) + 1;
    rc[3] = static_cast<i32>(ps.honba);
    rc[4] = static_cast<i32>(ps.kyotaku);
    rc[5] = clamp_int(draws_left, 0, 18);
    rc[6] = clamp_int(n_kans_total, 0, 4);
    rc[7] = (ps.remaining_wall == 0U) ? 1 : 0;
    rc[8] = (discarded_seat_mask != 0xF) ? 1 : 0;
    rc[9] = static_cast<i32>(ps.call_made);
    rc[10] = west_poss ? 1 : 0;
    rc[11] = fur_disc ? 1 : 0;
    rc[12] = (ps.temp_furiten != 0U && ps.self_riichi == 0U) ? 1 : 0;
    rc[13] = (ps.temp_furiten != 0U && ps.self_riichi != 0U) ? 1 : 0;
    rc[14] = static_cast<i32>(ps.last_ev_kind);
    rc[15] = (ps.last_ev_seat >= 0) ? (static_cast<i32>(ps.last_ev_seat) + 1) : 0;
    rc[16] = (ps.last_ev_tile >= 0) ? (static_cast<i32>(ps.canon_tile[ps.last_ev_tile]) + 1) : 0;
    rc[17] = static_cast<i32>(ps.last_ev_aka);
    rc[18] = static_cast<i32>(ps.last_ev_rinshan);
    rc[19] = static_cast<i32>(ps.last_kan_kind);
    rc[20] = (n_ind - 1 < n_kans_total) ? 1 : 0;  // DEFERRED_DORA
    a.buf.round_scalar[b] = bf16_pre(static_cast<float>(ps.remaining_wall) / 70.0F);

    i32* rel_b = a.buf.relation_attr + static_cast<std::size_t>(b) * kMaxSeq * 9U;
    for (int i = 0; i < 9; ++i)
        rel_b[i] = 0;
    rel_b[2] = E + 1;

    // Write SEAT tokens (4 x 21 cats + 4 x 2 scalars + relation[1..4])
    for (int r = 0; r < 4; ++r) {
        i32* sc = a.buf.seat_cat +
            (static_cast<std::size_t>(b) * 4U + static_cast<std::size_t>(r)) * kSeatCatW;
        int rk = 0;
        for (int q = 0; q < 4; ++q) {
            if (q != r && eps_above(ps.scores[q], ps.abs_seat[q], ps.scores[r], ps.abs_seat[r])) {
                ++rk;
            }
        }
        int open_suit = 0;
        if (sm.meld_cnt_p[r] > 0U) {
            const int smask = static_cast<int>(sm.open_suit_mask[r]);
            if (smask == 0)
                open_suit = 4;  // HONORS
            else if (__popc(static_cast<u32>(smask)) == 1) {
                const int s_phys = __ffs(smask) - 1;
                open_suit = static_cast<int>(ps.canon_suit[s_phys]) + 1;
            }
        }
        sc[0] = r + 1;
        sc[1] = ((r - static_cast<int>(ps.rel_dealer) + 4) & 3) + 1;
        sc[2] = rk + 1;
        sc[3] = static_cast<i32>(sm.riichi_lvl[r]) + 1;
        sc[4] = (((f0 >> static_cast<u32>(12 + ((self + r) & 3))) & 1U) != 0U) ? 1 : 0;
        sc[5] = static_cast<i32>(sm.menzen_p[r]);
        sc[6] = (sm.disc_cnt[r] == 0U) ? 1 : 0;
        sc[7] = clamp_int(static_cast<int>(sm.meld_cnt_p[r]), 0, 4);
        sc[8] = clamp_int(static_cast<int>(sm.kan_cnt_p[r]), 0, 4);
        sc[9] = clamp_int(static_cast<int>(sm.disc_cnt[r]), 0, 86);
        sc[10] = clamp_int(static_cast<int>(sm.open_yakuhai[r]), 0, 5);
        sc[11] = open_suit;
        sc[12] = (sm.meld_cnt_p[r] > 0U && sm.open_has_term[r] == 0U) ? 1 : 0;
        sc[13] = (sm.meld_cnt_p[r] > 0U && sm.open_has_chi[r] == 0U) ? 1 : 0;
        sc[14] = clamp_int(static_cast<int>(sm.open_dora[r]), 0, 23);
        sc[15] = static_cast<i32>(sm.nagashi_ok[r]);
        if (r == 0) {
            for (int k = 16; k < 21; ++k)
                sc[k] = 0;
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
        float* ss = a.buf.seat_scalar +
            (static_cast<std::size_t>(b) * 4U + static_cast<std::size_t>(r)) * 2U;
        ss[0] = bf16_pre(static_cast<float>(ps.scores[r]) / 100000.0F);
        ss[1] = bf16_pre(static_cast<float>(ps.scores[r] - ps.scores[0]) / 10000.0F);

        i32* rp_row = rel_b + static_cast<std::size_t>(1 + r) * 9U;
        for (int i = 0; i < 9; ++i)
            rp_row[i] = 0;
        rp_row[1] = r + 1;
        rp_row[3] = static_cast<i32>(sm.riichi_pos[r]) + 1;
        rp_row[4] = static_cast<i32>(sm.last_disc_pos[r]) + 1;
    }
    a.parsed_out[b] = ps;
}

__device__ __forceinline__ void eps_parse_write_tile_event_tokens(
    const EpsParseAndStateArgs& a,
    int b,
    int tid,
    const ObsWorkSmem& sm
) noexcept {
    // Parallel write of TILE tokens (34 threads -> indices 5..38) and EVENT tokens (64 threads)
    const EpsParsedState& ps = sm.ps;
    const int E = a.buf.event_count[b];
    i32* rel_b = a.buf.relation_attr + static_cast<std::size_t>(b) * kMaxSeq * 9U;

    if (tid < 34) {
        const int c = tid;
        const int p = static_cast<int>(ps.phys_tile[c]);
        const int suit5 = (p == 4) ? 0 : ((p == 13) ? 1 : ((p == 22) ? 2 : -1));
        i32* tc = a.buf.tile_cat +
            (static_cast<std::size_t>(b) * 34U + static_cast<std::size_t>(c)) * kTileCatW;
        tc[0] = c + 1;
        tc[1] = static_cast<i32>(ps.hand[p]);
        tc[2] =
            (suit5 >= 0 && (((ps.hand_aka_mask >> static_cast<u32>(suit5)) & 1U) != 0U)) ? 1 : 0;
        tc[3] = (ps.last_ev_kind == 1U && ps.last_ev_seat == 0 && ps.last_ev_tile == p) ? 1 : 0;
        tc[4] = clamp_int(static_cast<int>(ps.visible[p]), 0, 4);
        tc[5] = clamp_int(static_cast<int>(ps.unseen[p]), 0, 4);
        tc[6] = clamp_int(static_cast<int>(ps.dora_mult[p]), 0, 4);
        tc[7] =
            (suit5 >= 0 && (((ps.unseen_aka_mask >> static_cast<u32>(suit5)) & 1U) != 0U)) ? 1 : 0;
        tc[8] = (((ps.own_river_mask >> static_cast<u32>(p)) & 1ULL) != 0ULL) ? 1 : 0;
        tc[9] = static_cast<i32>(sm.safety[1][p]);
        tc[10] = static_cast<i32>(sm.safety[2][p]);
        tc[11] = static_cast<i32>(sm.safety[3][p]);
        const int rw_t = 27 + static_cast<int>(ps.round_wind);
        for (int r = 0; r < 4; ++r) {
            const int sw_t = 27 + ((r - static_cast<int>(ps.rel_dealer) + 4) & 3);
            tc[12 + r] = (p >= 31) ? 1 : (((p == sw_t) ? 1 : 0) + ((p == rw_t) ? 1 : 0));
        }
        tc[16] = static_cast<i32>(sm.cur_wait[p]);
        tc[17] = static_cast<i32>(sm.cur_ukeire[p]);

        i32* rt = rel_b + static_cast<std::size_t>(5 + c) * 9U;
        rt[0] = c + 1;
        rt[1] = 0;
        rt[2] = 0;
        rt[3] = 0;
        rt[4] = 0;
        rt[5] = 0;
        rt[6] = static_cast<i32>(sm.safety[1][p]);
        rt[7] = static_cast<i32>(sm.safety[2][p]);
        rt[8] = static_cast<i32>(sm.safety[3][p]);
    }

    for (int pos = tid; pos < E; pos += 64) {
        const PubEv& pe = sm.pub[pos];
        const bool is_ind = (pe.kind == 6U);
        const bool is_disc = (pe.kind == 0U);
        const bool is_meld = (!is_ind && !is_disc);
        i32* ec = a.buf.event_cat +
            (static_cast<std::size_t>(b) * kMaxEv + static_cast<std::size_t>(pos)) * kEventCatW;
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
        ec[10] = is_disc ? (static_cast<i32>(pe.disc_idx) + 1) : 0;
        ec[11] =
            (!is_ind && sm.riichi_pos[pe.author] >= 0 && sm.riichi_pos[pe.author] < pos) ? 1 : 0;

        a.buf.event_scalar[static_cast<std::size_t>(b) * kMaxEv + static_cast<std::size_t>(pos)] =
            bf16_pre(static_cast<float>(E - 1 - pos) / 128.0F);

        i32* re = rel_b + static_cast<std::size_t>(kFixed + pos) * 9U;
        re[0] = static_cast<i32>(ps.canon_tile[pe.tile]) + 1;
        re[1] = is_ind ? 0 : (static_cast<i32>(pe.author) + 1);
        re[2] = pos + 1;
        re[3] = is_ind ? 0 : (static_cast<i32>(sm.riichi_pos[pe.author]) + 1);
        re[4] = is_ind ? 0 : (static_cast<i32>(sm.last_disc_pos[pe.author]) + 1);
        re[5] = static_cast<i32>(pe.link_pos) + 1;
        re[6] = 0;
        re[7] = 0;
        re[8] = 0;
    }
}

}  // namespace hydra3::ext::epsilon_detail
