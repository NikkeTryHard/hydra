#pragma once

namespace hydra3::tpu_ext {
namespace detail {
struct EpsHistoryOut {
    int E = 0;
    int E_stored = 0;
    int n_raw = 0;
    int n_kans_total = 0;
    int discarded_seat_mask = 0;
    u8 kan_kind_list[4] = {};
    i16 riichi_pos[4] = {-1, -1, -1, -1};
    i16 last_disc_pos[4] = {-1, -1, -1, -1};
    u8 disc_cnt[4] = {};
    u8 meld_cnt_p[4] = {};
    u8 kan_cnt_p[4] = {};
    u8 open_yakuhai[4] = {};
    u8 open_suit_mask[4] = {};
    u8 open_has_term[4] = {};
    u8 open_has_chi[4] = {};
    u8 open_dora[4] = {};
    u8 nagashi_ok[4] = {1U, 1U, 1U, 1U};
    u8 menzen_p[4] = {1U, 1U, 1U, 1U};
    u8 safety[4][34] = {};
};

// Replay state.round.action_history -> sc_ws.raw[0..n_raw-1]
inline void eps_parse_history(
    const mahcu::State& st,
    EpsParsedState& ps,
    ThreadScratch& sc_ws,
    const RowWritePointers& dst,
    EncodeStats& stats,
    u8* riichi_lvl,
    const u8* ind_t37,
    u8 ind_aka_mask,
    int self,
    int round_step,
    int n_ind,
    EpsHistoryOut& out
) noexcept {
    int& E = out.E;
    int& n_raw = out.n_raw;
    int& n_kans_total = out.n_kans_total;
    int& discarded_seat_mask = out.discarded_seat_mask;
    auto& kan_kind_list = out.kan_kind_list;
    auto& riichi_pos = out.riichi_pos;
    auto& last_disc_pos = out.last_disc_pos;
    auto& disc_cnt = out.disc_cnt;
    auto& meld_cnt_p = out.meld_cnt_p;
    auto& kan_cnt_p = out.kan_cnt_p;
    auto& open_yakuhai = out.open_yakuhai;
    auto& open_suit_mask = out.open_suit_mask;
    auto& open_has_term = out.open_has_term;
    auto& open_has_chi = out.open_has_chi;
    auto& open_dora = out.open_dora;
    auto& nagashi_ok = out.nagashi_ok;
    auto& menzen_p = out.menzen_p;
    auto& safety = out.safety;
    i16 riichi_raw[4] = {-1, -1, -1, -1};
    u8 pon_raw_idx[4][34];
    u8 pon_meld_slot[4][34];
    u8 pon_called_tile[4][34];
    i8 pon_src[4][34];
    u8 pon_aka_src[4][34];
    std::memset(pon_raw_idx, 0xFF, sizeof(pon_raw_idx));
    std::memset(pon_meld_slot, 0xFF, sizeof(pon_meld_slot));
    std::memset(pon_called_tile, 0xFF, sizeof(pon_called_tile));
    std::memset(pon_src, -1, sizeof(pon_src));
    std::memset(pon_aka_src, 0, sizeof(pon_aka_src));
    int kan_raw[4] = {-1, -1, -1, -1};
    u8 rii_pend[4] = {};
    int last_disc_raw = -1;
    int last_disc_t37 = -1;
    int last_disc_rel = -1;
    u8 vis_aka_mask = ind_aka_mask;

    const int steps = std::min(round_step, mahcu::kActionHistoryLength);
    for (int stp = 0; stp < steps && n_raw < 106; ++stp) {
        const int raw_p = static_cast<int>(st.round.action_history[0][stp]);
        if (raw_p < 0) {
            continue;
        }
        const int p = raw_p & 3;
        const int act = static_cast<int>(st.round.action_history[1][stp]) & 0x7F;
        const int tg = static_cast<int>(st.round.action_history[2][stp]);
        const int rel = (p - self + 4) & 3;

        if (act == mahcu::kActionRiichi) {
            rii_pend[p] = 1U;
        } else if (act >= 0 && act < mahcu::kTileTypesWithRed) {
            const int f = mahcu::to_tile_type(act);
            const bool aka = (act >= 34);
            const bool tsumo_g = (tg == 1);
            const bool rii_d = (rii_pend[p] != 0U);
            rii_pend[p] = 0U;

            RawEv re{};
            re.kind = 0U;
            re.author = static_cast<u8>(rel);
            re.tile = static_cast<u8>(f);
            re.flags = static_cast<u8>((aka ? 1U : 0U) | (tsumo_g ? 2U : 0U) | (rii_d ? 4U : 0U));
            re.called_by = -1;
            re.called_tile = -1;
            re.source = -1;
            re.aka_src = 0U;
            re.disc_idx = disc_cnt[rel]++;
            re.link_raw = -1;
            if (rii_d) {
                riichi_raw[rel] = static_cast<i16>(n_raw);
                if (riichi_lvl[rel] == 1U && re.disc_idx == 0U && ps.call_made == 0U) {
                    riichi_lvl[rel] = 2U;
                }
            }
            if (!eps_is_term_or_hon(f)) {
                nagashi_ok[rel] = 0U;
            }
            discarded_seat_mask |= (1 << rel);
            if (rel == 0) {
                ps.own_river_mask |= (1ULL << static_cast<u32>(f));
            }
            ++ps.visible[f];
            if (aka) {
                vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(act - 34));
            }
            last_disc_raw = n_raw;
            last_disc_t37 = act;
            last_disc_rel = rel;
            sc_ws.raw[n_raw++] = re;
        } else if (
            act == mahcu::kActionPon || act == mahcu::kActionPonRed ||
            act == mahcu::kActionOpenKan || mahcu::is_chi_action(act)
        ) {
            ps.call_made = 1U;
            const int tgt_f = (last_disc_t37 >= 0) ? mahcu::to_tile_type(last_disc_t37) : 0;
            const bool tgt_aka = (last_disc_t37 >= 34);
            if (last_disc_raw >= 0) {
                sc_ws.raw[last_disc_raw].called_by = static_cast<i8>(rel);
                nagashi_ok[sc_ws.raw[last_disc_raw].author] = 0U;
            }
            RawEv re{};
            re.author = static_cast<u8>(rel);
            re.called_by = -1;
            re.called_tile = static_cast<i8>(tgt_f);
            re.source = static_cast<i8>(last_disc_rel);
            re.link_raw = static_cast<i16>(last_disc_raw);
            menzen_p[rel] = 0U;

            if (mahcu::is_chi_action(act)) {
                const int ci = mahcu::chi_index(act);
                const int lo = tgt_f - ci;
                const bool red = mahcu::is_red_chi_action(act);
                re.kind = 1U;
                re.tile = static_cast<u8>(lo);
                re.aka_src = tgt_aka ? 1U : (red ? 2U : 0U);
                for (int k = 0; k < 3; ++k) {
                    if (lo + k != tgt_f) {
                        ++ps.visible[lo + k];
                    }
                }
                if (red && lo < 27) {
                    vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(lo / 9));
                }
                open_has_chi[rel] = 1U;
                open_suit_mask[rel] |= static_cast<u8>(1U << static_cast<u32>(lo / 9));
                if (lo % 9 == 0 || (lo + 2) % 9 == 8) {
                    open_has_term[rel] = 1U;
                }
                if (rel == 0 && ps.meld_cnt < 4U) {
                    const int mi = ps.meld_cnt++;
                    ps.meld_kind[mi] = 0U;
                    ps.meld_base[mi] = static_cast<u8>(lo);
                    ps.meld_called[mi] = static_cast<u8>(tgt_f);
                    ps.meld_src[mi] = static_cast<i8>(last_disc_rel);
                    ps.meld_aka_src[mi] = re.aka_src;
                }
                ++meld_cnt_p[rel];
            } else if (act == mahcu::kActionPon || act == mahcu::kActionPonRed) {
                const bool red = (act == mahcu::kActionPonRed);
                re.kind = 2U;
                re.tile = static_cast<u8>(tgt_f);
                re.aka_src = tgt_aka ? 1U : (red ? 2U : 0U);
                ps.visible[tgt_f] = static_cast<u8>(ps.visible[tgt_f] + 2U);
                if (red && mahcu::is_five_type(tgt_f)) {
                    vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                }
                if (tgt_f < 27) {
                    open_suit_mask[rel] |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                }
                if (eps_is_term_or_hon(tgt_f)) {
                    open_has_term[rel] = 1U;
                }
                pon_raw_idx[rel][tgt_f] = static_cast<u8>(n_raw);
                pon_called_tile[rel][tgt_f] = static_cast<u8>(tgt_f);
                pon_src[rel][tgt_f] = static_cast<i8>(last_disc_rel);
                pon_aka_src[rel][tgt_f] = re.aka_src;
                if (rel == 0 && ps.meld_cnt < 4U) {
                    const int mi = ps.meld_cnt++;
                    pon_meld_slot[rel][tgt_f] = static_cast<u8>(mi);
                    ps.meld_kind[mi] = 1U;
                    ps.meld_base[mi] = static_cast<u8>(tgt_f);
                    ps.meld_called[mi] = static_cast<u8>(tgt_f);
                    ps.meld_src[mi] = static_cast<i8>(last_disc_rel);
                    ps.meld_aka_src[mi] = re.aka_src;
                }
                ++meld_cnt_p[rel];
            } else {
                re.kind = 3U;  // DAIMINKAN
                re.tile = static_cast<u8>(tgt_f);
                re.aka_src = tgt_aka ? 1U : (mahcu::is_five_type(tgt_f) ? 2U : 0U);
                ps.visible[tgt_f] = static_cast<u8>(ps.visible[tgt_f] + 3U);
                if (mahcu::is_five_type(tgt_f)) {
                    vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                }
                if (tgt_f < 27) {
                    open_suit_mask[rel] |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                }
                if (eps_is_term_or_hon(tgt_f)) {
                    open_has_term[rel] = 1U;
                }
                if (rel == 0 && ps.meld_cnt < 4U) {
                    const int mi = ps.meld_cnt++;
                    ps.meld_kind[mi] = 2U;
                    ps.meld_base[mi] = static_cast<u8>(tgt_f);
                    ps.meld_called[mi] = static_cast<u8>(tgt_f);
                    ps.meld_src[mi] = static_cast<i8>(last_disc_rel);
                    ps.meld_aka_src[mi] = re.aka_src;
                }
                ++meld_cnt_p[rel];
                ++kan_cnt_p[rel];
                if (n_kans_total < 4) {
                    kan_raw[n_kans_total] = n_raw;
                    kan_kind_list[n_kans_total++] = 3U;
                }
            }
            sc_ws.raw[n_raw++] = re;
        } else if (mahcu::is_self_kan_action(act)) {
            ps.call_made = 1U;
            const int kf = act - mahcu::kTileTypesWithRed;
            const bool is_kk = (pon_raw_idx[rel][kf] != 0xFFU);
            RawEv re{};
            re.author = static_cast<u8>(rel);
            re.tile = static_cast<u8>(kf);
            re.called_by = -1;
            if (is_kk) {
                re.kind = 5U;  // KAKAN
                re.called_tile = static_cast<i8>(pon_called_tile[rel][kf]);
                re.source = pon_src[rel][kf];
                const u8 orig_as = pon_aka_src[rel][kf];
                re.aka_src = (mahcu::is_five_type(kf) && orig_as == 0U) ? 3U : orig_as;
                re.link_raw = static_cast<i16>(pon_raw_idx[rel][kf]);
                ++ps.visible[kf];
                if (mahcu::is_five_type(kf)) {
                    vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(kf / 9));
                }
                if (rel == 0 && pon_meld_slot[rel][kf] < 4U) {
                    const int mi = pon_meld_slot[rel][kf];
                    ps.meld_kind[mi] = 4U;
                    ps.meld_aka_src[mi] = re.aka_src;
                }
            } else {
                re.kind = 4U;  // ANKAN
                re.called_tile = -1;
                re.source = -1;
                re.aka_src = mahcu::is_five_type(kf) ? 2U : 0U;
                re.link_raw = -1;
                ps.visible[kf] = static_cast<u8>(ps.visible[kf] + 4U);
                if (mahcu::is_five_type(kf)) {
                    vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(kf / 9));
                }
                if (kf < 27) {
                    open_suit_mask[rel] |= static_cast<u8>(1U << static_cast<u32>(kf / 9));
                }
                if (eps_is_term_or_hon(kf)) {
                    open_has_term[rel] = 1U;
                }
                if (rel == 0 && ps.meld_cnt < 4U) {
                    const int mi = ps.meld_cnt++;
                    ps.meld_kind[mi] = 3U;
                    ps.meld_base[mi] = static_cast<u8>(kf);
                    ps.meld_called[mi] = static_cast<u8>(kf);
                    ps.meld_src[mi] = -1;
                    ps.meld_aka_src[mi] = re.aka_src;
                }
                ++meld_cnt_p[rel];
            }
            ++kan_cnt_p[rel];
            if (n_kans_total < 4) {
                kan_raw[n_kans_total] = n_raw;
                kan_kind_list[n_kans_total++] = re.kind;
            }
            sc_ws.raw[n_raw++] = re;
        }
    }

    // Open yakuhai & open dora per seat using final dora_mult
    for (int i = 0; i < n_raw; ++i) {
        const RawEv& re = sc_ws.raw[i];
        if (re.kind == 0U) {
            continue;
        }
        const int r = static_cast<int>(re.author);
        const int f = static_cast<int>(re.tile);
        const int sw_t = 27 + ((r - static_cast<int>(ps.rel_dealer) + 4) & 3);
        const int rw_t = 27 + static_cast<int>(ps.round_wind);
        if (re.kind == 1U) {
            open_dora[r] = static_cast<u8>(
                open_dora[r] + ps.dora_mult[f] + ps.dora_mult[f + 1] + ps.dora_mult[f + 2] +
                ((re.aka_src > 0U) ? 1U : 0U)
            );
        } else if (re.kind == 2U) {
            open_dora[r] = static_cast<u8>(
                open_dora[r] + 3U * ps.dora_mult[f] + ((re.aka_src > 0U) ? 1U : 0U)
            );
            const int yh = (f >= 31) ? 1 : (((f == sw_t) ? 1 : 0) + ((f == rw_t) ? 1 : 0));
            open_yakuhai[r] = static_cast<u8>(open_yakuhai[r] + static_cast<u8>(yh));
        } else if (re.kind == 3U || re.kind == 4U) {
            open_dora[r] = static_cast<u8>(
                open_dora[r] + 4U * ps.dora_mult[f] + ((re.aka_src > 0U) ? 1U : 0U)
            );
            const int yh = (f >= 31) ? 1 : (((f == sw_t) ? 1 : 0) + ((f == rw_t) ? 1 : 0));
            open_yakuhai[r] = static_cast<u8>(open_yakuhai[r] + static_cast<u8>(yh));
        } else if (re.kind == 5U) {
            open_dora[r] =
                static_cast<u8>(open_dora[r] + ps.dora_mult[f] + ((re.aka_src == 3U) ? 1U : 0U));
        }
    }

    for (int f = 0; f < 34; ++f) {
        const int u = 4 - static_cast<int>(ps.visible[f]) - static_cast<int>(ps.hand[f]);
        ps.unseen[f] = static_cast<u8>((u > 0) ? u : 0);
    }
    ps.unseen_aka_mask = static_cast<u8>((~(vis_aka_mask | ps.hand_aka_mask)) & 7U);
    ps.self_discards = disc_cnt[0];

    // TileSafety scan across raw DISCARD events
    u64 riv[4] = {};
    u64 aft_r[4] = {};
    u64 cyc[4] = {};
    for (int e = 0; e < n_raw; ++e) {
        if (sc_ws.raw[e].kind != 0U) {
            continue;
        }
        const int au = static_cast<int>(sc_ws.raw[e].author);
        const u64 bit = 1ULL << static_cast<u32>(sc_ws.raw[e].tile);
        for (int s = 0; s < 4; ++s) {
            if (s == au) {
                continue;
            }
            cyc[s] |= bit;
            if (riichi_raw[s] >= 0 && riichi_raw[s] < e) {
                aft_r[s] |= bit;
            }
        }
        riv[au] |= bit;
        cyc[au] = 0ULL;
    }
    for (int r = 1; r <= 3; ++r) {
        for (int f = 0; f < 34; ++f) {
            const u64 bit = 1ULL << static_cast<u32>(f);
            safety[r][f] = ((riv[r] & bit) != 0ULL)
                ? 1U
                : (((aft_r[r] & bit) != 0ULL) ? 2U : (((cyc[r] & bit) != 0ULL) ? 3U : 0U));
        }
    }

    // Suit canonicalization (exact 5 tie-breaking keys)
    u64 hand_k[3] = {};
    u64 ind_k[3] = {};
    int meld_f[3] = {9999, 9999, 9999};
    int ev_f[3] = {9999, 9999, 9999};
    int order[3] = {0, 1, 2};
    for (int s = 0; s < 3; ++s) {
        int sum = 0;
        u64 bits = 0ULL;
        for (int r = 0; r < 9; ++r) {
            const int c = static_cast<int>(ps.hand[s * 9 + r]);
            sum += c;
            bits |= (static_cast<u64>(c & 7) << static_cast<u32>(1 + 3 * (8 - r)));
        }
        hand_k[s] = (static_cast<u64>(sum) << 28U) | bits |
            (((ps.hand_aka_mask >> static_cast<u32>(s)) & 1U) != 0U ? 1ULL : 0ULL);
        u64 ik = 0ULL;
        for (int i = 0; i < n_ind; ++i) {
            const int t = static_cast<int>(ind_t37[i]);
            if (t < 37) {
                const int f = mahcu::to_tile_type(t);
                if (f < 27 && f / 9 == s) {
                    ik |= (static_cast<u64>(16 | (f % 9)) << static_cast<u32>(5 * (4 - i) + 1));
                }
                if (t == 34 + s) {
                    ik |= 1ULL;
                }
            }
        }
        ind_k[s] = ik;
    }
    for (int e = 0; e < n_raw; ++e) {
        const int f = static_cast<int>(sc_ws.raw[e].tile);
        if (f < 27) {
            const int s = f / 9;
            if (e < ev_f[s]) {
                ev_f[s] = e;
            }
            if (sc_ws.raw[e].kind != 0U && e < meld_f[s]) {
                meld_f[s] = e;
            }
        }
    }
    auto suit_less = [&](int a_s, int b_s) noexcept -> bool {
        if (hand_k[a_s] != hand_k[b_s]) {
            return hand_k[a_s] > hand_k[b_s];
        }
        if (meld_f[a_s] != meld_f[b_s]) {
            return meld_f[a_s] < meld_f[b_s];
        }
        if (ind_k[a_s] != ind_k[b_s]) {
            return ind_k[a_s] > ind_k[b_s];
        }
        if (ev_f[a_s] != ev_f[b_s]) {
            return ev_f[a_s] < ev_f[b_s];
        }
        return a_s < b_s;
    };
    if (suit_less(order[1], order[0])) {
        std::swap(order[0], order[1]);
    }
    if (suit_less(order[2], order[1])) {
        std::swap(order[1], order[2]);
    }
    if (suit_less(order[1], order[0])) {
        std::swap(order[0], order[1]);
    }
    for (int k = 0; k < 3; ++k) {
        ps.canon_suit[order[k]] = static_cast<u8>(k);
    }
    for (int p = 0; p < 34; ++p) {
        const int c = (p < 27) ? (static_cast<int>(ps.canon_suit[p / 9]) * 9 + (p % 9)) : p;
        ps.canon_tile[p] = static_cast<u8>(c);
        ps.phys_tile[c] = static_cast<u8>(p);
    }

    // Interleave kan-dora events -> sc_ws.pub[0..E-1]
    int ind_after[4] = {-1, -1, -1, -1};
    const int n_kd = (n_ind > 1) ? (n_ind - 1) : 0;
    for (int k = 0; k < n_kd && k < n_kans_total; ++k) {
        const int ke = kan_raw[k];
        if (kan_kind_list[k] == 4U) {
            ind_after[k] = ke;
        } else {
            const u8 au = sc_ws.raw[ke].author;
            int found = n_raw - 1;
            for (int j = ke + 1; j < n_raw; ++j) {
                if (sc_ws.raw[j].author == au) {
                    found = j;
                    break;
                }
            }
            ind_after[k] = found;
        }
    }
    for (int e = 0; e < n_raw && E < kEpsMaxEvents; ++e) {
        sc_ws.raw_to_pos[e] = static_cast<i16>(E);
        PubEv pe{};
        pe.kind = sc_ws.raw[e].kind;
        pe.author = sc_ws.raw[e].author;
        pe.tile = sc_ws.raw[e].tile;
        pe.flags = sc_ws.raw[e].flags;
        pe.called_by = sc_ws.raw[e].called_by;
        pe.called_tile = sc_ws.raw[e].called_tile;
        pe.source = sc_ws.raw[e].source;
        pe.aka_src = sc_ws.raw[e].aka_src;
        pe.disc_idx = sc_ws.raw[e].disc_idx;
        pe.link_pos = (sc_ws.raw[e].link_raw >= 0) ? sc_ws.raw_to_pos[sc_ws.raw[e].link_raw] : -1;
        if (pe.kind == 0U) {
            last_disc_pos[pe.author] = static_cast<i16>(E);
            if ((pe.flags & 4U) != 0U) {
                riichi_pos[pe.author] = static_cast<i16>(E);
            }
        }
        sc_ws.pub[E++] = pe;
        for (int k = 0; k < n_kd; ++k) {
            if (ind_after[k] == e && E < kEpsMaxEvents) {
                PubEv de{};
                de.kind = 6U;  // DORA_INDICATOR
                de.tile = (ind_t37[k + 1] < 37U)
                    ? static_cast<u8>(mahcu::to_tile_type(static_cast<int>(ind_t37[k + 1])))
                    : 0U;
                de.called_by = -1;
                de.called_tile = -1;
                de.source = -1;
                de.link_pos = (kan_raw[k] >= 0) ? sc_ws.raw_to_pos[kan_raw[k]] : -1;
                sc_ws.pub[E++] = de;
            }
        }
    }

    if (E > dst.max_ev) {
        stats.overflow = true;
    }
    out.E_stored = std::min(E, dst.max_ev);
    stats.n_events = out.E_stored;
}
}  // namespace detail
}  // namespace hydra3::tpu_ext
