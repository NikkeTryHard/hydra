#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "epsilon_obs_common.cuh"
#include "ext/epsilon_prism_common.cuh"
#include "mahcu/common.hpp"

namespace hydra3::ext::epsilon_detail {

struct EpsParseScratch {
    int n_ind;
    int n_kans_total;
    int n_raw;
    int discarded_seat_mask;
    int E;
    u32 f0;
    u32 hm;
    u32 hp;
    u32 hs;
    u32 hz;
    int self;
    int target;
    int last_p;
    int last_draw;
    bool robbing;
    bool after_kan;
};

__device__ __forceinline__ void eps_parse_events_into_smem(
    const EpsParseAndStateArgs& a,
    int b,
    int g,
    ObsWorkSmem& sm,
    EpsParseScratch& s
) noexcept {
    const fast::ColdMeta& cm = a.batch.cold[g];
    const u32 f0 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags0)];
    const u32 f1 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
    const u32 rp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
    const int self = static_cast<int>((f1 >> 8U) & 3U);
    const int dealer = static_cast<int>((f1 >> 10U) & 3U);
    const int last_p = static_cast<int>((f1 >> 12U) & 7U) - 1;
    const int last_draw = static_cast<int>((f1 >> 15U) & 63U) - 1;
    const int target = static_cast<int>((f1 >> 21U) & 63U) - 1;
    const int next_ix = static_cast<int>(static_cast<i8>(rp & 0xFFU));
    const int last_ix = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
    const int round_step = static_cast<int>((rp >> 16U) & 0xFFU);
    const int n_kan_doras = static_cast<int>((rp >> 24U) & 7U);
    const int n_ind =
        (1 + n_kan_doras <= kMaxDoraIndicators) ? (1 + n_kan_doras) : kMaxDoraIndicators;
    // kFlags1 bit 28 = kan_declared; kRoundPack bit 31 = can_robbing_kan.
    const bool robbing = ((((f1 >> 28U) | (rp >> 31U)) & 1U) != 0U) && (target >= 0);
    const bool after_kan = ((f1 >> 29U) & 1U) != 0U;

    EpsParsedState& ps = sm.ps;
    ps = EpsParsedState{};
    ps.self_seat = static_cast<u8>(self);
    ps.rel_dealer = static_cast<u8>((dealer - self + 4) & 3);
    ps.kyoku = static_cast<u8>(cm.round);
    ps.round_wind = static_cast<u8>(cm.round / 4);
    ps.honba = static_cast<u8>(clamp_int(cm.honba, 0, 16));
    ps.kyotaku = static_cast<u8>(clamp_int(cm.kyotaku, 0, 16));
    ps.remaining_wall = static_cast<u8>(clamp_int(next_ix - last_ix + 1, 0, 70));
    ps.n_ind = static_cast<u8>(n_ind);
    ps.last_draw_t37 = static_cast<i8>(last_draw);

    ps.em0 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask0)];
    ps.em1 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask1)];
    ps.em2 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kEnvMask2)];
    ps.pm0 = a.batch.pmask[fast::aosoa_idx(g, 12, self * 3 + 0)];
    ps.pm1 = a.batch.pmask[fast::aosoa_idx(g, 12, self * 3 + 1)];
    ps.pm2 = a.batch.pmask[fast::aosoa_idx(g, 12, self * 3 + 2)];

    const u32 hm = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + self)];
    const u32 hp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + self)];
    const u32 hs = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + self)];
    const u32 hz = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + self)];
    for (int f = 0; f < 34; ++f) {
        ps.hand[f] = static_cast<u8>(mortal_detail::mortal_swar_cnt(hm, hp, hs, hz, f));
        ps.visible[f] = 0U;
        ps.dora_mult[f] = 0U;
    }
    ps.hand_aka_mask = static_cast<u8>((hz >> 21U) & 7U);
    for (int m = 0; m < 4; ++m) {
        ps.mahcu_melds[m] = a.batch.melds[fast::aosoa_idx(g, 16, self * 4 + m)];
    }
    for (int r = 0; r < 4; ++r) {
        const int abs_p = (self + r) & 3;
        ps.scores[r] = cm.score[abs_p] * 100;
        ps.abs_seat[r] = static_cast<u8>(cm.init_wind[abs_p] & 3);
        const bool r_acc = ((f0 >> static_cast<u32>(abs_p)) & 1U) != 0U;
        // During claim windows on a riichi declaration discard (`target >= 0`), accept_riichi
        // has not fired yet, so `riichi_declared` (bits 4..7) carries the live riichi flag!
        const bool r_decl = (target >= 0) && (((f0 >> static_cast<u32>(4 + abs_p)) & 1U) != 0U);
        const bool r_dbl = ((f0 >> static_cast<u32>(8 + abs_p)) & 1U) != 0U;
        sm.riichi_lvl[r] = (r_acc || r_decl) ? (r_dbl ? 2U : 1U) : 0U;
    }
    ps.self_riichi = sm.riichi_lvl[0];
    ps.self_ippatsu = (((f0 >> static_cast<u32>(12 + self)) & 1U) != 0U) ? 1U : 0U;
    ps.temp_furiten = (((f0 >> static_cast<u32>(20 + self)) & 1U) != 0U) ? 1U : 0U;

    u8 ind_aka_mask = 0U;
    for (int d = 0; d < n_ind; ++d) {
        const int di = static_cast<int>(cm.dora_indicators[d]);
        sm.ind_t37[d] = (di >= 0 && di < 37) ? static_cast<u8>(di) : 0xFFU;
        if (di >= 0 && di < 37) {
            const int df = to_tile_type(di);
            ++ps.visible[df];
            ++ps.dora_mult[eps_dora_next(df)];
            if (di >= 34)
                ind_aka_mask |= static_cast<u8>(1U << static_cast<u32>(di - 34));
        }
    }

    // Replay batch.history -> raw_ev[0..n_raw-1]
    int n_raw = 0;
    for (int i = 0; i < 4; ++i) {
        sm.kan_raw[i] = -1;
        sm.kan_kind_list[i] = 0U;
        sm.rii_pend[i] = 0U;
        sm.riv[i] = 0ULL;
        sm.aft_r[i] = 0ULL;
        sm.cyc[i] = 0ULL;
        sm.ind_after[i] = -1;
    }
    int n_kans_total = 0;
    int last_disc_raw = -1;
    int last_disc_t37 = -1;
    int last_disc_rel = -1;
    u8 vis_aka_mask = ind_aka_mask;
    int discarded_seat_mask = 0;

    const int steps = (round_step < kActionHistoryLength) ? round_step : kActionHistoryLength;
    for (int stp = 0; stp < steps && n_raw < 106; ++stp) {
        const u16 hw = a.batch.history[fast::aosoa_idx(g, kActionHistoryLength, stp)];
        const int p = static_cast<int>((hw >> 9U) & 3U);
        const int act = static_cast<int>(hw & 0x7FU);
        const int tg = static_cast<int>((hw >> 7U) & 3U) - 1;
        const int rel = (p - self + 4) & 3;

        if (act == kActionRiichi) {
            sm.rii_pend[p] = 1U;
        } else if (act >= 0 && act < kTileTypesWithRed) {
            const int f = to_tile_type(act);
            const bool aka = (act >= 34);
            const bool tsumo_g = (tg == 1);
            const bool rii_d = (sm.rii_pend[p] != 0U);
            sm.rii_pend[p] = 0U;

            RawEv re{};
            re.kind = 0U;
            re.author = static_cast<u8>(rel);
            re.tile = static_cast<u8>(f);
            re.flags = static_cast<u8>((aka ? 1U : 0U) | (tsumo_g ? 2U : 0U) | (rii_d ? 4U : 0U));
            re.called_by = -1;
            re.called_tile = -1;
            re.source = -1;
            re.aka_src = 0U;
            re.disc_idx = sm.disc_cnt[rel]++;
            re.link_raw = -1;
            if (rii_d) {
                sm.riichi_raw[rel] = static_cast<i16>(n_raw);
                if (sm.riichi_lvl[rel] == 1U && re.disc_idx == 0U && ps.call_made == 0U) {
                    sm.riichi_lvl[rel] = 2U;
                }
            }
            if (!eps_is_term_or_hon(f)) {
                sm.nagashi_ok[rel] = 0U;
            }
            discarded_seat_mask |= (1 << rel);
            if (rel == 0) {
                ps.own_river_mask |= (1ULL << static_cast<u32>(f));
            }
            ++ps.visible[f];
            if (aka)
                vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(act - 34));
            last_disc_raw = n_raw;
            last_disc_t37 = act;
            last_disc_rel = rel;
            sm.raw[n_raw++] = re;
        } else if (
            act == kActionPon || act == kActionPonRed || act == kActionOpenKan || is_chi_action(act)
        ) {
            ps.call_made = 1U;
            const int tgt_f = (last_disc_t37 >= 0) ? to_tile_type(last_disc_t37) : 0;
            const bool tgt_aka = (last_disc_t37 >= 34);
            if (last_disc_raw >= 0) {
                sm.raw[last_disc_raw].called_by = static_cast<i8>(rel);
                sm.nagashi_ok[sm.raw[last_disc_raw].author] = 0U;
            }
            RawEv re{};
            re.author = static_cast<u8>(rel);
            re.called_by = -1;
            re.called_tile = static_cast<i8>(tgt_f);
            re.source = static_cast<i8>(last_disc_rel);
            re.link_raw = static_cast<i16>(last_disc_raw);
            sm.menzen_p[rel] = 0U;

            if (is_chi_action(act)) {
                const int ci = chi_index(act);
                const int lo = tgt_f - ci;
                const bool red =
                    (act == kActionChiLRed || act == kActionChiMRed || act == kActionChiRRed);
                re.kind = 1U;
                re.tile = static_cast<u8>(lo);
                re.aka_src = tgt_aka ? 1U : (red ? 2U : 0U);
                for (int k = 0; k < 3; ++k) {
                    if (lo + k != tgt_f)
                        ++ps.visible[lo + k];
                }
                if (red && lo < 27)
                    vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(lo / 9));
                sm.open_has_chi[rel] = 1U;
                sm.open_suit_mask[rel] |= static_cast<u8>(1U << static_cast<u32>(lo / 9));
                if (lo % 9 == 0 || (lo + 2) % 9 == 8)
                    sm.open_has_term[rel] = 1U;
                if (rel == 0 && ps.meld_cnt < 4U) {
                    const int mi = ps.meld_cnt++;
                    ps.meld_kind[mi] = 0U;
                    ps.meld_base[mi] = static_cast<u8>(lo);
                    ps.meld_called[mi] = static_cast<u8>(tgt_f);
                    ps.meld_src[mi] = static_cast<i8>(last_disc_rel);
                    ps.meld_aka_src[mi] = re.aka_src;
                }
                ++sm.meld_cnt_p[rel];
            } else if (act == kActionPon || act == kActionPonRed) {
                const bool red = (act == kActionPonRed);
                re.kind = 2U;
                re.tile = static_cast<u8>(tgt_f);
                re.aka_src = tgt_aka ? 1U : (red ? 2U : 0U);
                ps.visible[tgt_f] = static_cast<u8>(ps.visible[tgt_f] + 2U);
                if (red && is_five_type(tgt_f))
                    vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                if (tgt_f < 27)
                    sm.open_suit_mask[rel] |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                if (eps_is_term_or_hon(tgt_f))
                    sm.open_has_term[rel] = 1U;
                sm.pon_raw_idx[rel][tgt_f] = static_cast<u8>(n_raw);
                sm.pon_called_tile[rel][tgt_f] = static_cast<u8>(tgt_f);
                sm.pon_src[rel][tgt_f] = static_cast<i8>(last_disc_rel);
                sm.pon_aka_src[rel][tgt_f] = re.aka_src;
                if (rel == 0 && ps.meld_cnt < 4U) {
                    const int mi = ps.meld_cnt++;
                    sm.pon_meld_slot[rel][tgt_f] = static_cast<u8>(mi);
                    ps.meld_kind[mi] = 1U;
                    ps.meld_base[mi] = static_cast<u8>(tgt_f);
                    ps.meld_called[mi] = static_cast<u8>(tgt_f);
                    ps.meld_src[mi] = static_cast<i8>(last_disc_rel);
                    ps.meld_aka_src[mi] = re.aka_src;
                }
                ++sm.meld_cnt_p[rel];
            } else {
                re.kind = 3U;  // DAIMINKAN
                re.tile = static_cast<u8>(tgt_f);
                re.aka_src = tgt_aka ? 1U : (is_five_type(tgt_f) ? 2U : 0U);
                ps.visible[tgt_f] = static_cast<u8>(ps.visible[tgt_f] + 3U);
                if (is_five_type(tgt_f))
                    vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                if (tgt_f < 27)
                    sm.open_suit_mask[rel] |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                if (eps_is_term_or_hon(tgt_f))
                    sm.open_has_term[rel] = 1U;
                if (rel == 0 && ps.meld_cnt < 4U) {
                    const int mi = ps.meld_cnt++;
                    ps.meld_kind[mi] = 2U;
                    ps.meld_base[mi] = static_cast<u8>(tgt_f);
                    ps.meld_called[mi] = static_cast<u8>(tgt_f);
                    ps.meld_src[mi] = static_cast<i8>(last_disc_rel);
                    ps.meld_aka_src[mi] = re.aka_src;
                }
                ++sm.meld_cnt_p[rel];
                ++sm.kan_cnt_p[rel];
                if (n_kans_total < 4) {
                    sm.kan_raw[n_kans_total] = n_raw;
                    sm.kan_kind_list[n_kans_total++] = 3U;
                }
            }
            sm.raw[n_raw++] = re;
        } else if (is_self_kan_action(act)) {
            ps.call_made = 1U;
            const int kf = act - kTileTypesWithRed;
            const bool is_kk = (sm.pon_raw_idx[rel][kf] != 0xFFU);
            RawEv re{};
            re.author = static_cast<u8>(rel);
            re.tile = static_cast<u8>(kf);
            re.called_by = -1;
            if (is_kk) {
                re.kind = 5U;  // KAKAN
                re.called_tile = static_cast<i8>(sm.pon_called_tile[rel][kf]);
                re.source = sm.pon_src[rel][kf];
                const u8 orig_as = sm.pon_aka_src[rel][kf];
                re.aka_src = (is_five_type(kf) && orig_as == 0U) ? 3U : orig_as;
                re.link_raw = static_cast<i16>(sm.pon_raw_idx[rel][kf]);
                ++ps.visible[kf];
                if (is_five_type(kf))
                    vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(kf / 9));
                if (rel == 0 && sm.pon_meld_slot[rel][kf] < 4U) {
                    const int mi = sm.pon_meld_slot[rel][kf];
                    ps.meld_kind[mi] = 4U;
                    ps.meld_aka_src[mi] = re.aka_src;
                }
            } else {
                re.kind = 4U;  // ANKAN
                re.called_tile = -1;
                re.source = -1;
                re.aka_src = is_five_type(kf) ? 2U : 0U;
                re.link_raw = -1;
                ps.visible[kf] = static_cast<u8>(ps.visible[kf] + 4U);
                if (is_five_type(kf))
                    vis_aka_mask |= static_cast<u8>(1U << static_cast<u32>(kf / 9));
                if (kf < 27)
                    sm.open_suit_mask[rel] |= static_cast<u8>(1U << static_cast<u32>(kf / 9));
                if (eps_is_term_or_hon(kf))
                    sm.open_has_term[rel] = 1U;
                if (rel == 0 && ps.meld_cnt < 4U) {
                    const int mi = ps.meld_cnt++;
                    ps.meld_kind[mi] = 3U;
                    ps.meld_base[mi] = static_cast<u8>(kf);
                    ps.meld_called[mi] = static_cast<u8>(kf);
                    ps.meld_src[mi] = -1;
                    ps.meld_aka_src[mi] = re.aka_src;
                }
                ++sm.meld_cnt_p[rel];
            }
            ++sm.kan_cnt_p[rel];
            if (n_kans_total < 4) {
                sm.kan_raw[n_kans_total] = n_raw;
                sm.kan_kind_list[n_kans_total++] = re.kind;
            }
            sm.raw[n_raw++] = re;
        }
    }

    // Open yakuhai han & open dora per seat (final dora_mult!)
    for (int i = 0; i < n_raw; ++i) {
        const RawEv& re = sm.raw[i];
        if (re.kind == 0U)
            continue;
        const int r = static_cast<int>(re.author);
        const int f = static_cast<int>(re.tile);
        const int sw_t = 27 + ((r - static_cast<int>(ps.rel_dealer) + 4) & 3);
        const int rw_t = 27 + static_cast<int>(ps.round_wind);
        if (re.kind == 1U) {
            sm.open_dora[r] = static_cast<u8>(
                sm.open_dora[r] + ps.dora_mult[f] + ps.dora_mult[f + 1] + ps.dora_mult[f + 2] +
                ((re.aka_src > 0U) ? 1U : 0U)
            );
        } else if (re.kind == 2U) {
            sm.open_dora[r] = static_cast<u8>(
                sm.open_dora[r] + 3U * ps.dora_mult[f] + ((re.aka_src > 0U) ? 1U : 0U)
            );
            const int yh = (f >= 31) ? 1 : (((f == sw_t) ? 1 : 0) + ((f == rw_t) ? 1 : 0));
            sm.open_yakuhai[r] = static_cast<u8>(sm.open_yakuhai[r] + static_cast<u8>(yh));
        } else if (re.kind == 3U || re.kind == 4U) {
            sm.open_dora[r] = static_cast<u8>(
                sm.open_dora[r] + 4U * ps.dora_mult[f] + ((re.aka_src > 0U) ? 1U : 0U)
            );
            const int yh = (f >= 31) ? 1 : (((f == sw_t) ? 1 : 0) + ((f == rw_t) ? 1 : 0));
            sm.open_yakuhai[r] = static_cast<u8>(sm.open_yakuhai[r] + static_cast<u8>(yh));
        } else if (re.kind == 5U) {
            // Kakan adds 1 tile (+ optional added aka) to the PON already counted above
            sm.open_dora[r] =
                static_cast<u8>(sm.open_dora[r] + ps.dora_mult[f] + ((re.aka_src == 3U) ? 1U : 0U));
        }
    }

    // Unseen counts & unseen_aka_mask
    for (int f = 0; f < 34; ++f) {
        const int u = 4 - static_cast<int>(ps.visible[f]) - static_cast<int>(ps.hand[f]);
        ps.unseen[f] = static_cast<u8>((u > 0) ? u : 0);
    }
    ps.unseen_aka_mask = static_cast<u8>((~(vis_aka_mask | ps.hand_aka_mask)) & 7U);
    ps.self_discards = sm.disc_cnt[0];

    // TileSafety scan across raw DISCARD events (TileSafety.java)
    for (int e = 0; e < n_raw; ++e) {
        if (sm.raw[e].kind != 0U)
            continue;
        const int au = static_cast<int>(sm.raw[e].author);
        const u64 bit = 1ULL << static_cast<u32>(sm.raw[e].tile);
        for (int s = 0; s < 4; ++s) {
            if (s == au)
                continue;
            sm.cyc[s] |= bit;
            if (sm.riichi_raw[s] >= 0 && sm.riichi_raw[s] < e) {
                sm.aft_r[s] |= bit;
            }
        }
        sm.riv[au] |= bit;
        sm.cyc[au] = 0ULL;
    }
    for (int r = 1; r <= 3; ++r) {
        for (int f = 0; f < 34; ++f) {
            const u64 bit = 1ULL << static_cast<u32>(f);
            sm.safety[r][f] = ((sm.riv[r] & bit) != 0ULL)
                ? 1U
                : (((sm.aft_r[r] & bit) != 0ULL) ? 2U : (((sm.cyc[r] & bit) != 0ULL) ? 3U : 0U));
        }
    }
    // Suit canonicalization (exact 5 tie-breaking keys, §2.2)
    for (int s = 0; s < 3; ++s) {
        sm.hand_k[s] = 0ULL;
        sm.ind_k[s] = 0ULL;
        sm.meld_f[s] = 9999;
        sm.ev_f[s] = 9999;
        sm.order[s] = s;
    }
    for (int s = 0; s < 3; ++s) {
        int sum = 0;
        u64 bits = 0ULL;
        for (int r = 0; r < 9; ++r) {
            const int c = static_cast<int>(ps.hand[s * 9 + r]);
            sum += c;
            bits |= (static_cast<u64>(c & 7) << static_cast<u32>(1 + 3 * (8 - r)));
        }
        sm.hand_k[s] = (static_cast<u64>(sum) << 28U) | bits |
            (((ps.hand_aka_mask >> static_cast<u32>(s)) & 1U) ? 1ULL : 0ULL);
        u64 ik = 0ULL;
        for (int i = 0; i < n_ind; ++i) {
            const int t = static_cast<int>(sm.ind_t37[i]);
            if (t < 37) {
                const int f = to_tile_type(t);
                if (f < 27 && f / 9 == s) {
                    ik |= (static_cast<u64>(16 | (f % 9)) << static_cast<u32>(5 * (4 - i) + 1));
                }
                if (t == 34 + s)
                    ik |= 1ULL;
            }
        }
        sm.ind_k[s] = ik;
    }
    for (int e = 0; e < n_raw; ++e) {
        const int f = static_cast<int>(sm.raw[e].tile);
        if (f < 27) {
            const int s = f / 9;
            if (e < sm.ev_f[s])
                sm.ev_f[s] = e;
            if (sm.raw[e].kind != 0U && e < sm.meld_f[s])
                sm.meld_f[s] = e;
        }
    }
    auto suit_less = [&](int a_s, int b_s) -> bool {
        if (sm.hand_k[a_s] != sm.hand_k[b_s])
            return sm.hand_k[a_s] > sm.hand_k[b_s];
        if (sm.meld_f[a_s] != sm.meld_f[b_s])
            return sm.meld_f[a_s] < sm.meld_f[b_s];
        if (sm.ind_k[a_s] != sm.ind_k[b_s])
            return sm.ind_k[a_s] > sm.ind_k[b_s];
        if (sm.ev_f[a_s] != sm.ev_f[b_s])
            return sm.ev_f[a_s] < sm.ev_f[b_s];
        return a_s < b_s;
    };
    if (suit_less(sm.order[1], sm.order[0])) {
        const int t = sm.order[0];
        sm.order[0] = sm.order[1];
        sm.order[1] = t;
    }
    if (suit_less(sm.order[2], sm.order[1])) {
        const int t = sm.order[1];
        sm.order[1] = sm.order[2];
        sm.order[2] = t;
    }
    if (suit_less(sm.order[1], sm.order[0])) {
        const int t = sm.order[0];
        sm.order[0] = sm.order[1];
        sm.order[1] = t;
    }
    for (int k = 0; k < 3; ++k)
        ps.canon_suit[sm.order[k]] = static_cast<u8>(k);
    for (int p = 0; p < 34; ++p) {
        const int c = (p < 27) ? (static_cast<int>(ps.canon_suit[p / 9]) * 9 + (p % 9)) : p;
        ps.canon_tile[p] = static_cast<u8>(c);
        ps.phys_tile[c] = static_cast<u8>(p);
    }

    // Interleave kan-dora events -> pub[0..E-1]
    const int n_kd = (n_ind > 1) ? (n_ind - 1) : 0;
    for (int k = 0; k < n_kd && k < n_kans_total; ++k) {
        const int ke = sm.kan_raw[k];
        if (sm.kan_kind_list[k] == 4U) {
            sm.ind_after[k] = ke;
        } else {
            const u8 au = sm.raw[ke].author;
            int found = n_raw - 1;
            for (int j = ke + 1; j < n_raw; ++j) {
                if (sm.raw[j].author == au) {
                    found = j;
                    break;
                }
            }
            sm.ind_after[k] = found;
        }
    }
    int E = 0;
    for (int e = 0; e < n_raw && E < kMaxEv; ++e) {
        sm.raw_to_pos[e] = static_cast<i16>(E);
        PubEv pe{};
        pe.kind = sm.raw[e].kind;
        pe.author = sm.raw[e].author;
        pe.tile = sm.raw[e].tile;
        pe.flags = sm.raw[e].flags;
        pe.called_by = sm.raw[e].called_by;
        pe.called_tile = sm.raw[e].called_tile;
        pe.source = sm.raw[e].source;
        pe.aka_src = sm.raw[e].aka_src;
        pe.disc_idx = sm.raw[e].disc_idx;
        pe.link_pos = (sm.raw[e].link_raw >= 0) ? sm.raw_to_pos[sm.raw[e].link_raw] : -1;
        if (pe.kind == 0U) {
            sm.last_disc_pos[pe.author] = static_cast<i16>(E);
            if ((pe.flags & 4U) != 0U)
                sm.riichi_pos[pe.author] = static_cast<i16>(E);
        }
        sm.pub[E++] = pe;
        for (int k = 0; k < n_kd; ++k) {
            if (sm.ind_after[k] == e && E < kMaxEv) {
                PubEv de{};
                de.kind = 6U;  // DORA_INDICATOR
                de.tile = (sm.ind_t37[k + 1] < 37U)
                    ? static_cast<u8>(to_tile_type(static_cast<int>(sm.ind_t37[k + 1])))
                    : 0U;
                de.called_by = -1;
                de.called_tile = -1;
                de.source = -1;
                de.link_pos = (sm.kan_raw[k] >= 0) ? sm.raw_to_pos[sm.kan_raw[k]] : -1;
                sm.pub[E++] = de;
            }
        }
    }
    a.buf.event_count[b] = E;
    atomicMax(a.buf.max_ev_len, static_cast<u32>(E));
    s.f0 = f0;
    s.hm = hm;
    s.hp = hp;
    s.hs = hs;
    s.hz = hz;
    s.self = self;
    s.target = target;
    s.last_p = last_p;
    s.last_draw = last_draw;
    s.robbing = robbing;
    s.after_kan = after_kan;
    s.n_ind = n_ind;
    s.n_kans_total = n_kans_total;
    s.n_raw = n_raw;
    s.discarded_seat_mask = discarded_seat_mask;
    s.E = E;
}

}  // namespace hydra3::ext::epsilon_detail
