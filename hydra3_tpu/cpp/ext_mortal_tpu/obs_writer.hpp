#pragma once

namespace hydra3::tpu_ext {
namespace detail {
template <typename Writer>
inline void emit_base_obs(
    const State& st,
    const ObsScratch& sm,
    bool at_kan_select,
    Writer& w
) noexcept {
    const ExtractedState& e = sm.ext;
    const bool can_disc = (e.flags & kMfCanDiscard) != 0U;

    for (int f = 0; f < 34; ++f) {
        const int c = swar_cnt(e.hm, e.hp, e.hs, e.hz, f);
        for (int k = 0; k < c && k < 4; ++k) {
            w.assign(k, f, 1.0F);
        }
        w.assign(835, f, static_cast<float>(sm.tiles_seen[f]) * 0.25F);
        if (((e.waits_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
            w.assign(860, f, 1.0F);
        }
        if (((e.kan_cand_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
            const bool is_kk = ((sm.pon_mask[e.self_seat] >> static_cast<u32>(f)) & 1ULL) != 0ULL;
            w.assign(is_kk ? 886 : 885, f, 1.0F);
        }
        if (can_disc) {
            const bool has_d =
                (((e.discard_cand_aka_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) ||
                (f == 4 && ((e.discard_cand_aka_mask >> 34U) & 1ULL) != 0ULL) ||
                (f == 13 && ((e.discard_cand_aka_mask >> 35U) & 1ULL) != 0ULL) ||
                (f == 22 && ((e.discard_cand_aka_mask >> 36U) & 1ULL) != 0ULL);
            if (has_d) {
                w.assign(874, f, 1.0F);
            }
            if (sm.keep_sh_mask[f] != 0U) {
                w.assign(875, f, 1.0F);
            }
            if (sm.next_sh_mask[f] != 0U) {
                w.assign(876, f, 1.0F);
            }
            if (sm.uncond_tp_mask[f] != 0U) {
                w.assign(877, f, 1.0F);
            }
        }
        for (int rel = 0; rel < 4; ++rel) {
            const int cnt = static_cast<int>(sm.kawa_ov_cnt[rel][f]);
            for (int k = 0; k < cnt && k < 4; ++k) {
                w.assign(723 + rel * 7 + k, f, 1.0F);
            }
            if (((sm.ankan_mask[rel] >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                w.assign(831 + rel, f, 1.0F);
            }
        }
    }

    for (int s = 0; s < 3; ++s) {
        if (((e.hz >> static_cast<u32>(21 + s)) & 1U) != 0U) {
            w.fill(4 + s, 1.0F);
        }
    }
    for (int rel = 0; rel < 4; ++rel) {
        const float sc = static_cast<float>(e.scores_rel[rel]);
        w.fill(7 + 2 * rel, std::fmin(std::fmax(sc, 0.0F), 100000.0F) * 1.0e-5F);
        w.fill(8 + 2 * rel, std::fmin(std::fmax(sc, 0.0F), 30000.0F) / 30000.0F);
        w.fill(718 + rel, std::fmin(static_cast<float>(sm.doras_owned[rel]), 12.0F) / 12.0F);
        for (int s = 0; s < 3; ++s) {
            if (((sm.kawa_ov_aka[rel] >> static_cast<u32>(s)) & 1U) != 0U) {
                w.fill(723 + rel * 7 + 4 + s, 1.0F);
            }
        }
    }
    w.fill(15 + static_cast<int>(e.rank), 1.0F);
    w.fill(19 + static_cast<int>(e.kyoku), 1.0F);
    w.fill(23, std::fmin(static_cast<float>(e.honba), 10.0F) * 0.1F);
    w.fill(24, std::fmin(static_cast<float>(e.kyotaku), 10.0F) * 0.1F);
    const int grand_k =
        (((static_cast<int>(e.bakaze) - 27) > 1) ? 1 : (static_cast<int>(e.bakaze) - 27)) * 4 +
        static_cast<int>(e.kyoku);
    w.fill(27, static_cast<float>(grand_k) / 7.0F);
    w.fill(717, static_cast<float>(e.tiles_left) / 69.0F);
    {
        int d_seen = std::popcount(static_cast<u32>(sm.akas_seen & 7U));
        for (int f = 0; f < 34; ++f) {
            d_seen += static_cast<int>(sm.tiles_seen[f]) * static_cast<int>(sm.dora_f_final[f]);
        }
        const int d_uns = static_cast<int>(e.n_dora_ind) * 4 + 3 - d_seen;
        w.fill(722, std::fmin(std::fmax(static_cast<float>(d_uns), 0.0F), 23.0F) / 23.0F);
    }

    w.assign(25, static_cast<int>(e.bakaze), 1.0F);
    w.assign(26, static_cast<int>(e.jikaze), 1.0F);
    u8 di_cnt[34] = {};
    for (int d = 0; d < static_cast<int>(e.n_dora_ind); ++d) {
        const int t = static_cast<int>(e.dora_ind[d]);
        if (t < 37) {
            const int f = to_tile_type(t);
            const int k = di_cnt[f]++;
            if (k < 4) {
                w.assign(28 + k, f, 1.0F);
            }
            if (t >= 34) {
                w.fill(32 + (t - 34), 1.0F);
            }
        }
    }

    emit_kawa_channels(sm, w);

    for (int rel = 0; rel < 4; ++rel) {
        for (int m = 0; m < static_cast<int>(sm.fuuro_cnt[rel]) && m < 4; ++m) {
            const FuuroSlot& fs = sm.fuuro[rel][m];
            const int cb = 751 + (rel * 4 + m) * 5;
            for (int k = 0; k < static_cast<int>(fs.n_tiles); ++k) {
                int dup = 0;
                for (int prev = 0; prev < k; ++prev) {
                    if (fs.tiles[prev] == fs.tiles[k]) {
                        ++dup;
                    }
                }
                w.assign(cb + dup, static_cast<int>(fs.tiles[k]), 1.0F);
            }
            if (fs.has_aka != 0U) {
                w.fill(cb + 4, 1.0F);
            }
        }
    }

    for (int rel = 1; rel <= 3; ++rel) {
        const int abs_p = (static_cast<int>(e.self_seat) + rel) & 3;
        if (sm.last_ted[rel][0] < 37U) {
            const int t = static_cast<int>(sm.last_ted[rel][0]);
            w.assign(836 + (rel - 1) * 3 + 0, to_tile_type(t), 1.0F);
            if (t >= 34) {
                w.fill(836 + (rel - 1) * 3 + 1, 1.0F);
            }
            if (sm.last_ted[rel][1] != 0U) {
                w.fill(836 + (rel - 1) * 3 + 2, 1.0F);
            }
        }
        if (sm.rii_sute[rel][0] < 37U) {
            const int t = static_cast<int>(sm.rii_sute[rel][0]);
            w.assign(845 + (rel - 1) * 3 + 0, to_tile_type(t), 1.0F);
            if (t >= 34) {
                w.fill(845 + (rel - 1) * 3 + 1, 1.0F);
            }
            if (sm.rii_sute[rel][1] != 0U) {
                w.fill(845 + (rel - 1) * 3 + 2, 1.0F);
            }
        }
        const bool o_acc = st.players.riichi[abs_p];
        const bool o_dec =
            o_acc || st.players.riichi_declared[abs_p] || (sm.riichi_decl_flag[rel] != 0U);
        if (o_dec) {
            w.fill(854 + (rel - 1), 1.0F);
        }
        if (o_acc) {
            w.fill(857 + (rel - 1), 1.0F);
        }
    }

    if ((e.flags2 & kMf2AtFuriten) != 0U) {
        w.fill(861, 1.0F);
    }
    w.fill(862 + ((e.shanten > 6) ? 6 : static_cast<int>(e.shanten)), 1.0F);
    if ((e.flags2 & kMf2RiichiAcc) != 0U) {
        w.fill(869, 1.0F);
    }
    if (at_kan_select) {
        w.fill(870, 1.0F);
    }
    if ((e.flags3 & kMf3CanPass) != 0U && e.last_kawa_tile >= 0) {
        const int lt = static_cast<int>(e.last_kawa_tile);
        const int lf = to_tile_type(lt);
        w.assign(871, lf, 1.0F);
        if (lt >= 34) {
            w.fill(872, 1.0F);
        }
        if (sm.dora_f_final[lf] > 0U) {
            w.fill(873, 1.0F);
        }
    }
    if (can_disc && ((e.flags2 & kMf2RiichiDecl) != 0U)) {
        w.fill(878, 1.0F);
    }
    if ((e.flags & kMfCanRiichi) != 0U) {
        w.fill(879, 1.0F);
    }
    if (pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiL) ||
        pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiLRed)) {
        w.fill(880, 1.0F);
    }
    if (pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiM) ||
        pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiMRed)) {
        w.fill(881, 1.0F);
    }
    if (pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiR) ||
        pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionChiRRed)) {
        w.fill(882, 1.0F);
    }
    if (pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionPon) ||
        pmask_bit(e.mahcu_pmask0, e.mahcu_pmask1, e.mahcu_pmask2, kActionPonRed)) {
        w.fill(883, 1.0F);
    }
    if ((e.flags & kMfCanDaiminkan) != 0U) {
        w.fill(884, 1.0F);
    }
    if ((e.flags & (kMfCanTsumo | kMfCanRon)) != 0U) {
        w.fill(887, 1.0F);
    }
    if ((e.flags & kMfCanRyukyoku) != 0U) {
        w.fill(888, 1.0F);
    }
}

// Pass-4A SP Engine (SWAR 52-yaku, O(1) uradora delta, T <= cur_sh exact pruning, L2/L3 cache).
struct SpMeldInfo {
    u32 meld_chow = 0U;
    u32 meld_pung = 0U;
    u32 meld_flags = 0U;
    u8 meld_hz_triplets = 0U;
    u8 n_kan = 0U;
    u8 n_closed_kan = 0U;
    u8 meld_fu_total = 0U;
    u8 meld_red_fan = 0U;
    u8 meld_dora_fan = 0U;
    u8 mc = 0U;
};

struct alignas(64) SpCandSummary {
    u8 t37 = 0U;
    u8 shanten_down = 0U;
    u8 n_req_tiles = 0U;
    u64 req_face_mask = 0ULL;
    float tp[kMortalMaxSpTurns] = {};
    float wp[kMortalMaxSpTurns] = {};
    float ev[kMortalMaxSpTurns] = {};
};

inline void compute_meld_info(
    const ExtractedState& e,
    const i8* dora34,
    int mc,
    SpMeldInfo& out
) noexcept {
    u32 meld_chow = 0U;
    u32 meld_pung = 0U;
    u32 meld_flags = kMeldConcealed | kMeldHasOutside | kMeldAllGreen;
    u8 hz_trips = 0U;
    int n_kan = 0;
    int n_closed_kan = 0;
    int meld_fu_total = 0;
    int meld_red_fan = 0;
    int meld_dora_fan = 0;

    for (int slot = 0; slot < mc && slot < kMaxMelds; ++slot) {
        if (meld_contains_red(e.melds[slot])) {
            ++meld_red_fan;
        }
    }

    auto add_face = [&](int f, int amt) noexcept {
        meld_dora_fan += amt * static_cast<int>(dora34[f]);
        if (f >= 27) {
            meld_flags |= kMeldHasHonor;
            if (amt >= 3) {
                hz_trips |= static_cast<u8>(1U << static_cast<u32>(f - 27));
            }
            if (f != 32) {
                meld_flags &= ~kMeldAllGreen;
            }
        } else {
            meld_flags |= (kMeldSuited0 << static_cast<u32>(f / 9));
            const int r = f % 9;
            if (r == 0 || r == 8) {
                meld_flags |= kMeldHasTerminal;
            } else {
                meld_flags |= kMeldHasTanyao;
            }
            if (!is_all_green_tile(f)) {
                meld_flags &= ~kMeldAllGreen;
            }
        }
    };

    for (int slot = 0; slot < kMaxMelds; ++slot) {
        const u16 m = e.melds[slot];
        if (meld_is_empty(m)) {
            continue;
        }
        if (!meld_is_closed_kan(m)) {
            meld_flags &= ~kMeldConcealed;
        }
        if (!meld_has_outside(m)) {
            meld_flags &= ~kMeldHasOutside;
        }
        n_kan += meld_is_kan(m) ? 1 : 0;
        n_closed_kan += meld_is_closed_kan(m) ? 1 : 0;
        meld_fu_total += meld_fu(m);
        const int target = meld_target_type(m);
        if (meld_is_chi(m)) {
            const int start = clamp_int(target - mahcu::chi_index(meld_action(m)), 0, 31);
            meld_chow |= 1U << static_cast<u32>(start);
            add_face(start, 1);
            add_face(start + 1, 1);
            add_face(start + 2, 1);
        } else {
            if ((meld_is_pon(m) || meld_is_kan(m)) && target < 27) {
                meld_pung |= 1U << static_cast<u32>(target);
            }
            const int amt = (meld_is_pon(m) ? 3 : 0) + (meld_is_kan(m) ? 4 : 0);
            if (amt > 0) {
                add_face(target, amt);
            }
        }
    }

    out.meld_chow = meld_chow;
    out.meld_pung = meld_pung;
    out.meld_flags = meld_flags;
    out.meld_hz_triplets = hz_trips;
    out.n_kan = static_cast<u8>(n_kan);
    out.n_closed_kan = static_cast<u8>(n_closed_kan);
    out.meld_fu_total = static_cast<u8>(meld_fu_total);
    out.meld_red_fan = static_cast<u8>(meld_red_fan);
    out.meld_dora_fan = static_cast<u8>(meld_dora_fan);
    out.mc = static_cast<u8>(mc);
}
}  // namespace detail
}  // namespace hydra3::tpu_ext
