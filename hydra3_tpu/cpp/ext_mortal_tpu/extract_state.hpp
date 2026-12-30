#pragma once

namespace hydra3::tpu_ext {
namespace detail {
struct KawaEntry {
    u8 t37 = 0U;
    u8 flags = 0U;  // bit0=present, bit1=aka, bit2=dora_at_disc, bit3=tedashi, bit4=riichi
    u8 cp0 = 0xFFU;
    u8 cp1 = 0xFFU;
    u8 kan[4] = {};
    u8 n_kan = 0U;
};

struct FuuroSlot {
    u8 tiles[4] = {};
    u8 n_tiles = 0U;
    u8 has_aka = 0U;
};

struct ExtractedState {
    u32 hm = 0U;
    u32 hp = 0U;
    u32 hs = 0U;
    u32 hz = 0U;
    u16 melds[4] = {};
    u8 tiles_seen[34] = {};
    u8 dora_factor[34] = {};
    u8 dora_ind[5] = {};
    u8 ankan_tiles[4] = {};
    u8 n_dora_ind = 0U;
    u8 n_ankans = 0U;
    u8 akas_seen_mask = 0U;
    u8 len_div3 = 0U;
    u64 waits_mask = 0ULL;
    u64 discarded_mask = 0ULL;
    u64 discard_cand_aka_mask = 0ULL;
    u64 riichi_discard_aka_mask = 0ULL;
    u64 kan_cand_mask = 0ULL;
    i32 scores_rel[4] = {};
    u8 init_wind_rel[4] = {};
    u8 rank = 0U;
    u8 kyoku = 0U;
    u8 bakaze = 0U;
    u8 jikaze = 0U;
    u8 round_idx = 0U;
    u8 honba = 0U;
    u8 kyotaku = 0U;
    u8 tiles_left = 0U;
    u8 self_seat = 0U;
    u8 oya_rel = 0U;
    u8 target_rel = 0U;
    u8 num_doras_in_fuuro = 0U;
    i8 shanten = 0;
    i8 real_time_shanten = 0;
    i8 last_self_tsumo = -1;
    i8 last_kawa_tile = -1;
    u8 flags = 0U;
    u8 flags2 = 0U;
    u8 flags3 = 0U;
    i32 quick_mahcu_action = -1;
    u32 mahcu_pmask0 = 0U;
    u32 mahcu_pmask1 = 0U;
    u32 mahcu_pmask2 = 0U;
    u32 mahcu_emask0 = 0U;
    u32 mahcu_emask1 = 0U;
    u32 mahcu_emask2 = 0U;
};

struct ObsScratch {
    KawaEntry kawa[4][32] = {};
    u8 kawa_len[4] = {};
    u8 kawa_ov_cnt[4][34] = {};
    u8 kawa_ov_aka[4] = {};
    FuuroSlot fuuro[4][4] = {};
    u8 fuuro_cnt[4] = {};
    u8 pon_slot[4][34] = {};
    u64 ankan_mask[4] = {};
    u64 pon_mask[4] = {};
    u8 tiles_seen[34] = {};
    u8 seen_at_3n1[34] = {};
    u8 dora_f_cur[34] = {};
    u8 dora_f_final[34] = {};
    u8 last_ted[4][2] = {};
    u8 rii_sute[4][2] = {};
    u8 doras_owned[4] = {};
    u8 riichi_decl_flag[4] = {};
    u8 akas_seen = 0U;
    u8 self_same_cycle_fur = 0U;
    u8 keep_sh_mask[34] = {};
    u8 next_sh_mask[34] = {};
    u8 uncond_tp_mask[34] = {};
    u8 sh_after_disc[34] = {};
    u8 int_kan[4][4] = {};
    u8 int_kan_n[4] = {};
    u8 int_cp[4][2] = {};
    u8 rii_pending[4] = {};
    ExtractedState ext{};
};

inline int decode_mortal_to_mahcu_single(const ExtractedState& e, int m_act) noexcept {
    if (m_act >= 0 && m_act < 37) {
        if (m_act == static_cast<int>(e.last_self_tsumo) &&
            pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionTsumogiri)) {
            return kActionTsumogiri;
        }
        if (pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, m_act)) {
            return m_act;
        }
        return pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionTsumogiri)
            ? kActionTsumogiri
            : m_act;
    }
    if (m_act == 38) {
        return pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionChiLRed)
            ? kActionChiLRed
            : (pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionChiL)
                   ? kActionChiL
                   : kActionPass);
    }
    if (m_act == 39) {
        return pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionChiMRed)
            ? kActionChiMRed
            : (pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionChiM)
                   ? kActionChiM
                   : kActionPass);
    }
    if (m_act == 40) {
        return pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionChiRRed)
            ? kActionChiRRed
            : (pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionChiR)
                   ? kActionChiR
                   : kActionPass);
    }
    if (m_act == 41) {
        return pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionPonRed)
            ? kActionPonRed
            : (pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionPon) ? kActionPon
                                                                                     : kActionPass);
    }
    if (m_act == 42) {
        if ((e.flags & kMfCanDaiminkan) != 0U) {
            return pmask_bit(e.mahcu_emask0, e.mahcu_emask1, e.mahcu_emask2, kActionOpenKan)
                ? kActionOpenKan
                : kActionPass;
        }
        if (e.kan_cand_mask != 0ULL) {
            return 37 + std::countr_zero(e.kan_cand_mask);
        }
        return kActionPass;
    }
    if (m_act == 43) {
        return ((e.flags & kMfCanTsumo) != 0U) ? kActionTsumo : kActionRon;
    }
    if (m_act == 44) {
        return kActionKyuushu;
    }
    return kActionPass;
}

inline void reset_obs_scratch(ObsScratch& sm) noexcept {
    std::memset(sm.tiles_seen, 0, sizeof(sm.tiles_seen));
    std::memset(sm.seen_at_3n1, 0, sizeof(sm.seen_at_3n1));
    std::memset(sm.dora_f_cur, 0, sizeof(sm.dora_f_cur));
    std::memset(sm.dora_f_final, 0, sizeof(sm.dora_f_final));
    std::memset(sm.keep_sh_mask, 0, sizeof(sm.keep_sh_mask));
    std::memset(sm.next_sh_mask, 0, sizeof(sm.next_sh_mask));
    std::memset(sm.uncond_tp_mask, 0, sizeof(sm.uncond_tp_mask));
    std::memset(sm.sh_after_disc, 15, sizeof(sm.sh_after_disc));
    std::memset(sm.kawa_ov_cnt, 0, sizeof(sm.kawa_ov_cnt));
    std::memset(sm.pon_slot, 0xFF, sizeof(sm.pon_slot));
    std::memset(sm.int_kan, 0, sizeof(sm.int_kan));
    for (int r = 0; r < 4; ++r) {
        sm.kawa_len[r] = 0U;
        sm.kawa_ov_aka[r] = 0U;
        sm.fuuro_cnt[r] = 0U;
        sm.ankan_mask[r] = 0ULL;
        sm.pon_mask[r] = 0ULL;
        sm.doras_owned[r] = 0U;
        sm.riichi_decl_flag[r] = 0U;
        sm.last_ted[r][0] = 0xFFU;
        sm.last_ted[r][1] = 0U;
        sm.rii_sute[r][0] = 0xFFU;
        sm.rii_sute[r][1] = 0U;
        sm.int_kan_n[r] = 0U;
        sm.int_cp[r][0] = 0xFFU;
        sm.int_cp[r][1] = 0xFFU;
        sm.rii_pending[r] = 0U;
    }
    sm.akas_seen = 0U;
    sm.self_same_cycle_fur = 0U;
    sm.ext = ExtractedState{};
}

inline void replay_history_into_scratch(
    const State& st,
    int self,
    int target,
    int n_dora,
    u64 self_cw,
    ObsScratch& sm,
    u8& self_real_disc_out
) noexcept {
    ExtractedState& e = sm.ext;
    for (int rel = 0; rel < static_cast<int>(e.oya_rel); ++rel) {
        sm.kawa[rel][sm.kawa_len[rel]++] = KawaEntry{};
    }

    int dora_rev = 0;
    auto reveal_next_dora = [&]() noexcept {
        if (dora_rev < n_dora && e.dora_ind[dora_rev] < 37U) {
            const int di = static_cast<int>(e.dora_ind[dora_rev++]);
            const int df = to_tile_type(di);
            ++sm.tiles_seen[df];
            if (di >= 34) {
                sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(di - 34));
            }
            ++sm.dora_f_cur[dora_next(df)];
        }
    };
    reveal_next_dora();

    const bool track_waits = (self_cw != 0ULL);
    bool pend_kan_dora = false;
    int last_disc_abs = -1;
    int last_disc_t37 = -1;
    int self_last_disc_step = -1;
    u8 self_real_disc = 0U;
    if (track_waits) {
        std::memcpy(sm.seen_at_3n1, sm.tiles_seen, 34U);
    }

    const int steps = std::min(static_cast<int>(st.round.round_step), kActionHistoryLength);
    for (int stp = 0; stp < steps; ++stp) {
        const int raw_p = static_cast<int>(st.round.action_history[0][stp]);
        if (raw_p < 0) {
            continue;
        }
        const int p = raw_p & 3;
        const int act = static_cast<int>(st.round.action_history[1][stp]) & 0x7F;
        const int tg = static_cast<int>(st.round.action_history[2][stp]);
        const int rel = (p - self + 4) & 3;

        if (act == kActionRiichi) {
            sm.rii_pending[p] = 1U;
            sm.riichi_decl_flag[rel] = 1U;
        } else if (act >= 0 && act < kTileTypesWithRed) {
            const int f = to_tile_type(act);
            const bool is_aka = (act >= 34);
            const bool is_ted = (tg == 0);
            const bool is_rii = (sm.rii_pending[p] != 0U);
            const bool is_dora = (sm.dora_f_cur[f] > 0U);
            sm.rii_pending[p] = 0U;

            if (sm.kawa_len[rel] < 32U) {
                KawaEntry ke{};
                ke.t37 = static_cast<u8>(act);
                ke.flags = static_cast<u8>(
                    1U | (is_aka ? 2U : 0U) | (is_dora ? 4U : 0U) | (is_ted ? 8U : 0U) |
                    (is_rii ? 16U : 0U)
                );
                ke.cp0 = sm.int_cp[rel][0];
                ke.cp1 = sm.int_cp[rel][1];
                ke.n_kan = sm.int_kan_n[rel];
                for (int k = 0; k < static_cast<int>(ke.n_kan) && k < 4; ++k) {
                    ke.kan[k] = sm.int_kan[rel][k];
                }
                sm.kawa[rel][sm.kawa_len[rel]++] = ke;
            }
            sm.int_cp[rel][0] = 0xFFU;
            sm.int_cp[rel][1] = 0xFFU;
            sm.int_kan_n[rel] = 0U;

            ++sm.kawa_ov_cnt[rel][f];
            if (is_aka) {
                sm.kawa_ov_aka[rel] |= static_cast<u8>(1U << static_cast<u32>(act - 34));
                sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(act - 34));
            }
            ++sm.tiles_seen[f];
            if (is_ted) {
                sm.last_ted[rel][0] = static_cast<u8>(act);
                sm.last_ted[rel][1] = is_dora ? 1U : 0U;
            }
            if (is_rii) {
                sm.rii_sute[rel][0] = static_cast<u8>(act);
                sm.rii_sute[rel][1] = is_dora ? 1U : 0U;
            }
            if (pend_kan_dora) {
                reveal_next_dora();
                pend_kan_dora = false;
            }
            last_disc_abs = p;
            last_disc_t37 = act;
            if (p == self) {
                ++self_real_disc;
                e.discarded_mask |= (1ULL << static_cast<u32>(f));
                self_last_disc_step = stp;
                if (track_waits) {
                    std::memcpy(sm.seen_at_3n1, sm.tiles_seen, 34U);
                }
            }
        } else if (
            act == kActionPon || act == kActionPonRed || act == kActionOpenKan || is_chi_action(act)
        ) {
            const int tgt_f = (last_disc_t37 >= 0) ? to_tile_type(last_disc_t37) : 0;
            const bool tgt_aka = (last_disc_t37 >= 34);
            if ((act == kActionPon || act == kActionPonRed || act == kActionOpenKan) &&
                last_disc_abs >= 0) {
                int idx = (last_disc_abs + 1) & 3;
                while (idx != p) {
                    const int r_pad = (idx - self + 4) & 3;
                    if (sm.kawa_len[r_pad] < 32U) {
                        sm.kawa[r_pad][sm.kawa_len[r_pad]++] = KawaEntry{};
                    }
                    idx = (idx + 1) & 3;
                }
            }
            FuuroSlot fs{};
            if (is_chi_action(act)) {
                const int ci = mahcu::chi_index(act);
                const int lo = tgt_f - ci;
                const bool red =
                    (act == kActionChiLRed || act == kActionChiMRed || act == kActionChiRRed);
                fs.n_tiles = 3U;
                fs.tiles[0] = static_cast<u8>(lo);
                fs.tiles[1] = static_cast<u8>(lo + 1);
                fs.tiles[2] = static_cast<u8>(lo + 2);
                fs.has_aka = (tgt_aka || red) ? 1U : 0U;
                u8 c0 = 0xFFU;
                u8 c1 = 0xFFU;
                for (int k = 0; k < 3; ++k) {
                    const int tf = lo + k;
                    if (tf == tgt_f) {
                        continue;
                    }
                    ++sm.tiles_seen[tf];
                    if (c0 == 0xFFU) {
                        c0 = static_cast<u8>(tf);
                    } else {
                        c1 = static_cast<u8>(tf);
                    }
                }
                if (red && lo <= 26) {
                    sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(lo / 9));
                }
                sm.int_cp[rel][0] = (c0 < c1) ? c0 : c1;
                sm.int_cp[rel][1] = (c0 < c1) ? c1 : c0;
            } else if (act == kActionPon || act == kActionPonRed) {
                const bool red = (act == kActionPonRed);
                fs.n_tiles = 3U;
                fs.tiles[0] = static_cast<u8>(tgt_f);
                fs.tiles[1] = static_cast<u8>(tgt_f);
                fs.tiles[2] = static_cast<u8>(tgt_f);
                fs.has_aka = (tgt_aka || red) ? 1U : 0U;
                sm.tiles_seen[tgt_f] = static_cast<u8>(sm.tiles_seen[tgt_f] + 2U);
                if (red && is_five_type(tgt_f)) {
                    sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                }
                sm.int_cp[rel][0] = static_cast<u8>(tgt_f);
                sm.int_cp[rel][1] = static_cast<u8>(tgt_f);
                sm.pon_mask[p] |= (1ULL << static_cast<u32>(tgt_f));
                sm.pon_slot[rel][tgt_f] = sm.fuuro_cnt[rel];
            } else {
                fs.n_tiles = 4U;
                for (int k = 0; k < 4; ++k) {
                    fs.tiles[k] = static_cast<u8>(tgt_f);
                }
                fs.has_aka = is_five_type(tgt_f) ? 1U : 0U;
                sm.tiles_seen[tgt_f] = static_cast<u8>(sm.tiles_seen[tgt_f] + 3U);
                if (is_five_type(tgt_f)) {
                    sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(tgt_f / 9));
                }
                if (sm.int_kan_n[rel] < 4U) {
                    sm.int_kan[rel][sm.int_kan_n[rel]++] = static_cast<u8>(tgt_f);
                }
                if (pend_kan_dora) {
                    reveal_next_dora();
                }
                pend_kan_dora = true;
            }
            if (sm.fuuro_cnt[rel] < 4U) {
                sm.fuuro[rel][sm.fuuro_cnt[rel]++] = fs;
            }
            if (p == self && act == kActionOpenKan) {
                self_last_disc_step = stp;
                if (track_waits) {
                    std::memcpy(sm.seen_at_3n1, sm.tiles_seen, 34U);
                }
            }
        } else if (is_self_kan_action(act)) {
            const int kf = act - kTileTypesWithRed;
            const bool is_kakan = ((sm.pon_mask[p] >> static_cast<u32>(kf)) & 1ULL) != 0ULL;
            if (sm.int_kan_n[rel] < 4U) {
                sm.int_kan[rel][sm.int_kan_n[rel]++] = static_cast<u8>(kf);
            }
            if (pend_kan_dora) {
                reveal_next_dora();
                pend_kan_dora = false;
            }
            if (is_kakan) {
                const u8 ps = sm.pon_slot[rel][kf];
                if (ps < 4U) {
                    sm.fuuro[rel][ps].tiles[3] = static_cast<u8>(kf);
                    sm.fuuro[rel][ps].n_tiles = 4U;
                    if (is_five_type(kf)) {
                        sm.fuuro[rel][ps].has_aka = 1U;
                        sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(kf / 9));
                    }
                }
                ++sm.tiles_seen[kf];
                pend_kan_dora = true;
            } else {
                sm.ankan_mask[rel] |= (1ULL << static_cast<u32>(kf));
                sm.tiles_seen[kf] = static_cast<u8>(sm.tiles_seen[kf] + 4U);
                if (is_five_type(kf)) {
                    sm.akas_seen |= static_cast<u8>(1U << static_cast<u32>(kf / 9));
                }
                reveal_next_dora();
            }
            if (p == self) {
                self_last_disc_step = stp;
                if (track_waits) {
                    std::memcpy(sm.seen_at_3n1, sm.tiles_seen, 34U);
                }
            }
        }
    }

    while (dora_rev < n_dora) {
        reveal_next_dora();
    }

    if (track_waits) {
        const int fur_end = (target >= 0 && steps > 0) ? (steps - 1) : steps;
        for (int stp = self_last_disc_step + 1; stp < fur_end; ++stp) {
            const int raw_p = static_cast<int>(st.round.action_history[0][stp]);
            if (raw_p < 0) {
                continue;
            }
            const int p = raw_p & 3;
            const int act = static_cast<int>(st.round.action_history[1][stp]) & 0x7F;
            if (p != self && act >= 0 && act < kTileTypesWithRed) {
                const int f = to_tile_type(act);
                if (((self_cw >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                    sm.self_same_cycle_fur = 1U;
                    break;
                }
            }
        }
    }
    self_real_disc_out = self_real_disc;
}
}  // namespace detail
}  // namespace hydra3::tpu_ext
