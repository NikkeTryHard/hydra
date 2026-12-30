#pragma once

namespace hydra3::tpu_ext {
inline int mortal_try_quick_eval(const mahcu::State& st, bool enable_quick_eval = true) noexcept {
    const int self = static_cast<int>(st.current_player) & 3;
    const int target = static_cast<int>(st.round.target);
    const int last_self_tsumo = (target < 0) ? static_cast<int>(st.round.last_draw) : -1;

    mahcu::u64 disc_aka = 0ULL;
    for (int t = 0; t < 37; ++t) {
        if (st.legal_action_mask[t] != 0U) {
            disc_aka |= (1ULL << static_cast<mahcu::u32>(t));
        }
    }
    if (st.legal_action_mask[mahcu::kActionTsumogiri] != 0U && last_self_tsumo >= 0) {
        disc_aka |= (1ULL << static_cast<mahcu::u32>(last_self_tsumo));
    }
    for (int s = 0; s < 3; ++s) {
        const int f5 = s * 9 + 4;
        if (st.players.hand_with_red[self][34 + s] > 0 && st.players.hand[self][f5] == 1) {
            disc_aka &= ~(1ULL << static_cast<mahcu::u32>(f5));
        }
    }

    const bool can_disc = (disc_aka != 0ULL);
    const bool is_non_dec = (st.legal_action_mask[mahcu::kActionDummy] != 0U) ||
        (!can_disc && st.legal_action_mask[mahcu::kActionKyuushu] != 0U);
    if (is_non_dec) {
        return (st.legal_action_mask[mahcu::kActionDummy] != 0U) ? mahcu::kActionDummy
                                                                 : mahcu::kActionKyuushu;
    }

    if (!enable_quick_eval || !can_disc || std::popcount(disc_aka) != 1) {
        return -1;
    }
    if (st.legal_action_mask[mahcu::kActionRiichi] != 0U ||
        st.legal_action_mask[mahcu::kActionTsumo] != 0U ||
        st.legal_action_mask[mahcu::kActionKyuushu] != 0U) {
        return -1;
    }
    for (int f = 0; f < 34; ++f) {
        if (st.legal_action_mask[37 + f] != 0U) {
            return -1;
        }
    }

    const int only_t = std::countr_zero(disc_aka);
    if (only_t == last_self_tsumo && st.legal_action_mask[mahcu::kActionTsumogiri] != 0U) {
        return mahcu::kActionTsumogiri;
    }
    if (st.legal_action_mask[only_t] != 0U) {
        return only_t;
    }
    return (st.legal_action_mask[mahcu::kActionTsumogiri] != 0U) ? mahcu::kActionTsumogiri : only_t;
}

inline MortalDecodeResult mortal_decode_pass1(
    const mahcu::State& st,
    const float* q46,
    const std::uint8_t* mask46,
    bool enable_agari_guard = true,
    const mahcu::Tables* tables = nullptr
) noexcept {
    MortalDecodeResult res{};
    if (q46 == nullptr || mask46 == nullptr) {
        res.mahcu_action = mahcu::kActionPass;
        return res;
    }

    int m_act = -1;
    float best_q = -std::numeric_limits<float>::infinity();
    for (int k = 0; k < kMortalActSpace; ++k) {
        if (mask46[k] != 0U) {
            if (m_act < 0 || q46[k] > best_q) {
                best_q = q46[k];
                m_act = k;
            }
        }
    }
    if (m_act < 0) {
        m_act = 45;
    }

    const int self = static_cast<int>(st.current_player) & 3;
    const int dealer = static_cast<int>(st.round.dealer) & 3;
    const int last_self_tsumo = (st.round.target < 0) ? static_cast<int>(st.round.last_draw) : -1;

    if (m_act == 43 && enable_agari_guard) {
        const bool is_all_last = (static_cast<int>(st.round.round) >= 7);
        const bool is_oya = (dealer == self);
        if (is_all_last && !is_oya) {
            int rk = 0;
            const mahcu::i32 s0 = st.round.score[self];
            const mahcu::i8 iw0 = st.round.init_wind[self];
            for (int rel = 1; rel < 4; ++rel) {
                const int ap = (self + rel) & 3;
                if (st.round.score[ap] > s0 ||
                    (st.round.score[ap] == s0 && st.round.init_wind[ap] < iw0)) {
                    ++rk;
                }
            }
            if (rk >= 3) {
                detail::ObsScratch sm{};
                detail::extract_mortal_state(st, tables, false, false, sm, nullptr);
                if (!detail::eval_rule_based_agari(st, sm.ext, tables)) {
                    int alt_act = -1;
                    float alt_q = -std::numeric_limits<float>::infinity();
                    for (int k = 0; k < kMortalActSpace; ++k) {
                        if (k == 43 || mask46[k] == 0U) {
                            continue;
                        }
                        if (alt_act < 0 || q46[k] > alt_q) {
                            alt_q = q46[k];
                            alt_act = k;
                        }
                    }
                    m_act = (alt_act >= 0) ? alt_act : 45;
                }
            }
        }
    }

    if (m_act == 37) {
        detail::ExtractedState e{};
        detail::pack_player_swar_hand(st, self, e.hm, e.hp, e.hs, e.hz);
        const int mc_self = static_cast<int>((e.hz >> 24U) & 7U);
        e.len_div3 = static_cast<mahcu::u8>((mc_self <= 4) ? (4 - mc_self) : 0);
        mahcu::u64 disc_aka = 0ULL;
        for (int t = 0; t < 37; ++t) {
            if (st.legal_action_mask[t] != 0U) {
                disc_aka |= (1ULL << static_cast<mahcu::u32>(t));
            }
        }
        if (st.legal_action_mask[mahcu::kActionTsumogiri] != 0U && last_self_tsumo >= 0) {
            disc_aka |= (1ULL << static_cast<mahcu::u32>(last_self_tsumo));
        }
        for (int s = 0; s < 3; ++s) {
            const int f5 = s * 9 + 4;
            if (((e.hz >> static_cast<mahcu::u32>(21 + s)) & 1U) != 0U &&
                detail::swar_cnt(e.hm, e.hp, e.hs, e.hz, f5) == 1) {
                disc_aka &= ~(1ULL << static_cast<mahcu::u32>(f5));
            }
        }
        e.discard_cand_aka_mask = disc_aka;
        const mahcu::u64 rm = detail::compute_riichi_discard_mask(e, tables);
        const int rcnt = std::popcount(rm);
        if (rcnt <= 1) {
            const int d = (rcnt == 1) ? std::countr_zero(rm) : 0;
            res.mahcu_action = (d == last_self_tsumo) ? mahcu::kActionRiichiTsumogiri
                                                      : (mahcu::kActionRiichiDiscardFirst + d);
        } else {
            res.mahcu_action = -1;
            res.needs_step2_riichi = true;
        }
        return res;
    }

    if (m_act == 42) {
        if (st.players.legal_action_mask[self][mahcu::kActionOpenKan] != 0U) {
            res.mahcu_action = (st.legal_action_mask[mahcu::kActionOpenKan] != 0U)
                ? mahcu::kActionOpenKan
                : mahcu::kActionPass;
            return res;
        }
        mahcu::u64 kan_m = 0ULL;
        for (int f = 0; f < 34; ++f) {
            if (st.legal_action_mask[37 + f] != 0U) {
                kan_m |= (1ULL << static_cast<mahcu::u32>(f));
            }
        }
        if (std::popcount(kan_m) > 1) {
            res.mahcu_action = -1;
            res.needs_pass2_kan = true;
            return res;
        }
        res.mahcu_action = (kan_m != 0ULL) ? (37 + std::countr_zero(kan_m)) : mahcu::kActionPass;
        return res;
    }

    if (m_act >= 0 && m_act < 37) {
        if (m_act == last_self_tsumo && st.legal_action_mask[mahcu::kActionTsumogiri] != 0U) {
            res.mahcu_action = mahcu::kActionTsumogiri;
        } else if (st.legal_action_mask[m_act] != 0U) {
            res.mahcu_action = m_act;
        } else {
            res.mahcu_action = (st.legal_action_mask[mahcu::kActionTsumogiri] != 0U)
                ? mahcu::kActionTsumogiri
                : m_act;
        }
        return res;
    }
    if (m_act == 38) {
        res.mahcu_action = (st.legal_action_mask[mahcu::kActionChiLRed] != 0U)
            ? mahcu::kActionChiLRed
            : ((st.legal_action_mask[mahcu::kActionChiL] != 0U) ? mahcu::kActionChiL
                                                                : mahcu::kActionPass);
        return res;
    }
    if (m_act == 39) {
        res.mahcu_action = (st.legal_action_mask[mahcu::kActionChiMRed] != 0U)
            ? mahcu::kActionChiMRed
            : ((st.legal_action_mask[mahcu::kActionChiM] != 0U) ? mahcu::kActionChiM
                                                                : mahcu::kActionPass);
        return res;
    }
    if (m_act == 40) {
        res.mahcu_action = (st.legal_action_mask[mahcu::kActionChiRRed] != 0U)
            ? mahcu::kActionChiRRed
            : ((st.legal_action_mask[mahcu::kActionChiR] != 0U) ? mahcu::kActionChiR
                                                                : mahcu::kActionPass);
        return res;
    }
    if (m_act == 41) {
        res.mahcu_action = (st.legal_action_mask[mahcu::kActionPonRed] != 0U)
            ? mahcu::kActionPonRed
            : ((st.legal_action_mask[mahcu::kActionPon] != 0U) ? mahcu::kActionPon
                                                               : mahcu::kActionPass);
        return res;
    }
    if (m_act == 43) {
        res.mahcu_action = (st.legal_action_mask[mahcu::kActionTsumo] != 0U) ? mahcu::kActionTsumo
                                                                             : mahcu::kActionRon;
        return res;
    }
    if (m_act == 44) {
        res.mahcu_action = mahcu::kActionKyuushu;
        return res;
    }
    res.mahcu_action = mahcu::kActionPass;
    return res;
}

inline int mortal_decode_pass2_kan(
    const mahcu::State& st,
    const float* q46,
    const std::uint8_t* mask46
) noexcept {
    int best_f = -1;
    float best_q = -std::numeric_limits<float>::infinity();
    if (q46 != nullptr && mask46 != nullptr) {
        for (int f = 0; f < 34; ++f) {
            if (mask46[f] != 0U) {
                if (best_f < 0 || q46[f] > best_q) {
                    best_q = q46[f];
                    best_f = f;
                }
            }
        }
    }
    if (best_f < 0) {
        for (int f = 0; f < 34; ++f) {
            if (st.legal_action_mask[37 + f] != 0U) {
                best_f = f;
                break;
            }
        }
    }
    return (best_f >= 0) ? (37 + best_f) : mahcu::kActionPass;
}

inline int mortal_decode_step2_riichi(
    const mahcu::State& st,
    const float* q46,
    const std::uint8_t* mask46
) noexcept {
    int best_t = -1;
    float best_q = -std::numeric_limits<float>::infinity();
    if (q46 != nullptr && mask46 != nullptr) {
        for (int t = 0; t < 37; ++t) {
            if (mask46[t] != 0U) {
                if (best_t < 0 || q46[t] > best_q) {
                    best_q = q46[t];
                    best_t = t;
                }
            }
        }
    }
    if (best_t < 0) {
        best_t = 0;
    }
    const int last_self_tsumo = (st.round.target < 0) ? static_cast<int>(st.round.last_draw) : -1;
    return (best_t == last_self_tsumo) ? mahcu::kActionRiichiTsumogiri
                                       : (mahcu::kActionRiichiDiscardFirst + best_t);
}

// Shared O(n) quick-eval compaction + 4-bucket LPT ordering (early-game cur_sh==3 hands first)
// while preserving deterministic active_lanes slot order in out_nn_lanes[0..n_nn-1].
inline int mortal_compact_and_lpt_order(
    const mahcu::State* states,
    const int* active_lanes,
    int n_active,
    bool enable_quick_eval,
    int* out_nn_lanes,
    int* out_quick_actions,
    std::vector<std::uint8_t>& bucket_tag_scratch,
    std::vector<int>& work_order_out
) noexcept {
    if (n_active <= 0) {
        work_order_out.clear();
        return 0;
    }
    int n_nn = 0;
    int bucket_cnt[4] = {0, 0, 0, 0};
    bucket_tag_scratch.resize(static_cast<std::size_t>(n_active));

    for (int i = 0; i < n_active; ++i) {
        const int g = active_lanes[i];
        const int qa = mortal_try_quick_eval(states[g], enable_quick_eval);
        if (qa >= 0) {
            if (out_quick_actions != nullptr) {
                out_quick_actions[i] = qa;
            }
        } else {
            if (out_quick_actions != nullptr) {
                out_quick_actions[i] = -1;
            }
            const int slot = n_nn++;
            out_nn_lanes[slot] = g;
            const mahcu::State& st = states[g];
            const int self = static_cast<int>(st.current_player) & 3;
            const bool is_disc = (st.round.target < 0);
            const bool is_rii = st.players.riichi[self];
            const int tl = mahcu::clamp_int(
                static_cast<int>(st.round.next_deck_ix) - static_cast<int>(st.round.last_deck_ix) +
                    1,
                0,
                70
            );
            std::uint8_t b = 3U;
            if (is_disc && !is_rii) {
                b = (tl >= 48) ? 0U : ((tl >= 24) ? 1U : 2U);
            }
            bucket_tag_scratch[static_cast<std::size_t>(slot)] = b;
            ++bucket_cnt[b];
        }
    }

    if (n_nn == 0) {
        work_order_out.clear();
        return 0;
    }

    int off[4] = {
        0,
        bucket_cnt[0],
        bucket_cnt[0] + bucket_cnt[1],
        bucket_cnt[0] + bucket_cnt[1] + bucket_cnt[2],
    };
    work_order_out.resize(static_cast<std::size_t>(n_nn));
    for (int slot = 0; slot < n_nn; ++slot) {
        const int b = static_cast<int>(bucket_tag_scratch[static_cast<std::size_t>(slot)]);
        work_order_out[static_cast<std::size_t>(off[b]++)] = slot;
    }
    return n_nn;
}
}  // namespace hydra3::tpu_ext
