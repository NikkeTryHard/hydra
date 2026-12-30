
#pragma once

namespace mahcu {

// Extracts strictly public compact event stream PublicEventV72[<=kMaxEv] from state.
// Reconstructed in deterministic round-turn order from rivers, melds, and kan-dora reveals.
// Preserves index 0 (initial dora indicator) and slides 1..kMaxEv-1 on overflow.
// NEVER emits PASS_call events. Returns event count in [0, kMaxEv].
template <int kMaxEv>
MAHCU_HD inline int encode_public_events_impl(
    const State& state,
    PublicEventV72* out_events
) noexcept {
    static_assert(kMaxEv > 1, "kMaxEv must be > 1");
    std::memset(out_events, 0, sizeof(PublicEventV72) * static_cast<std::size_t>(kMaxEv));
    const int actor = static_cast<int>(state.current_player);
    int n_ev = 0;
    auto push = [&](PublicEventV72 ev) {
        if (n_ev < kMaxEv) {
            out_events[n_ev++] = ev;
        } else {
            for (int k = 1; k + 1 < kMaxEv; ++k) {
                out_events[k] = out_events[k + 1];
            }
            out_events[kMaxEv - 1] = ev;
        }
    };

    const int n_dora =
        clamp_int(1 + static_cast<int>(state.round.n_kan_doras), 1, kMaxDoraIndicators);
    const int rstep = clamp_int(static_cast<int>(state.round.round_step), 0, kActionHistoryLength);

    if (rstep > 0) {
        if (n_dora > 0 && state.round.dora_indicators[0] >= 0 &&
            state.round.dora_indicators[0] < kTileTypesWithRed) {
            push(
                v72_detail::make_pub_event(
                    0U,
                    kPubEvDoraReveal,
                    static_cast<u32>(state.round.dora_indicators[0]),
                    0U,
                    0U,
                    0U
                )
            );
        }
        int dora_emitted = 1;
        int m_idx[kPlayers] = {0, 0, 0, 0};
        u32 any_rii = 0U;
        int disc_cnt = 0;
        bool pending_kan_dora = false;
        for (int stp = 0; stp < rstep; ++stp) {
            const int p = static_cast<int>(state.round.action_history[0][stp]) & 3;
            const int act = static_cast<int>(state.round.action_history[1][stp]) & 0x7F;
            const int tg = static_cast<int>(state.round.action_history[2][stp]);
            const u32 rel = static_cast<u32>((p - actor + kPlayers) & 3);
            const u32 tb = static_cast<u32>(clamp_int(disc_cnt / 12, 0, 7));
            if (act >= 0 && act < kTileTypesWithRed) {
                const u32 kd = (tg == 1) ? kPubEvDiscTsumo : kPubEvDiscTed;
                push(v72_detail::make_pub_event(rel, kd, static_cast<u32>(act), any_rii, tb, 0U));
                ++disc_cnt;
                if (pending_kan_dora && dora_emitted < n_dora) {
                    const int di = static_cast<int>(state.round.dora_indicators[dora_emitted++]);
                    if (di >= 0 && di < kTileTypesWithRed) {
                        push(
                            v72_detail::make_pub_event(
                                0U,
                                kPubEvDoraReveal,
                                static_cast<u32>(di),
                                any_rii,
                                tb,
                                0U
                            )
                        );
                    }
                    pending_kan_dora = false;
                }
            } else if (act == kActionRiichi) {
                u32 decl_t = 0U;
                if (stp + 1 < rstep) {
                    const int np = static_cast<int>(state.round.action_history[0][stp + 1]) & 3;
                    const int nact =
                        static_cast<int>(state.round.action_history[1][stp + 1]) & 0x7F;
                    if (np == p && nact >= 0 && nact < kTileTypesWithRed) {
                        decl_t = static_cast<u32>(nact);
                    }
                }
                push(v72_detail::make_pub_event(rel, kPubEvRiichi, decl_t, any_rii, tb, 0U));
                any_rii = 1U;
            } else if (is_self_kan_action(act) || (act >= kActionPon && act <= kActionChiRRed)) {
                u32 kd = kPubEvPon;
                u32 t37 = 0U;
                u32 lo = 0U;
                bool is_kakan_upgrade = false;
                if (is_self_kan_action(act)) {
                    const int kf = act - kTileTypesWithRed;
                    const int mc = static_cast<int>(state.players.meld_counts[p]);
                    const int scan_lim = (m_idx[p] < mc) ? m_idx[p] : mc;
                    for (int sm = 0; sm < scan_lim && sm < kMaxMelds; ++sm) {
                        const u16 prev_mw = state.players.melds[p][sm];
                        if (meld_is_added_kan(prev_mw) && meld_target_type(prev_mw) == kf) {
                            is_kakan_upgrade = true;
                            kd = kPubEvKakan;
                            t37 = static_cast<u32>(kf);
                            lo = static_cast<u32>(kf);
                            break;
                        }
                    }
                }
                if (!is_kakan_upgrade) {
                    if (m_idx[p] < static_cast<int>(state.players.meld_counts[p]) &&
                        m_idx[p] < kMaxMelds) {
                        const u16 mw = state.players.melds[p][m_idx[p]++];
                        if (!meld_is_empty(mw)) {
                            const int tf = meld_target_type(mw);
                            t37 = static_cast<u32>(meld_target_tile(mw));
                            lo = static_cast<u32>(tf);
                            if (meld_is_chi(mw)) {
                                kd = kPubEvChi;
                                lo = static_cast<u32>(
                                    clamp_int(tf - chi_index(meld_action(mw)), 0, 33)
                                );
                            } else if (meld_is_closed_kan(mw)) {
                                kd = kPubEvAnkan;
                            } else if (meld_is_added_kan(mw)) {
                                // Meld was upgraded in-place by a later Kakan; emit Pon at Pon step.
                                kd = (act == kActionPon || act == kActionPonRed) ? kPubEvPon
                                                                                 : kPubEvKakan;
                            } else if (meld_is_kan(mw)) {
                                kd = kPubEvDaiminkan;
                            }
                        }
                    } else if (is_self_kan_action(act)) {
                        kd = kPubEvAnkan;
                        t37 = static_cast<u32>(act - kTileTypesWithRed);
                        lo = t37;
                    } else if (act == kActionOpenKan) {
                        kd = kPubEvDaiminkan;
                    } else if (is_chi_action(act)) {
                        kd = kPubEvChi;
                    }
                }
                push(v72_detail::make_pub_event(rel, kd, t37, any_rii, tb, lo));
                if (kd == kPubEvAnkan) {
                    if (dora_emitted < n_dora) {
                        const int di =
                            static_cast<int>(state.round.dora_indicators[dora_emitted++]);
                        if (di >= 0 && di < kTileTypesWithRed) {
                            push(
                                v72_detail::make_pub_event(
                                    0U,
                                    kPubEvDoraReveal,
                                    static_cast<u32>(di),
                                    any_rii,
                                    tb,
                                    0U
                                )
                            );
                        }
                    }
                } else if (kd == kPubEvKakan || kd == kPubEvDaiminkan) {
                    pending_kan_dora = true;
                }
            }
        }
        while (dora_emitted < n_dora) {
            const int di = static_cast<int>(state.round.dora_indicators[dora_emitted++]);
            if (di >= 0 && di < kTileTypesWithRed) {
                const u32 tb = static_cast<u32>(clamp_int(disc_cnt / 12, 0, 7));
                push(
                    v72_detail::make_pub_event(
                        0U,
                        kPubEvDoraReveal,
                        static_cast<u32>(di),
                        any_rii,
                        tb,
                        0U
                    )
                );
            }
        }
        return n_ev;
    }

    // Fallback for synthetic test States constructed without action_history.
    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(state.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            push(
                v72_detail::make_pub_event(0U, kPubEvDoraReveal, static_cast<u32>(di), 0U, 0U, 0U)
            );
        }
    }

    // Interleave players' public rivers by turn slot (0..max_dc-1) from dealer order.
    const int dealer = static_cast<int>(state.round.dealer);
    int max_dc = 0;
    for (int p = 0; p < kPlayers; ++p) {
        const int dc = static_cast<int>(state.players.discard_counts[p]);
        if (dc > max_dc) {
            max_dc = dc;
        }
    }
    u32 any_rii = 0U;
    for (int s = 0; s < max_dc && s < kMaxRiverTiles; ++s) {
        const u32 tb = static_cast<u32>(clamp_int(s / 3, 0, 7));
        for (int off = 0; off < kPlayers; ++off) {
            const int p = (dealer + off) % kPlayers;
            if (s >= static_cast<int>(state.players.discard_counts[p])) {
                continue;
            }
            const u16 rv = state.players.river[p][s];
            const int tile = river_tile(rv);
            if (tile < 0) {
                continue;
            }
            const u32 rel = static_cast<u32>((p - actor + kPlayers) % kPlayers);
            if (river_is_riichi(rv)) {
                push(
                    v72_detail::make_pub_event(
                        rel,
                        kPubEvRiichi,
                        static_cast<u32>(tile),
                        any_rii,
                        tb,
                        0U
                    )
                );
                any_rii = 1U;
            }
            const u32 kind = river_is_tsumogiri(rv) ? kPubEvDiscTsumo : kPubEvDiscTed;
            push(v72_detail::make_pub_event(rel, kind, static_cast<u32>(tile), any_rii, tb, 0U));
        }
    }

    // Append public melds (Chi/Pon/Kan) if buffer space remains.
    for (int off = 0; off < kPlayers; ++off) {
        const int p = (dealer + off) % kPlayers;
        const u32 rel = static_cast<u32>((p - actor + kPlayers) % kPlayers);
        const int mc = static_cast<int>(state.players.meld_counts[p]);
        for (int m = 0; m < mc && m < kMaxMelds; ++m) {
            const u16 mw = state.players.melds[p][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            const int tf = meld_target_type(mw);
            const u32 t37 = static_cast<u32>(meld_target_tile(mw));
            u32 kind = kPubEvPon;
            u32 lo = static_cast<u32>(tf);
            if (meld_is_chi(mw)) {
                kind = kPubEvChi;
                lo = static_cast<u32>(clamp_int(tf - chi_index(meld_action(mw)), 0, 33));
            } else if (meld_is_closed_kan(mw)) {
                kind = kPubEvAnkan;
            } else if (meld_is_added_kan(mw)) {
                kind = kPubEvKakan;
            } else if (meld_is_kan(mw)) {
                kind = kPubEvDaiminkan;
            }
            push(v72_detail::make_pub_event(rel, kind, t37, any_rii, 7U, lo));
        }
    }
    return n_ev;
}

MAHCU_HD inline int encode_public_events_v72(
    const State& state,
    PublicEventV72 out_events[kMaxEventsV72]
) noexcept {
    return encode_public_events_impl<kMaxEventsV72>(state, out_events);
}

MAHCU_HD inline int encode_public_events_v73(
    const State& state,
    PublicEventV72 out_events[kMaxEventsV73]
) noexcept {
    return encode_public_events_impl<kMaxEventsV73>(state, out_events);
}

}  // namespace mahcu
