#include "tests/mahcu_tpu_host/host_tests.hpp"

namespace hydra3_tpu_tests::mahcu_tpu_host {

int p_face(int f, const int pi[3]) {
    return (f >= 0 && f < 27) ? (pi[f / 9] * 9 + (f % 9)) : f;
}

int p_t37(int t, const int pi[3]) {
    if (t >= 0 && t < 27) {
        return p_face(t, pi);
    }
    if (t >= 34 && t < 37) {
        return 34 + pi[t - 34];
    }
    return t;
}

int p_act(int a, const int pi[3]) {
    if (a >= 0 && a < 37) {
        return p_t37(a, pi);
    }
    if (a >= 37 && a < 71) {
        return 37 + p_face(a - 37, pi);
    }
    if (a >= 87 && a < 124) {
        return 87 + p_t37(a - 87, pi);
    }
    return a;
}

u16 p_meld(u16 mw, const int pi[3]) {
    if (meld_is_empty(mw)) {
        return mw;
    }
    const int act = meld_action(mw);
    const int tgt = meld_target_tile(mw);
    const int src = meld_src(mw);
    return meld_make(p_act(act, pi), p_t37(tgt, pi), src);
}

u16 p_river(u16 rv, const int pi[3]) {
    if (rv == kEmptyRiver) {
        return rv;
    }
    const int t = static_cast<int>(rv & kRiverTileMask);
    return static_cast<u16>((rv & ~kRiverTileMask) | static_cast<u16>(p_t37(t, pi)));
}

State perm_state_full(const State& src, const int pi[3]) {
    State dst = src;
    std::memset(dst.legal_action_mask, 0, sizeof(dst.legal_action_mask));
    for (int a = 0; a < kMaxActions; ++a) {
        if (src.legal_action_mask[a] != 0U) {
            dst.legal_action_mask[p_act(a, pi)] = src.legal_action_mask[a];
        }
    }
    for (int p = 0; p < kPlayers; ++p) {
        i8 h37[kTileTypesWithRed] = {};
        for (int t = 0; t < kTileTypesWithRed; ++t) {
            h37[p_t37(t, pi)] = src.players.hand_with_red[p][t];
        }
        set_player_hand(dst.players, p, h37);
        std::memset(dst.players.legal_action_mask[p], 0, kMaxActions);
        for (int a = 0; a < kMaxActions; ++a) {
            if (src.players.legal_action_mask[p][a] != 0U) {
                dst.players.legal_action_mask[p][p_act(a, pi)] =
                    src.players.legal_action_mask[p][a];
            }
        }
        for (int f = 0; f < kTileTypes; ++f) {
            dst.players.can_win[p][p_face(f, pi)] = src.players.can_win[p][f];
            dst.players.pon[p][p_face(f, pi)] = src.players.pon[p][f];
        }
        for (int m = 0; m < kMaxMelds; ++m) {
            dst.players.melds[p][m] = p_meld(src.players.melds[p][m], pi);
        }
        for (int s = 0; s < kMaxRiverTiles; ++s) {
            dst.players.river[p][s] = p_river(src.players.river[p][s], pi);
        }
    }
    const int rstep = std::min<int>(src.round.round_step, kActionHistoryLength);
    for (int hi = 0; hi < rstep; ++hi) {
        if (src.round.action_history[0][hi] >= 0) {
            const int ea = static_cast<int>(src.round.action_history[1][hi]) & 0x7F;
            dst.round.action_history[1][hi] = static_cast<i8>(p_act(ea, pi));
        }
    }
    for (int ix = 0; ix < kPhysicalTiles; ++ix) {
        const int t = static_cast<int>(src.round.deck[ix]);
        if (t >= 0 && t < kTileTypesWithRed) {
            dst.round.deck[ix] = static_cast<i8>(p_t37(t, pi));
        }
    }
    if (src.round.last_draw >= 0 && src.round.last_draw < kTileTypesWithRed) {
        dst.round.last_draw = static_cast<i8>(p_t37(src.round.last_draw, pi));
    }
    if (src.round.target >= 0 && src.round.target < kTileTypesWithRed) {
        dst.round.target = static_cast<i8>(p_t37(src.round.target, pi));
    }
    for (int d = 0; d < kMaxDoraIndicators; ++d) {
        if (src.round.dora_indicators[d] >= 0 && src.round.dora_indicators[d] < kTileTypesWithRed) {
            dst.round.dora_indicators[d] = static_cast<i8>(p_t37(src.round.dora_indicators[d], pi));
        }
        if (src.round.ura_dora_indicators[d] >= 0 &&
            src.round.ura_dora_indicators[d] < kTileTypesWithRed) {
            dst.round.ura_dora_indicators[d] =
                static_cast<i8>(p_t37(src.round.ura_dora_indicators[d], pi));
        }
    }
    return dst;
}

void sanitize_s3_tok_pub(std::vector<u16>& tok) {
    constexpr u16 kHalfBf = 0x3F00U;
    for (int f = 0; f < 27; ++f) {
        tok[static_cast<std::size_t>(f * kTpuTokenWidthV72 + 95)] = 0U;
    }
    for (int rel = 0; rel < 4; ++rel) {
        u16* const r = tok.data() + static_cast<std::size_t>((34 + rel) * kTpuTokenWidthV72);
        float vals[3] = {
            v72_detail::bf16_bits_to_float(r[45]),
            v72_detail::bf16_bits_to_float(r[46]),
            v72_detail::bf16_bits_to_float(r[47]),
        };
        std::sort(vals, vals + 3);
        r[45] = token_wire_detail::float_to_bfloat16_bits(vals[0]);
        r[46] = token_wire_detail::float_to_bfloat16_bits(vals[1]);
        r[47] = token_wire_detail::float_to_bfloat16_bits(vals[2]);
        for (int m = 0; m < kMaxMelds; ++m) {
            const int mk_col = 65 + m * 6;
            const int ms_col = 66 + m * 6;
            if (v72_detail::bf16_bits_to_float(r[mk_col]) > 0.0F) {
                const int s_idx = clamp_int(
                    static_cast<int>(std::rint(v72_detail::bf16_bits_to_float(r[ms_col]) * 3.0F)),
                    0,
                    3
                );
                if (s_idx < 3) {
                    r[ms_col] = kHalfBf;
                }
            }
        }
    }
}

u32 perm_pub_event(u32 w, const int pi[3]) {
    const u32 kind = (w >> 2U) & 0xFU;
    u32 t37 = (w >> 6U) & 0x3FU;
    u32 mlo = (w >> 16U) & 0x3FU;
    if (kind >= 1U && kind <= 9U && t37 < 37U) {
        t37 = static_cast<u32>(p_t37(static_cast<int>(t37), pi));
    }
    if (kind >= 3U && kind <= 7U && mlo < 34U) {
        mlo = static_cast<u32>(p_face(static_cast<int>(mlo), pi));
    }
    return (w & ~((0x3FU << 6U) | (0x3FU << 16U))) | (t37 << 6U) | (mlo << 16U);
}

void make_syn_hand(State& st, int p, const std::vector<int>& tiles) {
    i8 h[kTileTypesWithRed] = {};
    for (int t : tiles) {
        ++h[t];
    }
    set_player_hand(st.players, p, h);
}

void init_syn_claim(State& st, int tgt, int lp, int dora_ind, int act) {
    reset_state(st);
    st.current_player = 0;
    st.round.dealer = 0;
    st.round.last_player = static_cast<i8>(lp);
    st.round.target = static_cast<i8>(tgt);
    st.round.dora_indicators[0] = static_cast<i8>(dora_ind);
    st.round.next_deck_ix = kDeadWallTiles + 40;
    st.players.river[lp][0] = river_pack_discard(tgt, false, false);
    st.players.discard_counts[lp] = 1;
    st.legal_action_mask[act] = 1U;
    st.legal_action_mask[kActionPass] = 1U;
    st.players.legal_action_mask[0][act] = 1U;
    st.players.legal_action_mask[0][kActionPass] = 1U;
    for (int ix = 0; ix < kPhysicalTiles; ++ix) {
        st.round.deck[ix] = static_cast<i8>(ix % 34);
    }
}

void harvest_s3_live_states(const std::string& tables_dir, std::vector<State>& s3_states) {
    {
        constexpr int BS3 = 96;
        MahCuTpuPool s3pool(
            tables_dir,
            BS3,
            1,
            8,
            20263232ULL,
            0,
            16,
            true,
            1,
            true,
            false,
            kWireVersionV73
        );
        s3pool.reset_cohort(0, false, true);
        const auto& sbf = s3pool.buffers(0);
        std::vector<i32> acts(BS3, 0);
        for (int step = 0; step < 260 && s3_states.size() < 197U; ++step) {
            for (int g = 0; g < BS3 && s3_states.size() < 197U; ++g) {
                const State& st = s3pool.state(0, g);
                if (!st.terminated && step >= 10 &&
                    (st.round.target >= 0 || ((step * 11 + g) % 19) == 0)) {
                    s3_states.push_back(st);
                }
            }
            for (int g = 0; g < BS3; ++g) {
                const int lc = sbf.legal_counts.ptr[g];
                const i32* cids = sbf.cand_action_id_bk.ptr + static_cast<std::size_t>(g) * 32U;
                i32 pick = (lc > 0) ? cids[(step * 5 + g * 7) % lc] : 0;
                for (int i = 0; i < lc && i < 32; ++i) {
                    const i32 a = cids[i];
                    if ((a == kActionPon || a == kActionPonRed || is_chi_action(a) ||
                         is_fused_riichi_action(a)) &&
                        ((step + g + i) % 3) == 0) {
                        pick = a;
                        break;
                    }
                }
                acts[static_cast<std::size_t>(g)] = pick;
            }
            s3pool.step_and_encode(0, acts.data(), false, true, true, false, false);
        }
    }
}

RefRoute37 compute_ref_3opp_route(
    const CohortBuffers& bf_cur,
    const i32* seat_ptr,
    const i32* repl_ptr,
    const std::array<i32, 3>& def_pal,
    const int caps[4],
    std::vector<u8>& out_bid,
    std::vector<i32>& out_ss
) {
    std::vector<RefOppSlotCount37> dist;
    for (int g = 0; g < B37; ++g) {
        const i32* active =
            (repl_ptr != nullptr && bf_cur.term_done.ptr[g] != 0U) ? repl_ptr : seat_ptr;
        const int seat = static_cast<int>(bf_cur.actor_seat.ptr[g]) & 3;
        const i32 sk = active[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(seat)];
        out_ss[static_cast<std::size_t>(g)] = sk;
        if (sk == -1) {
            continue;
        }
        bool found = false;
        for (auto& e : dist) {
            if (e.sk == sk) {
                ++e.cnt;
                found = true;
                break;
            }
        }
        if (!found) {
            dist.push_back(RefOppSlotCount37{sk, 1});
        }
    }
    std::sort(
        dist.begin(),
        dist.end(),
        [](const RefOppSlotCount37& a, const RefOppSlotCount37& b) noexcept {
            return (a.cnt != b.cnt) ? (a.cnt > b.cnt) : (a.sk > b.sk);
        }
    );
    RefRoute37 r{};
    r.n_distinct = static_cast<int>(dist.size());
    r.b_slots = def_pal;
    if (r.n_distinct == 1) {
        r.b_slots = {dist[0].sk, dist[0].sk, dist[0].sk};
    } else if (r.n_distinct == 2) {
        r.b_slots = {dist[0].sk, dist[1].sk, dist[0].sk};
    } else if (r.n_distinct >= 3) {
        r.b_slots = {dist[0].sk, dist[1].sk, dist[2].sk};
    }
    int m0 = 0;
    for (int g = 0; g < B37; ++g) {
        const i32 sk = out_ss[static_cast<std::size_t>(g)];
        u8 bid = 0U;
        if (sk == -1) {
            ++r.counts[0];
            bid = 0U;
        } else if (r.n_distinct == 1) {
            const int bk = 1 + (m0 % 3);
            ++m0;
            if (r.counts[bk] < caps[bk]) {
                ++r.counts[bk];
                bid = static_cast<u8>(bk);
            } else {
                bid = 255U;
                ++r.n_strag;
            }
        } else if (r.n_distinct == 2) {
            if (sk == r.b_slots[0]) {
                const int bk = ((m0 & 1) == 0) ? 1 : 3;
                ++m0;
                if (r.counts[bk] < caps[bk]) {
                    ++r.counts[bk];
                    bid = static_cast<u8>(bk);
                } else {
                    bid = 255U;
                    ++r.n_strag;
                }
            } else {
                if (r.counts[2] < caps[2]) {
                    ++r.counts[2];
                    bid = 2U;
                } else {
                    bid = 255U;
                    ++r.n_strag;
                }
            }
        } else {
            int bk = -1;
            if (sk == r.b_slots[0]) {
                bk = 1;
            } else if (sk == r.b_slots[1]) {
                bk = 2;
            } else if (sk == r.b_slots[2]) {
                bk = 3;
            }
            if (bk > 0 && r.counts[bk] < caps[bk]) {
                ++r.counts[bk];
                bid = static_cast<u8>(bk);
            } else {
                bid = 255U;
                ++r.n_strag;
            }
        }
        out_bid[static_cast<std::size_t>(g)] = bid;
    }
    r.overflow = (r.counts[0] > caps[0]) || (r.counts[1] > caps[1]) || (r.counts[2] > caps[2]) ||
        (r.counts[3] > caps[3]);
    return r;
}

void fill_regime_slots(
    int regime,
    int cohort,
    std::vector<i32>& seat_slots,
    std::vector<i32>& repl_slots,
    std::vector<u8>& hmask
) {
    static constexpr i32 kRegD[4] = {1, 4, 8, 12};
    for (int g = 0; g < B37; ++g) {
        const int h = (g + cohort) & 3;
        const int rh = (h + 2) & 3;
        const std::size_t base = static_cast<std::size_t>(g) * 4U;
        i32 opp3[3] = {7, 7, 7};
        i32 ropp3[3] = {7, 7, 7};
        if (regime == 0) {
            // Regime A: 1 distinct opp slot (0::3, 1::3, 2::3 across buckets 1..3)
            opp3[0] = 7;
            opp3[1] = 7;
            opp3[2] = 7;
            ropp3[0] = 7;
            ropp3[1] = 7;
            ropp3[2] = 7;
        } else if (regime == 1) {
            // Regime B: 2 distinct opp slots (top0 splits 0::2, 1::2 across b1 & b3; top1 -> b2)
            opp3[0] = 3;
            opp3[1] = 5;
            opp3[2] = 3;
            ropp3[0] = 5;
            ropp3[1] = 3;
            ropp3[2] = 3;
        } else if (regime == 2) {
            // Regime C: 3 distinct opp slots (exact 1:1 mapping to buckets 1..3)
            opp3[0] = 2;
            opp3[1] = 6;
            opp3[2] = 9;
            ropp3[0] = 9;
            ropp3[1] = 2;
            ropp3[2] = 6;
        } else {
            // Regime D: 4 distinct opp slots (triggers n_strag > 0 straggler bucket 255)
            const int skip0 = (g + cohort) & 3;
            const int skip1 = (g + cohort + 1) & 3;
            int k0 = 0;
            int k1 = 0;
            for (int s = 0; s < 4; ++s) {
                if (s != skip0) {
                    opp3[k0++] = kRegD[s];
                }
                if (s != skip1) {
                    ropp3[k1++] = kRegD[s];
                }
            }
        }
        int oi = 0;
        int roi = 0;
        for (int p = 0; p < 4; ++p) {
            if (p == h) {
                seat_slots[base + static_cast<std::size_t>(p)] = -1;
                hmask[base + static_cast<std::size_t>(p)] = 1U;
            } else {
                seat_slots[base + static_cast<std::size_t>(p)] = opp3[oi++];
                hmask[base + static_cast<std::size_t>(p)] = 0U;
            }
            if (p == rh) {
                repl_slots[base + static_cast<std::size_t>(p)] = -1;
            } else {
                repl_slots[base + static_cast<std::size_t>(p)] = ropp3[roi++];
            }
        }
    }
}

}  // namespace hydra3_tpu_tests::mahcu_tpu_host
