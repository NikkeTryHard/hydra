#pragma once

#include "safebayes_collect.hpp"

namespace hydra3::tpu_host {

// Zero-branching Post-Riichi & optional Non-Riichi Last-Discard (t_last -> t)
// SafeBayes encoder: For every active opponent Riichi snapshot at declaration
// turn t_R (valid==1) — and optionally decision-triggered non-Riichi
// last-discard threats (valid==2 when include_last_disc==true) — reconstructs
// the exact pre-discard actor decision state for hypothesized hand h_o + d_t37
// (including exact kActionTsumo legality, post-Pon/Chi kuikae legality, and
// pre-discard furiten_by_discard) and encodes compact wire-v6/v7 tensors with
// precomputed per-(g, opp) public events (64x-192x less event work).
inline SafeBayesRiichiBatchResult encode_safebayes_riichi_batch(
    BeliefSearchPool& sp,
    const State* roots,
    int G,
    const std::uint8_t* snaps_bytes,
    const u8* worlds_g_k_4x37,
    const u8* world_valid_g_k,
    int K,
    u64 seed = 0ULL,
    bool include_last_disc = false,
    int last_disc_min_turn = 8
) {
    if (G < 0 || K < 0) {
        throw std::invalid_argument("encode_safebayes_riichi_batch: G and K must be >= 0");
    }
    if (G > 0 && roots == nullptr) {
        throw std::invalid_argument("encode_safebayes_riichi_batch: null roots");
    }
    if (G > 0 && snaps_bytes == nullptr) {
        throw std::invalid_argument("encode_safebayes_riichi_batch: null snaps_bytes");
    }
    if (G > 0 && K > 0 && worlds_g_k_4x37 == nullptr) {
        throw std::invalid_argument("encode_safebayes_riichi_batch: null worlds_4x37");
    }

    SafeBayesRiichiBatchResult out{};
    out.G = G;
    out.K = K;
    out.wire_version = sp.wire_version();
    out.max_events = sp.max_events();
    const bool is_v73 = (out.wire_version == kWireVersionV73);
    const bool is_v8 = (out.wire_version == kTpuWireVersionV8);
    const bool has_ext = wire_has_tok_ext(out.wire_version);
    const bool has_cf = wire_has_cand_feat(out.wire_version);
    const int max_ev = out.max_events;
    const auto evu = static_cast<std::size_t>(max_ev);
    if (G == 0) {
        return out;
    }

    const auto gu_tot = static_cast<std::size_t>(G);
    const auto ku = static_cast<std::size_t>(K);
    out.has_riichi_mask.allocate(gu_tot);
    std::memset(out.has_riichi_mask.ptr, 0, gu_tot);
    if (K > 0) {
        out.post_tR_furiten_pen.allocate(gu_tot * ku);
        std::memset(out.post_tR_furiten_pen.ptr, 0, gu_tot * ku * sizeof(float));
    }

    const Tables& tables = sp.tables();
    const RuleConfig& rules = sp.rules();
    const V72EncodeMeta& meta = sp.meta();
    std::vector<safebayes_detail::ActivePair> pairs;
    std::vector<safebayes_detail::GameGenbInfo> game_genb(gu_tot);
    safebayes_detail::collect_safebayes_pairs(
        roots,
        G,
        snaps_bytes,
        include_last_disc,
        last_disc_min_turn,
        is_v73,
        rules,
        out,
        pairs,
        game_genb
    );

    if (pairs.empty() || K == 0) {
        return out;
    }

    // Step 3: build compact contiguous work list over valid (pair, k) items.
    struct WorkItem {
        int pair_idx = 0;
        int g = 0;
        int rel_o = 0;
        int k = 0;
    };

    std::vector<WorkItem> items;
    items.reserve(pairs.size() * ku);
    for (int pi = 0; pi < static_cast<int>(pairs.size()); ++pi) {
        const int g = pairs[static_cast<std::size_t>(pi)].g;
        const int rel_o = pairs[static_cast<std::size_t>(pi)].rel_o;
        const std::size_t base_gk = static_cast<std::size_t>(g) * ku;
        for (int k = 0; k < K; ++k) {
            if (world_valid_g_k != nullptr &&
                world_valid_g_k[base_gk + static_cast<std::size_t>(k)] == 0U) {
                continue;
            }
            items.push_back(WorkItem{pi, g, rel_o, k});
        }
    }

    const int n_items = static_cast<int>(items.size());
    out.n_items = n_items;
    if (n_items == 0) {
        return out;
    }

    const auto nu = static_cast<std::size_t>(n_items);
    out.tok_pad128_u16.allocate(nu * 39U * 128U);
    out.events_u32.allocate(nu * evu);
    out.event_lens.allocate(nu);
    out.desc_bk.allocate(nu * 32U * 16U);
    out.legal_counts.allocate(nu);
    if (has_ext) {
        out.tok_ext_u16.allocate(nu * static_cast<std::size_t>(kTpuTokExtFloatsV73));
    }
    if (has_cf) {
        out.cand_feat_u16.allocate(nu * static_cast<std::size_t>(kTpuCandFeatFloatsV73));
    }
    out.item_g.allocate(nu);
    out.item_k.allocate(nu);
    out.target_c_idx.allocate(nu);

    std::vector<float> item_fur_pen(nu, 0.0F);

    // Step 4: parallel per-item reconstruction & wire encoding.
    auto run_items = [&](int lo, int hi) {
        for (int idx = lo; idx < hi; ++idx) {
            const auto iu = static_cast<std::size_t>(idx);
            const WorkItem& wi = items[iu];
            const safebayes_detail::ActivePair& pair = pairs[static_cast<std::size_t>(wi.pair_idx)];
            const int g = wi.g;
            const int rel_o = wi.rel_o;
            const int k = wi.k;
            const int opp = pair.opp;

            out.item_g.ptr[iu] = static_cast<i32>(g);
            out.item_k.ptr[iu] = static_cast<i32>(k);
            out.target_c_idx.ptr[iu] = -1;
            out.event_lens.ptr[iu] = 0;
            out.legal_counts.ptr[iu] = 1;

            u16* tok_dst = out.tok_pad128_u16.ptr + iu * 39U * 128U;
            u32* ev_dst = out.events_u32.ptr + iu * evu;
            i8* desc_dst = out.desc_bk.ptr + iu * 32U * 16U;

            const u8* h13_u8 = worlds_g_k_4x37 +
                (static_cast<std::size_t>(g) * ku + static_cast<std::size_t>(k)) * 148U +
                static_cast<std::size_t>(rel_o - 1) * 37U;
            const int d_t37 = static_cast<int>(pair.snap.d_tile37);
            const int mc = static_cast<int>(pair.snap.state.players.meld_counts[opp]);

            u8 h13_34[34];
            const int tot13 = belief_detail::fold34(h13_u8, h13_34);
            bool valid_h = (mc >= 0 && mc <= kMaxMelds) && (tot13 == 13 - 3 * mc) &&
                (d_t37 >= 0 && d_t37 < kTileTypesWithRed);
            if (valid_h) {
                if (d_t37 >= kTileTypes && h13_u8[d_t37] != 0U) {
                    valid_h = false;
                } else if (h13_34[to_tile_type(d_t37)] > 3U) {
                    valid_h = false;
                } else {
                    for (int f = 0; f < kTileTypes; ++f) {
                        if (h13_34[f] > 4U) {
                            valid_h = false;
                            break;
                        }
                    }
                    for (int r = kTileTypes; r < kTileTypesWithRed; ++r) {
                        if (h13_u8[r] > 1U) {
                            valid_h = false;
                            break;
                        }
                    }
                }
            }

            if (!valid_h) {
                std::memset(tok_dst, 0, 39U * 128U * sizeof(u16));
                std::memset(ev_dst, 0, evu * sizeof(u32));
                std::memset(desc_dst, 0, 32U * 16U);
                if (has_ext) {
                    std::memset(
                        out.tok_ext_u16.ptr + iu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                        0,
                        static_cast<std::size_t>(kTpuTokExtFloatsV73) * sizeof(u16)
                    );
                }
                if (has_cf) {
                    std::memset(
                        out.cand_feat_u16.ptr +
                            iu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                        0,
                        static_cast<std::size_t>(kTpuCandFeatFloatsV73) * sizeof(u16)
                    );
                }
                continue;
            }

            const u64 wait_h13 = belief_detail::tenpai_mask_u8(tables, h13_34, mc);
            if (!pair.is_last_disc && (wait_h13 & pair.post_tR_genb) != 0ULL) {
                item_fur_pen[iu] = belief_detail::kFuritenRiichiPenalty;
            }

            i8 h14_37[kTileTypesWithRed];
            for (int t = 0; t < kTileTypesWithRed; ++t) {
                h14_37[t] = static_cast<i8>(h13_u8[t]);
            }
            h14_37[d_t37] = static_cast<i8>(h14_37[d_t37] + 1);

            State cand = pair.snap.state;
            cand.current_player = static_cast<i8>(opp);
            set_player_hand(cand.players, opp, h14_37);

            u8 mask[kMaxActions] = {};
            int target_act = kActionRiichiTsumogiri;
            if (pair.is_last_disc && pair.is_after_call) {
                // Post-Pon/Chi discard: last_draw stays -1, exact kuikae mask from last
                // meld, no Tsumo/Tsumogiri/Riichi/self-kan, target_act = d_t37.
                target_act = d_t37;
                clear_mask(mask);
                if (mc > 0) {
                    const u16 last_m = cand.players.melds[opp][mc - 1];
                    if (meld_is_chi(last_m)) {
                        u8 tile_mask[kTileTypesWithRed] = {};
                        discard_tile_mask_after_chi(
                            h14_37,
                            meld_target_tile(last_m),
                            meld_action(last_m),
                            tile_mask
                        );
                        for (int face = 0; face < kTileTypesWithRed; ++face) {
                            mask[face] = tile_mask[face];
                        }
                    } else if (meld_is_pon(last_m)) {
                        for (int face = 0; face < kTileTypesWithRed; ++face) {
                            mask[face] = (h14_37[face] > 0) ? 1U : 0U;
                        }
                        set_tile_type_action(mask, meld_target_type(last_m), 0U);
                    } else {
                        for (int face = 0; face < kTileTypesWithRed; ++face) {
                            mask[face] = (h14_37[face] > 0) ? 1U : 0U;
                        }
                    }
                    // Exact pre-call furiten_by_discard from reconstructed (16 -
                    // 3*mc)-tile hand.
                    u8 pre_call_34[34];
                    std::memcpy(pre_call_34, h13_34, 34U);
                    pre_call_34[to_tile_type(d_t37)] =
                        static_cast<u8>(pre_call_34[to_tile_type(d_t37)] + 1U);
                    int c0 = -1;
                    int c1 = -1;
                    if (meld_is_pon(last_m)) {
                        const int mf = meld_target_type(last_m);
                        c0 = mf;
                        c1 = mf;
                    } else if (meld_is_chi(last_m)) {
                        const int mf = meld_target_type(last_m);
                        const int cidx = chi_index(meld_action(last_m));
                        if (mf >= 0 && mf < 27) {
                            if (cidx == 0) {
                                c0 = mf + 1;
                                c1 = mf + 2;
                            } else if (cidx == 1) {
                                c0 = mf - 1;
                                c1 = mf + 1;
                            } else if (cidx == 2) {
                                c0 = mf - 2;
                                c1 = mf - 1;
                            }
                        }
                    }
                    if (c0 >= 0 && c0 < kTileTypes && c1 >= 0 && c1 < kTileTypes) {
                        ++pre_call_34[c0];
                        ++pre_call_34[c1];
                        if (pre_call_34[c0] <= 4U && pre_call_34[c1] <= 4U) {
                            const u64 pre_wait =
                                belief_detail::tenpai_mask_u8(tables, pre_call_34, mc - 1);
                            cand.players.furiten_by_discard[opp] =
                                ((pre_wait & pair.own_disc_mask_at_tR) != 0ULL);
                        }
                    }
                } else {
                    for (int face = 0; face < kTileTypesWithRed; ++face) {
                        mask[face] = (h14_37[face] > 0) ? 1U : 0U;
                    }
                }
                cand.round.last_draw = static_cast<i8>(-1);
            } else {
                int t_draw = d_t37;
                if (pair.snap.is_tsumogiri != 0U) {
                    t_draw = d_t37;
                    target_act = pair.is_last_disc ? kActionTsumogiri : kActionRiichiTsumogiri;
                    cand.players.furiten_by_discard[opp] =
                        ((wait_h13 & pair.own_disc_mask_at_tR) != 0ULL);
                } else {
                    target_act = pair.is_last_disc ? d_t37 : (kActionRiichiDiscardFirst + d_t37);
                    int total_w = 0;
                    for (int t = 0; t < kTileTypesWithRed; ++t) {
                        if (t != d_t37) {
                            total_w += static_cast<int>(h13_u8[t]);
                        }
                    }
                    if (total_w > 0) {
                        u64 h = seed ^ (static_cast<u64>(g) * 0x9E3779B97F4A7C15ULL) ^
                            (static_cast<u64>(rel_o) * 0xBF58476D1CE4E5B9ULL) ^
                            (static_cast<u64>(k) * 0x94D049BB133111EBULL);
                        h = splitmix64(h);
                        int r = static_cast<int>(h % static_cast<u64>(total_w));
                        t_draw = -1;
                        for (int t = 0; t < kTileTypesWithRed; ++t) {
                            if (t == d_t37 || h13_u8[t] == 0U) {
                                continue;
                            }
                            const int c = static_cast<int>(h13_u8[t]);
                            if (r < c) {
                                t_draw = t;
                                break;
                            }
                            r -= c;
                        }
                        if (t_draw < 0) {
                            t_draw = d_t37;
                        }
                    } else {
                        t_draw = d_t37;
                    }
                    u8 pre13_34[34];
                    std::memcpy(pre13_34, h13_34, 34U);
                    pre13_34[to_tile_type(d_t37)] =
                        static_cast<u8>(pre13_34[to_tile_type(d_t37)] + 1U);
                    pre13_34[to_tile_type(t_draw)] =
                        static_cast<u8>(pre13_34[to_tile_type(t_draw)] - 1U);
                    const u64 pre_wait = belief_detail::tenpai_mask_u8(tables, pre13_34, mc);
                    cand.players.furiten_by_discard[opp] =
                        ((pre_wait & pair.own_disc_mask_at_tR) != 0ULL);
                }

                // Exact kActionTsumo legality on complete (14 - 3*mc)-tile hypothesized
                // hand.
                if (hand_can_tsumo(tables, h14_37)) {
                    const int draw_type = to_tile_type(t_draw);
                    cand.players.can_win[opp][draw_type] = true;
                    i8 h13_pre[kTileTypesWithRed];
                    std::memcpy(h13_pre, h14_37, kTileTypesWithRed);
                    hand_sub37(h13_pre, t_draw);
                    i8 ind[kMaxDoraIndicators];
                    i8 ura[kMaxDoraIndicators];
                    i8 drows[2][kTileTypes] = {};
                    dora_indicators_for_state(cand, ind, ura);
                    dora_rows(rules, ind, ura, drows);
                    i8 dora[kTileTypes];
                    select_dora(drows, false, dora);
                    const YakuValue yv = belief_detail::eval_seat_yaku(
                        tables,
                        rules,
                        cand,
                        opp,
                        h13_pre,
                        t_draw,
                        false,
                        dora
                    );
                    cand.players.has_yaku[opp][kWinCurrentTile] = yv.has_yaku;
                    cand.players.fan[opp][kWinCurrentTile] = yv.fan;
                    cand.players.fu[opp][kWinCurrentTile] = yv.fu;
                    cand.players.has_yaku[opp][kWinNextDraw] = yv.has_yaku;
                    cand.players.fan[opp][kWinNextDraw] = yv.fan;
                    cand.players.fu[opp][kWinNextDraw] = yv.fu;
                }

                // Match mahcu/rules.hpp exact draw-time live_draws_left & next_deck_ix
                // semantics.
                const int live_draws_left = std::max(
                    0,
                    static_cast<int>(cand.round.next_deck_ix) -
                        static_cast<int>(cand.round.last_deck_ix) + 1
                );
                const bool rinshan_last = cand.round.can_after_kan && live_wall_is_empty(cand);
                if (!cand.round.can_after_kan) {
                    cand.round.next_deck_ix += 1;
                }
                if (rinshan_last) {
                    cand.round.is_haitei = true;
                }
                mask_after_draw(tables, cand, h14_37, opp, t_draw, rules, live_draws_left, mask);
                if (rinshan_last) {
                    cand.round.is_haitei = false;
                }
                if (!cand.round.can_after_kan) {
                    cand.round.next_deck_ix -= 1;
                }
                cand.round.last_draw = static_cast<i8>(t_draw);
            }
            std::memcpy(cand.legal_action_mask, mask, kMaxActions);
            std::memcpy(cand.players.legal_action_mask[opp], mask, kMaxActions);

            ShantenOutV71 sh{};
            V72SharedForV73 v73_shared{};
            V72SharedForV73* v73_shared_ptr = is_v73 ? &v73_shared : nullptr;
            u16* v8_ext_dst = (is_v8 && out.tok_ext_u16.ptr != nullptr)
                ? (out.tok_ext_u16.ptr + iu * static_cast<std::size_t>(kTpuTokExtFloatsV8))
                : nullptr;
            encode_actor_tokens_v72_fast(
                tables,
                cand,
                rules,
                meta,
                false,
                tok_dst,
                &sh,
                v73_shared_ptr,
                v8_ext_dst
            );

            if (pair.ev_len > 0) {
                std::memcpy(
                    ev_dst,
                    pair.events.data(),
                    static_cast<std::size_t>(pair.ev_len) * sizeof(u32)
                );
            }
            if (pair.ev_len < max_ev) {
                std::memset(
                    ev_dst + pair.ev_len,
                    0,
                    static_cast<std::size_t>(max_ev - pair.ev_len) * sizeof(u32)
                );
            }
            out.event_lens.ptr[iu] = static_cast<i32>(pair.ev_len);

            i8 d_tmp[125 * 16];
            const int lc = clamp_int(
                encode_action_descriptors_v71(cand, sh.riichi_tenpai_mask, nullptr, d_tmp),
                0,
                32
            );
            if (lc > 0) {
                std::memcpy(desc_dst, d_tmp, static_cast<std::size_t>(lc) * 16U);
            }
            if (lc < 32) {
                std::memset(
                    desc_dst + static_cast<std::size_t>(lc) * 16U,
                    0,
                    static_cast<std::size_t>(32 - lc) * 16U
                );
            }
            out.legal_counts.ptr[iu] = static_cast<i32>(std::max(lc, 1));

            if (is_v73) {
                encode_v73_ext_and_cand_feat(
                    tables,
                    cand,
                    rules,
                    meta,
                    sh,
                    desc_dst,
                    lc,
                    pair.ev_len,
                    false,
                    out.tok_ext_u16.ptr + iu * static_cast<std::size_t>(kTpuTokExtFloatsV73),
                    out.cand_feat_u16.ptr + iu * static_cast<std::size_t>(kTpuCandFeatFloatsV73),
                    v73_shared_ptr
                );
            }

            int found_ci = -1;
            for (int ci = 0; ci < lc; ++ci) {
                if (static_cast<int>(static_cast<u8>(desc_dst[ci * 16])) == target_act) {
                    found_ci = ci;
                    break;
                }
            }
            out.target_c_idx.ptr[iu] = static_cast<i32>(found_ci);
        }
    };

    if (n_items >= 8) {
        sp.pool().parallel_for_dynamic(
            n_items,
            belief_detail::compute_chunk(n_items, sp.num_threads(), 8),
            run_items
        );
    } else {
        run_items(0, n_items);
    }

    // Race-free deterministic reduction of post_tR_furiten_pen[g, k].
    for (int idx = 0; idx < n_items; ++idx) {
        const auto iu = static_cast<std::size_t>(idx);
        const float pen = item_fur_pen[iu];
        if (pen != 0.0F) {
            const WorkItem& wi = items[iu];
            out.post_tR_furiten_pen
                .ptr[static_cast<std::size_t>(wi.g) * ku + static_cast<std::size_t>(wi.k)] += pen;
        }
    }
    // Preserve full furiten penalty for any un-snapped Riichi opponent (e.g.
    // post-Riichi ankan) sharing a game with an active SafeBayes opponent.
    for (int g = 0; g < G; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        const u8 snap_m = out.has_riichi_mask.ptr[gu];
        if (snap_m == 0U) {
            continue;
        }
        const int missing_m = game_genb[gu].cur_rmask & ~static_cast<int>(snap_m);
        if (missing_m == 0) {
            continue;
        }
        for (int k = 0; k < K; ++k) {
            const std::size_t gk = gu * ku + static_cast<std::size_t>(k);
            if (world_valid_g_k != nullptr && world_valid_g_k[gk] == 0U) {
                continue;
            }
            const u8* w_gk = worlds_g_k_4x37 + gk * 148U;
            for (int o = 0; o < 3; ++o) {
                if (((missing_m >> o) & 1) == 0) {
                    continue;
                }
                const u64 wm = belief_detail::seat_tenpai_mask(
                    tables,
                    w_gk + static_cast<std::size_t>(o) * 37U
                );
                if ((wm & game_genb[gu].cur_genb[o]) != 0ULL) {
                    out.post_tR_furiten_pen.ptr[gk] += belief_detail::kFuritenRiichiPenalty;
                }
            }
        }
    }

    return out;
}

}  // namespace hydra3::tpu_host
