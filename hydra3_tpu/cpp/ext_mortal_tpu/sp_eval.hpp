#pragma once

namespace hydra3::tpu_ext {
namespace detail {
inline void sp_eval_draw(
    SpCpuCtx& ctx,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    u32 dk,
    int sh,
    int depth,
    float out_tp[kMortalMaxSpTurns],
    float out_wp[kMortalMaxSpTurns],
    float out_ev[kMortalMaxSpTurns],
    u64* out_rmask = nullptr,
    int* out_rcnt = nullptr,
    const ShantenBase6* parent_sb = nullptr,
    int changed_f = -1,
    int changed_old_c = 0,
    int changed_delta = 0,
    u32 changed_row_w = 0U
) noexcept {
    const int T = ctx.T;
    const int t_min = ctx.root_sh - sh;
    const u32 kind_sh = static_cast<u32>(sh);
    const bool do_cache = ctx.use_cache && (depth >= 2);
    const u32 h0 = do_cache ? hash_sp_key(hm, hp, hs, hz, dk, kind_sh) : 0U;
    if (do_cache &&
        ctx.cache
            ->lookup_h(h0, hm, hp, hs, hz, dk, kind_sh, sh, t_min, T, out_tp, out_wp, out_ev)) {
        return;
    }
    const SpHandKey hk{hm, hp, hs, hz, dk, h0};
    const SpParentStep pstep{parent_sb, changed_f, changed_old_c, changed_delta, changed_row_w};
    SpTurnOut tmp;
    sp_eval_draw_miss(ctx, hk, sh, depth, tmp, (parent_sb != nullptr) ? &pstep : nullptr);
    for (int t = t_min; t < T; ++t) {
        if (sh > 0) {
            out_tp[t] = tmp.tp[t];
        }
        out_wp[t] = tmp.wp[t];
        out_ev[t] = tmp.ev[t];
    }
    if (out_rmask != nullptr) {
        *out_rmask = ctx.root_rmask;
    }
    if (out_rcnt != nullptr) {
        *out_rcnt = ctx.root_rcnt;
    }
}

inline void sp_eval_discard(
    SpCpuCtx& ctx,
    u32 hm,
    u32 hp,
    u32 hs,
    u32 hz,
    u32 dk,
    int sh,
    int depth,
    float out_tp[kMortalMaxSpTurns],
    float out_wp[kMortalMaxSpTurns],
    float out_ev[kMortalMaxSpTurns],
    const ShantenBase6* parent_sb = nullptr,
    int changed_f = -1,
    int changed_old_c = 0,
    int changed_delta = 0,
    u32 changed_row_w = 0U
) noexcept {
    const int T = ctx.T;
    const int t_min = ctx.root_sh - sh;
    const u32 kind_sh = (1U << 4U) | static_cast<u32>(sh);
    const bool do_cache = ctx.use_cache && (depth >= 2);
    const u32 h0 = do_cache ? hash_sp_key(hm, hp, hs, hz, dk, kind_sh) : 0U;
    if (do_cache &&
        ctx.cache
            ->lookup_h(h0, hm, hp, hs, hz, dk, kind_sh, sh, t_min, T, out_tp, out_wp, out_ev)) {
        return;
    }
    const SpHandKey hk{hm, hp, hs, hz, dk, h0};
    const SpParentStep pstep{parent_sb, changed_f, changed_old_c, changed_delta, changed_row_w};
    SpTurnOut tmp;
    sp_eval_discard_miss(ctx, hk, sh, depth, tmp, (parent_sb != nullptr) ? &pstep : nullptr);
    for (int t = t_min; t < T; ++t) {
        if (sh > 0) {
            out_tp[t] = tmp.tp[t];
        }
        out_wp[t] = tmp.wp[t];
        out_ev[t] = tmp.ev[t];
    }
}

template <typename Writer>
inline void run_sp_fallback_ev(const ExtractedState& e, const Tables& tables, Writer& w) noexcept {
    if ((e.flags & (kMfCanTsumo | kMfCanRon)) == 0U) {
        return;
    }
    float fallback_ev = 0.0F;
    const bool is_ron = ((e.flags & kMfCanRon) != 0U) && ((e.flags & kMfCanTsumo) == 0U);
    const bool is_oya = (e.oya_rel == 0U);
    if (!is_ron && ((e.flags3 & kMf3FirstTurnTenhou) != 0U)) {
        fallback_ev = static_cast<float>(point_from_base(is_oya, 8000).tsumo_total);
    } else {
        const int wt =
            is_ron ? static_cast<int>(e.last_kawa_tile) : static_cast<int>(e.last_self_tsumo);
        u32 hm = e.hm;
        u32 hp = e.hp;
        u32 hs = e.hs;
        u32 hz = e.hz;
        if (!is_ron && wt >= 0) {
            swar_sub_t37(hm, hp, hs, hz, wt);
        }
        i8 h37[37];
        i8 dora34[34];
        swar_to_h37(hm, hp, hs, hz, h37);
        for (int f = 0; f < 34; ++f) {
            dora34[f] = static_cast<i8>(e.dora_factor[f]);
        }
        const YakuValue yv = yaku_evaluate(
            tables,
            h37,
            e.melds,
            static_cast<int>((hz >> 24U) & 7U),
            wt,
            (e.flags2 & kMf2RiichiAcc) != 0U,
            is_ron,
            static_cast<int>(e.bakaze) - 27,
            static_cast<int>(e.jikaze) - 27,
            dora34,
            true,
            nullptr,
            false
        );
        const bool is_yak = (yv.has_yaku && yv.fu == 0);
        int sit_fan = 0;
        if (!is_yak && yv.fu > 0) {
            if ((e.flags2 & kMf2IsIppatsu) != 0U && (e.flags2 & kMf2RiichiAcc) != 0U) {
                ++sit_fan;
            }
            if ((e.flags2 & kMf2CanWRiichi) != 0U && (e.flags2 & kMf2RiichiAcc) != 0U) {
                ++sit_fan;
            }
            if (is_ron) {
                if ((e.flags3 & kMf3RobbingKan) != 0U) {
                    ++sit_fan;
                } else if ((e.flags2 & kMf2IsHaitei) != 0U) {
                    ++sit_fan;
                }
            } else {
                if ((e.flags2 & kMf2CanAfterKan) != 0U) {
                    ++sit_fan;
                } else if ((e.flags2 & kMf2IsHaitei) != 0U) {
                    ++sit_fan;
                }
            }
        }
        if (yv.has_yaku || sit_fan > 0) {
            const int fan = yv.fan + sit_fan;
            const MortalPoint mp = is_yak ? point_from_base(is_oya, 8000 * ((fan > 0) ? fan : 1))
                                          : point_calc(is_oya, yv.fu, (fan > 0) ? fan : 1);
            fallback_ev = static_cast<float>(mp.tsumo_total);
        }
    }
    if (fallback_ev > 0.0F) {
        w.fill(889, std::fmin(fallback_ev, 100000.0F) * 1.0e-5F);
        w.fill(890, std::fmin(fallback_ev, 30000.0F) / 30000.0F);
    }
}

template <typename Writer>
inline void emit_sp_cand_channels(
    const SpCandSummary* cands,
    int nc,
    int cur_sh,
    int T,
    bool can_disc_orig,
    Writer& w
) noexcept {
    if (nc <= 0) {
        return;
    }

    int best_ev_i = 0;
    int best_uk_i = 0;
    for (int i = 1; i < nc; ++i) {
        if (cand_better(cands[i], cands[best_ev_i])) {
            best_ev_i = i;
        }
        if (cand_better_ukeire(cands[i], cands[best_uk_i])) {
            best_uk_i = i;
        }
    }

    const float max_ev = (cur_sh <= 3) ? cands[best_ev_i].ev[0] : 0.0F;
    const float max_tp0 = (cur_sh <= 3) ? cands[best_ev_i].tp[0] : 0.0F;
    if (max_ev > 0.0F) {
        w.fill(889, std::fmin(max_ev, 100000.0F) * 1.0e-5F);
        w.fill(890, std::fmin(max_ev, 30000.0F) / 30000.0F);
    }

    if (can_disc_orig) {
        for (int ci = 0; ci < nc; ++ci) {
            const int df = to_tile_type(static_cast<int>(cands[ci].t37));
            const int req_ch = (cands[ci].shanten_down == 0U) ? (891 + df) : (925 + df);
            u64 rm = cands[ci].req_face_mask;
            while (rm != 0ULL) {
                const int rf = std::countr_zero(rm);
                rm &= (rm - 1ULL);
                w.assign(req_ch, rf, 1.0F);
            }
        }
        w.assign(959, to_tile_type(static_cast<int>(cands[best_uk_i].t37)), 1.0F);
    } else {
        u64 rm = cands[0].req_face_mask;
        while (rm != 0ULL) {
            const int rf = std::countr_zero(rm);
            rm &= (rm - 1ULL);
            w.assign(960, rf, 1.0F);
        }
    }

    if (cur_sh <= 3 && max_tp0 > 0.0F) {
        const float ev_scale = (max_ev < 1.0F) ? 0.0F : (1.0F / max_ev);
        if (can_disc_orig) {
            for (int ci = 0; ci < nc; ++ci) {
                const int df = to_tile_type(static_cast<int>(cands[ci].t37));
                for (int t = 0; t < T; ++t) {
                    if (cands[ci].tp[t] > 0.0F) {
                        w.assign(961 + t, df, std::fmin(std::fmax(cands[ci].tp[t], 0.0F), 1.0F));
                        w.assign(978 + t, df, std::fmin(std::fmax(cands[ci].wp[t], 0.0F), 1.0F));
                        w.assign(
                            995 + t,
                            df,
                            std::fmin(std::fmax(cands[ci].ev[t], 0.0F) * ev_scale, 1.0F)
                        );
                    }
                }
            }
        } else {
            for (int t = 0; t < T; ++t) {
                if (cands[0].tp[t] <= 0.0F) {
                    break;
                }
                w.fill(961 + t, std::fmin(std::fmax(cands[0].tp[t], 0.0F), 1.0F));
                w.fill(978 + t, std::fmin(std::fmax(cands[0].wp[t], 0.0F), 1.0F));
                w.fill(995 + t, std::fmin(std::fmax(cands[0].ev[t], 0.0F) * ev_scale, 1.0F));
            }
        }
    }
}

template <typename Writer>
inline void run_sp_tables(
    const ExtractedState& e,
    const Tables& tables,
    MortalThreadCache& cache,
    Writer& w
) noexcept {
    const bool can_disc_orig = (e.flags & kMfCanDiscard) != 0U;
    int tsumos_left = 0;
    bool calc_haitei = false;
    if (can_disc_orig) {
        tsumos_left = static_cast<int>(e.tiles_left) / 4;
        calc_haitei = (static_cast<int>(e.tiles_left) % 4 == 0);
    } else {
        const int off = 4 - static_cast<int>(e.target_rel);
        const int rem =
            (static_cast<int>(e.tiles_left) > off) ? (static_cast<int>(e.tiles_left) - off) : 0;
        tsumos_left = rem / 4;
        calc_haitei = (rem % 4 == 0);
    }
    if (tsumos_left > kMortalMaxSpTurns) {
        tsumos_left = kMortalMaxSpTurns;
    }

    if (e.tiles_left < 4U || e.real_time_shanten < 0 || tsumos_left < 1) {
        run_sp_fallback_ev(e, tables, w);
        return;
    }

    const bool rii_disc_rewrite = can_disc_orig && ((e.flags2 & kMf2RiichiAcc) != 0U);
    const bool sp_can_disc = can_disc_orig && !rii_disc_rewrite;
    const int cur_sh = static_cast<int>(e.real_time_shanten);
    const int len_div3 = static_cast<int>(e.len_div3);

    float tsumo_p_buf[4][kMortalMaxSpTurns];
    u8 cur_wall_buf[34];
    i8 dora34_buf[34];

    SpCpuCtx ctx{};
    ctx.e = &e;
    ctx.tables = &tables;
    ctx.cache = &cache;
    ctx.tsumo_p = tsumo_p_buf;
    ctx.not_tsumo_p = cache.sp_not_tsumo_p;
    ctx.cur_wall = cur_wall_buf;
    ctx.dora34 = dora34_buf;
    ctx.T = tsumos_left;
    ctx.root_sh = cur_sh;
    ctx.len_div3 = len_div3;
    ctx.prev_w = static_cast<int>(e.bakaze) - 27;
    ctx.seat_w = static_cast<int>(e.jikaze) - 27;
    ctx.calc_haitei = calc_haitei;
    ctx.is_oya = (e.oya_rel == 0U);
    ctx.assume_riichi = ((e.flags2 & kMf2IsMenzen) != 0U) && (e.scores_rel[0] >= 1000);
    ctx.calc_w_riichi = sp_can_disc && ((e.flags2 & kMf2CanWRiichi) != 0U);
    ctx.use_cache = (cur_sh >= 1);

    int n_left = 0;
    for (int f = 0; f < 34; ++f) {
        const int wf = (e.tiles_seen[f] < 4U) ? (4 - static_cast<int>(e.tiles_seen[f])) : 0;
        cur_wall_buf[f] = static_cast<u8>(wf);
        dora34_buf[f] = static_cast<i8>(e.dora_factor[f]);
        n_left += wf;
    }
    if (n_left <= 0) {
        return;
    }
    ctx.n_left = n_left;
    ctx.cur_aka_wall = static_cast<u8>((~e.akas_seen_mask) & 7U);

    u32 cur_hm = e.hm;
    u32 cur_hp = e.hp;
    u32 cur_hs = e.hs;
    u32 cur_hz = e.hz;
    if (rii_disc_rewrite && e.last_self_tsumo >= 0) {
        swar_sub_t37(cur_hm, cur_hp, cur_hs, cur_hz, static_cast<int>(e.last_self_tsumo));
    }

    const int T = tsumos_left;
    // Exact Pass-4A pruning: when cur_sh in {2, 3} and T < cur_sh, all tp/wp/ev are identically 0.
    const bool need_tree = (cur_sh <= 3) && !((cur_sh == 2 && T < 2) || (cur_sh == 3 && T < 3));
    if (need_tree) {
        compute_meld_info(e, ctx.dora34, static_cast<int>((cur_hz >> 24U) & 7U), ctx.meld_info);
        for (int t = 0; t < T; ++t) {
            const float denom = static_cast<float>(n_left - t);
            const float inv_d = (denom > 0.0F) ? (1.0F / denom) : 0.0F;
            tsumo_p_buf[0][t] = 1.0F * inv_d;
            tsumo_p_buf[1][t] = 2.0F * inv_d;
            tsumo_p_buf[2][t] = 3.0F * inv_d;
            tsumo_p_buf[3][t] = 4.0F * inv_d;
        }
        if (ctx.use_cache) {
            cache.bump_gen();
        }
    }

    auto compute_req =
        [&](u32 hm, u32 hp, u32 hs, u32 hz, int sh_b, u64& rmask, int& rcnt) noexcept {
            ShantenBase6 sb{};
            shanten_base_init(tables, hm, hp, hs, hz, len_div3, sb);
            u64 m = 0ULL;
            int tot = 0;
            for (int f = 0; f < 34; ++f) {
                if (ctx.cur_wall[f] == 0U) {
                    continue;
                }
                const int hc = swar_cnt(hm, hp, hs, hz, f);
                if (hc < 4 && shanten_inc_1tile(tables, sb, f, hc, 1, len_div3) < sh_b) {
                    m |= (1ULL << static_cast<u32>(f));
                    tot += static_cast<int>(ctx.cur_wall[f]);
                }
            }
            rmask = m;
            rcnt = tot;
        };

    SpCandSummary cands[kMaxCandsPerSlot];
    int nc = 0;
    if (sp_can_disc) {
        ShantenBase6 sb_root{};
        shanten_base_init(tables, cur_hm, cur_hp, cur_hs, cur_hz, len_div3, sb_root);
        for (int f = 0; f < 34 && nc < kMaxCandsPerSlot; ++f) {
            const int cnt = swar_cnt(cur_hm, cur_hp, cur_hs, cur_hz, f);
            if (cnt <= 0) {
                continue;
            }
            const auto fu = static_cast<std::size_t>(f);
            const int s_f = static_cast<int>(kFaceSuit[fu]);
            const int new_code = sb_root.code[s_f] - kFaceGroupDelta[fu];
            const u32 new_w = tables.shanten[new_code];
            const int sh_a = shanten_inc_1tile_from_word(sb_root, f, cnt, -1, len_div3, new_w);
            const bool sdown = (sh_a > cur_sh);
            if (cur_sh <= 3 && sdown) {
                continue;
            }
            const int suit5 = (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
            int t37 = f;
            if (suit5 >= 0 && cnt == 1 && (((cur_hz >> static_cast<u32>(21 + suit5)) & 1U) != 0U)) {
                t37 = 34 + suit5;
            }
            SpCandSummary& cs = cands[nc++];
            cs = SpCandSummary{};
            cs.t37 = static_cast<u8>(t37);
            cs.shanten_down = sdown ? 1U : 0U;

            u32 dm = cur_hm;
            u32 dp = cur_hp;
            u32 ds = cur_hs;
            u32 dz = cur_hz;
            swar_sub_t37(dm, dp, ds, dz, t37);
            u64 rmask = 0ULL;
            int rcnt = 0;
            if (need_tree) {
                sp_eval_draw(
                    ctx,
                    dm,
                    dp,
                    ds,
                    dz,
                    0xFFFFFFFFU,
                    cur_sh,
                    0,
                    cs.tp,
                    cs.wp,
                    cs.ev,
                    &rmask,
                    &rcnt,
                    &sb_root,
                    f,
                    cnt,
                    -1,
                    new_w
                );
                if (cur_sh == 0) {
                    for (int t = 0; t < T; ++t) {
                        cs.tp[t] = 1.0F;
                    }
                }
            } else {
                compute_req(dm, dp, ds, dz, cur_sh + (sdown ? 1 : 0), rmask, rcnt);
            }
            cs.req_face_mask = rmask;
            cs.n_req_tiles = static_cast<u8>(rcnt);
        }
    } else {
        nc = 1;
        SpCandSummary& cs = cands[0];
        cs = SpCandSummary{};
        cs.t37 = rii_disc_rewrite ? static_cast<u8>(e.last_self_tsumo) : 37U;
        cs.shanten_down = 0U;
        u64 rmask = 0ULL;
        int rcnt = 0;
        if (need_tree) {
            sp_eval_draw(
                ctx,
                cur_hm,
                cur_hp,
                cur_hs,
                cur_hz,
                0xFFFFFFFFU,
                cur_sh,
                0,
                cs.tp,
                cs.wp,
                cs.ev,
                &rmask,
                &rcnt
            );
            if (cur_sh == 0) {
                for (int t = 0; t < T; ++t) {
                    cs.tp[t] = 1.0F;
                }
            }
        } else {
            compute_req(cur_hm, cur_hp, cur_hs, cur_hz, cur_sh, rmask, rcnt);
        }
        cs.req_face_mask = rmask;
        cs.n_req_tiles = static_cast<u8>(rcnt);
    }

    emit_sp_cand_channels(cands, nc, cur_sh, T, can_disc_orig, w);
}
}  // namespace detail
}  // namespace hydra3::tpu_ext
