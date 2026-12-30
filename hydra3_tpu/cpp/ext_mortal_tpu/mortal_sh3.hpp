#pragma once

namespace hydra3::tpu_ext {
struct alignas(64) MortalSh3Depth1Cand {
    mahcu::u32 hm = 0U;
    mahcu::u32 hp = 0U;
    mahcu::u32 hs = 0U;
    mahcu::u32 hz = 0U;
    mahcu::u8 item_t37[37] = {};
    mahcu::u8 item_cnt[37] = {};
    int n_items = 0;
    int sum_req = 0;
    mahcu::u64 rmask = 0ULL;
    float item_tp[37][kMortalMaxSpTurns] = {};
    float item_wp[37][kMortalMaxSpTurns] = {};
    float item_ev[37][kMortalMaxSpTurns] = {};
};

// Reusable per-hand state for fine-grained parallel sh==3 SP execution (bit-exact with single).
struct MortalSh3Job {
    int slot = 0;
    int lane = 0;
    int T = 0;
    int n_left = 0;
    int len_div3 = 0;
    int prev_w = 0;
    int seat_w = 0;
    mahcu::u8 cur_wall[34] = {};
    mahcu::i8 dora34[34] = {};
    mahcu::u8 cur_aka_wall = 0U;
    bool can_disc_orig = false;
    bool sp_can_disc = false;
    bool calc_haitei = false;
    bool is_oya = false;
    bool assume_riichi = false;
    bool calc_w_riichi = false;
    bool depth1_split = false;
    bool fallback_only = false;
    detail::SpMeldInfo meld_info{};
    float tsumo_p[4][kMortalMaxSpTurns] = {};
    int nc = 0;
    detail::SpCandSummary cands[detail::kMaxCandsPerSlot] = {};
    mahcu::u32 cand_hm[detail::kMaxCandsPerSlot] = {};
    mahcu::u32 cand_hp[detail::kMaxCandsPerSlot] = {};
    mahcu::u32 cand_hs[detail::kMaxCandsPerSlot] = {};
    mahcu::u32 cand_hz[detail::kMaxCandsPerSlot] = {};
    int depth1_cand_base = -1;
    detail::ObsScratch sm{};
};

struct MortalSh3Task {
    int job_idx = 0;
    int cand_idx = 0;
    int item_idx = -1;  // -1: full cand sp_eval_draw(sh=3,0); >=0: depth-1 sp_eval_discard(sh=2,1)
};

// Phase A: parallel extraction + meld/tsumo_p + root candidate list for one sh==3 hand.
inline void mortal_sh3_prep_job(
    const mahcu::State& st,
    const mahcu::Tables& tables,
    int slot,
    int lane,
    std::uint8_t* out_mask46,
    MortalSh3Job& job
) noexcept {
    job.slot = slot;
    job.lane = lane;
    job.nc = 0;
    job.n_left = 0;
    job.depth1_split = false;
    job.fallback_only = false;
    job.depth1_cand_base = -1;

    detail::extract_mortal_state(st, &tables, false, false, job.sm, out_mask46);
    detail::compute_discard_features(tables, job.sm);
    const detail::ExtractedState& e = job.sm.ext;

    const bool can_disc_orig = (e.flags & detail::kMfCanDiscard) != 0U;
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

    job.T = tsumos_left;
    job.can_disc_orig = can_disc_orig;
    job.calc_haitei = calc_haitei;
    if (e.tiles_left < 4U || e.real_time_shanten < 0 || tsumos_left < 1) {
        job.fallback_only = true;
        return;
    }

    const bool rii_disc_rewrite = can_disc_orig && ((e.flags2 & detail::kMf2RiichiAcc) != 0U);
    const bool sp_can_disc = can_disc_orig && !rii_disc_rewrite;
    const int len_div3 = static_cast<int>(e.len_div3);

    job.sp_can_disc = sp_can_disc;
    job.len_div3 = len_div3;
    job.prev_w = static_cast<int>(e.bakaze) - 27;
    job.seat_w = static_cast<int>(e.jikaze) - 27;
    job.is_oya = (e.oya_rel == 0U);
    job.assume_riichi = ((e.flags2 & detail::kMf2IsMenzen) != 0U) && (e.scores_rel[0] >= 1000);
    job.calc_w_riichi = sp_can_disc && ((e.flags2 & detail::kMf2CanWRiichi) != 0U);

    int n_left = 0;
    for (int f = 0; f < 34; ++f) {
        const int wf = (e.tiles_seen[f] < 4U) ? (4 - static_cast<int>(e.tiles_seen[f])) : 0;
        job.cur_wall[f] = static_cast<mahcu::u8>(wf);
        job.dora34[f] = static_cast<mahcu::i8>(e.dora_factor[f]);
        n_left += wf;
    }
    job.n_left = n_left;
    if (n_left <= 0) {
        return;
    }
    job.cur_aka_wall = static_cast<mahcu::u8>((~e.akas_seen_mask) & 7U);

    mahcu::u32 cur_hm = e.hm;
    mahcu::u32 cur_hp = e.hp;
    mahcu::u32 cur_hs = e.hs;
    mahcu::u32 cur_hz = e.hz;
    if (rii_disc_rewrite && e.last_self_tsumo >= 0) {
        detail::swar_sub_t37(cur_hm, cur_hp, cur_hs, cur_hz, static_cast<int>(e.last_self_tsumo));
    }

    detail::compute_meld_info(e, job.dora34, static_cast<int>((cur_hz >> 24U) & 7U), job.meld_info);
    for (int t = 0; t < tsumos_left; ++t) {
        const float denom = static_cast<float>(n_left - t);
        const float inv_d = (denom > 0.0F) ? (1.0F / denom) : 0.0F;
        job.tsumo_p[0][t] = 1.0F * inv_d;
        job.tsumo_p[1][t] = 2.0F * inv_d;
        job.tsumo_p[2][t] = 3.0F * inv_d;
        job.tsumo_p[3][t] = 4.0F * inv_d;
    }

    int nc = 0;
    if (sp_can_disc) {
        detail::ShantenBase6 sb_root{};
        detail::shanten_base_init(tables, cur_hm, cur_hp, cur_hs, cur_hz, len_div3, sb_root);
        for (int f = 0; f < 34 && nc < detail::kMaxCandsPerSlot; ++f) {
            const int cnt = detail::swar_cnt(cur_hm, cur_hp, cur_hs, cur_hz, f);
            if (cnt <= 0) {
                continue;
            }
            const int sh_a = detail::shanten_inc_1tile(tables, sb_root, f, cnt, -1, len_div3);
            if (sh_a > 3) {
                continue;
            }
            const int suit5 = (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
            int t37 = f;
            if (suit5 >= 0 && cnt == 1 &&
                (((cur_hz >> static_cast<mahcu::u32>(21 + suit5)) & 1U) != 0U)) {
                t37 = 34 + suit5;
            }
            detail::SpCandSummary& cs = job.cands[nc];
            cs = detail::SpCandSummary{};
            cs.t37 = static_cast<mahcu::u8>(t37);
            cs.shanten_down = 0U;

            mahcu::u32 dm = cur_hm;
            mahcu::u32 dp = cur_hp;
            mahcu::u32 ds = cur_hs;
            mahcu::u32 dz = cur_hz;
            detail::swar_sub_t37(dm, dp, ds, dz, t37);
            job.cand_hm[nc] = dm;
            job.cand_hp[nc] = dp;
            job.cand_hs[nc] = ds;
            job.cand_hz[nc] = dz;
            ++nc;
        }
    } else {
        nc = 1;
        detail::SpCandSummary& cs = job.cands[0];
        cs = detail::SpCandSummary{};
        cs.t37 = rii_disc_rewrite ? static_cast<mahcu::u8>(e.last_self_tsumo) : 37U;
        cs.shanten_down = 0U;
        job.cand_hm[0] = cur_hm;
        job.cand_hp[0] = cur_hp;
        job.cand_hs[0] = cur_hs;
        job.cand_hz[0] = cur_hz;
    }
    job.nc = nc;
    job.depth1_split = (!sp_can_disc) || (nc < 6);
}

// Precompute depth-0 improving draws (`item_t37/item_cnt/rmask/sum_req`) for depth-1 splitting.
inline void mortal_sh3_prep_depth1_cand(
    const mahcu::Tables& tables,
    MortalSh3Job& job,
    int ci,
    MortalSh3Depth1Cand& d1
) noexcept {
    const mahcu::u32 hm = job.cand_hm[ci];
    const mahcu::u32 hp = job.cand_hp[ci];
    const mahcu::u32 hs = job.cand_hs[ci];
    const mahcu::u32 hz = job.cand_hz[ci];
    d1.hm = hm;
    d1.hp = hp;
    d1.hs = hs;
    d1.hz = hz;

    detail::ShantenBase6 sb{};
    detail::shanten_base_init(tables, hm, hp, hs, hz, job.len_div3, sb);
    int n_items = 0;
    int sum_req = 0;
    mahcu::u64 rmask = 0ULL;
    const mahcu::u32 hand_words[4] = {hm, hp, hs, hz};
    for (int s = 0; s < 4; ++s) {
        mahcu::u32 w = hand_words[s];
        const int n_f = (s < 3) ? 9 : 7;
        const int base_f = s * 9;
        for (int r = 0; r < n_f; ++r) {
            const int c = static_cast<int>(w & 7U);
            w >>= 3U;
            const int f = base_f + r;
            const int w_cnt = static_cast<int>(job.cur_wall[f]);
            if (w_cnt <= 0 || c >= 4 ||
                detail::shanten_inc_1tile(tables, sb, f, c, 1, job.len_div3) != 2) {
                continue;
            }
            rmask |= (1ULL << static_cast<mahcu::u32>(f));
            sum_req += w_cnt;
            const int suit5 = (f == 4) ? 0 : ((f == 13) ? 1 : ((f == 22) ? 2 : -1));
            if (suit5 >= 0 && ((job.cur_aka_wall >> static_cast<mahcu::u32>(suit5)) & 1U) != 0U) {
                if (w_cnt >= 2) {
                    d1.item_t37[n_items] = static_cast<mahcu::u8>(f);
                    d1.item_cnt[n_items] = static_cast<mahcu::u8>(w_cnt - 1);
                    ++n_items;
                }
                d1.item_t37[n_items] = static_cast<mahcu::u8>(34 + suit5);
                d1.item_cnt[n_items] = 1U;
                ++n_items;
            } else {
                d1.item_t37[n_items] = static_cast<mahcu::u8>(f);
                d1.item_cnt[n_items] = static_cast<mahcu::u8>(w_cnt);
                ++n_items;
            }
        }
    }
    d1.n_items = n_items;
    d1.sum_req = sum_req;
    d1.rmask = rmask;
    job.cands[ci].req_face_mask = rmask;
    job.cands[ci].n_req_tiles = static_cast<mahcu::u8>(sum_req);
}

// Phase B worker: executes one sh==3 candidate or depth-1 item task using worker's private cache.
inline void mortal_sh3_run_task(
    const mahcu::Tables& tables,
    MortalThreadCache& cache,
    MortalSh3Job& job,
    MortalSh3Depth1Cand* d1_cands,
    const MortalSh3Task& task,
    int& worker_last_job_idx
) noexcept {
    if (worker_last_job_idx != task.job_idx) {
        cache.bump_gen();
        worker_last_job_idx = task.job_idx;
    }

    mahcu::u8 local_wall[34];
    std::memcpy(local_wall, job.cur_wall, 34U);

    detail::SpCpuCtx ctx{};
    ctx.e = &job.sm.ext;
    ctx.tables = &tables;
    ctx.cache = &cache;
    ctx.meld_info = job.meld_info;
    ctx.tsumo_p = job.tsumo_p;
    ctx.not_tsumo_p = cache.sp_not_tsumo_p;
    ctx.cur_wall = local_wall;
    ctx.dora34 = job.dora34;
    ctx.cur_aka_wall = job.cur_aka_wall;
    ctx.n_left = job.n_left;
    ctx.T = job.T;
    ctx.root_sh = 3;
    ctx.len_div3 = job.len_div3;
    ctx.prev_w = job.prev_w;
    ctx.seat_w = job.seat_w;
    ctx.calc_haitei = job.calc_haitei;
    ctx.assume_riichi = job.assume_riichi;
    ctx.calc_w_riichi = job.calc_w_riichi;
    ctx.is_oya = job.is_oya;
    ctx.use_cache = true;

    const int ci = task.cand_idx;
    if (task.item_idx < 0) {
        detail::SpCandSummary& cs = job.cands[ci];
        mahcu::u64 rmask = 0ULL;
        int rcnt = 0;
        detail::sp_eval_draw(
            ctx,
            job.cand_hm[ci],
            job.cand_hp[ci],
            job.cand_hs[ci],
            job.cand_hz[ci],
            0xFFFFFFFFU,
            3,
            0,
            cs.tp,
            cs.wp,
            cs.ev,
            &rmask,
            &rcnt
        );
        cs.req_face_mask = rmask;
        cs.n_req_tiles = static_cast<mahcu::u8>(rcnt);
    } else {
        MortalSh3Depth1Cand& d1 = d1_cands[job.depth1_cand_base + ci];
        const int ii = task.item_idx;
        const int t37 = static_cast<int>(d1.item_t37[ii]);
        const int f = mahcu::to_tile_type(t37);
        mahcu::u32 nhm = d1.hm;
        mahcu::u32 nhp = d1.hp;
        mahcu::u32 nhs = d1.hs;
        mahcu::u32 nhz = d1.hz;
        detail::swar_add_t37(nhm, nhp, nhs, nhz, t37);
        const mahcu::u32 ndk =
            detail::insert_drawn_sorted(0xFFFFFFFFU, static_cast<mahcu::u8>(t37));
        if (static_cast<unsigned>(f) < 34U && ctx.cur_wall[f] > 0U) {
            ctx.cur_wall[f] = static_cast<mahcu::u8>(ctx.cur_wall[f] - 1U);
        }
        if (t37 >= 34 && t37 < 37) {
            ctx.cur_aka_wall &= static_cast<mahcu::u8>(~(1U << static_cast<mahcu::u32>(t37 - 34)));
        }
        detail::sp_eval_discard(
            ctx,
            nhm,
            nhp,
            nhs,
            nhz,
            ndk,
            2,
            1,
            d1.item_tp[ii],
            d1.item_wp[ii],
            d1.item_ev[ii]
        );
    }
}

namespace detail {

template <typename Writer>
inline void mortal_sh3_finalize_job_writer(
    const State& st,
    const Tables& tables,
    MortalSh3Job& job,
    const MortalSh3Depth1Cand* d1_cands,
    Writer& w,
    u8* out_mask46,
    bool apply_agari_guard_mask
) noexcept {
    if (job.depth1_split && job.depth1_cand_base >= 0 && job.n_left > 0 && !job.fallback_only) {
        const int T = job.T;
        for (int ci = 0; ci < job.nc; ++ci) {
            const MortalSh3Depth1Cand& d1 = d1_cands[job.depth1_cand_base + ci];
            SpCandSummary& cs = job.cands[ci];
            if (d1.n_items <= 0) {
                for (int t = 0; t < T; ++t) {
                    cs.tp[t] = 0.0F;
                    cs.wp[t] = 0.0F;
                    cs.ev[t] = 0.0F;
                }
                continue;
            }
            const int sreq_c = (d1.sum_req < 124) ? d1.sum_req : 123;
            float m_row[kMortalMaxSpTurns];
            float acc = 1.0F;
            m_row[0] = 1.0F;
            for (int j = 0; j + 1 < T; ++j) {
                const int num = job.n_left - sreq_c - j;
                const int den = job.n_left - j;
                if (num > 0 && den > 0) {
                    acc *= static_cast<float>(num) / static_cast<float>(den);
                    m_row[j + 1] = acc;
                } else {
                    acc = 0.0F;
                    m_row[j + 1] = 0.0F;
                }
            }
            float g_tp[kMortalMaxSpTurns] = {};
            float g_wp[kMortalMaxSpTurns] = {};
            float g_ev[kMortalMaxSpTurns] = {};
            for (int i = 0; i < d1.n_items; ++i) {
                const int cnt = static_cast<int>(d1.item_cnt[i]);
                const float* tp_row = job.tsumo_p[cnt - 1];
                const float* c_tp = d1.item_tp[i];
                const float* c_wp = d1.item_wp[i];
                const float* c_ev = d1.item_ev[i];
                for (int t = 0; t < T; ++t) {
                    const float m = m_row[t];
                    if (m <= 0.0F) {
                        break;
                    }
                    const float wt = tp_row[t] * m;
                    if (t + 1 < T) {
                        g_tp[t] += wt * c_tp[t + 1];
                        g_wp[t] += wt * c_wp[t + 1];
                        g_ev[t] += wt * c_ev[t + 1];
                    }
                }
            }
            float s_tp = 0.0F;
            float s_wp = 0.0F;
            float s_ev = 0.0F;
            for (int t = T - 1; t >= 0; --t) {
                s_tp += g_tp[t];
                s_wp += g_wp[t];
                s_ev += g_ev[t];
                const float m = m_row[t];
                if (m > 0.0F) {
                    const float inv_m = 1.0F / m;
                    cs.tp[t] = s_tp * inv_m;
                    cs.wp[t] = s_wp * inv_m;
                    cs.ev[t] = s_ev * inv_m;
                } else {
                    cs.tp[t] = 0.0F;
                    cs.wp[t] = 0.0F;
                    cs.ev[t] = 0.0F;
                }
            }
        }
    }

    w.zero_all();
    emit_base_obs(st, job.sm, false, w);
    if (job.fallback_only) {
        run_sp_fallback_ev(job.sm.ext, tables, w);
    } else if (job.n_left > 0) {
        emit_sp_cand_channels(job.cands, job.nc, 3, job.T, job.can_disc_orig, w);
    }
    if (apply_agari_guard_mask) {
        apply_agari_guard_mask_if_needed(st, job.sm.ext, tables, out_mask46);
    }
    w.flush();
}

}  // namespace detail

// Phase C: deterministic depth-1 reduction + packed obs emission for one sh==3 hand.
inline void mortal_sh3_finalize_job_packed(
    const mahcu::State& st,
    const mahcu::Tables& tables,
    MortalSh3Job& job,
    const MortalSh3Depth1Cand* d1_cands,
    std::uint32_t* out_bin_34x30,
    float* out_cont_34x81,
    std::uint8_t* out_mask46,
    bool apply_agari_guard_mask
) noexcept {
    detail::ObsWriterPacked w{};
    w.out_bin = out_bin_34x30;
    w.out_cont = out_cont_34x81;
    detail::mortal_sh3_finalize_job_writer(
        st,
        tables,
        job,
        d1_cands,
        w,
        out_mask46,
        apply_agari_guard_mask
    );
}

// Phase C: deterministic depth-1 reduction + unpacked NLC obs emission for one sh==3 hand.
inline void mortal_sh3_finalize_job_unpacked(
    const mahcu::State& st,
    const mahcu::Tables& tables,
    MortalSh3Job& job,
    const MortalSh3Depth1Cand* d1_cands,
    float* out_obs_nlc,
    std::uint8_t* out_mask46,
    bool apply_agari_guard_mask
) noexcept {
    detail::ObsWriter<true> w{out_obs_nlc};
    detail::mortal_sh3_finalize_job_writer(
        st,
        tables,
        job,
        d1_cands,
        w,
        out_mask46,
        apply_agari_guard_mask
    );
}

// Exact CPU unpacker from packed (uint32[34, 30], float32[34, 81]) -> NLC float32[34, 1012].
inline void unpack_mortal_packed_single_cpu(
    const std::uint32_t* in_bin_34x30,
    const float* in_cont_34x81,
    float* out_nlc_34x1012
) noexcept {
    if (in_bin_34x30 == nullptr || in_cont_34x81 == nullptr || out_nlc_34x1012 == nullptr) {
        return;
    }
    for (int col = 0; col < kMortalLen; ++col) {
        const std::uint32_t* b_row = in_bin_34x30 +
            static_cast<std::size_t>(col) * static_cast<std::size_t>(kMortalPackedBinWords);
        const float* c_row = in_cont_34x81 +
            static_cast<std::size_t>(col) * static_cast<std::size_t>(kMortalPackedContCh);
        float* dst =
            out_nlc_34x1012 + static_cast<std::size_t>(col) * static_cast<std::size_t>(kMortalInCh);
        for (int ch = 0; ch < kMortalInCh; ++ch) {
            const int bi =
                static_cast<int>(detail::kPackedChanMap.bin_idx[static_cast<std::size_t>(ch)]);
            if (bi >= 0) {
                dst[ch] = (((b_row[bi >> 5] >> static_cast<std::uint32_t>(bi & 31)) & 1U) != 0U)
                    ? 1.0F
                    : 0.0F;
            } else {
                const int ci =
                    static_cast<int>(detail::kPackedChanMap.cont_idx[static_cast<std::size_t>(ch)]);
                dst[ch] = c_row[ci];
            }
        }
    }
}
}  // namespace hydra3::tpu_ext
