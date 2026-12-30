#pragma once

namespace hydra3::tpu_ext {
struct Eps2DPackJob {
    bool valid = false;
    bool sparse_tail = false;
    Eps2DLayout L{};
    int n_valid = 0;
    std::int32_t* i32_ptr = nullptr;
    float* f32_ptr = nullptr;
    std::int16_t* i16_ptr = nullptr;
    const std::int32_t* rc_src = nullptr;
    const float* rs_src = nullptr;
    const std::int32_t* sc_src = nullptr;
    const float* ss_src = nullptr;
    const std::int32_t* tc_src = nullptr;
    const std::int32_t* ec_src = nullptr;
    const float* es_src = nullptr;
    const std::int16_t* ra_src = nullptr;
    const std::int32_t* tcat_src = nullptr;
    const float* tscl_src = nullptr;
    const std::int32_t* tcod_src = nullptr;
    const float* dex_src = nullptr;
    const std::int32_t* acol_src = nullptr;
    const float* aex_src = nullptr;
    const float* prio_src = nullptr;
    const std::int32_t* n_events_src = nullptr;
    const std::int32_t* n_trans_src = nullptr;
    const std::int32_t* n_actions_src = nullptr;

    [[nodiscard]] int total_items() const noexcept {
        return valid ? (L.n_tiles + L.n_super + L.n_sp4) : 0;
    }

    bool prepare(
        const EpsilonBatchBuffers& eb,
        int b_pad_in,
        int n_valid_in,
        Eps2DPack& out,
        bool use_sparse_tail = false
    ) {
        if (!eb.rel_attr_only || b_pad_in <= 0 || eb.max_ev < 0 || eb.max_ev > 128 ||
            eb.max_tr <= 0 || eb.max_tr > 128 || eb.max_act <= 0 || eb.max_act > 63) {
            out.valid = false;
            valid = false;
            return false;
        }
        L = compute_eps_2d_layout(b_pad_in, eb.max_ev, eb.max_tr, eb.max_act);
        out.ensure(L);
        out.valid = true;
        valid = true;
        sparse_tail = use_sparse_tail;
        n_valid = std::clamp((n_valid_in < 0) ? L.bsz : n_valid_in, 0, L.bsz);

        i32_ptr = out.i32_2d.ptr;
        f32_ptr = out.f32_2d.ptr;
        i16_ptr = out.i16_2d.ptr;

        rc_src = eb.round_cat.data();
        rs_src = eb.round_scalar.data();
        sc_src = eb.seat_cat.data();
        ss_src = eb.seat_scalar.data();
        tc_src = eb.tile_cat.data();
        ec_src = eb.event_cat.data();
        es_src = eb.event_scalar.data();
        ra_src = eb.rel_attr.data();
        tcat_src = eb.trans_cat.data();
        tscl_src = eb.trans_scalar.data();
        tcod_src = eb.trans_code.data();
        dex_src = eb.discard_exact.data();
        acol_src = eb.action_col.data();
        aex_src = eb.action_exact.data();
        prio_src = eb.prior.data();
        n_events_src = eb.n_events.data();
        n_trans_src = eb.n_trans.data();
        n_actions_src = eb.n_actions.data();

        // 6. Meta block [n_meta_rows, 256]: tiny (< 1 us), populate inline using valid prefix only.
        std::int32_t* const meta_base = i32_ptr + static_cast<std::size_t>(L.meta_r0) * 256U;
        std::memset(
            meta_base,
            0,
            static_cast<std::size_t>(L.n_meta_rows) * 256U * sizeof(std::int32_t)
        );
        if (n_valid > 0) {
            std::memcpy(
                meta_base,
                n_events_src,
                static_cast<std::size_t>(n_valid) * sizeof(std::int32_t)
            );
            std::memcpy(
                meta_base + static_cast<std::size_t>(L.n_b256) * 256U,
                n_actions_src,
                static_cast<std::size_t>(n_valid) * sizeof(std::int32_t)
            );
        }
        return true;
    }

    void run_item(int idx) const noexcept {
        const int max_ev = L.max_ev;
        const int max_tr = L.max_tr;
        const int max_act = L.max_act;
        const int s_len = L.s_len;
        const int bg = L.bg;
        const int n_tiles = L.n_tiles;
        const int n_t_256 = L.n_t_256;
        const int e_slot = L.e_slot;
        const int n_e_256 = L.n_e_256;
        const int g_per_e256 = 2 * L.e_per_blk;
        const int n_scl_rows = L.n_scl_rows;
        const int n_ra_256 = L.n_ra_256;
        const int s_chunks = L.s_chunks;
        const int t_slot = L.t_slot;
        const int g_pack = L.g_pack;
        const int n_super = L.n_super;

        if (idx < n_tiles) {
            const int tile = idx;
            const int g0 = tile * bg;

            // 1. gp_cat [n_tiles, 24, 256]
            std::int32_t* const gp =
                i32_ptr + static_cast<std::size_t>(L.gp_cat_r0 + tile * 24) * 256U;
            std::memset(gp, 0, 24U * 256U * sizeof(std::int32_t));
            for (int gi = 0; gi < bg; ++gi) {
                const int g = g0 + gi;
                if (g >= n_valid) {
                    break;
                }
                const std::int32_t* const rrow =
                    rc_src + static_cast<std::size_t>(g) * static_cast<std::size_t>(kEpsRoundCatW);
                for (int c = 0; c < kEpsRoundCatW; ++c) {
                    gp[static_cast<std::size_t>(c) * 256U + static_cast<std::size_t>(gi)] = rrow[c];
                }
                const std::int32_t* const sbase = sc_src +
                    static_cast<std::size_t>(g) * 4U * static_cast<std::size_t>(kEpsSeatCatW);
                const int scol0 = 144 + gi * 4;
                for (int seat = 0; seat < 4; ++seat) {
                    const std::int32_t* const srow = sbase +
                        static_cast<std::size_t>(seat) * static_cast<std::size_t>(kEpsSeatCatW);
                    const auto col = static_cast<std::size_t>(scol0 + seat);
                    for (int c = 0; c < kEpsSeatCatW; ++c) {
                        gp[static_cast<std::size_t>(c) * 256U + col] = srow[c];
                    }
                }
            }

            // 2. t_cat [n_tiles, n_t_256, 24, 256]
            for (int tb = 0; tb < n_t_256; ++tb) {
                std::int32_t* const tv = i32_ptr +
                    static_cast<std::size_t>(L.t_cat_r0 + (tile * n_t_256 + tb) * 24) * 256U;
                std::memset(tv, 0, 24U * 256U * sizeof(std::int32_t));
                for (int half = 0; half < 2; ++half) {
                    for (int pg = 0; pg < 2; ++pg) {
                        const int g = g0 + tb * 4 + half * 2 + pg;
                        if (g >= n_valid) {
                            continue;
                        }
                        const std::int32_t* const tbase = tc_src +
                            static_cast<std::size_t>(g) * 34U *
                                static_cast<std::size_t>(kEpsTileCatW);
                        const int col0 = half * 128 + pg * 34;
                        for (int ti = 0; ti < 34; ++ti) {
                            const std::int32_t* const trow = tbase +
                                static_cast<std::size_t>(ti) *
                                    static_cast<std::size_t>(kEpsTileCatW);
                            const auto col = static_cast<std::size_t>(col0 + ti);
                            for (int c = 0; c < kEpsTileCatW; ++c) {
                                tv[static_cast<std::size_t>(c) * 256U + col] = trow[c];
                            }
                        }
                    }
                }
            }

            // 3. e_cat [n_tiles, n_e_256, 16, 256]
            if (max_ev > 0) {
                for (int eb_i = 0; eb_i < n_e_256; ++eb_i) {
                    std::int32_t* const ev_dst = i32_ptr +
                        static_cast<std::size_t>(L.e_cat_r0 + (tile * n_e_256 + eb_i) * 16) * 256U;
                    std::memset(ev_dst, 0, 16U * 256U * sizeof(std::int32_t));
                    for (int jg = 0; jg < g_per_e256; ++jg) {
                        const int g = g0 + eb_i * g_per_e256 + jg;
                        if (g >= n_valid) {
                            break;
                        }
                        const int ev_lim =
                            sparse_tail ? std::clamp(n_events_src[g], 0, max_ev) : max_ev;
                        const std::int32_t* const ebase = ec_src +
                            static_cast<std::size_t>(g) * static_cast<std::size_t>(max_ev) *
                                static_cast<std::size_t>(kEpsEventCatW);
                        const int col0 = jg * e_slot;
                        for (int e = 0; e < ev_lim; ++e) {
                            const std::int32_t* const erow = ebase +
                                static_cast<std::size_t>(e) *
                                    static_cast<std::size_t>(kEpsEventCatW);
                            const auto col = static_cast<std::size_t>(col0 + e);
                            for (int c = 0; c < kEpsEventCatW; ++c) {
                                ev_dst[static_cast<std::size_t>(c) * 256U + col] = erow[c];
                            }
                        }
                    }
                }
            }

            // 7. scl_st [n_tiles, n_scl_rows, 256]
            float* const scl =
                f32_ptr + static_cast<std::size_t>(L.scl_st_r0 + tile * n_scl_rows) * 256U;
            std::memset(scl, 0, static_cast<std::size_t>(n_scl_rows) * 256U * sizeof(float));
            for (int gi = 0; gi < bg; ++gi) {
                const int g = g0 + gi;
                if (g >= n_valid) {
                    break;
                }
                scl[static_cast<std::size_t>(gi)] = rs_src[g];
                const float* const ss_g = ss_src +
                    static_cast<std::size_t>(g) * 4U * static_cast<std::size_t>(kEpsSeatScalarW);
                const int scol0 = 144 + gi * 4;
                for (int seat = 0; seat < 4; ++seat) {
                    const auto col = static_cast<std::size_t>(scol0 + seat);
                    scl[256U + col] = ss_g[seat * 2];
                    scl[512U + col] = ss_g[seat * 2 + 1];
                }
            }
            if (max_ev > 0) {
                for (int eb_i = 0; eb_i < n_e_256; ++eb_i) {
                    float* const row_dst = scl + static_cast<std::size_t>(8 + eb_i) * 256U;
                    for (int jg = 0; jg < g_per_e256; ++jg) {
                        const int g = g0 + eb_i * g_per_e256 + jg;
                        if (g >= n_valid) {
                            break;
                        }
                        const int ev_lim =
                            sparse_tail ? std::clamp(n_events_src[g], 0, max_ev) : max_ev;
                        if (ev_lim > 0) {
                            std::memcpy(
                                row_dst + static_cast<std::size_t>(jg * e_slot),
                                es_src +
                                    static_cast<std::size_t>(g) * static_cast<std::size_t>(max_ev),
                                static_cast<std::size_t>(ev_lim) * sizeof(float)
                            );
                        }
                    }
                }
            }

            // 10. ra_i16 [n_tiles, n_ra_256, 16, 256]
            for (int rb = 0; rb < n_ra_256; ++rb) {
                std::int16_t* const rv = i16_ptr +
                    static_cast<std::size_t>(L.ra_i16_r0 + (tile * n_ra_256 + rb) * 16) * 256U;
                std::memset(rv, 0, 16U * 256U * sizeof(std::int16_t));
                if (s_chunks == 1) {
                    for (int half = 0; half < 2; ++half) {
                        const int g = g0 + rb * 2 + half;
                        if (g >= n_valid) {
                            break;
                        }
                        const int s_lim = sparse_tail
                            ? std::min(kEpsFixed + std::clamp(n_events_src[g], 0, max_ev), s_len)
                            : s_len;
                        const std::int16_t* const rbase = ra_src +
                            static_cast<std::size_t>(g) * static_cast<std::size_t>(s_len) *
                                static_cast<std::size_t>(kEpsRelAttrW);
                        const int col0 = half * 128;
                        for (int s = 0; s < s_lim; ++s) {
                            const std::int16_t* const srow = rbase +
                                static_cast<std::size_t>(s) *
                                    static_cast<std::size_t>(kEpsRelAttrW);
                            const auto col = static_cast<std::size_t>(col0 + s);
                            for (int c = 0; c < kEpsRelAttrW; ++c) {
                                rv[static_cast<std::size_t>(c) * 256U + col] = srow[c];
                            }
                        }
                    }
                } else {
                    const int g = g0 + rb;
                    if (g < n_valid) {
                        const int s_lim = sparse_tail
                            ? std::min(kEpsFixed + std::clamp(n_events_src[g], 0, max_ev), s_len)
                            : s_len;
                        const std::int16_t* const rbase = ra_src +
                            static_cast<std::size_t>(g) * static_cast<std::size_t>(s_len) *
                                static_cast<std::size_t>(kEpsRelAttrW);
                        for (int s = 0; s < s_lim; ++s) {
                            const std::int16_t* const srow = rbase +
                                static_cast<std::size_t>(s) *
                                    static_cast<std::size_t>(kEpsRelAttrW);
                            const auto col = static_cast<std::size_t>(s);
                            for (int c = 0; c < kEpsRelAttrW; ++c) {
                                rv[static_cast<std::size_t>(c) * 256U + col] = srow[c];
                            }
                        }
                    }
                }
            }
        } else if (idx < n_tiles + n_super) {
            const int sup = idx - n_tiles;
            const int g0 = sup * g_pack;

            // 4a. tc_st [n_super, 40, 256]
            std::int32_t* const tc_v =
                i32_ptr + static_cast<std::size_t>(L.tc_st_r0 + sup * 40) * 256U;
            std::memset(tc_v, 0, 40U * 256U * sizeof(std::int32_t));
            // 4b. cand_cat_st [n_super, 24, 256]
            std::int32_t* const cc_v =
                i32_ptr + static_cast<std::size_t>(L.cand_cat_st_r0 + sup * 24) * 256U;
            std::memset(cc_v, 0, 24U * 256U * sizeof(std::int32_t));
            // 8. cand_cont_st [n_super, 16, 256]
            float* const cf_v =
                f32_ptr + static_cast<std::size_t>(L.cand_cont_st_r0 + sup * 16) * 256U;
            std::memset(cf_v, 0, 16U * 256U * sizeof(float));

            for (int jg = 0; jg < g_pack; ++jg) {
                const int g = g0 + jg;
                if (g >= n_valid) {
                    break;
                }
                const int tr_lim = sparse_tail ? std::clamp(n_trans_src[g], 0, max_tr) : max_tr;
                const int col0 = jg * t_slot;
                const std::int32_t* const cod_g = tcod_src +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(max_tr) *
                        static_cast<std::size_t>(kEpsFixed);
                const std::int32_t* const cat_g = tcat_src +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(max_tr) *
                        static_cast<std::size_t>(kEpsTransCatW);
                const float* const scl_g = tscl_src +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(max_tr) *
                        static_cast<std::size_t>(kEpsTransScalarW);
                const float* const dex_g = dex_src +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(max_tr) *
                        static_cast<std::size_t>(kEpsDiscardExactW);
                for (int t = 0; t < tr_lim; ++t) {
                    const auto col = static_cast<std::size_t>(col0 + t);
                    const std::int32_t* const cod_row =
                        cod_g + static_cast<std::size_t>(t) * static_cast<std::size_t>(kEpsFixed);
                    for (int c = 0; c < kEpsFixed; ++c) {
                        tc_v[static_cast<std::size_t>(c) * 256U + col] = cod_row[c];
                    }
                    const std::int32_t* const cat_row = cat_g +
                        static_cast<std::size_t>(t) * static_cast<std::size_t>(kEpsTransCatW);
                    for (int c = 0; c < kEpsTransCatW; ++c) {
                        cc_v[static_cast<std::size_t>(c) * 256U + col] = cat_row[c];
                    }
                    const float* const scl_row = scl_g +
                        static_cast<std::size_t>(t) * static_cast<std::size_t>(kEpsTransScalarW);
                    for (int c = 0; c < kEpsTransScalarW; ++c) {
                        cf_v[static_cast<std::size_t>(2 + c) * 256U + col] = scl_row[c];
                    }
                    const float* const dex_row = dex_g +
                        static_cast<std::size_t>(t) * static_cast<std::size_t>(kEpsDiscardExactW);
                    for (int c = 0; c < kEpsDiscardExactW; ++c) {
                        cf_v[static_cast<std::size_t>(8 + c) * 256U + col] = dex_row[c];
                    }
                }
            }
        } else {
            const int sp4 = idx - n_tiles - n_super;
            const int g0 = sp4 * 4;

            // 5. ac_4g [n_sp4, 8, 256]
            std::int32_t* const ac_v =
                i32_ptr + static_cast<std::size_t>(L.ac_4g_r0 + sp4 * 8) * 256U;
            std::memset(ac_v, 0, 8U * 256U * sizeof(std::int32_t));
            // 9. ae_4g [n_sp4, 16, 256]
            float* const ae_v = f32_ptr + static_cast<std::size_t>(L.ae_4g_r0 + sp4 * 16) * 256U;
            std::memset(ae_v, 0, 16U * 256U * sizeof(float));

            for (int jg = 0; jg < 4; ++jg) {
                const int g = g0 + jg;
                if (g >= n_valid) {
                    break;
                }
                const int act_lim =
                    sparse_tail ? std::clamp(n_actions_src[g], 0, max_act) : max_act;
                const int col0 = jg * 64;
                const std::int32_t* const ac_g = acol_src +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(max_act) *
                        static_cast<std::size_t>(kEpsActionColW);
                const float* const ae_g = aex_src +
                    static_cast<std::size_t>(g) * static_cast<std::size_t>(max_act) *
                        static_cast<std::size_t>(kEpsActionExactW);
                for (int a = 0; a < act_lim; ++a) {
                    const auto col = static_cast<std::size_t>(col0 + a);
                    const std::int32_t* const ac_row = ac_g +
                        static_cast<std::size_t>(a) * static_cast<std::size_t>(kEpsActionColW);
                    for (int c = 0; c < kEpsActionColW; ++c) {
                        ac_v[static_cast<std::size_t>(c) * 256U + col] = ac_row[c];
                    }
                    const float* const ae_row = ae_g +
                        static_cast<std::size_t>(a) * static_cast<std::size_t>(kEpsActionExactW);
                    for (int c = 0; c < kEpsActionExactW; ++c) {
                        ae_v[static_cast<std::size_t>(c) * 256U + col] = ae_row[c];
                    }
                }
                if (act_lim > 0) {
                    std::memcpy(
                        ae_v + 10U * 256U + static_cast<std::size_t>(col0),
                        prio_src + static_cast<std::size_t>(g) * static_cast<std::size_t>(max_act),
                        static_cast<std::size_t>(act_lim) * sizeof(float)
                    );
                }
            }
        }
    }
};

// Multi-threaded 100% bit-exact C++ implementation of `pack_eps_dict_to_2d` (`epsilon_vmem.py`).
template <typename ParallelExec>
inline void pack_epsilon_2d_with_executor(
    const EpsilonBatchBuffers& eb,
    int b_pad_in,
    Eps2DPack& out,
    ParallelExec&& exec_fn,
    int n_valid_in = -1,
    bool sparse_tail = false
) {
    Eps2DPackJob job{};
    if (!job.prepare(eb, b_pad_in, n_valid_in, out, sparse_tail)) {
        return;
    }
    exec_fn(job.total_items(), [&](int lo, int hi) noexcept {
        for (int idx = lo; idx < hi; ++idx) {
            job.run_item(idx);
        }
    });
}
}  // namespace hydra3::tpu_ext
