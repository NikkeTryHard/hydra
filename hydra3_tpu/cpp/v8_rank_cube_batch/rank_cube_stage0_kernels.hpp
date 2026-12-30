#pragma once

namespace hydra3::tpu::v8 {
namespace detail {

struct alignas(64) Stage0Workspace {
    RootWorkspace rc;
    double phi[kMaxRankCubeWorlds * kMaxRankCubeFeatures];
    double p_norm[kMaxRankCubeWorlds];
    double scaled[kMaxRankCubeWorlds];
    double w_hid[kMaxRankCubeWorlds];
    double w_stage[kMaxRankCubeTarget];
    std::int32_t idx_stage[kMaxRankCubeTarget];
    std::uint8_t valid_mask[kMaxRankCubeWorlds];

    void init_scratch() noexcept {
        std::fill_n(w_hid, kMaxRankCubeWorlds, 0.0);
    }
};

struct alignas(64) Stage2Workspace {
    RootWorkspace rc;
    double phi_pair[kMaxRankCubeWorlds];
    double w_hid[kMaxRankCubeWorlds];
    double w_stage[kMaxRankCubeTarget];
    std::int32_t idx_stage[kMaxRankCubeTarget];
    std::uint8_t valid_mask[kMaxRankCubeWorlds];

    void init_scratch() noexcept {
        std::fill_n(w_hid, kMaxRankCubeWorlds, 0.0);
    }
};

inline bool compute_masked_softmax_p_norm(
    const std::uint8_t* HYDRA3_RC_RESTRICT wv_g,
    const double* HYDRA3_RC_RESTRICT lw_g,
    int K_prop,
    double temp,
    Stage0Workspace& ws,
    double& ess_frac_out
) noexcept {
    if (lw_g == nullptr || K_prop <= 0) {
        std::fill_n(ws.valid_mask, std::max(0, K_prop), std::uint8_t{0});
        std::fill_n(ws.p_norm, std::max(0, K_prop), 0.0);
        ess_frac_out = 0.0;
        return false;
    }
    const double safe_temp = std::isfinite(temp) ? temp : 1.0;
    const double inv_temp = 1.0 / std::max(safe_temp, 1.0e-6);
    int n_v = 0;
    double mx_raw = -std::numeric_limits<double>::infinity();
    for (int k = 0; k < K_prop; ++k) {
        const bool ok = (wv_g == nullptr || wv_g[k] > 0U) && std::isfinite(lw_g[k]);
        ws.valid_mask[k] = ok ? std::uint8_t{1} : std::uint8_t{0};
        if (ok) {
            ++n_v;
            const double sc = lw_g[k] * inv_temp;
            ws.scaled[k] = sc;
            if (sc > mx_raw) {
                mx_raw = sc;
            }
        }
    }
    if (n_v == 0) {
        std::fill_n(ws.p_norm, K_prop, 0.0);
        ess_frac_out = 0.0;
        return false;
    }
    const double mx = std::isfinite(mx_raw) ? mx_raw : 0.0;
    double se = 0.0;
    for (int k = 0; k < K_prop; ++k) {
        if (ws.valid_mask[k] != 0U) {
            const double d = std::clamp(ws.scaled[k] - mx, -700.0, 0.0);
            const double e = std::exp(d);
            ws.p_norm[k] = e;
            se += e;
        } else {
            ws.p_norm[k] = 0.0;
        }
    }
    const bool use_soft = (se > 1.0e-300);
    const double unif = 1.0 / static_cast<double>(n_v);
    double sum_p2 = 0.0;
    double row_sum = 0.0;
    for (int k = 0; k < K_prop; ++k) {
        if (ws.valid_mask[k] != 0U) {
            const double p_eff = use_soft ? (ws.p_norm[k] / se) : unif;
            ws.p_norm[k] = p_eff;
            sum_p2 += p_eff * p_eff;
            row_sum += p_eff;
        }
    }
    ess_frac_out = (1.0 / std::max(sum_p2, 1.0e-300)) / static_cast<double>(n_v);
    if (!(row_sum > 0.0)) {
        std::fill_n(ws.p_norm, K_prop, 0.0);
        return false;
    }
    const double norm_den = std::max(row_sum, 1.0e-300);
    for (int k = 0; k < K_prop; ++k) {
        ws.p_norm[k] /= norm_den;
    }
    return true;
}

inline void compute_ess_slot_and_hidden(
    const std::int32_t* HYDRA3_RC_RESTRICT idx,
    const double* HYDRA3_RC_RESTRICT w,
    int k_len,
    int K_prop,
    double* HYDRA3_RC_RESTRICT w_hid,
    double& ess_slot_out,
    double& ess_hid_out
) noexcept {
    double w_sum = 0.0;
    for (int j = 0; j < k_len; ++j) {
        if (std::isfinite(w[j]) && w[j] > 0.0) {
            w_sum += w[j];
        }
    }
    if (!(w_sum > 0.0)) {
        ess_slot_out = 0.0;
        ess_hid_out = 0.0;
        return;
    }
    const double denom = std::max(w_sum, 1.0e-300);
    double sum_slot_sq = 0.0;
    int touched[kMaxRankCubeTarget];
    int n_touched = 0;
    for (int j = 0; j < k_len; ++j) {
        const double wj = (std::isfinite(w[j]) && w[j] > 0.0) ? (w[j] / denom) : 0.0;
        sum_slot_sq += wj * wj;
        if (wj > 0.0) {
            const int h = idx[j];
            if (h >= 0 && h < K_prop && h < kMaxRankCubeWorlds) {
                if (w_hid[h] == 0.0) {
                    touched[n_touched++] = h;
                }
                w_hid[h] += wj;
            }
        }
    }
    double sum_hid_sq = 0.0;
    for (int t = 0; t < n_touched; ++t) {
        const int h = touched[t];
        const double wh = w_hid[h];
        sum_hid_sq += wh * wh;
        w_hid[h] = 0.0;
    }
    ess_slot_out = 1.0 / std::max(sum_slot_sq, 1.0e-300);
    ess_hid_out = 1.0 / std::max(sum_hid_sq, 1.0e-300);
}

inline int build_sparse_ctrl_and_phi_diff(
    const RankCubeStage0Inputs& in,
    std::int32_t g,
    const double payoff[4],
    double* HYDRA3_RC_RESTRICT ctrl_g,
    double* HYDRA3_RC_RESTRICT phi_g
) noexcept {
    const int K_prop = in.K_prop;
    const int M_sl = in.M_sl;
    const auto gu = static_cast<std::size_t>(g);
    const auto ku = static_cast<std::size_t>(K_prop);
    const auto mu = static_cast<std::size_t>(M_sl);
    if (M_sl <= 0 || in.sl_faces == nullptr || in.phys_u32 == nullptr) {
        if (ctrl_g != nullptr && M_sl > 0) {
            std::fill_n(ctrl_g, ku * mu, 0.0);
        }
        return 0;
    }

    const std::int32_t* sl_g = in.sl_faces + gu * mu;
    std::uint64_t bit_m_buf[kMaxStackShortlist]{};
    std::uint64_t all_sl_bits = 0ULL;
    bool has_pad_other = false;
    const bool inc_valid = (sl_g[0] >= 0 && sl_g[0] < 34);
    for (int c = 0; c < M_sl; ++c) {
        const std::uint64_t bm = face_to_bit(sl_g[c]);
        if (c < kMaxStackShortlist) {
            bit_m_buf[c] = bm;
        }
        all_sl_bits |= bm;
        if (c > 0 && bm == 0ULL) {
            has_pad_other = true;
        }
    }
    const bool mix_g = (in.has_non_discard != nullptr) && (in.has_non_discard[gu] != 0U);
    const bool need_zero = mix_g && inc_valid && !has_pad_other;
    const int d_other = std::min(M_sl - 1, kMaxRankCubeFeatures);
    const int d_tot = std::min(d_other + (need_zero ? 1 : 0), kMaxRankCubeFeatures);
    const auto du = static_cast<std::size_t>(d_tot);

    const std::uint16_t* tok_g =
        (in.tok_h != nullptr) ? (in.tok_h + gu * kRankCubeTokStride) : nullptr;
    const RootPublicState st = unpack_root_public_state(tok_g, payoff);
    const std::uint32_t* phys_g = in.phys_u32 + gu * ku * kRankCubePhysU32Stride;

    for (int w = 0; w < K_prop; ++w) {
        const auto wu = static_cast<std::size_t>(w);
        double* cw = (ctrl_g != nullptr) ? (ctrl_g + wu * mu) : nullptr;
        double* pw_phi = (d_tot > 0) ? (phi_g + wu * du) : nullptr;
        const std::uint32_t* pw = phys_g + wu * kRankCubePhysU32Stride;
        const std::uint64_t lr0 = static_cast<std::uint64_t>(pw[1]) |
            (static_cast<std::uint64_t>((pw[2] >> 2U) & 3U) << 32U);
        const std::uint64_t lr1 = static_cast<std::uint64_t>(pw[5]) |
            (static_cast<std::uint64_t>((pw[6] >> 2U) & 3U) << 32U);
        const std::uint64_t lr2 = static_cast<std::uint64_t>(pw[9]) |
            (static_cast<std::uint64_t>((pw[10] >> 2U) & 3U) << 32U);

        // Sparse fast path: 97.8%+ of worlds have zero legal Ron on any shortlist face.
        if (((lr0 | lr1 | lr2) & all_sl_bits) == 0ULL) {
            if (cw != nullptr) {
                std::fill_n(cw, mu, 0.0);
            }
            if (pw_phi != nullptr) {
                std::fill_n(pw_phi, du, 0.0);
            }
            continue;
        }

        double rp[3];
        for (int o = 0; o < 3; ++o) {
            const std::int64_t bp =
                static_cast<std::int64_t>((pw[o * 4 + 3] >> 14U) & 0x3FFU) * 10LL;
            rp[o] = static_cast<double>(((bp * st.mult[o] + 99LL) / 100LL) * 100LL);
        }

        auto eval_ctrl = [&](int c) noexcept -> double {
            const std::uint64_t bm = (c < kMaxStackShortlist) ? bit_m_buf[c] : face_to_bit(sl_g[c]);
            const bool h0 = (lr0 & bm) != 0ULL;
            const bool h1 = (lr1 & bm) != 0ULL;
            const bool h2 = (lr2 & bm) != 0ULL;
            if (!(h0 || h1 || h2)) {
                return 0.0;
            }
            const double g0 = h0 ? rp[0] : 0.0;
            const double g1 = h1 ? rp[1] : 0.0;
            const double g2 = h2 ? rp[2] : 0.0;
            const double hero_pay = (g0 + g1 + g2) + st.honba_pts;
            const double og0 = g0 + (h0 ? st.bonus_pts : 0.0);
            const double og1 = g1 + ((!h0 && h1) ? st.bonus_pts : 0.0);
            const double og2 = g2 + ((!h0 && !h1 && h2) ? st.bonus_pts : 0.0);
            const double u_post = soft_placement_utility(
                st.scores[0] - hero_pay,
                st.scores[1] + og0,
                st.scores[2] + og1,
                st.scores[3] + og2,
                st.sigma,
                payoff
            );
            return u_post - st.u_base;
        };

        const double c0_val = eval_ctrl(0);
        if (cw != nullptr) {
            cw[0] = c0_val;
        }
        for (int c = 1; c < M_sl; ++c) {
            const double cv = eval_ctrl(c);
            if (cw != nullptr) {
                cw[static_cast<std::size_t>(c)] = cv;
            }
            if (c - 1 < d_other) {
                pw_phi[static_cast<std::size_t>(c - 1)] = cv - c0_val;
            }
        }
        if (need_zero && d_other < d_tot) {
            pw_phi[static_cast<std::size_t>(d_other)] = -c0_val;
        }
    }
    return d_tot;
}

inline void gather_packed_stage(
    const std::uint8_t* HYDRA3_RC_RESTRICT w_src_row,
    const std::uint8_t* HYDRA3_RC_RESTRICT wv_src_row,
    const std::int32_t* HYDRA3_RC_RESTRICT idx_stage,
    const double* HYDRA3_RC_RESTRICT w_stage,
    int k_len,
    double w_scale,
    std::uint8_t* HYDRA3_RC_RESTRICT worlds_dst,
    std::uint8_t* HYDRA3_RC_RESTRICT wv_dst,
    double* HYDRA3_RC_RESTRICT weights_dst,
    std::int32_t* HYDRA3_RC_RESTRICT idx_dst
) noexcept {
    for (int j = 0; j < k_len; ++j) {
        const std::int32_t ix = idx_stage[j];
        const auto ju = static_cast<std::size_t>(j);
        const auto ixu = static_cast<std::size_t>(ix);
        const double wt = w_scale * w_stage[j];
        if (worlds_dst != nullptr && w_src_row != nullptr) {
            std::memcpy(
                worlds_dst + ju * kRankCubeWorldBytes,
                w_src_row + ixu * kRankCubeWorldBytes,
                kRankCubeWorldBytes
            );
        }
        if (weights_dst != nullptr) {
            weights_dst[ju] = wt;
        }
        if (wv_dst != nullptr) {
            const bool src_v = (wv_src_row == nullptr) || (wv_src_row[ixu] > 0U);
            wv_dst[ju] = (src_v && wt > 0.0) ? std::uint8_t{1} : std::uint8_t{0};
        }
        if (idx_dst != nullptr) {
            idx_dst[ju] = ix;
        }
    }
}

inline void zero_packed_stage(
    std::size_t k_len,
    std::uint8_t* worlds_dst,
    std::uint8_t* wv_dst,
    double* weights_dst,
    std::int32_t* idx_dst
) noexcept {
    if (worlds_dst != nullptr) {
        std::memset(worlds_dst, 0, k_len * kRankCubeWorldBytes);
    }
    if (wv_dst != nullptr) {
        std::memset(wv_dst, 0, k_len);
    }
    if (weights_dst != nullptr) {
        std::fill_n(weights_dst, k_len, 0.0);
    }
    if (idx_dst != nullptr) {
        std::fill_n(idx_dst, k_len, std::int32_t{0});
    }
}

template <typename Ws, typename RootFn>
inline void parallel_for_roots(std::int32_t count, int num_threads, RootFn&& root_fn) {
    if (count <= 0) {
        return;
    }
    const unsigned hw_raw = std::thread::hardware_concurrency();
    const int hw_cap = std::max(1, std::min<int>(hw_raw > 0U ? static_cast<int>(hw_raw) : 1, 32));
    const int req_t = (num_threads <= 0) ? std::min(hw_cap, 18) : std::min(num_threads, hw_cap);
    const int eff = std::min<int>(static_cast<int>(count), std::max(1, req_t));
    if (eff <= 1) {
        Ws ws;
        ws.init_scratch();
        for (std::int32_t g = 0; g < count; ++g) {
            root_fn(g, ws);
        }
        return;
    }
    std::atomic<std::int64_t> next{0};
    const std::int64_t lim = static_cast<std::int64_t>(count);
    const std::int64_t ch =
        std::clamp<std::int64_t>(lim / (static_cast<std::int64_t>(eff) * 4LL), 1LL, 4LL);
    auto worker = [&]() noexcept {
        Ws ws;
        ws.init_scratch();
        for (std::int64_t lo = next.fetch_add(ch, std::memory_order_relaxed); lo < lim;
             lo = next.fetch_add(ch, std::memory_order_relaxed)) {
            for (std::int64_t g = lo, hi = std::min(lo + ch, lim); g < hi; ++g) {
                root_fn(static_cast<std::int32_t>(g), ws);
            }
        }
    };
    std::vector<std::thread> ths;
    ths.reserve(static_cast<std::size_t>(eff - 1));
    for (int t = 1; t < eff; ++t) {
        try {
            ths.emplace_back(worker);
        } catch (...) {
            break;
        }
    }
    worker();
    for (std::thread& th : ths) {
        th.join();
    }
}

inline void run_stage0_root(
    const RankCubeStage0Inputs& in,
    const RankCubeStage0Config& cfg,
    const double payoff[4],
    RankCubeStage0Outputs& out,
    std::int32_t g,
    Stage0Workspace& ws
) noexcept {
    const int K_prop = in.K_prop;
    const int k0 = cfg.k0;
    const int k1 = cfg.k1;
    const auto gu = static_cast<std::size_t>(g);
    const auto ku = static_cast<std::size_t>(K_prop);
    const auto k0u = static_cast<std::size_t>(k0);
    const auto k1u = static_cast<std::size_t>(k1);
    const auto tot_u = k0u + k1u;

    const std::uint8_t* wv_g = (in.wv_raw != nullptr) ? (in.wv_raw + gu * ku) : nullptr;
    const double* lw_g = (in.lw_final != nullptr) ? (in.lw_final + gu * ku) : nullptr;
    double ess_frac = 0.0;
    const bool has_mass = compute_masked_softmax_p_norm(wv_g, lw_g, K_prop, cfg.temp, ws, ess_frac);
    if (out.p_norm_out != nullptr) {
        std::copy_n(ws.p_norm, ku, out.p_norm_out + gu * ku);
    }
    if (out.ess_frac_out != nullptr) {
        out.ess_frac_out[gu] = ess_frac;
    }

    double* ctrl_g = (out.ctrl_all_out != nullptr && in.M_sl > 0)
        ? (out.ctrl_all_out + gu * ku * static_cast<std::size_t>(in.M_sl))
        : nullptr;
    const int d_g = build_sparse_ctrl_and_phi_diff(in, g, payoff, ctrl_g, ws.phi);

    std::uint8_t* w_dst0 =
        (out.worlds_out != nullptr) ? (out.worlds_out + gu * tot_u * kRankCubeWorldBytes) : nullptr;
    std::uint8_t* wv_dst0 = (out.wv_out != nullptr) ? (out.wv_out + gu * tot_u) : nullptr;
    double* wt_dst0 = (out.weights_out != nullptr) ? (out.weights_out + gu * tot_u) : nullptr;
    std::int32_t* ix_dst0 = (out.idx_out != nullptr) ? (out.idx_out + gu * tot_u) : nullptr;

    if (!has_mass) {
        zero_packed_stage(tot_u, w_dst0, wv_dst0, wt_dst0, ix_dst0);
        if (out.ess_slot0_out != nullptr) {
            out.ess_slot0_out[gu] = 0.0;
        }
        if (out.ess_hid0_out != nullptr) {
            out.ess_hid0_out[gu] = 0.0;
        }
        return;
    }

    const std::uint64_t rs0 = (in.root_uids != nullptr)
        ? derive_joint_root_seed_u64(cfg.seed, in.root_uids[gu])
        : (cfg.seed ^
           (static_cast<std::uint64_t>(static_cast<std::uint32_t>(g)) * 0x9E3779B97F4A7C15ULL));
    const double tol = (std::isfinite(cfg.tol) && cfg.tol > 0.0) ? cfg.tol : 1.0e-12;
    const std::int32_t p_k = std::max<std::int32_t>(1, cfg.prefix_k);
    RankCubeBatchView v0{
        ws.p_norm,
        (d_g > 0) ? ws.phi : nullptr,
        ws.valid_mask,
        nullptr,
        1,
        K_prop,
        d_g,
        k0,
        p_k,
        cfg.rank_cap_mode,
        tol,
        cfg.seed,
        ws.idx_stage,
        nullptr,
        ws.w_stage,
        nullptr,
        &rs0
    };
    compress_root(v0, 0, ws.rc);

    if (out.ess_slot0_out != nullptr || out.ess_hid0_out != nullptr) {
        double es = 0.0;
        double eh = 0.0;
        compute_ess_slot_and_hidden(ws.idx_stage, ws.w_stage, k0, K_prop, ws.w_hid, es, eh);
        if (out.ess_slot0_out != nullptr) {
            out.ess_slot0_out[gu] = es;
        }
        if (out.ess_hid0_out != nullptr) {
            out.ess_hid0_out[gu] = eh;
        }
    }

    const std::uint8_t* w_src =
        (in.w_raw != nullptr) ? (in.w_raw + gu * ku * kRankCubeWorldBytes) : nullptr;
    const double w_scale = (k1 > 0) ? 0.5 : 1.0;
    gather_packed_stage(
        w_src,
        wv_g,
        ws.idx_stage,
        ws.w_stage,
        k0,
        w_scale,
        w_dst0,
        wv_dst0,
        wt_dst0,
        ix_dst0
    );

    if (k1 <= 0) {
        return;
    }
    std::uint8_t* w_dst1 = (w_dst0 != nullptr) ? (w_dst0 + k0u * kRankCubeWorldBytes) : nullptr;
    std::uint8_t* wv_dst1 = (wv_dst0 != nullptr) ? (wv_dst0 + k0u) : nullptr;
    double* wt_dst1 = (wt_dst0 != nullptr) ? (wt_dst0 + k0u) : nullptr;
    std::int32_t* ix_dst1 = (ix_dst0 != nullptr) ? (ix_dst0 + k0u) : nullptr;

    if (cfg.stage0_only) {
        if (k1 == k0) {
            if (w_dst1 != nullptr) {
                std::memcpy(w_dst1, w_dst0, k0u * kRankCubeWorldBytes);
            }
            if (wv_dst1 != nullptr) {
                std::memcpy(wv_dst1, wv_dst0, k0u);
            }
            if (wt_dst1 != nullptr) {
                std::copy_n(wt_dst0, k0u, wt_dst1);
            }
            if (ix_dst1 != nullptr) {
                std::copy_n(ix_dst0, k0u, ix_dst1);
            }
        } else {
            zero_packed_stage(k1u, w_dst1, wv_dst1, wt_dst1, ix_dst1);
        }
        return;
    }

    const std::uint64_t rs1 = (in.root_uids != nullptr)
        ? (rs0 ^ 0x9E3779B97F4A7C15ULL)
        : ((cfg.seed ^ 0xBF58476D1CE4E5B9ULL) ^
           (static_cast<std::uint64_t>(static_cast<std::uint32_t>(g)) * 0x94D049BB133111EBULL));
    RankCubeBatchView v1 = v0;
    v1.k_target = k1;
    v1.root_seeds = &rs1;
    compress_root(v1, 0, ws.rc);
    gather_packed_stage(
        w_src,
        wv_g,
        ws.idx_stage,
        ws.w_stage,
        k1,
        0.5,
        w_dst1,
        wv_dst1,
        wt_dst1,
        ix_dst1
    );
}
}  // namespace detail
}  // namespace hydra3::tpu::v8
