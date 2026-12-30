#pragma once

namespace hydra3::tpu::v8 {
namespace detail {

inline void run_stage2_item(
    const RankCubeStage2RecompInput& in,
    std::uint8_t* worlds_inout,
    std::uint8_t* wv_inout,
    double* weights_inout,
    double tol,
    double* ess_slot_out,
    double* ess_hid_out,
    std::int32_t* idx1_out,
    std::int32_t i,
    Stage2Workspace& ws
) noexcept {
    const std::int32_t gi = (in.global_roots != nullptr) ? in.global_roots[i] : i;
    const std::int32_t li = (in.local_roots != nullptr) ? in.local_roots[i] : i;
    const auto iu = static_cast<std::size_t>(i);
    const auto k1u = static_cast<std::size_t>(in.k1);
    if (gi < 0 || li < 0 || (in.G_global >= 0 && gi >= in.G_global) ||
        (in.G_local >= 0 && li >= in.G_local)) {
        if (ess_slot_out != nullptr) {
            ess_slot_out[iu] = 0.0;
        }
        if (ess_hid_out != nullptr) {
            ess_hid_out[iu] = 0.0;
        }
        if (idx1_out != nullptr) {
            std::fill_n(idx1_out + iu * k1u, k1u, std::int32_t{0});
        }
        return;
    }

    const int K_prop = in.K_prop;
    const int M_sl = in.M_sl;
    const int k0 = in.k0;
    const int k1 = in.k1;
    const auto giu = static_cast<std::size_t>(gi);
    const auto liu = static_cast<std::size_t>(li);
    const auto ku = static_cast<std::size_t>(K_prop);
    const auto k0u = static_cast<std::size_t>(k0);
    const auto row_slots = k0u + k1u;

    const std::uint8_t* wv_l = (in.wv_raw != nullptr) ? (in.wv_raw + liu * ku) : nullptr;
    const std::uint8_t* vm_src = (in.valid_mask != nullptr) ? (in.valid_mask + liu * ku) : wv_l;
    const double* p_l = (in.p_norm != nullptr) ? (in.p_norm + liu * ku) : nullptr;

    double p_sum = 0.0;
    for (int k = 0; k < K_prop; ++k) {
        const bool ok = (vm_src == nullptr || vm_src[k] > 0U);
        ws.valid_mask[k] = ok ? std::uint8_t{1} : std::uint8_t{0};
        if (ok && p_l != nullptr && std::isfinite(p_l[k]) && p_l[k] > 0.0) {
            p_sum += p_l[k];
        }
    }

    const std::size_t slot_base = giu * row_slots + k0u;
    std::uint8_t* w_dst1 =
        (worlds_inout != nullptr) ? (worlds_inout + slot_base * kRankCubeWorldBytes) : nullptr;
    std::uint8_t* wv_dst1 = (wv_inout != nullptr) ? (wv_inout + slot_base) : nullptr;
    double* wt_dst1 = (weights_inout != nullptr) ? (weights_inout + slot_base) : nullptr;
    std::int32_t* ix_dst1 = (idx1_out != nullptr) ? (idx1_out + iu * k1u) : nullptr;

    if (!(p_sum > 0.0) || p_l == nullptr) {
        zero_packed_stage(k1u, w_dst1, wv_dst1, wt_dst1, ix_dst1);
        if (ess_slot_out != nullptr) {
            ess_slot_out[iu] = 0.0;
        }
        if (ess_hid_out != nullptr) {
            ess_hid_out[iu] = 0.0;
        }
        return;
    }

    const std::int32_t c0 = (in.surv_cols != nullptr) ? in.surv_cols[iu * 2U] : -1;
    const std::int32_t c1 = (in.surv_cols != nullptr) ? in.surv_cols[iu * 2U + 1U] : -1;
    const bool has_c0 = (in.ctrl_all != nullptr && M_sl > 0 && c0 >= 0 && c0 < M_sl);
    const bool has_c1 = (in.ctrl_all != nullptr && M_sl > 0 && c1 >= 0 && c1 < M_sl);
    if (has_c0 || has_c1) {
        const auto mu = static_cast<std::size_t>(M_sl);
        const double* ctrl_l = in.ctrl_all + liu * ku * mu;
        const auto c0u = has_c0 ? static_cast<std::size_t>(c0) : 0U;
        const auto c1u = has_c1 ? static_cast<std::size_t>(c1) : 0U;
        for (int k = 0; k < K_prop; ++k) {
            const auto base = static_cast<std::size_t>(k) * mu;
            double v = 0.0;
            if (has_c0) {
                v += ctrl_l[base + c0u];
            }
            if (has_c1) {
                v -= ctrl_l[base + c1u];
            }
            ws.phi_pair[k] = v;
        }
    } else {
        std::fill_n(ws.phi_pair, ku, 0.0);
    }

    const std::uint64_t rs_i = (in.root_seeds != nullptr)
        ? in.root_seeds[iu]
        : derive_joint_root_seed_u64(in.seed, static_cast<std::uint64_t>(li));
    const double safe_tol = (std::isfinite(tol) && tol > 0.0) ? tol : 1.0e-12;
    RankCubeBatchView view{
        p_l,
        ws.phi_pair,
        ws.valid_mask,
        nullptr,
        1,
        K_prop,
        1,
        k1,
        16,
        true,
        safe_tol,
        in.seed,
        ws.idx_stage,
        nullptr,
        ws.w_stage,
        nullptr,
        &rs_i
    };
    compress_root(view, 0, ws.rc);

    if (ess_slot_out != nullptr || ess_hid_out != nullptr) {
        double es = 0.0;
        double eh = 0.0;
        compute_ess_slot_and_hidden(ws.idx_stage, ws.w_stage, k1, K_prop, ws.w_hid, es, eh);
        if (ess_slot_out != nullptr) {
            ess_slot_out[iu] = es;
        }
        if (ess_hid_out != nullptr) {
            ess_hid_out[iu] = eh;
        }
    }

    const std::uint8_t* w_src =
        (in.w_raw != nullptr) ? (in.w_raw + liu * ku * kRankCubeWorldBytes) : nullptr;
    gather_packed_stage(
        w_src,
        wv_l,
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

namespace hydra3::tpu::v8 {

inline void rank_cube_action_diff_stage0_batch(
    const RankCubeStage0Inputs& in,
    const RankCubeStage0Config& cfg,
    RankCubeStage0Outputs& out,
    int num_threads = 0
) {
    if (in.G <= 0 || cfg.k0 < 1 || cfg.k0 > kMaxRankCubeTarget || cfg.k1 < 0 ||
        cfg.k1 > kMaxRankCubeTarget || in.K_prop < 0 || in.K_prop > kMaxRankCubeWorlds ||
        in.M_sl < 0) {
        return;
    }
    if (in.K_prop == 0) {
        const auto gu = static_cast<std::size_t>(in.G);
        const auto tot = static_cast<std::size_t>(cfg.k0) + static_cast<std::size_t>(cfg.k1);
        detail::zero_packed_stage(
            gu * tot,
            out.worlds_out,
            out.wv_out,
            out.weights_out,
            out.idx_out
        );
        if (out.ess_frac_out != nullptr) {
            std::fill_n(out.ess_frac_out, gu, 0.0);
        }
        if (out.ess_slot0_out != nullptr) {
            std::fill_n(out.ess_slot0_out, gu, 0.0);
        }
        if (out.ess_hid0_out != nullptr) {
            std::fill_n(out.ess_hid0_out, gu, 0.0);
        }
        return;
    }
    double payoff[4] = {1.0, 0.6, 0.0, -1.2};
    if (std::isfinite(cfg.payoff[0]) && std::isfinite(cfg.payoff[1]) &&
        std::isfinite(cfg.payoff[2]) && std::isfinite(cfg.payoff[3])) {
        std::copy_n(cfg.payoff, 4, payoff);
    }
    detail::parallel_for_roots<detail::Stage0Workspace>(
        in.G,
        num_threads,
        [&](std::int32_t g, detail::Stage0Workspace& ws) noexcept {
            detail::run_stage0_root(in, cfg, payoff, out, g, ws);
        }
    );
}

inline void rank_cube_recompress_stage2_batch(
    const RankCubeStage2RecompInput& in,
    std::uint8_t* worlds_inout,
    std::uint8_t* wv_inout,
    double* weights_inout,
    double tol = 1.0e-12,
    int num_threads = 0,
    double* ess_slot_out = nullptr,
    double* ess_hid_out = nullptr,
    std::int32_t* idx1_out = nullptr
) {
    if (in.n_sel <= 0 || in.K_prop < 1 || in.K_prop > kMaxRankCubeWorlds || in.M_sl < 0 ||
        in.k0 < 0 || in.k1 < 1 || in.k1 > kMaxRankCubeTarget) {
        return;
    }
    detail::parallel_for_roots<detail::Stage2Workspace>(
        in.n_sel,
        num_threads,
        [&](std::int32_t i, detail::Stage2Workspace& ws) noexcept {
            detail::run_stage2_item(
                in,
                worlds_inout,
                wv_inout,
                weights_inout,
                tol,
                ess_slot_out,
                ess_hid_out,
                idx1_out,
                i,
                ws
            );
        }
    );
}

#undef HYDRA3_RC_RESTRICT
}  // namespace hydra3::tpu::v8
