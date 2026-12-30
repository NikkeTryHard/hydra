#pragma once

#include "nb_common.hpp"
#include "nb_parse_common.hpp"
#include "nb_rank_cube_helpers.hpp"
#include "nb_views.hpp"
#include "v8_rank_cube_batch.hpp"

namespace hydra3::tpu_nb {

inline nb::dict rank_cube_action_diff_stage0_batch_py(
    nb::ndarray<const std::uint8_t, nb::shape<-1, -1, 4, 37>, nb::c_contig, nb::device::cpu> w_raw,
    RankCubeMaskNd wv_raw,
    nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> lw_final,
    nb::ndarray<const std::uint32_t, nb::shape<-1, -1, 3, 4>, nb::c_contig, nb::device::cpu>
        phys_u32,
    nb::ndarray<const std::uint16_t, nb::shape<-1, 39, 128>, nb::c_contig, nb::device::cpu> tok_h,
    nb::ndarray<const std::int32_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> sl_faces,
    nb::ndarray<nb::ro, nb::shape<4>, nb::c_contig, nb::device::cpu> payoff,
    std::int32_t k0,
    std::int32_t k1,
    std::uint64_t seed,
    const nb::object& has_non_discard,
    const nb::object& root_uids,
    double temp,
    double tol,
    std::int32_t prefix_k,
    bool rank_cap_mode,
    bool stage0_only,
    bool return_idx,
    std::int32_t num_threads
) {
    constexpr auto kMaxInt = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    const std::size_t gu = w_raw.shape(0);
    const std::size_t ku = w_raw.shape(1);
    const std::size_t mu = sl_faces.shape(1);
    if (gu > kMaxInt || mu > kMaxInt) {
        throw std::invalid_argument("rank_cube_action_diff_stage0_batch: G or M_sl exceeds int32");
    }
    if (ku > static_cast<std::size_t>(hydra3::tpu::v8::kMaxRankCubeWorlds)) {
        throw std::invalid_argument(
            "rank_cube_action_diff_stage0_batch: K_prop must satisfy 0 <= K_prop <= 256"
        );
    }
    if (lw_final.shape(0) != gu || lw_final.shape(1) != ku) {
        throw std::invalid_argument(
            "rank_cube_action_diff_stage0_batch: lw_final must have shape (G, K_prop)"
        );
    }
    if (phys_u32.shape(0) != gu || phys_u32.shape(1) != ku) {
        throw std::invalid_argument(
            "rank_cube_action_diff_stage0_batch: phys_u32 must have shape (G, K_prop, 3, 4)"
        );
    }
    if (tok_h.shape(0) != gu) {
        throw std::invalid_argument(
            "rank_cube_action_diff_stage0_batch: tok_h must have shape (G, 39, 128)"
        );
    }
    if (sl_faces.shape(0) != gu) {
        throw std::invalid_argument(
            "rank_cube_action_diff_stage0_batch: sl_faces must have shape (G, M_sl)"
        );
    }
    if (k0 < 1 || k0 > hydra3::tpu::v8::kMaxRankCubeTarget) {
        throw std::invalid_argument(
            "rank_cube_action_diff_stage0_batch: k0 must satisfy 1 <= k0 <= 128"
        );
    }
    if (k1 < 0 || k1 > hydra3::tpu::v8::kMaxRankCubeTarget) {
        throw std::invalid_argument(
            "rank_cube_action_diff_stage0_batch: k1 must satisfy 0 <= k1 <= 128"
        );
    }
    if (!std::isfinite(temp)) {
        throw std::invalid_argument("rank_cube_action_diff_stage0_batch: temp must be finite");
    }
    if (!std::isfinite(tol) || tol <= 0.0) {
        throw std::invalid_argument(
            "rank_cube_action_diff_stage0_batch: tol must be finite and > 0"
        );
    }
    if (prefix_k < 1) {
        throw std::invalid_argument("rank_cube_action_diff_stage0_batch: prefix_k must be >= 1");
    }
    if (num_threads < 0) {
        throw std::invalid_argument("rank_cube_action_diff_stage0_batch: num_threads must be >= 0");
    }

    const std::uint8_t* wv_ptr = require_rank_cube_u8_or_bool_2d(
        wv_raw,
        gu,
        ku,
        "rank_cube_action_diff_stage0_batch",
        "wv_raw"
    );
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_hnd;
    const std::uint8_t* hnd_ptr = parse_rank_cube_u8_or_bool_1d_opt(
        has_non_discard,
        gu,
        "rank_cube_action_diff_stage0_batch",
        "has_non_discard",
        h_hnd
    );
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_ruids;
    const std::uint64_t* ruids_ptr =
        parse_opt_root_seeds_u64(root_uids, gu, "rank_cube_action_diff_stage0_batch", h_ruids);

    hydra3::tpu::v8::RankCubeStage0Config cfg{};
    cfg.temp = temp;
    cfg.tol = tol;
    const auto pdt = payoff.dtype();
    if (pdt.lanes == 1U && pdt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float) &&
        pdt.bits == 32U) {
        const auto* pf = static_cast<const float*>(payoff.data());
        for (int i = 0; i < 4; ++i) {
            cfg.payoff[i] = static_cast<double>(pf[i]);
        }
    } else if (
        pdt.lanes == 1U && pdt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float) &&
        pdt.bits == 64U
    ) {
        const auto* pd = static_cast<const double*>(payoff.data());
        for (int i = 0; i < 4; ++i) {
            cfg.payoff[i] = pd[i];
        }
    } else {
        throw std::invalid_argument(
            "rank_cube_action_diff_stage0_batch: payoff must have float32 or float64 dtype"
        );
    }
    for (int i = 0; i < 4; ++i) {
        if (!std::isfinite(cfg.payoff[i])) {
            throw std::invalid_argument(
                "rank_cube_action_diff_stage0_batch: payoff entries must be finite"
            );
        }
    }
    cfg.k0 = k0;
    cfg.k1 = k1;
    cfg.prefix_k = prefix_k;
    cfg.seed = seed;
    cfg.rank_cap_mode = rank_cap_mode;
    cfg.stage0_only = stage0_only;

    const auto tot_u = static_cast<std::size_t>(k0) + static_cast<std::size_t>(k1);
    auto worlds_buf =
        std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu * tot_u * 148U));
    auto wv_buf = std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, gu * tot_u));
    auto weights_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu * tot_u));
    auto p_norm_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu * ku));
    auto ctrl_all_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu * ku * mu));
    auto ess_frac_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto ess_slot0_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    auto ess_hid0_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, gu));
    std::unique_ptr<std::int32_t[]> idx_buf;
    if (return_idx) {
        idx_buf = std::make_unique<std::int32_t[]>(std::max<std::size_t>(1U, gu * tot_u));
    }

    if (gu > 0U) {
        hydra3::tpu::v8::RankCubeStage0Inputs in{};
        in.w_raw = (ku > 0U) ? w_raw.data() : nullptr;
        in.wv_raw = wv_ptr;
        in.lw_final = (ku > 0U) ? lw_final.data() : nullptr;
        in.phys_u32 = (ku > 0U) ? phys_u32.data() : nullptr;
        in.tok_h = tok_h.data();
        in.sl_faces = (mu > 0U) ? sl_faces.data() : nullptr;
        in.has_non_discard = hnd_ptr;
        in.root_uids = ruids_ptr;
        in.G = static_cast<std::int32_t>(gu);
        in.K_prop = static_cast<std::int32_t>(ku);
        in.M_sl = static_cast<std::int32_t>(mu);

        hydra3::tpu::v8::RankCubeStage0Outputs out{};
        out.worlds_out = worlds_buf.get();
        out.wv_out = wv_buf.get();
        out.weights_out = weights_buf.get();
        out.p_norm_out = (ku > 0U) ? p_norm_buf.get() : nullptr;
        out.ctrl_all_out = (ku > 0U && mu > 0U) ? ctrl_all_buf.get() : nullptr;
        out.ess_frac_out = ess_frac_buf.get();
        out.ess_slot0_out = ess_slot0_buf.get();
        out.ess_hid0_out = ess_hid0_buf.get();
        out.idx_out = return_idx ? idx_buf.get() : nullptr;

        nb::gil_scoped_release release;
        hydra3::tpu::v8::rank_cube_action_diff_stage0_batch(in, cfg, out, num_threads);
    }

    nb::dict res;
    res["worlds"] = wrap_owned_nd(worlds_buf, {gu, tot_u, 4U, 37U});
    res["wv"] = wrap_owned_nd(wv_buf, {gu, tot_u});
    res["weights"] = wrap_owned_nd(weights_buf, {gu, tot_u});
    res["p_norm"] = wrap_owned_nd(p_norm_buf, {gu, ku});
    res["ctrl_all"] = wrap_owned_nd(ctrl_all_buf, {gu, ku, mu});
    res["ess_frac"] = wrap_owned_nd(ess_frac_buf, {gu});
    res["ess_slot0"] = wrap_owned_nd(ess_slot0_buf, {gu});
    res["ess_hid0"] = wrap_owned_nd(ess_hid0_buf, {gu});
    if (return_idx) {
        res["idx"] = wrap_owned_nd(idx_buf, {gu, tot_u});
    }
    return res;
}

}  // namespace hydra3::tpu_nb
