#pragma once

#include "nb_common.hpp"
#include "nb_parse_common.hpp"
#include "nb_rank_cube_helpers.hpp"
#include "nb_views.hpp"
#include "v8_rank_cube_batch.hpp"

namespace hydra3::tpu_nb {

inline nb::dict rank_cube_recompress_stage2_batch_py(
    nb::ndarray<const std::uint8_t, nb::shape<-1, -1, 4, 37>, nb::c_contig, nb::device::cpu> w_raw,
    RankCubeMaskNd wv_raw,
    nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> p_norm,
    nb::ndarray<const double, nb::shape<-1, -1, -1>, nb::c_contig, nb::device::cpu> ctrl_all,
    nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> global_roots,
    nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu> local_roots,
    nb::ndarray<const std::int32_t, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu> surv_cols,
    nb::ndarray<std::uint8_t, nb::shape<-1, -1, 4, 37>, nb::c_contig, nb::device::cpu> worlds_inout,
    nb::ndarray<nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> wv_inout,
    nb::ndarray<double, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu> weights_inout,
    std::int32_t k0,
    std::int32_t k1,
    const nb::object& root_seeds,
    std::uint64_t seed,
    const nb::object& valid_mask,
    double tol,
    bool return_idx1,
    std::int32_t num_threads
) {
    constexpr auto kMaxInt = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    const std::size_t g_loc_u = w_raw.shape(0);
    const std::size_t ku = w_raw.shape(1);
    const std::size_t mu = ctrl_all.shape(2);
    const std::size_t n_sel_u = global_roots.shape(0);
    const std::size_t g_glob_u = worlds_inout.shape(0);
    if (g_loc_u > kMaxInt || g_glob_u > kMaxInt || mu > kMaxInt || n_sel_u > kMaxInt) {
        throw std::invalid_argument(
            "rank_cube_recompress_stage2_batch: dimension exceeds int32 range"
        );
    }
    if (ku > static_cast<std::size_t>(hydra3::tpu::v8::kMaxRankCubeWorlds)) {
        throw std::invalid_argument(
            "rank_cube_recompress_stage2_batch: K_prop must satisfy 0 <= K_prop <= 256"
        );
    }
    if (n_sel_u > 0U && ku == 0U) {
        throw std::invalid_argument(
            "rank_cube_recompress_stage2_batch: K_prop must be >= 1 when n_sel > 0"
        );
    }
    if (k0 < 0 || k1 < 1 || k1 > hydra3::tpu::v8::kMaxRankCubeTarget) {
        throw std::invalid_argument(
            "rank_cube_recompress_stage2_batch: require k0 >= 0 and 1 <= k1 <= 128"
        );
    }
    const auto tot_u = static_cast<std::size_t>(k0) + static_cast<std::size_t>(k1);
    if (p_norm.shape(0) != g_loc_u || p_norm.shape(1) != ku) {
        throw std::invalid_argument(
            "rank_cube_recompress_stage2_batch: p_norm must have shape (G_ctx, K_prop)"
        );
    }
    if (ctrl_all.shape(0) != g_loc_u || ctrl_all.shape(1) != ku) {
        throw std::invalid_argument(
            "rank_cube_recompress_stage2_batch: ctrl_all must have shape (G_ctx, K_prop, M_sl)"
        );
    }
    if (local_roots.shape(0) != n_sel_u || surv_cols.shape(0) != n_sel_u) {
        throw std::invalid_argument(
            "rank_cube_recompress_stage2_batch: local_roots and surv_cols must match n_sel"
        );
    }
    if (worlds_inout.shape(1) != tot_u || wv_inout.shape(0) != g_glob_u ||
        wv_inout.shape(1) != tot_u || weights_inout.shape(0) != g_glob_u ||
        weights_inout.shape(1) != tot_u) {
        throw std::invalid_argument(
            "rank_cube_recompress_stage2_batch: inout arrays must have shape (G_all, k0 + k1, ...)"
        );
    }
    const auto wv_io_dt = wv_inout.dtype();
    const bool ok_wv_io = (wv_io_dt.lanes == 1U) && (wv_io_dt.bits == 8U) &&
        (wv_io_dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) ||
         wv_io_dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool));
    if (!ok_wv_io) {
        throw std::invalid_argument(
            "rank_cube_recompress_stage2_batch: wv_inout must have writable uint8 or bool dtype"
        );
    }
    if (!std::isfinite(tol) || tol <= 0.0) {
        throw std::invalid_argument(
            "rank_cube_recompress_stage2_batch: tol must be finite and > 0"
        );
    }
    if (num_threads < 0) {
        throw std::invalid_argument("rank_cube_recompress_stage2_batch: num_threads must be >= 0");
    }

    const std::uint8_t* wv_raw_ptr = require_rank_cube_u8_or_bool_2d(
        wv_raw,
        g_loc_u,
        ku,
        "rank_cube_recompress_stage2_batch",
        "wv_raw"
    );
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_rseeds;
    const std::uint64_t* rseeds_ptr = parse_opt_root_seeds_u64(
        root_seeds,
        n_sel_u,
        "rank_cube_recompress_stage2_batch",
        h_rseeds
    );

    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> h_vm;
    std::vector<std::uint8_t> expanded_vm;
    const std::uint8_t* vm_ptr = nullptr;
    if (!valid_mask.is_none()) {
        h_vm = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(valid_mask);
        const auto vdt = h_vm.dtype();
        const bool ok_vm = (vdt.lanes == 1U) && (vdt.bits == 8U) &&
            (vdt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) ||
             vdt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool));
        if (!ok_vm) {
            throw std::invalid_argument(
                "rank_cube_recompress_stage2_batch: valid_mask must have scalar uint8 or bool dtype"
            );
        }
        if (h_vm.ndim() == 2U && h_vm.shape(0) == g_loc_u && h_vm.shape(1) == ku) {
            vm_ptr =
                (g_loc_u > 0U && ku > 0U) ? static_cast<const std::uint8_t*>(h_vm.data()) : nullptr;
        } else if (h_vm.ndim() == 1U && h_vm.shape(0) == g_loc_u) {
            if (g_loc_u > 0U && ku > 0U) {
                const auto* vm1 = static_cast<const std::uint8_t*>(h_vm.data());
                expanded_vm.resize(g_loc_u * ku);
                for (std::size_t g = 0U; g < g_loc_u; ++g) {
                    const bool g_ok = vm1[g] != 0U;
                    for (std::size_t k = 0U; k < ku; ++k) {
                        const std::size_t idx = g * ku + k;
                        expanded_vm[idx] =
                            (g_ok && (wv_raw_ptr == nullptr || wv_raw_ptr[idx] != 0U))
                            ? std::uint8_t{1}
                            : std::uint8_t{0};
                    }
                }
                vm_ptr = expanded_vm.data();
            }
        } else {
            throw std::invalid_argument(
                "rank_cube_recompress_stage2_batch: valid_mask must have shape (G_ctx, K_prop) or "
                "(G_ctx,)"
            );
        }
    }

    if (n_sel_u > 0U) {
        const auto* gr = global_roots.data();
        std::vector<std::uint8_t> seen;
        if (n_sel_u > 1U) {
            seen.assign(g_glob_u, std::uint8_t{0});
        }
        for (std::size_t i = 0U; i < n_sel_u; ++i) {
            const std::int32_t gi = gr[i];
            if (gi < 0 || static_cast<std::size_t>(gi) >= g_glob_u) {
                throw std::out_of_range(
                    "rank_cube_recompress_stage2_batch: global_roots entry out of [0, G_all)"
                );
            }
            if (n_sel_u > 1U && seen[static_cast<std::size_t>(gi)]++ != 0U) {
                throw std::invalid_argument(
                    "rank_cube_recompress_stage2_batch: duplicate global_roots entry"
                );
            }
        }
    }

    const auto k1u = static_cast<std::size_t>(k1);
    auto ess_slot1_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, n_sel_u));
    auto ess_hid1_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, n_sel_u));
    std::unique_ptr<std::int32_t[]> idx1_buf;
    if (return_idx1) {
        idx1_buf = std::make_unique<std::int32_t[]>(std::max<std::size_t>(1U, n_sel_u * k1u));
    }

    if (n_sel_u > 0U) {
        hydra3::tpu::v8::RankCubeStage2RecompInput in{};
        in.w_raw = (g_loc_u > 0U) ? w_raw.data() : nullptr;
        in.wv_raw = wv_raw_ptr;
        in.p_norm = (g_loc_u > 0U) ? p_norm.data() : nullptr;
        in.ctrl_all = (g_loc_u > 0U && mu > 0U) ? ctrl_all.data() : nullptr;
        in.global_roots = global_roots.data();
        in.local_roots = local_roots.data();
        in.surv_cols = surv_cols.data();
        in.root_seeds = rseeds_ptr;
        in.n_sel = static_cast<std::int32_t>(n_sel_u);
        in.K_prop = static_cast<std::int32_t>(ku);
        in.M_sl = static_cast<std::int32_t>(mu);
        in.k0 = k0;
        in.k1 = k1;
        in.G_global = static_cast<std::int32_t>(g_glob_u);
        in.G_local = static_cast<std::int32_t>(g_loc_u);
        in.seed = seed;
        in.valid_mask = vm_ptr;

        auto* w_io = (g_glob_u > 0U) ? worlds_inout.data() : nullptr;
        auto* wv_io = (g_glob_u > 0U) ? static_cast<std::uint8_t*>(wv_inout.data()) : nullptr;
        auto* wt_io = (g_glob_u > 0U) ? weights_inout.data() : nullptr;

        nb::gil_scoped_release release;
        hydra3::tpu::v8::rank_cube_recompress_stage2_batch(
            in,
            w_io,
            wv_io,
            wt_io,
            tol,
            num_threads,
            ess_slot1_buf.get(),
            ess_hid1_buf.get(),
            return_idx1 ? idx1_buf.get() : nullptr
        );
    }

    nb::dict res;
    res["ess_slot1"] = wrap_owned_nd(ess_slot1_buf, {n_sel_u});
    res["ess_hid1"] = wrap_owned_nd(ess_hid1_buf, {n_sel_u});
    if (return_idx1) {
        res["idx1"] = wrap_owned_nd(idx1_buf, {n_sel_u, k1u});
    }
    return res;
}

}  // namespace hydra3::tpu_nb
