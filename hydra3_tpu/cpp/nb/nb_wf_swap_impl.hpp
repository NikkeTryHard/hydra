#pragma once

#include "nb_common.hpp"
#include "nb_views.hpp"
#include "v8_wf_swap_rejuv.hpp"

namespace hydra3::tpu_nb {

using WfSwapInitNd = nb::ndarray<nb::ro, nb::shape<-1, -1, -1, -1>, nb::c_contig, nb::device::cpu>;
using WfSwapRootNd = nb::ndarray<nb::ro, nb::shape<-1, -1, -1>, nb::c_contig, nb::device::cpu>;

inline nb::tuple wf_swap_rejuv_batch_py(
    WfSwapInitNd init_alloc_u8,
    const std::optional<WfSwapRootNd>& log_pot_opt,
    const std::optional<WfSwapRootNd>& forbidden_opt,
    std::int32_t P_steps,
    double beta,
    std::uint64_t seed,
    bool include_initial,
    std::int32_t num_threads
) {
    static_assert(std::same_as<int, std::int32_t>, "int must match int32_t");
    static_assert(sizeof(bool) == 1U, "bool must be 1 byte");
    constexpr auto kMaxInt = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    constexpr auto kMaxSz = std::numeric_limits<std::size_t>::max();
    constexpr auto kZones = static_cast<std::size_t>(hydra3::tpu::v8::kWfSwapZones);
    constexpr auto kMaxFaces = static_cast<std::size_t>(hydra3::tpu::v8::kMaxWfSwapFaces);

    const auto init_dt = init_alloc_u8.dtype();
    const bool init_ok = (init_dt.lanes == 1U) && (init_dt.bits == 8U) &&
        (init_dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt));
    if (!init_ok) {
        throw nb::value_error("wf_swap_rejuv_batch: init_alloc_u8 must have scalar uint8 dtype");
    }

    const std::size_t gu = init_alloc_u8.shape(0);
    const std::size_t mu = init_alloc_u8.shape(1);
    const std::size_t zu = init_alloc_u8.shape(2);
    const std::size_t fu = init_alloc_u8.shape(3);
    if (zu != kZones) {
        throw nb::value_error("wf_swap_rejuv_batch: init_alloc_u8 must have shape (G, M, 4, F)");
    }
    if (gu > kMaxInt || mu > kMaxInt || fu > kMaxInt || (gu > 0U && mu > kMaxInt / gu)) {
        throw nb::value_error("wf_swap_rejuv_batch: tensor dimensions exceed int32 range");
    }
    if (fu < 1U || fu > kMaxFaces) {
        throw nb::value_error("wf_swap_rejuv_batch: F must satisfy 1 <= F <= 34");
    }
    if (gu > 0U && mu < 1U) {
        throw nb::value_error("wf_swap_rejuv_batch: M must be >= 1 when G > 0");
    }
    if (P_steps < 1) {
        throw nb::value_error("wf_swap_rejuv_batch: P_steps must be >= 1");
    }
    if (!std::isfinite(beta) || beta < 0.0) {
        throw nb::value_error("wf_swap_rejuv_batch: beta must be finite and >= 0");
    }
    if (num_threads < 0) {
        throw nb::value_error("wf_swap_rejuv_batch: num_threads must be >= 0");
    }

    const double* lp_ptr = nullptr;
    if (log_pot_opt.has_value()) {
        const WfSwapRootNd& lp = *log_pot_opt;
        const auto lp_dt = lp.dtype();
        const bool lp_ok = (lp_dt.lanes == 1U) && (lp_dt.bits == 64U) &&
            (lp_dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float));
        if (!lp_ok) {
            throw nb::value_error(
                "wf_swap_rejuv_batch: log_pot_f64 must have scalar float64 dtype"
            );
        }
        if (lp.shape(0) != gu || lp.shape(1) != kZones || lp.shape(2) != fu) {
            throw nb::value_error("wf_swap_rejuv_batch: log_pot_f64 must have shape (G, 4, F)");
        }
        if (gu > 0U) {
            lp_ptr = static_cast<const double*>(lp.data());
        }
    } else if (gu > 0U && beta > 0.0) {
        throw nb::value_error("wf_swap_rejuv_batch: log_pot_f64 is required when beta > 0");
    }

    const std::uint8_t* forb_ptr = nullptr;
    if (forbidden_opt.has_value()) {
        const WfSwapRootNd& fb = *forbidden_opt;
        const auto fb_dt = fb.dtype();
        const bool fb_ok = (fb_dt.lanes == 1U) && (fb_dt.bits == 8U) &&
            (fb_dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::UInt) ||
             fb_dt.code == static_cast<std::uint8_t>(nb::dlpack::dtype_code::Bool));
        if (!fb_ok) {
            throw nb::value_error(
                "wf_swap_rejuv_batch: forbidden_zone_face_u8 must have scalar uint8 or bool dtype"
            );
        }
        if (fb.shape(0) != gu || fb.shape(1) != kZones || fb.shape(2) != fu) {
            throw nb::value_error(
                "wf_swap_rejuv_batch: forbidden_zone_face_u8 must have shape (G, 4, F)"
            );
        }
        if (gu > 0U) {
            forb_ptr = static_cast<const std::uint8_t*>(fb.data());
        }
    }

    const auto pu = static_cast<std::size_t>(P_steps);
    const std::size_t nc_u = gu * mu;
    const std::size_t state_bytes = kZones * fu;
    if (nc_u > 0U && pu > kMaxSz / nc_u) {
        throw nb::value_error("wf_swap_rejuv_batch: output state count overflows size_t");
    }
    const std::size_t n_states = nc_u * pu;
    if (n_states > 0U && state_bytes > kMaxSz / n_states) {
        throw nb::value_error("wf_swap_rejuv_batch: output allocation buffer overflows size_t");
    }
    const std::size_t out_alloc_elems = n_states * state_bytes;

    auto out_alloc_buf =
        std::make_unique<std::uint8_t[]>(std::max<std::size_t>(1U, out_alloc_elems));
    auto out_lt_buf = std::make_unique<double[]>(std::max<std::size_t>(1U, n_states));
    auto out_acc_buf = std::make_unique<std::int32_t[]>(std::max<std::size_t>(1U, nc_u));

    if (gu > 0U) {
        const auto* init_ptr = static_cast<const std::uint8_t*>(init_alloc_u8.data());
        const auto G = static_cast<std::int32_t>(gu);
        const auto M = static_cast<std::int32_t>(mu);
        const auto F = static_cast<std::int32_t>(fu);
        bool ok = false;
        {
            nb::gil_scoped_release release;
            ok = hydra3::tpu::v8::run_wf_swap_batch(
                init_ptr,
                lp_ptr,
                forb_ptr,
                G,
                M,
                F,
                P_steps,
                beta,
                seed,
                num_threads,
                out_alloc_buf.get(),
                out_lt_buf.get(),
                out_acc_buf.get(),
                include_initial
            );
        }
        if (!ok) {
            throw nb::value_error(
                "wf_swap_rejuv_batch: run_wf_swap_batch failed (non-finite potential, overflow, "
                "or forbidden initial state)"
            );
        }
    }

    return nb::make_tuple(
        wrap_owned_nd(out_alloc_buf, {gu, mu, pu, kZones, fu}),
        wrap_owned_nd(out_lt_buf, {gu, mu, pu}),
        wrap_owned_nd(out_acc_buf, {gu, mu})
    );
}

}  // namespace hydra3::tpu_nb
