#pragma once

#include "nb_common.hpp"
#include "nb_parse_common.hpp"
#include "v8_search_select_batch.hpp"

namespace hydra3::tpu_nb {

using SearchSelF64_2D = nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>;
using SearchSelF64_3D =
    nb::ndarray<const double, nb::shape<-1, -1, -1>, nb::c_contig, nb::device::cpu>;
using SearchSelF64_4D =
    nb::ndarray<const double, nb::shape<-1, 3, -1, -1>, nb::c_contig, nb::device::cpu>;
using SearchSelI32_1D =
    nb::ndarray<const std::int32_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using SearchSelI32_2D =
    nb::ndarray<const std::int32_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>;

struct ParsedSearchSelectHolders {
    SearchSelF64_4D q_opps;
    SearchSelF64_2D cv_mean;
    SearchSelF64_3D cv_worlds;
    nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> root_seeds;
};

inline hydra3::tpu::v8::SearchSelectBatchView parse_search_select_view(
    const SearchSelF64_2D& log_pi,
    const SearchSelF64_3D& q_acc,
    const SearchSelF64_2D& weights,
    const SearchSelI32_2D& surv_in,
    const SearchSelI32_1D& surv_cnt,
    const SearchSelI32_1D& k_used,
    const nb::object& q_opps_acc,
    const nb::object& cv_mean,
    const nb::object& cv_worlds,
    const nb::object& root_seeds,
    bool require_q_opps,
    const char* fn_name,
    ParsedSearchSelectHolders& hold
) {
    constexpr auto kMaxInt = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const std::size_t gu = log_pi.shape(0);
    const std::size_t mu = log_pi.shape(1);
    const std::size_t ku = q_acc.shape(2);
    if (gu > kMaxInt || mu > kMaxInt || ku > kMaxInt) {
        throw std::invalid_argument(std::string(fn_name) + ": tensor dimensions exceed int32");
    }
    if (q_acc.shape(0) != gu || q_acc.shape(1) != mu) {
        throw std::invalid_argument(
            std::string(fn_name) + ": q_acc must have shape (G, M_max, K_tot)"
        );
    }
    if (weights.shape(0) != gu || weights.shape(1) != ku) {
        throw std::invalid_argument(std::string(fn_name) + ": weights must have shape (G, K_tot)");
    }
    if (surv_in.shape(0) != gu || surv_in.shape(1) != mu) {
        throw std::invalid_argument(std::string(fn_name) + ": surv_in must have shape (G, M_max)");
    }
    if (surv_cnt.shape(0) != gu || k_used.shape(0) != gu) {
        throw std::invalid_argument(
            std::string(fn_name) + ": surv_cnt and k_used must have shape (G,)"
        );
    }
    if (cv_mean.is_none() != cv_worlds.is_none()) {
        throw std::invalid_argument(
            std::string(fn_name) + ": cv_mean and cv_worlds must both be provided or both be None"
        );
    }
    if (require_q_opps && q_opps_acc.is_none()) {
        throw std::invalid_argument(
            std::string(fn_name) +
            ": q_opps_acc is required when mp_pikl_leak_weight > 0 or margin_gate_tau_m >= 0"
        );
    }

    const double* q_opps_ptr = nullptr;
    if (!q_opps_acc.is_none()) {
        hold.q_opps = nb::cast<SearchSelF64_4D>(q_opps_acc);
        if (hold.q_opps.shape(0) != gu || hold.q_opps.shape(2) != mu ||
            hold.q_opps.shape(3) != ku) {
            throw std::invalid_argument(
                std::string(fn_name) + ": q_opps_acc must have shape (G, 3, M_max, K_tot)"
            );
        }
        q_opps_ptr = (gu > 0U && mu > 0U && ku > 0U) ? hold.q_opps.data() : nullptr;
    }

    const double* cv_mean_ptr = nullptr;
    const double* cv_worlds_ptr = nullptr;
    if (!cv_mean.is_none()) {
        hold.cv_mean = nb::cast<SearchSelF64_2D>(cv_mean);
        hold.cv_worlds = nb::cast<SearchSelF64_3D>(cv_worlds);
        if (hold.cv_mean.shape(0) != gu || hold.cv_mean.shape(1) != mu ||
            hold.cv_worlds.shape(0) != gu || hold.cv_worlds.shape(1) != mu ||
            hold.cv_worlds.shape(2) != ku) {
            throw std::invalid_argument(
                std::string(fn_name) +
                ": cv_mean must have shape (G, M_max) and cv_worlds (G, M_max, K_tot)"
            );
        }
        cv_mean_ptr = (gu > 0U && mu > 0U) ? hold.cv_mean.data() : nullptr;
        cv_worlds_ptr = (gu > 0U && mu > 0U && ku > 0U) ? hold.cv_worlds.data() : nullptr;
    }

    const std::uint64_t* rseeds_ptr =
        parse_opt_root_seeds_u64(root_seeds, gu, fn_name, hold.root_seeds);

    hydra3::tpu::v8::SearchSelectBatchView view{};
    view.log_pi = (gu > 0U && mu > 0U) ? log_pi.data() : nullptr;
    view.q_acc = (gu > 0U && mu > 0U && ku > 0U) ? q_acc.data() : nullptr;
    view.q_opps_acc = q_opps_ptr;
    view.weights = (gu > 0U && ku > 0U) ? weights.data() : nullptr;
    view.cv_mean = cv_mean_ptr;
    view.cv_worlds = cv_worlds_ptr;
    view.surv_in = (gu > 0U && mu > 0U) ? surv_in.data() : nullptr;
    view.surv_cnt = (gu > 0U) ? surv_cnt.data() : nullptr;
    view.k_used = (gu > 0U) ? k_used.data() : nullptr;
    view.root_seeds = rseeds_ptr;
    view.G = static_cast<int>(gu);
    view.M_max = static_cast<int>(mu);
    view.K_tot = static_cast<int>(ku);
    return view;
}

}  // namespace hydra3::tpu_nb
