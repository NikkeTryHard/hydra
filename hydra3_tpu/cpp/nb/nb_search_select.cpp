#include "nb_common.hpp"
#include "nb_search_select_impl.hpp"

using namespace hydra3::tpu_nb;

void bind_search_select(nb::module_& m) {
    m.def(
        "select_halving_survivors_batch_f64",
        &select_halving_survivors_batch_f64_py,
        nb::arg("log_pi"),
        nb::arg("q_acc"),
        nb::arg("weights"),
        nb::arg("surv_in"),
        nb::arg("surv_cnt"),
        nb::arg("k_used"),
        nb::kw_only(),
        nb::arg("q_opps_acc") = nb::none(),
        nb::arg("cv_mean") = nb::none(),
        nb::arg("cv_worlds") = nb::none(),
        nb::arg("tau") = 0.025,
        nb::arg("prior_kl_floor") = 0.0,
        nb::arg("mp_pikl_leak_weight") = 0.0,
        nb::arg("margin_gate_tau_m") = -1.0,
        nb::arg("keep_k") = 2,
        nb::arg("pin_incumbent") = false,
        nb::arg("num_threads") = 0,
        "Batched C++23 FP64 Stage-1 sequential halving survivor selector (with optional residual "
        "CV, leakage/margin-gate ranking, and incumbent pin) with GIL released."
    );

    m.def(
        "select_final_actions_batch_f64",
        &select_final_actions_batch_f64_py,
        nb::arg("log_pi"),
        nb::arg("q_acc"),
        nb::arg("weights"),
        nb::arg("surv_in"),
        nb::arg("surv_cnt"),
        nb::arg("k_used"),
        nb::kw_only(),
        nb::arg("q_opps_acc") = nb::none(),
        nb::arg("cv_mean") = nb::none(),
        nb::arg("cv_worlds") = nb::none(),
        nb::arg("root_seeds") = nb::none(),
        nb::arg("tau") = 0.025,
        nb::arg("prior_kl_floor") = 0.0,
        nb::arg("mp_pikl_tau") = 0.0,
        nb::arg("mp_pikl_leak_weight") = 0.0,
        nb::arg("margin_gate_tau_m") = -1.0,
        nb::arg("ggse_eps") = 0.0,
        nb::arg("mp_pikl_deterministic") = false,
        nb::arg("num_threads") = 0,
        "Batched C++23 FP64 final action selector (God-Equation / MP-Leakage piKL / Margin Gate "
        "/ GGSE + residual CV + paired CRN SE) with GIL released."
    );
}
