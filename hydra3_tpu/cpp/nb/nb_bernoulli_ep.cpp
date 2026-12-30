// clang-format off
#include "nb_common.hpp"
// clang-format on

#include "nb_bernoulli_ep_impl.hpp"

using namespace hydra3::tpu_nb;

void bind_bernoulli_ep(nb::module_& m) {
    m.def(
        "bernoulli_ep_batch",
        &bernoulli_ep_batch_py,
        nb::arg("p_prior_f64"),
        nb::arg("phi_u8_or_f64"),
        nb::arg("q_target_f64"),
        nb::arg("m_per_root_i32"),
        nb::arg("tau_scalar"),
        nb::arg("eta_ess"),
        nb::arg("max_iter") = 40,
        nb::arg("tol") = 1.0e-12,
        nb::arg("num_threads") = 0,
        "Solve M-D (M <= 8) Bernoulli-Deviance Trust-Region EP across G roots in parallel "
        "using C++23 AVX-512 solve_bernoulli_ep_batch with GIL released."
    );
}
