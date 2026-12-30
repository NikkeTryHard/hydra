#include "nb_common.hpp"
#include "nb_views.hpp"
#include "nb_wf_swap_impl.hpp"

using namespace hydra3::tpu_nb;

void bind_wf_swap(nb::module_& m) {
    m.def(
        "wf_swap_rejuv_batch",
        &wf_swap_rejuv_batch_py,
        nb::arg("init_alloc_u8"),
        nb::arg("log_pot_f64").none(),
        nb::arg("forbidden_zone_face_u8").none(),
        nb::arg("P_steps"),
        nb::arg("beta"),
        nb::arg("seed"),
        nb::arg("include_initial") = false,
        nb::arg("num_threads") = 0,
        "Run batched C++23 AVX-512/AVX2 locally-balanced g(t)=sqrt(t) conserved tile-swap "
        "rejuvenation across [G, M, 4, F] allocations with GIL released, returning "
        "(out_alloc_u8, out_log_target_f64, out_accept_count_i32)."
    );
}
