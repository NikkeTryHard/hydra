#include "nb_common.hpp"
#include "nb_marked_wait_impl.hpp"

using namespace hydra3::tpu_nb;

void bind_marked_wait(nb::module_& m) {
    m.def(
        "marked_wait_4cell_batch",
        &marked_wait_4cell_batch_py,
        nb::arg("supply_u8"),
        nb::arg("rc_o_i32"),
        nb::arg("theta_f64"),
        nb::arg("genbutsu_u64").none(),
        nb::arg("face_f_i32"),
        nb::arg("face_g_i32"),
        nb::kw_only(),
        nb::arg("allow_chiitoi") = true,
        nb::arg("allow_kokushi") = true,
        nb::arg("include_copy_mult") = true,
        nb::arg("num_threads") = 0,
        "Compute exact Report #6 Primitive A3 two-action 4-cell marked-wait simplex probabilities "
        "(p_fn_gn, p_fp_gn, p_fn_gp, p_fp_gp) across G single-seat configurations."
    );
}
