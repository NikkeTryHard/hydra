#include "nb_common.hpp"
#include "nb_scarcity_impl.hpp"

using namespace hydra3::tpu_nb;

void bind_pseudolikelihood(nb::module_& m) {
    m.def(
        "eval_3seat_pseudolikelihood_batch",
        &eval_3seat_pseudolikelihood_batch_py,
        nb::arg("hands_u8"),
        nb::arg("wall_u8"),
        nb::arg("theta_f64"),
        nb::arg("tenpai_req_u8"),
        nb::arg("genbutsu_u64") = nb::none(),
        nb::arg("num_threads") = 1,
        nb::arg("allow_chiitoi") = true,
        nb::arg("allow_kokushi") = true,
        "Evaluate exact 3-seat maximum pseudolikelihood NLL and analytical theta gradients "
        "E[H_i | H_{-i}] - h_i across G conserved ground-truth tables."
    );

    m.def(
        "fast_exact_non_furiten_tenpai_batch",
        &fast_exact_non_furiten_tenpai_batch_py,
        nb::arg("hands_u8"),
        nb::arg("rc_o_i32"),
        nb::arg("genbutsu_u64") = nb::none(),
        nb::arg("allow_chiitoi") = true,
        nb::arg("allow_kokushi") = true,
        "Evaluate exact non-furiten tenpai membership across Standard U Chiitoitsu U Kokushi "
        "using the 29.30 KiB 4+5 half-suit meet-in-the-middle witness."
    );
}
