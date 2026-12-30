#include "nb_common.hpp"
#include "nb_rank_cube_action_diff_impl.hpp"

using namespace hydra3::tpu_nb;

void bind_rank_cube_action_diff(nb::module_& m) {
    m.def(
        "rank_cube_action_diff_stage0_batch",
        &rank_cube_action_diff_stage0_batch_py,
        nb::arg("w_raw"),
        nb::arg("wv_raw"),
        nb::arg("lw_final"),
        nb::arg("phys_u32"),
        nb::arg("tok_h"),
        nb::arg("sl_faces"),
        nb::arg("payoff"),
        nb::arg("k0"),
        nb::arg("k1"),
        nb::arg("seed"),
        nb::kw_only(),
        nb::arg("has_non_discard") = nb::none(),
        nb::arg("root_uids") = nb::none(),
        nb::arg("temp") = 1.0,
        nb::arg("tol") = 1.0e-12,
        nb::arg("prefix_k") = 16,
        nb::arg("rank_cap_mode") = true,
        nb::arg("stage0_only") = true,
        nb::arg("return_idx") = false,
        nb::arg("num_threads") = 0,
        "Fused C++23 masked softmax + sparse action-diff settlement controls + Stage-0 (and "
        "optional Stage-1) Rank-Cube compression across G roots with GIL released."
    );
}
