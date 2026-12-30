#include "nb_common.hpp"
#include "nb_rank_cube_recompress_impl.hpp"

using namespace hydra3::tpu_nb;

void bind_rank_cube_recompress(nb::module_& m) {
    m.def(
        "rank_cube_recompress_stage2_batch",
        &rank_cube_recompress_stage2_batch_py,
        nb::arg("w_raw"),
        nb::arg("wv_raw"),
        nb::arg("p_norm"),
        nb::arg("ctrl_all"),
        nb::arg("global_roots"),
        nb::arg("local_roots"),
        nb::arg("surv_cols"),
        nb::arg("worlds_inout").noconvert(),
        nb::arg("wv_inout").noconvert(),
        nb::arg("weights_inout").noconvert(),
        nb::arg("k0"),
        nb::arg("k1"),
        nb::kw_only(),
        nb::arg("root_seeds") = nb::none(),
        nb::arg("seed") = 0ULL,
        nb::arg("valid_mask") = nb::none(),
        nb::arg("tol") = 1.0e-12,
        nb::arg("return_idx1") = false,
        nb::arg("num_threads") = 0,
        "In-place C++23 Stage-2 pair-contrast Rank-Cube recompression into [k0..k0+k1) across "
        "n_sel surviving roots with GIL released."
    );
}
