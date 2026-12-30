#include "nb_common.hpp"
#include "nb_rank_cube_compress_impl.hpp"

using namespace hydra3::tpu_nb;

void bind_rank_cube_compress(nb::module_& m) {
    m.def(
        "rank_cube_compress_batch",
        &rank_cube_compress_batch_py,
        nb::arg("p_in_f64"),
        nb::arg("phi_in_f64"),
        nb::arg("valid_mask").none(),
        nb::arg("rare_mask").none(),
        nb::arg("k_target"),
        nb::arg("rank_cap_mode") = true,
        nb::arg("prefix_k") = 16,
        nb::arg("tol") = 1.0e-12,
        nb::arg("seed") = 0ULL,
        nb::arg("num_threads") = 0,
        nb::arg("root_seeds_u64") = nb::none(),
        "Compress [G, K] world distributions to [G, k_target] using C++23 AVX-512 batched "
        "Rank-Cap Box-Split Tille Cube compression (Deep Report #6 s14.2, Lean #113 & #169) "
        "with GIL released."
    );
}
