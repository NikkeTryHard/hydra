#include "nb_common.hpp"
#include "nb_defensive_mis_impl.hpp"
#include "nb_defensive_mis_worker_impl.hpp"

using namespace hydra3::tpu_nb;

void bind_defensive_mis(nb::module_& m) {
    m.def(
        "sample_defensive_mis_worlds_batch",
        &sample_defensive_mis_worlds_batch_py,
        nb::arg("sp"),
        nb::arg("state_bytes_list"),
        nb::arg("b1_probs") = nb::none(),
        nb::arg("b2_probs") = nb::none(),
        nb::arg("shortlist_tile_faces") = nb::none(),
        nb::kw_only(),
        nb::arg("k_ordinary") = 128,
        nb::arg("k_marked_ron") = 32,
        nb::arg("k_marked_hv") = 32,
        nb::arg("seed") = 0ULL,
        nb::arg("genbutsu_3x34") = nb::none(),
        nb::arg("b2_logit_bias") = 0.0F,
        nb::arg("b2_is_nwm") = false,
        nb::arg("alpha_bag") = 0.9785,
        nb::arg("alpha_tenpai") = 0.4271,
        nb::arg("beta_bag_34") = nb::none(),
        nb::arg("beta_tenpai_34") = nb::none(),
        nb::arg("use_a2_mixture") = true,
        nb::arg("scarcity_delta") = 0.25,
        nb::arg("non_riichi_genbutsu") = true,
        nb::arg("w_true_u8") = nb::none(),
        nb::arg("root_seeds_u64") = nb::none(),
        "Sample Deep Report #6 Primitives A2+A3+A4+A5 3-seat Defensive MIS worlds [G, K, 4, 37] "
        "with exact balance-heuristic log-weights, calibrated A2 bag+tenpai mixtures, forced-wait "
        "Ron & high-dora (dora>=3) branches, and zero-retry dead-end semantics."
    );
}
