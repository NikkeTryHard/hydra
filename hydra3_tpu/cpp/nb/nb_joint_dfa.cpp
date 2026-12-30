#include "nb_common.hpp"
#include "nb_joint_dfa_impl.hpp"
#include "nb_joint_dfa_worker_impl.hpp"

using namespace hydra3::tpu_nb;

void bind_joint_dfa(nb::module_& m) {
    m.def(
        "sample_joint_dfa_worlds_batch",
        &sample_joint_dfa_worlds_batch_py,
        nb::arg("sp"),
        nb::arg("state_bytes_list"),
        nb::arg("b1_probs") = nb::none(),
        nb::arg("b2_probs") = nb::none(),
        nb::kw_only(),
        nb::arg("K") = 192,
        nb::arg("seed") = 0ULL,
        nb::arg("genbutsu_3x34") = nb::none(),
        nb::arg("b2_logit_bias") = 0.0F,
        nb::arg("b2_is_nwm") = false,
        nb::arg("alpha_bag") = 0.9785,
        nb::arg("alpha_tenpai") = 0.4271,
        nb::arg("beta_bag_34") = nb::none(),
        nb::arg("beta_tenpai_34") = nb::none(),
        nb::arg("mode") = "scarcity_imh",
        nb::arg("burn_in") = 8,
        nb::arg("n_chains") = 16,
        nb::arg("delta") = 0.25,
        nb::arg("non_riichi_genbutsu") = true,
        nb::arg("w_true_u8") = nb::none(),
        "Sample Stage-7 L_PL-calibrated Scarcity 3-Seat Joint DFA worlds [G, K, 4, 37] with "
        "stratified <=8-mode P(tenpai) mixtures ('scarcity_imh'), unified Primitive-A2 "
        "bag+tenpai mixtures ('scarcity_seq'), or zero-burn-in Besag-Clifford reversible-path "
        "IMH anchored at w_true_u8 ('besag_clifford_imh'), automatic empty-support furiten "
        "relaxation, and B1-weighted red-five 34->37 physical lifting."
    );
}
