#include "nb_common.hpp"
#include "nb_scarcity_impl.hpp"

using namespace hydra3::tpu_nb;

namespace hydra3::tpu_nb {

JointDfaWorkPoolCache& JointDfaWorkPoolCache::instance() {
    static JointDfaWorkPoolCache cache;
    return cache;
}

void shutdown_joint_dfa_work_pools_atexit() {
    JointDfaWorkPoolCache::instance().shutdown();
}

}  // namespace hydra3::tpu_nb

void bind_scarcity(nb::module_& m) {
    m.def(
        "scarcity_sample_3seat_batch",
        &scarcity_sample_3seat_batch_py,
        nb::arg("supply_u8"),
        nb::arg("rc_o_i32"),
        nb::arg("theta_f64"),
        nb::arg("tenpai_req_u8"),
        nb::arg("genbutsu_u64") = nb::none(),
        nb::arg("n_worlds") = 64,
        nb::arg("seed") = 1ULL,
        nb::arg("mode") = "scarcity_imh",
        nb::arg("burn_in") = 8,
        nb::arg("n_chains") = 16,
        nb::arg("num_threads") = 1,
        nb::arg("delta") = 0.05,
        nb::arg("allow_chiitoi") = true,
        nb::arg("allow_kokushi") = true,
        "Sample exact conserved 3-seat opponent hands and residual wall using Report #5 "
        "scarcity-tilted exact joint DFA proposals (modes: scarcity_imh, scarcity_rej, "
        "scarcity_imh_gibbs, scarcity_seq)."
    );
}
