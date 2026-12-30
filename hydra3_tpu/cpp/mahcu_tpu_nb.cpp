// Zero-copy nanobind Python module for Hydra3 v7.2 TPU Host MahCu Pool.
// Releases the GIL during all C++23 simulation/encoding and exposes 4 KiB-aligned
// cohort slabs directly as zero-copy NumPy arrays ready for async jax.device_put.

#include "nb/nb_binders.hpp"

NB_MODULE(_mahcu_tpu_ext, m) {
    m.doc() = "Hydra3 v7.2 high-throughput C++23 MahCu TPU host environment pool";

    bind_constants_and_slices(m);
    bind_mahcu_tpu_pool_a(m);
    bind_mahcu_tpu_pool_b(m);
    bind_mahcu_tpu_pool_c(m);
    bind_ext_eval_a(m);
    bind_ext_eval_b(m);
    bind_ext_parity_mlp(m);
    bind_belief_search_a(m);
    bind_belief_search_b(m);
    bind_worlds_a(m);
    bind_worlds_b(m);
    bind_bc_prefetcher(m);
    bind_scarcity(m);
    bind_pseudolikelihood(m);
    bind_joint_dfa(m);
    bind_defensive_mis(m);
    bind_marked_wait(m);
    bind_bernoulli_ep(m);
    bind_rank_cube_compress(m);
    bind_rank_cube_action_diff(m);
    bind_rank_cube_recompress(m);
    bind_search_select(m);
    bind_root_gate(m);
    bind_wf_swap(m);
    bind_tv_bridge(m);
    bind_tv_bridge_ops(m);

    Py_AtExit(&hydra3::tpu_nb::shutdown_joint_dfa_work_pools_atexit);
}
