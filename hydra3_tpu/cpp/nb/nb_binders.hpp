#pragma once

#include <nanobind/nanobind.h>

namespace nb = nanobind;

void bind_constants_and_slices(nb::module_& m);
void bind_mahcu_tpu_pool_a(nb::module_& m);
void bind_mahcu_tpu_pool_b(nb::module_& m);
void bind_mahcu_tpu_pool_c(nb::module_& m);
void bind_ext_eval_a(nb::module_& m);
void bind_ext_eval_b(nb::module_& m);
void bind_ext_parity_mlp(nb::module_& m);
void bind_belief_search_a(nb::module_& m);
void bind_belief_search_b(nb::module_& m);
void bind_worlds_a(nb::module_& m);
void bind_worlds_b(nb::module_& m);
void bind_bc_prefetcher(nb::module_& m);
void bind_scarcity(nb::module_& m);
void bind_pseudolikelihood(nb::module_& m);
void bind_joint_dfa(nb::module_& m);
void bind_defensive_mis(nb::module_& m);
void bind_marked_wait(nb::module_& m);
void bind_bernoulli_ep(nb::module_& m);
void bind_rank_cube_compress(nb::module_& m);
void bind_rank_cube_action_diff(nb::module_& m);
void bind_rank_cube_recompress(nb::module_& m);
void bind_search_select(nb::module_& m);
void bind_root_gate(nb::module_& m);
void bind_wf_swap(nb::module_& m);
void bind_tv_bridge(nb::module_& m);
void bind_tv_bridge_ops(nb::module_& m);

namespace hydra3::tpu_nb {

void shutdown_joint_dfa_work_pools_atexit();

}  // namespace hydra3::tpu_nb
