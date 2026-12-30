"""Wave-57B Python/TPU SOL bit-exact parity & microbenchmark tests (fast CPU JAX, <15s).

Verifies all 6 Wave-57B 100% bit-exact optimizations:
  (a) _FastSerialWorker FIFO ordering, result, exception propagation, shutdown, & speedup.
  (b) Cached xc.batched_device_put _put_one/_put_tuple vs jax.device_put exact 0.00e+00 parity
      (incl. BF16 views, 0D scalars, None passthrough, float64 fallback, & CPU no-alias safety).
  (c) Raw uint32[2] RNG key rollout JIT vs PRNGKeyArray exact 0.00e+00 parity on real pool
      (1-opp flat_split_bf16, 3-opp flat_split_bf16, and selfplay raw1).
  (d) Quad-buffered raw_k (4*C slots) + _run_pipe_task decoupled onto _raw_h2d_exec:
      0.00e+00 E2E parity + 0 corrupt rows across 4-slot wrap cycles under artificial H2D delay.
  (e) End-of-gen batched _accumulate_hero_kyoku_outcomes exact 0-diff vs per-tick reference
      across all combat telemetry keys, plus 512-batch _sample_league_tables & TPU ds4*100 parity.
  (f) skip_priv_extra=True pack_flat_fn exact 0.00e+00 actor & critic weight parity under Pure-TV,
      reading-target safety guard, and warmup_compile nopriv lowering.
  (g) Wave-57A TvHostRingBridge (-1 grow retry, wrap, u4) + 1-barrier step+pack E2E 0.00e+00 parity.
  (h) Combined Phase-2B Arm A (wire_version=8 + retro_event_pool + retro_event_residual +
      critic_assign4x4 + single_interv_eps=0.25 + rb_gate_kappa=0.0) Wave-57 SOL integration +
      TvHostRingBridge wire_version=8 (tok_ext [cap, 39, 16], ch_cand_feat=None) 0.00e+00 parity.
  (i) Wave-64 Pass-4 SOL: 1-barrier 3-opp `step_encode_and_pack_flat_3opp_split` 0.00e+00 E2E
      parity vs `HYDRA3_DISABLE_1BARRIER_STEP_PACK=1`, Hit #1 `roll_launch_seq` gate ordering,
      `set_rollout_spin_us` reset invariant (normal + exception), & `trainer.close()`/`unbind()`.
  (j) Wave-70 Pass-5 SOL: Path-2 (`Bc=256, C=2, T=16, pack_steps=8 -> K_pipe=2, B_pipe=512`)
      3-opp FCP league + `tv_uniform_train=True` 0.00e+00 1-barrier vs 2-barrier parity, plus
      zero mid-run overflow recompile (`full_w8` + `ovf_merge_slot` + `ovf_pad_lp` + `_actor_ro`
      pre-pack during `warmup_compile`) and `_block_if_not_ready(None)` fast-path.
"""

from __future__ import annotations

try:
    from _wave57_sol_parity_common import time
    from _wave57_sol_parity_fast_worker_put_and_rollout import (
        test_a_fast_serial_worker,
        test_b_batched_device_put_parity_and_safety,
        test_c_raw_uint32_rng_key_rollout_parity,
        test_d_triple_buffer_and_decoupled_pipe_exec,
    )
    from _wave57_sol_parity_kyoku_outcomes_and_skip_priv_extra import (
        test_e_batched_kyoku_outcomes_league_ring_and_ds4_tpu,
        test_f_skip_priv_extra_pure_tv_parity_and_guards,
    )
    from _wave57_sol_parity_phase2b_arms_integration import (
        test_h_phase2b_all_arms_wave57_sol_integration,
    )
    from _wave57_sol_parity_tv_bridge_and_step_pack import (
        test_g_wave57a_tv_bridge_and_1barrier_step_pack_parity,
    )
    from _wave57_sol_parity_wave64_pass4_sol_3opp import (
        test_i_wave64_pass4_sol_3opp_1barrier_and_launch_gate,
    )
    from _wave57_sol_parity_wave70_bc256_path2 import (
        test_j_wave70_pass5_bc256_path2_and_zero_ovf_recompile,
    )
except ModuleNotFoundError:
    from tests._wave57_sol_parity_common import time
    from tests._wave57_sol_parity_fast_worker_put_and_rollout import (
        test_a_fast_serial_worker,
        test_b_batched_device_put_parity_and_safety,
        test_c_raw_uint32_rng_key_rollout_parity,
        test_d_triple_buffer_and_decoupled_pipe_exec,
    )
    from tests._wave57_sol_parity_kyoku_outcomes_and_skip_priv_extra import (
        test_e_batched_kyoku_outcomes_league_ring_and_ds4_tpu,
        test_f_skip_priv_extra_pure_tv_parity_and_guards,
    )
    from tests._wave57_sol_parity_phase2b_arms_integration import (
        test_h_phase2b_all_arms_wave57_sol_integration,
    )
    from tests._wave57_sol_parity_tv_bridge_and_step_pack import (
        test_g_wave57a_tv_bridge_and_1barrier_step_pack_parity,
    )
    from tests._wave57_sol_parity_wave64_pass4_sol_3opp import (
        test_i_wave64_pass4_sol_3opp_1barrier_and_launch_gate,
    )
    from tests._wave57_sol_parity_wave70_bc256_path2 import (
        test_j_wave70_pass5_bc256_path2_and_zero_ovf_recompile,
    )


def main() -> None:
    t0 = time.perf_counter()
    for fn in (
        test_a_fast_serial_worker,
        test_b_batched_device_put_parity_and_safety,
        test_c_raw_uint32_rng_key_rollout_parity,
        test_d_triple_buffer_and_decoupled_pipe_exec,
        test_e_batched_kyoku_outcomes_league_ring_and_ds4_tpu,
        test_f_skip_priv_extra_pure_tv_parity_and_guards,
        test_g_wave57a_tv_bridge_and_1barrier_step_pack_parity,
        test_h_phase2b_all_arms_wave57_sol_integration,
        test_i_wave64_pass4_sol_3opp_1barrier_and_launch_gate,
        test_j_wave70_pass5_bc256_path2_and_zero_ovf_recompile,
    ):
        ts = time.perf_counter()
        fn()
        print(f"  -> {fn.__name__} took {time.perf_counter() - ts:.2f}s")
    print(f"ALL WAVE-57 SOL PARITY TESTS PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
