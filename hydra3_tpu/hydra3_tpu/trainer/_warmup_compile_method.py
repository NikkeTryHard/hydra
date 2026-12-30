"""Warmup compile orchestration for the Hydra3 TPU trainer kernels."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ..model import ParamsDict
from .packets import TrainState
from .warmup.base_si import _lower_base_and_si
from .warmup.fork_vr2_eval import _lower_eval_aux
from .warmup.overflow_prime import _prime_league_overflow
from .warmup.pack_pipe import _lower_pack
from .warmup.rollout_league import _lower_rollout
from .warmup.setup import _build_warmup_setup
from .warmup.specs import _build_warmup_specs
from .warmup.sweep_gae import _lower_sweep
from .warmup.train_actor_critic import _lower_train


class _WarmupCompileMethodMixin:
    def warmup_compile(
        self,
        state: TrainState,
        *,
        league_opp: ParamsDict | None = None,
        use_host_partition: bool = True,
        use_2cohort_forks: bool = True,
        include_tv_unif_eval: bool = False,
        max_workers: int = 8,
        use_flat_rollout: bool | None = None,
        use_flat_raw_k: bool | None = None,
        flat_part_slices_fn: Any = None,
        flat_part4_slices_fn: Any = None,
        flat_raw_k_slices_fn: Any = None,
        has_raw_k_slot_views: bool = True,
        use_flat_rollout_split: bool = False,
        force_on_cpu: bool = False,
    ) -> dict[str, float]:
        """Serial `.lower(*ShapeDtypeStruct)` -> concurrent `ThreadPoolExecutor(max_workers=8)` `.compile()`.

        Populates JAX's native in-process pjit cache for every steady-state Wave-8.5C JIT
        (including flat-u32 rollout, flat raw-K pack, slim-PyTree forks, and single-shape
        B_micro-padded sweep_and_gae) so Gens 1-16 execute with zero serial compile stalls.
        `include_tv_unif_eval` defaults to False (lazy-compiled when `u_fill >= 256`).
        """
        if self.device.platform == "cpu" and not force_on_cpu:
            return {"skipped_cpu": 1.0, "total_s": 0.0}
        t_all0 = time.perf_counter()
        env = _build_warmup_setup(
            self,
            state,
            league_opp=league_opp,
            use_host_partition=use_host_partition,
            use_flat_rollout=use_flat_rollout,
            use_flat_raw_k=use_flat_raw_k,
            flat_part_slices_fn=flat_part_slices_fn,
            flat_part4_slices_fn=flat_part4_slices_fn,
            flat_raw_k_slices_fn=flat_raw_k_slices_fn,
        )
        _build_warmup_specs(self, env)

        # Stage 1: Serial `.lower(...)` on main thread (JAX tracing is single-threaded)
        t_low0 = time.perf_counter()
        lowered_jobs: list[tuple[str, Any]] = []
        _lower_base_and_si(self, env, lowered_jobs)
        _lower_rollout(
            self,
            env,
            lowered_jobs,
            use_flat_rollout_split=use_flat_rollout_split,
            use_host_partition=use_host_partition,
        )
        _lower_pack(self, env, lowered_jobs, has_raw_k_slot_views=has_raw_k_slot_views)
        _lower_sweep(self, env, lowered_jobs)
        _lower_train(self, env, lowered_jobs)
        _lower_eval_aux(
            self,
            env,
            lowered_jobs,
            use_2cohort_forks=use_2cohort_forks,
            include_tv_unif_eval=include_tv_unif_eval,
        )

        t_lower_s = time.perf_counter() - t_low0

        # Stage 2: Concurrent `.compile()` across ThreadPoolExecutor (8 workers on 22-vCPU Genoa!)
        t_comp0 = time.perf_counter()
        timings: dict[str, float] = {"num_kernels": float(len(lowered_jobs)), "lower_s": t_lower_s}

        def _compile_one(name: str, lo_obj: Any) -> tuple[str, float]:
            t0 = time.perf_counter()
            lo_obj.compile()
            return name, time.perf_counter() - t0

        n_workers = max(1, min(int(max_workers), len(lowered_jobs)))
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_compile_one, nm, lo) for nm, lo in lowered_jobs]
            for fut in futs:
                nm, dt = fut.result()
                timings[f"compile_{nm}_s"] = dt

        timings["parallel_compile_s"] = time.perf_counter() - t_comp0

        _prime_league_overflow(self, state, env, timings)

        timings["total_s"] = time.perf_counter() - t_all0
        self._warmed_up = True
        self.last_warmup_timings = timings
        return timings
