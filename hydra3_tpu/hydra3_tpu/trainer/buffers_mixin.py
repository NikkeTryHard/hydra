"""Trainer host/device buffer allocation mixin."""

from __future__ import annotations

import os
from typing import Any, Self

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .constants_sampling import (
    SingleIntervStepRec,
)


class _BuffersMixin:
    def close(self) -> None:
        """Shut down persistent TV, rollout H2D, raw-K H2D, & staging background workers cleanly."""
        if self._h2d_exec is not None:
            self._h2d_exec.shutdown(wait=True)
            self._h2d_exec = None
        if self._stage_worker is not None:
            self._stage_worker.shutdown(wait=True)
            self._stage_worker = None
        if self._raw_h2d_exec is not None:
            self._raw_h2d_exec.shutdown(wait=True)
            self._raw_h2d_exec = None
        if self._tv_worker is not None:
            self._tv_worker.shutdown(wait=True)
            self._tv_worker = None
        if self._tv_ring is not None:
            self._tv_ring.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _alloc_si_cohort_buf(self) -> SingleIntervStepRec:
        """Allocate one `[T, Bc, ...]` per-cohort single-intervention HBM ring buffer."""
        T = self.rl_cfg.horizon
        Bc = self.rl_cfg.batch_per_cohort
        return SingleIntervStepRec(
            log_d_after=jax.device_put(np.zeros((T, Bc), dtype=np.float32), self._sharding),
            log_alpha_seg_l=jax.device_put(
                np.full((T, Bc), -np.inf, dtype=np.float32), self._sharding
            ),
            w_prefix_before=jax.device_put(np.ones((T, Bc), dtype=np.float32), self._sharding),
            gate_g01_u8=jax.device_put(np.zeros((T, Bc, 32), dtype=np.uint8), self._sharding),
            cat_id_i8=jax.device_put(np.full((T, Bc), -1, dtype=np.int8), self._sharding),
            elig_mask=jax.device_put(np.zeros((T, Bc), dtype=np.bool_), self._sharding),
            trigger_now=jax.device_put(np.zeros((T, Bc), dtype=np.bool_), self._sharding),
        )

    def _ensure_si_cohort_bufs(self) -> None:
        """Ensure all `C` donated `[T, Bc, ...]` cohort buffers are live in device HBM."""
        if not self._use_single_interv:
            return
        C = self.rl_cfg.num_cohorts
        if len(self._si_cohort_bufs) != C:
            self._si_cohort_bufs = [self._alloc_si_cohort_buf() for _ in range(C)]
            return
        for c in range(C):
            if any(a.is_deleted() for a in jax.tree.leaves(self._si_cohort_bufs[c])):
                self._si_cohort_bufs[c] = self._alloc_si_cohort_buf()

    def _resolve_si_chunk_k(self, k_stage: int | None = None) -> int:
        """Return fixed SI chunk size `K_si` dividing `horizon` (tracks `K_stage`)."""
        T = self.rl_cfg.horizon
        cand = int(k_stage) if k_stage is not None else self.pack_steps
        if cand >= 1 and (T % cand == 0):
            return cand
        if self.pack_steps >= 1 and (T % self.pack_steps == 0):
            return self.pack_steps
        for fb_k in (4, 2, 1):
            if T % fb_k == 0:
                return fb_k
        return 1

    def _get_si_update_chunk_fn(self, k_chunk: int) -> Any:
        """Cached donated `[T, Bc, ...]` in-place chunk writer (`k_chunk` ticks -> 7*k+8 leaves)."""
        k_i = int(k_chunk)
        fn = self._si_update_chunk_cache.get(k_i)
        if fn is not None:
            return fn

        @jax.jit(donate_argnums=(0,))
        def _si_update_chunk_impl(
            buf_c: SingleIntervStepRec,
            chunk_recs: tuple[SingleIntervStepRec, ...],
            start_idx: jax.Array,
        ) -> SingleIntervStepRec:
            chunk_stacked = SingleIntervStepRec(
                log_d_after=jnp.stack([r.log_d_after for r in chunk_recs], axis=0),
                log_alpha_seg_l=jnp.stack([r.log_alpha_seg_l for r in chunk_recs], axis=0),
                w_prefix_before=jnp.stack([r.w_prefix_before for r in chunk_recs], axis=0),
                gate_g01_u8=jnp.stack([r.gate_g01_u8 for r in chunk_recs], axis=0),
                cat_id_i8=jnp.stack([r.cat_id_i8 for r in chunk_recs], axis=0),
                elig_mask=jnp.stack([r.elig_mask for r in chunk_recs], axis=0),
                trigger_now=jnp.stack([r.trigger_now for r in chunk_recs], axis=0),
            )
            return SingleIntervStepRec(
                log_d_after=lax.dynamic_update_slice_in_dim(
                    buf_c.log_d_after, chunk_stacked.log_d_after, start_idx, axis=0
                ),
                log_alpha_seg_l=lax.dynamic_update_slice_in_dim(
                    buf_c.log_alpha_seg_l, chunk_stacked.log_alpha_seg_l, start_idx, axis=0
                ),
                w_prefix_before=lax.dynamic_update_slice_in_dim(
                    buf_c.w_prefix_before, chunk_stacked.w_prefix_before, start_idx, axis=0
                ),
                gate_g01_u8=lax.dynamic_update_slice_in_dim(
                    buf_c.gate_g01_u8, chunk_stacked.gate_g01_u8, start_idx, axis=0
                ),
                cat_id_i8=lax.dynamic_update_slice_in_dim(
                    buf_c.cat_id_i8, chunk_stacked.cat_id_i8, start_idx, axis=0
                ),
                elig_mask=lax.dynamic_update_slice_in_dim(
                    buf_c.elig_mask, chunk_stacked.elig_mask, start_idx, axis=0
                ),
                trigger_now=lax.dynamic_update_slice_in_dim(
                    buf_c.trigger_now, chunk_stacked.trigger_now, start_idx, axis=0
                ),
            )

        self._si_update_chunk_cache[k_i] = _si_update_chunk_impl
        return _si_update_chunk_impl

    def _get_si_chunk_starts_d(self, k_chunk: int) -> list[jax.Array]:
        """Pre-allocated scalar `int32` device slice offsets `p * k_chunk` (zero H2D, zero recompile)."""
        k_i = int(k_chunk)
        cached = self._si_chunk_starts_cache.get(k_i)
        if cached is not None:
            return cached
        n_chunks = self.rl_cfg.horizon // k_i
        starts = [jax.device_put(np.int32(p * k_i), self._sharding) for p in range(n_chunks)]
        self._si_chunk_starts_cache[k_i] = starts
        return starts

    def _get_grp_starts_d(self, n_grp_total: int) -> list[jax.Array]:
        """Pre-allocated scalar `int32` device group indices `0..n_grp_total-1` (0 H2D)."""
        n_i = int(n_grp_total)
        cached = self._grp_starts_d_cache.get(n_i)
        if cached is not None:
            return cached
        starts = [jax.device_put(np.int32(g), self._sharding) for g in range(n_i)]
        self._grp_starts_d_cache[n_i] = starts
        return starts

    def _resolve_pipe_k(self, *, can_pipeline: bool, pipe_mode: str = "") -> int:
        """Return micro-chunk `K_pipe` for flat pipelined sweeps.

        Defaults to `B_pipe = 2048` (`K_pipe = K` when `Bc * K <= 2048`), unlocking the donated
        pre-packed rollout ring on `raw1_selfplay`, while preserving `HYDRA3_PIPE_K` override.
        """
        K = self.pack_steps
        Bc = int(self.rl_cfg.batch_per_cohort)
        T = int(self.rl_cfg.horizon)
        if not (can_pipeline and pipe_mode in ("flat_split_bf16", "flat_u32", "raw1_selfplay")):
            return K
        env_k = os.environ.get("HYDRA3_PIPE_K", "").strip()
        if env_k:
            try:
                k_req = int(env_k)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid HYDRA3_PIPE_K={env_k!r}: expected positive integer"
                ) from exc
            if k_req <= 0:
                raise ValueError(f"Invalid HYDRA3_PIPE_K={env_k!r}: must be >= 1")
            max_k = min(T, max(1, 2048 // max(1, Bc)))
            cand = min(k_req, max_k)
            while cand > 1 and (T % cand != 0):
                cand -= 1
            if cand >= 1 and (T % cand == 0) and (Bc * cand <= 2048):
                return cand
        max_k = min(T, max(1, 2048 // max(1, Bc)))
        cand = min(K, max_k)
        while cand > 1 and ((K % cand != 0) or (T % cand != 0)):
            cand -= 1
        return cand

    def _should_defer_actor_ema_compact(self, *, use_league: bool, need_actor_ema: bool) -> bool:
        """Defer league `actor_ema` sweep to post-rollout active-hero compaction when opp frac >= 0.15."""
        if not (use_league and need_actor_ema and self._can_compact_ema):
            return False
        if float(self._league_eff_opp_frac) < 0.15:
            return False
        env_v = os.environ.get("HYDRA3_DEFER_LEAGUE_ACTOR_EMA", "1").strip().lower()
        return env_v not in ("0", "false", "no", "off")

    def _get_ones_bool_d(self, n_rows: int) -> jax.Array:
        n_i = int(n_rows)
        arr = self._ones_bool_d_cache.get(n_i)
        if arr is None:
            arr = jax.device_put(np.ones((n_i,), dtype=np.bool_), self._sharding)
            self._ones_bool_d_cache[n_i] = arr
        return arr
