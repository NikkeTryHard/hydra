"""Core search engine state, lifecycle, flat submit, and stage rollout methods."""

from __future__ import annotations

import inspect
import weakref
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np

from hydra3_v8._runtime import (
    FlatPubLayout,
    detect_pool_num_slots,
    plan_model_grouped_crn_waves,
    prefetch_d2h,
    resolve_flat_pub_layout,
    sample_hard_worlds,
)
from hydra3_v8.joint_dfa_proposal import resolve_resampler
from hydra3_v8.search.common import (
    _MASK64,
    V8SearchConfig,
    V8SearchTelemetry,
    _acquire_fast_step_pool,
    _release_fast_step_pool,
)
from hydra3_v8.search.halving import (
    _cfg_anti_gridlock_active,
    _cfg_want_b2_danger,
    _cfg_want_q_opps,
)


class _EngineCoreMixin:
    @property
    def hard_root_accum_enabled(self) -> bool:
        return int(getattr(self.cfg, "hard_root_accum_min", 0)) > 0

    def _job_id_for_vc(self, vc_id: int) -> int:
        if self.vc_to_job is None:
            return 0
        return int(self.vc_to_job.get(int(vc_id), 0))

    def _cfg_for_vc(self, vc_id: int) -> V8SearchConfig:
        if self.vc_to_cfg is None:
            return self.cfg
        return self.vc_to_cfg.get(int(vc_id), self.cfg)

    def _seed_for_vc(self, vc_id: int) -> int:
        if self.vc_to_seed is not None and int(vc_id) in self.vc_to_seed:
            return int(self.vc_to_seed[int(vc_id)])
        return int(self._cfg_for_vc(vc_id).seed)

    def _local_c_for_vc(self, vc_id: int) -> int:
        if self.vc_to_local_c is None:
            return int(vc_id)
        return int(self.vc_to_local_c.get(int(vc_id), int(vc_id)))

    def _telemetry_for_job(self, job_id: int) -> V8SearchTelemetry:
        if self.telemetry_by_job is None:
            return self.telemetry
        jid = int(job_id)
        tel = self.telemetry_by_job.get(jid)
        if tel is None:
            tel = V8SearchTelemetry()
            self.telemetry_by_job[jid] = tel
        return tel

    def _telemetry_for_vc(self, vc_id: int) -> V8SearchTelemetry:
        return self._telemetry_for_job(self._job_id_for_vc(vc_id))

    def pending_hard_root_count(self, job_id: int | None = None) -> int:
        """Return count of paused hard roots in E1+S4W accumulators (all or one `job_id`)."""
        if job_id is None:
            return len(self._accum_buf_e1) + len(self._accum_buf_s4w)
        jid = int(job_id)
        return sum(1 for it in self._accum_buf_e1 if int(it.get("job_id", 0)) == jid) + sum(
            1 for it in self._accum_buf_s4w if int(it.get("job_id", 0)) == jid
        )

    def _all_known_cfgs(self) -> tuple[V8SearchConfig, ...]:
        if not self.vc_to_cfg:
            return (self.cfg,)
        seen: dict[int, V8SearchConfig] = {id(self.cfg): self.cfg}
        for c_v in self.vc_to_cfg.values():
            seen[id(c_v)] = c_v
        return tuple(seen.values())

    def _want_q_opps(self) -> bool:
        return any(_cfg_want_q_opps(c) for c in self._all_known_cfgs())

    def _anti_gridlock_active(self) -> bool:
        return any(_cfg_anti_gridlock_active(c) for c in self._all_known_cfgs())

    def _want_b2_danger(self) -> bool:
        return any(_cfg_want_b2_danger(c) for c in self._all_known_cfgs())

    def __post_init__(self) -> None:
        self.u4_payoff = np.asarray(self.u4_payoff, dtype=np.float32)
        if self.merge_s4w_within_wave_cap is None:
            self.merge_s4w_within_wave_cap = False
        if self.batch_merged_cohort_prep is None:
            self.batch_merged_cohort_prep = not bool(self.is_cpu)
        if self.fuse_portfolio_waves is None:
            self.fuse_portfolio_waves = bool(getattr(self.cfg, "fuse_portfolio_waves", True))
        if self.packed_tok_pub is None:
            self.packed_tok_pub = bool(getattr(self.cfg, "packed_tok_pub", False))
        sp_packed = getattr(self.sp, "packed_tok_pub", None)
        if isinstance(sp_packed, bool) and sp_packed != bool(self.packed_tok_pub):
            raise ValueError(
                f"SearchPool packed_tok_pub={sp_packed} disagrees with V8SearchEngine "
                f"packed_tok_pub={bool(self.packed_tok_pub)}"
            )
        if self.sharding is None:
            self._single_device_sharding = True
        else:
            dev_set = getattr(self.sharding, "device_set", None)
            self._single_device_sharding = (dev_set is None) or (len(dev_set) <= 1)
        self.num_slots = detect_pool_num_slots(self.sp, self.num_slots)
        if self._want_q_opps() and hasattr(self.sp, "get_slot_views"):
            sv0 = self.sp.get_slot_views(0)
            if isinstance(sv0, Mapping) and ("leaf_util" in sv0) and ("leaf_util4" not in sv0):
                raise RuntimeError(
                    "SearchPool slot view is missing 'leaf_util4', which is required when "
                    "--mp-pikl-leak-weight > 0 or --margin-gate-tau-m >= 0."
                )
        buf_cap = max(1, int(self.wave_cap))
        self._acts_bufs = [np.zeros((buf_cap,), dtype=np.int32) for _ in range(self.num_slots)]
        load_fn = getattr(self.sp, "load_stage2_wave_ragged", None)
        load_doc = (getattr(load_fn, "__doc__", None) or "") if load_fn is not None else ""
        has_min_b = "min_bucket" in load_doc
        if (not has_min_b) and callable(load_fn):
            try:
                has_min_b = "min_bucket" in inspect.signature(load_fn).parameters
            except (TypeError, ValueError):
                has_min_b = False
        self._load_accepts_min_bucket = bool(has_min_b)
        self._has_fused_step_pack = hasattr(self.sp, "step_wave_and_pack_pub")
        can_fast_step = (
            hasattr(self.sp, "configure_step_defaults")
            and hasattr(self.sp, "step_wave_and_pack_pub_fast")
            and bool(self.rollout_buckets)
        )
        if can_fast_step:
            cfg_key = (
                tuple(int(b) for b in self.rollout_buckets),
                tuple(float(x) for x in self.u4_payoff.reshape(-1).tolist()),
            )
            sp_id = id(self.sp)
            allowed, need_cfg = _acquire_fast_step_pool(sp_id, cfg_key)
            if allowed:
                if need_cfg:
                    try:
                        self.sp.configure_step_defaults(self.rollout_buckets, payoff=self.u4_payoff)
                    except Exception:
                        _release_fast_step_pool(sp_id, cfg_key)
                        raise
                self._fast_step_finalizer = weakref.finalize(
                    self, _release_fast_step_pool, sp_id, cfg_key
                )
                self._has_fast_step_pack = True
        # Direct closure-bound / fused JITs dispatch non-blocking C++ `PjitFunction::Call` +
        # `copy_to_host_async()` on the main thread (zero ThreadPoolExecutor Future/GIL churn).
        # Keep `_h2d_exec` only for legacy unbound callers without closure-bound JITs.
        has_bound = bool(self.portfolio_bound_jits) or bool(self.fused_portfolio_jits)
        if (not self.is_cpu) and (self.sharding is not None) and (not has_bound):
            self._h2d_exec = ThreadPoolExecutor(max_workers=2, thread_name_prefix="v8-h2d")
        use_cube = resolve_resampler(
            getattr(self.cfg, "resampler", ""), bool(getattr(self.cfg, "cube_compress", False))
        ) in ("box_split_cube", "rank_cube")
        use_cv = bool(getattr(self.cfg, "use_residual_cv", False))
        has_dep_g = bool(self.cfg.dep_phys_gamma) and any(x != 0.0 for x in self.cfg.dep_phys_gamma)
        use_bep = float(getattr(self.cfg, "bernoulli_ep_tau", 0.0)) > 0.0
        if (self.infonce_use_physics or has_dep_g or use_bep or use_cube or use_cv) and float(
            self.cfg.safebayes_eta
        ) > 0.0:
            self._phys_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="v8-phys")

    def close(self) -> None:
        if self._fast_step_finalizer is not None:
            self._fast_step_finalizer()
            self._fast_step_finalizer = None
        self._has_fast_step_pack = False
        if self._h2d_exec is not None:
            self._h2d_exec.shutdown(wait=True)
            self._h2d_exec = None
        if self._phys_exec is not None:
            self._phys_exec.shutdown(wait=True)
            self._phys_exec = None

    def _get_flat_layout(self, bucket: int) -> FlatPubLayout | None:
        b = int(bucket)
        if b not in self._flat_layouts:
            lay = resolve_flat_pub_layout(
                self.mext,
                b,
                int(self.cfg.wire_version),
                packed_tok_pub=bool(self.packed_tok_pub),
                sp=self.sp,
            )
            if lay is not None and (b not in self.pub_splits or lay.tot_w != self.pub_splits[b][1]):
                lay = None
            self._flat_layouts[b] = lay
        return self._flat_layouts[b]

    def _sample_hard_worlds(
        self,
        sb_list: list[bytes],
        tok_h: np.ndarray,
        b1_h: np.ndarray | None,
        b2_h: np.ndarray | None,
        enc_h: Any | None,
        seed_u64: int,
        cand_tile_mask: np.ndarray | None = None,
        snaps_bytes: np.ndarray | None = None,
        snap_mask: np.ndarray | None = None,
        shortlist_tile_faces: np.ndarray | None = None,
        enc_indices: np.ndarray | None = None,
        rank_cube_stage2_ctx: dict[str, Any] | None = None,
        residual_cv_ctx: dict[str, Any] | None = None,
        rank_cube_stage0_only: bool = False,
        precomputed_proposal: tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None]
        | None = None,
        precomputed_phys: np.ndarray | None = None,
        precomputed_sc_ic: np.ndarray | None = None,
        b2_danger_h: np.ndarray | None = None,
        shortlist_has_non_discard: np.ndarray | None = None,
        root_seeds_u64: np.ndarray | None = None,
        root_uids: np.ndarray | None = None,
        cfg_override: V8SearchConfig | None = None,
        telemetry_override: V8SearchTelemetry | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return sample_hard_worlds(
            cfg=self.cfg if cfg_override is None else cfg_override,
            mext=self.mext,
            sp=self.sp,
            telemetry=self.telemetry if telemetry_override is None else telemetry_override,
            b2_logit_bias=self.b2_logit_bias,
            infonce_score_fn=self.infonce_score_fn,
            infonce_params=self.infonce_params,
            infonce_use_physics=self.infonce_use_physics,
            sharding=self.sharding,
            sb_list=sb_list,
            tok_h=tok_h,
            b1_h=b1_h,
            b2_h=b2_h,
            enc_h=enc_h,
            seed_u64=seed_u64,
            cand_tile_mask=cand_tile_mask,
            snaps_bytes=snaps_bytes,
            snap_mask=snap_mask,
            root_actor_fn=self.root_actor_fn,
            hero_buckets=self.hero_buckets,
            sb_actor_fn=self.sb_actor_fn,
            phys_exec=self._phys_exec,
            shortlist_tile_faces=shortlist_tile_faces,
            enc_indices=enc_indices,
            infonce_indexed_fn=self.infonce_indexed_fn,
            rank_cube_stage2_ctx=rank_cube_stage2_ctx,
            payoff=self.u4_payoff,
            infonce_meta=self.infonce_meta,
            residual_cv_ctx=residual_cv_ctx,
            rank_cube_stage0_only=rank_cube_stage0_only,
            precomputed_proposal=precomputed_proposal,
            precomputed_phys=precomputed_phys,
            precomputed_sc_ic=precomputed_sc_ic,
            b2_danger_h=b2_danger_h,
            shortlist_has_non_discard=shortlist_has_non_discard,
            root_seeds_u64=root_seeds_u64,
            root_uids=root_uids,
        )

    def _submit_flat(self, flat_np: np.ndarray, bucket: int, m_idx: int) -> Any:
        _, total_w = self.pub_splits[bucket]
        flat_u32 = flat_np[:total_w]
        if flat_u32.dtype != np.uint32 or not flat_u32.flags.c_contiguous:
            flat_u32 = np.ascontiguousarray(flat_u32, dtype=np.uint32)
        if m_idx < len(self.portfolio_bound_jits):
            bound_fn = self.portfolio_bound_jits[m_idx].get(bucket)
            if bound_fn is not None:
                if self.sharding is None or self._single_device_sharding:
                    out_d = bound_fn(flat_u32)
                else:
                    import jax

                    out_d = bound_fn(jax.device_put(flat_u32, self.sharding))
                if self.sharding is not None:
                    prefetch_d2h(out_d)
                return out_d
        inf_p = self.portfolio_infer_params[m_idx]
        jit_fn = self.portfolio_rollout_jits[m_idx][bucket]
        use_async = self._h2d_exec is not None and (int(bucket) > 512 or self._live_slots >= 2)
        if self.sharding is None:
            if use_async:
                assert self._h2d_exec is not None
                return self._h2d_exec.submit(jit_fn, inf_p, flat_u32)
            return jit_fn(inf_p, flat_u32)

        import jax

        def _run() -> Any:
            arg_d = (
                flat_u32
                if (
                    self._single_device_sharding
                    and getattr(jit_fn, "_cache_size", None) is not None
                )
                else jax.device_put(flat_u32, self.sharding)
            )
            out_d = jit_fn(inf_p, arg_d)
            prefetch_d2h(out_d)
            return out_d

        if use_async:
            assert self._h2d_exec is not None
            return self._h2d_exec.submit(_run)
        return _run()

    def _submit_fused_portfolio(self, flats_by_model: Sequence[np.ndarray], bucket: int) -> Any:
        _, total_w = self.pub_splits[bucket]
        args_u32: list[np.ndarray] = []
        for flat_np in flats_by_model:
            u = flat_np[:total_w]
            if u.dtype != np.uint32 or not u.flags.c_contiguous:
                u = np.ascontiguousarray(u, dtype=np.uint32)
            args_u32.append(u)
        fused_fn = self.fused_portfolio_jits[bucket]
        if self.sharding is None or self._single_device_sharding:
            out_d = fused_fn(*args_u32)
        else:
            import jax

            out_d = fused_fn(*jax.device_put(tuple(args_u32), self.sharding))
        if self.sharding is not None:
            prefetch_d2h(out_d)
        return out_d

    def _collect_ply_actions(
        self,
        job: tuple[np.ndarray | None, Any] | None,
        n_lanes: int,
        acts_buf: np.ndarray,
    ) -> np.ndarray:
        if job is None:
            acts_buf.fill(0)
            return acts_buf
        sl, job_f = job
        out = job_f.result() if isinstance(job_f, Future) else job_f
        arr = np.asarray(out, dtype=np.int32)
        if sl is None:
            return np.ascontiguousarray(arr[:n_lanes], dtype=np.int32)
        acts_buf.fill(0)
        acts_buf[sl] = arr[: int(sl.size)]
        return acts_buf

    def _run_stage_rollouts(
        self,
        sb_list: list[bytes],
        worlds_st: np.ndarray,
        wv_st: np.ndarray,
        root_cpos: Sequence[np.ndarray],
        root_cact: Sequence[np.ndarray],
        w_s: int,
        w_e: int,
        wave_seed: int,
        q_acc: list[np.ndarray],
        *,
        is_s4w_hard: np.ndarray | None = None,
        root_copy_ids: np.ndarray | None = None,
        q_opps_acc: list[np.ndarray] | None = None,
        root_seats_out: np.ndarray | None = None,
        root_job_ids: Sequence[int] | None = None,
        max_rollout_ply_override: int | None = None,
    ) -> None:
        # Win #1a: always keep E1 and S4W segregated (merge_within_wave_cap=False) so
        # 256-ply S4W stragglers never delay E1 stage completion/pruning or clear is_s4w=True.
        waves = plan_model_grouped_crn_waves(
            root_cpos,
            root_cact,
            w_s,
            w_e,
            len(self.portfolio_infer_params),
            self.wave_cap,
            self.rollout_buckets,
            is_s4w_hard=is_s4w_hard,
            merge_within_wave_cap=False,
        )
        self._run_wave_scheduler(
            sb_list,
            worlds_st,
            wv_st,
            w_s,
            waves,
            wave_seed,
            q_acc,
            root_copy_ids=root_copy_ids,
            q_opps_acc=q_opps_acc,
            root_seats_out=root_seats_out,
            root_job_ids=root_job_ids,
            max_rollout_ply_override=max_rollout_ply_override,
        )

    def _next_cohort_seed(
        self, cohort_idx: int, *, base_seed: int | None = None
    ) -> tuple[int, int]:
        c_i = int(cohort_idx)
        seq_c = self._cohort_call_seq.get(c_i, 0) + 1
        self._cohort_call_seq[c_i] = seq_c
        local_c = self._local_c_for_vc(c_i)
        b_seed = int(self.cfg.seed) if base_seed is None else int(base_seed)
        seed_c = (
            b_seed ^ ((local_c + 1) * 0xBF58476D1CE4E5B9) ^ (seq_c * 0x9E3779B97F4A7C15)
        ) & _MASK64
        return seq_c, seed_c
