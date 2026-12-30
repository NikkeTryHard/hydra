"""Resident-engine refill loop driving queued evaluation jobs."""

from __future__ import annotations

import gc
import importlib
import sys
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from hydra3_v8._runtime import (
    build_ext_eval_config,
    build_v8_summary_dict,
    ensure_tpu_import_path,
    make_root_actor_wrapper,
    make_sb_actor_wrapper,
    print_v8_summary,
    resolve_b2_logit_bias,
    resolve_rollout_wave_cap,
    resolve_vgrp_ckpt_path,
    warmup_v8_tpu_buckets,
)
from hydra3_v8.eval_queue.scheduler import (
    _ActiveCohort,
    _create_job_ext_pool,
    _d2h_opp_out,
    _JobRuntime,
    _merge_mortal_p2_many,
    _merge_opp_preps_many,
    _MultiPoolRouter,
    _reset_job_pool,
    _resolve_eps_buckets,
    _resolve_queue_buckets,
    _step_job_cohort,
    _warmup_epsilon_once,
)
from hydra3_v8.eval_queue.spec import (
    _SHARED_MODEL_KEYS,
    DEFAULT_P2_BUCKETS,
    MAX_MERGED_OPP_BATCH,
    VC_STRIDE,
    EvalJobSpec,
)
from hydra3_v8.joint_dfa_proposal import resolve_proposal_mode
from hydra3_v8.search_v8_tpu import V8SearchConfig, V8SearchEngine, V8SearchTelemetry


def _facade_lookup(name: str) -> Any:
    mod = sys.modules.get("hydra3_v8.eval_queue_tpu")
    if mod is None:
        import hydra3_v8.eval_queue_tpu as mod
    return getattr(mod, name)


def run_eval_queue(
    base_cfg: V8SearchConfig,
    jobs: Sequence[EvalJobSpec],
    *,
    watermark: int = 1536,
    max_ticks: int = 0,
    models_override: Any = None,
    search_pool_override: Any = None,
    opp_adapters_override: Mapping[tuple[str, str, bool], Any] | None = None,
    pool_factory_override: Callable[[int, EvalJobSpec, Any, Any], Any] | None = None,
    mext_override: Any = None,
    vgrp_path_override: Path | None = None,
    on_job_retired: Callable[[int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run all queued jobs continuously on ONE resident TPU `V8SearchEngine` + `BeliefSearchPool`."""
    if not jobs:
        raise ValueError("run_eval_queue requires at least one EvalJobSpec")
    if int(watermark) <= 0:
        raise ValueError(f"watermark must be positive, got {watermark}")
    base_cfg.validate()
    for job in jobs:
        job.validate()
    resolved_cfgs = [j.resolve_search_cfg(base_cfg) for j in jobs]
    for job, j_cfg in zip(jobs, resolved_cfgs):
        for sk in _SHARED_MODEL_KEYS:
            if getattr(j_cfg, sk) != getattr(base_cfg, sk):
                raise ValueError(f"Job {job.name!r} overrides shared field {sk}")
        if len(jobs) > 1:
            prop_m = resolve_proposal_mode(
                getattr(j_cfg, "proposal_mode", ""),
                bool(getattr(j_cfg, "constructive_tenpai", False)),
            )
            if prop_m != "defensive_mis":
                raise ValueError(
                    f"Multi-job eval queue requires proposal_mode='defensive_mis' for "
                    f"flush-invariant per-root RNG; job {job.name!r} resolved {prop_m!r}"
                )

    vgrp_path = (
        vgrp_path_override
        if vgrp_path_override is not None
        else resolve_vgrp_ckpt_path(base_cfg.vgrp_ckpt)
    )
    ensure_tpu_import_path()
    from hydra3_tpu.runtime_env import configure_tpu_runtime_env

    configure_tpu_runtime_env()

    import jax
    from hydra3_tpu.config import detect_tpu_kernel_config, payoff_vector
    from hydra3_tpu.ext.eval_ext_tpu import (
        AIVAT_CHANNELS,
        EvalCombatCounts,
        _OpponentAdapter,
        atomic_write_json,
        build_eval_json_summary,
    )
    from hydra3_tpu.kernels.dispatch import make_kernel_ops

    mext = mext_override if mext_override is not None else importlib.import_module("_mahcu_tpu_ext")
    wire_v, portfolio_paths, packed_tok = (
        int(base_cfg.wire_version),
        base_cfg.portfolio_paths(),
        bool(base_cfg.packed_tok_pub),
    )
    max_k = max(int(c.k_worlds) for c in resolved_cfgs)
    max_m = max(int(c.shortlist_m) for c in resolved_cfgs)
    req_slots = 9 if (len(portfolio_paths) == 3 and bool(base_cfg.fuse_portfolio_waves)) else 6
    sp_cpp: Any | None = search_pool_override
    if models_override is not None:
        models = models_override
    else:
        if packed_tok and sp_cpp is None:
            wc0 = resolve_rollout_wave_cap(
                max_k, max_m, is_cpu=(jax.devices()[0].platform == "cpu")
            )
            sp_cpp = _facade_lookup("create_belief_search_pool")(
                mext,
                base_cfg.tables_dir,
                batch_size=wc0,
                num_threads=base_cfg.num_threads,
                wire_version=wire_v,
                num_slots=req_slots,
                packed_tok_pub=True,
            )
        models = _facade_lookup("load_tpu_search_models")(
            mext=mext,
            cand_ckpt=base_cfg.cand_ckpt,
            portfolio_paths=portfolio_paths,
            wire_v=wire_v,
            k_worlds=max_k,
            shortlist_m=max_m,
            oracle_belief=all(bool(c.oracle_belief) for c in resolved_cfgs),
            infonce_ckpt=base_cfg.infonce_ckpt,
            packed_tok_pub=packed_tok,
            sp=sp_cpp,
        )
    hero_wv = getattr(models.hero_cfg, "wire_version", None)
    if hero_wv is not None and int(hero_wv) != wire_v:
        raise ValueError(
            f"Hero checkpoint {base_cfg.cand_ckpt!r} has wire_version={int(hero_wv)}, "
            f"but --wire-version={wire_v} was passed; pass --wire-version {int(hero_wv)}."
        )
    if sp_cpp is None:
        sp_cpp = _facade_lookup("create_belief_search_pool")(
            mext,
            base_cfg.tables_dir,
            batch_size=models.wave_cap,
            num_threads=base_cfg.num_threads,
            wire_version=wire_v,
            num_slots=req_slots,
            packed_tok_pub=packed_tok,
        )
    if hasattr(sp_cpp, "load_vgrp"):
        sp_cpp.load_vgrp(str(vgrp_path))

    hero_buckets, opp_buckets = _resolve_queue_buckets(jobs)
    p2_buckets = DEFAULT_P2_BUCKETS
    b2_bias = resolve_b2_logit_bias(hero_meta=models.hero_meta, infonce_meta=models.infonce_meta)
    tpu_info = detect_tpu_kernel_config("xla" if models.is_cpu else "tier2")
    tpu_chip = tpu_info.chip_name
    eff_backend = "xla" if models.is_cpu else tpu_info.backend
    hero_directed = bool(getattr(models.hero_cfg, "directed_graph_bias", False))
    rkops_by_directed: dict[bool, dict[str, Any]] = {hero_directed: models.hero_ops}

    def _get_opp_rkops(directed: bool) -> dict[str, Any]:
        flag = bool(directed)
        if flag not in rkops_by_directed:
            rkops_by_directed[flag] = make_kernel_ops(eff_backend, directed_graph_bias=flag)[1]
        return rkops_by_directed[flag]

    adapters: dict[tuple[str, str, bool], Any] = (
        dict(opp_adapters_override) if opp_adapters_override is not None else {}
    )
    opp_v72_cfgs: dict[tuple[str, str, bool], Any] = {}
    for j_spec, j_cfg in zip(jobs, resolved_cfgs):
        okey = j_spec.opp_key()
        if okey in adapters:
            continue
        ot = j_spec.ext_opp_type()
        ov72 = _facade_lookup("load_ckpt_cfg")(j_spec.opp_ckpt, None) if ot == "v72" else None
        opp_v72_cfgs[okey] = ov72
        tmp_ext = build_ext_eval_config(j_cfg, models.hero_cfg.preset, ov72, models.is_cpu)
        opp_rkops = (
            _get_opp_rkops(bool(getattr(ov72, "directed_graph_bias", False)))
            if (ot == "v72" and ov72 is not None)
            else models.hero_ops
        )
        adapters[okey] = _OpponentAdapter(
            ot,
            j_spec.opp_ckpt,
            tmp_ext.opp_arch,
            tmp_ext.resolve_opp_prec()[0],
            opp_rkops,
            models.dev,
            use_pallas=(not models.is_cpu),
            opp_wire_version=tmp_ext.opp_wire_version,
            opp_v72_cfg_override=ov72,
        )

    if not models.is_cpu:
        use_sb = any(
            float(c.safebayes_eta) > 0.0 and not bool(c.oracle_belief) for c in resolved_cfgs
        )
        uniq_k_props = tuple(dict.fromkeys(int(c.k_prop) for c in resolved_cfgs))
        warmup_v8_tpu_buckets(
            root_jit=models.root_jit,
            hero_fwd_p=models.hero_fwd_p,
            hero_buckets=hero_buckets,
            wire_v=wire_v,
            jits_by_cfg=models.jits_by_cfg,
            portfolio_cfgs=models.portfolio_cfgs,
            portfolio_infs=models.portfolio_infs,
            rollout_buckets=models.rollout_buckets,
            pub_splits=models.pub_splits,
            infonce_jit=models.infonce_jit,
            infonce_params=models.infonce_params,
            infonce_use_physics=models.infonce_use_physics,
            hero_width=int(models.hero_cfg.width),
            k_prop=uniq_k_props[0],
            sh=models.sharding,
            sb_actor_jit=models.sb_actor_jit if use_sb else None,
            infonce_indexed_jit=models.infonce_indexed_jit,
            portfolio_bound_jits=models.portfolio_bound_jits or None,
            fused_portfolio_jits=models.fused_portfolio_jits
            if base_cfg.fuse_portfolio_waves
            else None,
            packed_tok_pub=packed_tok,
        )
        if (
            len(uniq_k_props) > 1
            and models.infonce_params is not None
            and (models.infonce_jit is not None or models.infonce_indexed_jit is not None)
        ):
            for extra_kp in uniq_k_props[1:]:
                warmup_v8_tpu_buckets(
                    root_jit=lambda *_a: 0,
                    hero_fwd_p=models.hero_fwd_p,
                    hero_buckets=hero_buckets,
                    wire_v=wire_v,
                    jits_by_cfg={},
                    portfolio_cfgs=(),
                    portfolio_infs=(),
                    rollout_buckets=(),
                    pub_splits={},
                    infonce_jit=models.infonce_jit,
                    infonce_params=models.infonce_params,
                    infonce_use_physics=models.infonce_use_physics,
                    hero_width=int(models.hero_cfg.width),
                    k_prop=extra_kp,
                    sh=models.sharding,
                    sb_actor_jit=None,
                    infonce_indexed_jit=models.infonce_indexed_jit,
                    portfolio_bound_jits=None,
                    fused_portfolio_jits=None,
                    packed_tok_pub=packed_tok,
                )
        for okey, adp in adapters.items():
            if okey[0] != "epsilon760" and hasattr(adp, "warmup_buckets"):
                adp.warmup_buckets(opp_buckets, p2_buckets)

    router = _MultiPoolRouter()
    job_rts: list[_JobRuntime] = []
    tel_by_job: dict[int, V8SearchTelemetry] = {}
    vc_to_job: dict[int, int] = {}
    vc_to_cfg: dict[int, V8SearchConfig] = {}
    vc_to_seed: dict[int, int] = {}
    vc_to_local_c: dict[int, int] = {}
    for jid, (j_spec, j_cfg) in enumerate(zip(jobs, resolved_cfgs)):
        ot, okey, nc = j_spec.ext_opp_type(), j_spec.opp_key(), j_spec.resolved_num_cohorts()
        ext_j = replace(
            build_ext_eval_config(
                j_cfg, models.hero_cfg.preset, opp_v72_cfgs.get(okey), models.is_cpu
            ),
            bidirectional=bool(j_spec.bidirectional),
            indep_dir_seeds=bool(j_spec.indep_dir_seeds),
            use_aivat=bool(j_spec.use_aivat),
            json_out="",
        )
        job_rts.append(
            _JobRuntime(
                jid,
                j_spec,
                j_cfg,
                ext_j,
                ot,
                okey,
                nc,
                j_spec.expected_games(),
                _resolve_eps_buckets(j_spec.cohort_batch) if ot == "epsilon760" else opp_buckets,
            )
        )
        tel_by_job[jid] = V8SearchTelemetry()
        for lc in range(nc):
            vc = jid * VC_STRIDE + lc
            vc_to_job[vc], vc_to_cfg[vc], vc_to_seed[vc], vc_to_local_c[vc] = (
                jid,
                j_cfg,
                int(j_spec.seed),
                lc,
            )

    u_mode: Any = getattr(base_cfg, "utility_mode", "arena") or "arena"
    engine = V8SearchEngine(
        cfg=base_cfg,
        mext=mext,
        eval_pool=router,
        sp=sp_cpp,
        root_actor_fn=make_root_actor_wrapper(models),
        portfolio_infer_params=models.portfolio_infs,
        portfolio_rollout_jits=tuple(models.jits_by_cfg[pc] for pc in models.portfolio_cfgs),
        pub_splits=models.pub_splits,
        rollout_buckets=models.rollout_buckets,
        wave_cap=models.wave_cap,
        u4_payoff=np.asarray(payoff_vector(u_mode), dtype=np.float32),
        sharding=models.sharding,
        b2_logit_bias=b2_bias,
        infonce_score_fn=models.infonce_jit,
        infonce_params=models.infonce_params,
        infonce_use_physics=models.infonce_use_physics,
        is_cpu=models.is_cpu,
        num_slots=req_slots,
        hero_buckets=hero_buckets,
        sb_actor_fn=make_sb_actor_wrapper(models),
        infonce_indexed_fn=models.infonce_indexed_jit,
        infonce_meta=models.infonce_meta,
        portfolio_bound_jits=models.portfolio_bound_jits,
        fused_portfolio_jits=models.fused_portfolio_jits,
        fuse_portfolio_waves=bool(base_cfg.fuse_portfolio_waves),
        packed_tok_pub=packed_tok,
        telemetry_by_job=tel_by_job,
        vc_to_job=vc_to_job,
        vc_to_cfg=vc_to_cfg,
        vc_to_seed=vc_to_seed,
        vc_to_local_c=vc_to_local_c,
    )

    pending: deque[tuple[int, int]] = deque(
        (jr.job_id, lc) for jr in job_rts for lc in range(jr.num_cohorts)
    )
    active_slots: list[_ActiveCohort] = []
    summaries: dict[int, dict[str, Any]] = {}
    eps_warmed: set[tuple[tuple[str, str, bool], tuple[int, ...]]] = set()
    eff_max_ticks = (
        int(max_ticks)
        if int(max_ticks) > 0
        else max(32768, sum(jr.expected_games for jr in job_rts) * 4)
    )

    def _retire_if_ready(jid: int) -> None:
        jr = job_rts[jid]
        if jr.retired or jr.done_cohorts < jr.num_cohorts:
            return
        if engine.pending_hard_root_count(jid) != 0:
            raise RuntimeError(f"Job {jr.spec.name!r} has pending paused roots at retirement")
        assert jr.pool is not None
        h = jr.pool.get_finished_quad_aivat_and_combat()
        q1_p = np.asarray(h.get("quads_1v3_p", np.empty((0, 4))), dtype=np.float64)
        q1_sc = np.asarray(h.get("quads_1v3_score", np.empty((0,))), dtype=np.float64)
        q1_cv = np.asarray(
            h.get("quads_1v3_cv", np.zeros((q1_p.shape[0], AIVAT_CHANNELS))), dtype=np.float64
        )
        q3_p = np.asarray(h.get("quads_3v1_p", np.empty((0, 4))), dtype=np.float64)
        q3_sc = np.asarray(h.get("quads_3v1_score", np.empty((0,))), dtype=np.float64)
        q3_cv = np.asarray(
            h.get("quads_3v1_cv", np.zeros((q3_p.shape[0], AIVAT_CHANNELS))), dtype=np.float64
        )
        games_to = int(h.get("games_timed_out", 0))
        quad_g = (int(q1_p.shape[0]) + (int(q3_p.shape[0]) if jr.spec.bidirectional else 0)) * 4
        fin_g = int(h["games_finished"]) if "games_finished" in h else quad_g
        if games_to > 0 or fin_g != jr.expected_games or quad_g != jr.expected_games:
            raise RuntimeError(
                f"Job {jr.spec.name!r} incomplete: {fin_g}/{quad_g}/{jr.expected_games}"
            )
        raw_eval = build_eval_json_summary(
            jr.ext_cfg,
            quads_1v3_p=q1_p,
            quads_1v3_score=q1_sc,
            quads_1v3_cv=q1_cv,
            quads_3v1_p=q3_p,
            quads_3v1_score=q3_sc,
            quads_3v1_cv=q3_cv,
            combat_1v3=EvalCombatCounts.from_array(h.get("combat_1v3")),
            combat_3v1=EvalCombatCounts.from_array(h.get("combat_3v1")),
            eval_wall_s=max(time.perf_counter() - jr.t0, 1.0e-6),
            games_timed_out=games_to,
            eff_batch_games=jr.spec.cohort_batch * jr.num_cohorts,
            tpu_chip=tpu_chip,
            nn_buckets=hero_buckets,
        )
        j_cfg = jr.search_cfg
        summary = build_v8_summary_dict(
            raw_eval,
            tel_by_job[jid].to_dict(),
            j_cfg,
            vgrp_path=vgrp_path,
            portfolio_paths=portfolio_paths,
            infonce_use_physics=models.infonce_use_physics,
            b2_bias=b2_bias,
        )
        summary.update(
            job_name=jr.spec.name,
            search_mp_pikl_tau=float(j_cfg.mp_pikl_tau),
            search_mp_pikl_leak_weight=float(j_cfg.mp_pikl_leak_weight),
            search_mp_pikl_deterministic=bool(j_cfg.mp_pikl_deterministic),
            search_margin_gate_tau_m=float(j_cfg.margin_gate_tau_m),
            search_ggse_eps=float(j_cfg.ggse_eps),
            search_hard_root_accum_min=int(j_cfg.hard_root_accum_min),
            search_hard_root_accum_max_ticks=int(j_cfg.hard_root_accum_max_ticks),
        )
        if jr.spec.json_out:
            atomic_write_json(jr.spec.json_out, summary)
        summaries[jid], jr.retired = summary, True
        router.unregister_pool(jid)
        jr.pool = None
        print_v8_summary(summary)
        if on_job_retired is not None:
            on_job_retired(jid, summary)

    def _admit() -> None:
        n_alive_tot = sum(a.n_alive for a in active_slots)
        while pending and ((not active_slots) or n_alive_tot <= int(watermark)):
            jid, lc = pending.popleft()
            jr = job_rts[jid]
            if jr.pool is None:
                adp = adapters[jr.opp_key]
                jr.pool = (
                    pool_factory_override(jid, jr.spec, jr.ext_cfg, adp)
                    if pool_factory_override is not None
                    else _create_job_ext_pool(mext, jr, opp_adapter=adp)
                )
                _reset_job_pool(jr.pool, jr)
                router.register_pool(jid, jr.pool)
                jr.t0 = time.perf_counter()
            prep = jr.pool.prepare_cohort_initial(lc, hero_buckets, jr.opp_buckets)
            eps_w_key = (jr.opp_key, jr.opp_buckets)
            if (
                jr.opp_type == "epsilon760"
                and (not models.is_cpu)
                and eps_w_key not in eps_warmed
                and isinstance(prep.get("opp_batch"), dict)
            ):
                adp = adapters[jr.opp_key]
                _warmup_epsilon_once(
                    adp,
                    prep["opp_batch"],
                    jr.opp_buckets,
                    force_max=bool(getattr(jr.pool, "epsilon_force_max_bucket", False)),
                    use_2d=isinstance(prep.get("opp_batch_2d"), dict)
                    and getattr(adp, "eps_jit_2d", None) is not None,
                    use_flat=isinstance(prep.get("opp_batch_flat"), dict),
                )
                eps_warmed.add(eps_w_key)
            if bool(prep.get("cohort_done", False)):
                jr.done_cohorts += 1
                _retire_if_ready(jid)
                continue
            n_al = int(prep.get("n_alive", jr.spec.cohort_batch))
            active_slots.append(_ActiveCohort(jid, lc, jid * VC_STRIDE + lc, prep, n_al))
            n_alive_tot += n_al

    ticks, gc_on = 0, gc.isenabled()
    if gc_on and (not models.is_cpu):
        gc.collect()
        gc.disable()
    try:
        _admit()
        while (active_slots or pending) and ticks < eff_max_ticks:
            _admit()
            if not active_slots:
                break
            opp_pend: list[tuple[Any, list[tuple[int, int, int]]]] = []
            by_okey: dict[tuple[str, str, bool], list[tuple[int, dict[str, Any]]]] = {}
            for s_i, slot in enumerate(active_slots):
                if int(slot.prep.get("n_opp", 0)) > 0:
                    by_okey.setdefault(job_rts[slot.job_id].opp_key, []).append((s_i, slot.prep))
            for okey, items_k in by_okey.items():
                adp = adapters[okey]
                if okey[0] == "epsilon760":
                    for s_i, p_s in items_k:
                        opp_pend.append(
                            (
                                adp.put_and_launch(p_s, models.is_cpu),
                                [(s_i, 0, int(p_s.get("n_opp", 0)))],
                            )
                        )
                else:
                    for m_prep, s_map in _merge_opp_preps_many(
                        items_k, okey[0], opp_buckets, max_batch=MAX_MERGED_OPP_BATCH
                    ):
                        opp_pend.append((adp.put_and_launch(m_prep, models.is_cpu), s_map))

            sum_h = sum(int(a.prep.get("n_hero", 0)) for a in active_slots)
            sum_o = sum(int(a.prep.get("n_opp", 0)) for a in active_slots)
            sum_p = sum(int(a.prep.get("n_paused", 0)) for a in active_slots)
            all_paused = (sum_h == 0) and (sum_o == 0) and (sum_p > 0)
            use_accum = engine.hard_root_accum_enabled and all(
                hasattr(job_rts[a.job_id].pool, "unpause_lanes_with_actions") for a in active_slots
            )
            force_flush = all_paused or (not use_accum) or (ticks + 1 >= eff_max_ticks)
            if sum_h > 0 or force_flush:
                h_acts, unpause_map = engine.step_or_accumulate_merged(
                    [(a.vc_id, a.prep) for a in active_slots],
                    force_flush=force_flush,
                    allow_pause=use_accum and (not force_flush),
                )
            else:
                h_acts, unpause_map = [np.zeros((0,), dtype=np.int32) for _ in active_slots], {}

            opp_acts: list[np.ndarray | None] = [None] * len(active_slots)
            for o_d, s_map in opp_pend:
                o_np = _d2h_opp_out(o_d, sum(cnt for _, _, cnt in s_map))
                if o_np is not None:
                    for s_i, off, cnt in s_map:
                        opp_acts[s_i] = np.ascontiguousarray(o_np[off : off + cnt], dtype=np.int32)

            p2_acts: list[np.ndarray | None] = [None] * len(active_slots)
            p2_by_k: dict[tuple[str, str, bool], list[tuple[int, dict[str, Any]]]] = {}
            for s_i, slot in enumerate(active_slots):
                jr = job_rts[slot.job_id]
                if jr.opp_type == "mortal0308" and opp_acts[s_i] is not None:
                    assert jr.pool is not None
                    p2_d = jr.pool.check_mortal_pass2(slot.local_c, opp_acts[s_i], p2_buckets)
                    if int(p2_d.get("n_pass2", 0)) > 0:
                        p2_by_k.setdefault(jr.opp_key, []).append((s_i, p2_d))
            for okey, p2_items in p2_by_k.items():
                adp = adapters[okey]
                for m_p2, s_map in _merge_mortal_p2_many(p2_items, p2_buckets):
                    p2_all = np.asarray(adp.launch_mortal_p2(m_p2, models.is_cpu), dtype=np.int32)
                    for s_i, off, cnt in s_map:
                        p2_acts[s_i] = np.ascontiguousarray(p2_all[off : off + cnt], dtype=np.int32)

            for u_vc, (u_lanes, u_acts) in unpause_map.items():
                if u_lanes.size > 0:
                    router.unpause_lanes_with_actions(u_vc, u_lanes, u_acts)

            next_active: list[_ActiveCohort] = []
            check_retire: list[int] = []
            for s_i, slot in enumerate(active_slots):
                jr = job_rts[slot.job_id]
                assert jr.pool is not None
                h_act = (
                    np.ascontiguousarray(h_acts[s_i], dtype=np.int32)
                    if int(slot.prep.get("n_hero", 0)) > 0
                    else None
                )
                nxt = _step_job_cohort(
                    jr.pool,
                    jr,
                    slot.local_c,
                    h_act,
                    opp_acts[s_i],
                    p2_acts[s_i],
                    hero_buckets,
                    allow_pause=use_accum,
                )
                if bool(nxt.get("cohort_done", False)):
                    jr.done_cohorts += 1
                    check_retire.append(jr.job_id)
                else:
                    slot.prep, slot.n_alive = nxt, int(nxt.get("n_alive", jr.spec.cohort_batch))
                    next_active.append(slot)
            active_slots = next_active
            for jid in dict.fromkeys(check_retire):
                _retire_if_ready(jid)
            ticks += 1

        if any(not jr.retired for jr in job_rts):
            raise RuntimeError(
                f"Unfinished jobs after {ticks}/{eff_max_ticks}: {[jr.spec.name for jr in job_rts if not jr.retired]}"
            )
    finally:
        engine.close()
        if gc_on and (not models.is_cpu):
            gc.enable()
            gc.collect()
    return [summaries[jid] for jid in range(len(job_rts))]
