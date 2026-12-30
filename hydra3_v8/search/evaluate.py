"""Top-level TPU evaluation entrypoint for the v8 search engine."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from hydra3_v8._runtime import (
    build_ext_eval_config,
    build_v8_summary_dict,
    create_belief_search_pool,
    ensure_tpu_import_path,
    load_ckpt_cfg,
    load_tpu_search_models,
    make_root_actor_wrapper,
    make_sb_actor_wrapper,
    print_tick_progress,
    resolve_b2_logit_bias,
    resolve_rollout_wave_cap,
    resolve_vgrp_ckpt_path,
    warmup_loaded_tpu_models,
)
from hydra3_v8.joint_dfa_proposal import resolve_proposal_mode, resolve_resampler
from hydra3_v8.search.common import (
    _XPROF_START_TICK,
    _XPROF_STOP_TICK,
    V8SearchConfig,
    _resolve_progress_log_every,
)
from hydra3_v8.search.engine import V8SearchEngine


def evaluate_search_v8_tpu(
    cfg: V8SearchConfig,
    *,
    eval_pool: Any | None = None,
    search_pool: Any | None = None,
) -> dict[str, Any]:
    """Run canonical TPU v8 God-Equation search evaluation and emit ClearML-ready JSON."""
    cfg.validate()
    vgrp_path = resolve_vgrp_ckpt_path(cfg.vgrp_ckpt)
    ensure_tpu_import_path()
    from hydra3_tpu.runtime_env import configure_tpu_runtime_env

    configure_tpu_runtime_env()

    import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
    import jax
    from hydra3_tpu.config import payoff_vector
    from hydra3_tpu.ext.eval_ext_tpu import (
        atomic_write_json,
        create_ext_eval_pool,
        evaluate_ext_tpu,
    )

    wire_v = int(cfg.wire_version)
    portfolio_paths = cfg.portfolio_paths()
    packed_tok = bool(cfg.packed_tok_pub)
    req_slots = 9 if (len(portfolio_paths) == 3 and bool(cfg.fuse_portfolio_waves)) else 6
    sp_cpp: Any | None = search_pool
    if packed_tok and sp_cpp is None:
        is_cpu_early = jax.devices()[0].platform == "cpu"
        wave_cap_early = resolve_rollout_wave_cap(
            cfg.k_worlds, cfg.shortlist_m, is_cpu=is_cpu_early
        )
        sp_cpp = create_belief_search_pool(
            mext,
            cfg.tables_dir,
            batch_size=wave_cap_early,
            num_threads=cfg.num_threads,
            wire_version=wire_v,
            num_slots=req_slots,
            packed_tok_pub=True,
        )
    models = load_tpu_search_models(
        mext=mext,
        cand_ckpt=cfg.cand_ckpt,
        portfolio_paths=portfolio_paths,
        wire_v=wire_v,
        k_worlds=cfg.k_worlds,
        shortlist_m=cfg.shortlist_m,
        oracle_belief=cfg.oracle_belief,
        infonce_ckpt=cfg.infonce_ckpt,
        packed_tok_pub=packed_tok,
        sp=sp_cpp,
    )
    hero_wv = getattr(models.hero_cfg, "wire_version", None)
    if hero_wv is not None and int(hero_wv) != wire_v:
        raise ValueError(
            f"Hero checkpoint {cfg.cand_ckpt!r} has wire_version={int(hero_wv)}, "
            f"but --wire-version={wire_v} was passed; pass --wire-version {int(hero_wv)}."
        )
    b2_bias = resolve_b2_logit_bias(hero_meta=models.hero_meta, infonce_meta=models.infonce_meta)

    if sp_cpp is None:
        sp_cpp = create_belief_search_pool(
            mext,
            cfg.tables_dir,
            batch_size=models.wave_cap,
            num_threads=cfg.num_threads,
            wire_version=wire_v,
            num_slots=req_slots,
            packed_tok_pub=packed_tok,
        )
    sp_cpp.load_vgrp(str(vgrp_path))
    prop_mode = resolve_proposal_mode(cfg.proposal_mode, cfg.constructive_tenpai)
    resamp_mode = resolve_resampler(cfg.resampler, cfg.cube_compress)
    dep_g_s = ",".join(f"{x:g}" for x in cfg.dep_phys_gamma) if cfg.dep_phys_gamma else "off"
    print(
        f"[search-v8] V_GRP={vgrp_path} portfolio={len(portfolio_paths)} k={cfg.k_worlds} "
        f"M={cfg.shortlist_m} tau={cfg.tau} sh={cfg.seq_halving} ak={cfg.adaptive_k} "
        f"cert={cfg.agari_certified} sqmc0={cfg.sqmc_stage0} prop={prop_mode} "
        f"resamp={resamp_mode} res_cv={cfg.use_residual_cv} jdfa={cfg.joint_dfa_mode} "
        f"sb_eta={cfg.safebayes_eta} t_thr={cfg.threat_margin_thr} "
        f"hg_th={cfg.hard_gate_threat_only} hg_b2={cfg.hard_gate_b2_danger_thr} "
        f"hg_no_rc={cfg.hard_gate_exclude_calm_hero_rc} "
        f"safe_sl={cfg.inject_safe_shortlist} strat_def={cfg.stratify_defensive} "
        f"red5_dom={cfg.collapse_red5_dominated} kl_fl={cfg.prior_kl_floor} "
        f"o4_klg={cfg.oorasu_4th_kl_guard} b2_bias={b2_bias:.4f} "
        f"bep=(tau={cfg.bernoulli_ep_tau},eta={cfg.bernoulli_ep_eta},"
        f"ten={cfg.bernoulli_ep_include_tenpai}) dep_g={dep_g_s} "
        f"mp_pikl=(tau={cfg.mp_pikl_tau},leak={cfg.mp_pikl_leak_weight},"
        f"det={cfg.mp_pikl_deterministic}) "
        f"mg_tau_m={cfg.margin_gate_tau_m} ggse={cfg.ggse_eps} "
        f"accum=({cfg.hard_root_accum_min},{cfg.hard_root_accum_max_ticks}) "
        f"ptok={cfg.packed_tok_pub}",
        flush=True,
    )

    opp_v72 = load_ckpt_cfg(cfg.opp_ckpt, None) if cfg.ext_opp_type() == "v72" else None
    ext_cfg = build_ext_eval_config(cfg, models.hero_cfg.preset, opp_v72, models.is_cpu)
    pool_obj = (
        eval_pool if eval_pool is not None else create_ext_eval_pool(ext_cfg, is_cpu=models.is_cpu)
    )
    warmup_loaded_tpu_models(models, ext_cfg, cfg)

    u_mode: Any = getattr(cfg, "utility_mode", "arena") or "arena"
    engine = V8SearchEngine(
        cfg=cfg,
        mext=mext,
        eval_pool=pool_obj,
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
        hero_buckets=ext_cfg.resolve_buckets(cfg.cohort_batch),
        sb_actor_fn=make_sb_actor_wrapper(models),
        infonce_indexed_fn=models.infonce_indexed_jit,
        infonce_meta=models.infonce_meta,
        portfolio_bound_jits=models.portfolio_bound_jits,
        fused_portfolio_jits=models.fused_portfolio_jits,
        fuse_portfolio_waves=bool(cfg.fuse_portfolio_waves),
        packed_tok_pub=packed_tok,
    )

    xprof_dir = cfg.profile_xprof_dir.strip()
    log_every = _resolve_progress_log_every(cfg.cohort_batch, int(getattr(cfg, "log_every", 50)))
    state = {"tick": 0, "xprof": False, "t0": time.monotonic()}

    class _HeroSelectorAdapter:
        def _begin_tick(self) -> int:
            state["tick"] = int(state["tick"]) + 1
            tick = int(state["tick"])
            if xprof_dir and tick == _XPROF_START_TICK and not state["xprof"]:
                Path(xprof_dir).mkdir(parents=True, exist_ok=True)
                jax.profiler.start_trace(xprof_dir)
                state["xprof"] = True
            return tick

        def _end_tick(self, tick: int) -> None:
            if state["xprof"] and tick == _XPROF_STOP_TICK:
                jax.profiler.stop_trace()
                state["xprof"] = False
            if tick == 1 or (tick % log_every) == 0:
                el = max(time.monotonic() - float(state["t0"]), 1.0e-3)
                print_tick_progress(tick, el, engine.telemetry.to_dict())

        def __call__(self, cohort_idx: int, prep: dict[str, Any]) -> np.ndarray:
            tick = self._begin_tick()
            chosen = engine.select_cohort_actions(cohort_idx, prep)
            self._end_tick(tick)
            return chosen

        @property
        def hard_root_accum_enabled(self) -> bool:
            return engine.hard_root_accum_enabled

        def select_merged_cohort_actions(
            self, cohort_preps: Sequence[tuple[int, dict[str, Any]]]
        ) -> list[np.ndarray]:
            tick = self._begin_tick()
            chosen_list = engine.select_merged_cohort_actions(cohort_preps)
            self._end_tick(tick)
            return chosen_list

        def step_or_accumulate_merged(
            self,
            cohort_preps: Sequence[tuple[int, dict[str, Any]]],
            *,
            force_flush: bool = False,
            allow_pause: bool = True,
        ) -> tuple[list[np.ndarray], dict[int, tuple[np.ndarray, np.ndarray]]]:
            tick = self._begin_tick()
            chosen_list, unpause_map = engine.step_or_accumulate_merged(
                cohort_preps, force_flush=force_flush, allow_pause=allow_pause
            )
            self._end_tick(tick)
            return chosen_list, unpause_map

        def flush_pending_hard_actions(self) -> dict[int, tuple[np.ndarray, np.ndarray]]:
            return engine.flush_pending_hard_actions()

    _hero_selector = _HeroSelectorAdapter()

    try:
        raw_eval = evaluate_ext_tpu(
            ext_cfg,
            pool=pool_obj,
            device=models.dev,
            hero_params_override=models.hero_raw,
            hero_cfg_override=models.hero_cfg,
            hero_action_selector=_hero_selector,
        )
    finally:
        engine.close()
        if state["xprof"]:
            jax.profiler.stop_trace()
            state["xprof"] = False

    summary = build_v8_summary_dict(
        raw_eval,
        engine.telemetry.to_dict(),
        cfg,
        vgrp_path=vgrp_path,
        portfolio_paths=portfolio_paths,
        infonce_use_physics=models.infonce_use_physics,
        b2_bias=b2_bias,
    )
    summary["search_mp_pikl_tau"] = float(cfg.mp_pikl_tau)
    summary["search_mp_pikl_leak_weight"] = float(cfg.mp_pikl_leak_weight)
    summary["search_mp_pikl_deterministic"] = bool(cfg.mp_pikl_deterministic)
    summary["search_margin_gate_tau_m"] = float(cfg.margin_gate_tau_m)
    summary["search_ggse_eps"] = float(cfg.ggse_eps)
    summary["search_hard_root_accum_min"] = int(cfg.hard_root_accum_min)
    summary["search_hard_root_accum_max_ticks"] = int(cfg.hard_root_accum_max_ticks)
    if cfg.json_out:
        atomic_write_json(cfg.json_out, summary)
    return summary
