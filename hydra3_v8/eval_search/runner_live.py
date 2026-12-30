"""Live orchestration for the Design-C 2-stage TPU search evaluator."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from hydra3_v8.eval_search.adapter import NativeBeliefSearchAdapter
from hydra3_v8.eval_search.aivat_report import attach_search_telemetry
from hydra3_v8.eval_search.args import SearchEvalConfig
from hydra3_v8.eval_search.coordinator import DesignCSearchCoordinator
from hydra3_v8.eval_search.planning import _resolve_s2_buckets
from hydra3_v8.eval_search.runner_0ply import _run_0ply_mode
from hydra3_v8.eval_search.runner_adapter_boot import _build_adapter_with_boot
from hydra3_v8.eval_search.runner_adapter_flat import _build_flat_actor_jits
from hydra3_v8.eval_search.runner_bnet_infonce import _setup_bnet_infonce
from hydra3_v8.eval_search.runner_jits import _build_search_jits
from hydra3_v8.eval_search.runner_models import _setup_search_models
from hydra3_v8.eval_search.runner_setup import _setup_eval_runtime
from hydra3_v8.eval_search.runner_warmup_stage1 import _warmup_stage1_jits
from hydra3_v8.eval_search.runner_warmup_stage2 import _warmup_stage2_jits


def evaluate_search_tpu(
    cfg: SearchEvalConfig,
    *,
    eval_pool: Any | None = None,
    search_pool: Any | None = None,
) -> dict[str, Any]:
    """Run canonical TPU search evaluation and emit ClearML-compatible JSON with P1-25 fields."""
    cfg.validate()
    import time

    import jax
    from hydra3_tpu.ext.eval_ext_tpu import (
        atomic_write_json,
        create_ext_eval_pool,
        evaluate_ext_tpu,
    )

    from hydra3_v8.eval_search.compat import resolve_patchable

    (
        cfg,
        wire_v,
        opp_wire_v,
        is_v73,
        max_ev,
        hero_meta,
        hero_ckpt_cfg,
        hero_cfg,
        cand_is_tiny,
        ext_cfg,
        dev,
        sh,
        is_cpu,
        _eff_backend,
        rkops,
        rkops_by_dir,
        _resolve_ckpt_cfg,
        _apply_rec_loops,
        _get_rkops,
    ) = _setup_eval_runtime(cfg)

    if cfg.search_mode == "0ply":
        return _run_0ply_mode(
            cfg,
            wire_v=wire_v,
            is_v73=is_v73,
            max_ev=max_ev,
            hero_meta=hero_meta,
            hero_ckpt_cfg=hero_ckpt_cfg,
            hero_cfg=hero_cfg,
            rkops=rkops,
            sh=sh,
            dev=dev,
            ext_cfg=ext_cfg,
            eval_pool=eval_pool,
            is_cpu=is_cpu,
        )

    (
        skip_s1_eval,
        need_privq_boot,
        _need_privq_model,
        privq_cfg,
        privq_rkops,
        hero_p_raw,
        tap_stage_km1,
        use_loop_kl_exit,
        _hero_packer,
        _hero_sw,
        hero_fwd_p,
        _hero_inf,
        s2_actor_cfg,
        _s2_actor_packer,
        s2_actor_inf,
        privq_inf,
        privq_boot,
        vpub_boot,
        vpub_cfg,
        vpub_rkops,
        u4_np,
        u4_d,
        eq_ckpt_str,
        eq_forward_wrapper,
        eq_inf,
        eq_fwd_jit,
        style_infs,
    ) = _setup_search_models(
        cfg,
        wire_v=wire_v,
        opp_wire_v=opp_wire_v,
        hero_meta=hero_meta,
        hero_ckpt_cfg=hero_ckpt_cfg,
        hero_cfg=hero_cfg,
        cand_is_tiny=cand_is_tiny,
        sh=sh,
        rkops=rkops,
        rkops_by_dir=rkops_by_dir,
        resolve_ckpt_cfg=_resolve_ckpt_cfg,
        apply_rec_loops=_apply_rec_loops,
        get_rkops=_get_rkops,
    )

    (
        use_bnet,
        bnet_params,
        bnet_sample_jit,
        use_infonce,
        infonce_params,
        infonce_score_jit,
        ic_use_physics,
        ic_meta_loaded,
    ) = _setup_bnet_infonce(cfg, wire_v=wire_v, hero_cfg=hero_cfg, sh=sh, search_pool=search_pool)

    eff_b2_bias = cfg.resolved_b2_logit_bias(hero_meta=hero_meta, ic_meta=ic_meta_loaded)
    if cfg.b2_logit_bias is None:
        cfg = replace(cfg, b2_logit_bias=eff_b2_bias)

    (
        hero_fwd_jit,
        s2_actor_jit,
        s2_boot_jit,
        s2_vpub_jit,
        actor_fwd_wrapper,
        stage1_fn,
        k1_w_cfg,
        k2_w_cfg,
        k1_s1_cfg,
    ) = _build_search_jits(
        cfg,
        wire_v=wire_v,
        is_v73=is_v73,
        skip_s1_eval=skip_s1_eval,
        hero_cfg=hero_cfg,
        hero_fwd_p=hero_fwd_p,
        s2_actor_cfg=s2_actor_cfg,
        privq_cfg=privq_cfg,
        privq_rkops=privq_rkops,
        vpub_cfg=vpub_cfg,
        vpub_rkops=vpub_rkops,
        rkops=rkops,
        u4_d=u4_d,
        tap_stage_km1=tap_stage_km1,
        use_loop_kl_exit=use_loop_kl_exit,
        use_bnet=use_bnet,
        use_infonce=use_infonce,
        sh=sh,
    )

    pool_obj = eval_pool if eval_pool is not None else create_ext_eval_pool(ext_cfg, is_cpu=is_cpu)
    min_s2_lanes = max(16, k2_w_cfg * int(cfg.shortlist_m))
    s2_cap = max(int(cfg.wave_size), min_s2_lanes) if (not is_cpu) else min_s2_lanes
    s2_buckets = _resolve_s2_buckets(s2_cap)
    adapter_cls = resolve_patchable("NativeBeliefSearchAdapter", NativeBeliefSearchAdapter)
    adapter: Any = search_pool
    s2_actor_flat_words: dict[int, int] = {}
    s2_boot_flat_words: dict[int, int] = {}
    if adapter is None:
        (
            _pool_obj_unused,
            sp_cpp,
            vgrp_mlp,
            s2_actor_flat_words,
            s2_boot_flat_words,
            s2_actor_flat_jits,
            s2_boot_flat_jits,
            s2_vpub_flat_jits,
            s2_pub_split_specs,
            s2_boot_split_specs,
            fbs_fn,
            mext,
        ) = _build_flat_actor_jits(
            cfg,
            is_v73=is_v73,
            wire_v=wire_v,
            hero_cfg=hero_cfg,
            s2_cap=s2_cap,
            s2_buckets=s2_buckets,
            max_ev=max_ev,
            s2_actor_cfg=s2_actor_cfg,
            s2_actor_inf=s2_actor_inf,
            privq_cfg=privq_cfg,
            privq_rkops=privq_rkops,
            vpub_cfg=vpub_cfg,
            vpub_rkops=vpub_rkops,
            rkops=rkops,
            u4_d=u4_d,
            pool_obj=pool_obj,
        )
        adapter, vgrp_mlp = _build_adapter_with_boot(
            cfg,
            is_v73=is_v73,
            wire_v=wire_v,
            max_ev=max_ev,
            hero_cfg=hero_cfg,
            sh=sh,
            is_cpu=is_cpu,
            need_privq_boot=need_privq_boot,
            s2_cap=s2_cap,
            s2_buckets=s2_buckets,
            s2_actor_inf=s2_actor_inf,
            style_infs=style_infs,
            vpub_boot=vpub_boot,
            privq_boot=privq_boot,
            u4_np=u4_np,
            pool_obj=pool_obj,
            sp_cpp=sp_cpp,
            vgrp_mlp=vgrp_mlp,
            s2_actor_flat_words=s2_actor_flat_words,
            s2_boot_flat_words=s2_boot_flat_words,
            s2_actor_flat_jits=s2_actor_flat_jits,
            s2_boot_flat_jits=s2_boot_flat_jits,
            s2_vpub_flat_jits=s2_vpub_flat_jits,
            s2_pub_split_specs=s2_pub_split_specs,
            s2_boot_split_specs=s2_boot_split_specs,
            s2_actor_cfg=s2_actor_cfg,
            s2_boot_jit=s2_boot_jit,
            s2_vpub_jit=s2_vpub_jit,
            bnet_sample_jit=bnet_sample_jit,
            bnet_params=bnet_params,
            infonce_score_jit=infonce_score_jit,
            infonce_params=infonce_params,
            use_infonce=use_infonce,
            ic_use_physics=ic_use_physics,
            s2_actor_jit=s2_actor_jit,
            mext=mext,
            fbs_fn=fbs_fn,
            privq_cfg=privq_cfg,
            privq_rkops=privq_rkops,
            vpub_cfg=vpub_cfg,
            vpub_rkops=vpub_rkops,
            rkops=rkops,
            u4_d=u4_d,
        )
    else:
        vgrp_mlp = getattr(adapter, "vgrp_oracle", None)

    if not is_cpu:
        (
            s1_in_main,
            q_wu_main,
            s1_dev_main,
            has_eq_wu,
            do_s2_wu,
            _oo_tau_wu,
            _dedup_gate_wu,
            guard_wu_kw,
            sparta_wu_kw,
            g_wave_wu,
            s1_g_buckets,
            s2_cap_wu,
            stage2_post_jit,
        ) = _warmup_stage1_jits(
            cfg,
            sh=sh,
            max_ev=max_ev,
            is_v73=is_v73,
            k1_w_cfg=k1_w_cfg,
            k1_s1_cfg=k1_s1_cfg,
            ext_cfg=ext_cfg,
            hero_fwd_p=hero_fwd_p,
            hero_cfg=hero_cfg,
            hero_fwd_jit=hero_fwd_jit,
            use_bnet=use_bnet,
            bnet_sample_jit=bnet_sample_jit,
            bnet_params=bnet_params,
            use_infonce=use_infonce,
            infonce_score_jit=infonce_score_jit,
            infonce_params=infonce_params,
            ic_use_physics=ic_use_physics,
            eq_fwd_jit=eq_fwd_jit,
            eq_inf=eq_inf,
            eq_ckpt_str=eq_ckpt_str,
            skip_s1_eval=skip_s1_eval,
            stage1_fn=stage1_fn,
            privq_inf=privq_inf,
            adapter=adapter,
            s2_cap=s2_cap,
            adapter_cls=adapter_cls,
        )
        _warmup_stage2_jits(
            cfg,
            sh=sh,
            max_ev=max_ev,
            is_v73=is_v73,
            k1_w_cfg=k1_w_cfg,
            k2_w_cfg=k2_w_cfg,
            skip_s1_eval=skip_s1_eval,
            adapter=adapter,
            adapter_cls=adapter_cls,
            s2_cap_wu=s2_cap_wu,
            s2_actor_inf=s2_actor_inf,
            privq_inf=privq_inf,
            privq_boot=privq_boot,
            vpub_boot=vpub_boot,
            s2_actor_flat_words=s2_actor_flat_words,
            s2_boot_flat_words=s2_boot_flat_words,
            s2_actor_jit=s2_actor_jit,
            s2_boot_jit=s2_boot_jit,
            s2_vpub_jit=s2_vpub_jit,
            stage2_post_jit=stage2_post_jit,
            s1_in_main=s1_in_main,
            q_wu_main=q_wu_main,
            s1_dev_main=s1_dev_main,
            has_eq_wu=has_eq_wu,
            do_s2_wu=do_s2_wu,
            g_wave_wu=g_wave_wu,
            s1_g_buckets=s1_g_buckets,
            guard_wu_kw=guard_wu_kw,
            sparta_wu_kw=sparta_wu_kw,
        )

    coord = DesignCSearchCoordinator(
        cfg,
        actor_forward_fn=actor_fwd_wrapper,
        eq_forward_fn=eq_forward_wrapper,
        stage1_privq_fn=stage1_fn,
        privq_params=privq_inf,
        search_pool=adapter,
        vgrp_oracle=vgrp_mlp,
        sharding=sh,
    )
    replay_on = bool(str(cfg.dump_replays_out).strip()) and int(cfg.dump_replays_games) > 0
    coord.record_debug_meta = replay_on

    xprof_dir = str(cfg.profile_xprof_dir or "").strip()
    xprof_state = {"tick": 0, "active": False, "t0": time.monotonic()}

    def _hero_selector(cohort_idx: int, prep: dict[str, Any]) -> np.ndarray:
        xprof_state["tick"] += 1
        tick = xprof_state["tick"]
        if xprof_dir and tick == 14 and not xprof_state["active"]:
            jax.profiler.start_trace(xprof_dir)
            xprof_state["active"] = True
        n_hero = int(prep.get("n_hero", 0))
        if isinstance(adapter, adapter_cls):
            adapter.active_cohort = int(cohort_idx)
        lc_hero = np.array(prep["hero_legal_counts"], dtype=np.int32, copy=True)
        if n_hero < lc_hero.shape[0]:
            lc_hero[n_hero:] = 0
        chosen = coord.select_actions(
            np.asarray(prep["hero_tok_pad128_u16"]),
            np.asarray(prep["hero_events_u32"]),
            np.asarray(prep["hero_event_lens"], dtype=np.int32),
            np.asarray(prep["hero_desc_bk"]),
            lc_hero,
            game_indices=np.arange(int(lc_hero.shape[0]), dtype=np.int32),
            tok_ext_u16=(
                np.asarray(prep["hero_tok_ext_u16"]) if "hero_tok_ext_u16" in prep else None
            ),
            cand_feat_u16=(
                np.asarray(prep["hero_cand_feat_u16"]) if "hero_cand_feat_u16" in prep else None
            ),
        )
        if xprof_state["active"] and tick == 21:
            jax.profiler.stop_trace()
            xprof_state["active"] = False
        if tick == 1 or (tick % 50) == 0:
            t_el = max(time.monotonic() - float(xprof_state["t0"]), 1.0e-3)
            tel = coord.telemetry
            dec_n = max(int(tel.decision_turns), 1)
            hard_n = int(tel.hard_turns)
            s2_n = int(tel.stage2_turns)
            ov_n = int(tel.search_overrides)
            print(
                f"[eval-search-tpu] progress tick={tick} elapsed={t_el:.1f}s "
                f"dec={dec_n} hard={100.0 * hard_n / dec_n:.1f}% "
                f"s2={s2_n} ({100.0 * s2_n / dec_n:.1f}%) "
                f"ov={ov_n} ({100.0 * ov_n / max(hard_n, 1):.2f}% of hard) "
                f"ms/tick={1000.0 * t_el / tick:.1f}",
                flush=True,
            )
        return np.asarray(chosen[:n_hero], dtype=np.int32)

    try:
        raw_eval = evaluate_ext_tpu(
            ext_cfg,
            pool=pool_obj,
            device=dev,
            hero_params_override=hero_p_raw,
            hero_cfg_override=hero_ckpt_cfg,
            hero_action_selector=_hero_selector,
            replay_search_meta_fn=coord.pop_last_batch_debug if replay_on else None,
        )
    finally:
        coord.close()
        if xprof_state["active"]:
            jax.profiler.stop_trace()
            xprof_state["active"] = False

    summary = attach_search_telemetry(
        raw_eval,
        cfg,
        coord.telemetry,
        infonce_use_physics=ic_use_physics,
        cand_rec_loops=int(hero_cfg.rec_loops),
        s2_rollout_rec_loops=int(s2_actor_cfg.rec_loops),
    )
    if cfg.json_out:
        atomic_write_json(cfg.json_out, summary)
    return summary
