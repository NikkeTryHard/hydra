"""Model, PrivQ, V_pub, equilibrium, and style checkpoint setup for search eval."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np


def _setup_search_models(
    cfg: Any,
    *,
    wire_v: int,
    opp_wire_v: int,
    hero_meta: dict[str, str],
    hero_ckpt_cfg: Any,
    hero_cfg: Any,
    cand_is_tiny: bool,
    sh: Any,
    rkops: dict[str, Any],
    rkops_by_dir: dict[bool, dict[str, Any]],
    resolve_ckpt_cfg: Any,
    apply_rec_loops: Any,
    get_rkops: Any,
) -> tuple[Any, ...]:
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import V72ModelConfig, payoff_vector
    from hydra3_tpu.eval_tpu import eval_infer_params_to_dict, pack_eval_infer_params
    from hydra3_tpu.model import forward_model
    from hydra3_tpu.safetensors_io import load_safetensors_metadata, load_safetensors_params
    from hydra3_tpu.trainer import pack_boot_val_infer_params
    from jax import lax

    from hydra3_v8.eval_search.planning import _make_rollout_packer

    _resolve_ckpt_cfg = resolve_ckpt_cfg
    _apply_rec_loops = apply_rec_loops
    _get_rkops = get_rkops

    skip_s1_eval = bool(cfg.skip_stage1_privq) and (cfg.search_mode == "design_c_2stage")
    need_privq_boot = cfg.open_leaf_mode in ("privq", "privq_boot")
    need_privq_model = (not skip_s1_eval) or need_privq_boot
    if need_privq_model:
        privq_req_arch = (
            "tiny"
            if (cand_is_tiny and str(cfg.privq_arch).strip().lower() in ("", "auto"))
            else cfg.resolved_privq_arch()
        )
        privq_cfg = _resolve_ckpt_cfg(
            cfg.privq_ckpt, privq_req_arch, is_priv_qcritic=True, req_wire_v=wire_v
        )
    else:
        privq_cfg = replace(hero_cfg, is_priv_qcritic=True, enable_cand_direct=False)
    privq_rkops = _get_rkops(privq_cfg.directed_graph_bias)
    # P0-08: keep full hero_p_raw (including belief.* params!) for Actor B1/B2 & B-Net encoding.
    hero_p_raw = jax.device_put(
        load_safetensors_params(cfg.cand_ckpt, hero_ckpt_cfg, strict=True), sh
    )
    _lb_fn_hero = getattr(hero_cfg, "loop_boundary_stage", None)
    _has_lb0_hero = callable(_lb_fn_hero) and (_lb_fn_hero(0) is not None)
    if bool(cfg.tactical_only) and float(cfg.loop_kl_exit_thr) > 0.0:
        print(
            "[eval-search-tpu] WARNING: --loop-kl-exit-thr is disabled under --tactical-only "
            "(tactical roots are not gated by non-tactical close_margin; skipping d_kl_root).",
            flush=True,
        )
    tap_stage_km1: int | None = (
        _lb_fn_hero(hero_cfg.rec_loops - 2)
        if (
            (not bool(cfg.tactical_only))
            and float(cfg.loop_kl_exit_thr) > 0.0
            and _has_lb0_hero
            and hero_cfg.rec_loops >= 2
        )
        else None
    )
    use_loop_kl_exit = tap_stage_km1 is not None
    hero_packer = _make_rollout_packer(hero_cfg, rkops)
    hero_sw = jax.device_put(hero_packer(hero_p_raw), sh) if hero_packer is not None else None
    hero_fwd_p = (
        {**hero_p_raw, "_stacked_rollout_w": hero_sw}
        if (hero_sw is not None and use_loop_kl_exit)
        else (
            {
                **{
                    k: v
                    for k, v in hero_p_raw.items()
                    if k.startswith(("stem.", "event_gru.", "scorer.", "readout.", "belief."))
                },
                "_stacked_rollout_w": hero_sw,
            }
            if hero_sw is not None
            else hero_p_raw
        )
    )
    hero_inf = jax.jit(lambda p, sw: pack_eval_infer_params(p, hero_cfg, sw))(hero_p_raw, hero_sw)

    # Hook 2: optional distinct Stage-2 rollout loop count (--s2-rollout-rec-loops) while
    # keeping _hero_fwd_jit and _s2_vpub_jit at full hero_cfg.rec_loops.
    eff_s2_loops = (
        int(cfg.s2_rollout_rec_loops)
        if int(cfg.s2_rollout_rec_loops) > 0
        else int(hero_cfg.rec_loops)
    )
    s2_actor_cfg = (
        _apply_rec_loops(hero_ckpt_cfg, eff_s2_loops)
        if hero_ckpt_cfg.rec_core_len > 0
        else hero_cfg
    )
    if s2_actor_cfg != hero_cfg:
        s2_actor_packer = _make_rollout_packer(s2_actor_cfg, rkops)
        s2_actor_sw = (
            jax.device_put(s2_actor_packer(hero_p_raw), sh) if s2_actor_packer is not None else None
        )
        s2_actor_inf = jax.jit(lambda p, sw: pack_eval_infer_params(p, s2_actor_cfg, sw))(
            hero_p_raw, s2_actor_sw
        )
    else:
        s2_actor_packer = hero_packer
        s2_actor_inf = hero_inf

    privq_inf: Any = None
    privq_boot: Any = None
    if need_privq_model:
        privq_p_raw = jax.device_put(
            load_safetensors_params(cfg.privq_ckpt, privq_cfg, strict=True), sh
        )
        privq_packer = _make_rollout_packer(privq_cfg, privq_rkops)
        privq_sw = (
            jax.device_put(privq_packer(privq_p_raw), sh) if privq_packer is not None else None
        )
        if not skip_s1_eval:
            privq_inf = jax.jit(lambda p, sw: pack_eval_infer_params(p, privq_cfg, sw))(
                privq_p_raw, privq_sw
            )
        if need_privq_boot:
            privq_boot = jax.jit(lambda p, sw: pack_boot_val_infer_params(p, privq_cfg, sw))(
                privq_p_raw, privq_sw
            )

    vpub_boot: Any = None
    vpub_cfg: V72ModelConfig = hero_cfg
    vpub_rkops: dict[str, Any] = rkops
    if cfg.open_leaf_mode == "vpub_actor":
        vpub_ckpt_str = str(cfg.vpub_ckpt or "").strip()
        if vpub_ckpt_str:
            vpub_meta = load_safetensors_metadata(vpub_ckpt_str)
            vpub_wire_v = int(vpub_meta.get("wire_version", 6))
            if vpub_wire_v != wire_v:
                raise ValueError(
                    f"vpub_ckpt wire_version mismatch: {vpub_ckpt_str} has "
                    f"wire_version={vpub_wire_v}, expected wire_version={wire_v}"
                )
            vpub_ckpt_cfg = _resolve_ckpt_cfg(
                vpub_ckpt_str,
                "tiny" if cand_is_tiny else "auto",
                is_priv_qcritic=False,
                req_wire_v=wire_v,
            )
            vpub_cfg = _apply_rec_loops(vpub_ckpt_cfg, cfg.cand_rec_loops)
            vpub_rkops = _get_rkops(vpub_cfg.directed_graph_bias)
            vpub_packer = _make_rollout_packer(vpub_cfg, vpub_rkops)
            vpub_p_raw = jax.device_put(
                load_safetensors_params(vpub_ckpt_str, vpub_ckpt_cfg, strict=True), sh
            )
            vpub_sw = (
                jax.device_put(vpub_packer(vpub_p_raw), sh) if vpub_packer is not None else None
            )
            print(
                f"[eval-search-tpu] loaded Path C4 V_pub (--vpub-ckpt): {vpub_ckpt_str} "
                f"(rec_loops={int(vpub_cfg.rec_loops)})",
                flush=True,
            )
        else:
            skip_vh_meta = str(hero_meta.get("skip_actor_value_head", "")).strip().lower()
            vh_trained_meta = str(hero_meta.get("actor_value_head_trained", "")).strip().lower()
            vpub_trained_meta = str(hero_meta.get("vpub_trained", "")).strip().lower()
            if skip_vh_meta in ("1", "true", "yes") or vh_trained_meta in ("0", "false", "no"):
                print(
                    "[eval-search-tpu] WARNING: --open-leaf-mode=vpub_actor without --vpub-ckpt, "
                    "and hero checkpoint metadata indicates an untrained Actor ValueHead "
                    "(skip_actor_value_head=true)! Pass --vpub-ckpt <actor_vpub.safetensors> "
                    "to avoid uncalibrated open-leaf bootstrap values.",
                    flush=True,
                )
            elif (
                vpub_trained_meta != "true"
                and skip_vh_meta not in ("0", "false", "no")
                and vh_trained_meta not in ("1", "true", "yes")
            ):
                print(
                    "[eval-search-tpu] WARNING: --open-leaf-mode=vpub_actor without --vpub-ckpt, "
                    "and hero checkpoint metadata has no vpub_trained=true flag (RL actors trained "
                    "with default --skip-actor-value-head have an untrained ValueHead).",
                    flush=True,
                )
            vpub_p_raw, vpub_sw = hero_p_raw, hero_sw
        vpub_boot = jax.jit(lambda p, sw: pack_boot_val_infer_params(p, vpub_cfg, sw))(
            vpub_p_raw, vpub_sw
        )

    u4_np = np.asarray(payoff_vector(cfg.utility_mode, cfg.uma_lambda), dtype=np.float32)
    u4_d = jax.device_put(u4_np, sh)

    # G0..G3 Equilibrium Magnet: load explicit --eq-ckpt when beta_mag > 0; skip eq_fwd_jit cleanly
    # when beta_mag == 0.0 or eq_ckpt == "self" (zero redundant self-EQ forwards!).
    eq_ckpt_str = str(cfg.eq_ckpt or "").strip()
    eq_forward_wrapper: Callable[..., Any] | None = None
    eq_inf: Any = None
    eq_fwd_jit: Any = None
    if float(cfg.beta_mag) > 0.0 and not eq_ckpt_str and not cfg.allow_self_eq:
        raise ValueError(
            "evaluate_search_tpu: beta_mag > 0 requires --eq-ckpt <path> (or --eq-ckpt self / "
            "--allow-self-eq / --beta-mag 0.0) to prevent silent G0..G3 eq_logits=None collapse."
        )
    if float(cfg.beta_mag) > 0.0 and eq_ckpt_str and eq_ckpt_str.lower() != "self":
        eq_req_arch = (
            "tiny"
            if (cand_is_tiny and str(cfg.eq_arch).strip().lower() in ("", "auto"))
            else cfg.resolved_eq_arch()
        )
        eq_cfg = _resolve_ckpt_cfg(
            eq_ckpt_str, eq_req_arch, is_priv_qcritic=False, req_wire_v=wire_v
        )
        eq_rkops = _get_rkops(eq_cfg.directed_graph_bias)
        eq_p_raw = jax.device_put(load_safetensors_params(eq_ckpt_str, eq_cfg, strict=True), sh)
        eq_packer = _make_rollout_packer(eq_cfg, eq_rkops)
        eq_sw = jax.device_put(eq_packer(eq_p_raw), sh) if eq_packer is not None else None
        eq_inf = jax.jit(lambda p, sw: pack_eval_infer_params(p, eq_cfg, sw))(eq_p_raw, eq_sw)
        print(
            f"[eval-search-tpu] loaded equilibrium anchor (--eq-ckpt): {eq_ckpt_str}",
            flush=True,
        )

        @jax.jit
        def _eq_fwd_jit(
            e_inf: Any,
            tok_u16: jax.Array,
            ev: jax.Array,
            el: jax.Array,
            db: jax.Array,
            lc: jax.Array,
            tok_ext_u16: jax.Array | None = None,
            cand_feat_u16: jax.Array | None = None,
        ) -> jax.Array:
            out = forward_model(
                eval_infer_params_to_dict(e_inf),
                eq_cfg,
                lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
                tokens_ext_bf16=(
                    lax.bitcast_convert_type(tok_ext_u16, jnp.bfloat16)
                    if tok_ext_u16 is not None
                    else None
                ),
                events_u32=ev,
                event_lens=el,
                desc_bk=db,
                cand_feat_bf16=(
                    lax.bitcast_convert_type(cand_feat_u16, jnp.bfloat16)
                    if cand_feat_u16 is not None
                    else None
                ),
                legal_counts=lc,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=eq_rkops,
            )
            assert out.action_logits is not None
            return out.action_logits.astype(jnp.float32)

        eq_fwd_jit = _eq_fwd_jit

        def _eq_wrapper(
            tok_d: jax.Array,
            ev_d: jax.Array,
            el_d: jax.Array,
            db_d: jax.Array,
            lc_d: jax.Array,
            tok_ext_d: jax.Array | None = None,
            cand_feat_d: jax.Array | None = None,
        ) -> jax.Array:
            if tok_ext_d is not None and cand_feat_d is not None:
                return _eq_fwd_jit(eq_inf, tok_d, ev_d, el_d, db_d, lc_d, tok_ext_d, cand_feat_d)
            return _eq_fwd_jit(eq_inf, tok_d, ev_d, el_d, db_d, lc_d)

        eq_forward_wrapper = _eq_wrapper

    # Pluribus Multi-Style Opponent Rollout Models (--rollout-style-ckpts CSV).
    style_infs: list[Any] = []
    style_ckpts = cfg.parsed_style_ckpts()
    if style_ckpts:
        style_req_arch = (
            "tiny"
            if (cand_is_tiny and str(cfg.rollout_style_arch).strip().lower() in ("", "auto"))
            else cfg.resolved_style_arch()
        )
        for s_path in style_ckpts:
            style_ckpt_cfg = _resolve_ckpt_cfg(
                s_path, style_req_arch, is_priv_qcritic=False, req_wire_v=wire_v
            )
            if style_ckpt_cfg != hero_ckpt_cfg:
                raise ValueError(
                    f"rollout_style ckpt {s_path!r} resolved config {style_ckpt_cfg!r} must match "
                    f"hero config {hero_ckpt_cfg!r} to reuse compiled Stage-2 actor JITs with zero shape churn."
                )
            sp_raw = jax.device_put(
                load_safetensors_params(s_path, style_ckpt_cfg, strict=True), sh
            )
            sp_sw = (
                jax.device_put(s2_actor_packer(sp_raw), sh) if s2_actor_packer is not None else None
            )
            style_infs.append(
                jax.jit(lambda p, sw, _sc=s2_actor_cfg: pack_eval_infer_params(p, _sc, sw))(
                    sp_raw, sp_sw
                )
            )
        print(
            f"[eval-search-tpu] loaded {len(style_infs)} Pluribus rollout style(s): {style_ckpts}",
            flush=True,
        )
    return (
        skip_s1_eval,
        need_privq_boot,
        need_privq_model,
        privq_cfg,
        privq_rkops,
        hero_p_raw,
        tap_stage_km1,
        use_loop_kl_exit,
        hero_packer,
        hero_sw,
        hero_fwd_p,
        hero_inf,
        s2_actor_cfg,
        s2_actor_packer,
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
    )
