"""Static-shape JIT warmup: hero, B-Net, InfoNCE, EQ, and Stage-1 passes."""

from __future__ import annotations

from typing import Any

import numpy as np


def _warmup_stage1_jits(
    cfg: Any,
    *,
    sh: Any,
    max_ev: int,
    is_v73: bool,
    k1_w_cfg: int,
    k1_s1_cfg: int,
    ext_cfg: Any,
    hero_fwd_p: Any,
    hero_cfg: Any,
    hero_fwd_jit: Any,
    use_bnet: bool,
    bnet_sample_jit: Any,
    bnet_params: Any,
    use_infonce: bool,
    infonce_score_jit: Any,
    infonce_params: Any,
    ic_use_physics: bool,
    eq_fwd_jit: Any,
    eq_inf: Any,
    eq_ckpt_str: str,
    skip_s1_eval: bool,
    stage1_fn: Any,
    privq_inf: Any,
    adapter: Any,
    s2_cap: int,
    adapter_cls: Any,
) -> tuple[Any, ...]:
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import CAND_FEAT_COLS_V73, TOK_EXT_COLS_V73

    from hydra3_v8.eval_search.compat import resolve_patchable
    from hydra3_v8.eval_search.constants import _EQ_BUCKETS, _INFONCE_G_BUCKETS
    from hydra3_v8.eval_search.jits import _get_search_jits

    get_jits = resolve_patchable("_get_search_jits", _get_search_jits)
    oracle_s1_k1_wu = bool(cfg.oracle_belief) and (not skip_s1_eval)
    g_wave_wu = (
        min(int(cfg.wave_size), 128) if oracle_s1_k1_wu else max(1, int(cfg.wave_size) // k1_w_cfg)
    )
    s1_g_buckets_l = [g_wave_wu]
    if g_wave_wu > 32 and (32 * k1_s1_cfg) % 128 == 0:
        s1_g_buckets_l.append(32)
    elif 16 < g_wave_wu <= 32 and (16 * k1_s1_cfg) % 128 == 0:
        s1_g_buckets_l.append(16)
    s1_g_buckets = tuple(s1_g_buckets_l)
    s2_cap_wu = adapter.s2_cap if isinstance(adapter, adapter_cls) else int(s2_cap)
    gather_enc_jit_wu, gather_enc_b2w_jit, stage1_post_jit, stage2_post_jit = get_jits()
    enc_wu_map: dict[int, tuple[Any, Any]] = {}
    for bi in ext_cfg.resolve_buckets(cfg.cohort_batch):
        w_raw_h: tuple[np.ndarray, ...] = (
            np.zeros((bi, 39, 128), dtype=np.uint16),
            np.zeros((bi, max_ev), dtype=np.uint32),
            np.zeros((bi,), dtype=np.int32),
            np.full((bi, 32, 16), -1, dtype=np.int8),
            np.ones((bi,), dtype=np.int32),
        )
        if is_v73:
            w_raw_h = w_raw_h + (
                np.zeros((bi, 39, TOK_EXT_COLS_V73), dtype=np.uint16),
                np.zeros((bi, 32, CAND_FEAT_COLS_V73), dtype=np.uint16),
            )
        w_args = jax.device_put(w_raw_h, sh)
        h_res = hero_fwd_jit(hero_fwd_p, *w_args)
        if use_bnet and "encoded" in h_res and "b2_wait_logits" in h_res:
            for g_b in s1_g_buckets:
                (wids_wu,) = jax.device_put((np.zeros((g_b,), dtype=np.int32),), sh)
                e_b, b2_b = gather_enc_b2w_jit(h_res["encoded"], h_res["b2_wait_logits"], wids_wu)
                jax.block_until_ready(e_b)
                enc_wu_map[g_b] = (e_b, b2_b)
        elif use_infonce and "encoded" in h_res:
            for g_ic in tuple(dict.fromkeys((*_INFONCE_G_BUCKETS, g_wave_wu))):
                (wids_wu,) = jax.device_put((np.zeros((g_ic,), dtype=np.int32),), sh)
                jax.block_until_ready(gather_enc_jit_wu(h_res["encoded"], wids_wu))
        else:
            jax.block_until_ready(h_res["action_logits"])
    if use_infonce and infonce_score_jit is not None and infonce_params is not None:
        k_prop_ic = int(cfg.k_prop)
        for g_ic in _INFONCE_G_BUCKETS:
            if ic_use_physics:
                e_ic_d, w_ic_d, p_ic_d = jax.device_put(
                    (
                        jnp.zeros((g_ic, 39, hero_cfg.width), dtype=jnp.bfloat16),
                        np.zeros((g_ic, k_prop_ic, 4, 37), dtype=np.uint8),
                        jnp.zeros((g_ic, k_prop_ic, 3, 4), dtype=jnp.uint32),
                    ),
                    sh,
                )
                jax.block_until_ready(infonce_score_jit(infonce_params, e_ic_d, w_ic_d, p_ic_d))
            else:
                e_ic_d, w_ic_d = jax.device_put(
                    (
                        jnp.zeros((g_ic, 39, hero_cfg.width), dtype=jnp.bfloat16),
                        np.zeros((g_ic, k_prop_ic, 4, 37), dtype=np.uint8),
                    ),
                    sh,
                )
                jax.block_until_ready(infonce_score_jit(infonce_params, e_ic_d, w_ic_d))
    if use_bnet and bnet_sample_jit is not None and bnet_params is not None:
        for g_b in s1_g_buckets:
            if g_b not in enc_wu_map:
                continue
            e_b, b2_b = enc_wu_map[g_b]
            rs_wu = np.tile(np.array([[13, 13, 13, 83]], dtype=np.int32), (g_b, 1))
            cs_wu = np.zeros((g_b, 37), dtype=np.int32)
            cs_wu[:, :30] = 4
            cs_wu[:, 30] = 2
            seed_wu, tok_bn_wu, rs_d_wu, cs_d_wu, rii_d_wu = jax.device_put(
                (
                    np.uint32(0),
                    np.zeros((g_b, 39, 128), dtype=np.uint16),
                    rs_wu,
                    cs_wu,
                    np.zeros((g_b,), dtype=np.int32),
                ),
                sh,
            )
            jax.block_until_ready(
                bnet_sample_jit(
                    bnet_params,
                    seed_wu,
                    e_b,
                    tok_bn_wu,
                    rs_d_wu,
                    cs_d_wu,
                    b2_b,
                    rii_d_wu,
                )
            )
    if float(cfg.beta_mag) > 0.0 and eq_fwd_jit is not None and eq_inf is not None:
        for b_eq in _EQ_BUCKETS:
            eq_raw_wu: tuple[np.ndarray, ...] = (
                np.zeros((b_eq, 39, 128), dtype=np.uint16),
                np.zeros((b_eq, max_ev), dtype=np.uint32),
                np.zeros((b_eq,), dtype=np.int32),
                np.full((b_eq, 32, 16), -1, dtype=np.int8),
                np.ones((b_eq,), dtype=np.int32),
            )
            if is_v73:
                eq_raw_wu = eq_raw_wu + (
                    np.zeros((b_eq, 39, TOK_EXT_COLS_V73), dtype=np.uint16),
                    np.zeros((b_eq, 32, CAND_FEAT_COLS_V73), dtype=np.uint16),
                )
            eq_in_b = jax.device_put(eq_raw_wu, sh)
            jax.block_until_ready(eq_fwd_jit(eq_inf, *eq_in_b))
    has_eq_wu = float(cfg.beta_mag) > 0.0 and (
        (eq_fwd_jit is not None and eq_inf is not None)
        or cfg.allow_self_eq
        or eq_ckpt_str.lower() == "self"
    )
    guard_wu_kw: dict[str, float] = {
        "guard_z_min": float(cfg.guard_z_min),
        "guard_min_pi": float(cfg.guard_min_pi),
        "guard_kan_min_pi": float(cfg.guard_kan_min_pi),
        "guard_kan_z_min": float(cfg.guard_kan_z_min),
        "guard_blueprint_veto_pi": float(cfg.guard_blueprint_veto_pi),
        "guard_blueprint_veto_z": float(cfg.guard_blueprint_veto_z),
    }
    sparta_wu_kw: dict[str, Any] = {
        "sparta_ev_mode": cfg.guard_mode == "sparta_ev",
        "sparta_dq_min": float(cfg.sparta_dq_min),
        "sparta_dq_min_tactical": float(cfg.sparta_dq_min_tactical),
        "sparta_z_min": float(cfg.sparta_z_min),
        "sparta_risky_di_dq_min": float(cfg.sparta_risky_di_dq_min),
        "sparta_risky_di_z_min": float(cfg.sparta_risky_di_z_min),
    }
    do_s2_wu = cfg.search_mode == "design_c_2stage" and int(cfg.rollout_depth) > 0
    oo_tau_wu = cfg.resolved_oorasu_tau()
    dedup_gate_wu = cfg.resolved_dedup_margin_gate()
    s1_in_main: Any = None
    q_wu_main: Any = None
    s1_dev_main: Any = None
    if not skip_s1_eval:
        assert stage1_fn is not None
        for g_b in s1_g_buckets:
            s1_raw_wu: tuple[np.ndarray, ...] = (
                np.zeros((g_b, 39, 128), dtype=np.uint16),
                np.zeros((g_b, max_ev), dtype=np.uint32),
                np.zeros((g_b,), dtype=np.int32),
                np.full((g_b, 32, 16), -1, dtype=np.int8),
                np.ones((g_b,), dtype=np.int32),
                np.zeros((g_b, k1_s1_cfg, 39, 16), dtype=np.uint16),
                np.zeros((g_b, k1_s1_cfg), dtype=np.float32),
                np.ones((g_b, k1_s1_cfg), dtype=np.uint8),
                np.zeros((g_b, 32), dtype=np.float32),
                np.zeros((g_b, 32), dtype=np.bool_),
                np.zeros((g_b, 32), dtype=np.bool_),
                np.zeros((g_b,), dtype=np.bool_),
                np.zeros((g_b,), dtype=np.bool_),
                np.zeros((g_b,), dtype=np.bool_),
            )
            if is_v73:
                s1_raw_wu = s1_raw_wu + (
                    np.zeros((g_b, 39, TOK_EXT_COLS_V73), dtype=np.uint16),
                    np.zeros((g_b, 32, CAND_FEAT_COLS_V73), dtype=np.uint16),
                )
            s1_in_b = jax.device_put(s1_raw_wu, sh)
            eq_lg_b = s1_in_b[8] if has_eq_wu else None
            if is_v73:
                q_wu_b = stage1_fn(
                    privq_inf,
                    s1_in_b[0],
                    s1_in_b[1],
                    s1_in_b[2],
                    s1_in_b[3],
                    s1_in_b[4],
                    s1_in_b[5],
                    s1_in_b[14],
                    s1_in_b[15],
                )
            else:
                q_wu_b = stage1_fn(
                    privq_inf,
                    s1_in_b[0],
                    s1_in_b[1],
                    s1_in_b[2],
                    s1_in_b[3],
                    s1_in_b[4],
                    s1_in_b[5],
                )
            if oracle_s1_k1_wu and k1_s1_cfg == 1:
                q_post_wu = jnp.repeat(q_wu_b, 2, axis=1)
                ll_post_wu = jnp.repeat(s1_in_b[6], 2, axis=1)
                wv_post_wu = jnp.repeat(s1_in_b[7], 2, axis=1)
            else:
                q_post_wu, ll_post_wu, wv_post_wu = q_wu_b, s1_in_b[6], s1_in_b[7]
            use_ht_s1_wu = (
                bool(cfg.infonce_unique_pps)
                and bool(use_infonce)
                and (not bool(cfg.oracle_belief))
                and (not bool(use_bnet))
                and (int(cfg.k_prop) > k1_s1_cfg)
            )
            s1_host_b, s1_dev_b = stage1_post_jit(
                q_post_wu,
                ll_post_wu,
                wv_post_wu,
                s1_in_b[8],
                eq_lg_b,
                s1_in_b[4],
                s1_in_b[3],
                s1_in_b[9],
                s1_in_b[10],
                s1_in_b[11],
                s1_in_b[12],
                s1_in_b[13],
                target_ess_ratio=float(cfg.target_ess_ratio),
                bypass_ess_temper=use_ht_s1_wu,
                tau=float(cfg.tau),
                oorasu_tau=oo_tau_wu,
                margin_delta=float(cfg.margin_delta),
                dedup_margin_gate=dedup_gate_wu,
                s1_disagree_z_min=float(cfg.s1_disagree_z_min),
                beta_mag=float(cfg.beta_mag),
                c_q=float(cfg.c_q),
                sigma_epi=float(cfg.sigma_epi_s1),
                welch_z0=float(cfg.welch_z0),
                do_stage2_esc=do_s2_wu,
                obscuro_k=int(cfg.obscuro_topk),
                obscuro_min_p=float(cfg.obscuro_min_prob),
                allow_self_eq=bool(cfg.allow_self_eq),
                enable_safety_guard=bool(cfg.enable_safety_guard),
                use_split_half_guard=bool(cfg.use_split_half_guard),
                **sparta_wu_kw,
                **guard_wu_kw,
            )
            jax.block_until_ready(s1_host_b)
            if g_b == g_wave_wu:
                s1_in_main, q_wu_main, s1_dev_main = s1_in_b, q_wu_b, s1_dev_b

    return (
        s1_in_main,
        q_wu_main,
        s1_dev_main,
        has_eq_wu,
        do_s2_wu,
        oo_tau_wu,
        dedup_gate_wu,
        guard_wu_kw,
        sparta_wu_kw,
        g_wave_wu,
        s1_g_buckets,
        s2_cap_wu,
        stage2_post_jit,
    )
