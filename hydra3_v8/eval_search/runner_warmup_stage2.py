"""Static-shape JIT warmup: Stage-2 actor, V_pub, boot, and post passes."""

from __future__ import annotations

from typing import Any

import numpy as np


def _warmup_stage2_jits(
    cfg: Any,
    *,
    sh: Any,
    max_ev: int,
    is_v73: bool,
    k1_w_cfg: int,
    k2_w_cfg: int,
    skip_s1_eval: bool,
    adapter: Any,
    adapter_cls: Any,
    s2_cap_wu: int,
    s2_actor_inf: Any,
    privq_inf: Any,
    privq_boot: Any,
    vpub_boot: Any,
    s2_actor_flat_words: dict[int, int],
    s2_boot_flat_words: dict[int, int],
    s2_actor_jit: Any,
    s2_boot_jit: Any,
    s2_vpub_jit: Any,
    stage2_post_jit: Any,
    s1_in_main: Any,
    q_wu_main: Any,
    s1_dev_main: Any,
    has_eq_wu: bool,
    do_s2_wu: bool,
    g_wave_wu: int,
    s1_g_buckets: tuple[int, ...],
    guard_wu_kw: dict[str, float],
    sparta_wu_kw: dict[str, Any],
) -> None:
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import CAND_FEAT_COLS_V73, TOK_EXT_COLS_V73

    from hydra3_v8.eval_search.host_waves import (
        _slice_flat_boot_views,
        _slice_flat_pub_actor_views,
        _slice_flat_pub_vpub_views,
    )
    from hydra3_v8.eval_search.planning import _resolve_s2_buckets

    _s2_actor_jit = s2_actor_jit
    _s2_boot_jit = s2_boot_jit
    _s2_vpub_jit = s2_vpub_jit
    oracle_s1_k1_wu = bool(cfg.oracle_belief) and (not skip_s1_eval)
    if do_s2_wu:
        s2_buckets_wu = (
            adapter.s2_buckets
            if isinstance(adapter, adapter_cls)
            else _resolve_s2_buckets(s2_cap_wu)
        )
        a_flat_map = adapter.stage2_actor_flat_jits if isinstance(adapter, adapter_cls) else {}
        b_flat_map = adapter.stage2_boot_flat_jits if isinstance(adapter, adapter_cls) else {}
        vp_flat_map = adapter.stage2_vpub_flat_jits if isinstance(adapter, adapter_cls) else {}
        pub_split_map = adapter._stage2_pub_split_specs if isinstance(adapter, adapter_cls) else {}
        boot_split_map = (
            adapter._stage2_boot_split_specs if isinstance(adapter, adapter_cls) else {}
        )
        bf16_np_wu = np.dtype(jnp.bfloat16)
        warm_s2_boot = cfg.open_leaf_mode in ("privq", "privq_boot")
        warm_s2_vpub = cfg.open_leaf_mode == "vpub_actor"
        for b_wu in s2_buckets_wu:
            ban_wu = jax.device_put(np.zeros((b_wu,), dtype=np.bool_), sh)
            if isinstance(adapter, adapter_cls):
                adapter._zeros_ban_dev[b_wu] = ban_wu
            afn = a_flat_map.get(b_wu)
            if afn is not None and s2_actor_flat_words.get(b_wu, 0) > 0:
                zero_flat_a = np.zeros((s2_actor_flat_words[b_wu],), dtype=np.uint32)
                if b_wu in pub_split_map:
                    dev_a_wu = jax.device_put(
                        _slice_flat_pub_actor_views(zero_flat_a, pub_split_map[b_wu], bf16_np_wu),
                        sh,
                    )
                    jax.block_until_ready(afn(s2_actor_inf, ban_wu, *dev_a_wu))
                else:
                    flat_wu = jax.device_put(zero_flat_a, sh)
                    jax.block_until_ready(afn(s2_actor_inf, flat_wu, ban_wu))
            else:
                s2_a_raw: tuple[np.ndarray, ...] = (
                    np.zeros((b_wu, 39, 128), dtype=np.uint16),
                    np.zeros((b_wu, max_ev), dtype=np.uint32),
                    np.zeros((b_wu,), dtype=np.int32),
                    np.full((b_wu, 32, 16), -1, dtype=np.int8),
                    np.ones((b_wu,), dtype=np.int32),
                )
                if is_v73:
                    s2_a_in = jax.device_put(
                        s2_a_raw
                        + (
                            np.zeros((b_wu, 39, TOK_EXT_COLS_V73), dtype=np.uint16),
                            np.zeros((b_wu, 32, CAND_FEAT_COLS_V73), dtype=np.uint16),
                        ),
                        sh,
                    )
                    jax.block_until_ready(
                        _s2_actor_jit(s2_actor_inf, *s2_a_in[:5], ban_wu, s2_a_in[5], s2_a_in[6])
                    )
                else:
                    s2_a_in = jax.device_put(s2_a_raw, sh)
                    jax.block_until_ready(_s2_actor_jit(s2_actor_inf, *s2_a_in, ban_wu))
            if warm_s2_vpub and vpub_boot is not None:
                vfn = vp_flat_map.get(b_wu)
                if vfn is not None and s2_actor_flat_words.get(b_wu, 0) > 0:
                    zero_flat_vp = np.zeros((s2_actor_flat_words[b_wu],), dtype=np.uint32)
                    if b_wu in pub_split_map:
                        dev_vp_wu = jax.device_put(
                            _slice_flat_pub_vpub_views(
                                zero_flat_vp, pub_split_map[b_wu], bf16_np_wu
                            ),
                            sh,
                        )
                        jax.block_until_ready(vfn(vpub_boot, *dev_vp_wu))
                    else:
                        flat_vp_wu = jax.device_put(zero_flat_vp, sh)
                        jax.block_until_ready(vfn(vpub_boot, flat_vp_wu))
                else:
                    s2_vp_raw: tuple[np.ndarray, ...] = (
                        np.zeros((b_wu, 39, 128), dtype=np.uint16),
                        np.zeros((b_wu, max_ev), dtype=np.uint32),
                        np.zeros((b_wu,), dtype=np.int32),
                    )
                    if is_v73:
                        s2_vp_raw = s2_vp_raw + (
                            np.zeros((b_wu, 39, TOK_EXT_COLS_V73), dtype=np.uint16),
                        )
                    s2_vp_in = jax.device_put(s2_vp_raw, sh)
                    jax.block_until_ready(_s2_vpub_jit(vpub_boot, *s2_vp_in))
            if warm_s2_boot and privq_boot is not None:
                bfn = b_flat_map.get(b_wu)
                if bfn is not None and s2_boot_flat_words.get(b_wu, 0) > 0:
                    zero_flat_b = np.zeros((s2_boot_flat_words[b_wu],), dtype=np.uint32)
                    if b_wu in boot_split_map:
                        dev_b_wu = jax.device_put(
                            _slice_flat_boot_views(zero_flat_b, boot_split_map[b_wu], bf16_np_wu),
                            sh,
                        )
                        jax.block_until_ready(bfn(privq_boot, *dev_b_wu))
                    else:
                        flat_b_wu = jax.device_put(zero_flat_b, sh)
                        jax.block_until_ready(bfn(privq_boot, flat_b_wu))
                else:
                    s2_b_raw: tuple[np.ndarray, ...] = (
                        np.zeros((b_wu, 39, 128), dtype=np.uint16),
                        np.zeros((b_wu, 39, 16), dtype=np.uint16),
                        np.zeros((b_wu, max_ev), dtype=np.uint32),
                        np.zeros((b_wu,), dtype=np.int32),
                        np.zeros((b_wu,), dtype=np.int32),
                    )
                    if is_v73:
                        s2_b_raw = s2_b_raw + (
                            np.zeros((b_wu, 39, TOK_EXT_COLS_V73), dtype=np.uint16),
                        )
                    s2_b_in = jax.device_put(s2_b_raw, sh)
                    jax.block_until_ready(_s2_boot_jit(privq_boot, *s2_b_in))
    if (not cfg.host_stage2_post) and (
        do_s2_wu or (cfg.enable_live_wall_le3_solver and int(cfg.lw_exact_max) >= 0)
    ):
        need_dealin_wu = do_s2_wu and (
            (bool(cfg.rao_blackwell_ply0_dealin) and k1_w_cfg > k2_w_cfg)
            or float(cfg.opd_defensive_anchor_frac) > 0.0
            or bool(cfg.enable_sashikomi_shortlist)
            or (
                bool(cfg.enable_safety_guard)
                and (float(cfg.di_guard_z_min) > 0.0 or cfg.guard_mode == "sparta_ev")
            )
        )
        mfmc_wu = 0.0 if (skip_s1_eval or bool(cfg.rao_blackwell_ply0_dealin)) else 0.90
        want_extra_wu = bool(str(cfg.dump_opd_shards_out or "").strip())
        if skip_s1_eval:
            lg_s2_wu, lc_s2_wu, desc_s2_wu, cb_s2_wu, ct_s2_wu, es_s2_wu, vf_s2_wu, tu_s2_wu = (
                jax.device_put(
                    (
                        np.zeros((g_wave_wu, 32), dtype=np.float32),
                        np.ones((g_wave_wu,), dtype=np.int32),
                        np.full((g_wave_wu, 32, 16), -1, dtype=np.int8),
                        np.zeros((g_wave_wu, 32), dtype=np.bool_),
                        np.zeros((g_wave_wu, 32), dtype=np.bool_),
                        np.ones((g_wave_wu,), dtype=np.float32),
                        np.ones((g_wave_wu,), dtype=np.float32),
                        np.full((g_wave_wu,), float(cfg.tau), dtype=np.float32),
                    ),
                    sh,
                )
            )
            eq_lg_wu = lg_s2_wu if has_eq_wu else None
            q_s2_wu = jax.device_put(np.zeros((g_wave_wu, k2_w_cfg, 32), dtype=np.float32), sh)
            wn_s2_wu = jax.device_put(
                np.full((g_wave_wu, k2_w_cfg), 1.0 / float(k2_w_cfg), dtype=np.float32), sh
            )
        else:
            assert s1_in_main is not None and q_wu_main is not None and s1_dev_main is not None
            lg_s2_wu = s1_in_main[8]
            eq_lg_wu = s1_in_main[8] if has_eq_wu else None
            lc_s2_wu = s1_in_main[4]
            desc_s2_wu = s1_in_main[3]
            cb_s2_wu = s1_in_main[9]
            ct_s2_wu = s1_in_main[10]
            es_s2_wu = s1_dev_main[1]
            vf_s2_wu = s1_dev_main[2]
            tu_s2_wu = s1_dev_main[3]
            q_s2_wu = (
                jnp.zeros((g_wave_wu, k2_w_cfg, 32), dtype=jnp.float32)
                if oracle_s1_k1_wu
                else q_wu_main
            )
            wn_s2_wu = (
                jnp.full((g_wave_wu, k2_w_cfg), 1.0 / float(k2_w_cfg), dtype=jnp.float32)
                if oracle_s1_k1_wu
                else s1_dev_main[0]
            )
        s2_p_in = jax.device_put(
            (
                np.arange(g_wave_wu, dtype=np.int32),
                np.ones((g_wave_wu, 32), dtype=np.bool_),
                np.zeros((g_wave_wu, k2_w_cfg, 32), dtype=np.float32),
                np.zeros((g_wave_wu, k2_w_cfg, 32), dtype=np.bool_),
                np.zeros((g_wave_wu, 32), dtype=np.float32) if need_dealin_wu else None,
                np.zeros((g_wave_wu,), dtype=np.bool_) if need_dealin_wu else None,
                np.zeros((g_wave_wu, 32), dtype=np.bool_),
                np.zeros((g_wave_wu,), dtype=np.bool_),
            ),
            sh,
        )
        if do_s2_wu:
            jax.block_until_ready(
                stage2_post_jit(
                    s2_p_in[0],
                    lg_s2_wu,
                    eq_lg_wu,
                    lc_s2_wu,
                    desc_s2_wu,
                    q_s2_wu,
                    wn_s2_wu,
                    es_s2_wu,
                    vf_s2_wu,
                    cb_s2_wu,
                    ct_s2_wu,
                    tu_s2_wu,
                    s2_p_in[1],
                    s2_p_in[2],
                    s2_p_in[3],
                    None,
                    None,
                    s2_p_in[4],
                    s2_p_in[5],
                    s2_p_in[6],
                    s2_p_in[7],
                    beta_mag=float(cfg.beta_mag),
                    c_q=float(cfg.c_q),
                    sigma_epi=float(cfg.sigma_epi_s2),
                    welch_z0=float(cfg.welch_z0),
                    obscuro_k=int(cfg.obscuro_topk),
                    obscuro_min_p=float(cfg.obscuro_min_prob),
                    stage2_rollout_blend=float(cfg.stage2_rollout_blend),
                    mfmc_gamma_max=mfmc_wu,
                    allow_self_eq=bool(cfg.allow_self_eq),
                    enable_safety_guard=bool(cfg.enable_safety_guard),
                    use_split_half_guard=bool(cfg.use_split_half_guard),
                    di_guard_delta=float(cfg.di_guard_delta),
                    di_guard_z_min=float(cfg.di_guard_z_min),
                    skip_stage1_privq=bool(skip_s1_eval),
                    return_extra=want_extra_wu,
                    **sparta_wu_kw,
                    **guard_wu_kw,
                )
            )
        if cfg.enable_live_wall_le3_solver and int(cfg.lw_exact_max) >= 0:
            jax.block_until_ready(
                stage2_post_jit(
                    s2_p_in[0],
                    lg_s2_wu,
                    eq_lg_wu,
                    lc_s2_wu,
                    desc_s2_wu,
                    q_s2_wu,
                    wn_s2_wu,
                    es_s2_wu,
                    vf_s2_wu,
                    cb_s2_wu,
                    ct_s2_wu,
                    tu_s2_wu,
                    s2_p_in[1],
                    s2_p_in[2],
                    s2_p_in[3],
                    None,
                    None,
                    s2_p_in[4],
                    s2_p_in[5],
                    None,
                    s2_p_in[7],
                    beta_mag=float(cfg.beta_mag),
                    c_q=float(cfg.c_q),
                    sigma_epi=0.005,
                    welch_z0=float(cfg.welch_z0),
                    obscuro_k=int(cfg.obscuro_topk),
                    obscuro_min_p=float(cfg.obscuro_min_prob),
                    stage2_rollout_blend=float(cfg.stage2_rollout_blend),
                    mfmc_gamma_max=0.0,
                    allow_self_eq=bool(cfg.allow_self_eq),
                    enable_safety_guard=bool(cfg.enable_safety_guard),
                    use_split_half_guard=bool(cfg.use_split_half_guard),
                    di_guard_delta=float(cfg.di_guard_delta),
                    di_guard_z_min=float(cfg.di_guard_z_min),
                    skip_stage1_privq=True,
                    return_extra=want_extra_wu,
                    **sparta_wu_kw,
                    **guard_wu_kw,
                )
            )
