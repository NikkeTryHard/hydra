"""H2H evaluator orchestration and parallel cold warmup entrypoints."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp

from ..config import V72ModelConfig, supports_vertical_vmem_backbone
from ..model import ParamsDict
from ..safetensors_io import ensure_v73_wire_params
from .infer_jit import (
    _get_dual_greedy_step_flat_u32_fn,
    _get_dual_greedy_step_part_packed_fn,
)
from .stats_ci import _execute_h2h_eval
from .weight_pack import (
    _EVAL_WARMED_KEYS,
    EvalInferParams,
    _call_slices_fn,
    _flat_total_words,
    _get_flat_part_slices_fn,
    _get_pack_eval_infer_fn,
    _get_pack_weights_fn,
    _rkops_cache_key,
    compact_partition_sizes,
    compact_tail_partition_sizes,
    pack_eval_infer_params,
    strip_train_only_aux_params,
)


def warmup_eval_jits(
    actor_cfg: V72ModelConfig,
    sample_ro_params: ParamsDict | EvalInferParams,
    batch_size: int,
    *,
    rollout_kernel_ops: dict[str, Any] | None = None,
    device: jax.Device | None = None,
    enable_tail_compact: bool = True,
    tail_batch_size: int | None = None,
    use_flat_u32: bool | None = None,
    flat_part_slices_fn: Any = None,
    force_on_cpu: bool = False,
    agari_certified: bool = False,
    opp_cfg: V72ModelConfig | None = None,
    sample_opp_ro_params: ParamsDict | EvalInferParams | None = None,
    opp_rollout_kernel_ops: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Serial `.lower()` -> concurrent `.compile()` of full + tail eval JITs (0 mid-eval stalls!).

    Automatically selects Wave-8.5C flat-u32 + slim `EvalInferParams` JITs whenever
    `_mahcu_tpu_ext.flat_part_slices` is available (compiling BOTH full `(432, 180)` and tail
    `(108, 48)` concurrently in `ThreadPoolExecutor(max_workers=2)`), falling back cleanly to
    legacy `part_packed` JITs otherwise.
    """
    dev = device or jax.devices()[0]
    if dev.platform == "cpu" and not force_on_cpu:
        return {"skipped_cpu": 1.0, "total_s": 0.0}

    B = int(batch_size)
    if B < 64:
        return {"skipped_small_b": 1.0, "total_s": 0.0}

    rkops = rollout_kernel_ops or {}
    eff_opp_cfg = opp_cfg if opp_cfg is not None else actor_cfg
    opp_rkops = opp_rollout_kernel_ops if opp_rollout_kernel_ops is not None else rkops
    is_cross_arch = (eff_opp_cfg != actor_cfg) or (
        _rkops_cache_key(opp_rkops) != _rkops_cache_key(rkops)
    )
    B_maj, B_min = compact_partition_sizes(B, 0.25)
    B_tail = (
        int(tail_batch_size)
        if tail_batch_size is not None
        else (128 if (enable_tail_compact and B >= 256) else 0)
    )
    if (not enable_tail_compact) or B_tail <= 0 or B_tail >= B:
        B_tail = 0
    B_tail_maj, B_tail_min = compact_tail_partition_sizes(B_tail) if B_tail > 0 else (0, 0)

    fps_fn = flat_part_slices_fn if flat_part_slices_fn is not None else _get_flat_part_slices_fn()
    flat_mode = bool(
        (fps_fn is not None) if use_flat_u32 is None else (use_flat_u32 and fps_fn is not None)
    )

    warm_key: tuple[Any, ...] = (
        "flat_u32" if flat_mode else "part_packed",
        actor_cfg,
        B,
        B_maj,
        B_min,
        B_tail,
        B_tail_maj,
        B_tail_min,
        _rkops_cache_key(rkops),
        dev.platform,
        bool(agari_certified),
    )
    if is_cross_arch:
        warm_key = (*warm_key, eff_opp_cfg, _rkops_cache_key(opp_rkops))
    if warm_key in _EVAL_WARMED_KEYS:
        return {"cached": 1.0, "total_s": 0.0}

    t0 = time.perf_counter()
    sh = jax.sharding.SingleDeviceSharding(dev)

    def _sds(shape: tuple[int, ...], dt: Any) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(shape, jnp.dtype(dt), sharding=sh)

    def _to_inf_sds(p_obj: ParamsDict | EvalInferParams, cfg_p: V72ModelConfig) -> Any:
        if isinstance(p_obj, EvalInferParams):
            return jax.tree.map(
                lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sh),
                p_obj,
            )
        raw_sds = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), p_obj)
        inf_shape = jax.eval_shape(
            lambda p: pack_eval_infer_params(p, cfg_p, p.get("_stacked_rollout_w")),
            raw_sds,
        )
        return jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sh),
            inf_shape,
        )

    jobs: list[tuple[str, Any]] = []
    if flat_mode:
        assert fps_fn is not None
        hero_inf_sds = _to_inf_sds(sample_ro_params, actor_cfg)
        opp_inf_sds = (
            _to_inf_sds(sample_opp_ro_params, eff_opp_cfg)
            if (is_cross_arch and sample_opp_ro_params is not None)
            else hero_inf_sds
        )
        if is_cross_arch:
            dir_specs: tuple[tuple[Any, ...], ...] = (
                (
                    "1v3",
                    eff_opp_cfg,
                    actor_cfg,
                    opp_rkops,
                    rkops,
                    opp_inf_sds,
                    hero_inf_sds,
                    False,
                    bool(agari_certified),
                ),
                (
                    "3v1",
                    actor_cfg,
                    eff_opp_cfg,
                    rkops,
                    opp_rkops,
                    hero_inf_sds,
                    opp_inf_sds,
                    bool(agari_certified),
                    False,
                ),
            )
        elif agari_certified:
            dir_specs = (
                (
                    "1v3",
                    actor_cfg,
                    actor_cfg,
                    rkops,
                    rkops,
                    hero_inf_sds,
                    hero_inf_sds,
                    False,
                    True,
                ),
                (
                    "3v1",
                    actor_cfg,
                    actor_cfg,
                    rkops,
                    rkops,
                    hero_inf_sds,
                    hero_inf_sds,
                    True,
                    False,
                ),
            )
        else:
            dir_specs = (
                ("", actor_cfg, actor_cfg, rkops, rkops, hero_inf_sds, hero_inf_sds, False, False),
            )

        full_slices = _call_slices_fn(fps_fn, B_maj, B_min, wire_version=actor_cfg.wire_version)
        tail_slices = (
            _call_slices_fn(fps_fn, B_tail_maj, B_tail_min, wire_version=actor_cfg.wire_version)
            if B_tail > 0
            else None
        )
        for tag, mj_cfg, mn_cfg, mj_ops, mn_ops, mj_sds, mn_sds, c_maj, c_min in dir_specs:
            sfx = f"_{tag}" if tag else ""
            fn_full_f = _get_dual_greedy_step_flat_u32_fn(
                mj_cfg,
                B_maj,
                B_min,
                full_slices,
                mj_ops,
                dev.platform,
                apply_cert_maj=c_maj,
                apply_cert_min=c_min,
                minor_cfg=mn_cfg,
                minor_rkops=mn_ops,
            )
            jobs.append(
                (
                    f"eval_full_part{sfx}",
                    fn_full_f.lower(
                        mj_sds,
                        mn_sds,
                        _sds((_flat_total_words(full_slices),), jnp.uint32),
                    ),
                )
            )
            if B_tail > 0 and tail_slices is not None:
                fn_tail_f = _get_dual_greedy_step_flat_u32_fn(
                    mj_cfg,
                    B_tail_maj,
                    B_tail_min,
                    tail_slices,
                    mj_ops,
                    dev.platform,
                    apply_cert_maj=c_maj,
                    apply_cert_min=c_min,
                    minor_cfg=mn_cfg,
                    minor_rkops=mn_ops,
                )
                jobs.append(
                    (
                        f"eval_tail_part{sfx}",
                        fn_tail_f.lower(
                            mj_sds,
                            mn_sds,
                            _sds((_flat_total_words(tail_slices),), jnp.uint32),
                        ),
                    )
                )
    else:
        assert not isinstance(sample_ro_params, EvalInferParams)
        max_ev = actor_cfg.max_events
        hero_p_sds = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sh), sample_ro_params
        )
        opp_p_sds = (
            jax.tree.map(
                lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sh), sample_opp_ro_params
            )
            if (is_cross_arch and sample_opp_ro_params is not None)
            else hero_p_sds
        )
        if is_cross_arch:
            dir_specs_p: tuple[tuple[Any, ...], ...] = (
                (
                    "1v3",
                    eff_opp_cfg,
                    actor_cfg,
                    opp_rkops,
                    rkops,
                    opp_p_sds,
                    hero_p_sds,
                    False,
                    bool(agari_certified),
                ),
                (
                    "3v1",
                    actor_cfg,
                    eff_opp_cfg,
                    rkops,
                    opp_rkops,
                    hero_p_sds,
                    opp_p_sds,
                    bool(agari_certified),
                    False,
                ),
            )
        elif agari_certified:
            dir_specs_p = (
                ("1v3", actor_cfg, actor_cfg, rkops, rkops, hero_p_sds, hero_p_sds, False, True),
                ("3v1", actor_cfg, actor_cfg, rkops, rkops, hero_p_sds, hero_p_sds, True, False),
            )
        else:
            dir_specs_p = (
                ("", actor_cfg, actor_cfg, rkops, rkops, hero_p_sds, hero_p_sds, False, False),
            )
        for tag, mj_cfg, mn_cfg, mj_ops, mn_ops, mj_sds, mn_sds, c_maj, c_min in dir_specs_p:
            sfx = f"_{tag}" if tag else ""
            fn_full = _get_dual_greedy_step_part_packed_fn(
                mj_cfg,
                B,
                B_maj,
                B_min,
                mj_ops,
                dev.platform,
                concat_pair=False,
                apply_cert_maj=c_maj,
                apply_cert_min=c_min,
                minor_cfg=mn_cfg,
                minor_rkops=mn_ops,
            )
            jobs.append(
                (
                    f"eval_full_part{sfx}",
                    fn_full.lower(
                        mj_sds,
                        mn_sds,
                        _sds((B_maj, 39, 128), jnp.uint16),
                        _sds((B_maj, max_ev), jnp.uint32),
                        _sds((B_maj, 32, 16), jnp.int8),
                        _sds((B_min, 39, 128), jnp.uint16),
                        _sds((B_min, max_ev), jnp.uint32),
                        _sds((B_min, 32, 16), jnp.int8),
                        _sds((2 * B_maj + 2 * B_min + 2 * B,), jnp.int32),
                    ),
                )
            )
            if B_tail > 0:
                fn_tail = _get_dual_greedy_step_part_packed_fn(
                    mj_cfg,
                    B_tail,
                    B_tail_maj,
                    B_tail_min,
                    mj_ops,
                    dev.platform,
                    concat_pair=True,
                    apply_cert_maj=c_maj,
                    apply_cert_min=c_min,
                    minor_cfg=mn_cfg,
                    minor_rkops=mn_ops,
                )
                bt_tot = B_tail_maj + B_tail_min
                jobs.append(
                    (
                        f"eval_tail_part{sfx}",
                        fn_tail.lower(
                            mj_sds,
                            mn_sds,
                            _sds((bt_tot, 39, 128), jnp.uint16),
                            _sds((bt_tot, max_ev), jnp.uint32),
                            _sds((bt_tot, 32, 16), jnp.int8),
                            _sds((2 * B_tail_maj + 2 * B_tail_min + 2 * B_tail,), jnp.int32),
                        ),
                    )
                )

    timings: dict[str, float] = {"num_kernels": float(len(jobs))}

    def _compile_one(nm: str, lo: Any) -> tuple[str, float]:
        tc0 = time.perf_counter()
        lo.compile()
        return nm, time.perf_counter() - tc0

    with ThreadPoolExecutor(max_workers=max(1, min(4, len(jobs)))) as ex:
        for nm, dt in [f.result() for f in [ex.submit(_compile_one, n, l) for n, l in jobs]]:
            timings[f"compile_{nm}_s"] = dt

    _EVAL_WARMED_KEYS.add(warm_key)
    timings["total_s"] = time.perf_counter() - t0
    return timings


def evaluate_h2h_tpu(
    hero_params: ParamsDict,
    opp_params: ParamsDict,
    actor_cfg: V72ModelConfig,
    pool: Any,
    *,
    opp_cfg: V72ModelConfig | None = None,
    cohort: int = 2,
    cohort2: int | None = None,
    eval_seed: int = 81000,
    num_quads_per_dir: int = 256,
    rollout_kernel_ops: dict[str, Any] | None = None,
    device: jax.Device | None = None,
    enable_tail_compact: bool = True,
    tail_batch_size: int | None = None,
    indep_dir_seeds: bool = True,
    max_steps: int = 4096,
    enable_aivat: bool = False,
    agari_certified: bool = False,
    dual_agari_report: bool = False,
) -> dict[str, Any]:
    """Run exact duplicate-deal bidirectional H2H (num_quads_per_dir*4*2 games total).

    Uses Wave-8.5C flat 1D `uint32` host partitioning (`pack_eval_step_flat_u32`, 1 H2D + 1 D2H
    per step, zero PJRT 2D/3D CPU transposes), slim 34-leaf `EvalInferParams`, dead-game tail
    compaction (`n_alive <= 128 -> (108, 48)` when `B >= 256`), parallel full+tail cold warmup,
    `skip_compact=True` when supported, and 2-cohort CPU-TPU ping-pong overlap. Supports optional
    cross-architecture `opp_cfg != actor_cfg` (packing and forwarding hero and opponent with their
    respective configs). When `dual_agari_report=True`, runs raw followed by
    `+AgariOrder.CERTIFIED` on identical `eval_seed` and attaches `agari_certified_eval` and
    `agari_certified_delta_pl120`.
    """
    if dual_agari_report:
        shared_kw: dict[str, Any] = {
            "opp_cfg": opp_cfg,
            "cohort": cohort,
            "cohort2": cohort2,
            "eval_seed": eval_seed,
            "num_quads_per_dir": num_quads_per_dir,
            "rollout_kernel_ops": rollout_kernel_ops,
            "device": device,
            "enable_tail_compact": enable_tail_compact,
            "tail_batch_size": tail_batch_size,
            "indep_dir_seeds": indep_dir_seeds,
            "max_steps": max_steps,
            "enable_aivat": enable_aivat,
            "dual_agari_report": False,
        }
        raw_res = evaluate_h2h_tpu(
            hero_params, opp_params, actor_cfg, pool, agari_certified=False, **shared_kw
        )
        cert_res = evaluate_h2h_tpu(
            hero_params, opp_params, actor_cfg, pool, agari_certified=True, **shared_kw
        )
        raw_res["agari_certified_eval"] = cert_res
        raw_res["agari_certified_delta_pl120"] = float(cert_res["arena_pl120"]) - float(
            raw_res["arena_pl120"]
        )
        return raw_res

    if pool is None:
        raise ValueError("evaluate_h2h_tpu requires a non-None unpacked pool.")
    is_packed_pool = bool(getattr(pool, "packed_tok_pub", False))
    if is_packed_pool:
        sample_v = pool.views(cohort)
        if ("tok_pub_pad128_u16" not in sample_v) and ("tok_pub_u16" not in sample_v):
            raise ValueError(
                "evaluate_h2h_tpu requires an unpacked pool (packed_tok_pub=False); "
                "pass a dedicated unpacked eval pool."
            )

    t0 = time.perf_counter()
    dev = device or jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    is_cpu = dev.platform == "cpu"
    B = int(pool.batch_per_cohort)
    assert B % 4 == 0
    quads_per_wave = B // 4
    n_waves = max(1, (num_quads_per_dir + quads_per_wave - 1) // quads_per_wave)
    actual_quads = n_waves * quads_per_wave
    rkops = rollout_kernel_ops or {}
    eff_opp_cfg = opp_cfg if opp_cfg is not None else actor_cfg

    # Commit both param dicts to `dev` so 1v3 (opp, hero) and 3v1 (hero, opp) share ONE executable
    # whenever `eff_opp_cfg == actor_cfg`. Drop train-only auxiliary heads (ABC-1b Q_pub_rank4,
    # DrawCV-37, ReadingTarget, CandTarget) so 0-ply eval never allocates or runs them (0.0 ms).
    hero_params = strip_train_only_aux_params(hero_params)
    opp_params = strip_train_only_aux_params(opp_params)
    # Auto zero-init upgrade `wire_v6` checkpoints (e.g. s1_ref) when evaluating under `wire_v7`/`wire_v8`.
    if actor_cfg.has_tok_ext:
        hero_params = ensure_v73_wire_params(hero_params, actor_cfg)
        if not eff_opp_cfg.has_tok_ext:
            eff_opp_cfg = replace(eff_opp_cfg, wire_version=actor_cfg.wire_version)
        opp_params = ensure_v73_wire_params(opp_params, eff_opp_cfg)
    elif eff_opp_cfg.has_tok_ext:
        opp_params = ensure_v73_wire_params(opp_params, eff_opp_cfg)
    hero_p = jax.device_put(hero_params, sh)
    opp_p = jax.device_put(opp_params, sh)

    if rkops and (eff_opp_cfg.directed_graph_bias != actor_cfg.directed_graph_bias):
        from ..kernels.dispatch import make_kernel_ops

        inferred_backend = (
            "tier2" if "rollout_mega_6l" in rkops else ("tier15" if "attn_s39" in rkops else "xla")
        )
        _, opp_rkops = make_kernel_ops(
            "xla" if is_cpu else inferred_backend,  # type: ignore[arg-type]
            directed_graph_bias=eff_opp_cfg.directed_graph_bias,
        )
    else:
        opp_rkops = rkops

    mega_hero = rkops.get("rollout_mega_6l")
    mega_opp = opp_rkops.get("rollout_mega_6l")
    fps_fn = _get_flat_part_slices_fn(pool)
    has_flat_eval = (
        (not is_packed_pool)
        and (fps_fn is not None)
        and hasattr(pool, "pack_eval_step_flat_u32")
        and (B >= 64)
    )
    has_host_part = has_flat_eval or (
        (not is_packed_pool)
        and (not actor_cfg.has_tok_ext)
        and (not eff_opp_cfg.has_tok_ext)
        and hasattr(pool, "pack_partitioned_step")
        and (B >= 64)
    )

    hero_inf: EvalInferParams | None = None
    opp_inf: EvalInferParams | None = None
    if has_flat_eval:
        # Pack slim 34-leaf EvalInferParams (+ vertical rollout weights) ONCE via cached JIT!
        pack_inf_hero = _get_pack_eval_infer_fn(actor_cfg, mega_hero, dev.platform)
        pack_inf_opp = (
            pack_inf_hero
            if (eff_opp_cfg == actor_cfg and mega_opp is mega_hero)
            else _get_pack_eval_infer_fn(eff_opp_cfg, mega_opp, dev.platform)
        )
        hero_inf = pack_inf_hero(hero_p)
        opp_inf = pack_inf_opp(opp_p)
        hero_ro: ParamsDict = (
            {**hero_p, "_stacked_rollout_w": hero_inf.stacked_w}
            if hero_inf.stacked_w is not None
            else hero_p
        )
        opp_ro: ParamsDict = (
            {**opp_p, "_stacked_rollout_w": opp_inf.stacked_w}
            if opp_inf.stacked_w is not None
            else opp_p
        )
    else:
        if (
            mega_hero is not None
            and hasattr(mega_hero, "pack_weights")
            and supports_vertical_vmem_backbone(actor_cfg)
            and actor_cfg.enable_graph_bias
        ):
            pack_fn_h = _get_pack_weights_fn(actor_cfg, mega_hero, dev.platform)
            hero_ro = {**hero_p, "_stacked_rollout_w": pack_fn_h(hero_p)}
        else:
            hero_ro = hero_p
        if (
            mega_opp is not None
            and hasattr(mega_opp, "pack_weights")
            and supports_vertical_vmem_backbone(eff_opp_cfg)
            and eff_opp_cfg.enable_graph_bias
        ):
            pack_fn_o = _get_pack_weights_fn(eff_opp_cfg, mega_opp, dev.platform)
            opp_ro = {**opp_p, "_stacked_rollout_w": pack_fn_o(opp_p)}
        else:
            opp_ro = opp_p

    B_maj, B_min = compact_partition_sizes(B, 0.25) if has_host_part else (B, B)
    B_tail = (
        int(tail_batch_size)
        if tail_batch_size is not None
        else (128 if (enable_tail_compact and has_host_part and B >= 256) else 0)
    )
    use_tail_compact = bool(enable_tail_compact and has_host_part and (0 < B_tail < B))
    B_tail_maj, B_tail_min = compact_tail_partition_sizes(B_tail) if use_tail_compact else (0, 0)

    _eval_pool_wire_v = max(int(actor_cfg.wire_version), int(eff_opp_cfg.wire_version))
    _full_slices_eval = (
        _call_slices_fn(fps_fn, B_maj, B_min, wire_version=_eval_pool_wire_v)
        if has_flat_eval
        else None
    )
    _tail_slices_eval = (
        _call_slices_fn(fps_fn, B_tail_maj, B_tail_min, wire_version=_eval_pool_wire_v)
        if (has_flat_eval and use_tail_compact)
        else None
    )

    # Parallel cold warmup on live TPU so full + tail buckets compile concurrently (0 mid-eval stall!)
    if has_host_part and not is_cpu:
        warmup_eval_jits(
            actor_cfg,
            hero_inf if (has_flat_eval and hero_inf is not None) else hero_ro,
            B,
            rollout_kernel_ops=rkops,
            device=dev,
            enable_tail_compact=use_tail_compact,
            tail_batch_size=B_tail if use_tail_compact else 0,
            use_flat_u32=has_flat_eval,
            flat_part_slices_fn=fps_fn,
            agari_certified=bool(agari_certified),
            opp_cfg=eff_opp_cfg,
            sample_opp_ro_params=(opp_inf if (has_flat_eval and opp_inf is not None) else opp_ro),
            opp_rollout_kernel_ops=opp_rkops,
        )

    return _execute_h2h_eval(
        pool,
        (actor_cfg, eff_opp_cfg, dev, sh, is_cpu),
        (B, B_maj, B_min, B_tail, B_tail_maj, B_tail_min),
        (has_flat_eval, has_host_part, use_tail_compact),
        (quads_per_wave, eval_seed, indep_dir_seeds, max_steps),
        (hero_ro, opp_ro, hero_inf, opp_inf),
        (enable_aivat, cohort, cohort2, n_waves),
        (rkops, opp_rkops, _full_slices_eval, _tail_slices_eval),
        (agari_certified, actual_quads),
        t0,
    )
