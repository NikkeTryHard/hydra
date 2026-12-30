"""Runtime setup for the TPU search evaluator (checkpoint config, device, kernel ops)."""

from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path
from typing import Any


def _setup_eval_runtime(cfg: Any) -> tuple[Any, ...]:
    import jax
    from hydra3_tpu.config import (
        V72ModelConfig,
        detect_tpu_kernel_config,
        infer_model_cfg_from_ckpt,
    )
    from hydra3_tpu.ext.eval_ext_tpu import ExtEvalConfig
    from hydra3_tpu.kernels.dispatch import make_kernel_ops
    from hydra3_tpu.safetensors_io import load_safetensors_metadata
    from safetensors import safe_open as st_safe_open

    wire_v = int(cfg.wire_version)
    opp_wire_v = int(cfg.opp_wire_version)
    is_v73 = wire_v >= 7
    max_ev = 96 if is_v73 else 72

    def _resolve_ckpt_cfg(
        ckpt_path: str | Path,
        requested: str,
        *,
        is_priv_qcritic: bool = False,
        req_wire_v: int | None = None,
    ) -> V72ModelConfig:
        req = str(requested or "auto").strip().lower() or "auto"
        if req == "tiny":
            wv = wire_v if req_wire_v is None else int(req_wire_v)
            return V72ModelConfig.from_preset(
                "tiny", is_priv_qcritic=is_priv_qcritic, wire_version=wv
            )
        with st_safe_open(str(ckpt_path), framework="numpy") as f:
            ckpt_keys = list(f.keys())
            ckpt_shapes = {k: tuple(int(d) for d in f.get_slice(k).get_shape()) for k in ckpt_keys}
            ckpt_meta = dict(f.metadata() or {})
        return infer_model_cfg_from_ckpt(
            ckpt_keys,
            ckpt_shapes,
            preset=req,
            is_priv_qcritic=is_priv_qcritic,
            wire_version=req_wire_v,
            metadata=ckpt_meta,
        )

    def _apply_rec_loops(cfg_base: V72ModelConfig, k_req: int) -> V72ModelConfig:
        k_i = int(k_req)
        if k_i <= 0 or cfg_base.rec_core_len <= 0 or k_i == cfg_base.rec_loops:
            return cfg_base
        with_fn = getattr(cfg_base, "with_rec_loops", None)
        if callable(with_fn):
            return with_fn(k_i)
        return replace(cfg_base, rec_loops=k_i)

    hero_meta: dict[str, str] = (
        dict(load_safetensors_metadata(cfg.cand_ckpt))
        if cfg.cand_ckpt and Path(cfg.cand_ckpt).is_file()
        else {}
    )
    hero_ckpt_cfg = _resolve_ckpt_cfg(
        cfg.cand_ckpt, cfg.cand_arch, is_priv_qcritic=False, req_wire_v=wire_v
    )
    hero_cfg = _apply_rec_loops(hero_ckpt_cfg, cfg.cand_rec_loops)
    cand_is_tiny = str(cfg.cand_arch).strip().lower() == "tiny"
    if str(cfg.cand_arch).strip().lower() in ("", "auto"):
        cfg = replace(cfg, cand_arch=hero_cfg.preset)
    if cfg.ext_opp_type() == "v72" and cfg.opp_ckpt and Path(cfg.opp_ckpt).is_file():
        opp_v72_cfg = _resolve_ckpt_cfg(
            cfg.opp_ckpt, cfg.opp_arch, is_priv_qcritic=False, req_wire_v=opp_wire_v
        )
        if str(cfg.opp_arch).strip().lower() in ("", "auto"):
            cfg = replace(cfg, opp_arch=opp_v72_cfg.preset)

    ext_kw = {
        f.name: getattr(cfg, f.name)
        for f in fields(ExtEvalConfig)
        if hasattr(cfg, f.name)
        and f.name
        not in (
            "opp_type",
            "json_out",
            "profile_xprof_dir",
            "cand_wire_version",
            "opp_wire_version",
        )
    }
    ext_cfg = ExtEvalConfig(
        opp_type=cfg.ext_opp_type(),
        json_out="",
        cand_wire_version=wire_v,
        opp_wire_version=opp_wire_v,
        **ext_kw,
    )
    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    is_cpu = dev.platform == "cpu"
    kcfg = detect_tpu_kernel_config("xla" if is_cpu else cfg.kernel_backend)
    eff_backend = "xla" if is_cpu else kcfg.backend
    _, rkops = make_kernel_ops(eff_backend, directed_graph_bias=hero_cfg.directed_graph_bias)
    rkops_by_dir: dict[bool, dict[str, Any]] = {hero_cfg.directed_graph_bias: rkops}

    def _get_rkops(dir_gb: bool) -> dict[str, Any]:
        flag = bool(dir_gb)
        if flag not in rkops_by_dir:
            _, ops_d = make_kernel_ops(eff_backend, directed_graph_bias=flag)
            rkops_by_dir[flag] = ops_d
        return rkops_by_dir[flag]

    return (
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
        eff_backend,
        rkops,
        rkops_by_dir,
        _resolve_ckpt_cfg,
        _apply_rec_loops,
        _get_rkops,
    )
