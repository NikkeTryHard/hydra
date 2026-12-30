"""Hero and opponent setup for the canonical TPU external evaluator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import jax
import numpy as np

from hydra3_tpu.config import (
    WIRE_VERSION_V72,
    KernelBackend,
    V72ModelConfig,
    infer_model_cfg_from_ckpt,
    supports_vertical_vmem_backbone,
)
from hydra3_tpu.eval_tpu import EvalInferParams, pack_eval_infer_params
from hydra3_tpu.ext.eval_ext.config import ExtEvalConfig
from hydra3_tpu.ext.eval_ext.model_loaders import (
    _apply_rec_loops_override,
    _load_v72_infer_params,
    _make_v72_greedy_jit,
    _make_v72_greedy_with_logits_jit,
    _resolve_v72_cfg_from_ckpt,
)
from hydra3_tpu.ext.eval_ext.pool_runner import _OpponentAdapter
from hydra3_tpu.model import ParamsDict
from hydra3_tpu.safetensors_io import (
    ensure_v73_wire_params,
    init_model_params,
    load_safetensors_params,
)


@dataclass(frozen=True)
class _EvalSetup:
    """Resolved hero/opponent models, configs, and first-pass rollout JIT."""

    multi_ckpts: tuple[str, ...]
    first_ckpt: str
    want_ktest_diag: bool
    hero_params_raw_for_diag: ParamsDict | None
    pack_hero_weights_jit: Any
    pack_hero_infer_jit: Any
    hero_ckpt_cfg: V72ModelConfig
    hero_cfg: V72ModelConfig
    hero_rkops: dict[str, Any]
    hero_inf: EvalInferParams
    replay_enabled: bool
    dual_agari: bool
    first_pass_cert: bool
    hero_jit: Callable[..., Any]
    opp_adapter: Any
    eff_cfg: ExtEvalConfig
    eff_cand_wv: int
    eff_opp_wv: int


def prepare_eval_setup(
    cfg: ExtEvalConfig,
    dev: jax.Device,
    sh: Any,
    is_cpu: bool,
    eff_backend: KernelBackend,
    opp_type: str,
    opp_prec: str,
    hero_params_override: ParamsDict | None,
    hero_cfg_override: V72ModelConfig | None,
    opp_adapter_override: Any,
    hero_action_selector: Callable[[int, dict[str, Any]], np.ndarray] | None,
    replay_search_meta_fn: Callable[[], dict[str, np.ndarray] | None] | None,
    _get_rkops: Callable[[bool], dict[str, Any]],
) -> _EvalSetup:
    multi_ckpts = tuple(str(p).strip() for p in cfg.cand_ckpts if str(p).strip())
    first_ckpt = multi_ckpts[0] if (multi_ckpts and hero_params_override is None) else cfg.cand_ckpt
    want_ktest_diag = bool(str(cfg.ktest_diag_json).strip())
    hero_params_raw_for_diag: ParamsDict | None = None
    pack_hero_weights_jit: Any = None
    pack_hero_infer_jit: Any = None
    if hero_params_override is not None:
        if hero_cfg_override is not None:
            hero_ckpt_cfg = hero_cfg_override
        else:
            override_keys = [k for k in hero_params_override if not k.startswith("_")]
            override_shapes = {
                k: tuple(int(d) for d in hero_params_override[k].shape) for k in override_keys
            }
            cand_wv_override = (
                int(cfg.cand_wire_version)
                if int(cfg.cand_wire_version) != WIRE_VERSION_V72
                else None
            )
            hero_ckpt_cfg = infer_model_cfg_from_ckpt(
                override_keys,
                override_shapes,
                preset=str(cfg.cand_arch),
                is_priv_qcritic=False,
                wire_version=cand_wv_override,
            )
        hero_cfg = _apply_rec_loops_override(hero_ckpt_cfg, cfg.cand_rec_loops)
        hero_rkops = _get_rkops(hero_cfg.directed_graph_bias)
        hero_src = (
            ensure_v73_wire_params(hero_params_override, hero_ckpt_cfg)
            if hero_ckpt_cfg.has_tok_ext
            else hero_params_override
        )
        if want_ktest_diag and hero_ckpt_cfg.rec_core_len > 0:
            hero_params_raw_for_diag = hero_src
        hero_d = jax.device_put(hero_src, sh)
        mega = hero_rkops.get("rollout_mega_6l")
        use_mega = (
            mega is not None
            and hasattr(mega, "pack_weights")
            and supports_vertical_vmem_backbone(hero_cfg)
            and hero_cfg.enable_graph_bias
        )
        pack_hero_weights_jit = (
            jax.jit(lambda p: mega.pack_weights(p, hero_cfg)) if use_mega else None
        )
        pack_hero_infer_jit = jax.jit(lambda p, sw: pack_eval_infer_params(p, hero_cfg, sw))
        stacked = pack_hero_weights_jit(hero_d) if pack_hero_weights_jit is not None else None
        hero_inf = pack_hero_infer_jit(hero_d, stacked)
    else:
        hero_ckpt_cfg = _resolve_v72_cfg_from_ckpt(
            first_ckpt,
            cfg.cand_arch,
            wire_version=cfg.cand_wire_version,
        )
        hero_cfg = _apply_rec_loops_override(hero_ckpt_cfg, cfg.cand_rec_loops)
        hero_rkops = _get_rkops(hero_cfg.directed_graph_bias)
        mega = hero_rkops.get("rollout_mega_6l")
        use_mega = (
            mega is not None
            and hasattr(mega, "pack_weights")
            and supports_vertical_vmem_backbone(hero_cfg)
            and hero_cfg.enable_graph_bias
        )
        pack_hero_weights_jit = (
            jax.jit(lambda p: mega.pack_weights(p, hero_cfg)) if use_mega else None
        )
        pack_hero_infer_jit = jax.jit(lambda p, sw: pack_eval_infer_params(p, hero_cfg, sw))
        if want_ktest_diag and hero_ckpt_cfg.rec_core_len > 0:
            hero_params_raw_for_diag = (
                init_model_params(hero_ckpt_cfg, seed=42)
                if first_ckpt == "__synthetic__"
                else load_safetensors_params(first_ckpt, hero_ckpt_cfg)
            )
            hero_d = jax.device_put(hero_params_raw_for_diag, sh)
            stacked = pack_hero_weights_jit(hero_d) if pack_hero_weights_jit is not None else None
            hero_inf = pack_hero_infer_jit(hero_d, stacked)
        else:
            hero_cfg, hero_inf = _load_v72_infer_params(
                first_ckpt,
                cfg.cand_arch,
                hero_rkops,
                dev,
                wire_version=cfg.cand_wire_version,
                cfg_override=hero_ckpt_cfg,
                cand_rec_loops=cfg.cand_rec_loops,
                pack_weights_jit=pack_hero_weights_jit,
                pack_infer_jit=pack_hero_infer_jit,
            )
    replay_enabled = bool(str(cfg.dump_replays_out).strip()) and int(cfg.dump_replays_games) > 0
    dual_agari = bool(cfg.dual_agari_report) and (hero_action_selector is None)
    first_pass_cert = False if dual_agari else bool(cfg.enable_agari_certified)

    def _build_hero_jit(apply_cert: bool, *, with_logits: bool) -> Callable[..., Any]:
        return (
            _make_v72_greedy_with_logits_jit(hero_cfg, hero_rkops, apply_agari_certified=apply_cert)
            if with_logits
            else _make_v72_greedy_jit(hero_cfg, hero_rkops, apply_agari_certified=apply_cert)
        )

    hero_jit: Callable[..., Any] = _build_hero_jit(
        first_pass_cert, with_logits=(replay_enabled and hero_action_selector is None)
    )

    # 2. Load Opponent TPU adapter (separate directed_graph_bias rollout_ops if v72 models differ)
    if opp_adapter_override is not None:
        opp_adapter = opp_adapter_override
    elif opp_type == "v72":
        opp_cfg = _resolve_v72_cfg_from_ckpt(
            cfg.opp_ckpt,
            cfg.opp_arch,
            wire_version=cfg.opp_wire_version,
        )
        opp_rkops = _get_rkops(opp_cfg.directed_graph_bias)
        opp_adapter = _OpponentAdapter(
            opp_type,
            cfg.opp_ckpt,
            cfg.opp_arch,
            opp_prec,
            opp_rkops,
            dev,
            use_pallas=(eff_backend != "xla"),
            opp_wire_version=opp_cfg.wire_version,
            opp_v72_cfg_override=opp_cfg,
        )
    else:
        opp_adapter = _OpponentAdapter(
            opp_type,
            cfg.opp_ckpt,
            cfg.opp_arch,
            opp_prec,
            hero_rkops,
            dev,
            use_pallas=(eff_backend != "xla"),
            opp_wire_version=cfg.opp_wire_version,
        )

    eff_cand_wv = int(hero_cfg.wire_version)
    eff_opp_wv = (
        int(opp_adapter.opp_wire_version)
        if (opp_type == "v72" and isinstance(opp_adapter, _OpponentAdapter))
        else int(cfg.opp_wire_version)
    )
    eff_cand_arch = hero_cfg.preset
    eff_opp_arch = (
        opp_adapter.opp_v72_cfg.preset
        if (
            opp_type == "v72"
            and isinstance(opp_adapter, _OpponentAdapter)
            and opp_adapter.opp_v72_cfg is not None
        )
        else cfg.opp_arch
    )
    eff_cfg = (
        replace(
            cfg,
            cand_arch=eff_cand_arch,
            opp_arch=eff_opp_arch,
            cand_wire_version=eff_cand_wv,
            opp_wire_version=eff_opp_wv,
        )
        if (
            eff_cand_arch != cfg.cand_arch
            or eff_opp_arch != cfg.opp_arch
            or eff_cand_wv != int(cfg.cand_wire_version)
            or eff_opp_wv != int(cfg.opp_wire_version)
        )
        else cfg
    )
    return _EvalSetup(
        multi_ckpts=multi_ckpts,
        first_ckpt=first_ckpt,
        want_ktest_diag=want_ktest_diag,
        hero_params_raw_for_diag=hero_params_raw_for_diag,
        pack_hero_weights_jit=pack_hero_weights_jit,
        pack_hero_infer_jit=pack_hero_infer_jit,
        hero_ckpt_cfg=hero_ckpt_cfg,
        hero_cfg=hero_cfg,
        hero_rkops=hero_rkops,
        hero_inf=hero_inf,
        replay_enabled=replay_enabled,
        dual_agari=dual_agari,
        first_pass_cert=first_pass_cert,
        hero_jit=hero_jit,
        opp_adapter=opp_adapter,
        eff_cfg=eff_cfg,
        eff_cand_wv=eff_cand_wv,
        eff_opp_wv=eff_opp_wv,
    )
