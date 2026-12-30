"""model_loader runtime helpers."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from hydra3_v8.runtime.b1_sinkhorn import (
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    KIND_DISCARD,
    KIND_RIICHI_DISCARD,
    KIND_TSUMOGIRI,
    is_nwm_b2_meta,
)
from hydra3_v8.runtime.bucket_warmup import PlannedWave
from hydra3_v8.runtime.common import LoadedTpuSearchModels
from hydra3_v8.runtime.portfolio_jits import build_root_actor_jit


def extract_top2_cand_tile_mask_np(
    desc_bk_h: np.ndarray, h_cands: Sequence[np.ndarray]
) -> np.ndarray:
    """Build `[G, 34]` float32 mask of Hero's top-2 shortlist discard tile faces."""
    g_sz = len(h_cands)
    mask = np.zeros((g_sz, 34), dtype=np.float32)
    if g_sz == 0:
        return mask
    db = np.asarray(desc_bk_h, dtype=np.int32)
    for g, cs in enumerate(h_cands):
        for slot in cs[:2].tolist():
            kind = int(db[g, slot, DESC_COL_KIND])
            face = int(db[g, slot, DESC_COL_PRIMARY_FACE])
            if kind in (KIND_DISCARD, KIND_TSUMOGIRI, KIND_RIICHI_DISCARD) and 0 <= face < 34:
                mask[g, face] = 1.0
    return mask


def ensure_tpu_import_path() -> None:
    """Ensure `hydra3_tpu` package root is importable when launched from repo root."""
    tpu_pkg = str(Path(__file__).resolve().parents[2] / "hydra3_tpu")
    if tpu_pkg not in sys.path:
        sys.path.insert(0, tpu_pkg)


def load_ckpt_cfg(ckpt_path: str, wire_v: int | None = 6) -> Any:
    """Infer exact `V72ModelConfig` from safetensors tensor keys, shapes, and metadata."""
    from hydra3_tpu.config import infer_model_cfg_from_ckpt
    from safetensors import safe_open as st_safe_open

    with st_safe_open(str(ckpt_path), framework="numpy") as fh:
        keys = list(fh.keys())
        shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in keys}
        meta = dict(fh.metadata() or {})
    eff_wv = int(wire_v) if (wire_v is not None and int(wire_v) >= 7) else None
    return infer_model_cfg_from_ckpt(
        keys,
        shapes,
        preset="auto",
        is_priv_qcritic=False,
        wire_version=eff_wv,
        metadata=meta,
    )


def pack_rollout_weights(params: Any, cfg: Any, ops: dict[str, Any], sh: Any) -> Any:
    """Pre-stack vertical VMEM `rollout_mega_6l` weights in TPU HBM when supported."""
    import jax
    from hydra3_tpu.config import supports_vertical_vmem_backbone

    mega = ops.get("rollout_mega_6l")
    can_pack = (
        mega is not None
        and hasattr(mega, "pack_weights")
        and supports_vertical_vmem_backbone(cfg)
        and cfg.enable_graph_bias
    )
    if not can_pack:
        return None
    return jax.device_put(jax.jit(lambda p: mega.pack_weights(p, cfg))(params), sh)


def load_wave_ragged_compat(
    sp: Any,
    sid: int,
    sb_w: list[bytes],
    w_arr: np.ndarray,
    w: PlannedWave,
    wv_arr: np.ndarray,
    src_kw: np.ndarray,
    copy_i: np.ndarray,
    wave_seed: int,
    payoff: np.ndarray,
    allow_auto_forced: bool,
) -> tuple[int, bool]:
    """Call `load_stage2_wave_ragged` with `auto_step_forced=True` and mock/legacy fallback."""
    kw: dict[str, Any] = {
        "world_valid": wv_arr,
        "pair_max_ply": None,
        "src_kw": src_kw,
        "copy_idx": copy_i,
        "wave_seed": wave_seed,
        "payoff": payoff,
        "active_bucket": w.init_bucket,
    }
    if allow_auto_forced:
        try:
            n_act = int(
                sp.load_stage2_wave_ragged(
                    sid,
                    sb_w,
                    w_arr,
                    w.pair_root_local,
                    w.pair_cand_act_id,
                    auto_step_forced=True,
                    **kw,
                )
            )
            return n_act, True
        except TypeError:
            allow_auto_forced = False
    n_act = int(
        sp.load_stage2_wave_ragged(sid, sb_w, w_arr, w.pair_root_local, w.pair_cand_act_id, **kw)
    )
    return n_act, False


class _RootActorWrapper:
    """Callable root Actor staging wrapper carrying `b2_is_nwm` metadata for sampler dispatch."""

    def __init__(
        self,
        models: LoadedTpuSearchModels,
        *,
        jit_fn: Callable[..., Any] | None = None,
    ) -> None:
        self._models = models
        self._jit_fn = models.root_jit if jit_fn is None else jit_fn
        self.b2_is_nwm: bool = bool(models.b2_is_nwm or is_nwm_b2_meta(models.hero_meta))

    def __call__(
        self,
        tok: np.ndarray,
        ev: np.ndarray,
        el: np.ndarray,
        db: np.ndarray,
        lc: np.ndarray,
        te: np.ndarray | None,
        cf: np.ndarray | None,
    ) -> dict[str, Any]:
        import jax

        args: tuple[np.ndarray, ...]
        if te is not None and cf is not None:
            args = (tok, ev, el, db, lc, te, cf)
        elif te is not None:
            args = (tok, ev, el, db, lc, te)
        else:
            args = (tok, ev, el, db, lc)
        m = self._models
        return self._jit_fn(m.hero_fwd_p, *jax.device_put(args, m.sharding))


def make_root_actor_wrapper(models: LoadedTpuSearchModels) -> Callable[..., dict[str, Any]]:
    """Wrap static root Actor JIT with single-device host-to-TPU staging."""
    return _RootActorWrapper(models)


def make_sb_actor_wrapper(models: LoadedTpuSearchModels) -> Callable[..., dict[str, Any]]:
    """Wrap policy-only SafeBayes Actor JIT (`skip_belief_heads=True`, no `b1`/`b2`/`encoded`)."""
    sb_jit = getattr(models, "sb_actor_jit", None)
    if sb_jit is None:
        hero_cfg = getattr(models, "hero_cfg", None)
        hero_ops = getattr(models, "hero_ops", None)
        if hero_cfg is not None and hero_ops is not None:
            sb_jit = build_root_actor_jit(
                hero_cfg,
                hero_ops,
                oracle_belief=True,
                want_encoded=False,
            )
        else:
            return make_root_actor_wrapper(models)
    return _RootActorWrapper(models, jit_fn=sb_jit)
