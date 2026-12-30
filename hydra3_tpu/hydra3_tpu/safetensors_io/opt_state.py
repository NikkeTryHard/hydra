from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from safetensors.numpy import load_file as st_load_numpy

from ..config import V72ModelConfig
from .io import _atomic_save_safetensors, _expand_legacy_stem_w
from .specs import (
    _OPTIONAL_ACTOR_Q_PUB_RANK4_KEYS,
    _OPTIONAL_CAND_TARGET_KEYS,
    _OPTIONAL_DRAW_CV37_KEYS,
    _OPTIONAL_QBOOST_4SEAT_KEYS,
    _OPTIONAL_READING_HEAD_KEYS,
    _OPTIONAL_RETRO_RESIDUAL_KEYS,
    ParamsDict,
    _optional_wire_ext_keys,
    muon_slice_map,
)


def opt_state_to_numpy(opt_state: Any) -> dict[str, np.ndarray]:
    """Snapshot an `OptState` into a flat host dict ready for atomic safetensors serialization."""
    step_i = int(np.asarray(jax.device_get(opt_state.step)).reshape(-1)[0])
    host_muon = jax.device_get(opt_state.muon_m)
    host_am = jax.device_get(opt_state.adam_m)
    host_av = jax.device_get(opt_state.adam_v)
    raw_hb = getattr(opt_state, "hyperball_r", None)
    host_hb = jax.device_get(raw_hb) if raw_hb is not None else None
    raw_gpa = getattr(opt_state, "gpa_z", None)
    host_gpa = jax.device_get(raw_gpa) if raw_gpa is not None else None
    out: dict[str, np.ndarray] = {"__opt__.step": np.array([step_i], dtype=np.int64)}
    for k, v in host_muon.items():
        arr = np.ascontiguousarray(v, dtype=np.float32)
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite value in opt_state.muon_m[{k!r}]")
        out[f"muon_m.{k}"] = arr
    for k, v in host_am.items():
        arr = np.ascontiguousarray(v, dtype=np.float32)
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite value in opt_state.adam_m[{k!r}]")
        out[f"adam_m.{k}"] = arr
    for k, v in host_av.items():
        arr = np.ascontiguousarray(v, dtype=np.float32)
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite value in opt_state.adam_v[{k!r}]")
        out[f"adam_v.{k}"] = arr
    if host_hb is not None:
        for k, v in host_hb.items():
            arr = np.ascontiguousarray(v, dtype=np.float32)
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Non-finite value in opt_state.hyperball_r[{k!r}]")
            out[f"hyperball_r.{k}"] = arr
    if host_gpa is not None:
        for k, v in host_gpa.items():
            arr = np.ascontiguousarray(v, dtype=np.float32)
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Non-finite value in opt_state.gpa_z[{k!r}]")
            out[f"gpa_z.{k}"] = arr
    return out


def save_opt_state_numpy(
    path: str | Path,
    opt_np: dict[str, np.ndarray],
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    """Atomically write a host `opt_state` numpy dict to `opt_state.safetensors`."""
    c_dict: dict[str, np.ndarray] = {}
    for k, v in opt_np.items():
        if k == "__opt__.step":
            c_dict[k] = np.ascontiguousarray(v, dtype=np.int64)
        else:
            arr = np.ascontiguousarray(v, dtype=np.float32)
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Non-finite optimizer tensor {k!r}")
            c_dict[k] = arr
    _atomic_save_safetensors(path, c_dict, metadata=metadata)


def save_opt_state_safetensors(
    path: str | Path,
    opt_state: Any,
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    """Atomically persist `OptState` (`step`, `muon_m`, `adam_m`, `adam_v`) for zero-shock resume."""
    save_opt_state_numpy(path, opt_state_to_numpy(opt_state), metadata=metadata)


def load_opt_state_safetensors(
    path: str | Path,
    params: ParamsDict,
    cfg: V72ModelConfig,
    *,
    use_muon: bool = True,
    strict: bool = True,
    device: jax.Device | None = None,
    enable_hyperball: bool | None = None,
    opt_mode: str = "muon",
    pion_warmup_adam: bool | None = None,
    enable_smooth_gpa: bool | None = None,
) -> Any:
    """Load `OptState` from `opt_state.safetensors`, verifying keys/finiteness and expanding legacy `stem.w`."""
    from ..optim import OptState, init_opt_state

    raw = st_load_numpy(str(path))
    ckpt_is_actor = ("belief.w_b1_seat" in raw) or any(
        f"{pref}.belief.w_b1_seat" in raw for pref in ("muon_m", "adam_m", "adam_v", "gpa_z")
    )
    slices_cfg = muon_slice_map(cfg)
    has_hb_raw = any(k.startswith("hyperball_r.") for k in raw)
    has_gpa_raw = any(k.startswith("gpa_z.") for k in raw)
    has_ra_adam_raw = bool(use_muon and any(f"adam_m.{k}" in raw for k in slices_cfg))
    eff_hb = has_hb_raw if enable_hyperball is None else bool(enable_hyperball)
    eff_gpa = (
        (has_gpa_raw and (not cfg.is_priv_qcritic))
        if enable_smooth_gpa is None
        else bool(enable_smooth_gpa and (not cfg.is_priv_qcritic))
    )
    eff_pw = has_ra_adam_raw if pion_warmup_adam is None else bool(pion_warmup_adam)
    template = init_opt_state(
        params,
        cfg,
        use_muon=use_muon,
        enable_hyperball=eff_hb,
        opt_mode=opt_mode,
        pion_warmup_adam=eff_pw,
        enable_smooth_gpa=eff_gpa,
    )
    if "__opt__.step" in raw:
        step_val = int(np.asarray(raw["__opt__.step"]).reshape(-1)[0])
    else:
        if strict:
            raise KeyError(f"Missing '__opt__.step' in {path}")
        step_val = 0

    def _load_bucket(
        prefix: str,
        tmpl: ParamsDict,
        *,
        allow_missing_ra: bool = False,
        allow_all_missing: bool = False,
    ) -> ParamsDict:
        res: ParamsDict = {}
        for k, v_tmpl in tmpl.items():
            rk = f"{prefix}.{k}"
            if rk not in raw:
                if allow_all_missing:
                    res[k] = v_tmpl
                    continue
                if (
                    cfg.is_priv_qcritic
                    and cfg.enable_qboost_4seat
                    and k in _OPTIONAL_QBOOST_4SEAT_KEYS
                ):
                    res[k] = v_tmpl
                    continue
                if (
                    cfg.is_priv_qcritic
                    and cfg.enable_draw_cv37_head
                    and k in _OPTIONAL_DRAW_CV37_KEYS
                ):
                    res[k] = v_tmpl
                    continue
                if (not cfg.is_priv_qcritic) and (
                    k in _OPTIONAL_READING_HEAD_KEYS
                    or k in _OPTIONAL_CAND_TARGET_KEYS
                    or (cfg.enable_actor_q_pub_rank4 and k in _OPTIONAL_ACTOR_Q_PUB_RANK4_KEYS)
                ):
                    res[k] = v_tmpl
                    continue
                if k in _optional_wire_ext_keys(cfg):
                    res[k] = v_tmpl
                    continue
                if (
                    cfg.enable_event_gru
                    and cfg.retro_event_residual
                    and (k in _OPTIONAL_RETRO_RESIDUAL_KEYS)
                ):
                    res[k] = v_tmpl
                    continue
                if allow_missing_ra and (k in slices_cfg):
                    res[k] = v_tmpl
                    continue
                if strict:
                    raise KeyError(f"Missing optimizer tensor {rk!r} in {path}")
                res[k] = v_tmpl
                continue
            arr = raw[rk]
            if tuple(arr.shape) != tuple(v_tmpl.shape):
                expanded = (
                    _expand_legacy_stem_w(
                        arr,
                        tuple(int(d) for d in v_tmpl.shape),
                        is_priv_qcritic=cfg.is_priv_qcritic,
                        ckpt_is_actor=ckpt_is_actor,
                    )
                    if k == "stem.w"
                    else None
                )
                if expanded is None:
                    raise ValueError(
                        f"Shape mismatch for {rk!r}: got {arr.shape}, expected {v_tmpl.shape}"
                    )
                arr = expanded
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Non-finite optimizer tensor {rk!r} in {path}")
            res[k] = jnp.asarray(np.ascontiguousarray(arr, dtype=np.float32), dtype=jnp.float32)
        return res

    hb_loaded: ParamsDict | None = None
    if template.hyperball_r is not None:
        hb_loaded = {}
        for k, v_tmpl in template.hyperball_r.items():
            rk = f"hyperball_r.{k}"
            if rk not in raw:
                hb_loaded[k] = v_tmpl
                continue
            arr = raw[rk]
            if tuple(arr.shape) != tuple(v_tmpl.shape):
                if strict:
                    raise ValueError(
                        f"Shape mismatch for {rk!r}: got {arr.shape}, expected {v_tmpl.shape}"
                    )
                hb_loaded[k] = v_tmpl
                continue
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Non-finite optimizer tensor {rk!r} in {path}")
            hb_loaded[k] = jnp.asarray(
                np.ascontiguousarray(arr, dtype=np.float32), dtype=jnp.float32
            )

    gpa_z_loaded: ParamsDict | None = (
        _load_bucket("gpa_z", template.gpa_z, allow_all_missing=(not has_gpa_raw))
        if template.gpa_z is not None
        else None
    )

    opt = OptState(
        step=jnp.int32(step_val),
        muon_m=_load_bucket("muon_m", template.muon_m),
        adam_m=_load_bucket(
            "adam_m", template.adam_m, allow_missing_ra=(eff_pw and not has_ra_adam_raw)
        ),
        adam_v=_load_bucket(
            "adam_v", template.adam_v, allow_missing_ra=(eff_pw and not has_ra_adam_raw)
        ),
        hyperball_r=hb_loaded,
        gpa_z=gpa_z_loaded,
    )
    return jax.device_put(opt, device) if device is not None else opt
