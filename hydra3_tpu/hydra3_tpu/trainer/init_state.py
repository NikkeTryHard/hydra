"""Initial TrainState construction and state-view helpers."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..config import (
    V72ModelConfig,
)
from ..model import ParamsDict
from ..optim import (
    OptState,
    init_opt_state,
)
from ..s3_symmetry import (
    project_s3_equiv_params,
)
from ..safetensors_io import (
    CAND_TARGET_KEYS,
    READING_HEAD_KEYS,
    ensure_cand_target_params,
    ensure_reading_head_params,
    ensure_v73_wire_params,
    muon_slice_map,
    v73_wire_param_specs,
)
from .constants_sampling import (
    ACTOR_QPUB_KEYS,
    DRAW_CV37_KEYS,
    _fn_accepts_kwarg,
    ensure_actor_qpub_params,
    ensure_draw_cv37_params,
)
from .packets import TrainState


def _ensure_opt_reading_keys(opt: OptState, params: ParamsDict) -> OptState:
    """Zero-fill missing `reading.*` Region-B AdamW moments when warm-starting from 115-key opts."""
    missing = [k for k in READING_HEAD_KEYS if k in params and k not in opt.adam_m]
    if not missing:
        return opt
    am = dict(opt.adam_m)
    av = dict(opt.adam_v)
    for k in missing:
        am[k] = jnp.zeros_like(params[k], dtype=jnp.float32)
        av[k] = jnp.zeros_like(params[k], dtype=jnp.float32)
    return opt._replace(adam_m=am, adam_v=av)


def _ensure_opt_cand_target_keys(opt: OptState, params: ParamsDict) -> OptState:
    """Zero-fill missing `cand_target.*` Region-B AdamW moments when warm-starting."""
    missing = [k for k in CAND_TARGET_KEYS if k in params and k not in opt.adam_m]
    if not missing:
        return opt
    am = dict(opt.adam_m)
    av = dict(opt.adam_v)
    for k in missing:
        am[k] = jnp.zeros_like(params[k], dtype=jnp.float32)
        av[k] = jnp.zeros_like(params[k], dtype=jnp.float32)
    return opt._replace(adam_m=am, adam_v=av)


def _ensure_opt_extra_rb_keys(
    opt: OptState,
    params: ParamsDict,
    keys: tuple[str, ...],
) -> OptState:
    """Zero-fill missing Region-B AdamW moments (e.g. `scorer.*_q_pub_rank4`, `draw_cv37.*`)."""
    missing = [k for k in keys if k in params and k not in opt.adam_m]
    if not missing:
        return opt
    am = dict(opt.adam_m)
    av = dict(opt.adam_v)
    for k in missing:
        am[k] = jnp.zeros_like(params[k], dtype=jnp.float32)
        av[k] = jnp.zeros_like(params[k], dtype=jnp.float32)
    return opt._replace(adam_m=am, adam_v=av)


def _ensure_opt_v73_keys(
    opt: OptState,
    params: ParamsDict,
    cfg: V72ModelConfig,
    *,
    use_muon: bool = True,
    pion_warmup_adam: bool = False,
) -> OptState:
    """Zero-fill missing Stage S4 v7.3/v8 optimizer moments when upgrading a `wire_v6` `OptState`."""
    if not cfg.has_tok_ext:
        return opt
    slices = muon_slice_map(cfg) if use_muon else {}
    all_adam = (not use_muon) or bool(pion_warmup_adam)
    mm = dict(opt.muon_m)
    am = dict(opt.adam_m)
    av = dict(opt.adam_v)
    changed = False
    for k in tuple(v73_wire_param_specs(cfg).keys()):
        if k not in params:
            continue
        if k in slices and k not in mm:
            mm[k] = jnp.zeros_like(params[k], dtype=jnp.float32)
            changed = True
        if (all_adam or (k not in slices)) and (k not in am or k not in av):
            am[k] = jnp.zeros_like(params[k], dtype=jnp.float32)
            av[k] = jnp.zeros_like(params[k], dtype=jnp.float32)
            changed = True
    return opt._replace(muon_m=mm, adam_m=am, adam_v=av) if changed else opt


def make_initial_train_state(
    actor_params: ParamsDict,
    privq_params: ParamsDict,
    actor_cfg: V72ModelConfig,
    privq_cfg: V72ModelConfig,
    seed: int = 2026,
    device: jax.Device | None = None,
    *,
    use_muon: bool = True,
    enable_hyperball: bool = False,
    opt_mode: str = "muon",
    pion_warmup_adam: bool = False,
    actor_ema: ParamsDict | None = None,
    privq_ema: ParamsDict | None = None,
    actor_opt: OptState | None = None,
    privq_opt: OptState | None = None,
    ensure_reading_heads: bool = False,
    ensure_cand_target_head: bool = False,
    ensure_actor_qpub_head: bool = False,
    ensure_draw_cv37_head: bool = False,
    enable_smooth_gpa: bool = False,
    core_muon_lr_mult: float = 0.0,
) -> TrainState:
    """Create initial TrainState committed to `device` (supports separate EMA & opt_state resume)."""
    dev = device or jax.devices()[0]
    if actor_cfg.has_tok_ext:
        actor_params = ensure_v73_wire_params(actor_params, actor_cfg)
        if actor_ema is not None:
            actor_ema = ensure_v73_wire_params(actor_ema, actor_cfg)
    if privq_cfg.has_tok_ext:
        privq_params = ensure_v73_wire_params(privq_params, privq_cfg)
        if privq_ema is not None:
            privq_ema = ensure_v73_wire_params(privq_ema, privq_cfg)
    if ensure_reading_heads:
        actor_params = ensure_reading_head_params(actor_params, actor_cfg)
        if actor_ema is not None:
            actor_ema = ensure_reading_head_params(actor_ema, actor_cfg)
    if ensure_cand_target_head:
        actor_params = ensure_cand_target_params(actor_params, actor_cfg)
        if actor_ema is not None:
            actor_ema = ensure_cand_target_params(actor_ema, actor_cfg)
    if ensure_actor_qpub_head or getattr(actor_cfg, "enable_actor_q_pub_rank4", False):
        actor_params = ensure_actor_qpub_params(actor_params, actor_cfg)
        if actor_ema is not None:
            actor_ema = ensure_actor_qpub_params(actor_ema, actor_cfg)
    if ensure_draw_cv37_head or getattr(privq_cfg, "enable_draw_cv37_head", False):
        privq_params = ensure_draw_cv37_params(privq_params, privq_cfg, seed=seed + 37)
        if privq_ema is not None:
            privq_ema = ensure_draw_cv37_params(privq_ema, privq_cfg, seed=seed + 37)
    if actor_cfg.enable_s3_equiv:
        actor_params = project_s3_equiv_params(actor_params)
        if actor_ema is not None:
            actor_ema = project_s3_equiv_params(actor_ema)
    if privq_cfg.enable_s3_equiv:
        privq_params = project_s3_equiv_params(privq_params)
        if privq_ema is not None:
            privq_ema = project_s3_equiv_params(privq_ema)
    a_ema = jax.tree.map(jnp.copy, actor_ema if actor_ema is not None else actor_params)
    q_ema = jax.tree.map(jnp.copy, privq_ema if privq_ema is not None else privq_params)
    a_opt = (
        _ensure_opt_extra_rb_keys(
            _ensure_opt_v73_keys(
                _ensure_opt_cand_target_keys(
                    _ensure_opt_reading_keys(actor_opt, actor_params),
                    actor_params,
                ),
                actor_params,
                actor_cfg,
                use_muon=use_muon,
                pion_warmup_adam=pion_warmup_adam,
            ),
            actor_params,
            ACTOR_QPUB_KEYS,
        )
        if actor_opt is not None
        else init_opt_state(
            actor_params,
            actor_cfg,
            use_muon=use_muon,
            enable_hyperball=enable_hyperball,
            opt_mode=opt_mode,
            pion_warmup_adam=pion_warmup_adam,
            enable_smooth_gpa=enable_smooth_gpa,
            **(
                {"core_muon_lr_mult": float(core_muon_lr_mult)}
                if _fn_accepts_kwarg(init_opt_state, "core_muon_lr_mult")
                else {}
            ),
        )
    )
    if enable_smooth_gpa and a_opt.gpa_z is None:
        if enable_hyperball:
            raise ValueError("Smooth GPA incompatible with Soft-Hyperball")
        a_opt = a_opt._replace(
            gpa_z={k: jnp.array(v, dtype=jnp.float32, copy=True) for k, v in actor_params.items()}
        )
    q_opt = (
        _ensure_opt_extra_rb_keys(
            _ensure_opt_v73_keys(
                privq_opt,
                privq_params,
                privq_cfg,
                use_muon=use_muon,
                pion_warmup_adam=pion_warmup_adam,
            ),
            privq_params,
            DRAW_CV37_KEYS,
        )
        if privq_opt is not None
        else init_opt_state(
            privq_params,
            privq_cfg,
            use_muon=use_muon,
            enable_hyperball=enable_hyperball,
            opt_mode=opt_mode,
            pion_warmup_adam=pion_warmup_adam,
        )
    )
    state = TrainState(
        actor=jax.tree.map(jnp.copy, actor_params),
        actor_ema=a_ema,
        actor_opt=a_opt,
        privq=jax.tree.map(jnp.copy, privq_params),
        privq_ema=q_ema,
        privq_opt=q_opt,
        rng_key=jax.random.key(seed),
    )
    return jax.device_put(state, dev)


def _get_tok_pad128_u16(v: dict[str, Any]) -> np.ndarray:
    """Zero-copy `[B, 39, 128]` u16 view when exposed by C++ pool; padded fallback for mock pools."""
    arr = v.get("tok_pub_pad128_u16")
    if arr is not None:
        return arr
    raw = v["tok_pub_u16"]
    out = np.zeros((raw.shape[0], 39, 128), dtype=np.uint16)
    out[:, :, : raw.shape[2]] = raw
    return out


def _get_desc_bk_np(v: dict[str, Any]) -> np.ndarray:
    """Zero-copy `[B, 32, 16]` i8 view when exposed by C++ pool; vectorized fallback for mock pools."""
    arr = v.get("desc_bk")
    if arr is not None:
        return arr
    desc_c = v["desc_compact"]
    offs = np.asarray(v["cand_offsets"], dtype=np.int32)
    lcs = np.asarray(v["legal_counts"], dtype=np.int32)
    TC = max(desc_c.shape[0], 1)
    slot_k = np.arange(32, dtype=np.int32)[None, :]
    valid = slot_k < lcs[:, None]
    src = np.where(valid, np.minimum(offs[:, None] + slot_k, TC - 1), 0)
    out = np.where(valid[:, :, None], desc_c[src], np.int8(0))
    return out.astype(np.int8, copy=False)


def _views_to_packet_np(v: dict[str, Any]) -> tuple[np.ndarray, ...]:
    """Zero-copy full packet view assembly from 4 KiB-aligned MahCu nanobind CohortBuffers slabs."""
    base = (
        _get_tok_pad128_u16(v),
        v["priv_extra_u16"],
        v["events_u32"],
        np.asarray(v["event_lens"], dtype=np.int32),
        _get_desc_bk_np(v),
        v["desc_compact"],
        v["cand_game_id"],
        np.asarray(v["cand_offsets"], dtype=np.int32),
        np.asarray(v["legal_counts"], dtype=np.int32),
        v["b1_cd1_u8"],
        v["b2_wait_u64"].view(np.uint32).reshape(-1, 3, 2),
        v["b2_danger_u64"].view(np.uint32).reshape(-1, 3, 2),
        np.asarray(v["actor_seat"], dtype=np.int32),
    )
    if "tok_ext_u16" in v:
        base = base + (v["tok_ext_u16"],)
        if "cand_feat_u16" in v:
            base = base + (v["cand_feat_u16"],)
    return base


def _views_to_raw_step_np(v: dict[str, Any]) -> tuple[np.ndarray, ...]:
    """Zero-copy 10-field (+1 v8 / +2 v7.3) lean rollout step assembly."""
    base = (
        _get_tok_pad128_u16(v),
        v["priv_extra_u16"],
        v["events_u32"],
        np.asarray(v["event_lens"], dtype=np.int32),
        _get_desc_bk_np(v),
        np.asarray(v["legal_counts"], dtype=np.int32),
        v["b1_cd1_u8"],
        v["b2_wait_u64"].view(np.uint32).reshape(-1, 3, 2),
        v["b2_danger_u64"].view(np.uint32).reshape(-1, 3, 2),
        np.asarray(v["actor_seat"], dtype=np.int32),
    )
    if "tok_ext_u16" in v:
        base = base + (v["tok_ext_u16"],)
        if "cand_feat_u16" in v:
            base = base + (v["cand_feat_u16"],)
    return base


def _part_to_league_step_np(part: dict[str, Any], v: dict[str, Any]) -> tuple[Any, ...]:
    """Zero-copy Wave-8 host-partitioned league packet (preserves v7.3/v8 ext & cand_feat)."""
    base: tuple[Any, ...] = (
        part["maj_tok_pad128_u16"],
        part["maj_events_u32"],
        part["maj_event_lens"],
        part["maj_desc_bk"],
        part["maj_legal_counts"],
        part["min_tok_pad128_u16"],
        part["min_events_u32"],
        part["min_event_lens"],
        part["min_desc_bk"],
        part["min_legal_counts"],
        part["inv_slot"],
        part["use_minor_u8"],
        v["priv_extra_u16"],
        v["b1_cd1_u8"],
        v["b2_wait_u64"].view(np.uint32).reshape(-1, 3, 2),
        v["b2_danger_u64"].view(np.uint32).reshape(-1, 3, 2),
        np.asarray(v["actor_seat"], dtype=np.int32),
    )
    has_ext_part = ("maj_tok_ext_u16" in part) and ("min_tok_ext_u16" in part)
    has_cf_part = ("maj_cand_feat_u16" in part) and ("min_cand_feat_u16" in part)
    if has_ext_part:
        return base + (
            part["maj_tok_ext_u16"],
            part["maj_cand_feat_u16"] if has_cf_part else None,
            part["min_tok_ext_u16"],
            part["min_cand_feat_u16"] if has_cf_part else None,
        )
    return base


def _views_to_boot_np(
    v: dict[str, Any], *, include_desc: bool = False, packed_tok_pub: bool = False
) -> tuple[np.ndarray, ...]:
    if packed_tok_pub:
        base: tuple[np.ndarray, ...] = (
            v["tok_tile_u32"],
            v["tok_meta_u16"],
            v["priv_extra_u16"],
            v["events_u32"],
            np.asarray(v["event_lens"], dtype=np.int32),
            np.asarray(v["actor_seat"], dtype=np.int32),
        )
    else:
        base = (
            _get_tok_pad128_u16(v),
            v["priv_extra_u16"],
            v["events_u32"],
            np.asarray(v["event_lens"], dtype=np.int32),
            np.asarray(v["actor_seat"], dtype=np.int32),
        )
    if include_desc:
        return base + (_get_desc_bk_np(v), np.asarray(v["legal_counts"], dtype=np.int32))
    return base


def _extract_call_riichi_opp(v: dict[str, Any], Bc: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact pre-step call/riichi opportunity flags (O(1) C++ views when exposed, else desc_bk)."""
    c_u8 = v.get("call_opp_u8")
    r_u8 = v.get("riichi_opp_u8")
    if c_u8 is not None and r_u8 is not None:
        return c_u8, r_u8
    dbk = v.get("desc_bk")
    if dbk is not None:
        # Padded slots in desc_bk have kind == 0, which never matches 3 or 4..6!
        knd = dbk[:, :, 1]
        call_opp = ((knd >= 4) & (knd <= 6)).any(axis=1).view(np.uint8)
        riichi_opp = (knd == 3).any(axis=1).view(np.uint8)
        return call_opp, riichi_opp
    gid = v["cand_game_id"]
    knd = v["desc_compact"][:, 1]
    valid = gid < Bc
    call_opp = np.zeros((Bc,), dtype=np.uint8)
    riichi_opp = np.zeros((Bc,), dtype=np.uint8)
    cg = gid[valid & (knd >= 4) & (knd <= 6)]
    if cg.size:
        call_opp[cg] = 1
    rg = gid[valid & (knd == 3)]
    if rg.size:
        riichi_opp[rg] = 1
    return call_opp, riichi_opp
