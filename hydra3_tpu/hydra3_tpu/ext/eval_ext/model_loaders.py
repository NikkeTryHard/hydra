"""Hero/opponent model loaders, greedy JIT builders, and Epsilon flat layouts."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open as st_safe_open

from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V72,
    V72ModelConfig,
    infer_model_cfg_from_ckpt,
    supports_vertical_vmem_backbone,
)
from hydra3_tpu.eval_tpu import (
    EvalInferParams,
    eval_infer_params_to_dict,
    pack_eval_infer_params,
)
from hydra3_tpu.model import ParamsDict, forward_model
from hydra3_tpu.safetensors_io import init_model_params, load_safetensors_params


def _inspect_safetensors_header(
    ckpt_path: str | Path,
) -> tuple[list[str], dict[str, tuple[int, ...]], dict[str, str]]:
    """Read tensor keys, shapes, and `__metadata__` from a safetensors header without loading payloads."""
    with st_safe_open(str(ckpt_path), framework="numpy") as fh:
        keys = list(fh.keys())
        shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in keys}
        raw_meta = fh.metadata()
        metadata = dict(raw_meta) if raw_meta else {}
    return keys, shapes, metadata


def _resolve_v72_cfg_from_ckpt(
    ckpt_path: str,
    arch: str,
    *,
    wire_version: int = WIRE_VERSION_V72,
) -> V72ModelConfig:
    """Resolve full `V72ModelConfig` (preset, Event-GRU, 24-edge, BoardMix, cand_direct, S3) from ckpt."""
    wv_i = int(wire_version)
    if ckpt_path == "__synthetic__":
        eff_arch = "14m" if str(arch).strip().lower() == "auto" else str(arch)
        return V72ModelConfig.from_preset(eff_arch, wire_version=wv_i)
    keys, shapes, metadata = _inspect_safetensors_header(ckpt_path)
    wv_override = wv_i if wv_i != WIRE_VERSION_V72 else None
    return infer_model_cfg_from_ckpt(
        keys,
        shapes,
        preset=str(arch),
        is_priv_qcritic=False,
        wire_version=wv_override,
        metadata=metadata,
    )


def _apply_rec_loops_override(cfg_base: V72ModelConfig, cand_rec_loops: int) -> V72ModelConfig:
    """Apply optional `K_test` override AFTER loading checkpoint params with `K_train`."""
    k_req = int(cand_rec_loops)
    if k_req <= 0 or cfg_base.rec_core_len <= 0 or k_req == cfg_base.rec_loops:
        return cfg_base
    with_fn = getattr(cfg_base, "with_rec_loops", None)
    if callable(with_fn):
        return with_fn(k_req)
    return replace(cfg_base, rec_loops=k_req)


def _load_v72_infer_params(
    ckpt_path: str,
    arch: str,
    rkops: dict[str, Any],
    device: jax.Device,
    *,
    seed: int = 42,
    wire_version: int = WIRE_VERSION_V72,
    cfg_override: V72ModelConfig | None = None,
    cand_rec_loops: int = 0,
    pack_weights_jit: Any = None,
    pack_infer_jit: Any = None,
) -> tuple[V72ModelConfig, EvalInferParams]:
    ckpt_cfg = (
        cfg_override
        if cfg_override is not None
        else _resolve_v72_cfg_from_ckpt(ckpt_path, arch, wire_version=int(wire_version))
    )
    if ckpt_path == "__synthetic__":
        params: ParamsDict = init_model_params(ckpt_cfg, seed=seed)
    else:
        params = load_safetensors_params(ckpt_path, ckpt_cfg)
    cfg = _apply_rec_loops_override(ckpt_cfg, cand_rec_loops)
    sh = jax.sharding.SingleDeviceSharding(device)
    params_d = jax.device_put(params, sh)
    mega = rkops.get("rollout_mega_6l")
    use_mega = (
        mega is not None
        and hasattr(mega, "pack_weights")
        and supports_vertical_vmem_backbone(cfg)
        and cfg.enable_graph_bias
    )
    if use_mega:
        pw_fn = (
            pack_weights_jit
            if pack_weights_jit is not None
            else jax.jit(lambda p: mega.pack_weights(p, cfg))
        )
        stacked = pw_fn(params_d)
    else:
        stacked = None
    pi_fn = (
        pack_infer_jit
        if pack_infer_jit is not None
        else jax.jit(lambda p, sw: pack_eval_infer_params(p, cfg, sw))
    )
    inf = pi_fn(params_d, stacked)
    return cfg, inf


def _select_v72_greedy_action(
    logits_bk: jax.Array,
    desc_bk: jax.Array,
    lcs_i32: jax.Array,
    tok_3d: jax.Array,
    *,
    apply_agari_certified: bool = False,
) -> jax.Array:
    """Select greedy legal action index `[B]` i32 with optional RC-7 AgariOrder.CERTIFIED mask."""
    lc = lcs_i32.astype(jnp.int32)
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
    valid = slot_k < lc[:, None]
    lg_f32 = logits_bk.astype(jnp.float32)
    if (not apply_agari_certified) or int(tok_3d.shape[-1]) < 117:
        return jnp.argmax(jnp.where(valid, lg_f32, jnp.float32(-1.0e30)), axis=-1).astype(jnp.int32)
    from hydra3_tpu.search_opd_tpu import extract_public_turn_flags

    flags = extract_public_turn_flags(desc_bk, lc, tok_3d)
    raw_cb = flags.cert_bottom_mask & valid & (lc[:, None] >= 2)
    suppress_cb = raw_cb & jnp.any(valid & (~raw_cb), axis=-1, keepdims=True)
    act_ok = valid & (~suppress_cb)
    ct_ok = flags.cert_top_mask & valid
    has_ct = jnp.any(ct_ok, axis=-1, keepdims=True)
    eff_mask = jnp.where(has_ct, ct_ok, act_ok)
    return jnp.argmax(jnp.where(eff_mask, lg_f32, jnp.float32(-1.0e30)), axis=-1).astype(jnp.int32)


def _make_v72_greedy_jit(
    cfg: V72ModelConfig,
    rkops: dict[str, Any],
    *,
    apply_agari_certified: bool = False,
) -> Callable[..., jax.Array]:
    rkops_frozen = dict(rkops)
    use_cert = bool(apply_agari_certified)

    @jax.jit
    def _step(
        inf: EvalInferParams,
        tok_pad128_u16: jax.Array,
        ev_u32: jax.Array,
        el_i32: jax.Array,
        desc_bk: jax.Array,
        lcs_i32: jax.Array,
        tok_ext_u16: jax.Array | None = None,
        cand_feat_u16: jax.Array | None = None,
    ) -> jax.Array:
        tok_3d = tok_pad128_u16.reshape(-1, 39, 128) if tok_pad128_u16.ndim == 1 else tok_pad128_u16
        tok_ext_3d = (
            (
                tok_ext_u16.reshape(-1, 39, TOK_EXT_COLS_V73)
                if tok_ext_u16.ndim == 1
                else tok_ext_u16
            )
            if tok_ext_u16 is not None
            else None
        )
        cf_3d = (
            (
                cand_feat_u16.reshape(-1, 32, CAND_FEAT_COLS_V73)
                if cand_feat_u16.ndim == 1
                else cand_feat_u16
            )
            if cand_feat_u16 is not None
            else None
        )
        p_dict = eval_infer_params_to_dict(inf)
        logits = forward_model(
            p_dict,
            cfg,
            tok_3d,
            tokens_ext_bf16=tok_ext_3d,
            events_u32=ev_u32,
            event_lens=el_i32,
            desc_bk=desc_bk,
            cand_feat_bf16=cf_3d,
            legal_counts=lcs_i32,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=rkops_frozen,
        ).action_logits
        assert logits is not None
        return _select_v72_greedy_action(
            logits, desc_bk, lcs_i32, tok_3d, apply_agari_certified=use_cert
        )

    return _step


def _make_v72_greedy_with_logits_jit(
    cfg: V72ModelConfig,
    rkops: dict[str, Any],
    *,
    apply_agari_certified: bool = False,
) -> Callable[..., tuple[jax.Array, jax.Array]]:
    rkops_frozen = dict(rkops)
    use_cert = bool(apply_agari_certified)

    @jax.jit
    def _step(
        inf: EvalInferParams,
        tok_pad128_u16: jax.Array,
        ev_u32: jax.Array,
        el_i32: jax.Array,
        desc_bk: jax.Array,
        lcs_i32: jax.Array,
        tok_ext_u16: jax.Array | None = None,
        cand_feat_u16: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        tok_3d = tok_pad128_u16.reshape(-1, 39, 128) if tok_pad128_u16.ndim == 1 else tok_pad128_u16
        tok_ext_3d = (
            (
                tok_ext_u16.reshape(-1, 39, TOK_EXT_COLS_V73)
                if tok_ext_u16.ndim == 1
                else tok_ext_u16
            )
            if tok_ext_u16 is not None
            else None
        )
        cf_3d = (
            (
                cand_feat_u16.reshape(-1, 32, CAND_FEAT_COLS_V73)
                if cand_feat_u16.ndim == 1
                else cand_feat_u16
            )
            if cand_feat_u16 is not None
            else None
        )
        p_dict = eval_infer_params_to_dict(inf)
        logits = forward_model(
            p_dict,
            cfg,
            tok_3d,
            tokens_ext_bf16=tok_ext_3d,
            events_u32=ev_u32,
            event_lens=el_i32,
            desc_bk=desc_bk,
            cand_feat_bf16=cf_3d,
            legal_counts=lcs_i32,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=rkops_frozen,
        ).action_logits
        assert logits is not None
        lg_f32 = logits.astype(jnp.float32)
        best = _select_v72_greedy_action(
            lg_f32, desc_bk, lcs_i32, tok_3d, apply_agari_certified=use_cert
        )
        return best, lg_f32

    return _step


def _extract_best_idx(out: Any) -> jax.Array:
    """Normalize opponent forward output `(logits, best_idx)` or `logits` into `best_idx [B]`."""
    if isinstance(out, tuple):
        if len(out) >= 2 and out[1] is not None:
            return jnp.asarray(out[1], dtype=jnp.int32)
        return jnp.argmax(jnp.asarray(out[0], dtype=jnp.float32), axis=-1).astype(jnp.int32)
    arr = jnp.asarray(out)
    if arr.ndim == 1:
        return arr.astype(jnp.int32)
    return jnp.argmax(arr.astype(jnp.float32), axis=-1).astype(jnp.int32)


def _call_with_optional_precision(fn: Callable[..., Any], *args: Any, precision: str) -> Any:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, precision=precision)
    if "precision" in sig.parameters:
        return fn(*args, precision=precision)
    return fn(*args)


def _align128_elems(n: int) -> int:
    return (n + 127) & ~127


def _eps_flat_layout(
    bsz: int,
    max_ev: int,
    max_tr: int,
    max_act: int,
    rel_attr_only: bool,
) -> tuple[
    tuple[tuple[str, int, int, tuple[int, ...]], ...],
    int,
    tuple[tuple[str, int, int, tuple[int, ...]], ...],
    int,
    tuple[str, int, int, tuple[int, ...]],
    int,
]:
    """Exact 128-element-aligned flat 1D layout matching C++ `compute_eps_flat_layout`."""
    s_len = 39 + max_ev
    i32_specs: tuple[tuple[str, tuple[int, ...]], ...] = (
        ("round_cat", (bsz, 21)),
        ("seat_cat", (bsz, 4, 21)),
        ("tile_cat", (bsz, 34, 18)),
        ("event_cat", (bsz, max_ev, 12)),
        ("n_events", (bsz,)),
        ("trans_cat", (bsz, max_tr, 18)),
        ("trans_code", (bsz, max_tr, 39)),
        ("n_trans", (bsz,)),
        ("action_col", (bsz, max_act, 6)),
        ("n_actions", (bsz,)),
    )
    f32_specs: tuple[tuple[str, tuple[int, ...]], ...] = (
        ("round_scalar", (bsz, 1)),
        ("seat_scalar", (bsz, 4, 2)),
        ("event_scalar", (bsz, max_ev, 1)),
        ("trans_scalar", (bsz, max_tr, 6)),
        ("discard_exact", (bsz, max_tr, 8)),
        ("action_exact", (bsz, max_act, 10)),
        ("prior", (bsz, max_act)),
    )

    def _pack_slices(
        specs: tuple[tuple[str, tuple[int, ...]], ...],
    ) -> tuple[tuple[tuple[str, int, int, tuple[int, ...]], ...], int]:
        cur = 0
        out: list[tuple[str, int, int, tuple[int, ...]]] = []
        for name, shp in specs:
            numel = 1
            for dim in shp:
                numel *= dim
            out.append((name, cur, cur + numel, shp))
            cur += _align128_elems(numel)
        return tuple(out), cur

    i32_slices, total_i32 = _pack_slices(i32_specs)
    f32_slices, total_f32 = _pack_slices(f32_specs)
    if rel_attr_only:
        rel_name = "rel_attr"
        rel_shp: tuple[int, ...] = (bsz, s_len, 9)
        rel_numel = bsz * s_len * 9
    else:
        rel_name = "rel_codes"
        rel_shp = (bsz, s_len, s_len, 2)
        rel_numel = bsz * s_len * s_len * 2
    rel_slice = (rel_name, 0, rel_numel, rel_shp)
    total_i16 = _align128_elems(rel_numel)
    return i32_slices, total_i32, f32_slices, total_f32, rel_slice, total_i16


def _pack_eps_dict_to_flat(batch: dict[str, Any]) -> dict[str, Any]:
    """Pack a legacy 18-key Epsilon dict into 3 dtype-pure 128-aligned flat 1D NumPy arrays."""
    bsz = int(batch["round_cat"].shape[0])
    max_ev = int(batch["event_cat"].shape[1])
    max_tr = int(batch["trans_cat"].shape[1])
    max_act = int(batch["action_col"].shape[1])
    rel_attr_only = "rel_attr" in batch

    i32_slices, total_i32, f32_slices, total_f32, rel_slice, total_i16 = _eps_flat_layout(
        bsz, max_ev, max_tr, max_act, rel_attr_only
    )
    flat_i32 = np.zeros((total_i32,), dtype=np.int32)
    for name, s, e, _ in i32_slices:
        if e > s:
            flat_i32[s:e] = np.asarray(batch[name], dtype=np.int32).reshape(-1)
    flat_f32 = np.zeros((total_f32,), dtype=np.float32)
    for name, s, e, _ in f32_slices:
        if e > s:
            flat_f32[s:e] = np.asarray(batch[name], dtype=np.float32).reshape(-1)
    flat_i16 = np.zeros((total_i16,), dtype=np.int16)
    rel_name, rs, re, _ = rel_slice
    if re > rs:
        flat_i16[rs:re] = np.asarray(batch[rel_name], dtype=np.int16).reshape(-1)
    return {
        "flat_i32": flat_i32,
        "flat_f32": flat_f32,
        "flat_i16": flat_i16,
        "bsz": bsz,
        "max_ev": max_ev,
        "max_tr": max_tr,
        "max_act": max_act,
        "rel_attr_only": rel_attr_only,
    }


def _unpack_eps_flat(
    flat_i32: jax.Array,
    flat_f32: jax.Array,
    flat_i16: jax.Array,
    spec: tuple[int, int, int, int, bool],
) -> dict[str, jax.Array]:
    """Static-slice unpack of 3 flat 1D Epsilon device arrays back into the exact 18-key dict."""
    bsz, max_ev, max_tr, max_act, rel_attr_only = spec
    i32_slices, _, f32_slices, _, rel_slice, _ = _eps_flat_layout(
        bsz, max_ev, max_tr, max_act, rel_attr_only
    )
    out: dict[str, jax.Array] = {}
    for name, s, e, shp in i32_slices:
        out[name] = flat_i32[s:e].reshape(shp)
    for name, s, e, shp in f32_slices:
        out[name] = flat_f32[s:e].reshape(shp)
    rel_name, rs, re, rshp = rel_slice
    out[rel_name] = flat_i16[rs:re].reshape(rshp)
    return out
