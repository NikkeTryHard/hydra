"""End-to-end CPU unit tests & offline TPU v6e MLIR audit for wire_version=8 (v6_ext16).

Verifies the Python TPU stack integration against Wave-40A/42A's compiled `_mahcu_tpu_ext` ABI:
1. `V72ModelConfig.from_preset("5m_clean", wire_version=8)` properties, vertical VMEM support,
   exact `+4,096` (`256*16` `stem.w_ext`) parameter delta vs v6 (zero v7.3 scorer keys), and
   `TerminalVerifiedRing` / `opd_shard_specs` `wire_version=8` invariants (`max_events=72`).
2. Zero-init warm-start from a saved `wire_version=6` `5m_clean` checkpoint into `wire_version=8`
   (`strict=True`) with exact `0.0` step-0 logit, value, and belief deltas on live
   `_mahcu_tpu_ext.MahCuTpuPool(..., wire_version=8)` tensors containing non-zero `tok_ext_u16`,
   plus flat-slice unpacker checks (`max_events=72`, `has_ext=True`, `has_cf=False`).
3. Save & `infer_model_cfg_from_ckpt` round-trip proving `wire_version=8, max_events=72` is
   distinguished cleanly from `wire_version=7, max_events=96` (with and without metadata).
4. Non-zero `stem.w_ext` changes logits cleanly and preserves `S_3` 6-permutation suit
   equivariance (exact `0.0` on split-stem `_compute_stem_r0` and tight BF16 end-to-end parity
   across all 6 permutations on live `wire_version=8` tensors).
5. Offline TPU v6e (`TPU v6 lite`) `jax.export` MLIR lowering of `5m_clean` `wire_version=8`
   (`B=2048` train fwd+bwd and `B=512` rollout) succeeds cleanly with vertical VMEM kernels.
"""

from __future__ import annotations

# ruff: noqa: E402
import importlib
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_TABLES_DIR = str(_REPO_ROOT / "mahcu" / "assets")
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))
for _ext_dir in (_REPO_ROOT / "build" / "hydra3-tpu", _TPU_PKG_ROOT / "cpp" / "build"):
    if _ext_dir.is_dir() and str(_ext_dir) not in sys.path:
        sys.path.append(str(_ext_dir))

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    MAX_EVENTS_V8,
    MAX_EVENTS_V72,
    MAX_EVENTS_V73,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V8,
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    V72ModelConfig,
    V72RlConfig,
    infer_model_cfg_from_ckpt,
    supports_vertical_vmem_backbone,
)
from hydra3_tpu.eval_tpu import _flat_slice_max_events
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.model import ParamsDict, _compute_stem_r0, forward_model
from hydra3_tpu.opd_buffer import opd_shard_specs
from hydra3_tpu.s3_symmetry import (
    S3_NUM_PERMS,
    S3_TILE37_GATHER,
    permute_b1_cd1,
    permute_desc_bk,
    permute_events_u32,
    permute_tok_ext,
    permute_tok_pub,
    sanitize_tok_pub_s3,
)
from hydra3_tpu.safetensors_io import (
    compute_canary_logit_hash,
    count_params,
    expected_param_specs,
    init_model_params,
    load_safetensors_metadata,
    load_safetensors_params,
    muon_slice_map,
    save_safetensors_params,
)
from hydra3_tpu.tpu_buffers import TerminalVerifiedRing
from hydra3_tpu.trainer import _flat_raw_k_split_bounds, _flat_raw_k_v73_bf16_bounds
from jax import export, lax
from jax._src import mesh as jax_mesh
from safetensors import safe_open as st_safe_open


def _import_mext() -> Any:
    return importlib.import_module("_mahcu_tpu_ext")


def _max_abs(a: jax.Array | np.ndarray, b: jax.Array | np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32))))


def _collect_live_v6_v8_views(
    *,
    batch: int = 8,
    seed: int = 20260808,
    max_ticks: int = 48,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Step matched v6 and v8 C++ pools identically until v8 `tok_ext_u16` has non-zero features."""
    mext = _import_mext()
    assert int(mext.WIRE_VERSION_V8) == WIRE_VERSION_V8
    assert int(mext.MAX_EVENTS_V8) == MAX_EVENTS_V8
    assert int(mext.TOK_EXT_COLS_V8) == TOK_EXT_COLS_V8

    pool_v6 = mext.MahCuTpuPool(
        _TABLES_DIR, batch, 1, 2, seed, 0, 16, wire_version=WIRE_VERSION_V72
    )
    pool_v8 = mext.MahCuTpuPool(_TABLES_DIR, batch, 1, 2, seed, 0, 16, wire_version=WIRE_VERSION_V8)
    pool_v6.reset_cohort(0, True)
    pool_v8.reset_cohort(0, True)

    rng = np.random.default_rng(seed + 17)
    v6_sel: dict[str, Any] | None = None
    v8_sel: dict[str, Any] | None = None
    for _ in range(max_ticks):
        v6 = pool_v6.views(0)
        v8 = pool_v8.views(0)
        ext_nz = int(np.count_nonzero(v8["tok_ext_u16"]))
        has_choice = bool(np.any(np.asarray(v8["legal_counts"], dtype=np.int32) >= 2))
        if ext_nz > 0 and has_choice:
            v6_sel = {k: np.array(val, copy=True) for k, val in v6.items() if hasattr(val, "shape")}
            v8_sel = {k: np.array(val, copy=True) for k, val in v8.items() if hasattr(val, "shape")}
            break
        lcs = np.maximum(np.asarray(v6["legal_counts"], dtype=np.int32), 1)
        aids_bk = np.asarray(v6["cand_action_id_bk"], dtype=np.int32)
        pick_k = rng.integers(0, lcs, dtype=np.int32)
        acts = aids_bk[np.arange(batch, dtype=np.int32), pick_k].astype(np.int32)
        pool_v6.step_and_encode(0, acts, False, False)
        pool_v8.step_and_encode(0, acts, False, False)

    assert v6_sel is not None and v8_sel is not None, (
        "Failed to encounter non-zero wire_version=8 tok_ext_u16 within max_ticks"
    )
    return v6_sel, v8_sel


def test_1_config_params_and_buffers_v8() -> None:
    """Verify 5m_clean wire_version=8 config properties, +4,096 param delta, and buffer schemas."""
    cfg_v6 = V72ModelConfig.from_preset("5m_clean", wire_version=WIRE_VERSION_V72)
    cfg_v7 = V72ModelConfig.from_preset("5m_clean", wire_version=WIRE_VERSION_V73)
    cfg_v8 = V72ModelConfig.from_preset("5m_clean", wire_version=WIRE_VERSION_V8)

    assert cfg_v8.wire_version == 8
    assert cfg_v8.max_events == 72 and cfg_v8.default_max_events == 72
    assert cfg_v8.has_tok_ext is True and cfg_v8.tok_ext_cols == 16
    assert cfg_v8.has_cand_feat is False and cfg_v8.cand_feat_cols == 0
    assert cfg_v8.uses_v73_scorer is False and cfg_v8.is_v73_wire is False
    assert supports_vertical_vmem_backbone(cfg_v8) is True

    # Verify v6 and v7 remain 100% intact.
    assert cfg_v6.max_events == 72 and (not cfg_v6.has_tok_ext) and (not cfg_v6.has_cand_feat)
    assert cfg_v7.max_events == 96 and cfg_v7.has_tok_ext and cfg_v7.has_cand_feat
    assert cfg_v7.uses_v73_scorer is True and cfg_v7.is_v73_wire is True

    # Invalid wire version rejected.
    try:
        V72ModelConfig.from_preset("5m_clean", wire_version=9)
        raise AssertionError("wire_version=9 should raise ValueError")
    except ValueError:
        pass

    # Exact +256*16 = +4,096 params ONLY on Actor & PrivQ, zero v7.3 scorer keys, unchanged Region-A.
    for is_priv in (False, True):
        c6 = V72ModelConfig.from_preset("5m_clean", is_priv_qcritic=is_priv, wire_version=6)
        c8 = V72ModelConfig.from_preset("5m_clean", is_priv_qcritic=is_priv, wire_version=8)
        s6 = expected_param_specs(c6)
        s8 = expected_param_specs(c8)
        assert set(s8) - set(s6) == {"stem.w_ext"}
        assert set(s6) - set(s8) == set()
        assert s8["stem.w_ext"] == (256, 16)
        assert "scorer.w_hero_seat" not in s8
        assert "scorer.chi_geom_emb" not in s8
        assert "scorer.w_cand_feat" not in s8
        assert muon_slice_map(c8) == muon_slice_map(c6)

        p6 = init_model_params(c6, seed=42)
        p8 = init_model_params(c8, seed=42)
        assert count_params(p8) == count_params(p6) + 256 * 16
        assert float(jnp.max(jnp.abs(p8["stem.w_ext"]))) == 0.0

    # V72RlConfig, TerminalVerifiedRing, and OpdShardBuffer accept wire_version=8 with max_events=72.
    rl_v8 = V72RlConfig(wire_version=WIRE_VERSION_V8)
    assert rl_v8.wire_version == 8
    tv = TerminalVerifiedRing(
        1, 8, np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32), capacity=256, wire_version=8
    )
    assert tv.max_events == MAX_EVENTS_V8 == 72
    assert tv.has_tok_ext is True and tv.has_cand_feat is False
    assert tv.v_tok_ext is not None and tv.v_ch_cf is None
    assert tv.v_events.shape == (256, 72)

    opd_keys, opd_specs = opd_shard_specs(WIRE_VERSION_V8)
    assert "tok_ext_u16" in opd_keys and "cand_feat_u16" not in opd_keys
    assert opd_specs["events_u32"][0] == (72,)
    assert opd_specs["tok_ext_u16"][0] == (SEQ_LEN, TOK_EXT_COLS_V8)
    print("[PASS] Test 1: 5m_clean wire_version=8 config, +4,096 param delta, and buffer schemas")


def test_2_warmstart_v6_to_v8_exact_zero_delta_live_pool() -> None:
    """Save v6 5m_clean ckpt, strict warm-start into v8, prove EXACT 0.0 delta on live pool."""
    cfg_v6 = V72ModelConfig.from_preset("5m_clean", wire_version=WIRE_VERSION_V72)
    cfg_v8 = V72ModelConfig.from_preset("5m_clean", wire_version=WIRE_VERSION_V8)
    p_v6 = init_model_params(cfg_v6, seed=77)

    v6, v8 = _collect_live_v6_v8_views(batch=8, seed=20260808)
    assert "tok_ext_u16" in v8 and "cand_feat_u16" not in v8
    assert v6["events_u32"].shape == (8, MAX_EVENTS_V72)
    assert v8["events_u32"].shape == (8, MAX_EVENTS_V8)
    assert np.array_equal(v6["tok_pub_u16"], v8["tok_pub_u16"])
    assert np.array_equal(v6["events_u32"], v8["events_u32"])
    assert int(np.count_nonzero(v8["tok_ext_u16"])) > 0

    # Verify flat slice helpers on wire_version=8 report max_events=72, has_ext=True, has_cf=False.
    mext = _import_mext()
    rk_sl = mext.flat_raw_k_slices(4, 8, wire_version=WIRE_VERSION_V8)
    assert _flat_slice_max_events(rk_sl, wire_version=WIRE_VERSION_V8) == 72
    has_ext, _, n_ext_bf, has_cf, _, n_cf_bf = _flat_raw_k_v73_bf16_bounds(rk_sl, 32)
    assert has_ext is True and n_ext_bf == 32 * SEQ_LEN * TOK_EXT_COLS_V8
    assert has_cf is False and n_cf_bf == 0
    can_split, *_ = _flat_raw_k_split_bounds(rk_sl, 32)
    assert can_split is True

    with tempfile.TemporaryDirectory() as tmpd:
        ckpt_v6 = Path(tmpd) / "actor_v6.safetensors"
        save_safetensors_params(ckpt_v6, p_v6, cfg=cfg_v6)
        p_v8_ws = load_safetensors_params(ckpt_v6, cfg_v8, strict=True)

    assert "stem.w_ext" in p_v8_ws
    assert float(jnp.max(jnp.abs(p_v8_ws["stem.w_ext"]))) == 0.0

    tok_u16 = jnp.asarray(v8["tok_pub_pad128_u16"])
    ext_u16 = jnp.asarray(v8["tok_ext_u16"])
    ev_u32 = jnp.asarray(v8["events_u32"])
    el_i32 = jnp.asarray(v8["event_lens"], dtype=jnp.int32)
    dbk_i8 = jnp.asarray(v8["desc_bk"])
    lc_i32 = jnp.asarray(v8["legal_counts"], dtype=jnp.int32)

    out_v6 = forward_model(
        p_v6,
        cfg_v6,
        tok_u16,
        events_u32=ev_u32,
        event_lens=el_i32,
        desc_bk=dbk_i8,
        legal_counts=lc_i32,
        return_dense_bk=True,
        skip_value_head=False,
        skip_belief_heads=False,
        kernel_ops={},
    )
    out_v8 = forward_model(
        p_v8_ws,
        cfg_v8,
        tok_u16,
        tokens_ext_bf16=ext_u16,
        events_u32=ev_u32,
        event_lens=el_i32,
        desc_bk=dbk_i8,
        legal_counts=lc_i32,
        return_dense_bk=True,
        skip_value_head=False,
        skip_belief_heads=False,
        kernel_ops={},
    )
    assert out_v6.action_logits is not None and out_v8.action_logits is not None
    assert out_v6.rank4_logits is not None and out_v8.rank4_logits is not None
    assert out_v6.hlgauss_logits is not None and out_v8.hlgauss_logits is not None
    assert out_v6.b1_logits is not None and out_v8.b1_logits is not None
    assert out_v6.b2_wait_logits is not None and out_v8.b2_wait_logits is not None
    assert out_v6.b2_danger_logits is not None and out_v8.b2_danger_logits is not None

    assert _max_abs(out_v6.action_logits, out_v8.action_logits) == 0.0
    assert _max_abs(out_v6.rank4_logits, out_v8.rank4_logits) == 0.0
    assert _max_abs(out_v6.hlgauss_logits, out_v8.hlgauss_logits) == 0.0
    assert _max_abs(out_v6.b1_logits, out_v8.b1_logits) == 0.0
    assert _max_abs(out_v6.b2_wait_logits, out_v8.b2_wait_logits) == 0.0
    assert _max_abs(out_v6.b2_danger_logits, out_v8.b2_danger_logits) == 0.0
    assert compute_canary_logit_hash(p_v6, cfg_v6) == compute_canary_logit_hash(p_v8_ws, cfg_v8)
    print(
        "[PASS] Test 2: v6 -> v8 strict=True warm-start exact 0.0 logit/value/belief delta "
        "on live MahCuTpuPool(wire_version=8) with non-zero tok_ext_u16"
    )


def test_3_save_and_infer_wire_v8_ckpt() -> None:
    """Save wire_version=8 ckpt & verify infer_model_cfg_from_ckpt returns v8/72 (never v7/96)."""
    cfg_v8 = V72ModelConfig.from_preset("5m_clean", wire_version=WIRE_VERSION_V8)
    cfg_v7 = V72ModelConfig.from_preset("5m_clean", wire_version=WIRE_VERSION_V73)
    p_v8 = init_model_params(cfg_v8, seed=88, zero_init_v73=False)
    p_v7 = init_model_params(cfg_v7, seed=88, zero_init_v73=False)

    with tempfile.TemporaryDirectory() as tmpd:
        ckpt_v8 = Path(tmpd) / "actor_v8.safetensors"
        ckpt_v8_nocfg = Path(tmpd) / "actor_v8_nocfg.safetensors"
        ckpt_v7 = Path(tmpd) / "actor_v7.safetensors"

        save_safetensors_params(ckpt_v8, p_v8, cfg=cfg_v8)
        save_safetensors_params(ckpt_v8_nocfg, p_v8, cfg=None)
        save_safetensors_params(ckpt_v7, p_v7, cfg=cfg_v7)

        meta_v8 = load_safetensors_metadata(ckpt_v8)
        assert meta_v8["wire_version"] == "8"
        assert meta_v8["max_events"] == "72"

        meta_v8_nocfg = load_safetensors_metadata(ckpt_v8_nocfg)
        assert meta_v8_nocfg["wire_version"] == "8"
        assert meta_v8_nocfg["max_events"] == "72"

        with st_safe_open(str(ckpt_v8), framework="numpy") as fh:
            keys_v8 = list(fh.keys())
            shapes_v8 = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in keys_v8}

        inf_with_meta = infer_model_cfg_from_ckpt(keys_v8, shapes_v8, metadata=meta_v8)
        assert inf_with_meta.preset == "5m_clean"
        assert inf_with_meta.wire_version == WIRE_VERSION_V8
        assert inf_with_meta.max_events == MAX_EVENTS_V8 == 72
        assert inf_with_meta.has_tok_ext is True and inf_with_meta.has_cand_feat is False

        inf_no_meta = infer_model_cfg_from_ckpt(keys_v8, shapes_v8, metadata=None)
        assert inf_no_meta.wire_version == WIRE_VERSION_V8
        assert inf_no_meta.max_events == MAX_EVENTS_V8 == 72

        reloaded = load_safetensors_params(ckpt_v8, inf_with_meta, strict=True)
        assert _max_abs(reloaded["stem.w_ext"], p_v8["stem.w_ext"]) == 0.0

        # Ensure wire_version=7 checkpoints still infer wire_version=7, max_events=96.
        meta_v7 = load_safetensors_metadata(ckpt_v7)
        with st_safe_open(str(ckpt_v7), framework="numpy") as fh:
            keys_v7 = list(fh.keys())
            shapes_v7 = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in keys_v7}
        inf_v7 = infer_model_cfg_from_ckpt(keys_v7, shapes_v7, metadata=meta_v7)
        assert inf_v7.wire_version == WIRE_VERSION_V73 and inf_v7.max_events == MAX_EVENTS_V73 == 96
        inf_v7_nometa = infer_model_cfg_from_ckpt(keys_v7, shapes_v7, metadata=None)
        assert inf_v7_nometa.wire_version == WIRE_VERSION_V73 and inf_v7_nometa.max_events == 96
    print("[PASS] Test 3: Save & infer_model_cfg_from_ckpt distinguishes v8/72 vs v7/96 cleanly")


def test_4_nonzero_w_ext_and_s3_equivariance_v8() -> None:
    """Prove non-zero stem.w_ext changes logits cleanly and preserves S_3 suit equivariance."""
    cfg_s3 = V72ModelConfig.from_preset(
        "5m_clean", wire_version=WIRE_VERSION_V8, enable_s3_equiv=True
    )
    p_s3 = init_model_params(cfg_s3, seed=123, zero_init_v73=False)
    assert float(jnp.max(jnp.abs(p_s3["stem.w_ext"]))) > 0.0

    _, v8 = _collect_live_v6_v8_views(batch=8, seed=20260808)
    tok_u16 = jnp.asarray(v8["tok_pub_pad128_u16"])
    ext_u16 = jnp.asarray(v8["tok_ext_u16"])
    ev_u32 = jnp.asarray(v8["events_u32"])
    el_i32 = jnp.asarray(v8["event_lens"], dtype=jnp.int32)
    dbk_i8 = jnp.asarray(v8["desc_bk"])
    lc_i32 = jnp.asarray(v8["legal_counts"], dtype=jnp.int32)

    # 4a. Non-zero stem.w_ext changes logits cleanly vs zeroed stem.w_ext.
    p_zero_ext = {**p_s3, "stem.w_ext": jnp.zeros_like(p_s3["stem.w_ext"])}
    out_nz = forward_model(
        p_s3,
        cfg_s3,
        tok_u16,
        tokens_ext_bf16=ext_u16,
        events_u32=ev_u32,
        event_lens=el_i32,
        desc_bk=dbk_i8,
        legal_counts=lc_i32,
        return_dense_bk=True,
        skip_value_head=False,
        skip_belief_heads=False,
        kernel_ops={},
    )
    out_z = forward_model(
        p_zero_ext,
        cfg_s3,
        tok_u16,
        tokens_ext_bf16=ext_u16,
        events_u32=ev_u32,
        event_lens=el_i32,
        desc_bk=dbk_i8,
        legal_counts=lc_i32,
        return_dense_bk=True,
        skip_value_head=False,
        skip_belief_heads=False,
        kernel_ops={},
    )
    assert out_nz.action_logits is not None and out_z.action_logits is not None
    assert bool(jnp.all(jnp.isfinite(out_nz.action_logits)))
    delta_ext = _max_abs(out_nz.action_logits, out_z.action_logits)
    assert delta_ext > 1.0e-4, f"Non-zero stem.w_ext failed to change logits (delta={delta_ext})"

    # 4b. Exact 0.0 S_3 6-permutation suit equivariance on the split stem (tok_pub + tok_ext).
    tok_bf0 = sanitize_tok_pub_s3(lax.bitcast_convert_type(tok_u16, jnp.bfloat16))
    ext_bf0 = lax.bitcast_convert_type(ext_u16, jnp.bfloat16)
    r0_base = _compute_stem_r0(p_s3, cfg_s3, tok_bf0, None, tokens_ext_bf16=ext_bf0)
    for perm_id in range(S3_NUM_PERMS):
        tok_p_bf = sanitize_tok_pub_s3(
            lax.bitcast_convert_type(
                permute_tok_pub(tok_u16, perm_id, preserve_green_mask=True), jnp.bfloat16
            )
        )
        ext_p_bf = lax.bitcast_convert_type(permute_tok_ext(ext_u16, perm_id), jnp.bfloat16)
        r0_p = _compute_stem_r0(p_s3, cfg_s3, tok_p_bf, None, tokens_ext_bf16=ext_p_bf)
        stem_diff = _max_abs(r0_p, permute_tok_ext(r0_base, perm_id))
        assert stem_diff == 0.0, f"Split-stem S_3 equivariance broke at perm={perm_id}: {stem_diff}"

    # 4c. End-to-end 6-layer 5m_clean S_3 6-permutation suit equivariance with non-zero stem.w_ext.
    assert (
        out_nz.rank4_logits is not None
        and out_nz.hlgauss_logits is not None
        and out_nz.b1_logits is not None
        and out_nz.b2_wait_logits is not None
        and out_nz.b2_danger_logits is not None
    )
    max_e2e_logit_diff = 0.0
    for perm_id in range(S3_NUM_PERMS):
        out_p = forward_model(
            p_s3,
            cfg_s3,
            permute_tok_pub(tok_u16, perm_id, preserve_green_mask=True),
            tokens_ext_bf16=permute_tok_ext(ext_u16, perm_id),
            events_u32=permute_events_u32(ev_u32, perm_id),
            event_lens=el_i32,
            desc_bk=permute_desc_bk(dbk_i8, perm_id),
            legal_counts=lc_i32,
            return_dense_bk=True,
            skip_value_head=False,
            skip_belief_heads=False,
            kernel_ops={},
        )
        assert (
            out_p.action_logits is not None
            and out_p.rank4_logits is not None
            and out_p.hlgauss_logits is not None
            and out_p.b1_logits is not None
            and out_p.b2_wait_logits is not None
            and out_p.b2_danger_logits is not None
        )
        d_act = _max_abs(out_nz.action_logits, out_p.action_logits)
        d_rk4 = _max_abs(out_nz.rank4_logits, out_p.rank4_logits)
        d_hlg = _max_abs(out_nz.hlgauss_logits, out_p.hlgauss_logits)
        d_b1 = _max_abs(permute_b1_cd1(out_nz.b1_logits, perm_id), out_p.b1_logits)
        g34 = jnp.asarray(S3_TILE37_GATHER[perm_id, :34], dtype=jnp.int32)
        d_b2w = _max_abs(jnp.take(out_nz.b2_wait_logits, g34, axis=-1), out_p.b2_wait_logits)
        d_b2d = _max_abs(jnp.take(out_nz.b2_danger_logits, g34, axis=-1), out_p.b2_danger_logits)
        max_e2e_logit_diff = max(max_e2e_logit_diff, d_act)
        if perm_id == 0:
            assert (
                d_act == 0.0
                and d_rk4 == 0.0
                and d_hlg == 0.0
                and d_b1 == 0.0
                and d_b2w == 0.0
                and d_b2d == 0.0
            )
        else:
            assert d_act < 3.0e-2, f"perm={perm_id} action_logits S_3 diff={d_act}"
            assert d_rk4 < 3.0e-2, f"perm={perm_id} rank4_logits S_3 diff={d_rk4}"
            assert d_hlg < 3.0e-2, f"perm={perm_id} hlgauss_logits S_3 diff={d_hlg}"
            assert d_b1 < 4.0e-2, f"perm={perm_id} b1_logits S_3 diff={d_b1}"
            assert d_b2w < 4.0e-2, f"perm={perm_id} b2_wait_logits S_3 diff={d_b2w}"
            assert d_b2d < 4.0e-2, f"perm={perm_id} b2_danger_logits S_3 diff={d_b2d}"
    print(
        f"[PASS] Test 4: Non-zero stem.w_ext delta={delta_ext:.4f}, "
        f"split-stem S_3 diff=0.0, e2e 6-perm max action diff={max_e2e_logit_diff:.5f}"
    )


def test_5_offline_tpu_v6e_mlir_export_v8() -> None:
    """Offline TPU v6e MLIR export of 5m_clean wire_version=8 (B=2048 train fwd+bwd & B=512 ro)."""
    cfg_v8 = V72ModelConfig.from_preset("5m_clean", wire_version=WIRE_VERSION_V8)
    specs_v8 = expected_param_specs(cfg_v8)
    dev_tpu = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev_tpu
    )
    tr_ops_tpu, ro_ops_tpu = make_kernel_ops("tier2", interpret=False)
    mega_tpu = ro_ops_tpu["rollout_mega_6l"]

    def _s(shape: tuple[int, ...], dt: Any) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(shape, dt)

    def _tsds(tree: Any) -> Any:
        return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), tree)

    p_s = {k: _s(sh, jnp.float32) for k, sh in specs_v8.items()}
    sw_ro = jax.eval_shape(lambda p: mega_tpu.pack_weights(p, cfg_v8), p_s)
    p_ro_s = {**p_s, "_stacked_rollout_w": _tsds(sw_ro)}

    tok_2048 = _s((2048, SEQ_LEN, PUBLIC_WIRE_WIDTH), jnp.uint16)
    ext_2048 = _s((2048, SEQ_LEN, TOK_EXT_COLS_V8), jnp.uint16)
    ev_2048 = _s((2048, MAX_EVENTS_V8), jnp.uint32)
    el_2048 = _s((2048,), jnp.int32)
    dbk_2048 = _s((2048, 32, 16), jnp.int8)
    lc_2048 = _s((2048,), jnp.int32)
    u4_s = _s((4,), jnp.float32)

    tok_512 = _s((512, SEQ_LEN, PUBLIC_WIRE_WIDTH), jnp.uint16)
    ext_512 = _s((512, SEQ_LEN, TOK_EXT_COLS_V8), jnp.uint16)
    ev_512 = _s((512, MAX_EVENTS_V8), jnp.uint32)
    el_512 = _s((512,), jnp.int32)
    dbk_512 = _s((512, 32, 16), jnp.int8)
    lc_512 = _s((512,), jnp.int32)

    def _train_fb_2048(
        p: ParamsDict,
        tok: jax.Array,
        ext: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        dbk: jax.Array,
        lc: jax.Array,
        u4_a: jax.Array,
    ) -> ParamsDict:
        def _loss(pp: ParamsDict) -> jax.Array:
            out = forward_model(
                pp,
                cfg_v8,
                tok,
                tokens_ext_bf16=ext,
                events_u32=ev,
                event_lens=el,
                desc_bk=dbk,
                legal_counts=lc,
                return_dense_bk=True,
                u4=u4_a,
                kernel_ops=tr_ops_tpu,
            )
            assert (
                out.action_logits is not None
                and out.rank4_logits is not None
                and out.hlgauss_logits is not None
                and out.b1_logits is not None
                and out.b2_wait_logits is not None
                and out.b2_danger_logits is not None
            )
            return (
                jnp.mean(out.action_logits)
                + jnp.mean(out.rank4_logits)
                + jnp.mean(out.hlgauss_logits)
                + 0.25 * jnp.mean(out.b1_logits)
                + 0.25 * jnp.mean(out.b2_wait_logits)
                + 0.25 * jnp.mean(out.b2_danger_logits)
            )

        return jax.grad(_loss)(p)

    def _rollout_512(
        p: ParamsDict,
        tok: jax.Array,
        ext: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        dbk: jax.Array,
        lc: jax.Array,
    ) -> jax.Array:
        out = forward_model(
            p,
            cfg_v8,
            tok,
            tokens_ext_bf16=ext,
            events_u32=ev,
            event_lens=el,
            desc_bk=dbk,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=ro_ops_tpu,
        )
        assert out.action_logits is not None
        return out.action_logits

    with jax.sharding.use_abstract_mesh(mesh):
        mlir_tr = export.export(jax.jit(_train_fb_2048), platforms=("tpu",))(
            p_s, tok_2048, ext_2048, ev_2048, el_2048, dbk_2048, lc_2048, u4_s
        ).mlir_module()
        mlir_ro = export.export(jax.jit(_rollout_512), platforms=("tpu",))(
            p_ro_s, tok_512, ext_512, ev_512, el_512, dbk_512, lc_512
        ).mlir_module()

    assert len(mlir_tr) > 1000
    assert "stablehlo.custom_call @tpu_custom_call" in mlir_tr
    assert "hydra_bvt_noar_d6_1x6_fwd" in mlir_tr
    for stg in range(2):
        assert f"hydra_bvt_noar_d6_2x3_s{stg}_dual512_bwd" in mlir_tr
    assert len(mlir_ro) > 1000
    assert "stablehlo.custom_call @tpu_custom_call" in mlir_ro
    # W=256 D=6 AR=False uses the single fused 1x6L rollout kernel (`hydra_rollout_noar_d6_1x6`).
    assert "hydra_rollout_noar_d6_1x6" in mlir_ro
    print(
        f"[PASS] Test 5: Offline TPU v6e 5m_clean wire_version=8 MLIR export "
        f"(train_fb_2048={len(mlir_tr):,}B, rollout_512={len(mlir_ro):,}B)"
    )


def main() -> None:
    test_1_config_params_and_buffers_v8()
    test_2_warmstart_v6_to_v8_exact_zero_delta_live_pool()
    test_3_save_and_infer_wire_v8_ckpt()
    test_4_nonzero_w_ext_and_s3_equivariance_v8()
    test_5_offline_tpu_v6e_mlir_export_v8()
    print("ALL WIRE_VERSION=8 (v6_ext16) TESTS PASSED!")


if __name__ == "__main__":
    main()
