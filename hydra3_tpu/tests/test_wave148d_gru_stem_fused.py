"""Wave-148D (Option 2C) Verification: Single-Kernel Fused `Event-GRU + Bit-Packed Stem`.

Verifies Option 2C (`event_gru_stem_packed_vmem.py`) end-to-end:
1. `supports_event_gru_stem_packed(...)` guards (`fp32_matmul`, `B % 512`, `W % 128`, `k_pub`,
   `align_sb`, `T in {72, 96, 112}`, VMEM <= 78 MiB), hard runtime `ValueError` checks, exact
   physical VMEM audit (`<= 28 RO / 37 TRN / 55 BWD MiB`), AND offline `TPU v6 lite` Mosaic MLIR
   exports (verifying `0` `stablehlo.scatter`/`gather`/`dynamic_slice`, zero illegal `i1`, and
   single-pass BWD static `tpu.transpose <= 58`).
2. `B=512` (`n_b=1`) real Pallas `interpret=True` parity vs unfused Pallas (`event_gru_fused_vmem`
   -> `stem_pack_3g_packed_vmem`) & exact BF16 reference across: active skewed events (exact
   `_pack_scatter_meta_n` bitfields incl. `kind=9` DoraReveal & `tile37=34..37`), all-zero events,
   `no_dama` (skipped `scf.if`), `bfloat16` params, `align_sb=1`, and `W=384 + priv + ext + S3`.
3. `B=1024` (`n_b=2`) straddling `carry_r0` boundary `SB 170 = [g510, g511 | g512]`, empty tile 0
   -> active tile 1, partial `SB 341 = [g1023, 0, 0]` + tail zeros, and `retro_residual=True`
   across all 3 `t_chunks` (`1..72`).
4. `B=1536` (`n_b=3`) all 3 tile phases `bi % 3 in {0, 1, 2}` (`SB 170` & `SB 341`, exact `512`
   SBs, `0` tail zeros), including `0 -> 0 -> active` and `active -> 0 -> active` with
   `retro_event_pool=True`.

Set `WAVE148D_FULL_CPU=1` to include extended multi-shape CPU suites (`bf16` params, `align_sb=1`,
`W=384+priv+ext`, `B=1024` carry+`retro_residual`, `B=1536` all 3 phases); set
`WAVE148D_DETECT_RACES=1` for `detect_races=True` and `WAVE148D_PALLAS_REF=1` for direct unfused
Pallas stem reference (`0-ULP`).
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi/jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_ENABLE_XLA_CACHES", "all")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from hydra3_tpu.config import SEQ_LEN, V72ModelConfig  # noqa: E402
from hydra3_tpu.kernels import event_gru_stem_packed_vmem as fused_mod  # noqa: E402
from hydra3_tpu.kernels.event_gru_stem_packed_vmem import (  # noqa: E402
    estimate_event_gru_stem_packed_vmem_mib,
    event_gru_stem_packed_vmem,
    supports_event_gru_stem_packed,
)
from hydra3_tpu.kernels.event_gru_vmem import event_gru_fused_vmem  # noqa: E402
from hydra3_tpu.kernels.stem_pack_3g_packed_vmem import (  # noqa: E402
    TOK_META_ROWS,
    TOK_TILE_U32_COLS,
    stem_pack_3g_packed_vmem,
    unpack_tok_pub_packed_jax,
)
from hydra3_tpu.model import event_gru_forward  # noqa: E402
from jax import export, lax  # noqa: E402
from jax._src import mesh as jax_mesh  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402
from jax.sharding import AbstractMesh, AxisType  # noqa: E402

_JIT_CACHE: dict[tuple[Any, ...], tuple[Any, Any]] = {}


def _detect_races_enabled() -> bool:
    return os.environ.get("WAVE148D_DETECT_RACES", "0").strip().lower() in ("1", "true", "yes")


def _pallas_stem_ref_enabled() -> bool:
    return os.environ.get("WAVE148D_PALLAS_REF", "0").strip().lower() in ("1", "true", "yes")


def _full_cpu_enabled() -> bool:
    return os.environ.get("WAVE148D_FULL_CPU", "0").strip().lower() in ("1", "true", "yes")


def _f32(x: jax.Array) -> jax.Array:
    return x.astype(jnp.float32)


def _bf16_ste(x: jax.Array) -> jax.Array:
    """Quantize to bf16 in FWD (matching VMEM/MXU casts) with exact f32 identity VJP."""
    xf = x.astype(jnp.float32)
    return xf + lax.stop_gradient(xf.astype(jnp.bfloat16).astype(jnp.float32) - xf)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.linalg.norm(af - bf) / (np.linalg.norm(bf) + 1e-8))


def _phys_bytes(shape: tuple[int, ...], elem_bytes: int) -> int:
    if len(shape) == 1:
        return 8 * (((shape[0] + 127) // 128) * 128) * elem_bytes
    lead = 1
    for d in shape[:-2]:
        lead *= d
    r = ((shape[-2] + 7) // 8) * 8
    c = ((shape[-1] + 127) // 128) * 128
    return lead * r * c * elem_bytes


def _walk_pallas_calls(closed_jaxpr: Any) -> list[Any]:
    found: list[Any] = []

    def _visit(jaxpr: Any) -> None:
        for eq in jaxpr.eqns:
            if eq.primitive.name == "pallas_call":
                found.append(eq)
            for v in eq.params.values():
                if hasattr(v, "jaxpr") and hasattr(v.jaxpr, "eqns"):
                    _visit(v.jaxpr)
                elif hasattr(v, "eqns"):
                    _visit(v)
                elif isinstance(v, (tuple, list)):
                    for item in v:
                        if hasattr(item, "jaxpr") and hasattr(item.jaxpr, "eqns"):
                            _visit(item.jaxpr)
                        elif hasattr(item, "eqns"):
                            _visit(item)

    _visit(closed_jaxpr.jaxpr)
    return found


def _compute_vmem_mib(eqn: Any) -> dict[str, Any]:
    gm = eqn.params["grid_mapping"]
    cp = eqn.params.get("compiler_params")
    name = eqn.params.get("name", "<unnamed>")
    jaxpr = eqn.params["jaxpr"]

    def _is_non_vmem(aval: Any) -> bool:
        if not hasattr(aval.dtype, "itemsize"):
            return True
        ms = getattr(aval, "memory_space", None)
        return ms in (pltpu.HBM, pltpu.SMEM) or str(ms).lower() in ("hbm", "smem", "semaphore")

    def _is_grid_varying(bm: Any) -> bool:
        im = getattr(bm, "index_map_jaxpr", None)
        if im is None:
            return False
        im_j = getattr(im, "jaxpr", im)
        used = [v for e in im_j.eqns for v in e.invars] + list(im_j.outvars)
        return any(any(iv is u for u in used) for iv in im_j.invars)

    n_in = int(gm.num_inputs)
    n_out = int(gm.num_outputs)
    n_s = int(gm.num_index_operands)
    avals = [v.aval for v in jaxpr.invars[n_s:]]
    in_avals = avals[:n_in]
    out_avals = avals[n_in : n_in + n_out]
    scr_avals = avals[n_in + n_out :]

    total_phys = 0
    total_log = 0
    for idx, aval in enumerate(in_avals):
        if not _is_non_vmem(aval):
            sh = tuple(int(d) for d in aval.shape)
            eb = int(aval.dtype.itemsize)
            mult = 2 if _is_grid_varying(gm.block_mappings[idx]) else 1
            total_phys += mult * _phys_bytes(sh, eb)
            total_log += mult * int(np.prod(sh)) * eb
    for idx, aval in enumerate(out_avals):
        if not _is_non_vmem(aval):
            sh = tuple(int(d) for d in aval.shape)
            eb = int(aval.dtype.itemsize)
            mult = 2 if _is_grid_varying(gm.block_mappings[n_in + idx]) else 1
            total_phys += mult * _phys_bytes(sh, eb)
            total_log += mult * int(np.prod(sh)) * eb
    for aval in scr_avals:
        if not _is_non_vmem(aval):
            sh = tuple(int(d) for d in aval.shape)
            eb = int(aval.dtype.itemsize)
            total_phys += _phys_bytes(sh, eb)
            total_log += int(np.prod(sh)) * eb
    mib = float(1024 * 1024)
    limit_b = getattr(cp, "vmem_limit_bytes", None)
    return {
        "name": name,
        "physical_mib": total_phys / mib,
        "logical_mib": total_log / mib,
        "limit_mib": (float(limit_b) / mib) if limit_b is not None else 0.0,
    }


def _assert_clean_mosaic_mlir(label: str, mlir_text: str) -> int:
    assert "func.func" in mlir_text, f"{label}: missing Mosaic func.func"
    assert "vector.gather" not in mlir_text, f"{label}: unexpected vector.gather"
    assert "vector.scatter" not in mlir_text, f"{label}: unexpected vector.scatter"
    for ln in mlir_text.splitlines():
        if "tpu.matmul" in ln:
            ts = re.findall(r"vector<[^>]+>", ln)
            assert ("f32>" not in ts[0]) and ("f32>" not in ts[1]), (
                f"{label}: mixed F32xBF16 matmul: {ln.strip()}"
            )
        m_op = re.search(r"=\s*([a-z0-9_]+\.[a-z0-9_]+)\b", ln)
        if m_op is not None:
            op = m_op.group(1)
            if "i1>" in ln and any(k in op for k in ("shape_cast", "extract", "concatenate")):
                raise AssertionError(f"{label}: illegal i1 op ({op}): {ln.strip()}")
            if (
                "i1>" in ln
                and op == "vector.broadcast"
                and ("x1xi1>" not in ln and "<1x" not in ln)
            ):
                raise AssertionError(f"{label}: illegal non-2D i1 broadcast: {ln.strip()}")
    return len(re.findall(r"\btpu\.transpose\b", mlir_text))


def _make_params(
    rng: np.random.Generator,
    W: int,
    *,
    k_pub: int = 128,
    k_priv: int = 0,
    k_ext: int = 0,
    retro_residual: bool = False,
    param_dtype: Any = jnp.float32,
) -> dict[str, jax.Array]:
    p: dict[str, jax.Array] = {
        "event_gru.emb_table": jnp.asarray(rng.normal(0.0, 0.2, (66, 128)), dtype=param_dtype),
        "event_gru.dw1_w": jnp.asarray(rng.normal(0.0, 0.2, (5, 128)), dtype=param_dtype),
        "event_gru.dw1_b": jnp.asarray(rng.normal(0.0, 0.1, (128,)), dtype=param_dtype),
        "event_gru.dw2_w": jnp.asarray(rng.normal(0.0, 0.2, (5, 128)), dtype=param_dtype),
        "event_gru.dw2_b": jnp.asarray(rng.normal(0.0, 0.1, (128,)), dtype=param_dtype),
        "event_gru.gru_wx": jnp.asarray(rng.normal(0.0, 0.15, (128, 384)), dtype=param_dtype),
        "event_gru.gru_wh": jnp.asarray(rng.normal(0.0, 0.15, (128, 384)), dtype=param_dtype),
        "event_gru.gru_bx": jnp.asarray(rng.normal(0.0, 0.1, (384,)), dtype=param_dtype),
        "event_gru.gru_bh": jnp.asarray(rng.normal(0.0, 0.1, (384,)), dtype=param_dtype),
        "event_gru.w_out_proj": jnp.asarray(rng.normal(0.0, 0.15, (W, 256)), dtype=param_dtype),
        "stem.w": jnp.asarray(rng.normal(0.0, 0.15, (W, k_pub + k_priv)), dtype=param_dtype),
        "stem.pos_emb": jnp.asarray(rng.normal(0.0, 0.1, (SEQ_LEN, W)), dtype=param_dtype),
        "stem.gamma": jnp.asarray(rng.uniform(0.8, 1.2, (W,)), dtype=param_dtype),
    }
    if retro_residual:
        p["event_gru.retro_alpha"] = jnp.asarray(rng.normal(0.0, 0.2, (128,)), dtype=param_dtype)
        p["event_gru.w_censor"] = jnp.asarray(rng.normal(0.0, 0.15, (W,)), dtype=param_dtype)
    if k_ext > 0:
        p["stem.w_ext"] = jnp.asarray(rng.normal(0.0, 0.15, (W, k_ext)), dtype=param_dtype)
    return p


def _make_events(
    rng: np.random.Generator, B: int, T: int, lens: np.ndarray
) -> tuple[jax.Array, jax.Array]:
    """Pack exact `_pack_scatter_meta_n` bitfield layout: `rel_seat | (kind << 2) | (tile37 << 6)`."""
    rel_seat = rng.integers(0, 4, size=(B, T), dtype=np.uint32)
    # Include kinds 1..8 (regular) AND 9 (DoraReveal, skips seat tokens 34..37)
    kind = rng.integers(1, 10, size=(B, T), dtype=np.uint32)
    # Include tiles 0..33 (regular), 34..36 (red fives -> faces 4/13/22), and 37 (no tile -> -1)
    tile37 = rng.integers(0, 38, size=(B, T), dtype=np.uint32)
    flags = rng.integers(0, 16, size=(B, T), dtype=np.uint32)
    ev = rel_seat | (kind << 2) | (tile37 << 6) | (flags << 12)
    t_idx = np.arange(T, dtype=np.int32)[None, :]
    ev = np.where(t_idx < lens[:, None], ev, np.uint32(0))
    return jnp.asarray(ev, dtype=jnp.uint32), jnp.asarray(lens, dtype=jnp.int32)


def _make_packed_tokens(
    rng: np.random.Generator,
    B: int,
    *,
    enable_dama: bool = True,
    dama_games: tuple[int, ...] = (),
    dense_games: tuple[int, ...] = (),
    k_priv: int = 0,
    k_ext: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None]:
    """Generate valid bit-packed `(tok_tile_u32, tok_meta_bf16)` with optional Dama/dense col112."""
    tile = np.zeros((B, TOK_TILE_U32_COLS), dtype=np.uint32)
    s0 = rng.integers(0, 1 << 31, size=(B, 128), dtype=np.uint32)
    s0[:, 0:32] = (
        rng.integers(0, 2, size=(B, 32), dtype=np.uint32)
        | (rng.integers(0, 5, size=(B, 32), dtype=np.uint32) << 1)
        | (rng.integers(0, 49, size=(B, 32), dtype=np.uint32) << 4)
        | (rng.integers(0, 8, size=(B, 32), dtype=np.uint32) << 12)
        | (rng.integers(0, 1 << 16, size=(B, 32), dtype=np.uint32) << 15)
    )
    s1 = rng.integers(0, 1 << 31, size=(B, 128), dtype=np.uint32)
    w6_clean = np.zeros((B, 32), dtype=np.uint32)
    for sh in (0, 6, 12, 18, 24):
        w6_clean |= rng.integers(0, 32, size=(B, 32), dtype=np.uint32) << sh
    s1[:, 64:96] = w6_clean
    w7_clean = (
        rng.integers(0, 32, size=(B, 32), dtype=np.uint32)
        | (rng.integers(0, 32, size=(B, 32), dtype=np.uint32) << 6)
        | (rng.integers(0, 256, size=(B, 32), dtype=np.uint32) << 12)
        | (rng.integers(0, 5, size=(B, 32), dtype=np.uint32) << 21)
        | (rng.integers(0, 65, size=(B, 32), dtype=np.uint32) << 24)
    )
    s1[:, 96:128] = w7_clean
    tile[:, 0:128] = s0
    tile[:, 128:256] = s1

    tile[:, 256:272] = rng.integers(0, 1 << 24, size=(B, 16), dtype=np.uint32)
    inv_du = rng.uniform(0.02, 0.15, size=(B,)).astype(np.float32)
    tile[:, 256 + 100] = inv_du.view(np.uint32)

    if enable_dama:
        dama_set = set(dama_games) | set(range(0, B, 7))
        dense_set = set(dense_games) | set(range(2, B, 13))
        for g in dama_set:
            if 0 <= g < B:
                ids = rng.choice(34, size=16, replace=False).astype(np.uint32)
                for j in range(4):
                    tile[g, 256 + 96 + j] = (
                        ids[4 * j]
                        | (ids[4 * j + 1] << 8)
                        | (ids[4 * j + 2] << 16)
                        | (ids[4 * j + 3] << 24)
                    )
                for p_i in range(5):
                    lo_bf = (
                        rng.uniform(0.05, 0.9, size=(16,)).astype(np.float32).view(np.uint32) >> 16
                    )
                    hi_bf = (
                        rng.uniform(0.05, 0.9, size=(16,)).astype(np.float32).view(np.uint32) >> 16
                    )
                    tile[g, 256 + 16 + 16 * p_i : 256 + 32 + 16 * p_i] = lo_bf | (hi_bf << 16)
        for g in dense_set:
            if 0 <= g < B:
                lo_bf = rng.uniform(0.05, 0.9, size=(17,)).astype(np.float32).view(np.uint32) >> 16
                hi_bf = rng.uniform(0.05, 0.9, size=(17,)).astype(np.float32).view(np.uint32) >> 16
                tile[g, 256 + 104 : 256 + 121] = lo_bf | (hi_bf << 16)

    meta = jnp.asarray(
        rng.normal(0.0, 0.3, (B, TOK_META_ROWS, 128)).astype(np.float32), dtype=jnp.bfloat16
    )
    priv = (
        jnp.asarray(
            rng.normal(0.0, 0.3, (B, SEQ_LEN, k_priv)).astype(np.float32), dtype=jnp.bfloat16
        )
        if k_priv > 0
        else None
    )
    ext = (
        jnp.asarray(
            rng.normal(0.0, 0.3, (B, SEQ_LEN, k_ext)).astype(np.float32), dtype=jnp.bfloat16
        )
        if k_ext > 0
        else None
    )
    return jnp.asarray(tile, dtype=jnp.uint32), meta, priv, ext


def _unfused_gru_jax_stem_pack_ref(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    events_u32: jax.Array,
    event_lens: jax.Array,
    tok_tile_u32: jax.Array,
    tok_meta_bf16: jax.Array,
    *,
    tokens_priv_extra_bf16: jax.Array | None = None,
    tokens_ext_bf16: jax.Array | None = None,
    s3_zero_suited_green: bool = False,
    align_sb: int = 8,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    use_pallas_stem: bool = False,
) -> jax.Array:
    """Unfused reference: pure-JAX Event-GRU+Stem (0.5s default) or Pallas unfused (`use_pallas_stem=True`)."""
    B = tok_tile_u32.shape[0]
    W = cfg.width
    if use_pallas_stem:
        interp_ref = pltpu.InterpretParams(detect_races=False)
        eg_40 = event_gru_fused_vmem(
            params,
            events_u32,
            event_lens,
            return_padded_40=True,
            retro_event_pool=retro_event_pool,
            retro_residual=retro_residual,
            sort_lens=False,
            interpret=interp_ref,
        )
        r0_sb, _, _ = stem_pack_3g_packed_vmem(
            params,
            cfg,
            tok_tile_u32,
            tok_meta_bf16,
            eg_40,
            tokens_priv_extra_bf16=tokens_priv_extra_bf16,
            tokens_ext_bf16=tokens_ext_bf16,
            s3_zero_suited_green=s3_zero_suited_green,
            align_sb=align_sb,
            interpret=True,
        )
        return r0_sb

    eg_39 = _bf16_ste(
        event_gru_forward(
            params,
            events_u32,
            event_lens,
            retro_event_pool=retro_event_pool,
            retro_event_residual=retro_residual,
        )
    )
    tok_pub = unpack_tok_pub_packed_jax(
        tok_tile_u32, tok_meta_bf16, s3_zero_suited_green=s3_zero_suited_green
    ).astype(jnp.float32)
    stem_w_q = _bf16_ste(params["stem.w"])
    if tokens_priv_extra_bf16 is not None:
        k_priv = tokens_priv_extra_bf16.shape[2]
        k_pub = stem_w_q.shape[1] - k_priv
        sp = lax.dot_general(
            tok_pub[:, :, :k_pub],
            stem_w_q[:, :k_pub].T,
            (((2,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ) + lax.dot_general(
            tokens_priv_extra_bf16.astype(jnp.float32),
            stem_w_q[:, k_pub:].T,
            (((2,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    else:
        k_pub = stem_w_q.shape[1]
        sp = lax.dot_general(
            tok_pub[:, :, :k_pub],
            stem_w_q.T,
            (((2,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    if tokens_ext_bf16 is not None and "stem.w_ext" in params:
        sp = sp + lax.dot_general(
            tokens_ext_bf16.astype(jnp.float32),
            _bf16_ste(params["stem.w_ext"]).T,
            (((2,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    pre_f = _bf16_ste((_bf16_ste(sp) + _bf16_ste(params["stem.pos_emb"])[None, :, :]) + eg_39)
    rstd = lax.rsqrt(
        jnp.sum(pre_f * pre_f, axis=-1, keepdims=True) * (1.0 / float(W)) + float(cfg.rms_eps)
    )
    r0 = _bf16_ste(pre_f * rstd * _bf16_ste(params["stem.gamma"])[None, None, :])

    n_sb_raw = (B + 2) // 3
    n_sb = ((n_sb_raw + align_sb - 1) // align_sb) * align_sb
    pad_g = n_sb * 3 - B
    if pad_g > 0:
        r0 = jnp.pad(r0, ((0, pad_g), (0, 0), (0, 0)), constant_values=jnp.float32(0.0))
    r0_3g = r0.reshape(n_sb, 3 * SEQ_LEN, W)
    return jnp.pad(
        r0_3g, ((0, 0), (0, 128 - 3 * SEQ_LEN), (0, 0)), constant_values=jnp.float32(0.0)
    )


def _get_jitted_runners(
    *,
    W: int,
    align_sb: int,
    s3_zero_suited_green: bool,
    retro_event_pool: bool,
    retro_residual: bool,
    detect_races: bool,
    use_pallas_stem_ref: bool,
) -> tuple[Any, Any]:
    """Cache data-parameterized JIT runners so same-shape cases reuse compiled binaries + XLA cache."""
    key = (
        W,
        align_sb,
        s3_zero_suited_green,
        retro_event_pool,
        retro_residual,
        detect_races,
        use_pallas_stem_ref,
    )
    if key in _JIT_CACHE:
        return _JIT_CACHE[key]
    cfg = V72ModelConfig(width=W, depth=2, heads=4, ff_dim=2 * W)
    interp = pltpu.InterpretParams(detect_races=detect_races)

    @jax.jit
    def _run_fused(p, ev, el, tile, meta, priv, ext, d_r0):
        def _loss(pp):
            r0, _, _ = event_gru_stem_packed_vmem(
                pp,
                cfg,
                ev,
                el,
                tile,
                meta,
                tokens_priv_extra_bf16=priv,
                tokens_ext_bf16=ext,
                s3_zero_suited_green=s3_zero_suited_green,
                align_sb=align_sb,
                retro_event_pool=retro_event_pool,
                retro_residual=retro_residual,
                interpret=interp,
            )
            return jnp.sum(_f32(r0) * _f32(d_r0)), r0

        (_, r0_out), grads = jax.value_and_grad(_loss, has_aux=True)(p)
        return r0_out, grads

    @jax.jit
    def _run_ref(p, ev, el, tile, meta, priv, ext, d_r0):
        def _loss(pp):
            r0 = _unfused_gru_jax_stem_pack_ref(
                pp,
                cfg,
                ev,
                el,
                tile,
                meta,
                tokens_priv_extra_bf16=priv,
                tokens_ext_bf16=ext,
                s3_zero_suited_green=s3_zero_suited_green,
                align_sb=align_sb,
                retro_event_pool=retro_event_pool,
                retro_residual=retro_residual,
                use_pallas_stem=use_pallas_stem_ref,
            )
            return jnp.sum(_f32(r0) * _f32(d_r0)), r0

        (_, r0_out), grads = jax.value_and_grad(_loss, has_aux=True)(p)
        return r0_out, grads

    _JIT_CACHE[key] = (_run_fused, _run_ref)
    return _run_fused, _run_ref


def test_1_guards_vmem_and_tpu_v6e_mlir() -> None:
    """Verify supports_event_gru_stem_packed guards, VMEM budgets, and TPU v6 lite Mosaic MLIR."""
    # 1a. supports_event_gru_stem_packed guard matrix
    assert supports_event_gru_stem_packed(B=512, W=256, t_total=72)
    assert supports_event_gru_stem_packed(
        B=2048, W=256, t_total=72, has_priv=True, has_ext=True, retro_residual=True
    )
    assert supports_event_gru_stem_packed(B=2048, W=384, t_total=72, has_priv=True, has_ext=True)
    assert supports_event_gru_stem_packed(B=512, W=256, k_pub=112, align_sb=1)
    assert not supports_event_gru_stem_packed(B=256, W=256)
    assert not supports_event_gru_stem_packed(B=768, W=256)
    assert not supports_event_gru_stem_packed(B=2048, W=256, fp32_matmul=True)
    assert not supports_event_gru_stem_packed(B=2048, W=256, t_total=96, fp32_matmul=True)
    assert not supports_event_gru_stem_packed(B=2048, W=256, t_total=112, fp32_matmul=True)
    assert not supports_event_gru_stem_packed(B=2048, W=256, k_pub=64)
    assert not supports_event_gru_stem_packed(B=2048, W=256, align_sb=0)
    assert not supports_event_gru_stem_packed(B=2048, W=256, align_sb=-4)
    assert not supports_event_gru_stem_packed(B=2048, W=192)
    assert (
        estimate_event_gru_stem_packed_vmem_mib(W=256, t_total=96, is_bwd=True, fp32_matmul=True)[
            "total_physical_mib"
        ]
        > 92.0
    )
    assert (
        estimate_event_gru_stem_packed_vmem_mib(W=256, t_total=112, is_bwd=True, fp32_matmul=True)[
            "total_physical_mib"
        ]
        > 92.0
    )

    # 1b. Hard runtime ValueError enforcement inside event_gru_stem_packed_vmem
    rng = np.random.default_rng(14801)
    cfg256 = V72ModelConfig(width=256, depth=2, heads=4, ff_dim=512)
    p256 = _make_params(rng, 256)
    ev512 = jnp.zeros((512, 72), dtype=jnp.uint32)
    el512 = jnp.zeros((512,), dtype=jnp.int32)
    t512 = jnp.zeros((512, TOK_TILE_U32_COLS), dtype=jnp.uint32)
    m512 = jnp.zeros((512, TOK_META_ROWS, 128), dtype=jnp.bfloat16)
    for bad_label, call_fn in (
        (
            "fp32_matmul=True",
            lambda: event_gru_stem_packed_vmem(
                p256, cfg256, ev512, el512, t512, m512, fp32_matmul=True
            ),
        ),
        (
            "B=256",
            lambda: event_gru_stem_packed_vmem(
                p256, cfg256, ev512[:256], el512[:256], t512[:256], m512[:256]
            ),
        ),
        (
            "align_sb=0",
            lambda: event_gru_stem_packed_vmem(p256, cfg256, ev512, el512, t512, m512, align_sb=0),
        ),
        (
            "k_pub=64",
            lambda: event_gru_stem_packed_vmem(
                {**p256, "stem.w": jnp.zeros((256, 64), jnp.float32)},
                cfg256,
                ev512,
                el512,
                t512,
                m512,
            ),
        ),
    ):
        try:
            call_fn()
            raise AssertionError(f"Expected ValueError for {bad_label}")
        except ValueError:
            pass

    # 1c. Exact physical VMEM budget walk + offline TPU v6 lite Mosaic MLIR export
    dev = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = AbstractMesh((1,), ("x",), axis_types=(AxisType.Auto,), abstract_device=dev)
    full_cpu = _full_cpu_enabled()
    cases: list[tuple[int, int, int, bool, bool, bool, bool]] = [
        (512, 256, 72, False, False, False, True),
        (2048, 256, 72, False, False, False, full_cpu),
        (2048, 256, 72, True, False, False, False),
        (2048, 256, 72, True, True, True, True),
        (2048, 384, 72, False, False, False, False),
        (2048, 384, 72, True, False, False, full_cpu),
    ]
    for B, W, T, has_priv, has_ext, retro_res, do_mlir in cases:
        cfg = V72ModelConfig(width=W, depth=2, heads=4, ff_dim=2 * W)
        k_priv = 16 if has_priv else 0
        k_ext = 16 if has_ext else 0
        n_sb = (((B + 2) // 3 + 7) // 8) * 8

        p_s: dict[str, Any] = {
            "event_gru.emb_table": jax.ShapeDtypeStruct((66, 128), jnp.float32),
            "event_gru.dw1_w": jax.ShapeDtypeStruct((5, 128), jnp.float32),
            "event_gru.dw1_b": jax.ShapeDtypeStruct((128,), jnp.float32),
            "event_gru.dw2_w": jax.ShapeDtypeStruct((5, 128), jnp.float32),
            "event_gru.dw2_b": jax.ShapeDtypeStruct((128,), jnp.float32),
            "event_gru.gru_wx": jax.ShapeDtypeStruct((128, 384), jnp.float32),
            "event_gru.gru_wh": jax.ShapeDtypeStruct((128, 384), jnp.float32),
            "event_gru.gru_bx": jax.ShapeDtypeStruct((384,), jnp.float32),
            "event_gru.gru_bh": jax.ShapeDtypeStruct((384,), jnp.float32),
            "event_gru.w_out_proj": jax.ShapeDtypeStruct((W, 256), jnp.float32),
            "stem.w": jax.ShapeDtypeStruct((W, 128 + k_priv), jnp.float32),
            "stem.pos_emb": jax.ShapeDtypeStruct((SEQ_LEN, W), jnp.float32),
            "stem.gamma": jax.ShapeDtypeStruct((W,), jnp.float32),
        }
        if retro_res:
            p_s["event_gru.retro_alpha"] = jax.ShapeDtypeStruct((128,), jnp.float32)
            p_s["event_gru.w_censor"] = jax.ShapeDtypeStruct((W,), jnp.float32)
        if has_ext:
            p_s["stem.w_ext"] = jax.ShapeDtypeStruct((W, k_ext), jnp.float32)

        ev_s = jax.ShapeDtypeStruct((B, T), jnp.uint32)
        el_s = jax.ShapeDtypeStruct((B,), jnp.int32)
        tile_s = jax.ShapeDtypeStruct((B, TOK_TILE_U32_COLS), jnp.uint32)
        meta_s = jax.ShapeDtypeStruct((B, TOK_META_ROWS, 128), jnp.bfloat16)
        priv_s = jax.ShapeDtypeStruct((B, SEQ_LEN, k_priv), jnp.bfloat16) if has_priv else None
        ext_s = jax.ShapeDtypeStruct((B, SEQ_LEN, k_ext), jnp.bfloat16) if has_ext else None
        dr0_s = jax.ShapeDtypeStruct((n_sb, 128, W), jnp.bfloat16)

        def _ro(p, e, l, t, m, pr, ex, _cfg=cfg, _rr=retro_res):
            return event_gru_stem_packed_vmem(
                p,
                _cfg,
                e,
                l,
                t,
                m,
                tokens_priv_extra_bf16=pr,
                tokens_ext_bf16=ex,
                retro_residual=_rr,
            )[0]

        def _tr(p, e, l, t, m, pr, ex, d, _cfg=cfg, _rr=retro_res):
            def _loss(pp):
                r0 = event_gru_stem_packed_vmem(
                    pp,
                    _cfg,
                    e,
                    l,
                    t,
                    m,
                    tokens_priv_extra_bf16=pr,
                    tokens_ext_bf16=ex,
                    retro_residual=_rr,
                )[0]
                return jnp.sum(_f32(r0) * _f32(d))

            return jax.grad(_loss)(p)

        est_ro = estimate_event_gru_stem_packed_vmem_mib(
            W=W,
            t_total=T,
            emit_h_all=False,
            is_bwd=False,
            has_priv=has_priv,
            k_priv=k_priv,
            has_ext=has_ext,
            k_ext=k_ext,
            retro_residual=retro_res,
        )["total_physical_mib"]
        est_tr = estimate_event_gru_stem_packed_vmem_mib(
            W=W,
            t_total=T,
            emit_h_all=True,
            is_bwd=False,
            has_priv=has_priv,
            k_priv=k_priv,
            has_ext=has_ext,
            k_ext=k_ext,
            retro_residual=retro_res,
        )["total_physical_mib"]
        est_bwd = estimate_event_gru_stem_packed_vmem_mib(
            W=W,
            t_total=T,
            is_bwd=True,
            has_priv=has_priv,
            k_priv=k_priv,
            has_ext=has_ext,
            k_ext=k_ext,
            retro_residual=retro_res,
        )["total_physical_mib"]
        assert est_ro <= 28.0 and est_tr <= 37.0 and est_bwd <= 55.0

        ro_mib, tr_mib, bwd_mib = est_ro, est_tr, est_bwd
        if do_mlir or full_cpu:
            ro_v = [
                _compute_vmem_mib(eq)
                for eq in _walk_pallas_calls(
                    jax.make_jaxpr(jax.jit(_ro))(p_s, ev_s, el_s, tile_s, meta_s, priv_s, ext_s)
                )
            ]
            tr_v = [
                _compute_vmem_mib(eq)
                for eq in _walk_pallas_calls(
                    jax.make_jaxpr(jax.jit(_tr))(
                        p_s, ev_s, el_s, tile_s, meta_s, priv_s, ext_s, dr0_s
                    )
                )
            ]
            assert [v["name"] for v in ro_v] == ["hydra_event_gru_stem_packed_fwd"]
            assert [v["name"] for v in tr_v] == [
                "hydra_event_gru_stem_packed_fwd",
                "hydra_event_gru_stem_packed_bwd",
            ]
            ro_mib = ro_v[0]["physical_mib"]
            tr_mib = tr_v[0]["physical_mib"]
            bwd_mib = tr_v[1]["physical_mib"]
            assert abs(ro_mib - est_ro) < 0.05
            assert abs(tr_mib - est_tr) < 0.05
            assert abs(bwd_mib - est_bwd) < 0.05
            assert ro_mib <= 28.0 and tr_mib <= 37.0 and bwd_mib <= 55.0

        tr_note = ""
        if do_mlir:
            orig_pc = fused_mod.pl.pallas_call
            buf = io.StringIO()
            try:

                def _dbg(*a: Any, _orig: Any = orig_pc, **kw: Any) -> Any:
                    kw["debug"] = True
                    return _orig(*a, **kw)

                fused_mod.pl.pallas_call = _dbg
                with contextlib.redirect_stdout(buf), jax.sharding.use_abstract_mesh(mesh):
                    if B == 512:
                        hlo = export.export(jax.jit(_ro), platforms=("tpu",))(
                            p_s, ev_s, el_s, tile_s, meta_s, priv_s, ext_s
                        ).mlir_module()
                    else:
                        hlo = export.export(jax.jit(_tr), platforms=("tpu",))(
                            p_s, ev_s, el_s, tile_s, meta_s, priv_s, ext_s, dr0_s
                        ).mlir_module()
            finally:
                fused_mod.pl.pallas_call = orig_pc

            assert "stablehlo.scatter" not in hlo
            assert "stablehlo.gather" not in hlo
            assert "stablehlo.dynamic_slice" not in hlo
            mods: dict[str, str] = {}
            for part in buf.getvalue().split("The Mosaic module for pallas_call ")[1:]:
                hdr = part.splitlines()[0].split(" at ")[0].strip()
                mlines = []
                for ln in part.splitlines()[1:]:
                    if ln.startswith("The kernel jaxpr"):
                        break
                    mlines.append(ln)
                mods[hdr] = "\n".join(mlines)
            expected_mods = (
                {"hydra_event_gru_stem_packed_fwd"}
                if B == 512
                else {"hydra_event_gru_stem_packed_fwd", "hydra_event_gru_stem_packed_bwd"}
            )
            assert set(mods) == expected_mods
            tr_counts: dict[str, int] = {}
            for mn, mt in mods.items():
                tr_counts[mn] = _assert_clean_mosaic_mlir(
                    f"B{B}_W{W}_pr{int(has_priv)}_ex{int(has_ext)}_rr{int(retro_res)}_{mn}", mt
                )
            if "hydra_event_gru_stem_packed_bwd" in tr_counts:
                bwd_tr = tr_counts["hydra_event_gru_stem_packed_bwd"]
                assert bwd_tr <= 58, f"Expected single-pass BWD tpu.transpose <= 58, got {bwd_tr}"
                tr_note = f" | bwd_tr={bwd_tr}"

        print(
            f"  [VMEM+MLIR] B={B:4d} W={W:3d} pr={int(has_priv)} ex={int(has_ext)} rr={int(retro_res)} | "
            f"fwd_ro={ro_mib:6.3f} fwd_tr={tr_mib:6.3f} "
            f"bwd={bwd_mib:6.3f} / 92.0 MiB{tr_note}"
        )
    print("[PASS] Test 1: Guards, physical VMEM budgets & offline TPU v6 lite Mosaic MLIR exports")


def _assert_fwd_bwd_parity(
    label: str,
    *,
    B: int,
    W: int,
    T: int,
    lens: np.ndarray,
    seed: int,
    detect_races: bool,
    k_pub: int = 128,
    k_priv: int = 0,
    k_ext: int = 0,
    align_sb: int = 8,
    enable_dama: bool = True,
    param_dtype: Any = jnp.float32,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    s3_zero_suited_green: bool = False,
    use_pallas_stem_ref: bool = False,
) -> None:
    rng = np.random.default_rng(seed)
    params = _make_params(
        rng,
        W,
        k_pub=k_pub,
        k_priv=k_priv,
        k_ext=k_ext,
        retro_residual=retro_residual,
        param_dtype=param_dtype,
    )
    ev, el = _make_events(rng, B, T, lens)
    boundary_games = tuple(
        g for g in (0, 23, 24, 504, 509, 510, 511, 512, 513, 1022, 1023, 1024, 1025, B - 1) if g < B
    )
    tile_u32, meta_bf16, priv_bf16, ext_bf16 = _make_packed_tokens(
        rng,
        B,
        enable_dama=enable_dama,
        dama_games=boundary_games,
        dense_games=boundary_games[::2],
        k_priv=k_priv,
        k_ext=k_ext,
    )
    n_sb_raw = (B + 2) // 3
    n_sb = ((n_sb_raw + align_sb - 1) // align_sb) * align_sb
    d_r0 = jnp.asarray(rng.normal(0.0, 0.25, (n_sb, 128, W)).astype(np.float32), dtype=jnp.bfloat16)

    run_fused, run_ref = _get_jitted_runners(
        W=W,
        align_sb=align_sb,
        s3_zero_suited_green=s3_zero_suited_green,
        retro_event_pool=retro_event_pool,
        retro_residual=retro_residual,
        detect_races=detect_races,
        use_pallas_stem_ref=use_pallas_stem_ref,
    )
    r0_fus, g_fus = run_fused(params, ev, el, tile_u32, meta_bf16, priv_bf16, ext_bf16, d_r0)
    r0_ref, g_ref = run_ref(params, ev, el, tile_u32, meta_bf16, priv_bf16, ext_bf16, d_r0)

    r0_fus_np = np.asarray(_f32(r0_fus))
    r0_ref_np = np.asarray(_f32(r0_ref))
    assert r0_fus_np.shape == (n_sb, 128, W)
    if n_sb > n_sb_raw:
        assert float(np.max(np.abs(r0_fus_np[n_sb_raw:]))) == 0.0, f"{label}: non-zero tail SBs"
    assert float(np.max(np.abs(r0_fus_np[:, 3 * SEQ_LEN :, :]))) == 0.0
    if B % 3 == 2:
        assert float(np.max(np.abs(r0_fus_np[n_sb_raw - 1, 2 * SEQ_LEN :, :]))) == 0.0
    elif B % 3 == 1:
        assert float(np.max(np.abs(r0_fus_np[n_sb_raw - 1, SEQ_LEN:, :]))) == 0.0

    fwd_abs = float(np.max(np.abs(r0_fus_np - r0_ref_np)))
    fwd_cos = _cos_sim(r0_fus_np, r0_ref_np)
    fus_u16 = np.asarray(lax.bitcast_convert_type(r0_fus, jnp.uint16), dtype=np.int32)
    ref_u16 = np.asarray(
        lax.bitcast_convert_type(r0_ref.astype(jnp.bfloat16), jnp.uint16), dtype=np.int32
    )
    fus_ord = np.where((fus_u16 & 0x8000) != 0, 0x8000 - fus_u16, fus_u16)
    ref_ord = np.where((ref_u16 & 0x8000) != 0, 0x8000 - ref_u16, ref_u16)
    max_ulp = int(np.max(np.abs(fus_ord - ref_ord)))
    if use_pallas_stem_ref:
        assert fwd_abs == 0.0 and fwd_cos >= 0.999999 and max_ulp == 0, (
            f"{label} vs unfused Pallas FWD not 0-ULP: cos={fwd_cos:.8f}, abs={fwd_abs:.3e}, ulp={max_ulp}"
        )
    else:
        assert fwd_cos >= 0.99999 and fwd_abs <= 1.6e-2, (
            f"{label} FWD mismatch: cos={fwd_cos:.7f}, max_abs={fwd_abs:.3e}, max_ulp={max_ulp}"
        )

    worst_rel = 0.0
    worst_cos = 1.0
    worst_name = ""
    is_bf16_params = param_dtype == jnp.bfloat16
    for k in sorted(params):
        assert g_fus[k].dtype == params[k].dtype, f"{label} grad {k} dtype mismatch"
        a = np.asarray(_f32(g_fus[k]))
        b = np.asarray(_f32(g_ref[k]))
        rel = _rel_l2(a, b)
        cos = _cos_sim(a, b)
        if rel > worst_rel:
            worst_rel = rel
            worst_name = k
        worst_cos = min(worst_cos, cos)
        rel_cap = 1e-4 if use_pallas_stem_ref else (8e-3 if is_bf16_params else 5e-3)
        assert rel <= rel_cap and cos >= 0.9999, (
            f"{label} grad {k}: rel={rel:.3e}, cos={cos:.6f}, max_abs={float(np.max(np.abs(a - b))):.3e}"
        )
    ref_tag = "unfused_pallas" if use_pallas_stem_ref else "pure_jax_ref"
    print(
        f"  [PASS {label}] B={B:4d} W={W} races={detect_races} ({ref_tag}): "
        f"fwd_cos={fwd_cos:.8f} fwd_abs={fwd_abs:.2e} ulp={max_ulp} | "
        f"worst_grad={worst_name} rel={worst_rel:.2e} cos={worst_cos:.7f}"
    )


def test_2_b512_edge_cases_and_unfused_parity() -> None:
    """B=512: unfused Pallas 0-ULP, all-zero events, no_dama, bf16 params, align_sb=1, W=384+ext."""
    races = _detect_races_enabled()
    pallas_ref = _pallas_stem_ref_enabled()
    rng = np.random.default_rng(14802)
    lens_act = rng.integers(0, 6, size=(512,), dtype=np.int32)
    lens_act[0] = 0
    lens_act[510] = 4
    lens_act[511] = 5
    lens_zero = np.zeros((512,), dtype=np.int32)

    # 2a. Active skewed events vs unfused reference (0-ULP FWD with WAVE148D_PALLAS_REF=1)
    _assert_fwd_bwd_parity(
        "B512_std_unfused",
        B=512,
        W=256,
        T=72,
        lens=lens_act,
        seed=14820,
        detect_races=races,
        use_pallas_stem_ref=pallas_ref,
    )
    # 2b. All-zero event_lens across entire tile (reuses compiled B=512 W=256 binary!)
    _assert_fwd_bwd_parity(
        "B512_all_zero",
        B=512,
        W=256,
        T=72,
        lens=lens_zero,
        seed=14821,
        detect_races=races,
        use_pallas_stem_ref=pallas_ref,
    )
    # 2c. no_dama (skipped Dama scf.if on every group; reuses compiled B=512 W=256 binary!)
    _assert_fwd_bwd_parity(
        "B512_no_dama",
        B=512,
        W=256,
        T=72,
        lens=lens_act,
        seed=14822,
        detect_races=races,
        enable_dama=False,
        use_pallas_stem_ref=pallas_ref,
    )
    if not _full_cpu_enabled():
        return
    # 2d. bfloat16 params (verifies grad dtype preservation & parity)
    _assert_fwd_bwd_parity(
        "B512_bf16_params",
        B=512,
        W=256,
        T=72,
        lens=lens_act,
        seed=14823,
        detect_races=False,
        param_dtype=jnp.bfloat16,
        use_pallas_stem_ref=False,
    )
    # 2e. align_sb=1 (n_sb=171, 0 tail zero SBs)
    _assert_fwd_bwd_parity(
        "B512_align_sb1",
        B=512,
        W=256,
        T=72,
        lens=lens_act,
        seed=14824,
        detect_races=False,
        align_sb=1,
        use_pallas_stem_ref=False,
    )
    # 2f. W=384 + has_priv=True + has_ext=True + s3_zero_suited_green=True
    _assert_fwd_bwd_parity(
        "B512_W384_priv_ext_s3",
        B=512,
        W=384,
        T=72,
        lens=lens_act,
        seed=14825,
        detect_races=False,
        k_priv=16,
        k_ext=16,
        s3_zero_suited_green=True,
        use_pallas_stem_ref=False,
    )


def test_3_b1024_carry_boundary_and_retro_residual() -> None:
    """B=1024 (n_b=2): straddling SB 170=[g510,g511|g512], empty tile 0, partial SB 341, retro_res."""
    races = _detect_races_enabled()
    rng = np.random.default_rng(14803)
    lens_e0 = np.zeros((1024,), dtype=np.int32)
    lens_e0[512:] = rng.integers(0, 5, size=(512,), dtype=np.int32)
    lens_e0[512] = 4
    lens_e0[1023] = 3
    _assert_fwd_bwd_parity(
        "B1024_empty0_short4_carry",
        B=1024,
        W=256,
        T=72,
        lens=lens_e0,
        seed=14830,
        detect_races=races,
    )

    if not _full_cpu_enabled():
        return
    lens_full = np.concatenate(
        [
            rng.integers(0, 27, size=(512,), dtype=np.int32),
            rng.integers(0, 73, size=(512,), dtype=np.int32),
        ]
    )
    lens_full[510] = 26
    lens_full[511] = 19
    lens_full[512] = 72
    lens_full[1023] = 55
    _assert_fwd_bwd_parity(
        "B1024_full72_retro_res",
        B=1024,
        W=256,
        T=72,
        lens=lens_full,
        seed=14831,
        detect_races=False,
        retro_residual=True,
    )


def test_4_b1536_all_three_phases_and_0_0_active() -> None:
    """B=1536 (n_b=3): all 3 phases (SB 170 & SB 341, 512 SBs), 0->0->active & active->0->active."""
    rng = np.random.default_rng(14804)
    lens_00a = np.concatenate(
        [
            np.zeros((512,), dtype=np.int32),
            np.zeros((512,), dtype=np.int32),
            rng.integers(0, 5, size=(512,), dtype=np.int32),
        ]
    )
    lens_00a[1024] = 4
    lens_00a[1025] = 2
    _assert_fwd_bwd_parity(
        "B1536_0_0_active",
        B=1536,
        W=256,
        T=72,
        lens=lens_00a,
        seed=14840,
        detect_races=False,
        retro_event_pool=True,
    )

    lens_a0a = np.concatenate(
        [
            rng.integers(0, 4, size=(512,), dtype=np.int32),
            np.zeros((512,), dtype=np.int32),
            rng.integers(0, 5, size=(512,), dtype=np.int32),
        ]
    )
    lens_a0a[510] = 3
    lens_a0a[511] = 2
    lens_a0a[1024] = 4
    lens_a0a[1025] = 1
    _assert_fwd_bwd_parity(
        "B1536_active_0_active",
        B=1536,
        W=256,
        T=72,
        lens=lens_a0a,
        seed=14841,
        detect_races=False,
        retro_event_pool=True,
    )


def main() -> None:
    t0 = time.perf_counter()
    test_1_guards_vmem_and_tpu_v6e_mlir()
    test_2_b512_edge_cases_and_unfused_parity()
    _JIT_CACHE.clear()
    if _full_cpu_enabled():
        test_3_b1024_carry_boundary_and_retro_residual()
        _JIT_CACHE.clear()
        test_4_b1536_all_three_phases_and_0_0_active()
        _JIT_CACHE.clear()
    print(f"\n[ALL PASS] test_wave148d_gru_stem_fused ({time.perf_counter() - t0:.2f}s)")


if __name__ == "__main__":
    main()
