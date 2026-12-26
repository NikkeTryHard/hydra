"""Unit tests for Breakthrough #4: Opt-In Retrospective Event Pooling (`retro_event_pool`).

Covers:
1. Exact `compute_next_info` edge cases vs ground-truth scalar oracle (single/multi-occurrence,
   `DiscTsumo`, `DoraReveal` excluded from Hero seat 0, `Riichi` skipping `t+1` paired discard,
   fallback to `lens[b] - 1` never `T - 1`, stale tail ignored, `lens == 0`).
2. Fwd + Bwd (all 10 Event-GRU parameter gradients) parity between fused Pallas
   `event_gru_fused_vmem(..., interpret=True, retro_event_pool=True)` and pure-JAX
   `model.event_gru_forward(..., retro_event_pool=True)`, plus bit-exact invariance on
   Seat tokens `34..37` & Match token `38` while single-occurrence Tile tokens differ.
3. Exact 6-permutation `S_3` suit-permutation equivariance (`permute_events_u32` + tied weights).
4. Offline `TPU v6 lite` Mosaic MLIR export & zero-extra-VMEM / zero-extra-HBM audit
   (`35.445 / 41.445 / 77.250 MiB` on `W=512, B=2048, T=96`).
5. Safetensors metadata round-trip, `infer_model_cfg_from_ckpt`, `0` extra params,
   CLI & resume arch-flag wiring in `train_bc_tpu_v72.py` & `train_tpu_v72.py`, and
   `retro_event_pool=False` bit-exact zero regression.
"""

from __future__ import annotations

# ruff: noqa: E402
import contextlib
import importlib.util
import io
import math
import os
import re
import sys
import tempfile
import time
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
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))
for _ext_dir in (_REPO_ROOT / "build" / "hydra3-tpu", _TPU_PKG_ROOT / "cpp" / "build"):
    if _ext_dir.is_dir() and str(_ext_dir) not in sys.path:
        sys.path.append(str(_ext_dir))

import jax
import jax.export as jax_export
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import SEQ_LEN, V72ModelConfig, infer_model_cfg_from_ckpt
from hydra3_tpu.kernels import event_gru_vmem as egv
from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.event_gru_vmem import (
    compute_next_info,
    event_gru_fused_vmem,
    make_event_gru_fused_vmem_op,
    make_event_gru_vmem_tb_op,
)
from hydra3_tpu.model import event_gru_forward, forward_model
from hydra3_tpu.s3_symmetry import (
    S3_NUM_PERMS,
    S3_TOKEN39_GATHER,
    permute_events_u32,
    project_s3_equiv_params,
)
from hydra3_tpu.safetensors_io import (
    count_params,
    expected_param_specs,
    init_model_params,
    load_safetensors_metadata,
    load_safetensors_params,
    save_safetensors_params,
)
from jax._src import mesh as jax_mesh
from safetensors import safe_open as st_safe_open

_EVENT_GRU_KEYS: tuple[str, ...] = (
    "event_gru.emb_table",
    "event_gru.dw1_w",
    "event_gru.dw1_b",
    "event_gru.dw2_w",
    "event_gru.dw2_b",
    "event_gru.gru_wx",
    "event_gru.gru_wh",
    "event_gru.gru_bx",
    "event_gru.gru_bh",
    "event_gru.w_out_proj",
)
_INFORMATIVE_KINDS = frozenset({1, 3, 4, 5, 6, 7, 8})


def _pack_ev(
    rel_seat: int,
    kind: int,
    tile37: int,
    post_riichi: int = 0,
    turn_bucket: int = 0,
    meld_lo: int = 0,
    reserved: int = 0,
) -> np.uint32:
    word = (
        (rel_seat & 0x3)
        | ((kind & 0xF) << 2)
        | ((tile37 & 0x3F) << 6)
        | ((post_riichi & 0x1) << 12)
        | ((turn_bucket & 0x7) << 13)
        | ((meld_lo & 0x3F) << 16)
        | ((reserved & 0x3FF) << 22)
    )
    return np.uint32(word)


def _next_info_oracle_np(events_u32: np.ndarray, event_lens: np.ndarray) -> np.ndarray:
    """Reference scalar oracle implementing the exact Wave-10C retrospective spec."""
    B, T = events_u32.shape
    out = np.zeros((B, T), dtype=np.int32)
    for b in range(B):
        L = max(0, min(int(event_lens[b]), T))
        t_last = max(L - 1, 0)
        seats = np.zeros(T, dtype=np.int32)
        kinds = np.zeros(T, dtype=np.int32)
        for t in range(T):
            w = int(events_u32[b, t])
            seats[t] = w & 3
            rk = (w >> 2) & 0xF
            kinds[t] = 0 if rk > 9 else rk
        for t in range(T):
            if t >= L or kinds[t] in (0, 9):
                out[b, t] = t_last
                continue
            start = (t + 2) if kinds[t] == 8 else (t + 1)
            found = t_last
            for tp in range(start, L):
                if seats[tp] == seats[t] and kinds[tp] in _INFORMATIVE_KINDS:
                    found = tp
                    break
            out[b, t] = found
    return out


def _make_random_events(
    rng: np.random.Generator,
    B: int,
    T: int,
    lens: list[int] | np.ndarray,
    *,
    dirty_reserved: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    ev = np.zeros((B, T), dtype=np.uint32)
    lens_arr = np.asarray(lens, dtype=np.int32)
    for b in range(B):
        # Populate full T (including stale tail >= lens[b]) to prove tail is ignored!
        for t in range(T):
            seat = int(rng.integers(0, 4))
            kind = int(rng.integers(1, 10))
            if kind == 9:
                seat = 0  # DoraReveal dummy rel_seat == 0
            tile37 = int(rng.integers(0, 37))
            meld_lo = int(rng.integers(0, 25)) if kind == 3 else 0
            res = int(rng.integers(0, 1024)) if dirty_reserved else 0
            ev[b, t] = _pack_ev(
                seat,
                kind,
                tile37,
                post_riichi=int(rng.integers(0, 2)),
                turn_bucket=int(rng.integers(0, 8)),
                meld_lo=meld_lo,
                reserved=res,
            )
    return jnp.asarray(ev, dtype=jnp.uint32), jnp.asarray(lens_arr, dtype=jnp.int32)


def _make_eg_params(seed: int, W: int = 128) -> dict[str, jax.Array]:
    cfg = V72ModelConfig(
        preset="test",
        width=W,
        depth=2,
        heads=W // 64,
        ff_dim=W,
        enable_event_gru=True,
        enable_attn_res=False,
        retro_event_pool=True,
    )
    full = init_model_params(cfg, seed=seed)
    return {k: full[k] for k in _EVENT_GRU_KEYS}


def _load_script_module(rel_path: str, module_name: str) -> Any:
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_next_info_edge_cases() -> None:
    """Verify every `compute_next_info` edge case & exact algebraic delta on single-occurrence tiles."""
    T = 16
    ev = np.zeros((6, T), dtype=np.uint32)
    lens = np.array([10, 7, 6, 4, 0, 1], dtype=np.int32)

    # Game 0 (L=10, t_last=9): DoraReveal(kind=9, seat=0) + DiscTsumo(kind=2) skipped for Hero
    ev[0, 0] = _pack_ev(0, 1, 5)  # Hero DiscTed 6m -> next info at t=4 (skips t=1 Dora, t=2 Tsumo)
    ev[0, 1] = _pack_ev(0, 9, 10)  # DoraReveal (dummy seat=0) -> fallback t_last=9
    ev[0, 2] = _pack_ev(0, 2, 11)  # Hero DiscTsumo -> next info at t=4
    ev[0, 3] = _pack_ev(1, 3, 12, meld_lo=10)  # Shimo Chi -> next info for Shimo at t=6
    ev[0, 4] = _pack_ev(0, 4, 15)  # Hero Pon -> next info for Hero at t=8
    ev[0, 5] = _pack_ev(2, 5, 20)  # Toimen Daiminkan -> none after -> fallback t_last=9
    ev[0, 6] = _pack_ev(1, 6, 21)  # Shimo Kakan -> none after -> fallback t_last=9
    ev[0, 7] = _pack_ev(3, 7, 22)  # Kami Ankan -> none after -> fallback t_last=9
    ev[0, 8] = _pack_ev(0, 1, 25)  # Hero DiscTed -> none after (t=10 is >= L!) -> fallback t_last=9
    ev[0, 9] = _pack_ev(2, 2, 30)  # Latest event (t == L-1) -> fallback t_last=9 (NEVER T-1=15!)
    ev[0, 10] = _pack_ev(0, 1, 1)  # Stale garbage beyond L=10 (MUST be ignored!)

    # Game 1 (L=7, t_last=6): Riichi(kind=8) skips paired t+1 declaration discard
    ev[1, 0] = _pack_ev(2, 1, 3)  # Toimen DiscTed -> next info at t=1 (Riichi IS informative)
    ev[1, 1] = _pack_ev(2, 8, 4)  # Toimen Riichi -> skips t=2 DiscTed, lands on t=5 DiscTed!
    ev[1, 2] = _pack_ev(2, 1, 4)  # Paired Riichi declaration discard -> next info at t=5
    ev[1, 3] = _pack_ev(2, 2, 7)  # Toimen DiscTsumo -> next info at t=5
    ev[1, 4] = _pack_ev(0, 9, 8)  # DoraReveal -> fallback t_last=6
    ev[1, 5] = _pack_ev(2, 1, 9)  # Toimen DiscTed -> fallback t_last=6
    ev[1, 6] = _pack_ev(1, 1, 10)  # Latest -> fallback t_last=6

    # Game 2 (L=6, t_last=5): Riichi whose ONLY subsequent seat event is the paired t+1 discard
    ev[2, 0] = _pack_ev(1, 8, 2)  # Shimo Riichi -> skips t=1, no later Shimo info -> t_last=5!
    ev[2, 1] = _pack_ev(1, 1, 2)  # Shimo paired discard -> no later Shimo info -> t_last=5
    ev[2, 2] = _pack_ev(1, 2, 6)  # Shimo DiscTsumo -> no later Shimo info -> t_last=5
    ev[2, 3] = _pack_ev(0, 0, 0)  # Pad inside L -> fallback t_last=5
    ev[2, 4] = _pack_ev(3, 8, 8)  # Kami Riichi at L-2 -> start=6 >= L -> fallback t_last=5!
    ev[2, 5] = _pack_ev(3, 1, 8)  # Kami paired discard at L-1 -> fallback t_last=5

    # Game 3 (L=4, t_last=3): Riichi at very last valid index L-1
    ev[3, 0] = _pack_ev(0, 1, 0)  # Multi-occurrence tile 0 (seat 0) -> t=2
    ev[3, 1] = _pack_ev(1, 1, 0)  # Multi-occurrence tile 0 (seat 1) -> t_last=3
    ev[3, 2] = _pack_ev(0, 1, 1)  # Hero DiscTed -> t=3 (Riichi)
    ev[3, 3] = _pack_ev(0, 8, 2)  # Hero Riichi at L-1 -> start=5 >= L -> fallback t_last=3

    # Game 4 (L=0): empty event stream with stale tail -> all 0
    ev[4, 0] = _pack_ev(0, 1, 4)
    ev[4, 1] = _pack_ev(0, 1, 5)

    # Game 5 (L=1, t_last=0): single event -> 0
    ev[5, 0] = _pack_ev(0, 1, 6)
    ev[5, 1] = _pack_ev(0, 1, 7)

    got = np.asarray(compute_next_info(jnp.asarray(ev), jnp.asarray(lens)))
    exp = _next_info_oracle_np(ev, lens)
    np.testing.assert_array_equal(got, exp)

    # Spot-check exact expectations explicitly
    assert got[0, 0] == 4
    assert got[0, 1] == 9  # DoraReveal -> t_last
    assert got[0, 2] == 4  # DiscTsumo -> next Hero info
    assert got[0, 8] == 9  # Stale tail at t=10 ignored
    assert got[0, 9] == 9  # Latest falls back to L-1, never T-1
    assert got[1, 0] == 1  # Riichi counts as informative
    assert got[1, 1] == 5  # Riichi skips paired t=2 discard
    assert got[2, 0] == 5  # Riichi with only paired t+1 discard falls back to L-1
    assert got[2, 4] == 5  # Riichi at L-2 falls back to L-1
    assert got[3, 3] == 3  # Riichi at L-1 falls back to L-1
    assert np.all(got[4] == 0)
    assert got[5, 0] == 0

    # Fuzz across all supported Event-GRU sequence lengths T in {72, 96, 112}
    rng = np.random.default_rng(20261226)
    for T_fuzz in (72, 96, 112):
        lens_f = rng.integers(0, T_fuzz + 1, size=(12,), dtype=np.int32)
        lens_f[0] = 0
        lens_f[1] = 1
        lens_f[2] = T_fuzz
        ev_f, el_f = _make_random_events(rng, 12, T_fuzz, lens_f, dirty_reserved=True)
        got_f = np.asarray(compute_next_info(ev_f, el_f))
        exp_f = _next_info_oracle_np(np.asarray(ev_f), lens_f)
        np.testing.assert_array_equal(got_f, exp_f)
        for b in range(12):
            hi = max(int(lens_f[b]) - 1, 0)
            assert int(np.min(got_f[b])) >= 0 and int(np.max(got_f[b])) <= hi

    # Direct algebraic identity test: W_out = [I_128, 0] isolates slot 0 (retro);
    # single-occurrence tile at t=0 -> h[next_info(0)] - h[0], tile at t=L-1 -> 0.0!
    params_id = _make_eg_params(seed=7, W=128)
    w_slot0_only = jnp.concatenate(
        [jnp.eye(128, dtype=jnp.float32), jnp.zeros((128, 128), dtype=jnp.float32)], axis=1
    )
    w_slot1_only = jnp.concatenate(
        [jnp.zeros((128, 128), dtype=jnp.float32), jnp.eye(128, dtype=jnp.float32)], axis=1
    )
    params_s0 = dict(params_id, **{"event_gru.w_out_proj": w_slot0_only})
    params_s1 = dict(params_id, **{"event_gru.w_out_proj": w_slot1_only})

    ev72 = np.zeros((1, 72), dtype=np.uint32)
    ev72[0, 0] = _pack_ev(0, 1, 5)  # Tile 5 occurs once at t=0 -> next_info(0) = 2
    ev72[0, 1] = _pack_ev(1, 1, 6)  # Tile 6 occurs once at t=1 -> next_info(1) = t_last = 3
    ev72[0, 2] = _pack_ev(0, 4, 7)  # Tile 7 occurs once at t=2 -> next_info(2) = t_last = 3
    ev72[0, 3] = _pack_ev(2, 1, 8)  # Tile 8 occurs once at t=3 == L-1 -> next_info(3) = 3 => 0!
    el72 = jnp.asarray([4], dtype=jnp.int32)
    ev72_j = jnp.asarray(ev72, dtype=jnp.uint32)

    out_s0 = np.asarray(
        event_gru_forward(params_s0, ev72_j, el72, gru_fp32_matmul=True, retro_event_pool=True),
        dtype=np.float32,
    )
    out_s1 = np.asarray(
        event_gru_forward(params_s1, ev72_j, el72, gru_fp32_matmul=True, retro_event_pool=True),
        dtype=np.float32,
    )
    # Slot 1 gives h[t] directly for each unique tile: tile 5 -> h[0], tile 7 -> h[2], tile 8 -> h[3]
    h0, h1, h2, h3 = out_s1[0, 5], out_s1[0, 6], out_s1[0, 7], out_s1[0, 8]
    np.testing.assert_allclose(out_s0[0, 5], h2 - h0, atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(out_s0[0, 6], h3 - h1, atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(out_s0[0, 7], h3 - h2, atol=2e-2, rtol=2e-2)
    # Latest event t == L - 1 has next_info(3) == 3 => h[3] - h[3] == exact 0.0!
    np.testing.assert_array_equal(out_s0[0, 8], np.zeros((128,), dtype=np.float32))
    # Unseen tile 9 has exact 0.0!
    np.testing.assert_array_equal(out_s0[0, 9], np.zeros((128,), dtype=np.float32))


def _run_vmem_fwd_bwd_parity_for_t(
    t_total: int,
    *,
    check_fp32: bool = False,
    check_extra_dispatch: bool = False,
) -> dict[str, float]:
    """Verify exact Fwd + Bwd (all 10 grads) Pallas vs pure-JAX parity & Seat/Match invariance."""
    rng = np.random.default_rng(1000 + t_total)
    B, W = 8, 128
    lens = [0, 1, 16, 40, t_total, 7, 33, min(65, t_total)]
    ev, el = _make_random_events(rng, B, t_total, lens, dirty_reserved=True)
    # Force game 5 to have a single-occurrence tile at t=0 with later same-seat info at t=3
    ev_np = np.asarray(ev).copy()
    ev_np[5, :7] = np.array(
        [
            _pack_ev(0, 1, 33),  # tile 33 once at t=0 (seat 0) -> next_info=3
            _pack_ev(1, 1, 1),
            _pack_ev(2, 1, 2),
            _pack_ev(0, 4, 3),  # seat 0 Pon at t=3
            _pack_ev(3, 1, 4),
            _pack_ev(1, 1, 5),
            _pack_ev(2, 1, 6),
        ],
        dtype=np.uint32,
    )
    ev = jnp.asarray(ev_np, dtype=jnp.uint32)
    params = _make_eg_params(seed=42 + t_total, W=W)
    dy = jnp.asarray(rng.normal(0.0, 0.25, (B, SEQ_LEN, W)).astype(np.float32), dtype=jnp.bfloat16)

    # 1. Native BF16 MXU parity (Fwd + all 10 parameter grads via single value_and_grad!)
    def _val_ref_bf16(p: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
        y = event_gru_forward(p, ev, el, gru_fp32_matmul=False, retro_event_pool=True)
        return jnp.sum(y.astype(jnp.float32) * dy.astype(jnp.float32)), y

    def _val_vmem_bf16(p: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
        y = event_gru_fused_vmem(
            p, ev, el, fp32_matmul=False, interpret=True, retro_event_pool=True
        )
        assert isinstance(y, jax.Array)
        return jnp.sum(y.astype(jnp.float32) * dy.astype(jnp.float32)), y

    (_, y_ref_bf), g_ref_bf = jax.jit(jax.value_and_grad(_val_ref_bf16, has_aux=True))(params)
    (_, y_vmem_bf), g_vmem_bf = jax.jit(jax.value_and_grad(_val_vmem_bf16, has_aux=True))(params)
    fwd_err_bf = float(
        jnp.max(jnp.abs(y_ref_bf.astype(jnp.float32) - y_vmem_bf.astype(jnp.float32)))
    )
    assert fwd_err_bf <= 1.5e-2, f"T={t_total} BF16 Fwd max_abs={fwd_err_bf}"

    max_grad_rel_bf = 0.0
    for k in _EVENT_GRU_KEYS:
        gr = np.asarray(g_ref_bf[k], dtype=np.float32)
        gv = np.asarray(g_vmem_bf[k], dtype=np.float32)
        assert np.all(np.isfinite(gv)), f"Non-finite BF16 grad for {k}"
        norm = max(float(np.linalg.norm(gr)), 1e-8)
        rel = float(np.linalg.norm(gr - gv)) / norm
        max_grad_rel_bf = max(max_grad_rel_bf, rel)
        assert rel < 2.0e-2, f"T={t_total} BF16 grad rel err for {k}: {rel:.4e}"

    # 2. Optional pure-FP32 exact check (verifies algorithmic/gradient math below BF16 noise)
    fwd_err_f32 = 0.0
    if check_fp32:

        def _val_ref_f32(p: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
            y = event_gru_forward(p, ev, el, gru_fp32_matmul=True, retro_event_pool=True)
            return jnp.sum(y.astype(jnp.float32) * dy.astype(jnp.float32)), y

        def _val_vmem_f32(p: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
            y = event_gru_fused_vmem(
                p, ev, el, fp32_matmul=True, interpret=True, retro_event_pool=True
            )
            assert isinstance(y, jax.Array)
            return jnp.sum(y.astype(jnp.float32) * dy.astype(jnp.float32)), y

        (_, y_ref_f32), g_ref_f32 = jax.jit(jax.value_and_grad(_val_ref_f32, has_aux=True))(params)
        (_, y_vmem_f32), g_vmem_f32 = jax.jit(jax.value_and_grad(_val_vmem_f32, has_aux=True))(
            params
        )
        fwd_err_f32 = float(jnp.max(jnp.abs(y_ref_f32.astype(jnp.float32) - y_vmem_f32)))
        assert fwd_err_f32 < 2.5e-2, f"T={t_total} FP32 Fwd max_abs={fwd_err_f32}"
        for k in _EVENT_GRU_KEYS:
            gr = np.asarray(g_ref_f32[k], dtype=np.float32)
            gv = np.asarray(g_vmem_f32[k], dtype=np.float32)
            assert np.all(np.isfinite(gv)), f"Non-finite FP32 grad for {k}"
            norm = max(float(np.linalg.norm(gr)), 1e-8)
            rel = float(np.linalg.norm(gr - gv)) / norm
            assert rel < 1.5e-2, f"T={t_total} FP32 grad rel err for {k}: {rel:.4e}"

    # 3. Seat tokens 34..37 & Match token 38 MUST be bit-identical to retro_event_pool=False,
    #    while single-occurrence Tile token 33 in game 5 MUST differ!
    y_ref_base = jax.jit(
        lambda p: event_gru_forward(p, ev, el, gru_fp32_matmul=False, retro_event_pool=False)
    )(params)
    y_vmem_base = jax.jit(
        lambda p: event_gru_fused_vmem(
            p, ev, el, fp32_matmul=False, interpret=True, retro_event_pool=False
        )
    )(params)
    np.testing.assert_array_equal(
        np.asarray(y_ref_bf[:, 34:39, :]), np.asarray(y_ref_base[:, 34:39, :])
    )
    np.testing.assert_array_equal(
        np.asarray(y_vmem_bf[:, 34:39, :]), np.asarray(y_vmem_base[:, 34:39, :])
    )
    tile33_diff_ref = float(
        jnp.max(
            jnp.abs(
                y_ref_bf[5, 33, :].astype(jnp.float32) - y_ref_base[5, 33, :].astype(jnp.float32)
            )
        )
    )
    tile33_diff_vmem = float(
        jnp.max(
            jnp.abs(
                y_vmem_bf[5, 33, :].astype(jnp.float32) - y_vmem_base[5, 33, :].astype(jnp.float32)
            )
        )
    )
    assert tile33_diff_ref > 1e-3, (
        f"Expected single-occurrence tile 33 to change, got {tile33_diff_ref}"
    )
    assert tile33_diff_vmem > 1e-3, f"Expected VMEM tile 33 to change, got {tile33_diff_vmem}"
    # Empty game (b=0, lens=0) stays exact zero!
    np.testing.assert_array_equal(
        np.asarray(y_vmem_bf[0], dtype=np.float32), np.zeros((SEQ_LEN, W), dtype=np.float32)
    )

    # 4. Also check K2_v3 `custom_gru_tb_fn` path & `.retro` / `.retro.padded_40` auto-dispatch!
    if check_extra_dispatch:
        tb_op = make_event_gru_vmem_tb_op(interpret=True)
        y_tb = jax.jit(
            lambda p: event_gru_forward(
                p, ev, el, gru_fp32_matmul=False, custom_gru_tb_fn=tb_op, retro_event_pool=True
            )
        )(params)
        tb_err = float(jnp.max(jnp.abs(y_tb.astype(jnp.float32) - y_ref_bf.astype(jnp.float32))))
        assert tb_err <= 1.5e-2, f"TB path max_abs={tb_err}"

        base_fused_op = make_event_gru_fused_vmem_op(interpret=True, retro_event_pool=False)
        y_via_auto = jax.jit(
            lambda p: event_gru_forward(
                p,
                ev,
                el,
                gru_fp32_matmul=False,
                custom_gru_fused_fn=base_fused_op,
                retro_event_pool=True,
            )
        )(params)
        np.testing.assert_array_equal(np.asarray(y_via_auto), np.asarray(y_vmem_bf))
        y_pad40 = jax.jit(
            lambda p: event_gru_fused_vmem(
                p, ev, el, op=base_fused_op, return_padded_40=True, retro_event_pool=True
            )
        )(params)
        assert y_pad40.shape[1] == 40
        np.testing.assert_array_equal(np.asarray(y_pad40[:B, :SEQ_LEN, :]), np.asarray(y_vmem_bf))

    return {
        "fwd_err_f32": fwd_err_f32,
        "fwd_err_bf": fwd_err_bf,
        "max_grad_rel_bf": max_grad_rel_bf,
        "tile33_diff_vmem": tile33_diff_vmem,
    }


def test_vmem_fwd_bwd_parity_and_seat_match_invariance() -> None:
    """Verify exact Fwd + Bwd (all 10 grads) parity on T=72 (single-pass) & T=96 (sub-tiled)."""
    for t_total, do_f32, do_extra in ((72, True, True), (96, False, False)):
        stats = _run_vmem_fwd_bwd_parity_for_t(
            t_total, check_fp32=do_f32, check_extra_dispatch=do_extra
        )
        print(
            f"  [PASS] T={t_total}: fwd_f32={stats['fwd_err_f32']:.4e} "
            f"fwd_bf16={stats['fwd_err_bf']:.4e} max_grad_rel_bf16={stats['max_grad_rel_bf']:.4e} "
            f"tile33_delta={stats['tile33_diff_vmem']:.4e}"
        )


def test_s3_equivariance_6_perms() -> None:
    """Verify exact 0.000 6-perm S3 suit-permutation equivariance for retro_event_pool=True."""
    rng = np.random.default_rng(20260731)
    B, T = 4, 72
    lens = [0, 14, 41, 72]
    ev, el = _make_random_events(rng, B, T, lens, dirty_reserved=False)

    cfg = V72ModelConfig.from_preset(
        "5m_clean",
        enable_s3_equiv=True,
        retro_event_pool=True,
    )
    params = project_s3_equiv_params(init_model_params(cfg, seed=123))

    run_jax = jax.jit(
        lambda e: event_gru_forward(params, e, el, gru_fp32_matmul=True, retro_event_pool=True)
    )
    run_vmem = jax.jit(
        lambda e: event_gru_fused_vmem(
            params, e, el, fp32_matmul=False, interpret=True, retro_event_pool=True
        )
    )

    base_ni = np.asarray(compute_next_info(ev, el))
    base_jax = np.asarray(run_jax(ev), dtype=np.float32)
    base_vmem = np.asarray(run_vmem(ev), dtype=np.float32)

    for p_id in range(S3_NUM_PERMS):
        ev_p = permute_events_u32(ev, p_id)
        ni_p = np.asarray(compute_next_info(ev_p, el))
        np.testing.assert_array_equal(ni_p, base_ni)

        gather_idx = np.asarray(S3_TOKEN39_GATHER[p_id], dtype=np.int32)
        out_jax_p = np.asarray(run_jax(ev_p), dtype=np.float32)
        expected_jax = base_jax[:, gather_idx, :]
        max_err_jax = float(np.max(np.abs(out_jax_p - expected_jax)))
        assert max_err_jax == 0.0, f"S3 perm {p_id} pure-JAX max_err={max_err_jax}"

        out_vmem_p = np.asarray(run_vmem(ev_p), dtype=np.float32)
        expected_vmem = base_vmem[:, gather_idx, :]
        max_err_vmem = float(np.max(np.abs(out_vmem_p - expected_vmem)))
        assert max_err_vmem == 0.0, f"S3 perm {p_id} VMEM max_err={max_err_vmem}"


def _walk_pallas_calls(closed_jaxpr: Any) -> list[Any]:
    out: list[Any] = []

    def _visit(jxr: Any) -> None:
        for e in jxr.eqns:
            if e.primitive.name == "pallas_call":
                out.append(e)
            for v in e.params.values():
                if hasattr(v, "eqns"):
                    _visit(v)
                elif hasattr(v, "jaxpr") and hasattr(v.jaxpr, "eqns"):
                    _visit(v.jaxpr)

    _visit(closed_jaxpr.jaxpr if hasattr(closed_jaxpr, "jaxpr") else closed_jaxpr)
    return out


def _compute_vmem_mib(eqn: Any) -> dict[str, Any]:
    gm = eqn.params["grid_mapping"]
    cp = eqn.params["compiler_params"]
    name = eqn.params.get("name") or "<unnamed>"
    n_grid = len(gm.grid)
    n_in = gm.num_inputs
    n_out = gm.num_outputs
    n_scratch = gm.num_scratch_operands

    def _bytes_pair(aval: Any) -> tuple[int, int]:
        if not hasattr(aval, "shape") or not hasattr(aval, "dtype"):
            return 0, 0
        try:
            bpe = int(np.dtype(aval.dtype).itemsize)
        except TypeError:
            return 0, 0
        shape = tuple(int(d) for d in aval.shape)
        logical = int(math.prod(shape)) * bpe
        if len(shape) >= 2:
            p_rows = ((shape[-2] + 7) // 8) * 8
            p_cols = ((shape[-1] + 127) // 128) * 128
            lead = int(math.prod(shape[:-2])) if len(shape) > 2 else 1
            physical = lead * p_rows * p_cols * bpe
        else:
            physical = logical
        return logical, physical

    def _is_grid_varying(bm: Any) -> bool:
        if n_grid == 0 or bm.index_map_jaxpr is None:
            return False
        ij = bm.index_map_jaxpr.jaxpr
        grid_ids = {id(v) for v in ij.invars[:n_grid]}
        used_ids = {id(v) for v in ij.outvars}
        for e in ij.eqns:
            used_ids.update(id(v) for v in e.invars)
        return bool(grid_ids & used_ids)

    def _is_hbm(aval: Any) -> bool:
        ms = getattr(aval, "memory_space", None)
        return ms is not None and "HBM" in str(ms).upper()

    n_pref = getattr(gm, "num_index_operands", 0)
    inner_invars = eqn.params["jaxpr"].invars
    in_avals = [v.aval for v in inner_invars[n_pref : n_pref + n_in]]
    out_avals = [v.aval for v in inner_invars[n_pref + n_in : n_pref + n_in + n_out]]
    scr_avals = [
        v.aval for v in inner_invars[n_pref + n_in + n_out : n_pref + n_in + n_out + n_scratch]
    ]

    log_tot = 0
    phy_tot = 0
    for idx, aval in enumerate(in_avals):
        if _is_hbm(aval):
            continue
        mult = 2 if _is_grid_varying(gm.block_mappings[idx]) else 1
        lb, pb = _bytes_pair(aval)
        log_tot += lb * mult
        phy_tot += pb * mult
    for idx, aval in enumerate(out_avals):
        if _is_hbm(aval):
            continue
        mult = 2 if _is_grid_varying(gm.block_mappings[n_in + idx]) else 1
        lb, pb = _bytes_pair(aval)
        log_tot += lb * mult
        phy_tot += pb * mult
    for aval in scr_avals:
        if _is_hbm(aval):
            continue
        lb, pb = _bytes_pair(aval)
        log_tot += lb
        phy_tot += pb

    mib = 1024.0 * 1024.0
    limit_b = getattr(cp, "vmem_limit_bytes", None)
    return {
        "name": name,
        "logical_mib": log_tot / mib,
        "physical_mib": phy_tot / mib,
        "limit_mib": (limit_b / mib) if limit_b is not None else None,
    }


def _export_and_audit_mosaic(fn: Any, *specs: Any) -> tuple[str, dict[str, str]]:
    dev = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev
    )
    orig_pc = pl.pallas_call
    buf = io.StringIO()
    try:

        def _dbg_pc(*args: Any, **kwargs: Any) -> Any:
            kwargs["debug"] = True
            return orig_pc(*args, **kwargs)

        pl.pallas_call = _dbg_pc
        egv._CACHED_FUSED_OPS.clear()
        with contextlib.redirect_stdout(buf), jax.sharding.use_abstract_mesh(mesh):
            exp = jax_export.export(jax.jit(fn), platforms=("tpu",))(*specs)
            hlo_text = exp.mlir_module()
    finally:
        pl.pallas_call = orig_pc
        egv._CACHED_FUSED_OPS.clear()

    mods: dict[str, str] = {}
    parts = buf.getvalue().split("The Mosaic module for pallas_call ")
    for p in parts[1:]:
        hdr = p.splitlines()[0].split(" at ")[0].strip()
        mlines = []
        for ln in p.splitlines()[1:]:
            if ln.startswith("The kernel jaxpr"):
                break
            mlines.append(ln)
        mods[hdr] = "\n".join(mlines)
    return hlo_text, mods


def _assert_clean_mosaic_mlir(name: str, mlir_text: str) -> None:
    for ln in mlir_text.splitlines():
        if "tpu.matmul" in ln:
            ts = re.findall(r"vector<[^>]+>", ln)
            assert ("f32>" not in ts[0]) and ("f32>" not in ts[1]), (
                f"{name}: mixed F32xBF16 matmul: {ln.strip()}"
            )
        m_op = re.search(r"=\s*([a-z0-9_]+\.[a-z0-9_]+)\b", ln)
        if m_op is not None:
            op = m_op.group(1)
            if "i1>" in ln and any(k in op for k in ("shape_cast", "extract", "concatenate")):
                raise AssertionError(f"{name}: illegal i1 op ({op}): {ln.strip()}")
            if (
                "i1>" in ln
                and op == "vector.broadcast"
                and ("x1xi1>" not in ln and "<1x" not in ln)
            ):
                raise AssertionError(f"{name}: illegal non-2D i1 broadcast: {ln.strip()}")


def test_offline_tpu_v6e_mosaic_export_and_vmem_budget() -> None:
    """Verify exact 0 extra VMEM / 0 extra HBM & clean TPU v6 lite Mosaic MLIR (T=72, 96, 112)."""
    W, B = 512, 2048
    eg_specs = {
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
    }
    el_s = jax.ShapeDtypeStruct((B,), jnp.int32)
    dy_s = jax.ShapeDtypeStruct((B, SEQ_LEN, W), jnp.bfloat16)

    # Exact VMEM parity on production W=512, B=2048, T=96 (35.445 / 41.445 / 77.250 MiB)
    ev96_s = jax.ShapeDtypeStruct((B, 96), jnp.uint32)
    op_base = make_event_gru_fused_vmem_op(interpret=False, retro_event_pool=False)
    op_retro = make_event_gru_fused_vmem_op(interpret=False, retro_event_pool=True)

    def _trace_vmem(op: Any, ev_s: Any) -> dict[str, dict[str, Any]]:
        def _ro(p: Any, ev: Any, el: Any) -> Any:
            return event_gru_fused_vmem(p, ev, el, op=op)

        def _tr(p: Any, ev: Any, el: Any, dy: Any) -> Any:
            return jax.grad(
                lambda pp: jnp.sum(
                    event_gru_fused_vmem(pp, ev, el, op=op).astype(jnp.float32)
                    * dy.astype(jnp.float32)
                )
            )(p)

        out: dict[str, dict[str, Any]] = {}
        for eqn in _walk_pallas_calls(jax.make_jaxpr(jax.jit(_ro))(eg_specs, ev_s, el_s)):
            b = _compute_vmem_mib(eqn)
            if b["name"] == "hydra_event_gru_fwd":
                out["fwd_rollout"] = b
        for eqn in _walk_pallas_calls(jax.make_jaxpr(jax.jit(_tr))(eg_specs, ev_s, el_s, dy_s)):
            b = _compute_vmem_mib(eqn)
            if b["name"] == "hydra_event_gru_fwd":
                out["fwd_train"] = b
            elif b["name"] == "hydra_event_gru_bwd":
                out["bwd"] = b
        return out

    vmem_base = _trace_vmem(op_base, ev96_s)
    vmem_retro = _trace_vmem(op_retro, ev96_s)
    expected_96 = {"fwd_rollout": 35.445, "fwd_train": 41.445, "bwd": 77.250}
    for phase, exp_mib in expected_96.items():
        assert vmem_retro[phase]["logical_mib"] == vmem_base[phase]["logical_mib"]
        assert vmem_retro[phase]["physical_mib"] == vmem_base[phase]["physical_mib"]
        assert vmem_retro[phase]["limit_mib"] == 92.0
        assert abs(vmem_retro[phase]["physical_mib"] - exp_mib) < 0.05, (
            f"{phase}: got {vmem_retro[phase]['physical_mib']:.3f} MiB != {exp_mib:.3f} MiB"
        )
        print(
            f"  [VMEM W=512 B=2048 T=96] {phase:<12s}: "
            f"base={vmem_base[phase]['physical_mib']:.3f} MiB | "
            f"retro={vmem_retro[phase]['physical_mib']:.3f} MiB | "
            f"delta={vmem_retro[phase]['physical_mib'] - vmem_base[phase]['physical_mib']:+.3f} MiB "
            f"(limit={vmem_retro[phase]['limit_mib']:.1f} MiB)"
        )

    # Offline TPU v6 lite Mosaic MLIR export across T=72, T=96, T=112 (Rollout Fwd + Train Fwd/Bwd)
    for t_tot in (72, 96, 112):
        ev_s = jax.ShapeDtypeStruct((B, t_tot), jnp.uint32)

        def _fn_ro(p: Any, ev: Any, el: Any) -> Any:
            return event_gru_fused_vmem(p, ev, el, retro_event_pool=True)

        def _fn_tr(p: Any, ev: Any, el: Any, dy: Any) -> Any:
            return jax.grad(
                lambda pp: jnp.sum(
                    event_gru_fused_vmem(pp, ev, el, retro_event_pool=True).astype(jnp.float32)
                    * dy.astype(jnp.float32)
                )
            )(p)

        hlo_ro, mods_ro = _export_and_audit_mosaic(_fn_ro, eg_specs, ev_s, el_s)
        assert "stablehlo.scatter" not in hlo_ro
        assert set(mods_ro) == {"hydra_event_gru_fwd"}
        _assert_clean_mosaic_mlir(f"fwd_rollout_T{t_tot}", mods_ro["hydra_event_gru_fwd"])

        hlo_tr, mods_tr = _export_and_audit_mosaic(_fn_tr, eg_specs, ev_s, el_s, dy_s)
        assert "stablehlo.scatter" not in hlo_tr
        assert set(mods_tr) == {"hydra_event_gru_fwd", "hydra_event_gru_bwd"}
        for mname, mtxt in mods_tr.items():
            _assert_clean_mosaic_mlir(f"{mname}_T{t_tot}", mtxt)


def test_safetensors_metadata_cli_and_zero_regression(tmp_path: Path | None = None) -> None:
    """Verify safetensors metadata round-trip, 0 extra params, CLI wiring & retro=False bit-exactness."""
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as td:
            test_safetensors_metadata_cli_and_zero_regression(Path(td))
        return
    cfg_base = V72ModelConfig.from_preset("5m_clean", retro_event_pool=False)
    cfg_retro = V72ModelConfig.from_preset("5m_clean", retro_event_pool=True)
    assert cfg_base.retro_event_pool is False
    assert cfg_retro.retro_event_pool is True
    assert expected_param_specs(cfg_retro) == expected_param_specs(cfg_base)

    p_base = init_model_params(cfg_base, seed=99)
    p_retro = init_model_params(cfg_retro, seed=99)
    assert count_params(p_retro) == count_params(p_base)
    for k in p_base:
        np.testing.assert_array_equal(np.asarray(p_base[k]), np.asarray(p_retro[k]))

    # Safetensors round-trip: retro=True stamps "retro_event_pool": "true"; retro=False omits it!
    p_base_path = tmp_path / "actor_base.safetensors"
    p_retro_path = tmp_path / "actor_retro.safetensors"
    save_safetensors_params(p_base_path, p_base, cfg=cfg_base)
    save_safetensors_params(p_retro_path, p_retro, cfg=cfg_retro)

    meta_base = load_safetensors_metadata(p_base_path)
    meta_retro = load_safetensors_metadata(p_retro_path)
    assert "retro_event_pool" not in meta_base
    assert meta_retro.get("retro_event_pool") == "true"

    for path, expected_retro in ((p_base_path, False), (p_retro_path, True)):
        with st_safe_open(str(path), framework="numpy") as fh:
            keys = list(fh.keys())
            shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in keys}
            meta = dict(fh.metadata() or {})
        inferred = infer_model_cfg_from_ckpt(keys, shapes, metadata=meta)
        assert inferred.retro_event_pool is expected_retro
        loaded = load_safetensors_params(path, inferred, strict=True)
        assert len(loaded) == len(p_base)

    # Full forward_model smoke with retro_event_pool=True vs False (and default=False bit-exactness)
    rng = np.random.default_rng(777)
    B = 4
    tok = jnp.asarray(
        rng.normal(0.0, 0.2, (B, SEQ_LEN, cfg_base.wire_width)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    ev, el = _make_random_events(rng, B, 72, [0, 8, 24, 55])
    desc = np.full((B, 32, 16), -1, dtype=np.int8)
    for b in range(B):
        for k in range(4):
            desc[b, k, 0] = k
            desc[b, k, 1] = 1
            desc[b, k, 3] = k * 3
            desc[b, k, 7] = k * 3
    lcs = jnp.full((B,), 4, dtype=jnp.int32)

    out_default = forward_model(
        p_base,
        V72ModelConfig.from_preset("5m_clean"),
        tok,
        events_u32=ev,
        event_lens=el,
        desc_bk=jnp.asarray(desc),
        legal_counts=lcs,
        return_dense_bk=True,
        skip_belief_heads=True,
        kernel_ops={},
    )
    out_false = forward_model(
        p_base,
        cfg_base,
        tok,
        events_u32=ev,
        event_lens=el,
        desc_bk=jnp.asarray(desc),
        legal_counts=lcs,
        return_dense_bk=True,
        skip_belief_heads=True,
        kernel_ops={},
    )
    out_true = forward_model(
        p_retro,
        cfg_retro,
        tok,
        events_u32=ev,
        event_lens=el,
        desc_bk=jnp.asarray(desc),
        legal_counts=lcs,
        return_dense_bk=True,
        skip_belief_heads=True,
        kernel_ops={},
    )
    assert out_default.action_logits is not None and out_false.action_logits is not None
    assert out_true.action_logits is not None
    np.testing.assert_array_equal(
        np.asarray(out_default.action_logits), np.asarray(out_false.action_logits)
    )
    assert float(jnp.max(jnp.abs(out_true.action_logits - out_false.action_logits))) > 1e-4

    # CLI & metadata wiring: train_bc_tpu_v72.py
    bc_mod = _load_script_module("hydra3_tpu/scripts/train_bc_tpu_v72.py", "_test_train_bc_mod")
    bc_args_off = bc_mod.parse_args(["--synthetic-bench"])
    bc_args_on = bc_mod.parse_args(["--synthetic-bench", "--retro-event-pool"])
    assert bc_args_off.retro_event_pool is False
    assert bc_args_on.retro_event_pool is True
    a_cfg_on, q_cfg_on = bc_mod.build_model_configs(preset="5m_clean", retro_event_pool=True)
    assert a_cfg_on.retro_event_pool is True and q_cfg_on.retro_event_pool is True
    bc_meta_off = bc_mod.build_bc_ckpt_metadata(
        cfg=cfg_base,
        bc_cfg=bc_mod.BcTrainConfig(),
        git_sha="deadbeef",
        step=1,
        total_decisions=8192,
        is_ema=False,
        ema_kind="raw",
    )
    bc_meta_on = bc_mod.build_bc_ckpt_metadata(
        cfg=a_cfg_on,
        bc_cfg=bc_mod.BcTrainConfig(),
        git_sha="deadbeef",
        step=1,
        total_decisions=8192,
        is_ema=False,
        ema_kind="raw",
    )
    assert "retro_event_pool" not in bc_meta_off
    assert bc_meta_on.get("retro_event_pool") == "true"

    # CLI, init auto-detect & resume reconciliation: train_tpu_v72.py
    rl_mod = _load_script_module("hydra3_tpu/scripts/train_tpu_v72.py", "_test_train_rl_mod")
    rl_args_off = rl_mod.parse_args(["--tables-dir", "mahcu/assets", "--out-dir", str(tmp_path)])
    rl_args_on = rl_mod.parse_args(
        ["--tables-dir", "mahcu/assets", "--out-dir", str(tmp_path), "--retro-event-pool"]
    )
    assert rl_args_off.retro_event_pool is False
    assert rl_args_on.retro_event_pool is True
    assert "retro_event_pool" in rl_args_on._explicit_arch_flags
    assert "retro_event_pool" not in rl_args_off._explicit_arch_flags

    # Auto-detect from retro checkpoint when flag omitted
    assert rl_mod.resolve_retro_event_pool(rl_args_off, init_actor_path=str(p_retro_path)) is True
    assert rl_args_off.retro_event_pool is True

    # Resume reconciliation: restores saved retro_event_pool=True when omitted, fails on explicit conflict
    rl_resume_auto = rl_mod.parse_args(["--tables-dir", "mahcu/assets", "--out-dir", str(tmp_path)])
    rl_mod._reconcile_resume_arch_flags(
        rl_resume_auto,
        {"retro_event_pool": True},
        {},
        resume_dir=tmp_path,
    )
    assert rl_resume_auto.retro_event_pool is True

    rl_resume_conflict = rl_mod.parse_args(
        ["--tables-dir", "mahcu/assets", "--out-dir", str(tmp_path), "--retro-event-pool"]
    )
    raised_conflict = False
    try:
        rl_mod._reconcile_resume_arch_flags(
            rl_resume_conflict,
            {"retro_event_pool": False},
            {},
            resume_dir=tmp_path,
        )
    except ValueError as exc:
        assert "retro_event_pool" in str(exc)
        raised_conflict = True
    assert raised_conflict, "Expected ValueError on explicit --retro-event-pool resume conflict"

    assert "retro_event_pool" not in rl_mod._cfg_meta_flags(cfg_base)
    assert rl_mod._cfg_meta_flags(cfg_retro).get("retro_event_pool") is True
    rl_meta_on = rl_mod._build_ckpt_metadata(
        git_sha="deadbeef",
        preset="5m_clean",
        backend="tier2",
        is_ema=True,
        ema_kind="ema",
        gen=1,
        total_decisions=65536,
        opt_mode="pion",
        use_muon=True,
        **rl_mod._cfg_meta_flags(cfg_retro),
    )
    rl_meta_off = rl_mod._build_ckpt_metadata(
        git_sha="deadbeef",
        preset="5m_clean",
        backend="tier2",
        is_ema=True,
        ema_kind="ema",
        gen=1,
        total_decisions=65536,
        opt_mode="pion",
        use_muon=True,
        **rl_mod._cfg_meta_flags(cfg_base),
    )
    assert rl_meta_on.get("retro_event_pool") == "true"
    assert "retro_event_pool" not in rl_meta_off


if __name__ == "__main__":
    t_all = time.perf_counter()
    for _fn in (
        test_next_info_edge_cases,
        test_offline_tpu_v6e_mosaic_export_and_vmem_budget,
        test_safetensors_metadata_cli_and_zero_regression,
        test_s3_equivariance_6_perms,
        test_vmem_fwd_bwd_parity_and_seat_match_invariance,
    ):
        t0 = time.perf_counter()
        _fn()
        print(f"[PASS] {_fn.__name__} ({time.perf_counter() - t0:.2f}s)", flush=True)
    print(f"ALL RETROSPECTIVE EVENT POOLING TESTS PASSED in {time.perf_counter() - t_all:.2f}s!")
