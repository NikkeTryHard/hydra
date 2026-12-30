"""Wave-8 Rank 2 (Option A) Unit, Parity, Race-Detection, Mosaic MLIR & C++ Host Pool Test Suite.

Covers:
1. `edit_scorer_all_k_vmem` Fwd + Bwd (`d_encoded` + every scorer parameter) vs
   `model.py:edit_scorer_forward` under `interpret=True` (`detect_races=True`) in both exact FP32
   and production BF16 across edge cases (`n_cand=0/1/32`, `ed0==ed1`, Ankan, Chi, null pri/src,
   Actor & PrivQ, `return_q_rank4=True/False`, `emit_regret_head=True/False`, `desc_bk` direct &
   `gather_desc_bk` fallback, `return_dense_bk=True/False`).
2. Production batch sizes `B = 192, 444, 512, 2048` (both divisible and non-divisible by 28/112)
   for both `edit_scorer_all_k_vmem` and `edit_scorer_chosen_vmem`.
3. `edit_scorer_chosen_vmem` Fwd + Bwd vs `model.py:edit_scorer_chosen_forward` under
   `detect_races=True` (`[B, 16]` and `[B, 1, 16]`, Actor & PrivQ, `emit_regret_head=True/False`).
4. Offline TPU v6e (`TPU v6 lite`) Mosaic lowering verification: zero `stablehlo.while`
   (no `searchsorted`), zero `stablehlo.scatter`, zero `stablehlo.gather` on `desc_bk` path,
   zero `i1` reshapes/slices/broadcasts, zero non-`(8, 128)` VMEM loads, explicit XProf LLO
   kernel names, compact StableHLO eqn counts, and verified `<= 96 MiB` VMEM budget.
5. C++ host pool (`_mahcu_tpu_ext`) bit-for-bit verification of `desc_bk`, `tok_pub_pad128_u16`,
   and `pack_partitioned_step` (both `fits=True` and overflow `fits=False`, `bool` and `uint8`
   masks) across real simulated MahCu games + end-to-end `edit_scorer_all_k_vmem` parity.

Run strictly with `JAX_PLATFORMS=cpu` so local RTX 5070 GPU is never touched:
    JAX_PLATFORMS=cpu PYTHONPATH=hydra3_tpu:/home/cachybtw/tmp/build_mahcu_tpu_w8a:/home/cachybtw/tmp/pydeps_w8a \\
        python3 -m pytest -s hydra3_tpu/tests/test_edit_scorer_vmem.py
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, V72ModelConfig
from hydra3_tpu.kernels import edit_scorer_vmem as esv
from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.edit_scorer_vmem import (
    edit_scorer_all_k_vmem,
    edit_scorer_chosen_vmem,
    gather_desc_bk,
    make_edit_scorer_vmem_ops,
)
from hydra3_tpu.model import (
    _bf16,
    _decode_edit_desc,
    _f32,
    edit_scorer_chosen_forward,
    edit_scorer_forward,
)
from hydra3_tpu.safetensors_io import init_model_params
from jax import export, lax
from jax._src import mesh as jax_mesh


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(_f32(a) - _f32(b))))


def _rel(a: jax.Array, b: jax.Array) -> float:
    af, bf = _f32(a), _f32(b)
    return float(jnp.linalg.norm(af - bf) / jnp.maximum(jnp.linalg.norm(af), 1.0e-8))


def _make_scorer_params(
    is_priv: bool, seed: int
) -> tuple[V72ModelConfig, dict[str, jax.Array], list[str]]:
    cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=is_priv)
    params = init_model_params(cfg, seed=seed)
    sc_keys = [k for k in params if k.startswith("scorer.")]
    rng = np.random.default_rng(seed + 55)
    sc_params: dict[str, jax.Array] = {}
    for k in sc_keys:
        v = params[k]
        if float(jnp.linalg.norm(_f32(v))) == 0.0:
            v = jnp.asarray(rng.normal(0.0, 0.1, v.shape).astype(np.float32))
        sc_params[k] = v
    return cfg, sc_params, sc_keys


def _make_rich_edit_batch(
    rng: np.random.Generator,
    B: int,
    lcs_arr: np.ndarray,
    *,
    seed_edge_cases: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Generate compact + dense `desc_bk` batches with explicit Riichi Mahjong edge cases."""
    offs = np.zeros(B, dtype=np.int32)
    running = 0
    for b in range(B):
        offs[b] = running
        running += int(lcs_arr[b])
    TC = max(running + 19, 64)
    desc = np.full((TC, 16), -1, dtype=np.int8)
    desc_bk = np.zeros((B, 32, 16), dtype=np.int8)
    gid = np.full((TC,), B + 7, dtype=np.int32)

    for b in range(B):
        lc = int(lcs_arr[b])
        for k in range(lc):
            idx = offs[b] + k
            gid[idx] = b
            row = np.full((16,), -1, dtype=np.int8)
            row[0] = np.int8(k)
            row[1] = np.int8(rng.integers(0, 13))
            row[2] = np.int8(rng.integers(-1, 4))
            row[3] = np.int8(rng.integers(-1, 34))
            row[4:7] = rng.integers(0, 2, size=3, dtype=np.int8)
            n_rem = int(rng.integers(0, 5))
            for r in range(n_rem):
                row[7 + r] = np.int8(rng.integers(0, 34)) if r < 2 else row[7]
                row[11 + r] = np.int8(rng.integers(0, 2))
            row[15] = np.int8(rng.integers(0, 2))
            desc[idx] = row
            desc_bk[b, k] = row

    if seed_edge_cases:
        # Find a game with >= 8 legal candidates and inject explicit edge cases!
        rich_games = np.flatnonzero(lcs_arr >= 8)
        if rich_games.size > 0:
            bg = int(rich_games[0])
            edge_rows = [
                # 0: Pon (ed0 == ed1 == 5), red tile ONLY in slot 1!
                [0, 5, 2, 5, 1, 0, 1, 5, 5, -1, -1, 0, 1, 0, 0, 1],
                # 1: Ankan (all 4 slots equal == 13), red tile in slot 3!
                [1, 7, -1, 13, 0, 1, 0, 13, 13, 13, 13, 0, 0, 0, 1, 0],
                # 2: Chi (2 distinct tiles 4 and 6, BOTH red -> oh_cnt[0]=2, red_sum=2!)
                [2, 4, 3, 5, 1, 1, 1, 4, 6, -1, -1, 1, 1, 0, 0, 1],
                # 3: Null primary & null seat & 0 removals (Pass/Ryuukyoku)
                [3, 0, -1, -1, 1, 0, 0, -1, -1, -1, -1, 1, 1, 1, 1, 0],
                # 4: Synthetic 3-distinct removals [4, 4, 6, 7] (verifies exact parity with model.py)
                [4, 8, 1, 22, 0, 0, 1, 4, 4, 6, 7, 0, 1, 1, 0, 1],
                # 5: Out-of-range kind (-3 -> clip 0) & pri=34 (invalid) & src=4 (invalid)
                [5, -3, 4, 34, 1, 1, 1, 33, -1, -1, -1, 0, 0, 0, 0, 1],
                # 6: High kind (25 -> clip 12) & tile 0 & tile 33 boundary
                [6, 25, 0, 0, 0, 1, 0, 0, 33, -1, -1, 0, 0, 0, 0, 0],
                # 7: All negative bytes (-128 / -1 sentinel stress)
                [7, -1, -128, -1, -1, -1, -1, -1, -128, -1, -1, -1, -1, -1, -1, -1],
            ]
            for k, rvals in enumerate(edge_rows):
                arr = np.asarray(rvals, dtype=np.int8)
                desc[offs[bg] + k] = arr
                desc_bk[bg, k] = arr

    return (
        jnp.asarray(desc),
        jnp.asarray(gid),
        jnp.asarray(offs),
        jnp.asarray(lcs_arr, dtype=jnp.int32),
        jnp.asarray(desc_bk),
    )


def _ref_all_k_pure_fp32(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    encoded: jax.Array,
    desc_bk: jax.Array,
    legal_counts: jax.Array,
    *,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
    return_q_rank4: bool | None = None,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """Pure-FP32 reference of `model.edit_scorer_forward` on dense `[B, 32, 16]` for exact VJP check."""
    tiles = _f32(encoded[:, 0:34, :])
    seats = _f32(encoded[:, 34:38, :])
    glob = _f32(encoded[:, 38, :])
    tp = lax.dot_general(
        tiles,
        _f32(params["scorer.w_tile_prim"]),
        (((2,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    )
    te = lax.dot_general(
        tiles,
        _f32(params["scorer.w_tile_edit"]),
        (((2,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    )
    sp = lax.dot_general(
        seats,
        _f32(params["scorer.w_seat"]),
        (((2,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    )
    gp = lax.dot_general(
        glob,
        _f32(params["scorer.w_glob"]),
        (((1,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    )

    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
    valid_bk = slot_k < jnp.clip(legal_counts.astype(jnp.int32), 0, 32)[:, None]
    w_shared, pri_safe, pri_ok, src_safe, src_ok, rem_f_safe, is_first, _ = _decode_edit_desc(
        desc_bk.astype(jnp.int32)
    )
    shared_tbl = jnp.concatenate(
        [
            _f32(params["scorer.b"])[None, :],
            _f32(params["scorer.null_prim"])[None, :],
            _f32(params["scorer.null_seat"])[None, :],
            _f32(params["scorer.kind_emb"]),
            _f32(params["scorer.scal_emb"]),
            _f32(params["scorer.edit_cnt_emb"]),
            _f32(params["scorer.edit_red_emb"])[None, :],
        ],
        axis=0,
    )
    vf = valid_bk[..., None].astype(jnp.float32)
    m_pri = jax.nn.one_hot(pri_safe, 34, dtype=jnp.float32) * (valid_bk & pri_ok)[..., None].astype(
        jnp.float32
    )
    m_ed = jnp.sum(
        jax.nn.one_hot(rem_f_safe[:, :, :2], 34, dtype=jnp.float32)
        * (valid_bk[:, :, None] & is_first[:, :, :2])[..., None].astype(jnp.float32),
        axis=2,
    )
    m_src = jax.nn.one_hot(src_safe, 4, dtype=jnp.float32) * (valid_bk & src_ok)[..., None].astype(
        jnp.float32
    )
    state_73 = jnp.concatenate([tp, te, sp, gp[:, None, :]], axis=1)
    M_all = jnp.concatenate([m_pri, m_ed, m_src, vf], axis=-1)
    s_state = lax.dot_general(
        M_all, state_73, (((2,), (1,)), ((0,), (0,))), precision=lax.Precision.HIGHEST
    )
    s_shared = lax.dot_general(
        w_shared * vf, shared_tbl, (((2,), (0,)), ((), ())), precision=lax.Precision.HIGHEST
    )
    a_bk = s_state + s_shared
    h1 = jax.nn.silu(a_bk)
    v = (
        lax.dot_general(
            h1,
            _f32(params["scorer.w_mid"]),
            (((2,), (1,)), ((), ())),
            precision=lax.Precision.HIGHEST,
        )
        + _f32(params["scorer.b_mid"])
        + h1
    )
    h2 = jax.nn.silu(v)

    has_q4 = "scorer.w_q_rank4" in params
    use_q4 = (
        (cfg.is_priv_qcritic and cfg.enable_dist_q_rank4 and has_q4)
        if return_q_rank4 is None
        else (return_q_rank4 and has_q4)
    )
    vf2 = valid_bk.astype(jnp.float32)
    if use_q4:
        q_rk4 = (
            lax.dot_general(
                h2,
                _f32(params["scorer.w_q_rank4"]),
                (((2,), (1,)), ((), ())),
                precision=lax.Precision.HIGHEST,
            )
            + _f32(params["scorer.b_q_rank4"])
        ) * vf2[..., None]
        u4_vec = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32) if u4 is None else _f32(u4)
        logits = jnp.sum(jax.nn.softmax(q_rk4, axis=-1) * u4_vec, axis=-1) * vf2
        reg = None
        if emit_regret_head:
            reg = (
                lax.dot_general(
                    h2,
                    _f32(params["scorer.w_out"])[None, :],
                    (((2,), (1,)), ((), ())),
                    precision=lax.Precision.HIGHEST,
                )[..., 0]
                + _f32(params["scorer.b_out"])[0]
            ) * vf2
        return logits, q_rk4, reg
    raw = (
        lax.dot_general(
            h2,
            _f32(params["scorer.w_out"])[None, :],
            (((2,), (1,)), ((), ())),
            precision=lax.Precision.HIGHEST,
        )[..., 0]
        + _f32(params["scorer.b_out"])[0]
    )
    cap = 0.0 if cfg.is_priv_qcritic else cfg.logit_softcap
    logits = (cap * jnp.tanh(raw / cap) if cap > 0.0 else raw) * vf2
    return logits, None, None


def _ref_chosen_pure_fp32(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    encoded: jax.Array,
    chosen_desc: jax.Array,
    *,
    u4: jax.Array | None = None,
    emit_regret_head: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    tiles = _f32(encoded[:, 0:34, :])
    seats = _f32(encoded[:, 34:38, :])
    glob = _f32(encoded[:, 38, :])
    w_shared, pri_safe, pri_ok, src_safe, src_ok, rem_f_safe, is_first, _ = _decode_edit_desc(
        chosen_desc.astype(jnp.int32)
    )
    shared_tbl = jnp.concatenate(
        [
            _f32(params["scorer.b"])[None, :],
            _f32(params["scorer.null_prim"])[None, :],
            _f32(params["scorer.null_seat"])[None, :],
            _f32(params["scorer.kind_emb"]),
            _f32(params["scorer.scal_emb"]),
            _f32(params["scorer.edit_cnt_emb"]),
            _f32(params["scorer.edit_red_emb"])[None, :],
        ],
        axis=0,
    )
    oh_pri = jax.nn.one_hot(pri_safe, 34, dtype=jnp.float32) * pri_ok[:, None].astype(jnp.float32)
    t_pri = jnp.einsum("bt,btw->bw", oh_pri, tiles, precision=lax.Precision.HIGHEST)
    p_pri = lax.dot_general(
        t_pri,
        _f32(params["scorer.w_tile_prim"]),
        (((1,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    ) * pri_ok[:, None].astype(jnp.float32)

    oh_ed0 = jax.nn.one_hot(rem_f_safe[:, 0], 34, dtype=jnp.float32) * is_first[:, 0:1].astype(
        jnp.float32
    )
    oh_ed1 = jax.nn.one_hot(rem_f_safe[:, 1], 34, dtype=jnp.float32) * is_first[:, 1:2].astype(
        jnp.float32
    )
    t_ed0 = jnp.einsum("bt,btw->bw", oh_ed0, tiles, precision=lax.Precision.HIGHEST)
    t_ed1 = jnp.einsum("bt,btw->bw", oh_ed1, tiles, precision=lax.Precision.HIGHEST)
    p_ed = lax.dot_general(
        t_ed0,
        _f32(params["scorer.w_tile_edit"]),
        (((1,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    ) * is_first[:, 0:1].astype(jnp.float32) + lax.dot_general(
        t_ed1,
        _f32(params["scorer.w_tile_edit"]),
        (((1,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    ) * is_first[:, 1:2].astype(jnp.float32)
    oh_src = jax.nn.one_hot(src_safe, 4, dtype=jnp.float32) * src_ok[:, None].astype(jnp.float32)
    s_src = jnp.einsum("bs,bsw->bw", oh_src, seats, precision=lax.Precision.HIGHEST)
    p_src = lax.dot_general(
        s_src,
        _f32(params["scorer.w_seat"]),
        (((1,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    ) * src_ok[:, None].astype(jnp.float32)
    p_glob = lax.dot_general(
        glob,
        _f32(params["scorer.w_glob"]),
        (((1,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    )
    p_shared = lax.dot_general(
        w_shared, shared_tbl, (((1,), (0,)), ((), ())), precision=lax.Precision.HIGHEST
    )
    a_c = p_glob + p_pri + p_ed + p_src + p_shared
    h1 = jax.nn.silu(a_c)
    v = (
        lax.dot_general(
            h1,
            _f32(params["scorer.w_mid"]),
            (((1,), (1,)), ((), ())),
            precision=lax.Precision.HIGHEST,
        )
        + _f32(params["scorer.b_mid"])
        + h1
    )
    h2 = jax.nn.silu(v)
    if cfg.is_priv_qcritic and cfg.enable_dist_q_rank4 and ("scorer.w_q_rank4" in params):
        q_rk4 = lax.dot_general(
            h2,
            _f32(params["scorer.w_q_rank4"]),
            (((1,), (1,)), ((), ())),
            precision=lax.Precision.HIGHEST,
        ) + _f32(params["scorer.b_q_rank4"])
        u4_vec = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32) if u4 is None else _f32(u4)
        logits = jnp.sum(jax.nn.softmax(q_rk4, axis=-1) * u4_vec, axis=-1)
        reg = None
        if emit_regret_head:
            reg = (
                lax.dot_general(
                    h2,
                    _f32(params["scorer.w_out"])[None, :],
                    (((1,), (1,)), ((), ())),
                    precision=lax.Precision.HIGHEST,
                )[..., 0]
                + _f32(params["scorer.b_out"])[0]
            )
        return logits, q_rk4, reg
    raw = (
        lax.dot_general(
            h2,
            _f32(params["scorer.w_out"])[None, :],
            (((1,), (1,)), ((), ())),
            precision=lax.Precision.HIGHEST,
        )[..., 0]
        + _f32(params["scorer.b_out"])[0]
    )
    cap = 0.0 if cfg.is_priv_qcritic else cfg.logit_softcap
    return (cap * jnp.tanh(raw / cap) if cap > 0.0 else raw), None, None


def _weighted_loss(a: jax.Array, q: jax.Array | None, rg: jax.Array | None) -> jax.Array:
    wa = jnp.sin(jnp.arange(a.size, dtype=jnp.float32).reshape(a.shape) * 0.13 + 0.5)
    s = jnp.mean(a * wa)
    if q is not None:
        wq = jnp.cos(jnp.arange(q.size, dtype=jnp.float32).reshape(q.shape) * 0.17 + 0.3)
        s = s + jnp.mean(q * wq)
    if rg is not None:
        s = s + 0.35 * jnp.mean(rg * wa)
    return s


# Test 5: C++ Host Pool (`_mahcu_tpu_ext`) `desc_bk`, `tok_pub_pad128`, & Partition


def _import_mahcu_tpu_ext():
    candidates = [
        Path(__file__).resolve().parents[2] / "build" / "hydra3-tpu",
        Path.home() / "tmp" / "build_mahcu_tpu_w8a",
        Path.home() / "tmp" / "build_mahcu_tpu_local",
        Path(__file__).resolve().parents[1] / "cpp" / "build",
    ]
    for p in candidates:
        if p.exists():
            sp = str(p)
            if sp in sys.path:
                sys.path.remove(sp)
            sys.path.insert(0, sp)
            break
    import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

    return mext


__all__ = [
    "PUBLIC_WIRE_WIDTH",
    "Path",
    "V72ModelConfig",
    "_bf16",
    "_decode_edit_desc",
    "_f32",
    "_import_mahcu_tpu_ext",
    "_make_rich_edit_batch",
    "_make_scorer_params",
    "_max_abs",
    "_ref_all_k_pure_fp32",
    "_ref_chosen_pure_fp32",
    "_rel",
    "_weighted_loss",
    "annotations",
    "contextlib",
    "edit_scorer_all_k_vmem",
    "edit_scorer_chosen_forward",
    "edit_scorer_chosen_vmem",
    "edit_scorer_forward",
    "esv",
    "export",
    "gather_desc_bk",
    "init_model_params",
    "io",
    "jax",
    "jax_mesh",
    "jnp",
    "lax",
    "make_edit_scorer_vmem_ops",
    "np",
    "os",
    "pl",
    "re",
    "sys",
]
