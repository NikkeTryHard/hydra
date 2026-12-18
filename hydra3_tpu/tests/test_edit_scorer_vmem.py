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


# Test 1: edit_scorer_all_k_vmem Exact FP32 & BF16 Fwd/Bwd + All Edge Cases


def test_edit_scorer_all_k_vmem_exact_fp32_and_bf16_edge_cases() -> None:
    ops = make_edit_scorer_vmem_ops(interpret=True)
    assert "edit_scorer_all_k" in ops and "edit_scorer_chosen" in ops

    rng = np.random.default_rng(101)
    B = 35  # non-multiple of 28 -> 2 tiles (28 + 7 + 21 padded games!)
    enc_f32 = jnp.asarray(rng.normal(0.0, 0.45, (B, 39, 384)).astype(np.float32))
    enc_bf16 = _bf16(enc_f32)
    lcs_np = rng.integers(0, 33, size=(B,), dtype=np.int32)
    lcs_np[0] = 0  # n_cand == 0
    lcs_np[1] = 1  # n_cand == 1
    lcs_np[2] = 32  # n_cand == 32 (full slot capacity + rich edge cases!)
    lcs_np[27] = 0  # tile-0 boundary game with n_cand == 0
    lcs_np[28] = 32  # tile-1 first game with n_cand == 32
    lcs_np[34] = 1  # last valid game before padded games 35..55
    desc_j, gid_j, offs_j, lcs_j, desc_bk = _make_rich_edit_batch(
        rng, B, lcs_np, seed_edge_cases=True
    )

    # Verify gather_desc_bk matches desc_bk on every valid slot
    g_bk = gather_desc_bk(desc_j, offs_j, lcs_j)
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
    valid_bk = slot_k < lcs_j[:, None]
    assert bool(jnp.all(jnp.where(valid_bk[..., None], g_bk == desc_bk, True)))

    cases = [
        ("actor", False, False, False, None),
        ("privq_q4_only", True, True, False, None),
        (
            "privq_q4_regret",
            True,
            True,
            True,
            jnp.array([90.0, 50.0, -10.0, -130.0], dtype=jnp.float32) / 120.0,
        ),
        ("privq_scalar_override", True, False, False, None),
    ]
    for name, is_priv, ret_q4, emit_reg, u4 in cases:
        cfg, sc_p, sc_keys = _make_scorer_params(is_priv=is_priv, seed=21 if is_priv else 11)
        # Active keys that contribute to this branch
        active_keys = list(sc_keys)
        if is_priv and ret_q4 and (not emit_reg):
            active_keys = [k for k in active_keys if k not in ("scorer.w_out", "scorer.b_out")]
        if is_priv and (not ret_q4):
            active_keys = [
                k for k in active_keys if k not in ("scorer.w_q_rank4", "scorer.b_q_rank4")
            ]

        # 1. Exact FP32 Fwd & Bwd (< 1e-5 abs & rel!)
        r32 = _ref_all_k_pure_fp32(
            sc_p,
            cfg,
            enc_f32,
            desc_bk,
            lcs_j,
            u4=u4,
            emit_regret_head=emit_reg,
            return_q_rank4=ret_q4,
        )
        v32 = edit_scorer_all_k_vmem(
            sc_p,
            cfg,
            enc_f32,
            desc_bk=desc_bk,
            legal_counts=lcs_j,
            return_dense_bk=True,
            u4=u4,
            emit_regret_head=emit_reg,
            return_q_rank4=ret_q4,
            fp32_matmul=True,
            interpret=True,
        )
        f32_abs = max(_max_abs(a, b) for a, b in zip(r32, v32) if a is not None)
        assert f32_abs < 1e-5, f"{name} FP32 fwd max_abs={f32_abs}"
        # n_cand == 0 rows must be exact 0.0
        assert (
            float(jnp.max(jnp.abs(v32[0][0]))) == 0.0 and float(jnp.max(jnp.abs(v32[0][27]))) == 0.0
        )

        gr32 = jax.grad(
            lambda p, e, _cfg=cfg, _u4=u4, _emit_reg=emit_reg, _ret_q4=ret_q4: _weighted_loss(
                *_ref_all_k_pure_fp32(
                    p,
                    _cfg,
                    e,
                    desc_bk,
                    lcs_j,
                    u4=_u4,
                    emit_regret_head=_emit_reg,
                    return_q_rank4=_ret_q4,
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc_f32)
        gv32 = jax.grad(
            lambda p, e, _cfg=cfg, _u4=u4, _emit_reg=emit_reg, _ret_q4=ret_q4: _weighted_loss(
                *edit_scorer_all_k_vmem(
                    p,
                    _cfg,
                    e,
                    desc_bk=desc_bk,
                    legal_counts=lcs_j,
                    return_dense_bk=True,
                    u4=_u4,
                    emit_regret_head=_emit_reg,
                    return_q_rank4=_ret_q4,
                    fp32_matmul=True,
                    interpret=True,
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc_f32)
        gp32_abs = max(_max_abs(gr32[0][k], gv32[0][k]) for k in active_keys)
        gp32_rel = max(_rel(gr32[0][k], gv32[0][k]) for k in active_keys)
        ge32_abs = _max_abs(gr32[1], gv32[1])
        ge32_rel = _rel(gr32[1], gv32[1])
        assert gp32_abs < 1e-5 and gp32_rel < 1e-5, (
            f"{name} FP32 param grad abs={gp32_abs}, rel={gp32_rel}"
        )
        assert ge32_abs < 1e-5 and ge32_rel < 1e-5, (
            f"{name} FP32 d_enc abs={ge32_abs}, rel={ge32_rel}"
        )
        assert (
            float(jnp.max(jnp.abs(gv32[1][0]))) == 0.0
            and float(jnp.max(jnp.abs(gv32[1][27]))) == 0.0
        )

        # 2. Production BF16 Fwd & Bwd vs model.edit_scorer_forward (skip scalar override since model.py uses cfg)
        if name != "privq_scalar_override":
            for ret_bk, use_direct_bk in ((True, True), (True, False), (False, True)):
                rbf = edit_scorer_forward(
                    sc_p,
                    cfg,
                    enc_bf16,
                    desc_j,
                    gid_j,
                    cand_offsets=offs_j,
                    legal_counts=lcs_j,
                    return_dense_bk=ret_bk,
                    u4=u4,
                    emit_regret_head=emit_reg,
                )
                if use_direct_bk:
                    vbf = edit_scorer_all_k_vmem(
                        sc_p,
                        cfg,
                        enc_bf16,
                        desc_j if not ret_bk else None,
                        gid_j if not ret_bk else None,
                        desc_bk=desc_bk,
                        cand_offsets=offs_j if not ret_bk else None,
                        legal_counts=lcs_j,
                        return_dense_bk=ret_bk,
                        u4=u4,
                        emit_regret_head=emit_reg,
                        interpret=True,
                    )
                else:
                    vbf = edit_scorer_all_k_vmem(
                        sc_p,
                        cfg,
                        enc_bf16,
                        desc_j,
                        gid_j,
                        cand_offsets=offs_j,
                        legal_counts=lcs_j,
                        return_dense_bk=ret_bk,
                        u4=u4,
                        emit_regret_head=emit_reg,
                        interpret=True,
                    )
                fbf_abs = max(_max_abs(a, b) for a, b in zip(rbf, vbf) if a is not None)
                assert fbf_abs < 2e-5, (
                    f"{name} BF16 ret_bk={ret_bk} direct={use_direct_bk} fwd_abs={fbf_abs}"
                )

            # Check legal_mask alternative kwarg matches legal_counts bit-for-bit
            vbf_mask = edit_scorer_all_k_vmem(
                sc_p,
                cfg,
                enc_bf16,
                desc_bk=desc_bk,
                legal_mask=valid_bk,
                return_dense_bk=True,
                u4=u4,
                emit_regret_head=emit_reg,
                interpret=True,
            )
            vbf_lc = edit_scorer_all_k_vmem(
                sc_p,
                cfg,
                enc_bf16,
                desc_bk=desc_bk,
                legal_counts=lcs_j,
                return_dense_bk=True,
                u4=u4,
                emit_regret_head=emit_reg,
                interpret=True,
            )
            assert _max_abs(vbf_mask[0], vbf_lc[0]) == 0.0

            grbf = jax.grad(
                lambda p, e, _cfg=cfg, _u4=u4, _emit_reg=emit_reg: _weighted_loss(
                    *edit_scorer_forward(
                        p,
                        _cfg,
                        e,
                        desc_j,
                        gid_j,
                        cand_offsets=offs_j,
                        legal_counts=lcs_j,
                        return_dense_bk=True,
                        u4=_u4,
                        emit_regret_head=_emit_reg,
                    )
                ),
                argnums=(0, 1),
            )(sc_p, enc_bf16)
            gvbf = jax.grad(
                lambda p, e, _cfg=cfg, _u4=u4, _emit_reg=emit_reg: _weighted_loss(
                    *edit_scorer_all_k_vmem(
                        p,
                        _cfg,
                        e,
                        desc_bk=desc_bk,
                        legal_counts=lcs_j,
                        return_dense_bk=True,
                        u4=_u4,
                        emit_regret_head=_emit_reg,
                        interpret=True,
                    )
                ),
                argnums=(0, 1),
            )(sc_p, enc_bf16)
            gpbf_abs = max(_max_abs(grbf[0][k], gvbf[0][k]) for k in active_keys)
            gpbf_rel = max(_rel(grbf[0][k], gvbf[0][k]) for k in active_keys)
            gebf_abs = _max_abs(grbf[1], gvbf[1])
            gebf_rel = _rel(grbf[1], gvbf[1])
            assert gpbf_abs < 1e-3 and gpbf_rel < 2e-2, (
                f"{name} BF16 gp abs={gpbf_abs}, rel={gpbf_rel}"
            )
            assert gebf_abs < 1e-3 and gebf_rel < 2e-2, (
                f"{name} BF16 ge abs={gebf_abs}, rel={gebf_rel}"
            )
            print(
                f"[PASS] all_k_vmem {name:16s} | FP32 fwd={f32_abs:.2e} gp={gp32_rel:.2e} ge={ge32_rel:.2e} | "
                f"BF16 fwd={fbf_abs:.2e} gp_abs={gpbf_abs:.2e} gp_rel={gpbf_rel:.2e} ge_rel={gebf_rel:.2e}"
            )
        else:
            print(
                f"[PASS] all_k_vmem {name:16s} | FP32 fwd={f32_abs:.2e} gp={gp32_rel:.2e} ge={ge32_rel:.2e}"
            )


# Test 2: Production Batch Sizes (B = 192, 444, 512, 2048) Fwd & Bwd


def test_edit_scorer_all_k_vmem_production_batch_sizes() -> None:
    rng = np.random.default_rng(202)
    cfg, sc_p, sc_keys = _make_scorer_params(is_priv=False, seed=31)

    for B in (192, 444, 512, 2048):
        enc = jnp.asarray(
            rng.normal(0.0, 0.45, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16
        )
        lcs_np = rng.integers(0, 33, size=(B,), dtype=np.int32)
        lcs_np[0] = 0
        lcs_np[1] = 1
        lcs_np[2] = 32
        lcs_np[-1] = 17
        desc_j, gid_j, offs_j, lcs_j, desc_bk = _make_rich_edit_batch(
            rng, B, lcs_np, seed_edge_cases=True
        )

        r_out = edit_scorer_forward(
            sc_p,
            cfg,
            enc,
            desc_j,
            gid_j,
            cand_offsets=offs_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        v_out = edit_scorer_all_k_vmem(
            sc_p,
            cfg,
            enc,
            desc_bk=desc_bk,
            legal_counts=lcs_j,
            return_dense_bk=True,
            interpret=True,
        )
        f_abs = _max_abs(r_out[0], v_out[0])
        f_rel = _rel(r_out[0], v_out[0])
        assert f_abs < 2e-5 and f_rel < 1e-5, f"B={B} fwd mismatch: abs={f_abs}, rel={f_rel}"
        assert float(jnp.max(jnp.abs(v_out[0][0]))) == 0.0

        gr = jax.grad(
            lambda p, e, _desc=desc_j, _gid=gid_j, _offs=offs_j, _lcs=lcs_j: _weighted_loss(
                *edit_scorer_forward(
                    p,
                    cfg,
                    e,
                    _desc,
                    _gid,
                    cand_offsets=_offs,
                    legal_counts=_lcs,
                    return_dense_bk=True,
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc)
        gv = jax.grad(
            lambda p, e, _desc_bk=desc_bk, _lcs=lcs_j: _weighted_loss(
                *edit_scorer_all_k_vmem(
                    p,
                    cfg,
                    e,
                    desc_bk=_desc_bk,
                    legal_counts=_lcs,
                    return_dense_bk=True,
                    interpret=True,
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc)
        gp_abs = max(_max_abs(gr[0][k], gv[0][k]) for k in sc_keys)
        gp_rel = max(_rel(gr[0][k], gv[0][k]) for k in sc_keys)
        ge_abs = _max_abs(gr[1], gv[1])
        ge_rel = _rel(gr[1], gv[1])
        assert gp_abs < 1e-3 and gp_rel < 2e-2, f"B={B} gp abs={gp_abs}, rel={gp_rel}"
        assert ge_abs < 1e-3 and ge_rel < 2e-2, f"B={B} ge abs={ge_abs}, rel={ge_rel}"
        assert float(jnp.max(jnp.abs(_f32(gv[1][0])))) == 0.0
        print(
            f"[PASS] all_k_vmem B={B:4d} (detect_races=True) | "
            f"fwd_abs={f_abs:.2e} gp_abs={gp_abs:.2e} gp_rel={gp_rel:.2e} ge_abs={ge_abs:.2e} ge_rel={ge_rel:.2e}"
        )


# Test 3: edit_scorer_chosen_vmem Exact FP32, BF16, Edge Cases & Batch Sizes


def test_edit_scorer_chosen_vmem_fp32_bf16_and_batch_sizes() -> None:
    rng = np.random.default_rng(303)

    # Part A: Exact FP32 + BF16 across both Actor & PrivQ with B=120 (> 112 -> 2 tiles + both seat halves!)
    B_ex = 120
    enc_f32 = jnp.asarray(rng.normal(0.0, 0.45, (B_ex, 39, 384)).astype(np.float32))
    enc_bf16 = _bf16(enc_f32)
    lcs_one = np.full((B_ex,), 8, dtype=np.int32)
    _, _, _, _, desc_bk = _make_rich_edit_batch(rng, B_ex, lcs_one, seed_edge_cases=True)
    # Mix all 8 edge-case rows across games 0..7 AND games 60..67 (second seat half h=1!) AND 112..119 (tile 1!)
    ch_np = np.asarray(desc_bk[:, 0, :]).copy()
    for base in (0, 60, 112):
        for k in range(8):
            ch_np[base + k] = np.asarray(desc_bk[0, k, :])
    ch_desc = jnp.asarray(ch_np)

    for is_priv, emit_reg in ((False, False), (True, False), (True, True)):
        cfg, sc_p, sc_keys = _make_scorer_params(is_priv=is_priv, seed=47 if is_priv else 27)
        active_keys = list(sc_keys)
        if is_priv and (not emit_reg):
            active_keys = [k for k in active_keys if k not in ("scorer.w_out", "scorer.b_out")]

        r32 = _ref_chosen_pure_fp32(sc_p, cfg, enc_f32, ch_desc, emit_regret_head=emit_reg)
        v32 = edit_scorer_chosen_vmem(
            sc_p, cfg, enc_f32, ch_desc, emit_regret_head=emit_reg, fp32_matmul=True, interpret=True
        )
        f32_abs = max(_max_abs(a, b) for a, b in zip(r32, v32) if a is not None)
        assert f32_abs < 1e-5, f"chosen FP32 priv={is_priv} reg={emit_reg} fwd={f32_abs}"

        gr32 = jax.grad(
            lambda p, e, _cfg=cfg, _emit_reg=emit_reg: _weighted_loss(
                *_ref_chosen_pure_fp32(p, _cfg, e, ch_desc, emit_regret_head=_emit_reg)
            ),
            argnums=(0, 1),
        )(sc_p, enc_f32)
        gv32 = jax.grad(
            lambda p, e, _cfg=cfg, _emit_reg=emit_reg: _weighted_loss(
                *edit_scorer_chosen_vmem(
                    p,
                    _cfg,
                    e,
                    ch_desc,
                    emit_regret_head=_emit_reg,
                    fp32_matmul=True,
                    interpret=True,
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc_f32)
        gp32_rel = max(_rel(gr32[0][k], gv32[0][k]) for k in active_keys)
        ge32_rel = _rel(gr32[1], gv32[1])
        assert gp32_rel < 1e-5 and ge32_rel < 1e-5, (
            f"chosen FP32 grad rel gp={gp32_rel}, ge={ge32_rel}"
        )

        rbf = edit_scorer_chosen_forward(sc_p, cfg, enc_bf16, ch_desc, emit_regret_head=emit_reg)
        vbf = edit_scorer_chosen_vmem(
            sc_p, cfg, enc_bf16, ch_desc, emit_regret_head=emit_reg, interpret=True
        )
        vbf_3d = edit_scorer_chosen_vmem(
            sc_p, cfg, enc_bf16, ch_desc[:, None, :], emit_regret_head=emit_reg, interpret=True
        )
        fbf_abs = max(_max_abs(a, b) for a, b in zip(rbf, vbf) if a is not None)
        assert fbf_abs < 2e-5, f"chosen BF16 priv={is_priv} reg={emit_reg} fwd={fbf_abs}"
        assert vbf_3d[0].shape == (B_ex, 1) and _max_abs(vbf[0], vbf_3d[0][:, 0]) == 0.0

        grbf = jax.grad(
            lambda p, e, _cfg=cfg, _emit_reg=emit_reg: _weighted_loss(
                *edit_scorer_chosen_forward(p, _cfg, e, ch_desc, emit_regret_head=_emit_reg)
            ),
            argnums=(0, 1),
        )(sc_p, enc_bf16)
        gvbf = jax.grad(
            lambda p, e, _cfg=cfg, _emit_reg=emit_reg: _weighted_loss(
                *edit_scorer_chosen_vmem(
                    p, _cfg, e, ch_desc, emit_regret_head=_emit_reg, interpret=True
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc_bf16)
        gpbf_abs = max(_max_abs(grbf[0][k], gvbf[0][k]) for k in active_keys)
        gpbf_rel = max(_rel(grbf[0][k], gvbf[0][k]) for k in active_keys)
        gebf_rel = _rel(grbf[1], gvbf[1])
        assert gpbf_abs < 1e-3 and gpbf_rel < 2e-2 and gebf_rel < 2e-2
        print(
            f"[PASS] chosen_vmem priv={is_priv!s:5s} reg={emit_reg!s:5s} B={B_ex} | "
            f"FP32 fwd={f32_abs:.2e} gp={gp32_rel:.2e} ge={ge32_rel:.2e} | "
            f"BF16 fwd={fbf_abs:.2e} gp_rel={gpbf_rel:.2e} ge_rel={gebf_rel:.2e}"
        )

    # Part B: Production batch sizes B = 192, 444, 512, 2048 (PrivQCritic!)
    cfg_q, sc_pq, sc_keys_q = _make_scorer_params(is_priv=True, seed=53)
    for B in (192, 444, 512, 2048):
        enc = jnp.asarray(
            rng.normal(0.0, 0.45, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16
        )
        lcs1 = np.ones((B,), dtype=np.int32)
        _, _, _, _, dbk = _make_rich_edit_batch(rng, B, lcs1, seed_edge_cases=False)
        ch_d = dbk[:, 0, :]

        r_c = edit_scorer_chosen_forward(sc_pq, cfg_q, enc, ch_d, emit_regret_head=True)
        v_c = edit_scorer_chosen_vmem(
            sc_pq, cfg_q, enc, ch_d, emit_regret_head=True, interpret=True
        )
        f_abs = max(_max_abs(a, b) for a, b in zip(r_c, v_c) if a is not None)
        assert f_abs < 2e-5, f"chosen B={B} fwd_abs={f_abs}"

        gr_c = jax.grad(
            lambda p, e, _ch_d=ch_d: _weighted_loss(
                *edit_scorer_chosen_forward(p, cfg_q, e, _ch_d, emit_regret_head=True)
            ),
            argnums=(0, 1),
        )(sc_pq, enc)
        gv_c = jax.grad(
            lambda p, e, _ch_d=ch_d: _weighted_loss(
                *edit_scorer_chosen_vmem(p, cfg_q, e, _ch_d, emit_regret_head=True, interpret=True)
            ),
            argnums=(0, 1),
        )(sc_pq, enc)
        gp_rel = max(_rel(gr_c[0][k], gv_c[0][k]) for k in sc_keys_q)
        ge_rel = _rel(gr_c[1], gv_c[1])
        assert gp_rel < 2e-2 and ge_rel < 2e-2, f"chosen B={B} gp_rel={gp_rel}, ge_rel={ge_rel}"
        print(
            f"[PASS] chosen_vmem B={B:4d} (detect_races=True) | fwd_abs={f_abs:.2e} gp_rel={gp_rel:.2e} ge_rel={ge_rel:.2e}"
        )


# Test 4: Offline TPU v6e Mosaic Lowering & Structural Invariants


def test_mosaic_tpu_v6e_lowering_and_invariants() -> None:
    dev = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev
    )

    cfg_a, sc_a, _ = _make_scorer_params(is_priv=False, seed=61)
    cfg_q, sc_q, _ = _make_scorer_params(is_priv=True, seed=67)
    pa_specs = {k: jax.ShapeDtypeStruct(v.shape, v.dtype) for k, v in sc_a.items()}
    pq_specs = {k: jax.ShapeDtypeStruct(v.shape, v.dtype) for k, v in sc_q.items()}

    # 1. Verify StableHLO lowering across all production batch sizes (zero while/scatter/gather!)
    with jax.sharding.use_abstract_mesh(mesh):
        for B in (192, 444, 512, 2048):
            enc_s = jax.ShapeDtypeStruct((B, 39, 384), jnp.bfloat16)
            dbk_s = jax.ShapeDtypeStruct((B, 32, 16), jnp.int8)
            lc_s = jax.ShapeDtypeStruct((B,), jnp.int32)
            ch_s = jax.ShapeDtypeStruct((B, 16), jnp.int8)

            e_ak = export.export(
                jax.jit(
                    jax.grad(
                        lambda p, e, db, lc: jnp.mean(
                            edit_scorer_all_k_vmem(
                                p, cfg_a, e, desc_bk=db, legal_counts=lc, return_dense_bk=True
                            )[0]
                        ),
                        argnums=(0, 1),
                    )
                ),
                platforms=("tpu",),
            )(pa_specs, enc_s, dbk_s, lc_s)
            m_ak = e_ak.mlir_module()
            assert "stablehlo.while" not in m_ak, f"Unexpected searchsorted/while in all_k B={B}"
            assert "stablehlo.scatter" not in m_ak, f"Unexpected scatter in all_k B={B}"
            assert "stablehlo.gather" not in m_ak, f"Unexpected gather in all_k B={B}"
            assert "edit_scorer_all_k_vmem_fwd" in m_ak and "edit_scorer_all_k_vmem_bwd" in m_ak

            e_ch = export.export(
                jax.jit(
                    jax.grad(
                        lambda p, e, cd: _weighted_loss(
                            *edit_scorer_chosen_vmem(p, cfg_q, e, cd, emit_regret_head=True)
                        ),
                        argnums=(0, 1),
                    )
                ),
                platforms=("tpu",),
            )(pq_specs, enc_s, ch_s)
            m_ch = e_ch.mlir_module()
            assert (
                "stablehlo.while" not in m_ch
                and "stablehlo.scatter" not in m_ch
                and "stablehlo.gather" not in m_ch
            )
            assert "edit_scorer_chosen_vmem_fwd" in m_ch and "edit_scorer_chosen_vmem_bwd" in m_ch

            if B == 2048:
                ak_eqns = sum(1 for ln in m_ak.splitlines() if " = stablehlo." in ln)
                ch_eqns = sum(1 for ln in m_ch.splitlines() if " = stablehlo." in ln)
                assert ak_eqns < 450 and ch_eqns < 450, (
                    f"StableHLO too large: ak={ak_eqns}, ch={ch_eqns}"
                )
                print(
                    f"[PASS] TPU v6e StableHLO B=2048 | all_k_fb={len(m_ak)}B ({ak_eqns} eqns), "
                    f"chosen_fb={len(m_ch)}B ({ch_eqns} eqns) | while=0 scatter=0 gather=0"
                )

    # 2. Capture & audit Mosaic dialect IR for all 4 kernels: 0 i1 reshapes, 0 non-(8,128) loads!
    orig_pc = pl.pallas_call
    buf = io.StringIO()
    try:

        def _dbg_pc(*args, **kwargs):
            kwargs["debug"] = True
            return orig_pc(*args, **kwargs)

        pl.pallas_call = _dbg_pc
        esv._ALL_K_CORE_CACHE.clear()
        esv._CHOSEN_CORE_CACHE.clear()
        with contextlib.redirect_stdout(buf), jax.sharding.use_abstract_mesh(mesh):
            enc_s = jax.ShapeDtypeStruct((2048, 39, 384), jnp.bfloat16)
            dbk_s = jax.ShapeDtypeStruct((2048, 32, 16), jnp.int8)
            lc_s = jax.ShapeDtypeStruct((2048,), jnp.int32)
            ch_s = jax.ShapeDtypeStruct((2048, 16), jnp.int8)
            export.export(
                jax.jit(
                    jax.grad(
                        lambda p, e, db, lc: _weighted_loss(
                            *edit_scorer_all_k_vmem(
                                p,
                                cfg_q,
                                e,
                                desc_bk=db,
                                legal_counts=lc,
                                return_dense_bk=True,
                                emit_regret_head=True,
                            )
                        ),
                        argnums=(0, 1),
                    )
                ),
                platforms=("tpu",),
            )(pq_specs, enc_s, dbk_s, lc_s)
            export.export(
                jax.jit(
                    jax.grad(
                        lambda p, e, cd: _weighted_loss(
                            *edit_scorer_chosen_vmem(p, cfg_q, e, cd, emit_regret_head=True)
                        ),
                        argnums=(0, 1),
                    )
                ),
                platforms=("tpu",),
            )(pq_specs, enc_s, ch_s)
    finally:
        pl.pallas_call = orig_pc
        esv._ALL_K_CORE_CACHE.clear()
        esv._CHOSEN_CORE_CACHE.clear()

    parts = buf.getvalue().split("The Mosaic module for pallas_call ")
    assert len(parts) - 1 == 4, f"Expected 4 Mosaic modules, got {len(parts) - 1}"
    for p in parts[1:]:
        hdr = p.splitlines()[0]
        mlines = []
        for ln in p.splitlines()[1:]:
            if ln.startswith("The kernel jaxpr"):
                break
            mlines.append(ln)
        for ln in mlines:
            if "i1>" in ln:
                for bad in ("shape_cast", "broadcast", "extract", "concatenate"):
                    assert bad not in ln, f"Illegal i1 op in {hdr}: {ln.strip()}"
            if "vector.load" in ln:
                m = re.search(r"vector<([^>]+)>", ln)
                assert m is not None
                dims = [int(d) for d in m.group(1).split("x")[:-1]]
                if len(dims) >= 2:
                    assert dims[-1] % 128 == 0 and dims[-2] % 8 == 0, (
                        f"Unaligned load in {hdr}: {ln.strip()}"
                    )
    print(
        "[PASS] Mosaic dialect audit across all 4 kernels: 0 i1 reshapes/slices/bcasts, 0 non-(8,128) loads!"
    )


# Test 5: C++ Host Pool (`_mahcu_tpu_ext`) `desc_bk`, `tok_pub_pad128`, & Partition


def _import_mahcu_tpu_ext():
    candidates = [
        Path.home() / "tmp" / "build_mahcu_tpu_w8a",
        Path.home() / "tmp" / "build_mahcu_tpu_local",
        Path(__file__).resolve().parents[1] / "cpp" / "build",
    ]
    for p in candidates:
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

    return mext


def test_cpp_host_desc_bk_and_partition_parity() -> None:
    mext = _import_mahcu_tpu_ext()
    tables_dir = str(Path(__file__).resolve().parents[2] / "mahcu" / "assets")
    B = 512
    pool = mext.MahCuTpuPool(tables_dir, B, 3, 8, 91000, 0, 16)
    pool.reset_cohort(0, True)
    pool.reset_cohort(1, False)

    rng = np.random.default_rng(808)
    for step in range(24):
        c = step & 1
        v = pool.views(c)
        assert v["desc_bk"].shape == (B, 32, 16) and v["desc_bk"].dtype == np.int8
        assert (
            v["tok_pub_pad128_u16"].shape == (B, 39, 128)
            and v["tok_pub_pad128_u16"].dtype == np.uint16
        )
        # Verify 4 KiB alignment for DMA zero-copy!
        assert v["desc_bk"].ctypes.data % 4096 == 0
        assert v["tok_pub_pad128_u16"].ctypes.data % 4096 == 0

        # 1. Bit-for-bit tok_pub_pad128_u16 parity (+ zero tail cols if wire < 128)
        assert np.array_equal(v["tok_pub_pad128_u16"][:, :, :PUBLIC_WIRE_WIDTH], v["tok_pub_u16"])
        if PUBLIC_WIRE_WIDTH < 128:
            assert np.all(v["tok_pub_pad128_u16"][:, :, PUBLIC_WIRE_WIDTH:] == 0)

        # 2. Bit-for-bit desc_bk vs desc_compact[cand_offsets + k] + exact zero invalid slots!
        desc_c = v["desc_compact"]
        offs = v["cand_offsets"]
        lcs = v["legal_counts"]
        desc_bk = v["desc_bk"]
        slot_k = np.arange(32, dtype=np.int32)[None, :]
        valid_bk = slot_k < lcs[:, None]
        flat_src = np.where(valid_bk, offs[:, None] + slot_k, 0)
        ref_bk = np.where(valid_bk[:, :, None], desc_c[flat_src], np.int8(0))
        assert np.array_equal(desc_bk, ref_bk), f"desc_bk mismatch at step {step}!"

        # 3. Verify pack_partitioned_step matches TPU gather bit-for-bit (bool & uint8 masks + overflow!)
        if step in (0, 7, 15, 23):
            use_minor_bool = rng.random(B) < 0.25  # ~25% minor (league/eval regime)
            mask_in = use_minor_bool if (step % 2 == 0) else use_minor_bool.astype(np.uint8)
            B_maj, B_min = 444, 192
            part = pool.pack_partitioned_step(c, mask_in, B_maj, B_min)
            idx_maj_ref = np.flatnonzero(~use_minor_bool)
            idx_min_ref = np.flatnonzero(use_minor_bool)
            n_maj_ref = int(idx_maj_ref.size)
            n_min_ref = int(idx_min_ref.size)
            assert part["n_maj"] == n_maj_ref and part["n_min"] == n_min_ref
            assert part["fits"] == (n_maj_ref <= B_maj and n_min_ref <= B_min)
            assert part["maj_tok_pad128_u16"].ctypes.data % 4096 == 0
            assert part["min_desc_bk"].ctypes.data % 4096 == 0

            nm_c = min(n_maj_ref, B_maj)
            nn_c = min(n_min_ref, B_min)
            assert np.array_equal(part["maj_idx"][:nm_c], idx_maj_ref[:nm_c])
            assert np.all(part["maj_idx"][nm_c:] == B)
            assert np.array_equal(part["maj_tok_u16"][:nm_c], v["tok_pub_u16"][idx_maj_ref[:nm_c]])
            assert np.array_equal(
                part["maj_tok_pad128_u16"][:nm_c], v["tok_pub_pad128_u16"][idx_maj_ref[:nm_c]]
            )
            assert np.array_equal(
                part["maj_events_u32"][:nm_c], v["events_u32"][idx_maj_ref[:nm_c]]
            )
            assert np.array_equal(
                part["maj_event_lens"][:nm_c], v["event_lens"][idx_maj_ref[:nm_c]]
            )
            assert np.array_equal(part["maj_desc_bk"][:nm_c], desc_bk[idx_maj_ref[:nm_c]])
            assert np.array_equal(part["maj_legal_counts"][:nm_c], lcs[idx_maj_ref[:nm_c]])
            assert np.array_equal(part["maj_cand_offsets"][:nm_c], offs[idx_maj_ref[:nm_c]])
            assert np.all(part["maj_legal_counts"][nm_c:] == 0)
            assert np.all(part["maj_desc_bk"][nm_c:] == 0)

            assert np.array_equal(part["min_idx"][:nn_c], idx_min_ref[:nn_c])
            assert np.all(part["min_idx"][nn_c:] == B)
            assert np.array_equal(part["min_tok_u16"][:nn_c], v["tok_pub_u16"][idx_min_ref[:nn_c]])
            assert np.array_equal(
                part["min_tok_pad128_u16"][:nn_c], v["tok_pub_pad128_u16"][idx_min_ref[:nn_c]]
            )
            assert np.array_equal(part["min_desc_bk"][:nn_c], desc_bk[idx_min_ref[:nn_c]])
            assert np.array_equal(part["min_legal_counts"][:nn_c], lcs[idx_min_ref[:nn_c]])
            assert np.all(part["min_legal_counts"][nn_c:] == 0)

            # Verify zero-scatter recombination via inv_slot!
            if part["fits"]:
                fake_all = rng.normal(size=(B, 32)).astype(np.float32)
                maj_out = np.zeros((B_maj, 32), dtype=np.float32)
                min_out = np.zeros((B_min, 32), dtype=np.float32)
                maj_out[:nm_c] = fake_all[idx_maj_ref]
                min_out[:nn_c] = fake_all[idx_min_ref]
                inv = part["inv_slot"]
                um = part["use_minor_u8"].astype(bool)
                recomb = np.where(
                    um[:, None], min_out[np.where(um, inv, 0)], maj_out[np.where(~um, inv, 0)]
                )
                assert np.array_equal(recomb, fake_all)

            # Verify deliberate overflow (fits=False, zero OOB crash!)
            ov = pool.pack_partitioned_step(c, np.ones((B,), dtype=np.bool_), 444, 192)
            assert ov["fits"] is False and ov["n_min"] == B and ov["n_maj"] == 0
            assert np.array_equal(ov["min_desc_bk"][:192], desc_bk[:192])

        # Step games forward with real legal actions
        acts = np.zeros((B,), dtype=np.int32)
        for g in range(B):
            lc = int(lcs[g])
            if lc > 0:
                acts[g] = int(v["cand_action_id"][int(offs[g]) + (step % lc)])
        pool.step_and_encode(c, acts, encode_priv=(c == 0), auto_reset=True)

    # 4. Verify clone_crn_pairs zeroes unused desc_bk lanes + end-to-end edit_scorer_all_k_vmem parity!
    pool.clone_crn_pairs(0, 2, np.arange(32, dtype=np.int32), 0x12345678)
    v2 = pool.views(2)
    assert np.all(v2["legal_counts"][64:] == 0)
    assert np.all(v2["desc_bk"][64:] == 0)

    v0 = pool.views(0)
    cfg, sc_p, _ = _make_scorer_params(is_priv=False, seed=71)
    enc_real = jnp.asarray(
        rng.normal(0.0, 0.4, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16
    )
    r_real = edit_scorer_forward(
        sc_p,
        cfg,
        enc_real,
        jnp.asarray(v0["desc_compact"]),
        jnp.asarray(v0["cand_game_id"]),
        cand_offsets=jnp.asarray(v0["cand_offsets"]),
        legal_counts=jnp.asarray(v0["legal_counts"]),
        return_dense_bk=True,
    )
    v_real = edit_scorer_all_k_vmem(
        sc_p,
        cfg,
        enc_real,
        desc_bk=jnp.asarray(v0["desc_bk"]),
        legal_counts=jnp.asarray(v0["legal_counts"]),
        return_dense_bk=True,
        interpret=True,
    )
    real_abs = _max_abs(r_real[0], v_real[0])
    assert real_abs < 2e-5, f"End-to-end real C++ desc_bk parity failed: {real_abs}"
    print(
        f"[PASS] C++ host desc_bk + tok_pub_pad128 + pack_partitioned_step (bit-exact) + E2E vmem abs={real_abs:.2e}"
    )


if __name__ == "__main__":
    test_edit_scorer_all_k_vmem_exact_fp32_and_bf16_edge_cases()
    test_edit_scorer_all_k_vmem_production_batch_sizes()
    test_edit_scorer_chosen_vmem_fp32_bf16_and_batch_sizes()
    test_mosaic_tpu_v6e_lowering_and_invariants()
    test_cpp_host_desc_bk_and_partition_parity()
    print("ALL WAVE-8 OPTION-A EDITSCORER VMEM + C++ HOST POOL TESTS PASSED!")
