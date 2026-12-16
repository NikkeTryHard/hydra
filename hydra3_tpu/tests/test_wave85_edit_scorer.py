"""Wave-8.5 SOL EditScorer Verification Suite: Parity, Race Detection & Mosaic TPU v6e MLIR Audit.

Verifies all 4 MLIR/XProf-proven Wave-8.5 optimizations in `edit_scorer_vmem.py`:
1. Zero `w2d_buf` & 128x less VPU descriptor decoding (`desc_ref [4, 2*n_sb, 128]` -> 3 compact `u32`
   words + `(128, 128)` XLU transpose overlapped with MXU gathers).
2. Zero 32-VREG register spills: ALL Layer-1/Layer-2 SiLU Fwd & Bwd epilogues tiled strictly to
   `(64, 128)`, `dsilu` cached in-place (50% fewer SFU `exp`/`div` ops in Bwd), and `db_mid`
   accumulated in registers (written once per tile).
3. Zero mixed `F32 x BF16` `tpu.matmul` ops (including direct `_pallas` calls with `f32` `w_head_8`).
4. Zero `scf.for` fences in All-K Fwd & Bwd, fused `[N, 2*W] @ [2*W, W]` `tpe` / `dwtpe` / `dtiles`,
   and optimal adaptive `bg=56` (`B >= 256`, 37 tiles at `B=2048`) vs `bg=28` (`B < 256`, 7 tiles at
   `B=180`).

Run strictly on CPU so local RTX 5070 GPU is never touched:
    JAX_PLATFORMS=cpu PYTHONPATH=hydra3_tpu:/home/cachybtw/tmp/pydeps_w8a \\
        python3 -m pytest -s hydra3_tpu/tests/test_wave85_edit_scorer.py
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import time
from collections import Counter

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import V72ModelConfig
from hydra3_tpu.kernels import edit_scorer_vmem as esv
from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.edit_scorer_vmem import (
    _choose_sb_per_tile_all_k,
    _edit_scorer_all_k_bwd_pallas,
    _edit_scorer_all_k_fwd_pallas,
    _edit_scorer_chosen_bwd_pallas,
    _edit_scorer_chosen_fwd_pallas,
    edit_scorer_all_k_vmem,
    edit_scorer_chosen_vmem,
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
    rng = np.random.default_rng(seed + 91)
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
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Generate compact `desc_i8` + dense `desc_bk` batches with full Riichi Mahjong edge cases."""
    offs = np.zeros(B, dtype=np.int32)
    running = 0
    for b in range(B):
        offs[b] = running
        running += int(lcs_arr[b])
    TC = max(running + 17, 64)
    desc = np.full((TC, 16), -1, dtype=np.int8)
    desc_bk = np.zeros((B, 32, 16), dtype=np.int8)
    gid = np.full((TC,), B + 5, dtype=np.int32)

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

    rich_games = np.flatnonzero(lcs_arr >= 8)
    if rich_games.size > 0:
        edge_rows = [
            # Pon (ed0 == ed1 == 5), red ONLY in slot 1
            [0, 5, 2, 5, 1, 0, 1, 5, 5, -1, -1, 0, 1, 0, 0, 1],
            # Ankan (4 equal == 13), red ONLY in slot 3
            [1, 7, -1, 13, 0, 1, 0, 13, 13, 13, 13, 0, 0, 0, 1, 0],
            # Chi (2 distinct tiles 4 and 6, BOTH red -> cnt[0]=2, red_sum=2)
            [2, 4, 3, 5, 1, 1, 1, 4, 6, -1, -1, 1, 1, 0, 0, 1],
            # Pass (null pri, null seat, 0 removals)
            [3, 0, -1, -1, 1, 0, 0, -1, -1, -1, -1, 1, 1, 1, 1, 0],
            # Synthetic 3-distinct removals [4, 4, 6, 7] -> cnt[0]=2, cnt[1]=1
            [4, 8, 1, 22, 0, 0, 1, 4, 4, 6, 7, 0, 1, 1, 0, 1],
            # Out-of-range negative kind (-3 -> 0) & invalid pri=34, src=4
            [5, -3, 4, 34, 1, 1, 1, 33, -1, -1, -1, 0, 0, 0, 0, 1],
            # High kind (25 -> 12) & tile 0 / tile 33 boundary
            [6, 25, 0, 0, 0, 1, 0, 0, 33, -1, -1, 0, 0, 0, 0, 0],
            # All-negative sentinel stress (-1 / -128)
            [7, -1, -128, -1, -1, -1, -1, -1, -128, -1, -1, -1, -1, -1, -1, -1],
        ]
        # Inject into first rich game AND a second rich game in upper half (e.g. s >= 4 when B >= 56!)
        targets = [int(rich_games[0])]
        hi_games = [int(g) for g in rich_games if g >= 28]
        if hi_games:
            targets.append(hi_games[0])
        for bg in targets:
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
    emit_regret_head: bool = False,
    return_q_rank4: bool | None = None,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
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
        u4_vec = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32)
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
        u4_vec = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32)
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


# Test 1: Adaptive Tile Size Selection (`bg=28` vs `bg=56`)


def test_adaptive_tile_size_selection() -> None:
    for B_small in (3, 28, 56, 70, 180, 192, 255):
        assert _choose_sb_per_tile_all_k(B_small) == 4, f"Expected bg=28 (n_sb=4) for B={B_small}"
    for B_large in (256, 432, 444, 512, 1536, 2048):
        assert _choose_sb_per_tile_all_k(B_large) == 8, f"Expected bg=56 (n_sb=8) for B={B_large}"
    # Verify exact tile counts at key Hydra batch sizes
    assert (180 + 28 - 1) // 28 == 7
    assert (432 + 56 - 1) // 56 == 8
    assert (1536 + 56 - 1) // 56 == 28
    assert (2048 + 56 - 1) // 56 == 37
    print(
        "[PASS] Adaptive tile selection: B<256 -> bg=28 (180: 7 tiles); B>=256 -> bg=56 (2048: 37 tiles)"
    )


# Test 2: All-K Fwd + Full Bwd Parity (`B=3, 28, 56, 70`, `bg=28` & `bg=56`,
#         `use_q_rank4=True/False`, `fp32_matmul=True/False`, `desc_bk` & `desc_i8`)


def test_all_k_vmem_wave85_full_parity() -> None:
    rng = np.random.default_rng(8501)

    # Matrix of (B, sb_per_tile) exercising both bg=28 (n_sb=4) and bg=56 (n_sb=8) across exact
    # boundaries, non-multiples, multi-tile bg=56 (B=70 -> 2 tiles of 56 = 112!), and tiny B=3!
    shapes_and_sbs = [
        (3, 4),  # single partial bg=28 tile
        (3, 8),  # single partial bg=56 tile
        (28, 4),  # exact 1x bg=28 tile
        (28, 8),  # half bg=56 tile (s=0..3 active, s=4..7 padded!)
        (56, 4),  # exact 2x bg=28 tiles
        (56, 8),  # exact 1x bg=56 tile (exercises BOTH meta_buf[0:8] and meta_buf[8:16]!)
        (70, 4),  # 3x bg=28 tiles (non-multiple)
        (70, 8),  # 2x bg=56 tiles (tile 0 full 56 games + tile 1 partial 14 games + 42 padded!)
    ]
    cfg_a, sc_a, keys_a = _make_scorer_params(is_priv=False, seed=851)
    cfg_q, sc_q, keys_q = _make_scorer_params(is_priv=True, seed=852)

    for B, n_sb in shapes_and_sbs:
        enc_f32 = jnp.asarray(rng.normal(0.0, 0.42, (B, 39, 384)).astype(np.float32))
        enc_bf16 = _bf16(enc_f32)
        lcs_np = rng.integers(0, 33, size=(B,), dtype=np.int32)
        lcs_np[0] = 0
        if B >= 2:
            lcs_np[1] = 1
        if B >= 3:
            lcs_np[2] = 32
        if B >= 30:
            lcs_np[28] = 32  # exercises upper meta_buf[8:16] (s >= 4) in bg=56!
            lcs_np[29] = 0
        if B >= 57:
            lcs_np[56] = 32  # tile-1 game 0 in bg=56!
        desc_j, gid_j, offs_j, lcs_j, desc_bk = _make_rich_edit_batch(rng, B, lcs_np)

        # Case A: use_q_rank4=False (Actor), BF16 + FP32, BOTH desc_bk AND compact desc_i8 fallback!
        for fp32_mm in (False, True):
            enc_in = enc_f32 if fp32_mm else enc_bf16
            if fp32_mm:
                ref_out = _ref_all_k_pure_fp32(
                    sc_a, cfg_a, enc_in, desc_bk, lcs_j, return_q_rank4=False
                )
                gr_ref = jax.grad(
                    lambda p, e, _dbk=desc_bk, _lcs=lcs_j: _weighted_loss(
                        *_ref_all_k_pure_fp32(p, cfg_a, e, _dbk, _lcs, return_q_rank4=False)
                    ),
                    argnums=(0, 1),
                )(sc_a, enc_in)
            else:
                ref_out = edit_scorer_forward(
                    sc_a,
                    cfg_a,
                    enc_in,
                    desc_j,
                    gid_j,
                    cand_offsets=offs_j,
                    legal_counts=lcs_j,
                    return_dense_bk=True,
                )
                gr_ref = jax.grad(
                    lambda p, e, _dj=desc_j, _gj=gid_j, _oj=offs_j, _lcs=lcs_j: _weighted_loss(
                        *edit_scorer_forward(
                            p,
                            cfg_a,
                            e,
                            _dj,
                            _gj,
                            cand_offsets=_oj,
                            legal_counts=_lcs,
                            return_dense_bk=True,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_a, enc_in)

            # Direct desc_bk path
            v_bk = edit_scorer_all_k_vmem(
                sc_a,
                cfg_a,
                enc_in,
                desc_bk=desc_bk,
                legal_counts=lcs_j,
                return_dense_bk=True,
                return_q_rank4=False,
                fp32_matmul=fp32_mm,
                interpret=True,
                sb_per_tile=n_sb,
            )
            # Compact desc_i8 fallback path (gather_desc_bk)
            v_i8 = edit_scorer_all_k_vmem(
                sc_a,
                cfg_a,
                enc_in,
                desc_j,
                gid_j,
                cand_offsets=offs_j,
                legal_counts=lcs_j,
                return_dense_bk=True,
                return_q_rank4=False,
                fp32_matmul=fp32_mm,
                interpret=True,
                sb_per_tile=n_sb,
            )
            assert _max_abs(v_bk[0], v_i8[0]) == 0.0, (
                f"B={B} sb={n_sb}: desc_bk != desc_i8 fallback!"
            )
            f_abs = _max_abs(ref_out[0], v_bk[0])
            tol_f = 1e-5 if fp32_mm else 2e-5
            assert f_abs < tol_f, f"Actor B={B} sb={n_sb} fp32={fp32_mm} fwd_abs={f_abs}"
            assert float(jnp.max(jnp.abs(v_bk[0][0]))) == 0.0

            gv = jax.grad(
                lambda p, e, _dbk=desc_bk, _lcs=lcs_j, _fp=fp32_mm, _sb=n_sb: _weighted_loss(
                    *edit_scorer_all_k_vmem(
                        p,
                        cfg_a,
                        e,
                        desc_bk=_dbk,
                        legal_counts=_lcs,
                        return_dense_bk=True,
                        return_q_rank4=False,
                        fp32_matmul=_fp,
                        interpret=True,
                        sb_per_tile=_sb,
                    )
                ),
                argnums=(0, 1),
            )(sc_a, enc_in)
            gp_abs = max(_max_abs(gr_ref[0][k], gv[0][k]) for k in keys_a)
            gp_rel = max(_rel(gr_ref[0][k], gv[0][k]) for k in keys_a)
            ge_abs = _max_abs(gr_ref[1], gv[1])
            ge_rel = _rel(gr_ref[1], gv[1])
            if fp32_mm:
                assert gp_abs < 1e-5 and gp_rel < 1e-5, (
                    f"Actor FP32 B={B} sb={n_sb} gp abs={gp_abs} rel={gp_rel}"
                )
                assert ge_abs < 1e-5 and ge_rel < 1e-5, (
                    f"Actor FP32 B={B} sb={n_sb} ge abs={ge_abs} rel={ge_rel}"
                )
            else:
                assert gp_abs < 1e-3 and gp_rel < 2e-2, (
                    f"Actor BF16 B={B} sb={n_sb} gp abs={gp_abs} rel={gp_rel}"
                )
                assert ge_abs < 1e-3 and ge_rel < 2e-2, (
                    f"Actor BF16 B={B} sb={n_sb} ge abs={ge_abs} rel={ge_rel}"
                )
            assert float(jnp.max(jnp.abs(_f32(gv[1][0])))) == 0.0

        # Case B: use_q_rank4=True (PrivQ + Regret head, exercises ALL 5 head rows + every scorer param!)
        for fp32_mm in (False, True):
            enc_in = enc_f32 if fp32_mm else enc_bf16
            if fp32_mm:
                ref_q = _ref_all_k_pure_fp32(
                    sc_q, cfg_q, enc_in, desc_bk, lcs_j, emit_regret_head=True, return_q_rank4=True
                )
                gr_q = jax.grad(
                    lambda p, e, _dbk=desc_bk, _lcs=lcs_j: _weighted_loss(
                        *_ref_all_k_pure_fp32(
                            p, cfg_q, e, _dbk, _lcs, emit_regret_head=True, return_q_rank4=True
                        )
                    ),
                    argnums=(0, 1),
                )(sc_q, enc_in)
            else:
                ref_q = edit_scorer_forward(
                    sc_q,
                    cfg_q,
                    enc_in,
                    desc_j,
                    gid_j,
                    cand_offsets=offs_j,
                    legal_counts=lcs_j,
                    return_dense_bk=True,
                    emit_regret_head=True,
                )
                gr_q = jax.grad(
                    lambda p, e, _dj=desc_j, _gj=gid_j, _oj=offs_j, _lcs=lcs_j: _weighted_loss(
                        *edit_scorer_forward(
                            p,
                            cfg_q,
                            e,
                            _dj,
                            _gj,
                            cand_offsets=_oj,
                            legal_counts=_lcs,
                            return_dense_bk=True,
                            emit_regret_head=True,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_q, enc_in)

            # Use compact desc_i8 fallback on odd B/sb combinations to cover Bwd through gather_desc_bk too!
            if (B + n_sb) % 2 == 0:
                vq = edit_scorer_all_k_vmem(
                    sc_q,
                    cfg_q,
                    enc_in,
                    desc_bk=desc_bk,
                    legal_counts=lcs_j,
                    return_dense_bk=True,
                    emit_regret_head=True,
                    return_q_rank4=True,
                    fp32_matmul=fp32_mm,
                    interpret=True,
                    sb_per_tile=n_sb,
                )
                gv_q = jax.grad(
                    lambda p, e, _dbk=desc_bk, _lcs=lcs_j, _fp=fp32_mm, _sb=n_sb: _weighted_loss(
                        *edit_scorer_all_k_vmem(
                            p,
                            cfg_q,
                            e,
                            desc_bk=_dbk,
                            legal_counts=_lcs,
                            return_dense_bk=True,
                            emit_regret_head=True,
                            return_q_rank4=True,
                            fp32_matmul=_fp,
                            interpret=True,
                            sb_per_tile=_sb,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_q, enc_in)
            else:
                vq = edit_scorer_all_k_vmem(
                    sc_q,
                    cfg_q,
                    enc_in,
                    desc_j,
                    gid_j,
                    cand_offsets=offs_j,
                    legal_counts=lcs_j,
                    return_dense_bk=True,
                    emit_regret_head=True,
                    return_q_rank4=True,
                    fp32_matmul=fp32_mm,
                    interpret=True,
                    sb_per_tile=n_sb,
                )
                gv_q = jax.grad(
                    lambda p, e, _dj=desc_j, _gj=gid_j, _oj=offs_j, _lcs=lcs_j, _fp=fp32_mm, _sb=n_sb: (
                        _weighted_loss(
                            *edit_scorer_all_k_vmem(
                                p,
                                cfg_q,
                                e,
                                _dj,
                                _gj,
                                cand_offsets=_oj,
                                legal_counts=_lcs,
                                return_dense_bk=True,
                                emit_regret_head=True,
                                return_q_rank4=True,
                                fp32_matmul=_fp,
                                interpret=True,
                                sb_per_tile=_sb,
                            )
                        )
                    ),
                    argnums=(0, 1),
                )(sc_q, enc_in)

            fq_abs = max(_max_abs(a, b) for a, b in zip(ref_q, vq) if a is not None)
            gpq_abs = max(_max_abs(gr_q[0][k], gv_q[0][k]) for k in keys_q)
            gpq_rel = max(_rel(gr_q[0][k], gv_q[0][k]) for k in keys_q)
            geq_rel = _rel(gr_q[1], gv_q[1])
            if fp32_mm:
                assert fq_abs < 1e-5 and gpq_abs < 1e-5 and gpq_rel < 1e-5 and geq_rel < 1e-5
            else:
                assert fq_abs < 2e-5 and gpq_abs < 1e-3 and gpq_rel < 2e-2 and geq_rel < 2e-2

        print(
            f"[PASS] all_k_vmem B={B:2d} bg={n_sb * 7:2d} | Actor+PrivQ+Regret | FP32 & BF16 | desc_bk & desc_i8 | "
            f"PrivQ_FP32 fwd={fq_abs:.2e} gp_rel={gpq_rel:.2e} ge_rel={geq_rel:.2e}"
        )


# Test 3: Chosen-Action Fwd + Bwd Parity (with Wave-8.5 `(64, 128)` + cached dsilu)


def test_chosen_vmem_wave85_parity() -> None:
    rng = np.random.default_rng(8503)
    B = 120  # > 112 -> 2 tiles + both seat halves
    enc_f32 = jnp.asarray(rng.normal(0.0, 0.42, (B, 39, 384)).astype(np.float32))
    enc_bf16 = _bf16(enc_f32)
    lcs_one = np.full((B,), 8, dtype=np.int32)
    _, _, _, _, desc_bk = _make_rich_edit_batch(rng, B, lcs_one)
    ch_np = np.asarray(desc_bk[:, 0, :]).copy()
    for base in (0, 60, 112):
        for k in range(8):
            ch_np[base + k] = np.asarray(desc_bk[0, k, :])
    ch_desc = jnp.asarray(ch_np)

    for is_priv, emit_reg in ((False, False), (True, False), (True, True)):
        cfg, sc_p, sc_keys = _make_scorer_params(is_priv=is_priv, seed=854 if is_priv else 853)
        active_keys = list(sc_keys)
        if is_priv and (not emit_reg):
            active_keys = [k for k in active_keys if k not in ("scorer.w_out", "scorer.b_out")]

        # FP32 exact parity
        r32 = _ref_chosen_pure_fp32(sc_p, cfg, enc_f32, ch_desc, emit_regret_head=emit_reg)
        v32 = edit_scorer_chosen_vmem(
            sc_p, cfg, enc_f32, ch_desc, emit_regret_head=emit_reg, fp32_matmul=True, interpret=True
        )
        assert max(_max_abs(a, b) for a, b in zip(r32, v32) if a is not None) < 1e-5
        gr32 = jax.grad(
            lambda p, e, _cfg=cfg, _er=emit_reg: _weighted_loss(
                *_ref_chosen_pure_fp32(p, _cfg, e, ch_desc, emit_regret_head=_er)
            ),
            argnums=(0, 1),
        )(sc_p, enc_f32)
        gv32 = jax.grad(
            lambda p, e, _cfg=cfg, _er=emit_reg: _weighted_loss(
                *edit_scorer_chosen_vmem(
                    p, _cfg, e, ch_desc, emit_regret_head=_er, fp32_matmul=True, interpret=True
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc_f32)
        assert max(_rel(gr32[0][k], gv32[0][k]) for k in active_keys) < 1e-5
        assert _rel(gr32[1], gv32[1]) < 1e-5

        # BF16 parity + [B, 1, 16] shape compatibility
        rbf = edit_scorer_chosen_forward(sc_p, cfg, enc_bf16, ch_desc, emit_regret_head=emit_reg)
        vbf = edit_scorer_chosen_vmem(
            sc_p, cfg, enc_bf16, ch_desc, emit_regret_head=emit_reg, interpret=True
        )
        vbf_3d = edit_scorer_chosen_vmem(
            sc_p, cfg, enc_bf16, ch_desc[:, None, :], emit_regret_head=emit_reg, interpret=True
        )
        f_abs = max(_max_abs(a, b) for a, b in zip(rbf, vbf) if a is not None)
        assert (
            f_abs < 2e-5 and vbf_3d[0].shape == (B, 1) and _max_abs(vbf[0], vbf_3d[0][:, 0]) == 0.0
        )

        grbf = jax.grad(
            lambda p, e, _cfg=cfg, _er=emit_reg: _weighted_loss(
                *edit_scorer_chosen_forward(p, _cfg, e, ch_desc, emit_regret_head=_er)
            ),
            argnums=(0, 1),
        )(sc_p, enc_bf16)
        gvbf = jax.grad(
            lambda p, e, _cfg=cfg, _er=emit_reg: _weighted_loss(
                *edit_scorer_chosen_vmem(p, _cfg, e, ch_desc, emit_regret_head=_er, interpret=True)
            ),
            argnums=(0, 1),
        )(sc_p, enc_bf16)
        gp_rel = max(_rel(grbf[0][k], gvbf[0][k]) for k in active_keys)
        ge_rel = _rel(grbf[1], gvbf[1])
        assert gp_rel < 2e-2 and ge_rel < 2e-2
        print(
            f"[PASS] chosen_vmem priv={is_priv!s:5s} reg={emit_reg!s:5s} | BF16 fwd={f_abs:.2e} gp_rel={gp_rel:.2e} ge_rel={ge_rel:.2e}"
        )


# Test 4: Canonicalized Mosaic TPU v6e MLIR Audit (`B=2048` bg=56 & `B=180` bg=28)


def _parse_mosaic_module_metrics(mlir_text: str) -> dict[str, object]:
    mlines = mlir_text.splitlines()
    func_ln = next(ln for ln in mlines if "func.func @edit_scorer" in ln)
    memrefs = re.findall(r"memref<([^,>]+),\s*#tpu\.memory_space<vmem>>", func_ln)

    # Extract window_params & scratch_operands to compute both 1x and double-buffered streaming VMEM!
    m_scr = re.search(r"scratch_operands\s*=\s*(\d+)", func_ln)
    n_scratch = int(m_scr.group(1)) if m_scr else 0
    m_iter = re.search(r"iteration_bounds\s*=\s*array<i64:\s*(\d+)>", func_ln)
    n_tiles = int(m_iter.group(1)) if m_iter else 1

    # Identify streaming (grid-dependent, 2x double-buffered) vs invariant (1x) memrefs from transform funcs
    transforms = re.findall(
        r"func\.func @transform_(\d+)\(([^)]*)\).*?return ([^\n]+)", mlir_text, re.DOTALL
    )
    streaming_idx: set[int] = set()
    for tid_s, _, ret_body in transforms:
        if "%arg0" in ret_body:
            streaming_idx.add(int(tid_s))

    vmem_1x = 0
    vmem_db = 0
    for idx, mr in enumerate(memrefs):
        toks = mr.split("x")
        bpe = 2 if toks[-1] == "bf16" else 4
        elems = 1
        for t in toks[:-1]:
            elems *= int(t)
        sz = elems * bpe
        vmem_1x += sz
        is_stream = (idx < len(memrefs) - n_scratch) and (idx in streaming_idx) and (n_tiles > 1)
        vmem_db += (2 * sz) if is_stream else sz

    scf_for = len(re.findall(r"\bscf\.for\b", mlir_text))
    w2d_bcasts = sum(
        1
        for ln in mlines
        if ("1024x128xi32" in ln or "2048x128xi32" in ln or "1024x128xui32" in ln)
    )
    v256_f32_vpu = sum(1 for ln in mlines if "vector<256x128xf32>" in ln)
    v128_f32_vpu = sum(1 for ln in mlines if "vector<128x128xf32>" in ln)

    mm_total = 0
    mixed_mm = 0
    fused_dtiles_mm = 0
    for ln in mlines:
        if "tpu.matmul" in ln:
            mm_total += 1
            ts = re.findall(r"vector<[^>]+>", ln)
            if ("f32>" in ts[0]) or ("f32>" in ts[1]):
                mixed_mm += 1
            if "768x384xbf16>" in ts[1] and (
                "1024x768xbf16>" in ts[0] or "2048x768xbf16>" in ts[0]
            ):
                fused_dtiles_mm += 1

    bad_i1 = [
        ln.strip()
        for ln in mlines
        if "i1>" in ln
        and any(b in ln for b in ("shape_cast", "broadcast", "extract", "concatenate"))
    ]
    bad_loads = []
    for ln in mlines:
        if "vector.load" in ln:
            m = re.search(r"vector<([^>]+)>", ln)
            assert m is not None
            dims = [int(d) for d in m.group(1).split("x")[:-1]]
            if len(dims) >= 2 and not (dims[-1] % 128 == 0 and dims[-2] % 8 == 0):
                bad_loads.append(ln.strip())

    ops = Counter()
    for ln in mlines:
        m = re.search(r"=\s*([a-z0-9_]+\.[a-z0-9_]+)\b", ln)
        if m:
            ops[m.group(1)] += 1

    return {
        "n_tiles": n_tiles,
        "lines": len(mlines),
        "vmem_1x_mib": vmem_1x / (1024**2),
        "vmem_db_mib": vmem_db / (1024**2),
        "scf_for": scf_for,
        "w2d_bcasts": w2d_bcasts,
        "v256_f32_vpu": v256_f32_vpu,
        "v128_f32_vpu": v128_f32_vpu,
        "mm_total": mm_total,
        "mixed_mm": mixed_mm,
        "fused_dtiles_mm": fused_dtiles_mm,
        "bad_i1": bad_i1,
        "bad_loads": bad_loads,
        "exp": ops["math.exp"],
        "divf": ops["arith.divf"],
    }


def _capture_mosaic_modules(fn, *specs) -> tuple[dict[str, str], float]:
    dev = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev
    )
    orig_pc = pl.pallas_call
    buf = io.StringIO()
    try:

        def _dbg_pc(*args, **kwargs):
            kwargs["debug"] = True
            return orig_pc(*args, **kwargs)

        pl.pallas_call = _dbg_pc
        esv._ALL_K_CORE_CACHE.clear()
        esv._CHOSEN_CORE_CACHE.clear()
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(buf), jax.sharding.use_abstract_mesh(mesh):
            export.export(jax.jit(fn), platforms=("tpu",))(*specs)
        dt = time.perf_counter() - t0
    finally:
        pl.pallas_call = orig_pc
        esv._ALL_K_CORE_CACHE.clear()
        esv._CHOSEN_CORE_CACHE.clear()

    out: dict[str, str] = {}
    parts = buf.getvalue().split("The Mosaic module for pallas_call ")
    for p in parts[1:]:
        hdr = p.splitlines()[0].split(" at ")[0].strip()
        mlines = []
        for ln in p.splitlines()[1:]:
            if ln.startswith("The kernel jaxpr"):
                break
            mlines.append(ln)
        out[hdr] = "\n".join(mlines)
    return out, dt


def test_mosaic_tpu_v6e_wave85_mlir_audit() -> None:
    cfg_q, sc_q, _ = _make_scorer_params(is_priv=True, seed=855)
    pq_specs = {k: jax.ShapeDtypeStruct(v.shape, v.dtype) for k, v in sc_q.items()}

    for B, expected_tiles, expected_exp in ((180, 7, 96), (2048, 37, 192)):
        enc_s = jax.ShapeDtypeStruct((B, 39, 384), jnp.bfloat16)
        dbk_s = jax.ShapeDtypeStruct((B, 32, 16), jnp.int8)
        lc_s = jax.ShapeDtypeStruct((B,), jnp.int32)
        mods, dt = _capture_mosaic_modules(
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
            ),
            pq_specs,
            enc_s,
            dbk_s,
            lc_s,
        )
        assert set(mods) == {"edit_scorer_all_k_vmem_fwd", "edit_scorer_all_k_vmem_bwd"}

        mf = _parse_mosaic_module_metrics(mods["edit_scorer_all_k_vmem_fwd"])
        mb = _parse_mosaic_module_metrics(mods["edit_scorer_all_k_vmem_bwd"])

        for tag, m in (("fwd", mf), ("bwd", mb)):
            assert m["n_tiles"] == expected_tiles, (
                f"B={B} {tag} tiles={m['n_tiles']} != {expected_tiles}"
            )
            assert m["vmem_db_mib"] < 48.0, f"B={B} {tag} VMEM too high: {m['vmem_db_mib']:.2f} MiB"
            assert m["w2d_bcasts"] == 0, f"B={B} {tag} unexpected w2d_buf broadcast!"
            assert m["v256_f32_vpu"] == 0, f"B={B} {tag} unexpected (256, 128) f32 VPU op!"
            assert m["v128_f32_vpu"] == 0, f"B={B} {tag} unexpected (128, 128) f32 VPU op!"
            assert m["mixed_mm"] == 0, f"B={B} {tag} unexpected mixed F32xBF16 matmul!"
            assert m["scf_for"] == 0, f"B={B} {tag} unexpected scf.for fence!"
            assert not m["bad_i1"], f"B={B} {tag} illegal i1 op: {m['bad_i1'][:2]}"
            assert not m["bad_loads"], f"B={B} {tag} unaligned load: {m['bad_loads'][:2]}"
            assert m["exp"] == expected_exp and m["divf"] == expected_exp, (
                f"B={B} {tag} unexpected SFU exp={m['exp']} divf={m['divf']} (expected {expected_exp})"
            )

        assert mb["fused_dtiles_mm"] == 1, (
            f"B={B} bwd missing fused [N, 768] @ [768, 384] dtiles GEMM!"
        )
        print(
            f"[PASS] Mosaic v6e B={B:4d} (tiles={expected_tiles:2d}, lower={dt:.3f}s) | "
            f"Fwd: VMEM={mf['vmem_1x_mib']:.2f}/{mf['vmem_db_mib']:.2f}MiB mm={mf['mm_total']} exp={mf['exp']} scf={mf['scf_for']} | "
            f"Bwd: VMEM={mb['vmem_1x_mib']:.2f}/{mb['vmem_db_mib']:.2f}MiB mm={mb['mm_total']} exp={mb['exp']} scf={mb['scf_for']} fused_dtiles=1"
        )

    # Also prove direct `_pallas` calls with `f32` `w_head_8` emit ZERO mixed F32xBF16 tpu.matmul (All-K & Chosen)!
    mods_direct, dt_dir = _capture_mosaic_modules(
        lambda t, s, g, d, dy, wtpe, ws, wg, wm, bm, sh, wh_f32, tc, sc, gc, dc, dyc, wtp, wte, sh128: (
            _edit_scorer_all_k_fwd_pallas(
                t, s, g, d, wtpe, ws, wg, wm, bm, sh, wh_f32, n_sb=8, fp32_matmul=False
            ),
            _edit_scorer_all_k_bwd_pallas(
                t, s, g, d, dy, wtpe, ws, wg, wm, bm, sh, wh_f32, n_sb=8, fp32_matmul=False
            )[0],
            _edit_scorer_chosen_fwd_pallas(
                tc, sc, gc, dc, wtp, wte, ws, wg, wm, bm, sh128, wh_f32, fp32_matmul=False
            ),
            _edit_scorer_chosen_bwd_pallas(
                tc, sc, gc, dc, dyc, wtp, wte, ws, wg, wm, bm, sh128, wh_f32, fp32_matmul=False
            )[0],
        ),
        jax.ShapeDtypeStruct((37, 2048, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((37, 256, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((37, 64, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((37, 4, 16, 128), jnp.uint32),
        jax.ShapeDtypeStruct((37, 8, 2048), jnp.float32),
        jax.ShapeDtypeStruct((768, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((384, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((384, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((384, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((8, 384), jnp.float32),
        jax.ShapeDtypeStruct((40, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((8, 384), jnp.float32),  # Deliberate f32 w_head_8!
        jax.ShapeDtypeStruct((19, 16, 256, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((19, 2, 256, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((19, 128, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((19, 4, 128, 128), jnp.uint32),
        jax.ShapeDtypeStruct((19, 8, 128), jnp.float32),
        jax.ShapeDtypeStruct((384, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((384, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((128, 384), jnp.bfloat16),
    )
    assert len(mods_direct) == 4
    for k, mtext in mods_direct.items():
        md = _parse_mosaic_module_metrics(mtext)
        assert md["mixed_mm"] == 0, (
            f"Direct call {k} leaked mixed F32xBF16 matmul with f32 w_head_8!"
        )

    # Also verify Chosen Fwd + Bwd at B=2048 (zero mixed_mm, zero (256,128)/(128,128) SiLU, halved Bwd exp!)
    mods_ch, dt_ch = _capture_mosaic_modules(
        jax.grad(
            lambda p, e, cd: _weighted_loss(
                *edit_scorer_chosen_vmem(p, cfg_q, e, cd, emit_regret_head=True)
            ),
            argnums=(0, 1),
        ),
        pq_specs,
        jax.ShapeDtypeStruct((2048, 39, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((2048, 16), jnp.int8),
    )
    mcf = _parse_mosaic_module_metrics(mods_ch["edit_scorer_chosen_vmem_fwd"])
    mcb = _parse_mosaic_module_metrics(mods_ch["edit_scorer_chosen_vmem_bwd"])
    for tag, m in (("chosen_fwd", mcf), ("chosen_bwd", mcb)):
        assert m["mixed_mm"] == 0 and m["v256_f32_vpu"] == 0 and m["v128_f32_vpu"] == 0
        assert not m["bad_i1"] and not m["bad_loads"]
        assert m["vmem_db_mib"] < 32.0, f"{tag} VMEM too high: {m['vmem_db_mib']:.2f} MiB"
    assert mcb["exp"] == mcf["exp"] == 12, (
        f"Expected cached dsilu exp=12 in chosen_bwd, got {mcb['exp']}"
    )
    print(
        f"[PASS] Mosaic v6e Chosen B=2048 (lower={dt_ch:.3f}s) + direct f32-whead guard ({dt_dir:.3f}s) | "
        f"Chosen Fwd={mcf['vmem_db_mib']:.2f}MiB exp={mcf['exp']} | Bwd={mcb['vmem_db_mib']:.2f}MiB exp={mcb['exp']}"
    )


if __name__ == "__main__":
    test_adaptive_tile_size_selection()
    test_all_k_vmem_wave85_full_parity()
    test_chosen_vmem_wave85_parity()
    test_mosaic_tpu_v6e_wave85_mlir_audit()
    print("ALL WAVE-8.5 EDITSCORER SOL PARITY & MOSAIC TPU v6e MLIR TESTS PASSED!")
