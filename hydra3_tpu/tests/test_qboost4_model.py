"""Standalone unit tests for Frontier Unlock #2 Part 1 (4-seat QBoost model & 24-ch VMEM kernel).

Verifies:
1. Zero-init invariant: `init_model_params(..., enable_qboost_4seat=True)` produces identically
   zero `q_opp_rank4_logits`, exact uniform `[0.25, 0.25, 0.25, 0.25]` softmax, action-invariant
   `q4_rel[..., 1:4]`, and identically zero `E[Q - V_exp]` across opponent seats (v6 & v7.3).
2. Non-zero random weights parity: XLA `edit_scorer_forward` vs Pallas `interpret=True`
   `edit_scorer_all_k_vmem` (both 7-game `encoded` and zero-copy 6-game `enc_sb`, plus
   `edit_scorer_all_k_qboost4_vmem`) across `wire_version=6` and `wire_version=7` and
   `tiny (W=128)`, `14m (W=384)`, and `21m (W=512)` dims, exact illegal-slot zero masking,
   and exact invariance of `action_logits`/`q_rank4_logits` vs `enable_qboost_4seat=False`.
3. `reprice_q4_rel_from_rank4` analytical math verification against FP64 NumPy softmax dot
   products for PL120 `[1.0, 0.6, 0.0, -1.2]`, Tenhou 7d `[90, 45, 0, -135]`, and mean-rank
   weights, checking canonical `[..., 3, 4]` and flat `[..., 12]` layouts, channel order,
   `valid_mask`, per-lane weights, and numerical stability.
"""

from __future__ import annotations

# ruff: noqa: E402  # Pin CPU platform and persistent XLA cache before importing jax
import os
import sys
import time
from pathlib import Path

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

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    V72ModelConfig,
    payoff_vector,
)
from hydra3_tpu.kernels.edit_scorer_vmem import (
    edit_scorer_all_k_qboost4_vmem,
    edit_scorer_all_k_vmem,
    make_edit_scorer_vmem_ops,
)
from hydra3_tpu.model import (
    ParamsDict,
    _bf16,
    _f32,
    edit_scorer_forward,
    forward_model,
    reprice_q4_rel_from_rank4,
)
from hydra3_tpu.safetensors_io import init_model_params
from jax import lax


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(_f32(a) - _f32(b))))


def _make_privq_cfg(
    width: int,
    *,
    wire_version: int = 6,
    enable_qboost_4seat: bool = True,
    depth: int = 1,
    enable_event_gru: bool = False,
) -> V72ModelConfig:
    assert width % 64 == 0
    return V72ModelConfig(
        preset=f"test_{width}",
        width=width,
        depth=depth,
        heads=width // 64,
        ff_dim=width * 2,
        is_priv_qcritic=True,
        enable_event_gru=enable_event_gru,
        enable_attn_res=True,
        enable_graph_bias=True,
        enable_dist_q_rank4=True,
        enable_qboost_4seat=enable_qboost_4seat,
        wire_version=wire_version,
    )


def _pack_enc_3g_sb(enc: jax.Array, *, align_sb: int = 2) -> jax.Array:
    """Pack `[B, 39, W]` into 3-game backbone superblocks `[n_sb, 128, W]`."""
    B, S, W = enc.shape
    assert S == SEQ_LEN
    n_sb_raw = (B + 2) // 3
    n_sb = ((n_sb_raw + align_sb - 1) // align_sb) * align_sb
    b_pad = n_sb * 3
    enc_p = (
        jnp.pad(enc, ((0, b_pad - B), (0, 0), (0, 0)), constant_values=jnp.asarray(0.0, enc.dtype))
        if b_pad > B
        else enc
    )
    sb = enc_p.reshape(n_sb, 3 * SEQ_LEN, W)
    return jnp.pad(
        sb, ((0, 0), (0, 128 - 3 * SEQ_LEN), (0, 0)), constant_values=jnp.asarray(0.0, enc.dtype)
    )


def _make_rich_candidates(
    rng: np.random.Generator,
    B: int,
    lcs_np: np.ndarray,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build realistic Mahjong candidate descriptors covering Chi-L/M/R, Pon, Kan, Riichi, Discard, Pass."""
    desc_bk_np = np.full((B, 32, 16), -1, dtype=np.int8)
    cf_bk_np = np.zeros((B, 32, CAND_FEAT_COLS_V73), dtype=np.float32)
    desc_rows: list[np.ndarray] = []
    gid_rows: list[int] = []
    offs_np = np.zeros((B,), dtype=np.int32)

    cursor = 0
    for b in range(B):
        lc = int(lcs_np[b])
        offs_np[b] = cursor
        for k in range(lc):
            row = np.full((16,), -1, dtype=np.int8)
            row[0] = np.int8(k)
            mode = (b + k) % 7
            if mode == 0:
                # Discard with red flag
                tile = int(rng.integers(0, 34))
                row[1] = 1
                row[2] = -1
                row[3] = np.int8(tile)
                row[4] = np.int8(int(rng.integers(0, 2)))
                row[5] = np.int8(int(rng.integers(0, 2)))
                row[7] = np.int8(tile)
                row[11] = row[4]
            elif mode == 1:
                # Chi-L (pri=r, rem={r+1, r+2})
                suit = int(rng.integers(0, 3))
                pri = suit * 9 + int(rng.integers(0, 7))
                row[1] = 4
                row[2] = 3
                row[3] = np.int8(pri)
                row[7] = np.int8(pri + 1)
                row[8] = np.int8(pri + 2)
                row[11] = np.int8(int(rng.integers(0, 2)))
                row[12] = np.int8(0)
            elif mode == 2:
                # Chi-M (pri=r, rem={r-1, r+1})
                suit = int(rng.integers(0, 3))
                pri = suit * 9 + int(rng.integers(1, 8))
                row[1] = 4
                row[2] = 3
                row[3] = np.int8(pri)
                row[7] = np.int8(pri - 1)
                row[8] = np.int8(pri + 1)
                row[11] = 0
                row[12] = np.int8(int(rng.integers(0, 2)))
            elif mode == 3:
                # Chi-R (pri=r, rem={r-2, r-1})
                suit = int(rng.integers(0, 3))
                pri = suit * 9 + int(rng.integers(2, 9))
                row[1] = 4
                row[2] = 3
                row[3] = np.int8(pri)
                row[7] = np.int8(pri - 2)
                row[8] = np.int8(pri - 1)
            elif mode == 4:
                # Pon (2 duplicate removals)
                tile = int(rng.integers(0, 34))
                row[1] = 5
                row[2] = np.int8(int(rng.integers(1, 4)))
                row[3] = np.int8(tile)
                row[7] = np.int8(tile)
                row[8] = np.int8(tile)
                row[11] = np.int8(int(rng.integers(0, 2)))
            elif mode == 5:
                # Ankan (4 duplicate removals)
                tile = int(rng.integers(0, 34))
                row[1] = 7
                row[2] = 0
                row[3] = np.int8(tile)
                row[7:11] = np.int8(tile)
                row[15] = 1
            else:
                # Pass / Tsumo (null pri, null src)
                row[1] = np.int8(0 if (k % 2 == 0) else 9)
                row[6] = np.int8(int(rng.integers(0, 2)))

            desc_bk_np[b, k] = row
            cf_bk_np[b, k] = rng.normal(0.0, 0.4, (CAND_FEAT_COLS_V73,)).astype(np.float32)
            desc_rows.append(row)
            gid_rows.append(b)
            cursor += 1

    # Add non-zero garbage in illegal slots to prove strict zero-masking on k >= legal_counts[b]
    for b in range(B):
        lc = int(lcs_np[b])
        if lc < 32:
            desc_bk_np[b, lc:, 1] = 1
            desc_bk_np[b, lc:, 3] = 5
            cf_bk_np[b, lc:] = 2.5

    if not desc_rows:
        desc_i8_np = np.zeros((1, 16), dtype=np.int8)
        gid_np = np.array([B], dtype=np.int32)
    else:
        desc_i8_np = np.stack(desc_rows, axis=0)
        gid_np = np.asarray(gid_rows, dtype=np.int32)

    return (
        jnp.asarray(desc_bk_np, dtype=jnp.int8),
        jnp.asarray(lcs_np, dtype=jnp.int32),
        jnp.asarray(cf_bk_np, dtype=jnp.bfloat16),
        jnp.asarray(desc_i8_np, dtype=jnp.int8),
        jnp.asarray(gid_np, dtype=jnp.int32),
        jnp.asarray(offs_np, dtype=jnp.int32),
    )


def _make_scorer_params_nonzero(
    width: int,
    *,
    wire_version: int,
    enable_qboost_4seat: bool,
    seed: int,
) -> ParamsDict:
    """Create non-zero random PrivQ scorer parameters matching exact safetensors_io shapes."""
    rng = np.random.default_rng(seed)

    def _rn(shape: tuple[int, ...], scale: float = 0.09) -> jax.Array:
        return jnp.asarray(rng.normal(0.0, scale, shape).astype(np.float32))

    p: ParamsDict = {
        "scorer.w_tile_prim": _rn((width, width)),
        "scorer.w_tile_edit": _rn((width, width)),
        "scorer.w_seat": _rn((width, width)),
        "scorer.w_glob": _rn((width, width)),
        "scorer.w_mid": _rn((width, width)),
        "scorer.b_mid": _rn((width,), 0.12),
        "scorer.b": _rn((width,), 0.12),
        "scorer.null_prim": _rn((width,), 0.12),
        "scorer.null_seat": _rn((width,), 0.12),
        "scorer.kind_emb": _rn((13, width), 0.12),
        "scorer.scal_emb": _rn((14, width), 0.12),
        "scorer.edit_cnt_emb": _rn((4, width), 0.12),
        "scorer.edit_red_emb": _rn((width,), 0.12),
        "scorer.w_out": _rn((width,), 0.12),
        "scorer.b_out": _rn((1,), 0.08),
        "scorer.w_q_rank4": _rn((4, width), 0.15),
        "scorer.b_q_rank4": _rn((4,), 0.12),
    }
    if wire_version >= 7:
        p["scorer.w_hero_seat"] = _rn((width, width), 0.09)
        p["scorer.chi_geom_emb"] = _rn((3, width), 0.15)
        p["scorer.w_cand_feat"] = _rn((width, CAND_FEAT_COLS_V73), 0.15)
    if enable_qboost_4seat:
        p["scorer.w_q_rank4_opp"] = _rn((12, width), 0.15)
        p["scorer.b_q_rank4_opp"] = _rn((12,), 0.12)
    return p


def test_zero_init_invariant() -> None:
    """Zero-init w_q_rank4_opp/b_q_rank4_opp -> q_opp==0, uniform softmax, action-invariant q4_rel[...,1:4], E[Q-V]==0."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(20260401)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)  # [1.0, 0.6, 0.0, -1.2]
    expected_unif_u = float(jnp.mean(u4))  # 0.25 * (1.0 + 0.6 + 0.0 - 1.2) = 0.1
    B = 6
    lcs_np = np.array([0, 1, 2, 4, 8, 16], dtype=np.int32)
    desc_bk, lcs, cf_bk, _, _, _ = _make_rich_candidates(rng, B, lcs_np)
    vmem_ops = make_edit_scorer_vmem_ops(interpret=True)

    for wver in (6, 7):
        cfg_on = _make_privq_cfg(128, wire_version=wver, enable_qboost_4seat=True)
        cfg_off = _make_privq_cfg(128, wire_version=wver, enable_qboost_4seat=False)
        params_on = init_model_params(cfg_on, seed=42 + wver, zero_init_v73=False)

        assert "scorer.w_q_rank4_opp" in params_on and "scorer.b_q_rank4_opp" in params_on
        assert float(jnp.max(jnp.abs(params_on["scorer.w_q_rank4_opp"]))) == 0.0
        assert float(jnp.max(jnp.abs(params_on["scorer.b_q_rank4_opp"]))) == 0.0

        # Give hero head non-zero weights so q_rank4_logits varies across actions while opp stays 0
        params_on["scorer.w_q_rank4"] = jnp.asarray(
            rng.normal(0.0, 0.15, (4, cfg_on.width)).astype(np.float32)
        )
        params_on["scorer.b_q_rank4"] = jnp.asarray([0.2, -0.1, 0.05, -0.15], dtype=jnp.float32)
        params_off = {
            k: v
            for k, v in params_on.items()
            if k not in ("scorer.w_q_rank4_opp", "scorer.b_q_rank4_opp")
        }

        tok_pub = jnp.asarray(
            rng.normal(0.0, 0.4, (B, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
        tok_priv = jnp.asarray(
            rng.normal(0.0, 0.4, (B, SEQ_LEN, PRIV_EXTRA_COLS)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
        tok_ext = (
            jnp.asarray(
                rng.normal(0.0, 0.4, (B, SEQ_LEN, TOK_EXT_COLS_V73)).astype(np.float32),
                dtype=jnp.bfloat16,
            )
            if wver >= 7
            else None
        )
        cf_in = cf_bk if wver >= 7 else None

        for backend_name, kops in (("xla", {}), ("pallas_vmem", vmem_ops)):
            out_on = forward_model(
                params_on,
                cfg_on,
                tok_pub,
                tokens_priv_extra_bf16=tok_priv,
                tokens_ext_bf16=tok_ext,
                desc_bk=desc_bk,
                cand_feat_bf16=cf_in,
                legal_counts=lcs,
                return_dense_bk=True,
                u4=u4,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=kops,
            )
            out_off = forward_model(
                params_off,
                cfg_off,
                tok_pub,
                tokens_priv_extra_bf16=tok_priv,
                tokens_ext_bf16=tok_ext,
                desc_bk=desc_bk,
                cand_feat_bf16=cf_in,
                legal_counts=lcs,
                return_dense_bk=True,
                u4=u4,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=kops,
            )
            assert out_off.q_opp_rank4_logits is None
            assert out_on.action_logits is not None and out_off.action_logits is not None
            assert out_on.q_rank4_logits is not None and out_off.q_rank4_logits is not None
            assert out_on.q_opp_rank4_logits is not None
            assert out_on.q_opp_rank4_logits.shape == (B, 32, 3, 4)
            assert out_on.q_opp_rank4_logits.dtype == jnp.float32

            # Zero-init opp logits must be identically 0.0
            assert float(jnp.max(jnp.abs(out_on.q_opp_rank4_logits))) == 0.0, (
                f"wver={wver} {backend_name}: non-zero zero-init q_opp_rank4_logits"
            )
            # Softmax of 0.0 must be exact uniform [0.25, 0.25, 0.25, 0.25]
            opp_probs = jax.nn.softmax(out_on.q_opp_rank4_logits, axis=-1)
            assert float(jnp.max(jnp.abs(opp_probs - 0.25))) < 1.0e-7

            # Repriced q4_rel[..., 1:4] must be strictly action-invariant -> E[Q - V_exp] == 0.0
            slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
            valid_bk = slot_k < lcs[:, None]
            q4_rel = reprice_q4_rel_from_rank4(
                out_on.q_rank4_logits,
                out_on.q_opp_rank4_logits,
                u4,
                valid_mask=valid_bk,
            )
            assert q4_rel.shape == (B, 32, 4)

            # 1) Exact dyadic uniform policy over legal actions (power-of-two lc in {1, 2, 4, 8, 16})
            pi_unif = jnp.where(
                valid_bk,
                1.0 / jnp.maximum(lcs.astype(jnp.float32)[:, None], 1.0),
                0.0,
            )
            v_exp_unif = jnp.sum(pi_unif[..., None] * q4_rel, axis=1)  # [B, 4]
            q_minus_v_unif = jnp.where(
                valid_bk[..., None], q4_rel - v_exp_unif[:, None, :], 0.0
            )  # [B, 32, 4]
            e_q_minus_v_unif = jnp.sum(pi_unif[..., None] * q_minus_v_unif, axis=1)  # [B, 4]
            assert float(jnp.max(jnp.abs(q_minus_v_unif[:, :, 1:4]))) < 1.0e-7
            assert float(jnp.max(jnp.abs(e_q_minus_v_unif[:, 1:4]))) < 1.0e-7

            # 2) Arbitrary non-uniform behavior policy over legal actions
            raw_pol = jnp.asarray(rng.normal(0.0, 1.5, (B, 32)).astype(np.float32))
            pi_rand = jnp.where(
                valid_bk,
                jax.nn.softmax(jnp.where(valid_bk, raw_pol, -1.0e30), axis=-1),
                0.0,
            )
            v_exp_rand = jnp.sum(pi_rand[..., None] * q4_rel, axis=1)
            q_minus_v_rand = jnp.where(valid_bk[..., None], q4_rel - v_exp_rand[:, None, :], 0.0)
            e_q_minus_v_rand = jnp.sum(pi_rand[..., None] * q_minus_v_rand, axis=1)
            assert float(jnp.max(jnp.abs(q_minus_v_rand[:, :, 1:4]))) < 1.0e-6
            assert float(jnp.max(jnp.abs(e_q_minus_v_rand[:, 1:4]))) < 1.0e-6

            for b in range(B):
                lc_b = int(lcs_np[b])
                if lc_b > 0:
                    opp_vals = q4_rel[b, :lc_b, 1:4]
                    assert float(jnp.max(jnp.abs(opp_vals - opp_vals[0:1, :]))) == 0.0
                    assert float(jnp.max(jnp.abs(opp_vals - expected_unif_u))) < 1.0e-6
                if lc_b < 32:
                    assert float(jnp.max(jnp.abs(q4_rel[b, lc_b:, :]))) == 0.0

            # Hero action_logits and q_rank4_logits remain unchanged vs enable_qboost_4seat=False
            tol_inv = 0.0 if backend_name == "xla" else 1.0e-5
            assert _max_abs(out_on.action_logits, out_off.action_logits) <= tol_inv
            assert _max_abs(out_on.q_rank4_logits, out_off.q_rank4_logits) <= tol_inv

    print(
        f"[PASS] 1. Zero-init 4-seat QBoost invariant (v6 & v7.3, XLA & Pallas) [{time.perf_counter() - t0:.2f}s]"
    )


def test_nonzero_xla_vs_pallas_parity() -> None:
    """Non-zero weights parity: XLA vs Pallas 24-ch (encoded & enc_sb) across v6/v7.3 and tiny/14m/21m."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(20260402)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)

    # Cover tiny (W=128), 14m (W=384), and 21m (W=512) across both wire_version=6 and wire_version=7
    cases = [
        ("tiny_v6", 128, 6, 12, True),
        ("tiny_v7", 128, 7, 12, True),
        ("14m_v6", 384, 6, 6, False),
        ("14m_v7", 384, 7, 6, True),
        ("21m_v6", 512, 6, 6, True),
        ("21m_v7", 512, 7, 6, False),
    ]

    for name, width, wver, B, emit_reg in cases:
        lcs_np = rng.integers(1, 33, size=(B,), dtype=np.int32)
        lcs_np[0] = 0
        lcs_np[1] = 1
        lcs_np[2] = 32
        desc_bk, lcs, cf_bk, desc_i8, gid, offs = _make_rich_candidates(rng, B, lcs_np)
        cf_in = cf_bk if wver >= 7 else None
        # Exercise uint16 bitcast path on v7.3 cases with even width // 128
        cf_in_vmem = (
            lax.bitcast_convert_type(cf_bk, jnp.uint16)
            if (wver >= 7 and (width // 128) % 2 == 0)
            else cf_in
        )

        cfg_on = _make_privq_cfg(width, wire_version=wver, enable_qboost_4seat=True)
        cfg_off = _make_privq_cfg(width, wire_version=wver, enable_qboost_4seat=False)
        p_on = _make_scorer_params_nonzero(
            width, wire_version=wver, enable_qboost_4seat=True, seed=100 + width + wver
        )
        p_off = {
            k: v
            for k, v in p_on.items()
            if k not in ("scorer.w_q_rank4_opp", "scorer.b_q_rank4_opp")
        }

        enc_bf16 = _bf16(jnp.asarray(rng.normal(0.0, 0.45, (B, SEQ_LEN, width)).astype(np.float32)))
        enc_sb_bf16 = _pack_enc_3g_sb(enc_bf16, align_sb=2)
        slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
        illegal_bk = slot_k >= lcs[:, None]

        # 1. XLA reference (enable_qboost_4seat=True vs False)
        xla_l_on, xla_q4_on, xla_reg_on, xla_opp_on = edit_scorer_forward(
            p_on,
            cfg_on,
            enc_bf16,
            desc_bk=desc_bk,
            cand_feat_bf16=cf_in,
            legal_counts=lcs,
            return_dense_bk=True,
            u4=u4,
            emit_regret_head=emit_reg,
            return_q_opp_rank4=True,
        )
        xla_l_off, xla_q4_off, xla_reg_off = edit_scorer_forward(
            p_off,
            cfg_off,
            enc_bf16,
            desc_bk=desc_bk,
            cand_feat_bf16=cf_in,
            legal_counts=lcs,
            return_dense_bk=True,
            u4=u4,
            emit_regret_head=emit_reg,
        )
        assert xla_q4_on is not None and xla_q4_off is not None and xla_opp_on is not None
        assert xla_opp_on.shape == (B, 32, 3, 4) and xla_opp_on.dtype == jnp.float32
        assert _max_abs(xla_l_on, xla_l_off) == 0.0, f"{name}: XLA action_logits drifted"
        assert _max_abs(xla_q4_on, xla_q4_off) == 0.0, f"{name}: XLA q_rank4_logits drifted"
        if emit_reg:
            assert xla_reg_on is not None and xla_reg_off is not None
            assert _max_abs(xla_reg_on, xla_reg_off) == 0.0
        # Exact illegal-slot masking in XLA
        assert float(jnp.max(jnp.abs(jnp.where(illegal_bk, xla_l_on, 0.0)))) == 0.0
        assert float(jnp.max(jnp.abs(jnp.where(illegal_bk[..., None], xla_q4_on, 0.0)))) == 0.0
        assert (
            float(jnp.max(jnp.abs(jnp.where(illegal_bk[..., None, None], xla_opp_on, 0.0)))) == 0.0
        )

        # 2. Pallas VMEM 24-ch (both 7-game `encoded` and zero-copy 6-game `enc_sb`)
        for path_name, use_sb in (("7g_encoded", False), ("6g_enc_sb", True)):
            if use_sb:
                sb_override = 1 if (width == 128 and wver == 7) else None
                pv_l_on, pv_q4_on, pv_reg_on, pv_opp_on = edit_scorer_all_k_vmem(
                    p_on,
                    cfg_on,
                    desc_bk=desc_bk,
                    cand_feat_bf16=cf_in_vmem,
                    legal_counts=lcs,
                    return_dense_bk=True,
                    u4=u4,
                    emit_regret_head=emit_reg,
                    return_q_opp_rank4=True,
                    interpret=True,
                    sb_per_tile=sb_override,
                    enc_sb=enc_sb_bf16,
                    orig_B=B,
                )
                pv_l_off, pv_q4_off, pv_reg_off = edit_scorer_all_k_vmem(
                    p_off,
                    cfg_off,
                    desc_bk=desc_bk,
                    cand_feat_bf16=cf_in_vmem,
                    legal_counts=lcs,
                    return_dense_bk=True,
                    u4=u4,
                    emit_regret_head=emit_reg,
                    interpret=True,
                    sb_per_tile=sb_override,
                    enc_sb=enc_sb_bf16,
                    orig_B=B,
                )
            else:
                pv_l_on, pv_q4_on, pv_reg_on, pv_opp_on = edit_scorer_all_k_qboost4_vmem(
                    p_on,
                    cfg_on,
                    enc_bf16,
                    desc_bk=desc_bk,
                    cand_feat_bf16=cf_in_vmem,
                    legal_counts=lcs,
                    return_dense_bk=True,
                    u4=u4,
                    emit_regret_head=emit_reg,
                    interpret=True,
                )
                pv_l_off, pv_q4_off, pv_reg_off = edit_scorer_all_k_vmem(
                    p_off,
                    cfg_off,
                    enc_bf16,
                    desc_bk=desc_bk,
                    cand_feat_bf16=cf_in_vmem,
                    legal_counts=lcs,
                    return_dense_bk=True,
                    u4=u4,
                    emit_regret_head=emit_reg,
                    interpret=True,
                )

            assert pv_q4_on is not None and pv_q4_off is not None and pv_opp_on is not None
            assert pv_opp_on.shape == (B, 32, 3, 4) and pv_opp_on.dtype == jnp.float32

            # Non-trivial signal check (ensure random weights actually produced active opp logits)
            assert float(jnp.max(jnp.abs(pv_opp_on))) > 1.0e-2

            # XLA vs Pallas BF16 parity (scale-aware BF16 ULP bound across tiny/14m/21m widths)
            err_l = _max_abs(xla_l_on, pv_l_on)
            err_q4 = _max_abs(xla_q4_on, pv_q4_on)
            err_opp = _max_abs(xla_opp_on, pv_opp_on)
            tol_l = 1.0e-2 + 5.0e-3 * float(jnp.max(jnp.abs(xla_l_on)))
            tol_q4 = 1.0e-2 + 5.0e-3 * float(jnp.max(jnp.abs(xla_q4_on)))
            tol_opp = 1.0e-2 + 5.0e-3 * float(jnp.max(jnp.abs(xla_opp_on)))
            assert err_l < tol_l, (
                f"{name}/{path_name} action_logits max_abs={err_l:.5f} (tol={tol_l:.5f})"
            )
            assert err_q4 < tol_q4, (
                f"{name}/{path_name} q_rank4_logits max_abs={err_q4:.5f} (tol={tol_q4:.5f})"
            )
            assert err_opp < tol_opp, (
                f"{name}/{path_name} q_opp_rank4_logits max_abs={err_opp:.5f} (tol={tol_opp:.5f})"
            )
            if emit_reg:
                assert xla_reg_on is not None and pv_reg_on is not None and pv_reg_off is not None
                err_reg = _max_abs(xla_reg_on, pv_reg_on)
                tol_reg = 1.0e-2 + 5.0e-3 * float(jnp.max(jnp.abs(xla_reg_on)))
                assert err_reg < tol_reg, (
                    f"{name}/{path_name} regret max_abs={err_reg:.5f} (tol={tol_reg:.5f})"
                )
                assert _max_abs(pv_reg_on, pv_reg_off) < 1.0e-5

            # Exact illegal-slot masking in Pallas
            assert float(jnp.max(jnp.abs(jnp.where(illegal_bk, pv_l_on, 0.0)))) == 0.0
            assert float(jnp.max(jnp.abs(jnp.where(illegal_bk[..., None], pv_q4_on, 0.0)))) == 0.0
            assert (
                float(jnp.max(jnp.abs(jnp.where(illegal_bk[..., None, None], pv_opp_on, 0.0))))
                == 0.0
            )

            # 24-ch vs 8-ch invariance on action_logits and q_rank4_logits
            assert _max_abs(pv_l_on, pv_l_off) < 1.0e-5, (
                f"{name}/{path_name}: 24-ch vs 8-ch action_logits mismatch"
            )
            assert _max_abs(pv_q4_on, pv_q4_off) < 1.0e-5, (
                f"{name}/{path_name}: 24-ch vs 8-ch q_rank4_logits mismatch"
            )

        # 3. Compact [TC, 3, 4] scatter path & explicit w_q_rank4_opp/b_q_rank4_opp override on tiny cases
        if width == 128:
            xla_tc_l, xla_tc_q4, _, xla_tc_opp = edit_scorer_forward(
                p_on,
                cfg_on,
                enc_bf16,
                desc_i8,
                gid,
                cand_feat_bf16=cf_in,
                cand_offsets=offs,
                legal_counts=lcs,
                return_dense_bk=False,
                u4=u4,
                return_q_opp_rank4=True,
            )
            pv_tc_l, pv_tc_q4, _, pv_tc_opp = edit_scorer_all_k_vmem(
                p_off,
                cfg_off,
                enc_bf16,
                desc_i8,
                gid,
                cand_feat_bf16=cf_in,
                cand_offsets=offs,
                legal_counts=lcs,
                return_dense_bk=False,
                u4=u4,
                return_q_opp_rank4=True,
                w_q_rank4_opp=p_on["scorer.w_q_rank4_opp"],
                b_q_rank4_opp=p_on["scorer.b_q_rank4_opp"],
                interpret=True,
            )
            assert xla_tc_q4 is not None and pv_tc_q4 is not None
            assert xla_tc_opp is not None and pv_tc_opp is not None
            assert xla_tc_opp.shape == (desc_i8.shape[0], 3, 4)
            assert pv_tc_opp.shape == (desc_i8.shape[0], 3, 4)
            assert _max_abs(xla_tc_l, pv_tc_l) < 2.0e-2
            assert _max_abs(xla_tc_q4, pv_tc_q4) < 2.0e-2
            assert _max_abs(xla_tc_opp, pv_tc_opp) < 2.0e-2

            # Guard check: passing w_q_rank4_opp with return_q_opp_rank4=False must raise ValueError
            try:
                edit_scorer_all_k_vmem(
                    p_off,
                    cfg_off,
                    enc_bf16,
                    desc_bk=desc_bk,
                    legal_counts=lcs,
                    return_dense_bk=True,
                    w_q_rank4_opp=p_on["scorer.w_q_rank4_opp"],
                    interpret=True,
                )
                raise AssertionError("Expected ValueError when return_q_opp_rank4=False")
            except ValueError:
                pass

    print(
        f"[PASS] 2. Non-zero XLA vs Pallas 24-ch parity (v6 & v7.3, W=128/384/512, 7g & enc_sb) [{time.perf_counter() - t0:.2f}s]"
    )


def test_reprice_q4_rel_from_rank4_math() -> None:
    """Analytical NumPy FP64 verification of `reprice_q4_rel_from_rank4` across payoff modes & layouts."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(20260403)
    B, K = 5, 32
    q_act_np = rng.normal(0.0, 2.0, (B, K, 4)).astype(np.float32)
    q_opp_np = rng.normal(0.0, 2.0, (B, K, 3, 4)).astype(np.float32)
    q_opp_flat_np = q_opp_np.reshape(B, K, 12)

    def _np_softmax_dot(logits: np.ndarray, weights: np.ndarray) -> np.ndarray:
        z = logits.astype(np.float64)
        z = z - np.max(z, axis=-1, keepdims=True)
        e = np.exp(z)
        p = e / np.sum(e, axis=-1, keepdims=True)
        return np.sum(p * weights.astype(np.float64), axis=-1).astype(np.float32)

    weight_sets = [
        ("pl120_arena", np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32), 1.0e-5),
        ("tenhou_7d", np.array([90.0, 45.0, 0.0, -135.0], dtype=np.float32), 1.0e-4),
        ("mean_rank", payoff_vector("mean_rank"), 1.0e-5),
    ]

    for name, w_np, tol in weight_sets:
        ref = np.empty((B, K, 4), dtype=np.float32)
        ref[..., 0] = _np_softmax_dot(q_act_np, w_np)
        for opp in range(3):
            ref[..., 1 + opp] = _np_softmax_dot(q_opp_np[..., opp, :], w_np)

        got_34 = reprice_q4_rel_from_rank4(
            jnp.asarray(q_act_np), jnp.asarray(q_opp_np), jnp.asarray(w_np)
        )
        got_12 = reprice_q4_rel_from_rank4(
            jnp.asarray(q_act_np), jnp.asarray(q_opp_flat_np), jnp.asarray(w_np)
        )
        assert got_34.shape == (B, K, 4) and got_34.dtype == jnp.float32
        assert _max_abs(got_34, got_12) == 0.0, f"{name}: [...,3,4] vs [...,12] layout mismatch"
        err = _max_abs(got_34, jnp.asarray(ref))
        assert err < tol, f"{name}: max_abs={err:.6e} >= {tol}"

    # Verify exact channel ordering: acting->1st, opp0(shimocha)->2nd, opp1(toimen)->3rd, opp2(kamicha)->4th
    w_tenhou = jnp.array([90.0, 45.0, 0.0, -135.0], dtype=jnp.float32)
    q_act_peak = jnp.array([[50.0, -50.0, -50.0, -50.0]], dtype=jnp.float32)
    q_opp_peak = jnp.array(
        [
            [
                [-50.0, 50.0, -50.0, -50.0],  # opp0 -> 2nd -> +45
                [-50.0, -50.0, 50.0, -50.0],  # opp1 -> 3rd -> 0
                [-50.0, -50.0, -50.0, 50.0],  # opp2 -> 4th -> -135
            ]
        ],
        dtype=jnp.float32,
    )
    q4_peak = reprice_q4_rel_from_rank4(q_act_peak, q_opp_peak, w_tenhou)
    assert _max_abs(q4_peak, w_tenhou[None, :]) < 1.0e-5

    # Verify per-lane [B, 4] weights + valid_mask masking + extreme logit numerical stability
    w_lane_np = np.stack(
        [
            np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            np.array([90.0, 45.0, 0.0, -135.0], dtype=np.float32),
            np.array([1.0, 0.5, 0.0, -1.5], dtype=np.float32),
            np.array([1.0, 0.5, 0.0, -2.0], dtype=np.float32),
            payoff_vector("mean_rank"),
        ],
        axis=0,
    )
    valid_bk_np = np.arange(K)[None, :] < np.array([[3], [1], [0], [16], [32]])
    got_lane = reprice_q4_rel_from_rank4(
        jnp.asarray(q_act_np),
        jnp.asarray(q_opp_np),
        jnp.asarray(w_lane_np),
        valid_mask=jnp.asarray(valid_bk_np),
    )
    for b in range(B):
        ref_b = reprice_q4_rel_from_rank4(
            jnp.asarray(q_act_np[b]),
            jnp.asarray(q_opp_np[b]),
            jnp.asarray(w_lane_np[b]),
            valid_mask=jnp.asarray(valid_bk_np[b]),
        )
        assert _max_abs(got_lane[b], ref_b) < 1.0e-5
    assert float(jnp.max(jnp.abs(jnp.where(~valid_bk_np[..., None], got_lane, 0.0)))) == 0.0

    # Extreme logits (+/- 500) must stay finite with no NaN/Inf
    q_ext_act = jnp.array([[500.0, -500.0, 0.0, -500.0]], dtype=jnp.float32)
    q_ext_opp = jnp.array(
        [
            [
                [-500.0, 500.0, -500.0, 0.0],
                [0.0, 0.0, 500.0, -500.0],
                [-500.0, -500.0, -500.0, 500.0],
            ]
        ],
        dtype=jnp.float32,
    )
    q4_ext = reprice_q4_rel_from_rank4(q_ext_act, q_ext_opp, w_tenhou)
    assert bool(jnp.all(jnp.isfinite(q4_ext)))
    assert _max_abs(q4_ext, w_tenhou[None, :]) < 1.0e-5

    print(
        f"[PASS] 3. reprice_q4_rel_from_rank4 analytical math & stability [{time.perf_counter() - t0:.2f}s]"
    )


def main() -> None:
    test_zero_init_invariant()
    test_nonzero_xla_vs_pallas_parity()
    test_reprice_q4_rel_from_rank4_math()
    print("[ALL PASS] test_qboost4_model")


if __name__ == "__main__":
    main()
