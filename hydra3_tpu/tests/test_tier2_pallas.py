"""CPU interpret=True (detect_races=True) race & gradient parity test suite for all Pallas Mosaic kernels.

Run strictly with JAX_PLATFORMS=cpu so local RTX 5070 GPU is never touched.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, V72ModelConfig, build_edge_type_39x39
from hydra3_tpu.kernels.attn_s39_packed import (
    make_attn3_fused_ar_op,
    make_attn_s39_packed_op,
    pack_games_3_3d,
    unpack_games_3_3d,
)
from hydra3_tpu.kernels.attnres_fused import make_attnres_fused_op
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.kernels.event_gru_vmem import (
    make_event_gru_vmem_op,
    make_event_gru_vmem_tb_op,
)
from hydra3_tpu.kernels.ffn_selremat import make_ffn_fused_ar_op, make_ffn_selremat_op
from hydra3_tpu.kernels.rollout_mega_6l import make_rollout_mega_6l_op
from hydra3_tpu.model import (
    _bf16,
    _block_attnres,
    _f32,
    _gemm_bf16,
    _gemm_bf16_to_f32,
    _rmsnorm_bf16,
    backbone_forward,
    event_gru_forward,
)
from hydra3_tpu.safetensors_io import init_model_params, load_safetensors_params


def _rel(a: jax.Array, b: jax.Array) -> float:
    af, bf = _f32(a), _f32(b)
    return float(jnp.linalg.norm(af - bf) / jnp.maximum(jnp.linalg.norm(af), 1.0e-8))


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(_f32(a) - _f32(b))))


def test_ffn_selremat_kernel() -> None:
    rng = np.random.default_rng(42)
    B, S, W, F = 4, 39, 384, 1024
    x = jnp.asarray(rng.normal(0, 0.5, (B, S, W)).astype(np.float32), dtype=jnp.bfloat16)
    gamma = jnp.asarray(rng.normal(1.0, 0.1, (W,)).astype(np.float32), dtype=jnp.bfloat16)
    w_gu = jnp.asarray(rng.normal(0, 0.05, (2 * F, W)).astype(np.float32), dtype=jnp.bfloat16)
    w_dn = jnp.asarray(rng.normal(0, 0.03, (W, F)).astype(np.float32), dtype=jnp.bfloat16)
    dy = jnp.asarray(rng.normal(0, 0.2, (B, S, W)).astype(np.float32), dtype=jnp.bfloat16)

    def ref(x, g, wgu, wdn):
        ln = _rmsnorm_bf16(x, g, 1e-6)
        gu = _gemm_bf16(ln, wgu)
        act = _bf16(jax.nn.silu(_f32(gu[:, :, :F])) * _f32(gu[:, :, F:]))
        return _gemm_bf16(act, wdn)

    pal = make_ffn_selremat_op(interpret=True)
    fwd_diff = _max_abs(ref(x, gamma, w_gu, w_dn), pal(x, gamma, w_gu, w_dn, 1e-6))
    assert fwd_diff == 0.0, f"FFN SelRemat fwd mismatch: {fwd_diff}"
    gr = jax.grad(lambda *a: jnp.sum(_f32(ref(*a)) * _f32(dy)), argnums=(0, 1, 2, 3))(
        x, gamma, w_gu, w_dn
    )
    gp = jax.grad(lambda *a: jnp.sum(_f32(pal(*a, 1e-6)) * _f32(dy)), argnums=(0, 1, 2, 3))(
        x, gamma, w_gu, w_dn
    )
    max_g = max(_rel(a, b) for a, b in zip(gr, gp))
    assert max_g < 1.5e-2, f"FFN SelRemat grad rel_l2={max_g}"
    print(
        f"[PASS] Kernel 3 (FFN SelRemat) detect_races + grad parity (fwd_max={fwd_diff:.2e}, grad_rel={max_g:.2e})"
    )


def test_ffn_fused_ar_kernel() -> None:
    """Verify K3_v3 make_ffn_fused_ar_op for M=1,2,3,4 x add_skip=False/True (detect_races=True)."""
    rng = np.random.default_rng(103)
    B, S, W, F = 6, 39, 384, 1024
    q_ar = jnp.asarray(rng.normal(0, 0.3, (W,)).astype(np.float32), dtype=jnp.bfloat16)
    gamma = jnp.asarray(rng.normal(1.0, 0.1, (W,)).astype(np.float32), dtype=jnp.bfloat16)
    w_gu = jnp.asarray(rng.normal(0, 0.05, (2 * F, W)).astype(np.float32), dtype=jnp.bfloat16)
    w_dn = jnp.asarray(rng.normal(0, 0.03, (W, F)).astype(np.float32), dtype=jnp.bfloat16)
    dy = jnp.asarray(rng.normal(0, 0.2, (B, S, W)).astype(np.float32), dtype=jnp.bfloat16)
    pal = make_ffn_fused_ar_op(interpret=True)

    worst_fwd_abs = 0.0
    worst_fwd_rel = 0.0
    worst_grad_rel = 0.0
    for M in (1, 2, 3, 4):
        srcs_3d = tuple(
            jnp.asarray(rng.normal(0, 0.5, (B, S, W)).astype(np.float32), dtype=jnp.bfloat16)
            for _ in range(M)
        )
        for add_skip in (False, True):

            def ref(ss, q, g, wgu, wdn, *, _m=M, _add_skip=add_skip):
                x_in = ss[0] if _m == 1 else _block_attnres(list(ss), q, 1e-6)
                ln = _rmsnorm_bf16(x_in, g, 1e-6)
                gu = _gemm_bf16(ln, wgu)
                act = _bf16(jax.nn.silu(_f32(gu[:, :, :F])) * _f32(gu[:, :, F:]))
                delta_f = _gemm_bf16_to_f32(act, wdn)
                return _bf16(_f32(ss[-1]) + delta_f) if _add_skip else _bf16(delta_f)

            def ref_f32_ar(ss, q, g, wgu, wdn, *, _m=M, _add_skip=add_skip):
                if _m == 1:
                    x_in = _f32(ss[0])
                else:
                    xs = jnp.stack([_f32(s) for s in ss], axis=0)
                    r_k = jax.lax.rsqrt(jnp.mean(xs * xs, axis=-1) + 1e-6)
                    al = jax.nn.softmax(jnp.sum(xs * _f32(q), axis=-1) * r_k, axis=0)
                    x_in = jnp.sum(al[..., None] * xs, axis=0)
                r2 = jax.lax.rsqrt(jnp.mean(x_in * x_in, axis=-1, keepdims=True) + 1e-6)
                ln = _bf16(x_in * r2 * _f32(g))
                gu = _gemm_bf16(ln, wgu)
                act = _bf16(jax.nn.silu(_f32(gu[:, :, :F])) * _f32(gu[:, :, F:]))
                delta_f = _gemm_bf16_to_f32(act, wdn)
                return _bf16(_f32(ss[-1]) + delta_f) if _add_skip else _bf16(delta_f)

            def run_pal(ss, q, g, wgu, wdn, *, _add_skip=add_skip):
                packed = [pack_games_3_3d(s, align_sb=2) for s in ss]
                n_sb = packed[0][1]
                y_sb = pal(tuple(p[0] for p in packed), q, g, wgu, wdn, 1e-6, _add_skip)
                return unpack_games_3_3d(y_sb, n_sb, B)

            y_r = ref(srcs_3d, q_ar, gamma, w_gu, w_dn)
            y_rf32 = ref_f32_ar(srcs_3d, q_ar, gamma, w_gu, w_dn)
            y_p = run_pal(srcs_3d, q_ar, gamma, w_gu, w_dn)
            f_abs = _max_abs(y_rf32, y_p)
            f_rel = _rel(y_rf32, y_p)
            worst_fwd_abs = max(worst_fwd_abs, f_abs)
            worst_fwd_rel = max(worst_fwd_rel, f_rel)
            assert f_rel < 5e-4, f"K3_v3 M={M} skip={add_skip} vs FP32-fused ref rel={f_rel}"
            assert _rel(y_r, y_p) < 1e-2, (
                f"K3_v3 M={M} skip={add_skip} vs BF16-unfused ref rel={_rel(y_r, y_p)}"
            )

            gr = jax.grad(lambda *a: jnp.sum(_f32(ref(*a)) * _f32(dy)), argnums=(0, 1, 2, 3, 4))(
                srcs_3d, q_ar, gamma, w_gu, w_dn
            )
            gp = jax.grad(
                lambda *a: jnp.sum(_f32(run_pal(*a)) * _f32(dy)), argnums=(0, 1, 2, 3, 4)
            )(srcs_3d, q_ar, gamma, w_gu, w_dn)
            for a, b in zip(gr[0], gp[0]):
                g_e = _rel(a, b)
                worst_grad_rel = max(worst_grad_rel, g_e)
                assert g_e < 2e-2, f"K3_v3 M={M} skip={add_skip} dsrc rel={g_e}"
            for idx in range(1, 5):
                if M == 1 and idx == 1:
                    assert float(jnp.max(jnp.abs(_f32(gp[1])))) == 0.0
                    continue
                g_e = _rel(gr[idx], gp[idx])
                worst_grad_rel = max(worst_grad_rel, g_e)
                assert g_e < 2e-2, f"K3_v3 M={M} skip={add_skip} param[{idx}] rel={g_e}"
    print(
        f"[PASS] Kernel 3_v3 (FFN Fused AttnRes+ResAdd M=1..4, skip=F/T) detect_races + parity "
        f"(fwd_abs={worst_fwd_abs:.2e}, fwd_rel={worst_fwd_rel:.2e}, grad_rel={worst_grad_rel:.2e})"
    )


def test_attn_s39_packed_kernel() -> None:
    rng = np.random.default_rng(77)
    B, S, W, H = 8, 39, 384, 6
    edge_np = build_edge_type_39x39()
    edge_j = jnp.asarray(edge_np, dtype=jnp.int32)
    x = jnp.asarray(rng.normal(0, 0.5, (B, S, W)).astype(np.float32), dtype=jnp.bfloat16)
    gpa = jnp.asarray(rng.normal(1.0, 0.1, (W,)).astype(np.float32), dtype=jnp.bfloat16)
    wq = jnp.asarray(rng.normal(0, 0.05, (4 * W, W)).astype(np.float32), dtype=jnp.bfloat16)
    gq = jnp.asarray(rng.normal(1.0, 0.1, (W,)).astype(np.float32), dtype=jnp.bfloat16)
    gk = jnp.asarray(rng.normal(1.0, 0.1, (W,)).astype(np.float32), dtype=jnp.bfloat16)
    bg = jnp.asarray(rng.normal(0, 0.2, (H, 16)).astype(np.float32), dtype=jnp.bfloat16)
    wo = jnp.asarray(rng.normal(0, 0.05, (W, W)).astype(np.float32), dtype=jnp.bfloat16)
    dy = jnp.asarray(rng.normal(0, 0.2, (B, S, W)).astype(np.float32), dtype=jnp.bfloat16)

    def ref(x, gpa, wq, gq, gk, bg, wo):
        ln = _rmsnorm_bf16(x, gpa, 1e-6)
        qgkv = _gemm_bf16(ln, wq)
        q = _rmsnorm_bf16(qgkv[:, :, 0:W].reshape(B, 39, H, 64), gq.reshape(H, 64), 1e-6)
        g = qgkv[:, :, W : 2 * W].reshape(B, 39, H, 64)
        k = _rmsnorm_bf16(qgkv[:, :, 2 * W : 3 * W].reshape(B, 39, H, 64), gk.reshape(H, 64), 1e-6)
        v = qgkv[:, :, 3 * W : 4 * W].reshape(B, 39, H, 64)
        sc = (
            0.125 * jnp.einsum("brhd,bchd->bhrc", q, k, preferred_element_type=jnp.float32)
            + _f32(bg)[:, edge_j][None]
        )
        p = _bf16(jax.nn.softmax(sc, axis=-1))
        o = jnp.einsum("bhrc,bchd->brhd", p, v, preferred_element_type=jnp.float32)
        return _gemm_bf16(_bf16(o * jax.nn.sigmoid(_f32(g))).reshape(B, 39, W), wo)

    pal = make_attn_s39_packed_op(edge_np, interpret=True)
    y_r = ref(x, gpa, wq, gq, gk, bg, wo)
    y_p = pal(x, gpa, wq, gq, gk, bg, wo, H, 1e-6)
    f_rel = _rel(y_r, y_p)
    assert f_rel < 1e-3, f"K1 standalone fwd rel={f_rel}"
    gr = jax.grad(lambda *a: jnp.sum(_f32(ref(*a)) * _f32(dy)), argnums=(0, 1, 2, 3, 4, 5, 6))(
        x, gpa, wq, gq, gk, bg, wo
    )
    gp = jax.grad(
        lambda *a: jnp.sum(_f32(pal(*a, H, 1e-6)) * _f32(dy)), argnums=(0, 1, 2, 3, 4, 5, 6)
    )(x, gpa, wq, gq, gk, bg, wo)
    g_rel = max(_rel(a, b) for a, b in zip(gr, gp))
    assert g_rel < 2e-2, f"K1 standalone grad rel={g_rel}"
    print(
        f"[PASS] Kernel 1 (3-Game S=39 Attn standalone) detect_races + parity (fwd_rel={f_rel:.2e}, grad_rel={g_rel:.2e})"
    )


def test_attn3_fused_ar_kernel() -> None:
    """Verify K1_v3 make_attn3_fused_ar_op for M=1,2,3,4 x add_skip=False/True (detect_races=True)."""
    rng = np.random.default_rng(177)
    B, S, W, H = 5, 39, 384, 6  # non-multiple of 3 tests 117/128 pad + padded-game guard!
    edge_np = build_edge_type_39x39()
    edge_j = jnp.asarray(edge_np, dtype=jnp.int32)
    q_ar = jnp.asarray(rng.normal(0, 0.3, (W,)).astype(np.float32), dtype=jnp.bfloat16)
    gpa = jnp.asarray(rng.normal(1.0, 0.1, (W,)).astype(np.float32), dtype=jnp.bfloat16)
    wq = jnp.asarray(rng.normal(0, 0.05, (4 * W, W)).astype(np.float32), dtype=jnp.bfloat16)
    gq = jnp.asarray(rng.normal(1.0, 0.1, (W,)).astype(np.float32), dtype=jnp.bfloat16)
    gk = jnp.asarray(rng.normal(1.0, 0.1, (W,)).astype(np.float32), dtype=jnp.bfloat16)
    bg = jnp.asarray(rng.normal(0, 0.2, (H, 16)).astype(np.float32), dtype=jnp.bfloat16)
    wo = jnp.asarray(rng.normal(0, 0.05, (W, W)).astype(np.float32), dtype=jnp.bfloat16)
    dy = jnp.asarray(rng.normal(0, 0.2, (B, S, W)).astype(np.float32), dtype=jnp.bfloat16)
    pal = make_attn3_fused_ar_op(edge_np, interpret=True)

    worst_fwd_abs = 0.0
    worst_fwd_rel = 0.0
    worst_grad_rel = 0.0
    for M in (1, 2, 3, 4):
        srcs_3d = tuple(
            jnp.asarray(rng.normal(0, 0.5, (B, S, W)).astype(np.float32), dtype=jnp.bfloat16)
            for _ in range(M)
        )
        for add_skip in (False, True):

            def ref(ss, qar, gpa_, wq_, gq_, gk_, bg_, wo_, *, _m=M, _add_skip=add_skip):
                x_in = ss[0] if _m == 1 else _block_attnres(list(ss), qar, 1e-6)
                ln = _rmsnorm_bf16(x_in, gpa_, 1e-6)
                qgkv = _gemm_bf16(ln, wq_)
                q = _rmsnorm_bf16(qgkv[:, :, 0:W].reshape(B, 39, H, 64), gq_.reshape(H, 64), 1e-6)
                g = qgkv[:, :, W : 2 * W].reshape(B, 39, H, 64)
                k = _rmsnorm_bf16(
                    qgkv[:, :, 2 * W : 3 * W].reshape(B, 39, H, 64), gk_.reshape(H, 64), 1e-6
                )
                v = qgkv[:, :, 3 * W : 4 * W].reshape(B, 39, H, 64)
                sc = (
                    0.125 * jnp.einsum("brhd,bchd->bhrc", q, k, preferred_element_type=jnp.float32)
                    + _f32(bg_)[:, edge_j][None]
                )
                p = _bf16(jax.nn.softmax(sc, axis=-1))
                o = jnp.einsum("bhrc,bchd->brhd", p, v, preferred_element_type=jnp.float32)
                delta_f = _gemm_bf16_to_f32(
                    _bf16(o * jax.nn.sigmoid(_f32(g))).reshape(B, 39, W), wo_
                )
                return _bf16(_f32(ss[-1]) + delta_f) if _add_skip else _bf16(delta_f)

            def ref_f32_ar(ss, qar, gpa_, wq_, gq_, gk_, bg_, wo_, *, _m=M, _add_skip=add_skip):
                if _m == 1:
                    x_in = _f32(ss[0])
                else:
                    xs = jnp.stack([_f32(s) for s in ss], axis=0)
                    r_k = jax.lax.rsqrt(jnp.mean(xs * xs, axis=-1) + 1e-6)
                    al = jax.nn.softmax(jnp.sum(xs * _f32(qar), axis=-1) * r_k, axis=0)
                    x_in = jnp.sum(al[..., None] * xs, axis=0)
                r2 = jax.lax.rsqrt(jnp.mean(x_in * x_in, axis=-1, keepdims=True) + 1e-6)
                ln = _bf16(x_in * r2 * _f32(gpa_))
                qgkv = _gemm_bf16(ln, wq_)
                q = _rmsnorm_bf16(qgkv[:, :, 0:W].reshape(B, 39, H, 64), gq_.reshape(H, 64), 1e-6)
                g = qgkv[:, :, W : 2 * W].reshape(B, 39, H, 64)
                k = _rmsnorm_bf16(
                    qgkv[:, :, 2 * W : 3 * W].reshape(B, 39, H, 64), gk_.reshape(H, 64), 1e-6
                )
                v = qgkv[:, :, 3 * W : 4 * W].reshape(B, 39, H, 64)
                sc = (
                    0.125 * jnp.einsum("brhd,bchd->bhrc", q, k, preferred_element_type=jnp.float32)
                    + _f32(bg_)[:, edge_j][None]
                )
                p = _bf16(jax.nn.softmax(sc, axis=-1))
                o = jnp.einsum("bhrc,bchd->brhd", p, v, preferred_element_type=jnp.float32)
                delta_f = _gemm_bf16_to_f32(
                    _bf16(o * jax.nn.sigmoid(_f32(g))).reshape(B, 39, W), wo_
                )
                return _bf16(_f32(ss[-1]) + delta_f) if _add_skip else _bf16(delta_f)

            def run_pal(ss, qar, gpa_, wq_, gq_, gk_, bg_, wo_, *, _add_skip=add_skip):
                packed = [pack_games_3_3d(s, align_sb=2) for s in ss]
                n_sb = packed[0][1]
                y_sb = pal(
                    tuple(p[0] for p in packed),
                    qar,
                    gpa_,
                    wq_,
                    gq_,
                    gk_,
                    bg_,
                    wo_,
                    H,
                    1e-6,
                    _add_skip,
                )
                return unpack_games_3_3d(y_sb, n_sb, B)

            y_r = ref(srcs_3d, q_ar, gpa, wq, gq, gk, bg, wo)
            y_rf32 = ref_f32_ar(srcs_3d, q_ar, gpa, wq, gq, gk, bg, wo)
            y_p = run_pal(srcs_3d, q_ar, gpa, wq, gq, gk, bg, wo)
            f_abs = _max_abs(y_rf32, y_p)
            f_rel = _rel(y_rf32, y_p)
            worst_fwd_abs = max(worst_fwd_abs, f_abs)
            worst_fwd_rel = max(worst_fwd_rel, f_rel)
            assert f_rel < 2e-3, f"K1_v3 M={M} skip={add_skip} vs FP32-fused ref rel={f_rel}"
            assert _rel(y_r, y_p) < 1e-2, (
                f"K1_v3 M={M} skip={add_skip} vs BF16-unfused ref rel={_rel(y_r, y_p)}"
            )

            gr = jax.grad(
                lambda *a: jnp.sum(_f32(ref(*a)) * _f32(dy)), argnums=(0, 1, 2, 3, 4, 5, 6, 7)
            )(srcs_3d, q_ar, gpa, wq, gq, gk, bg, wo)
            gp = jax.grad(
                lambda *a: jnp.sum(_f32(run_pal(*a)) * _f32(dy)), argnums=(0, 1, 2, 3, 4, 5, 6, 7)
            )(srcs_3d, q_ar, gpa, wq, gq, gk, bg, wo)
            for a, b in zip(gr[0], gp[0]):
                g_e = _rel(a, b)
                worst_grad_rel = max(worst_grad_rel, g_e)
                assert g_e < 2.5e-2, f"K1_v3 M={M} skip={add_skip} dsrc rel={g_e}"
            for idx in range(1, 8):
                if M == 1 and idx == 1:
                    assert float(jnp.max(jnp.abs(_f32(gp[1])))) == 0.0
                    continue
                g_e = _rel(gr[idx], gp[idx])
                worst_grad_rel = max(worst_grad_rel, g_e)
                assert g_e < 2.5e-2, f"K1_v3 M={M} skip={add_skip} param[{idx}] rel={g_e}"
    print(
        f"[PASS] Kernel 1_v3 (3-Game Dual-Head Attn+AttnRes+ResAdd M=1..4, skip=F/T) detect_races + parity "
        f"(fwd_abs={worst_fwd_abs:.2e}, fwd_rel={worst_fwd_rel:.2e}, grad_rel={worst_grad_rel:.2e})"
    )


def test_event_gru_and_rollout_mega() -> None:
    cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    ckpt = Path(
        "/home/cachybtw/dev/hydra3/v7/v7.2/runs/official_zero_rl_14m/zero_rl_s1_14m/actor.ema.safetensors"
    )
    params = load_safetensors_params(ckpt, cfg) if ckpt.exists() else init_model_params(cfg, seed=5)
    edge_np = build_edge_type_39x39()
    rng = np.random.default_rng(19)
    B = 8
    tok = jnp.asarray(
        rng.normal(0, 0.5, (B, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32), dtype=jnp.bfloat16
    )
    ev = jnp.asarray(rng.integers(0, 1 << 20, size=(B, 72), dtype=np.uint32))
    el = jnp.asarray([0, 1, 7, 8, 9, 35, 71, 72], dtype=jnp.int32)
    dy = jnp.asarray(rng.normal(0, 0.2, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16)

    # 1. Legacy K2 wrapper
    gru_pal = make_event_gru_vmem_op(interpret=True)
    y_eg_ref = event_gru_forward(params, ev, el)
    assert _rel(y_eg_ref, event_gru_forward(params, ev, el, custom_gru_fn=gru_pal)) < 5e-3

    # 2. K2_v2 native time-major [72, B, 384] -> [72, B, 128] (zero swapaxes, zero concat!)
    gru_tb = make_event_gru_vmem_tb_op(interpret=True)
    y_eg_tb = event_gru_forward(params, ev, el, custom_gru_tb_fn=gru_tb)
    _tb_fwd_abs = _max_abs(y_eg_ref, y_eg_tb)
    tb_fwd_rel = _rel(y_eg_ref, y_eg_tb)
    assert tb_fwd_rel < 5e-3, f"K2_v2 native time-major Event-GRU fwd rel={tb_fwd_rel}"
    gr = jax.grad(lambda p: jnp.sum(_f32(event_gru_forward(p, ev, el)) * _f32(dy)))(params)
    gp = jax.grad(
        lambda p: jnp.sum(_f32(event_gru_forward(p, ev, el, custom_gru_tb_fn=gru_tb)) * _f32(dy))
    )(params)
    eg_keys = (
        "event_gru.emb_table",
        "event_gru.dw1_w",
        "event_gru.dw2_w",
        "event_gru.gru_wx",
        "event_gru.gru_wh",
        "event_gru.gru_bx",
        "event_gru.gru_bh",
        "event_gru.w_out_proj",
    )
    tb_grad_rel = max(_rel(gr[k], gp[k]) for k in eg_keys)
    assert tb_grad_rel < 2e-2, f"K2_v2 native time-major Event-GRU grad rel={tb_grad_rel}"

    # 3. K3B_v2 6L Rollout Mega (both on-the-fly AND pre-stacked pack_weights!)
    mega_op = make_rollout_mega_6l_op(edge_np, interpret=True)
    y_ref = backbone_forward(params, cfg, tok, ev, el)
    y_mega = backbone_forward(
        params, cfg, tok, ev, el, kernel_ops={"rollout_mega_6l": mega_op, "event_gru_tb": gru_tb}
    )
    sw = mega_op.pack_weights(params, cfg)
    y_mega_pre = backbone_forward(
        {**params, "_stacked_rollout_w": sw},
        cfg,
        tok,
        ev,
        el,
        kernel_ops={"rollout_mega_6l": mega_op, "event_gru_tb": gru_tb},
    )
    assert _max_abs(y_mega, y_mega_pre) == 0.0, (
        "Pre-stacked rollout mega must be bit-exact to on-the-fly!"
    )
    mega_abs = _max_abs(y_ref, y_mega_pre)
    mega_rel = _rel(y_ref, y_mega_pre)
    assert mega_rel < 1e-2, f"K3B_v2 Rollout Mega rel={mega_rel}"
    print(
        f"[PASS] Kernel 2_v2 (Native TB Event-GRU fwd_rel={tb_fwd_rel:.2e}, grad_rel={tb_grad_rel:.2e}) + "
        f"Kernel 3B_v2 (Pre-Stacked 6L Mega fwd_abs={mega_abs:.2e}, fwd_rel={mega_rel:.2e}) detect_races + parity"
    )


def test_full_6l_wave56_backbone_and_split_stem() -> None:
    """Verify full 6-layer Wave-5/6 train_ops (detect_races=True) Fwd+Bwd AND Split-Stem PrivQ parity."""
    rng = np.random.default_rng(2026)
    B = 6
    tr_ops, _ = make_kernel_ops("tier2", interpret=True)

    # 1. Full 6-layer Actor backbone Fwd + Bwd with Wave-5/6 fused train_ops vs XLA reference
    a_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    ap = init_model_params(a_cfg, seed=17)
    tok = jnp.asarray(
        rng.normal(0, 0.4, (B, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32), dtype=jnp.bfloat16
    )
    ev = jnp.asarray(rng.integers(0, 1 << 20, size=(B, 72), dtype=np.uint32))
    el = jnp.asarray([0, 3, 8, 17, 45, 72], dtype=jnp.int32)
    dy = jnp.asarray(rng.normal(0, 0.2, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16)

    y_ref = backbone_forward(ap, a_cfg, tok, ev, el)
    y_w56 = backbone_forward(ap, a_cfg, tok, ev, el, kernel_ops=tr_ops)
    bb_abs = _max_abs(y_ref, y_w56)
    bb_rel = _rel(y_ref, y_w56)
    assert bb_rel < 1.5e-2, f"Full 6L Wave-5/6 backbone fwd rel={bb_rel}"

    gr = jax.grad(lambda p: jnp.sum(_f32(backbone_forward(p, a_cfg, tok, ev, el)) * _f32(dy)))(ap)
    gw = jax.grad(
        lambda p: jnp.sum(
            _f32(backbone_forward(p, a_cfg, tok, ev, el, kernel_ops=tr_ops)) * _f32(dy)
        )
    )(ap)
    bb_keys = [
        k
        for k in ap
        if k.startswith(("stem.", "event_gru.", "layers.", "attnres.", "final_norm."))
        and float(jnp.linalg.norm(_f32(gr[k]))) > 1e-6
    ]
    bb_grad_rel = max(_rel(gr[k], gw[k]) for k in bb_keys)
    assert bb_grad_rel < 3.5e-2, f"Full 6L Wave-5/6 backbone grad rel={bb_grad_rel}"

    # 2. Split-stem PrivQ parity vs concatenated [B, 39, 144] (Fwd + Bwd)
    q_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=True)
    qp = init_model_params(q_cfg, seed=29)
    priv_ex = jnp.asarray(rng.normal(0, 0.4, (B, 39, 16)).astype(np.float32), dtype=jnp.bfloat16)
    tok_cat = jnp.concatenate([tok, priv_ex], axis=-1)

    y_cat = backbone_forward(qp, q_cfg, tok_cat, ev, el)
    y_spl = backbone_forward(qp, q_cfg, tok, ev, el, tokens_priv_extra_bf16=priv_ex)
    sp_abs = _max_abs(y_cat, y_spl)
    sp_rel = _rel(y_cat, y_spl)
    assert sp_rel < 1e-4, f"Split-stem PrivQ fwd mismatch: abs={sp_abs}, rel={sp_rel}"

    g_cat = jax.grad(
        lambda p: jnp.sum(_f32(backbone_forward(p, q_cfg, tok_cat, ev, el)) * _f32(dy))
    )(qp)
    g_spl = jax.grad(
        lambda p: jnp.sum(
            _f32(backbone_forward(p, q_cfg, tok, ev, el, tokens_priv_extra_bf16=priv_ex)) * _f32(dy)
        )
    )(qp)
    sp_grad_rel = _rel(g_cat["stem.w"], g_spl["stem.w"])
    assert sp_grad_rel < 1e-4, f"Split-stem PrivQ stem.w grad mismatch: rel={sp_grad_rel}"
    print(
        f"[PASS] Full 6L Wave-5/6 Backbone (fwd_abs={bb_abs:.2e}, fwd_rel={bb_rel:.2e}, grad_rel={bb_grad_rel:.2e}) + "
        f"Split-Stem PrivQ (fwd_abs={sp_abs:.2e}, fwd_rel={sp_rel:.2e}, stem_grad_rel={sp_grad_rel:.2e})"
    )


def test_attnres_fused_kernel() -> None:
    rng = np.random.default_rng(31)
    B, S, W = 4, 39, 384
    pal = make_attnres_fused_op(interpret=True)
    dy = jnp.asarray(rng.normal(0, 0.3, (B, S, W)).astype(np.float32), dtype=jnp.bfloat16)
    worst_abs = 0.0
    worst_grad = 0.0
    for M in (2, 3, 4):
        srcs = [
            jnp.asarray(rng.normal(0, 0.7, (B, S, W)).astype(np.float32), dtype=jnp.bfloat16)
            for _ in range(M)
        ]
        q = jnp.asarray(rng.normal(0, 0.5, (W,)).astype(np.float32), dtype=jnp.bfloat16)
        f_abs = _max_abs(_block_attnres(srcs, q, 1e-6), pal(srcs, q, 1e-6))
        worst_abs = max(worst_abs, f_abs)
        assert f_abs <= 1e-2
        gr = jax.grad(
            lambda ss, qv: jnp.sum(_f32(_block_attnres(ss, qv, 1e-6)) * _f32(dy)), argnums=(0, 1)
        )(srcs, q)
        gp = jax.grad(lambda ss, qv: jnp.sum(_f32(pal(ss, qv, 1e-6)) * _f32(dy)), argnums=(0, 1))(
            srcs, q
        )
        for a, b in zip(gr[0], gp[0]):
            g_e = _rel(a, b)
            worst_grad = max(worst_grad, g_e)
            assert g_e < 1e-2
        gq_e = _rel(gr[1], gp[1])
        worst_grad = max(worst_grad, gq_e)
        assert gq_e < 1e-2
    print(
        f"[PASS] Kernel 3C (Zero-Stack Block-AttnRes M=2,3,4) detect_races + parity (fwd_abs={worst_abs:.2e}, grad_rel={worst_grad:.2e})"
    )


if __name__ == "__main__":
    test_ffn_selremat_kernel()
    test_ffn_fused_ar_kernel()
    test_attn_s39_packed_kernel()
    test_attn3_fused_ar_kernel()
    test_attnres_fused_kernel()
    test_event_gru_and_rollout_mega()
    test_full_6l_wave56_backbone_and_split_stem()
    print("ALL HYDRA3_TPU TIER-2 PALLAS KERNEL TESTS PASSED!")
