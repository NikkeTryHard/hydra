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

from hydra3_tpu.config import V72ModelConfig, build_edge_type_39x39
from hydra3_tpu.kernels.attn_s39_packed import make_attn_s39_packed_op
from hydra3_tpu.kernels.attnres_fused import make_attnres_fused_op
from hydra3_tpu.kernels.event_gru_vmem import make_event_gru_vmem_op
from hydra3_tpu.kernels.ffn_selremat import make_ffn_selremat_op
from hydra3_tpu.kernels.rollout_mega_6l import make_rollout_mega_6l_op
from hydra3_tpu.model import (
    _bf16,
    _block_attnres,
    _f32,
    _gemm_bf16,
    _rmsnorm_bf16,
    backbone_forward,
    event_gru_forward,
)
from hydra3_tpu.safetensors_io import init_model_params, load_safetensors_params


def _rel(a: jax.Array, b: jax.Array) -> float:
    af, bf = _f32(a), _f32(b)
    return float(jnp.linalg.norm(af - bf) / jnp.maximum(jnp.linalg.norm(af), 1.0e-8))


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
    assert float(jnp.max(jnp.abs(_f32(ref(x, gamma, w_gu, w_dn)) - _f32(pal(x, gamma, w_gu, w_dn, 1e-6))))) == 0.0
    gr = jax.grad(lambda *a: jnp.sum(_f32(ref(*a)) * _f32(dy)), argnums=(0, 1, 2, 3))(x, gamma, w_gu, w_dn)
    gp = jax.grad(lambda *a: jnp.sum(_f32(pal(*a, 1e-6)) * _f32(dy)), argnums=(0, 1, 2, 3))(x, gamma, w_gu, w_dn)
    for a, b in zip(gr, gp):
        assert _rel(a, b) < 1.5e-2
    print("[PASS] Kernel 3 (FFN SelRemat) detect_races + grad parity")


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
        sc = 0.125 * jnp.einsum("brhd,bchd->bhrc", q, k, preferred_element_type=jnp.float32) + _f32(bg)[:, edge_j][None]
        p = _bf16(jax.nn.softmax(sc, axis=-1))
        o = jnp.einsum("bhrc,bchd->brhd", p, v, preferred_element_type=jnp.float32)
        return _gemm_bf16(_bf16(o * jax.nn.sigmoid(_f32(g))).reshape(B, 39, W), wo)

    pal = make_attn_s39_packed_op(edge_np, interpret=True)
    assert _rel(ref(x, gpa, wq, gq, gk, bg, wo), pal(x, gpa, wq, gq, gk, bg, wo, H, 1e-6)) < 1e-3
    gr = jax.grad(lambda *a: jnp.sum(_f32(ref(*a)) * _f32(dy)), argnums=(0, 1, 2, 3, 4, 5, 6))(x, gpa, wq, gq, gk, bg, wo)
    gp = jax.grad(lambda *a: jnp.sum(_f32(pal(*a, H, 1e-6)) * _f32(dy)), argnums=(0, 1, 2, 3, 4, 5, 6))(x, gpa, wq, gq, gk, bg, wo)
    for a, b in zip(gr, gp):
        assert _rel(a, b) < 2e-2
    print("[PASS] Kernel 1 (6-Game S=39 Attn) detect_races + grad parity")


def test_event_gru_and_rollout_mega() -> None:
    cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    ckpt = Path("/home/cachybtw/dev/hydra3/v7/v7.2/runs/official_zero_rl_14m/zero_rl_s1_14m/actor.ema.safetensors")
    params = load_safetensors_params(ckpt, cfg) if ckpt.exists() else init_model_params(cfg, seed=5)
    edge_np = build_edge_type_39x39()
    rng = np.random.default_rng(19)
    B = 8
    tok = jnp.asarray(rng.normal(0, 0.5, (B, 39, 96)).astype(np.float32), dtype=jnp.bfloat16)
    ev = jnp.asarray(rng.integers(0, 1 << 20, size=(B, 72), dtype=np.uint32))
    el = jnp.asarray([0, 1, 7, 8, 9, 35, 71, 72], dtype=jnp.int32)
    dy = jnp.asarray(rng.normal(0, 0.2, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16)

    gru_pal = make_event_gru_vmem_op(interpret=True)
    assert _rel(event_gru_forward(params, ev, el), event_gru_forward(params, ev, el, custom_gru_fn=gru_pal)) < 5e-3
    gr = jax.grad(lambda p: jnp.sum(_f32(event_gru_forward(p, ev, el)) * _f32(dy)))(params)
    gp = jax.grad(lambda p: jnp.sum(_f32(event_gru_forward(p, ev, el, custom_gru_fn=gru_pal)) * _f32(dy)))(params)
    for k in ("event_gru.gru_wx", "event_gru.gru_wh", "event_gru.gru_bx", "event_gru.gru_bh"):
        assert _rel(gr[k], gp[k]) < 2e-2

    y_ref = backbone_forward(params, cfg, tok, ev, el)
    y_mega = backbone_forward(
        params, cfg, tok, ev, el,
        kernel_ops={"rollout_mega_6l": make_rollout_mega_6l_op(edge_np, interpret=True)},
    )
    assert _rel(y_ref, y_mega) < 1e-2
    print("[PASS] Kernel 2 (Event-GRU VMEM) + Kernel 3B (6L Rollout Mega) detect_races + parity")


def test_attnres_fused_kernel() -> None:
    rng = np.random.default_rng(31)
    B, S, W = 4, 39, 384
    pal = make_attnres_fused_op(interpret=True)
    dy = jnp.asarray(rng.normal(0, 0.3, (B, S, W)).astype(np.float32), dtype=jnp.bfloat16)
    for M in (2, 3, 4):
        srcs = [jnp.asarray(rng.normal(0, 0.7, (B, S, W)).astype(np.float32), dtype=jnp.bfloat16) for _ in range(M)]
        q = jnp.asarray(rng.normal(0, 0.5, (W,)).astype(np.float32), dtype=jnp.bfloat16)
        assert float(jnp.max(jnp.abs(_f32(_block_attnres(srcs, q, 1e-6)) - _f32(pal(srcs, q, 1e-6))))) <= 1e-2
        gr = jax.grad(lambda ss, qv: jnp.sum(_f32(_block_attnres(ss, qv, 1e-6)) * _f32(dy)), argnums=(0, 1))(srcs, q)
        gp = jax.grad(lambda ss, qv: jnp.sum(_f32(pal(ss, qv, 1e-6)) * _f32(dy)), argnums=(0, 1))(srcs, q)
        for a, b in zip(gr[0], gp[0]):
            assert _rel(a, b) < 1e-2
        assert _rel(gr[1], gp[1]) < 1e-2
    print("[PASS] Kernel 3C (Zero-Stack Block-AttnRes M=2,3,4) detect_races + grad parity")


if __name__ == "__main__":
    test_ffn_selremat_kernel()
    test_attn_s39_packed_kernel()
    test_attnres_fused_kernel()
    test_event_gru_and_rollout_mega()
    print("ALL HYDRA3_TPU TIER-2 PALLAS KERNEL TESTS PASSED!")
