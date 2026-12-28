"""Wave-149C CPU parity, race-detection, and offline TPU v6e MLIR tests for fused Rollout+ValueHead."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    str(Path(__file__).resolve().parents[2] / ".pixi" / "jax-cache-tpu-v1"),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1.0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    V72ModelConfig,
    build_edge_type_39x39,
    default_max_events_for_wire,
)
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.kernels.rollout_mini_noar import (
    _stage_rollout_noar_pallas,
    make_rollout_mini_noar_op,
    pack_mini_rollout_weights,
    pack_mini_value_head_weights,
)
from hydra3_tpu.model import forward_model, value_head_forward_sb
from hydra3_tpu.safetensors_io import init_model_params
from jax import export


def test_rollout_vh_pallas_parity_and_races() -> None:
    """Fused ValueHead epilogue matches separate rollout+ValueHead under detect_races=True."""
    et = build_edge_type_39x39()
    # Use depth=2, stage_depth=2 (exact same prologue + ping-pong + ValueHead epilogue) so real
    # Pallas `interpret=True, detect_races=True` executes Dual-1024, Dual-512, Single & W=384 fast.
    cases = (
        ("Dual1024_5m", 256, 4, 512, 8, True, 16, 47),
        ("Dual512_5m", 256, 4, 512, 4, True, 8, 22),
        ("Single_5m", 256, 4, 512, 2, False, 2, 5),
        ("Dual512_W384", 384, 6, 768, 4, True, 8, 23),
    )
    for label, width, heads, ff_dim, sb_c, dual, n_sb, orig_b in cases:
        cfg = V72ModelConfig(
            preset="5m_clean" if width == 256 else "14m",
            width=width,
            depth=4,
            heads=heads,
            ff_dim=ff_dim,
            enable_attn_res=False,
            enable_graph_bias=True,
            is_priv_qcritic=True,
        )
        params = init_model_params(cfg, seed=14930)
        rng = np.random.default_rng(14930)
        r0_sb = jnp.asarray(rng.normal(0.0, 0.5, size=(n_sb, 128, width)), dtype=jnp.bfloat16)
        sw4 = pack_mini_rollout_weights(params, cfg, edge_type_39=et)
        sw = jax.tree.map(lambda x: x[:2] if (x.ndim >= 3 and x.shape[0] == 4) else x, sw4)
        vh_w = pack_mini_value_head_weights(params, cfg)
        sb_per_tile = (2 * sb_c) if dual else sb_c
        n_tiles = n_sb // sb_per_tile
        r0_tiled = r0_sb.reshape(n_tiles, sb_per_tile * 128, width)
        enc_ref = _stage_rollout_noar_pallas(
            0,
            (r0_tiled,),
            sw,
            depth=2,
            stage_depth=2,
            is_last=True,
            H=heads,
            F=ff_dim,
            eps=cfg.rms_eps,
            sb_c=sb_c,
            dual=dual,
            interpret=True,
        ).reshape(n_sb, 128, width)
        rk4_ref, hlg_ref = value_head_forward_sb(params, cfg, enc_ref, orig_b, use_pallas=False)
        y_vh_tiled = _stage_rollout_noar_pallas(
            0,
            (r0_tiled,),
            sw,
            depth=2,
            stage_depth=2,
            is_last=True,
            H=heads,
            F=ff_dim,
            eps=cfg.rms_eps,
            sb_c=sb_c,
            dual=dual,
            vh_w=vh_w,
            interpret=True,
        )
        n_pairs_tot = n_sb // 2
        y_live = y_vh_tiled.reshape(n_pairs_tot, 8, 128)[:, 0:6, :].reshape(n_pairs_tot * 6, 128)[
            :orig_b, :
        ]
        rk4_got = y_live[:, 0:16].reshape(orig_b, 4, 4)
        hlg_got = y_live[:, 16:37]
        d_rk4 = float(jnp.max(jnp.abs(rk4_got - rk4_ref)))
        d_hlg = float(jnp.max(jnp.abs(hlg_got - hlg_ref)))
        assert d_rk4 < 2.0e-2 and d_hlg < 2.0e-2, f"{label}: rk4={d_rk4:.3e} hlg={d_hlg:.3e}"
        print(
            f"PASS {label} (detect_races=True): max|rk4|={d_rk4:.2e} max|hlg|={d_hlg:.2e}",
            flush=True,
        )


def test_forward_model_skip_encoded_output_wiring() -> None:
    """`forward_model(..., skip_encoded_output=True)` routes through fused ValueHead with parity."""
    cfg = V72ModelConfig(
        preset="5m_clean",
        width=256,
        depth=4,
        heads=4,
        ff_dim=512,
        enable_attn_res=False,
        enable_graph_bias=True,
        is_priv_qcritic=True,
    )
    params = init_model_params(cfg, seed=14931)
    rng = np.random.default_rng(14931)
    b_sz = 12
    max_ev = default_max_events_for_wire(6)
    tok = jnp.asarray(rng.normal(0.0, 0.3, size=(b_sz, 39, PUBLIC_WIRE_WIDTH)), dtype=jnp.bfloat16)
    priv = jnp.asarray(rng.normal(0.0, 0.3, size=(b_sz, 39, PRIV_EXTRA_COLS)), dtype=jnp.bfloat16)
    ev = jnp.asarray(rng.integers(0, 120, size=(b_sz, max_ev), dtype=np.uint32))
    el = jnp.asarray(rng.integers(0, 8, size=(b_sz,), dtype=np.int32))
    _, rollout_ops = make_kernel_ops(backend="tier2", interpret=True)

    prev = os.environ.get("HYDRA3_FUSE_ROLLOUT_VH")
    try:
        os.environ["HYDRA3_FUSE_ROLLOUT_VH"] = "1"
        out_fused = forward_model(
            params,
            cfg,
            tok,
            tokens_priv_extra_bf16=priv,
            events_u32=ev,
            event_lens=el,
            skip_value_head=False,
            skip_belief_heads=True,
            skip_encoded_output=True,
            kernel_ops=rollout_ops,
        )
        assert out_fused.encoded.size == 0
        out_unfused = forward_model(
            params,
            cfg,
            tok,
            tokens_priv_extra_bf16=priv,
            events_u32=ev,
            event_lens=el,
            skip_value_head=False,
            skip_belief_heads=True,
            skip_encoded_output=False,
            kernel_ops=rollout_ops,
        )
        assert out_unfused.encoded.size > 0
        assert out_fused.rank4_logits is not None and out_unfused.rank4_logits is not None
        assert out_fused.hlgauss_logits is not None and out_unfused.hlgauss_logits is not None
        d_rk4 = float(jnp.max(jnp.abs(out_fused.rank4_logits - out_unfused.rank4_logits)))
        d_hlg = float(jnp.max(jnp.abs(out_fused.hlgauss_logits - out_unfused.hlgauss_logits)))
        assert d_rk4 < 2.0e-2 and d_hlg < 2.0e-2, f"wiring: rk4={d_rk4:.3e} hlg={d_hlg:.3e}"

        # Env kill-switch restores enc_sb path cleanly.
        os.environ["HYDRA3_FUSE_ROLLOUT_VH"] = "0"
        out_off = forward_model(
            params,
            cfg,
            tok,
            tokens_priv_extra_bf16=priv,
            events_u32=ev,
            event_lens=el,
            skip_value_head=False,
            skip_belief_heads=True,
            skip_encoded_output=True,
            kernel_ops=rollout_ops,
        )
        assert out_off.encoded.size > 0
        assert out_off.rank4_logits is not None
        np.testing.assert_array_equal(
            np.asarray(out_off.rank4_logits), np.asarray(out_unfused.rank4_logits)
        )
    finally:
        if prev is None:
            os.environ.pop("HYDRA3_FUSE_ROLLOUT_VH", None)
        else:
            os.environ["HYDRA3_FUSE_ROLLOUT_VH"] = prev


def test_tpu_v6e_mlir_export_5m_clean_production() -> None:
    """Offline TPU v6e Mosaic MLIR export passes at production `B=512` & `B=2048` (`depth=6`)."""
    et = build_edge_type_39x39()
    op_tpu = make_rollout_mini_noar_op(et, interpret=False)
    cfg = V72ModelConfig(
        preset="5m_clean",
        width=256,
        depth=6,
        heads=4,
        ff_dim=512,
        enable_attn_res=False,
        enable_graph_bias=True,
        is_priv_qcritic=True,
    )
    params = init_model_params(cfg, seed=14932)
    sw = op_tpu.pack_weights(params, cfg)
    vh_w = op_tpu.pack_value_head_weights(params, cfg)
    for b_sz, n_sb in ((512, 176), (2048, 688)):
        exp_res = export.export(
            jax.jit(
                lambda s, v, r, nb=b_sz: op_tpu.run_prestacked_sb_with_value_head(s, v, cfg, r, nb)
            ),
            platforms=("tpu",),
        )(
            jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), sw),
            jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), vh_w),
            jax.ShapeDtypeStruct((n_sb, 128, 256), jnp.bfloat16),
        )
        mlir = exp_res.mlir_module()
        assert "hydra_rollout_noar_d6_1x6_vh" in mlir
        assert "memref<" not in mlir or "xi1" not in mlir
        print(f"PASS TPU v6e MLIR export B={b_sz} (n_sb={n_sb}): chars={len(mlir)}", flush=True)


def main() -> int:
    for fn in (
        test_tpu_v6e_mlir_export_5m_clean_production,
        test_rollout_vh_pallas_parity_and_races,
        test_forward_model_skip_encoded_output_wiring,
    ):
        fn()
        print(f"PASS {fn.__name__}", flush=True)
    print("ALL 3 WAVE-149C TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
