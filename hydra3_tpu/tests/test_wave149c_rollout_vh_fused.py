"""Wave-149C / Win-3B CPU parity, race-detection, and offline TPU v6e MLIR tests."""

from __future__ import annotations

import base64
import ctypes
import gc
import json
import os
import re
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
    HL_GAUSS_BINS,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    TOK_EXT_COLS_V73,
    V72ModelConfig,
    build_edge_type_39x39,
    build_edge_type_39x39_directed,
    default_max_events_for_wire,
)
from hydra3_tpu.kernels.arch.v6e.rollout.mini_op import _supports_1xd_rollout_shape
from hydra3_tpu.kernels.dispatch import make_kernel_ops
from hydra3_tpu.kernels.rollout_mini_noar import (
    _simbav2_mlp_from_pma_xla,
    _stage_rollout_noar_pallas,
    estimate_mini_rollout_vmem_mib,
    make_rollout_mini_noar_op,
    pack_mini_rollout_weights,
    pack_mini_value_head_weights,
)
from hydra3_tpu.model import forward_model, value_head_forward_sb
from hydra3_tpu.safetensors_io import expected_param_specs, init_model_params
from jax import export
from jax._src import mesh as jax_mesh


def _decode_tpu_custom_calls(mlir_text: str) -> dict[str, str]:
    """Deserialize every `@tpu_custom_call` Mosaic MLIR body from exported StableHLO text."""
    from jax._src.interpreters import mlir as jax_mlir
    from jax._src.lib.mlir import ir, passmanager
    from jax.experimental.mosaic.dialects import tpu as tpu_dialect

    out: dict[str, str] = {}
    ctx = jax_mlir.make_ir_context()
    tpu_dialect.register_dialect(ctx)
    ctx.allow_unregistered_dialects = True
    with ctx:
        top = ir.Module.parse(mlir_text)
        for func_op in top.body.operations:
            for region in func_op.regions:
                for block in region.blocks:
                    for op in block.operations:
                        if op.operation.name != "stablehlo.custom_call":
                            continue
                        if ir.StringAttr(op.attributes["call_target_name"]).value != (
                            "tpu_custom_call"
                        ):
                            continue
                        bc = bytes(ir.StringAttr(op.attributes["backend_config"]).value_bytes)
                        cfg_d = json.loads(bc.decode("utf-8"))
                        if "kernel_name" in op.attributes:
                            kname = ir.StringAttr(op.attributes["kernel_name"]).value
                        else:
                            kname = cfg_d.get("kernel_name") or "<unnamed>"
                        raw = base64.b64decode(cfg_d["custom_call_config"]["body"])
                        mod = ir.Module.parse(raw)
                        pm = passmanager.PassManager.parse(
                            "builtin.module(mosaic-serde{serialize=false}, canonicalize)", ctx
                        )
                        pm.run(mod.operation)
                        out[kname] = mod.operation.get_asm()
    return out


def _release_compile_mem() -> None:
    """Release in-process JAX executable refs & glibc arenas (on-disk XLA cache stays)."""
    jax.clear_caches()
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def _perturb_vh_biases(params: dict[str, jax.Array], rng: np.random.Generator, width: int) -> None:
    """Perturb zero-init ValueHead biases so bias parity is non-trivially verified."""
    params["critic.b_in"] = jnp.asarray(rng.normal(0.0, 0.2, size=(width,)), dtype=jnp.float32)
    params["critic.b_rank4"] = jnp.asarray(rng.normal(0.0, 0.2, size=(16,)), dtype=jnp.float32)
    params["critic.b_hlgauss"] = jnp.asarray(
        rng.normal(0.0, 0.2, size=(HL_GAUSS_BINS,)), dtype=jnp.float32
    )


def test_pack_vh_weights_validates_hlgauss_bins() -> None:
    """`pack_mini_value_head_weights` rejects non-21 HL-Gauss bin counts."""
    cfg = V72ModelConfig.from_preset("5m_clean", is_priv_qcritic=True)
    params = init_model_params(cfg, seed=14929)
    vh_ok = pack_mini_value_head_weights(params, cfg)
    assert vh_ok.w_head_128.shape == (128, cfg.width)
    for bad_bins in (20, 32):
        bad_params = dict(params)
        bad_params["critic.w_hlgauss"] = jnp.zeros((bad_bins, cfg.width), dtype=jnp.float32)
        bad_params["critic.b_hlgauss"] = jnp.zeros((bad_bins,), dtype=jnp.float32)
        try:
            pack_mini_value_head_weights(bad_params, cfg)
        except AssertionError:
            pass
        else:
            raise AssertionError(f"Expected AssertionError for bad hlgauss bins={bad_bins}")


def test_rollout_vh_pallas_parity_and_races() -> None:
    """Fused PMA-4 epilogue + XLA SimBaV2 matches reference under `detect_races=True`."""
    et = build_edge_type_39x39()
    # Use depth=2, stage_depth=2 (exact same prologue + ping-pong + n_pairs==3 5-window split-GEMM
    # + PMA-4 epilogue) so real Pallas `interpret=True, detect_races=True` runs fast across all tiers.
    cases = (
        ("Dual1024_5m", "5m_clean", 256, 4, 512, 6, 8, True, 16, 47),
        ("Dual1024_5m_2tile", "5m_clean", 256, 4, 512, 6, 8, True, 32, 95),
        ("Dual512_5m", "5m_clean", 256, 4, 512, 6, 4, True, 8, 22),
        ("Single_5m", "5m_clean", 256, 4, 512, 6, 2, False, 2, 5),
        ("Dual1024_fast12m", "fast12m", 384, 6, 1024, 6, 8, True, 16, 47),
        ("Dual512_fast12m", "fast12m", 384, 6, 1024, 6, 4, True, 8, 23),
    )
    for label, preset, width, heads, ff_dim, depth, sb_c, dual, n_sb, orig_b in cases:
        cfg = V72ModelConfig(
            preset=preset,
            width=width,
            depth=depth,
            heads=heads,
            ff_dim=ff_dim,
            enable_attn_res=False,
            enable_graph_bias=True,
            is_priv_qcritic=True,
        )
        params = init_model_params(cfg, seed=14930)
        rng = np.random.default_rng(14930)
        _perturb_vh_biases(params, rng, width)
        r0_sb = jnp.asarray(rng.normal(0.0, 0.5, size=(n_sb, 128, width)), dtype=jnp.bfloat16)
        sw_full = pack_mini_rollout_weights(params, cfg, edge_type_39=et)
        sw = jax.tree.map(
            lambda x, d=depth: x[:2] if (x.ndim >= 3 and x.shape[0] == d) else x, sw_full
        )
        vh_w = pack_mini_value_head_weights(params, cfg)
        assert vh_w.b_in_8.dtype == jnp.float32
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
        pma_tiled = _stage_rollout_noar_pallas(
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
        n_coh = 2 if dual else 1
        assert pma_tiled.dtype == jnp.bfloat16
        assert pma_tiled.shape == (n_tiles, n_coh * (sb_c // 2) * 32, width)
        rk4_got, hlg_got = _simbav2_mlp_from_pma_xla(
            pma_tiled, vh_w, n_sb_pad=n_sb, orig_B=orig_b, W=width, eps=cfg.rms_eps
        )
        d_rk4 = float(jnp.max(jnp.abs(rk4_got - rk4_ref)))
        d_hlg = float(jnp.max(jnp.abs(hlg_got - hlg_ref)))
        assert d_rk4 < 1.0e-3 and d_hlg < 1.0e-3, f"{label}: rk4={d_rk4:.3e} hlg={d_hlg:.3e}"
        print(
            f"PASS {label} (detect_races=True): max|rk4|={d_rk4:.2e} max|hlg|={d_hlg:.2e}",
            flush=True,
        )
        _release_compile_mem()


def test_forward_model_skip_encoded_output_wiring() -> None:
    """`forward_model(..., skip_encoded_output=True)` routes through fused PMA-4+SimBaV2."""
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
        assert d_rk4 < 1.0e-3 and d_hlg < 1.0e-3, f"wiring: rk4={d_rk4:.3e} hlg={d_hlg:.3e}"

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


def test_rollout_vh_op_multitile_pad_and_2l_e2e() -> None:
    """`op.run_prestacked_sb_with_value_head` E2E parity across `n_tiles>=2`, `pad_sb>0`, & `2L`."""
    assert _supports_1xd_rollout_shape(4, 256, 512)
    assert _supports_1xd_rollout_shape(6, 384, 1024)
    assert not _supports_1xd_rollout_shape(4, 512, 1024)
    et_undir = build_edge_type_39x39()
    et_dir = build_edge_type_39x39_directed()
    op_undir = make_rollout_mini_noar_op(et_undir, interpret=True)
    op_dir = make_rollout_mini_noar_op(et_dir, interpret=True)

    cases = (
        (
            "5m_d4_pad4_2tile",
            V72ModelConfig(
                preset="5m_clean",
                width=256,
                depth=4,
                heads=4,
                ff_dim=512,
                enable_attn_res=False,
                enable_graph_bias=True,
                is_priv_qcritic=True,
            ),
            op_undir,
            12,
            34,
        ),
        (
            "fast12m_d6_pad6_2tile",
            V72ModelConfig.from_preset(
                "fast12m",
                is_priv_qcritic=True,
                wire_version=7,
                directed_graph_bias=True,
                enable_s3_equiv=False,
                enable_cand_direct=True,
            ),
            op_dir,
            10,
            29,
        ),
        (
            "w512_d4_2l_pad6_2tile",
            V72ModelConfig(
                preset="21m",
                width=512,
                depth=4,
                heads=8,
                ff_dim=1024,
                enable_attn_res=False,
                enable_graph_bias=True,
                is_priv_qcritic=True,
            ),
            op_undir,
            10,
            28,
        ),
    )
    for label, cfg, op, n_sb, orig_b in cases:
        pad_sb = (8 - (n_sb % 8)) % 8
        n_tiles = (n_sb + pad_sb) // 8
        assert pad_sb > 0 and n_tiles >= 2, f"{label}: expected pad_sb>0 and n_tiles>=2"
        params = init_model_params(cfg, seed=14933)
        rng = np.random.default_rng(14933)
        _perturb_vh_biases(params, rng, cfg.width)
        r0_sb = jnp.asarray(rng.normal(0.0, 0.5, size=(n_sb, 128, cfg.width)), dtype=jnp.bfloat16)
        sw = op.pack_weights(params, cfg)
        vh_w = op.pack_value_head_weights(params, cfg)
        enc_ref = op.run_prestacked_sb(sw, cfg, r0_sb)
        assert enc_ref.shape == (n_sb, 128, cfg.width)
        rk4_ref, hlg_ref = value_head_forward_sb(params, cfg, enc_ref, orig_b, use_pallas=False)
        rk4_got, hlg_got = op.run_prestacked_sb_with_value_head(sw, vh_w, cfg, r0_sb, orig_b)
        assert rk4_got.shape == (orig_b, 4, 4) and hlg_got.shape == (orig_b, HL_GAUSS_BINS)
        d_rk4 = float(jnp.max(jnp.abs(rk4_got - rk4_ref)))
        d_hlg = float(jnp.max(jnp.abs(hlg_got - hlg_ref)))
        assert d_rk4 < 1.0e-3 and d_hlg < 1.0e-3, f"{label}: rk4={d_rk4:.3e} hlg={d_hlg:.3e}"
        print(
            f"PASS {label} (pad_sb={pad_sb}, n_tiles={n_tiles}): "
            f"max|rk4|={d_rk4:.2e} max|hlg|={d_hlg:.2e}",
            flush=True,
        )
        _release_compile_mem()


def test_fast12m_forward_model_skip_encoded_output_wiring() -> None:
    """`fast12m` v7.3 (`B=48`, Dual-512, `n_tiles=2`) `forward_model` wiring: fused=1 vs 0."""
    cfg = V72ModelConfig.from_preset(
        "fast12m",
        is_priv_qcritic=True,
        wire_version=7,
        directed_graph_bias=True,
        enable_s3_equiv=False,
        enable_cand_direct=True,
    )
    assert (cfg.width, cfg.depth, cfg.heads, cfg.ff_dim) == (384, 6, 6, 1024)
    assert cfg.wire_version == 7 and cfg.directed_graph_bias
    assert (not cfg.enable_s3_equiv) and cfg.enable_cand_direct
    params = init_model_params(cfg, seed=14934)
    rng = np.random.default_rng(14934)
    _perturb_vh_biases(params, rng, cfg.width)
    b_sz = 48
    max_ev = default_max_events_for_wire(7)
    tok = jnp.asarray(rng.normal(0.0, 0.3, size=(b_sz, 39, PUBLIC_WIRE_WIDTH)), dtype=jnp.bfloat16)
    priv = jnp.asarray(rng.normal(0.0, 0.3, size=(b_sz, 39, PRIV_EXTRA_COLS)), dtype=jnp.bfloat16)
    ext = jnp.asarray(rng.normal(0.0, 0.3, size=(b_sz, 39, TOK_EXT_COLS_V73)), dtype=jnp.bfloat16)
    ev = jnp.asarray(rng.integers(0, 120, size=(b_sz, max_ev), dtype=np.uint32))
    el = jnp.asarray(rng.integers(0, 8, size=(b_sz,), dtype=np.int32))
    _, rollout_ops = make_kernel_ops(backend="tier2", interpret=True, directed_graph_bias=True)

    prev = os.environ.get("HYDRA3_FUSE_ROLLOUT_VH")
    prev_d1024 = os.environ.get("HYDRA3_FWD_DUAL1024")
    try:
        # Force Dual-512 (n_tiles=2 at B=48 -> n_sb=16) to match fast12m_d6_pad6_2tile's XLA cache.
        os.environ["HYDRA3_FWD_DUAL1024"] = "0"
        os.environ["HYDRA3_FUSE_ROLLOUT_VH"] = "1"
        out_fused = forward_model(
            params,
            cfg,
            tok,
            tokens_priv_extra_bf16=priv,
            tokens_ext_bf16=ext,
            events_u32=ev,
            event_lens=el,
            skip_value_head=False,
            skip_belief_heads=True,
            skip_encoded_output=True,
            kernel_ops=rollout_ops,
        )
        assert out_fused.encoded.size == 0
        os.environ["HYDRA3_FUSE_ROLLOUT_VH"] = "0"
        out_off = forward_model(
            params,
            cfg,
            tok,
            tokens_priv_extra_bf16=priv,
            tokens_ext_bf16=ext,
            events_u32=ev,
            event_lens=el,
            skip_value_head=False,
            skip_belief_heads=True,
            skip_encoded_output=True,
            kernel_ops=rollout_ops,
        )
        assert out_off.encoded.size > 0
        assert out_fused.rank4_logits is not None and out_off.rank4_logits is not None
        assert out_fused.hlgauss_logits is not None and out_off.hlgauss_logits is not None
        assert out_fused.rank4_logits.shape == (b_sz, 4, 4)
        assert out_fused.hlgauss_logits.shape == (b_sz, HL_GAUSS_BINS)
        d_rk4 = float(jnp.max(jnp.abs(out_fused.rank4_logits - out_off.rank4_logits)))
        d_hlg = float(jnp.max(jnp.abs(out_fused.hlgauss_logits - out_off.hlgauss_logits)))
        assert d_rk4 < 1.0e-3 and d_hlg < 1.0e-3, f"fast12m wiring: rk4={d_rk4:.3e} hlg={d_hlg:.3e}"
        print(
            f"PASS fast12m_v73_wiring (B={b_sz}, Dual-512, n_tiles=2): "
            f"max|rk4|={d_rk4:.2e} max|hlg|={d_hlg:.2e}",
            flush=True,
        )
    finally:
        if prev is None:
            os.environ.pop("HYDRA3_FUSE_ROLLOUT_VH", None)
        else:
            os.environ["HYDRA3_FUSE_ROLLOUT_VH"] = prev
        if prev_d1024 is None:
            os.environ.pop("HYDRA3_FWD_DUAL1024", None)
        else:
            os.environ["HYDRA3_FWD_DUAL1024"] = prev_d1024


def test_tpu_v6e_mlir_export_5m_clean_and_fast12m() -> None:
    """Offline TPU v6 lite MLIR + VMEM audit for `5m_clean` & `fast12m` (`B=512` & `B=2048`)."""
    v_5m_1024 = estimate_mini_rollout_vmem_mib(
        W=256, F=512, H=4, stage_depth=6, is_last=True, is_s0=True, sb_c=8, dual=True, with_vh=True
    )
    v_12m_1024 = estimate_mini_rollout_vmem_mib(
        W=384, F=1024, H=6, stage_depth=6, is_last=True, is_s0=True, sb_c=8, dual=True, with_vh=True
    )
    v_12m_512 = estimate_mini_rollout_vmem_mib(
        W=384, F=1024, H=6, stage_depth=6, is_last=True, is_s0=True, sb_c=4, dual=True, with_vh=True
    )
    assert abs(v_5m_1024["total_mib"] - 28.703125) < 1e-6 and v_5m_1024["total_mib"] <= 35.0
    assert v_12m_1024["total_mib"] <= 70.0
    assert abs(v_12m_512["total_mib"] - 45.5546875) < 1e-6 and v_12m_512["total_mib"] <= 60.0

    et = build_edge_type_39x39()
    dev_tpu = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev_tpu
    )
    op_tpu = make_rollout_mini_noar_op(et, interpret=False)

    for preset, width in (("5m_clean", 256), ("fast12m", 384)):
        cfg = V72ModelConfig.from_preset(preset, is_priv_qcritic=True)
        specs = expected_param_specs(cfg)
        p_s = {k: jax.ShapeDtypeStruct(sh, jnp.float32) for k, sh in specs.items()}
        sw_s = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.eval_shape(lambda p, c=cfg: op_tpu.pack_weights(p, c), p_s),
        )
        vh_s = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.eval_shape(lambda p, c=cfg: op_tpu.pack_value_head_weights(p, c), p_s),
        )
        is_12m = preset == "fast12m"
        for b_sz, n_sb in ((512, 176), (2048, 688)):
            with jax.sharding.use_abstract_mesh(mesh):
                exp_res = export.export(
                    jax.jit(
                        lambda s, v, r, nb=b_sz, c=cfg: op_tpu.run_prestacked_sb_with_value_head(
                            s, v, c, r, nb
                        )
                    ),
                    platforms=("tpu",),
                )(sw_s, vh_s, jax.ShapeDtypeStruct((n_sb, 128, width), jnp.bfloat16))
            mlir = exp_res.mlir_module()
            assert "hydra_rollout_noar_d6_1x6_vh" in mlir
            assert f"{b_sz}x{4 * width}xbf16" in mlir
            if is_12m:
                assert f"{n_sb // 8}x128x{width}xbf16" in mlir
            else:
                assert f"{n_sb // 16}x256x{width}xbf16" in mlir

            kernels = _decode_tpu_custom_calls(mlir)
            assert "hydra_rollout_noar_d6_1x6_vh" in kernels
            asm = kernels["hydra_rollout_noar_d6_1x6_vh"]
            exp_for = 1 if is_12m else 0
            assert asm.count("scf.for") == exp_for, f"{preset} B={b_sz}: unexpected scf.for"
            assert asm.count("late_unroll") == 0, f"{preset} B={b_sz}: unexpected late_unroll"
            assert "memref.alloca" not in asm and "spill" not in asm.lower()
            assert not re.search(r"memref<[^>]*xi1>", asm), f"{preset} B={b_sz}: xi1 memref"
            pma_exp2 = re.findall(r"math\.exp2 .*?: vector<32x128xf32>", asm)
            exp_pma = 8 if is_12m else 16
            assert len(pma_exp2) == exp_pma, (
                f"{preset} B={b_sz}: expected {exp_pma} PMA exp2, got {len(pma_exp2)}"
            )
            mm_32 = re.findall(r"tpu\.matmul .*?: vector<32x[^>]+>", asm)
            exp_mm32 = 6 if is_12m else 16
            assert len(mm_32) == exp_mm32, (
                f"{preset} B={b_sz}: expected {exp_mm32} PMA-only 32-row matmuls, got {len(mm_32)}"
            )
            assert f"vector<32x256xbf16>, vector<{width}x256xbf16>" in asm
            if is_12m:
                # Permanent IMEM-safety gate: keep fast12m custom_call backend_config <= 850 KiB.
                bcfg_matches = re.findall(
                    r'stablehlo\.custom_call @tpu_custom_call[^}]*backend_config = "([^"]+)"', mlir
                )
                assert bcfg_matches and max(len(x) for x in bcfg_matches) <= 850 * 1024
            assert "-> vector<32x128xf32>" not in asm
            vmem_mib = v_5m_1024["total_mib"] if width == 256 else v_12m_512["total_mib"]
            print(
                f"PASS TPU v6 lite MLIR {preset} B={b_sz} (n_sb={n_sb}): "
                f"vmem={vmem_mib:.2f} MiB, scf.for={exp_for}, spills=0, asm={len(asm)}B",
                flush=True,
            )


def main() -> int:
    tests = (
        test_pack_vh_weights_validates_hlgauss_bins,
        test_rollout_vh_op_multitile_pad_and_2l_e2e,
        test_fast12m_forward_model_skip_encoded_output_wiring,
        test_forward_model_skip_encoded_output_wiring,
        test_rollout_vh_pallas_parity_and_races,
        test_tpu_v6e_mlir_export_5m_clean_and_fast12m,
    )
    for fn in tests:
        fn()
        _release_compile_mem()
        print(f"PASS {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} WAVE-149C / WIN-3B TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
