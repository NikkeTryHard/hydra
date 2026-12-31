"""Fast CPU & offline TPU v6e MLIR verification for Dual-512 `5m_clean` & `fast12m` backbones.

Verifies `hydra3_tpu/kernels/backbone_mini_noar.py` in `< 15s`:
1. Exact VMEM budgets (`<= 75 MiB` inside `92 MiB` scoped VMEM) for `5m_clean` and `fast12m`.
2. Env-var/kwarg dispatch, `fast12m` (`1x6L` Dual-512 FWD + `3x2L` Dual-512 BWD) stage-depth
   clamping, `4m`/`6m`/`W=512`/`n_sb < 8` fallback, and offline TPU `v6 lite` MLIR export.
3. Eager FWD + BWD parity vs Single-512 (`dual512_bwd=False`) and pure-JAX oracle (`5m_clean` and
   `fast12m` directed-24). Pass `--full` for padded `B=30` and all MLIR mode exports.
"""

from __future__ import annotations

import itertools
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("JAX_ENABLE_COMPILATION_CACHE", "0")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

import hydra3_tpu.kernels.backbone_mini_noar as bm  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from hydra3_tpu.config import (  # noqa: E402
    V72ModelConfig,
    build_edge_type_39x39,
    build_edge_type_39x39_directed,
)
from hydra3_tpu.kernels.arch.v6e.backbone.vert_common import (  # noqa: E402
    unstack_backbone_dweights_stage01,
)
from hydra3_tpu.safetensors_io import expected_param_specs, init_model_params  # noqa: E402
from jax import export, lax  # noqa: E402
from jax._src import mesh as jax_mesh  # noqa: E402


class _EagerRef:
    """Mutable array view mirroring Pallas VMEM/HBM Ref slicing & `.at[idx]` semantics."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._arr.shape)

    @property
    def dtype(self) -> Any:
        return self._arr.dtype

    @property
    def at(self) -> _EagerAt:
        return _EagerAt(self._arr)

    def __getitem__(self, key: Any) -> jax.Array:
        return jnp.asarray(self._arr[key])

    def __setitem__(self, key: Any, val: Any) -> None:
        self._arr[key] = np.asarray(val, dtype=self._arr.dtype)


class _EagerAt:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def __getitem__(self, key: Any) -> _EagerRef:
        return _EagerRef(self._arr[key])


class _EagerCopy:
    def __init__(self, src: _EagerRef, dst: _EagerRef) -> None:
        self._src = src
        self._dst = dst

    def start(self) -> None:
        self._dst._arr[...] = self._src._arr[...]

    def wait(self) -> None:
        return None


class _EagerSem:
    @property
    def at(self) -> _EagerSem:
        return self

    def __getitem__(self, key: Any) -> None:
        return None


def _slice_from_spec(bs: Any, grid_idx: tuple[int, ...]) -> tuple[int | slice, ...]:
    return tuple(
        int(ix) if b is None else slice(int(ix) * int(b), (int(ix) + 1) * int(b))
        for b, ix in zip(bs.block_shape, bs.index_map(*grid_idx))
    )


def _run_with_eager_pallas(fn: Any) -> Any:
    """Execute unmodified `backbone_mini_noar` Pallas kernels eagerly on CPU without XLA compile."""
    orig_pl, orig_pltpu = bm.pl, bm.pltpu
    cur_pid: list[tuple[int, ...]] = [()]

    class _PLShim:
        BlockSpec = orig_pl.BlockSpec

        @staticmethod
        def program_id(axis: int) -> int:
            return cur_pid[0][axis]

        @staticmethod
        def when(cond: Any):
            def _dec(body: Any) -> None:
                if bool(cond):
                    body()

            return _dec

        @staticmethod
        def pallas_call(
            kernel: Any,
            *,
            out_shape: Any,
            grid: tuple[int, ...],
            in_specs: list[Any],
            out_specs: Any,
            scratch_shapes: tuple[Any, ...] = (),
            **_: Any,
        ):
            out_is_tuple = isinstance(out_shape, tuple)
            out_shapes = out_shape if out_is_tuple else (out_shape,)
            out_specs_t = out_specs if isinstance(out_specs, tuple) else (out_specs,)

            def _call(*args: Any) -> Any:
                in_arrs = [np.array(a, copy=True) for a in args]
                out_arrs = [np.zeros(s.shape, dtype=s.dtype) for s in out_shapes]
                scratches: list[Any] = [
                    _EagerRef(np.zeros(sc.shape, dtype=sc.dtype))
                    if getattr(sc, "memory_space", None) == orig_pltpu.VMEM
                    else _EagerSem()
                    for sc in scratch_shapes
                ]
                for g_idx in itertools.product(*(range(g) for g in grid)):
                    cur_pid[0] = g_idx
                    k_args = [
                        _EagerRef(
                            arr
                            if bs.memory_space == orig_pltpu.HBM
                            else arr[_slice_from_spec(bs, g_idx)]
                        )
                        for arr, bs in (*zip(in_arrs, in_specs), *zip(out_arrs, out_specs_t))
                    ]
                    kernel(*k_args, *scratches)
                res = tuple(jnp.asarray(a) for a in out_arrs)
                return res if out_is_tuple else res[0]

            return _call

    class _PLTPUShim:
        VMEM = orig_pltpu.VMEM
        HBM = orig_pltpu.HBM
        SemaphoreType = orig_pltpu.SemaphoreType
        InterpretParams = orig_pltpu.InterpretParams

        @staticmethod
        def make_async_copy(src: _EagerRef, dst: _EagerRef, _sem: Any) -> _EagerCopy:
            return _EagerCopy(src, dst)

    bm.pl = _PLShim  # type: ignore[assignment]
    bm.pltpu = _PLTPUShim  # type: ignore[assignment]
    try:
        return fn()
    finally:
        bm.pl = orig_pl
        bm.pltpu = orig_pltpu


def _pure_jax_noar_backbone(
    params: dict[str, jax.Array], cfg: V72ModelConfig, x_b39w: jax.Array, et_39: np.ndarray
) -> jax.Array:
    """Reference pure-JAX plain pre-norm Transformer matching `backbone_mini_noar` math."""
    W, H, D, eps = cfg.width, cfg.heads, cfg.depth, cfg.rms_eps
    et = jnp.asarray(et_39, dtype=jnp.int32)

    def _rms(t: jax.Array, g: jax.Array) -> jax.Array:
        tf = t.astype(jnp.float32)
        r = lax.rsqrt(jnp.mean(tf * tf, axis=-1, keepdims=True) + eps)
        return (tf * r * g.astype(jnp.float32)).astype(jnp.bfloat16)

    h = x_b39w.astype(jnp.bfloat16)
    for l_idx in range(D):
        xn = _rms(h, params[f"layers.{l_idx}.gamma_pre_attn"])
        wq = params[f"layers.{l_idx}.w_qgkv"].astype(jnp.bfloat16).astype(jnp.float32)
        qgkv = jnp.einsum("bsw,ow->bso", xn.astype(jnp.float32), wq).astype(jnp.bfloat16)
        q, g, k, v = jnp.split(qgkv, 4, axis=-1)
        q = _rms(q.reshape(-1, 39, H, 64), params[f"layers.{l_idx}.gamma_q"].reshape(H, 64))
        k = _rms(k.reshape(-1, 39, H, 64), params[f"layers.{l_idx}.gamma_k"].reshape(H, 64))
        v = v.reshape(-1, 39, H, 64)
        scores = jnp.einsum("bqhd,bkhd->bhqk", q.astype(jnp.float32), k.astype(jnp.float32)) * 0.125
        bias = params[f"layers.{l_idx}.b_graph"][:, et]
        p = jax.nn.softmax(scores + bias[None, :, :, :], axis=-1).astype(jnp.bfloat16)
        o = jnp.einsum("bhqk,bkhd->bqhd", p.astype(jnp.float32), v.astype(jnp.float32)).reshape(
            -1, 39, W
        )
        ag = (o * jax.nn.sigmoid(g.astype(jnp.float32))).astype(jnp.bfloat16)
        wo = params[f"layers.{l_idx}.w_o"].astype(jnp.bfloat16).astype(jnp.float32)
        h = (h.astype(jnp.float32) + jnp.einsum("bsw,ow->bso", ag.astype(jnp.float32), wo)).astype(
            jnp.bfloat16
        )
        xf = _rms(h, params[f"layers.{l_idx}.gamma_pre_ffn"])
        wgu = params[f"layers.{l_idx}.w_gate_up"].astype(jnp.bfloat16).astype(jnp.float32)
        gu = jnp.einsum("bsw,ow->bso", xf.astype(jnp.float32), wgu).astype(jnp.bfloat16)
        ga, u = jnp.split(gu, 2, axis=-1)
        act = (jax.nn.silu(ga.astype(jnp.float32)) * u.astype(jnp.float32)).astype(jnp.bfloat16)
        wdn = params[f"layers.{l_idx}.w_down"].astype(jnp.bfloat16).astype(jnp.float32)
        h = (
            h.astype(jnp.float32) + jnp.einsum("bsf,wf->bsw", act.astype(jnp.float32), wdn)
        ).astype(jnp.bfloat16)
    return _rms(h, params["final_norm.gamma"])


def _diff_stats(a: jax.Array, b: jax.Array) -> tuple[float, float]:
    af = a.astype(jnp.float32).reshape(-1)
    bf = b.astype(jnp.float32).reshape(-1)
    mad = float(jnp.max(jnp.abs(af - bf)))
    denom = float(jnp.linalg.norm(af) * jnp.linalg.norm(bf))
    cos = float(jnp.dot(af, bf) / (denom + 1e-30))
    return mad, cos


def test_1_exact_vmem_budgets() -> None:
    """Assert exact byte-level VMEM budgets stay `<= 75 MiB` inside `92 MiB` scoped VMEM."""
    cases = [
        ("5m 1x6L FWD D1024", 256, 512, 4, 6, True, True, False, 8, 56.1875),
        ("5m 1x6L FWD D512", 256, 512, 4, 6, True, True, False, 4, 33.75),
        ("5m 2x3L FWD S1", 256, 512, 4, 3, True, False, False, 4, 20.9375),
        ("5m 2x3L BWD S1", 256, 512, 4, 3, True, False, True, 4, 43.375),
        ("5m 2x3L BWD S0", 256, 512, 4, 3, False, True, True, 4, 42.1875),
        ("5m 1x6L BWD", 256, 512, 4, 6, True, True, True, 4, 68.6875),
        ("5m 3x2L BWD S2", 256, 512, 4, 2, True, False, True, 4, 34.9375),
        ("fast12m 1x6L FWD D512", 384, 1024, 6, 6, True, True, False, 4, 66.71875),
        ("fast12m 3x2L BWD S2", 384, 1024, 6, 2, True, False, True, 4, 65.34375),
    ]
    for label, w, f, h, sd, is_last, is_s0, is_bwd, sb_c, expected_mib in cases:
        b = bm.estimate_mini_noar_vmem_mib(
            W=w, F=f, H=h, stage_depth=sd, is_last=is_last, is_s0=is_s0, is_bwd=is_bwd, sb_c=sb_c
        )
        assert abs(b["total_mib"] - expected_mib) < 1e-6, f"{label}: {b['total_mib']:.4f}"
        assert b["total_mib"] <= 75.0, f"{label}: {b['total_mib']:.2f} MiB exceeds 75 MiB margin"
        print(
            f"  [VMEM] {label:24s}: total={b['total_mib']:5.2f} MiB "
            f"(w={b['weights_mib']:5.2f}, dW={b['dw_acc_mib']:5.2f}, "
            f"scr={b['scratch_mib']:5.2f}, io2x={b['io_2x_mib']:5.2f})"
        )
    # Verify fast12m Dual-1024 Train FWD exceeds 92 MiB (guarded by W == 256) and 2-pair legacy math
    b_f12_d1024 = bm.estimate_mini_noar_vmem_mib(
        W=384, F=1024, H=6, stage_depth=6, is_last=True, is_s0=True, is_bwd=False, sb_c=8
    )
    assert b_f12_d1024["total_mib"] > 92.0
    b_leg = bm.estimate_mini_noar_vmem_mib(
        W=256, F=512, H=4, stage_depth=6, is_last=True, is_s0=True, is_bwd=False, one_pair_fwd=False
    )
    assert abs(b_leg["total_mib"] - 36.6875) < 1e-6
    print("[PASS] Test 1: Exact VMEM budgets (all <= 75 MiB safe margin inside 92 MiB)")


def test_2_dispatch_env_and_tpu_v6e_mlir(*, full: bool = False) -> None:
    """Verify env-var/kwarg controls, fallback guards, and offline TPU v6e MLIR lowering."""
    # Env-var & kwarg plan resolution
    saved_env = {
        k: os.environ.pop(k, None)
        for k in (
            "HYDRA3_MINI_NOAR_DUAL512_BWD",
            "HYDRA3_MINI_NOAR_FWD_STAGE_DEPTH",
            "HYDRA3_MINI_NOAR_BWD_STAGE_DEPTH",
        )
    }
    try:
        assert bm._resolve_dual512_bwd_plan(None, None, None) == (True, 6, 3)
        os.environ["HYDRA3_MINI_NOAR_DUAL512_BWD"] = "0"
        assert bm._resolve_dual512_bwd_plan(None, None, None) == (False, 2, 2)
        os.environ["HYDRA3_MINI_NOAR_DUAL512_BWD"] = "1"
        os.environ["HYDRA3_MINI_NOAR_BWD_STAGE_DEPTH"] = "6"
        assert bm._resolve_dual512_bwd_plan(None, None, None) == (True, 6, 6)
        os.environ["HYDRA3_MINI_NOAR_FWD_STAGE_DEPTH"] = "3"
        os.environ["HYDRA3_MINI_NOAR_BWD_STAGE_DEPTH"] = "3"
        assert bm._resolve_dual512_bwd_plan(None, None, None) == (True, 3, 3)
        assert bm._resolve_dual512_bwd_plan(False, None, None) == (False, 2, 2)
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # Supported vs fallback shape guard & effective stage-depth clamping
    assert bm._supports_dual512_bwd_shape(6, 256, 512, 4, True)
    assert bm._supports_dual512_bwd_shape(6, 384, 1024, 6, True)  # fast12m
    assert not bm._supports_dual512_bwd_shape(6, 512, 1024, 8, True)  # W=512
    assert not bm._supports_dual512_bwd_shape(6, 256, 512, 4, False)  # tiny B < 24
    assert not bm._supports_dual512_bwd_shape(4, 256, 512, 4, True)  # 4m / 4m_nogru
    assert not bm._supports_dual512_bwd_shape(6, 256, 768, 4, True)  # 6m
    assert bm._effective_dual512_stage_depths(256, 512, 4, 6, 3) == (6, 3)
    assert bm._effective_dual512_stage_depths(384, 1024, 6, 6, 3) == (6, 2)
    assert bm._effective_dual512_stage_depths(384, 1024, 6, 6, 6) == (6, 2)
    assert bm._effective_dual512_stage_depths(384, 1024, 6, 2, 2) == (2, 2)

    # Real offline TPU v6 lite MLIR lowering at production B=2048 (n_sb=688, 86 Dual-512 tiles)
    et = build_edge_type_39x39()
    dev_tpu = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev_tpu
    )

    def _export_mlir(preset: str, n_sb: int, **op_kw: Any) -> tuple[list[str], str]:
        cfg = V72ModelConfig.from_preset(preset)
        specs = expected_param_specs(cfg)
        p_s = {k: jax.ShapeDtypeStruct(sh, jnp.float32) for k, sh in specs.items()}
        sw_s = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.eval_shape(lambda p: bm.pack_mini_backbone_train_weights(p, et, cfg=cfg), p_s),
        )
        x_s = jax.ShapeDtypeStruct((n_sb, 128, cfg.width), jnp.bfloat16)
        op = bm.make_backbone_mini_noar_op(et, interpret=False, **op_kw)

        def _grad_fn(x: jax.Array, s: Any) -> Any:
            return jax.grad(
                lambda xx, ss: jnp.mean(op.prestacked_sb(ss, cfg, xx).astype(jnp.float32)),
                argnums=(0, 1),
            )(x, s)

        with jax.sharding.use_abstract_mesh(mesh):
            mlir = export.export(jax.jit(_grad_fn), platforms=("tpu",))(x_s, sw_s).mlir_module()
        assert "stablehlo.custom_call @tpu_custom_call" in mlir
        return sorted({tok for tok in mlir.split('"') if tok.startswith("hydra_bvt_noar_")}), mlir

    def _export_names(preset: str, n_sb: int, **op_kw: Any) -> list[str]:
        return _export_mlir(preset, n_sb, **op_kw)[0]

    t0 = time.perf_counter()
    # Always verify default 5m_clean & fast12m B=2048
    k_default = _export_names("5m_clean", 688)
    assert k_default == [
        "hydra_bvt_noar_d6_1x6_fwd",
        "hydra_bvt_noar_d6_2x3_s0_dual512_bwd",
        "hydra_bvt_noar_d6_2x3_s1_dual512_bwd",
    ], f"Unexpected default kernels: {k_default}"
    k_f12, m_f12 = _export_mlir("fast12m", 688)
    assert "86x1024x384xbf16" in m_f12 and "43x2048x384xbf16" not in m_f12
    assert k_f12 == [
        "hydra_bvt_noar_d6_1x6_fwd",
        "hydra_bvt_noar_d6_s0_dual512_bwd",
        "hydra_bvt_noar_d6_s1_dual512_bwd",
        "hydra_bvt_noar_d6_s2_dual512_bwd",
    ], f"Unexpected fast12m kernels: {k_f12}"

    if full:
        s3_6l = sorted(f"hydra_bvt_noar_d6_s{s}_{k}" for s in range(3) for k in ("bwd", "fwd"))
        assert _export_names("5m_clean", 1368, dual512_bwd=True, bwd_stage_depth=6) == [
            "hydra_bvt_noar_d6_1x6_dual512_bwd",
            "hydra_bvt_noar_d6_1x6_fwd",
        ]
        assert _export_names("fast12m", 688, dual512_bwd=True, bwd_stage_depth=6) == k_f12
        assert _export_names(
            "5m_clean", 688, dual512_bwd=True, fwd_stage_depth=3, bwd_stage_depth=3
        ) == sorted(
            f"hydra_bvt_noar_d6_2x3_s{s}_{k}" for s in range(2) for k in ("dual512_bwd", "fwd")
        )
        assert _export_names("5m_clean", 688, dual512_bwd=False) == s3_6l
        assert _export_names("4m", 688) == sorted(
            f"hydra_bvt_noar_d4_s{s}_{k}" for s in range(2) for k in ("bwd", "fwd")
        )
        assert _export_names("6m", 688) == s3_6l
        assert _export_names("5m_clean", 4) == s3_6l

    print(
        f"[PASS] Test 2: Dispatch/fallback guards & TPU v6 lite MLIR export "
        f"({time.perf_counter() - t0:.2f}s, default={k_default})"
    )


def _init_nontrivial(
    cfg: V72ModelConfig, seed: int, rng: np.random.Generator
) -> dict[str, jax.Array]:
    raw = dict(init_model_params(cfg, seed=seed, zero_init_v73=False))
    for k, v in list(raw.items()):
        if k.endswith(".b_graph"):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.25, size=v.shape), dtype=jnp.float32)
        elif k.endswith(".gamma") or ".gamma_" in k:
            raw[k] = jnp.asarray(1.0 + rng.normal(0.0, 0.08, size=v.shape), dtype=jnp.float32)
    return raw


def test_3_exact_fwd_bwd_parity(*, full: bool = False) -> None:
    """Verify exact FWD/dX/dW parity of Dual-512 kernels vs Single-512 & Pure-JAX XLA."""
    cfg = V72ModelConfig.from_preset("5m_clean")
    et = build_edge_type_39x39()
    rng = np.random.default_rng(123)
    raw = _init_nontrivial(cfg, 42, rng)
    sw = bm.pack_mini_backbone_train_weights(raw, et, cfg=cfg)

    batch_sizes = (24, 30) if full else (24,)
    all_modes = (
        ("1x6+2x3 (default)", {"dual512_bwd": True, "fwd_stage_depth": 6, "bwd_stage_depth": 3}),
        ("1x6+1x6 (opt-in)", {"dual512_bwd": True, "fwd_stage_depth": 6, "bwd_stage_depth": 6}),
        ("2x3+2x3 (opt-in)", {"dual512_bwd": True, "fwd_stage_depth": 3, "bwd_stage_depth": 3}),
        ("3x2+3x2 (bit-exact)", {"dual512_bwd": True, "fwd_stage_depth": 2, "bwd_stage_depth": 2}),
    )
    modes = all_modes if full else (all_modes[0], all_modes[3])

    t0 = time.perf_counter()
    for B in batch_sizes:
        x_b39w = jnp.asarray(rng.normal(0.0, 0.5, size=(B, 39, 256)), dtype=jnp.bfloat16)
        w_out = jnp.asarray(rng.normal(0.0, 1.0, size=(B, 39, 256)), dtype=jnp.float32)

        def _run_mode(
            _x: jax.Array = x_b39w,
            _w: jax.Array = w_out,
            **op_kw: Any,
        ) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
            op = bm.make_backbone_mini_noar_op(et, interpret=False, **op_kw)

            def _do() -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
                def _loss(xx: jax.Array, ss: Any) -> tuple[jax.Array, jax.Array]:
                    y = op.prestacked(ss, cfg, xx)
                    return jnp.mean(y.astype(jnp.float32) * _w), y

                (_, y), (dx, dsw) = jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(_x, sw)
                return y, dx, bm.unpack_mini_backbone_train_grads(dsw, et)

            return _run_with_eager_pallas(_do)

        y_ref, dx_ref, dw_ref = _run_mode(dual512_bwd=False)

        # Pure-JAX XLA oracle (checked once on B=24)
        y_xla: jax.Array | None = None
        dx_xla: jax.Array | None = None
        dw_xla: dict[str, jax.Array] | None = None
        if B == 24:

            def _xla_loss(
                xx: jax.Array, p: dict[str, jax.Array], _w: jax.Array = w_out
            ) -> tuple[jax.Array, jax.Array]:
                y = _pure_jax_noar_backbone(p, cfg, xx, et)
                return jnp.mean(y.astype(jnp.float32) * _w), y

            (_, y_xla), (dx_xla, dw_xla) = jax.value_and_grad(
                _xla_loss, argnums=(0, 1), has_aux=True
            )(x_b39w, raw)

        for label, op_kw in modes:
            y_got, dx_got, dw_got = _run_mode(**op_kw)
            assert bool(jnp.all(jnp.isfinite(y_got))) and bool(jnp.all(jnp.isfinite(dx_got)))
            f_mad, f_cos = _diff_stats(y_ref, y_got)
            x_mad, x_cos = _diff_stats(dx_ref, dx_got)
            is_3x2 = op_kw.get("bwd_stage_depth") == 2 and op_kw.get("fwd_stage_depth") == 2
            if is_3x2:
                assert f_mad == 0.0, f"B={B} {label} FWD not bit-exact vs Single-512: {f_mad}"
            else:
                # 1x6L/2x3L use Wave-148C 2-half online softmax (~1e-7 FP32 diff -> occasional 1 BF16 ULP; 0.0625 at |y|~8)
                assert f_cos >= 0.99999 and f_mad <= 0.07, (
                    f"B={B} {label} FWD mismatch vs Single-512: cos={f_cos:.8f}, mad={f_mad:.3e}"
                )

            ref_flat: list[jax.Array] = []
            got_flat: list[jax.Array] = []
            worst_w_mad = 0.0
            worst_w_cos = 1.0
            worst_k = ""
            for k in sorted(dw_ref):
                assert bool(jnp.all(jnp.isfinite(dw_got[k]))), f"B={B} {label} {k} non-finite"
                m, c = _diff_stats(dw_ref[k], dw_got[k])
                if m > worst_w_mad:
                    worst_w_mad, worst_k = m, k
                worst_w_cos = min(worst_w_cos, c)
                ref_flat.append(dw_ref[k].astype(jnp.float32).reshape(-1))
                got_flat.append(dw_got[k].astype(jnp.float32).reshape(-1))
            _, agg_w_cos = _diff_stats(jnp.concatenate(ref_flat), jnp.concatenate(got_flat))

            if is_3x2:
                assert x_mad == 0.0 and worst_w_mad == 0.0, (
                    f"B={B} {label} expected bit-exact 0.0 vs Single-512, "
                    f"got dX={x_mad:.3e}, dW={worst_w_mad:.3e} ({worst_k})"
                )
            else:
                assert x_cos > 0.99998 and x_mad < 2e-5, (
                    f"B={B} {label} dX mismatch vs Single-512: cos={x_cos:.8f}, mad={x_mad:.3e}"
                )
                assert agg_w_cos > 0.99999 and worst_w_cos > 0.99995 and worst_w_mad < 3e-5, (
                    f"B={B} {label} dW mismatch vs Single-512: agg_cos={agg_w_cos:.8f}, "
                    f"min_cos={worst_w_cos:.8f}, mad={worst_w_mad:.3e} ({worst_k})"
                )

            xla_msg = ""
            if y_xla is not None and dx_xla is not None and dw_xla is not None:
                _, fx_c = _diff_stats(y_xla, y_got)
                _, xx_c = _diff_stats(dx_xla, dx_got)
                wx_min_c = min(_diff_stats(dw_xla[k], dw_got[k])[1] for k in dw_got)
                assert fx_c > 0.9999 and xx_c > 0.9998 and wx_min_c > 0.9995
                xla_msg = f" | vs XLA: fwd={fx_c:.6f} dX={xx_c:.6f} dW_min={wx_min_c:.6f}"

            print(
                f"  [PARITY] B={B} {label:20s}: fwd_mad={f_mad:.1e} (cos={f_cos:.7f}) "
                f"dX_mad={x_mad:.2e} (cos={x_cos:.7f}) "
                f"dW_mad={worst_w_mad:.2e} (agg_cos={agg_w_cos:.7f}, min_cos={worst_w_cos:.7f})"
                f"{xla_msg}"
            )
    print(f"[PASS] Test 3: Exact FWD + BWD parity ({time.perf_counter() - t0:.2f}s)")


def test_4_fast12m_directed24_eager_parity() -> None:
    """Verify fast12m (`W=384, F=1024, H=6`, directed-24) 1x6L FWD + 3x2L Dual-512 BWD parity."""
    cfg = V72ModelConfig.from_preset("fast12m", directed_graph_bias=True)
    et_dir = build_edge_type_39x39_directed()
    rng = np.random.default_rng(384)
    raw = _init_nontrivial(cfg, 144, rng)
    sw = bm.pack_mini_backbone_train_weights(raw, et_dir, cfg=cfg)
    x_b39w = jnp.asarray(rng.normal(0.0, 0.5, size=(24, 39, 384)), dtype=jnp.bfloat16)
    w_out = jnp.asarray(rng.normal(0.0, 1.0, size=(24, 39, 384)), dtype=jnp.float32)

    def _run(**op_kw: Any) -> tuple[jax.Array, jax.Array, Any]:
        op = bm.make_backbone_mini_noar_op(et_dir, interpret=False, **op_kw)

        def _do() -> tuple[jax.Array, jax.Array, Any]:
            def _loss(xx: jax.Array, ss: Any) -> tuple[jax.Array, jax.Array]:
                y = op.prestacked(ss, cfg, xx)
                return jnp.mean(y.astype(jnp.float32) * w_out), y

            (_, y), (dx, dsw) = jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(x_b39w, sw)
            return y, dx, dsw

        return _run_with_eager_pallas(_do)

    y_ref, dx_ref, dsw_ref = _run(dual512_bwd=False)
    y_got, dx_got, dsw_got = _run(dual512_bwd=True)
    dw_ref = bm.unpack_mini_backbone_train_grads(dsw_ref, et_dir)
    dw_got = bm.unpack_mini_backbone_train_grads(dsw_got, et_dir)
    dw_vert = unstack_backbone_dweights_stage01(dsw_got, cfg=cfg)
    assert dw_vert["layers.0.b_graph"].shape == (6, 24)
    assert max(_diff_stats(dw_got[k], dw_vert[k])[0] for k in dw_got) == 0.0

    f_mad, f_cos = _diff_stats(y_ref, y_got)
    x_mad, x_cos = _diff_stats(dx_ref, dx_got)
    w_min_cos = min(_diff_stats(dw_ref[k], dw_got[k])[1] for k in dw_ref)
    assert f_cos >= 0.99999 and f_mad <= 0.07, f"fast12m FWD mismatch: cos={f_cos}, mad={f_mad}"
    assert x_cos > 0.99998 and x_mad < 2e-5, f"fast12m dX mismatch: cos={x_cos}, mad={x_mad}"
    assert w_min_cos > 0.99995, f"fast12m dW min_cos={w_min_cos}"

    def _xla_loss(xx: jax.Array, p: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
        y = _pure_jax_noar_backbone(p, cfg, xx, et_dir)
        return jnp.mean(y.astype(jnp.float32) * w_out), y

    (_, y_xla), (dx_xla, dw_xla) = jax.value_and_grad(_xla_loss, argnums=(0, 1), has_aux=True)(
        x_b39w, raw
    )
    _, fx_cos = _diff_stats(y_xla, y_got)
    _, xx_cos = _diff_stats(dx_xla, dx_got)
    bg_keys = [k for k in dw_got if k.endswith(".b_graph")]
    assert len(bg_keys) == cfg.depth
    bg_min_cos = min(_diff_stats(dw_xla[k], dw_got[k])[1] for k in bg_keys)
    wx_min_cos = min(_diff_stats(dw_xla[k], dw_got[k])[1] for k in dw_got)
    assert fx_cos >= 0.9998 and xx_cos >= 0.9995, f"fast12m vs XLA: fwd={fx_cos}, dX={xx_cos}"
    assert bg_min_cos >= 0.999 and wx_min_cos >= 0.999, (
        f"fast12m vs XLA dW: b_graph_min={bg_min_cos}, dW_min={wx_min_cos}"
    )
    print(
        f"[PASS] Test 4: fast12m directed-24 eager parity "
        f"(fwd_cos={f_cos:.7f}, dX_cos={x_cos:.7f}, dW_min_cos={w_min_cos:.7f} | "
        f"vs XLA: fwd={fx_cos:.6f}, dX={xx_cos:.6f}, bg_min={bg_min_cos:.6f}, dW_min={wx_min_cos:.6f})"
    )


def main() -> int:
    t0 = time.perf_counter()
    full = "--full" in sys.argv[1:]
    test_1_exact_vmem_budgets()
    test_2_dispatch_env_and_tpu_v6e_mlir(full=full)
    test_3_exact_fwd_bwd_parity(full=full)
    test_4_fast12m_directed24_eager_parity()
    print(f"ALL Wave-144A Dual-512 backbone tests PASSED in {time.perf_counter() - t0:.2f}s!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
