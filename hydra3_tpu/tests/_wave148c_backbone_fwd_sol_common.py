from __future__ import annotations

import itertools
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")


os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


_REPO_ROOT = Path(__file__).resolve().parents[2]


_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"


if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))


import hydra3_tpu.kernels.backbone_mini_noar as bm  # noqa: E402
import hydra3_tpu.kernels.rollout_mini_noar as rm  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from hydra3_tpu.config import V72ModelConfig, build_edge_type_39x39  # noqa: E402
from hydra3_tpu.kernels.attn_s39_packed import _LOG2E, _build_packed_128_tables  # noqa: E402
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
    idxs = bs.index_map(*grid_idx)
    slc: list[int | slice] = []
    for b, ix in zip(bs.block_shape, idxs):
        if b is None:
            slc.append(int(ix))
        else:
            start = int(ix) * int(b)
            slc.append(slice(start, start + int(b)))
    return tuple(slc)


def _run_with_eager_pallas(fn: Any) -> Any:
    """Execute unmodified `rollout_mini_noar` & `backbone_mini_noar` Pallas kernels eagerly."""
    orig_pl_b, orig_tpu_b = bm.pl, bm.pltpu
    orig_pl_r, orig_tpu_r = rm.pl, rm.pltpu
    cur_pid: list[tuple[int, ...]] = [()]

    class _PLShim:
        BlockSpec = orig_pl_b.BlockSpec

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
                scratches: list[Any] = []
                for sc in scratch_shapes:
                    if getattr(sc, "memory_space", None) == orig_tpu_b.VMEM:
                        scratches.append(_EagerRef(np.zeros(sc.shape, dtype=sc.dtype)))
                    else:
                        scratches.append(_EagerSem())
                for g_idx in itertools.product(*(range(g) for g in grid)):
                    cur_pid[0] = g_idx
                    k_args: list[Any] = []
                    for arr, bs in zip(in_arrs, in_specs):
                        if bs.memory_space == orig_tpu_b.HBM:
                            k_args.append(_EagerRef(arr))
                        else:
                            k_args.append(_EagerRef(arr[_slice_from_spec(bs, g_idx)]))
                    for arr, bs in zip(out_arrs, out_specs_t):
                        if bs.memory_space == orig_tpu_b.HBM:
                            k_args.append(_EagerRef(arr))
                        else:
                            k_args.append(_EagerRef(arr[_slice_from_spec(bs, g_idx)]))
                    k_args.extend(scratches)
                    kernel(*k_args)
                res = tuple(jnp.asarray(a) for a in out_arrs)
                return res if out_is_tuple else res[0]

            return _call

    class _PLTPUShim:
        VMEM = orig_tpu_b.VMEM
        HBM = orig_tpu_b.HBM
        SemaphoreType = orig_tpu_b.SemaphoreType
        InterpretParams = orig_tpu_b.InterpretParams

        @staticmethod
        def make_async_copy(src: _EagerRef, dst: _EagerRef, _sem: Any) -> _EagerCopy:
            return _EagerCopy(src, dst)

    bm.pl = rm.pl = _PLShim  # type: ignore[assignment]
    bm.pltpu = rm.pltpu = _PLTPUShim  # type: ignore[assignment]
    try:
        return fn()
    finally:
        bm.pl, bm.pltpu = orig_pl_b, orig_tpu_b
        rm.pl, rm.pltpu = orig_pl_r, orig_tpu_r


def _pure_jax_noar_backbone(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    x_b39w: jax.Array,
    et_39: np.ndarray,
    *,
    num_layers: int | None = None,
) -> jax.Array:
    """Reference pure-JAX plain pre-norm Transformer matching `rollout`/`backbone_mini_noar`."""
    W, H, eps = cfg.width, cfg.heads, cfg.rms_eps
    D = cfg.depth if num_layers is None else num_layers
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


def _make_nontrivial_5m_clean(
    seed: int = 42,
) -> tuple[V72ModelConfig, np.ndarray, dict[str, jax.Array]]:
    cfg = V72ModelConfig.from_preset("5m_clean")
    et = build_edge_type_39x39()
    raw = dict(init_model_params(cfg, seed=seed, zero_init_v73=False))
    rng = np.random.default_rng(seed + 100)
    for k, v in list(raw.items()):
        if k.endswith(".b_graph"):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.25, size=v.shape), dtype=jnp.float32)
        elif k.endswith(".gamma") or ".gamma_" in k:
            raw[k] = jnp.asarray(1.0 + rng.normal(0.0, 0.08, size=v.shape), dtype=jnp.float32)
    return cfg, et, raw


__all__ = [
    "_LOG2E",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "Any",
    "Path",
    "V72ModelConfig",
    "_EagerAt",
    "_EagerCopy",
    "_EagerRef",
    "_EagerSem",
    "_build_packed_128_tables",
    "_diff_stats",
    "_make_nontrivial_5m_clean",
    "_pure_jax_noar_backbone",
    "_run_with_eager_pallas",
    "_slice_from_spec",
    "bm",
    "build_edge_type_39x39",
    "expected_param_specs",
    "export",
    "init_model_params",
    "itertools",
    "jax",
    "jax_mesh",
    "jnp",
    "lax",
    "np",
    "os",
    "rm",
    "sys",
    "time",
]
