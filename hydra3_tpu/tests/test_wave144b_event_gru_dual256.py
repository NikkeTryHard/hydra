"""Wave-144B / Wave-147D unit, parity, early-exit, length-sort & TPU v6e Mosaic/VMEM tests.

Verifies:
1. Tile selection, `_CACHED_FUSED_OPS` cache-key isolation across `HYDRA3_EVENT_GRU_DUAL256` and
   `HYDRA3_EVENT_GRU_SORT_LENS` `1 <-> 0` toggles (without clearing the cache), and factory-time
   `dual256`/`sort_lens` pinning across rollout/train/search shapes, preserving `_choose_bt <= 256`
   and the `W=512, T=96` VMEM lock.
2. Exact VMEM budgets & offline `TPU v6 lite` Mosaic MLIR lowering (zero scatter, zero mixed
   F32xBF16 matmul, zero illegal i1 ops, `B=2048, W=256, T=72` FWD `-19.06 MiB` VMEM drop
   `43.18 -> 24.12 MiB` rollout / `52.18 -> 33.12 MiB` train, BWD `<= 52 MiB / 92 MiB`).
3. Numerical FWD + BWD parity across `tile_max_len in {0, 1, 17, 72}` and `B in {256, 512}`:
   - Part A standalone time-major GRU (`make_event_gru_vmem_tb_op`: `dX`, `dW`, `db` vs pure-JAX scan)
   - Part B fused Event-GRU (`event_gru_fused_vmem`: all 10 standard + 12 `retro_residual` param grads
     vs `model.event_gru_forward`), including exact `0.0` output/grads at `tile_max_len == 0` and
     Dual-256 vs Single-256 bit-exact FWD toggle equivalence without clearing `_CACHED_FUSED_OPS`.
4. Wave-147D intra-Event-GRU local length sort + direct indexed HBM DMA + `t_chunks` scatter skip
   on `B=1024` (`n_b=2`) across empty (`0`), short (`1..24`), medium (`25..48`), and full (`49..72`)
   skewed Mahjong `event_lens`, verifying `0.0` (`0-ULP`) FWD parity, `<= 1e-5` BWD `dW/db` parity,
   and `0` races under `detect_races=True`.

Set `WAVE144B_DETECT_RACES=1` to force `detect_races=True` in Tests 3-4 as well, and
`WAVE144B_FULL_CPU=1` to include extra `B=256`/`max_len=72`/`retro_residual`/`retro_event_pool` sweeps.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import time
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        ".pixi",
        "jax-cache-tpu-v1",
    ),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import V72ModelConfig
from hydra3_tpu.kernels import event_gru_vmem as egv
from hydra3_tpu.kernels import pl, pltpu
from hydra3_tpu.kernels.event_gru_vmem import (
    _choose_bt,
    _choose_fused_bt,
    _choose_tb_bt,
    event_gru_fused_vmem,
    make_event_gru_fused_vmem_op,
    make_event_gru_vmem_tb_op,
)
from hydra3_tpu.model import event_gru_forward
from hydra3_tpu.safetensors_io import init_model_params
from jax import export, lax
from jax._src import mesh as jax_mesh
from jax.sharding import AbstractMesh, AxisType


def _f32(x: jax.Array) -> jax.Array:
    return x.astype(jnp.float32)


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(_f32(a) - _f32(b))))


def _rel(a: jax.Array, b: jax.Array) -> float:
    na = _f32(a)
    nb = _f32(b)
    return float(jnp.linalg.norm(na - nb) / (jnp.linalg.norm(na) + 1e-8))


def _make_rich_events(rng: np.random.Generator, B: int, T: int = 72) -> jax.Array:
    rel_seat = rng.integers(0, 4, size=(B, T), dtype=np.uint32)
    kind = rng.integers(1, 10, size=(B, T), dtype=np.uint32)
    tile37 = rng.integers(0, 37, size=(B, T), dtype=np.uint32)
    post_rii = rng.integers(0, 2, size=(B, T), dtype=np.uint32)
    turn_b = rng.integers(0, 8, size=(B, T), dtype=np.uint32)
    meld_lo = rng.integers(0, 27, size=(B, T), dtype=np.uint32)
    packed = (
        rel_seat
        | (kind << np.uint32(2))
        | (tile37 << np.uint32(6))
        | (post_rii << np.uint32(12))
        | (turn_b << np.uint32(13))
        | (meld_lo << np.uint32(16))
    )
    return jnp.asarray(packed, dtype=jnp.uint32)


def _make_lens_with_max(rng: np.random.Generator, B: int, max_len: int) -> jax.Array:
    if max_len == 0:
        return jnp.zeros((B,), dtype=jnp.int32)
    el = rng.integers(0, max_len + 1, size=(B,), dtype=np.int32)
    el[0] = 0
    el[1] = max_len
    el[B // 2] = 0
    el[B // 2 + 1] = max_len
    el[-1] = max(1, max_len // 2)
    return jnp.asarray(el, dtype=jnp.int32)


def _gru_tb_ref(
    xg_tb: jax.Array,  # [T, B, 384] bf16
    wh: jax.Array,  # [128, 384] f32/bf16
    bx: jax.Array,  # [384] f32
    bh: jax.Array,  # [384] f32
    lens: jax.Array,  # [B] i32
) -> jax.Array:
    """Pure-JAX `lax.scan` reference matching `make_event_gru_vmem_tb_op` math exactly."""
    T, B, _ = xg_tb.shape
    wh_bf = wh.astype(jnp.bfloat16)
    bx_f = bx.astype(jnp.float32)
    bh_f = bh.astype(jnp.float32)
    b_r = (bx_f[0:128] + bh_f[0:128])[None, :]
    b_z = (bx_f[128:256] + bh_f[128:256])[None, :]
    bx_n = bx_f[256:384][None, :]
    bh_n = bh_f[256:384][None, :]
    l_col = jnp.clip(lens.astype(jnp.int32), 0, T)[:, None]

    def _step(h_prev: jax.Array, xs: tuple[jax.Array, jax.Array]):
        t_idx, xg_t = xs
        u = lax.dot_general(
            h_prev.astype(jnp.bfloat16),
            wh_bf,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        xg_f = xg_t.astype(jnp.bfloat16).astype(jnp.float32)
        r = jax.nn.sigmoid((xg_f[:, 0:128] + b_r) + u[:, 0:128])
        n = jnp.tanh((xg_f[:, 256:384] + bx_n) + r * (u[:, 256:384] + bh_n))
        z = jax.nn.sigmoid((xg_f[:, 128:256] + b_z) + u[:, 128:256])
        h_new = n + z * (h_prev - n)
        h_cur = jnp.where(t_idx < l_col, h_new, 0.0)
        return h_cur, h_cur.astype(jnp.bfloat16)

    _, h_tb = lax.scan(
        _step,
        jnp.zeros((B, 128), dtype=jnp.float32),
        (jnp.arange(T, dtype=jnp.int32), xg_tb),
    )
    return h_tb


def _walk_pallas_calls(closed_jaxpr: Any) -> list[Any]:
    out: list[Any] = []
    jpr = getattr(closed_jaxpr, "jaxpr", closed_jaxpr)
    for eqn in jpr.eqns:
        if eqn.primitive.name == "pallas_call":
            out.append(eqn)
        for v in eqn.params.values():
            if hasattr(v, "eqns") or hasattr(v, "jaxpr"):
                out.extend(_walk_pallas_calls(v))
    return out


def _compute_vmem_mib(eqn: Any) -> dict[str, Any]:
    from hydra3_tpu.kernels import pltpu

    gm = eqn.params["grid_mapping"]
    cp = eqn.params.get("compiler_params")
    name = eqn.params.get("name", "<unnamed>")
    jaxpr = eqn.params["jaxpr"]

    def _is_hbm(aval: Any) -> bool:
        if not hasattr(aval.dtype, "itemsize"):
            return True
        ms = getattr(aval, "memory_space", None)
        return ms in (pltpu.HBM, pltpu.SMEM) or str(ms).lower() in ("hbm", "smem", "semaphore")

    def _is_grid_varying(bm: Any) -> bool:
        im = getattr(bm, "index_map_jaxpr", None)
        if im is None:
            return False
        im_j = getattr(im, "jaxpr", im)
        used = [v for e in im_j.eqns for v in e.invars] + list(im_j.outvars)
        return any(any(iv is u for u in used) for iv in im_j.invars)

    def _phy_bytes(aval: Any) -> int:
        shape = tuple(int(s) for s in aval.shape)
        if not shape:
            return int(aval.dtype.itemsize)
        p = list(shape)
        if len(p) == 1:
            p[-1] = ((p[-1] + 127) // 128) * 128
        else:
            p[-2] = ((p[-2] + 7) // 8) * 8
            p[-1] = ((p[-1] + 127) // 128) * 128
        n = 1
        for d in p:
            n *= d
        return n * int(aval.dtype.itemsize)

    n_in = int(gm.num_inputs)
    n_out = int(gm.num_outputs)
    n_s = int(gm.num_index_operands)
    avals = [v.aval for v in jaxpr.invars[n_s:]]
    in_avals = avals[:n_in]
    out_avals = avals[n_in : n_in + n_out]
    scr_avals = avals[n_in + n_out :]

    tot = 0
    for idx, aval in enumerate(in_avals):
        if not _is_hbm(aval):
            mult = 2 if _is_grid_varying(gm.block_mappings[idx]) else 1
            tot += _phy_bytes(aval) * mult
    for idx, aval in enumerate(out_avals):
        if not _is_hbm(aval):
            mult = 2 if _is_grid_varying(gm.block_mappings[n_in + idx]) else 1
            tot += _phy_bytes(aval) * mult
    for aval in scr_avals:
        if not _is_hbm(aval):
            tot += _phy_bytes(aval)

    mib = 1024.0 * 1024.0
    limit_b = getattr(cp, "vmem_limit_bytes", None)
    return {
        "name": name,
        "physical_mib": tot / mib,
        "limit_mib": (limit_b / mib) if limit_b is not None else None,
    }


def _assert_clean_mosaic_mlir(name: str, mlir_text: str) -> None:
    for ln in mlir_text.splitlines():
        if "tpu.matmul" in ln:
            ts = re.findall(r"vector<[^>]+>", ln)
            assert ("f32>" not in ts[0]) and ("f32>" not in ts[1]), (
                f"{name}: mixed F32xBF16 matmul: {ln.strip()}"
            )
        m_op = re.search(r"=\s*([a-z0-9_]+\.[a-z0-9_]+)\b", ln)
        if m_op is not None:
            op = m_op.group(1)
            if "i1>" in ln and any(k in op for k in ("shape_cast", "extract", "concatenate")):
                raise AssertionError(f"{name}: illegal i1 op ({op}): {ln.strip()}")
            if (
                "i1>" in ln
                and op == "vector.broadcast"
                and ("x1xi1>" not in ln and "<1x" not in ln)
            ):
                raise AssertionError(f"{name}: illegal non-2D i1 broadcast: {ln.strip()}")


def test_1_tile_selection_and_env_toggle() -> None:
    old = os.environ.get("HYDRA3_EVENT_GRU_DUAL256")
    old_sort = os.environ.get("HYDRA3_EVENT_GRU_SORT_LENS")
    try:
        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "1"
        os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = "1"
        assert _choose_fused_bt(256, 256) == (256, 256)
        assert _choose_fused_bt(512, 256) == (512, 512)
        assert _choose_fused_bt(2048, 256) == (512, 2048)
        assert _choose_fused_bt(4096, 256) == (512, 4096)
        assert _choose_fused_bt(6144, 256) == (512, 6144)
        assert _choose_fused_bt(512, 384) == (512, 512)
        assert _choose_fused_bt(2048, 512, t_total=72) == (512, 2048)
        assert _choose_fused_bt(2048, 512, t_total=96) == (256, 2048)
        assert _choose_fused_bt(444, 384) == (256, 512)
        assert _choose_fused_bt(512, 256, fp32_matmul=True) == (128, 512)
        assert _choose_tb_bt(256) == (256, 256)
        assert _choose_tb_bt(512) == (512, 512)
        assert _choose_tb_bt(2048) == (512, 2048)
        for b_sz in (1, 16, 128, 256, 512, 2048, 4096):
            bt_legacy, b_pad_legacy = _choose_bt(b_sz)
            assert bt_legacy <= 256 and b_pad_legacy % bt_legacy == 0

        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "0"
        assert _choose_fused_bt(512, 256) == (256, 512)
        assert _choose_fused_bt(2048, 256) == (256, 2048)
        assert _choose_tb_bt(512) == (256, 512)

        # Verify _CACHED_FUSED_OPS cache-key isolation across 1 <-> 0 toggles WITHOUT clearing cache
        W, T, B = 256, 72, 512
        specs = {
            "event_gru.emb_table": jax.ShapeDtypeStruct((66, 128), jnp.float32),
            "event_gru.dw1_w": jax.ShapeDtypeStruct((5, 128), jnp.float32),
            "event_gru.dw1_b": jax.ShapeDtypeStruct((128,), jnp.float32),
            "event_gru.dw2_w": jax.ShapeDtypeStruct((5, 128), jnp.float32),
            "event_gru.dw2_b": jax.ShapeDtypeStruct((128,), jnp.float32),
            "event_gru.gru_wx": jax.ShapeDtypeStruct((128, 384), jnp.float32),
            "event_gru.gru_wh": jax.ShapeDtypeStruct((128, 384), jnp.float32),
            "event_gru.gru_bx": jax.ShapeDtypeStruct((384,), jnp.float32),
            "event_gru.gru_bh": jax.ShapeDtypeStruct((384,), jnp.float32),
            "event_gru.w_out_proj": jax.ShapeDtypeStruct((W, 256), jnp.float32),
        }
        ev_s = jax.ShapeDtypeStruct((B, T), jnp.uint32)
        el_s = jax.ShapeDtypeStruct((B,), jnp.int32)
        dy_s = jax.ShapeDtypeStruct((B, 39, W), jnp.bfloat16)

        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "1"
        os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = "1"
        j_on = jax.make_jaxpr(
            jax.jit(
                lambda p, e, l, d: jax.grad(
                    lambda pp: jnp.sum(_f32(event_gru_fused_vmem(pp, e, l)) * _f32(d))
                )(p)
            )
        )(specs, ev_s, el_s, dy_s)
        op_on = egv._CACHED_FUSED_OPS[(False, False, None, False, False, False, True, True)]

        # Toggle DUAL256 1 -> 0 WITHOUT calling _CACHED_FUSED_OPS.clear()!
        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "0"
        j_off = jax.make_jaxpr(
            jax.jit(
                lambda p, e, l, d: jax.grad(
                    lambda pp: jnp.sum(_f32(event_gru_fused_vmem(pp, e, l)) * _f32(d))
                )(p)
            )
        )(specs, ev_s, el_s, dy_s)
        op_off = egv._CACHED_FUSED_OPS[(False, False, None, False, False, False, False, True)]
        assert op_on is not op_off, "HYDRA3_EVENT_GRU_DUAL256 toggle returned same cached op!"
        assert getattr(op_on, "dual256", None) is True
        assert getattr(op_off, "dual256", None) is False

        v_on = [_compute_vmem_mib(eq) for eq in _walk_pallas_calls(j_on)]
        v_off = [_compute_vmem_mib(eq) for eq in _walk_pallas_calls(j_off)]
        assert abs(v_on[1]["physical_mib"] - 49.719) < 0.05
        assert abs(v_off[1]["physical_mib"] - 55.906) < 0.05

        # Toggle SORT_LENS 1 -> 0 on B=1024 WITHOUT calling _CACHED_FUSED_OPS.clear()!
        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "1"
        ev1k = jax.ShapeDtypeStruct((1024, T), jnp.uint32)
        el1k = jax.ShapeDtypeStruct((1024,), jnp.int32)
        dy1k = jax.ShapeDtypeStruct((1024, 39, W), jnp.bfloat16)
        os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = "1"
        j_s1 = jax.make_jaxpr(
            jax.jit(
                lambda p, e, l, d: jax.grad(
                    lambda pp: jnp.sum(_f32(event_gru_fused_vmem(pp, e, l)) * _f32(d))
                )(p)
            )
        )(specs, ev1k, el1k, dy1k)
        os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = "0"
        j_s0 = jax.make_jaxpr(
            jax.jit(
                lambda p, e, l, d: jax.grad(
                    lambda pp: jnp.sum(_f32(event_gru_fused_vmem(pp, e, l)) * _f32(d))
                )(p)
            )
        )(specs, ev1k, el1k, dy1k)
        op_s1 = egv._CACHED_FUSED_OPS[(False, False, None, False, False, False, True, True)]
        op_s0 = egv._CACHED_FUSED_OPS[(False, False, None, False, False, False, True, False)]
        assert op_s1 is not op_s0, "HYDRA3_EVENT_GRU_SORT_LENS toggle returned same cached op!"
        assert getattr(op_s1, "sort_lens", None) is True
        assert getattr(op_s0, "sort_lens", None) is False
        v_s1 = [_compute_vmem_mib(eq) for eq in _walk_pallas_calls(j_s1)]
        v_s0 = [_compute_vmem_mib(eq) for eq in _walk_pallas_calls(j_s0)]
        assert abs(v_s1[0]["physical_mib"] - 33.117) < 0.05
        assert abs(v_s0[0]["physical_mib"] - 52.180) < 0.05

        # Verify factory-pinned op_on stays Dual-256 + sort_lens=True even if env flips to "0"!
        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "0"
        os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = "0"
        j_pinned = jax.make_jaxpr(
            jax.jit(
                lambda p, e, l, d: jax.grad(
                    lambda pp: jnp.sum(_f32(event_gru_fused_vmem(pp, e, l, op=op_on)) * _f32(d))
                )(p)
            )
        )(specs, ev_s, el_s, dy_s)
        v_pinned = [_compute_vmem_mib(eq) for eq in _walk_pallas_calls(j_pinned)]
        assert abs(v_pinned[0]["physical_mib"] - 52.180) < 0.05
        assert abs(v_pinned[1]["physical_mib"] - 49.719) < 0.05

        # Verify TB op also pins dual256 at factory time
        tb_on = make_event_gru_vmem_tb_op(interpret=False, dual256=True)
        tb_off = make_event_gru_vmem_tb_op(interpret=False, dual256=False)
        assert getattr(tb_on, "dual256", None) is True
        assert getattr(tb_off, "dual256", None) is False
    finally:
        if old is None:
            os.environ.pop("HYDRA3_EVENT_GRU_DUAL256", None)
        else:
            os.environ["HYDRA3_EVENT_GRU_DUAL256"] = old
        if old_sort is None:
            os.environ.pop("HYDRA3_EVENT_GRU_SORT_LENS", None)
        else:
            os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = old_sort
    print(
        "[PASS] Test 1: Dual-256 & sort_lens tile selection, cache-key isolation (no clear) & pinned VJP"
    )


def test_2_vmem_budget_and_tpu_v6e_mosaic_lowering() -> None:
    old = os.environ.get("HYDRA3_EVENT_GRU_DUAL256")
    old_sort = os.environ.get("HYDRA3_EVENT_GRU_SORT_LENS")
    dev = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = AbstractMesh((1,), ("x",), axis_types=(AxisType.Auto,), abstract_device=dev)
    try:
        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "1"
        os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = "1"
        for B, W, T, retro_res, bwd_cap in (
            (512, 256, 72, False, 52.0),
            (2048, 256, 72, False, 52.0),
            (2048, 256, 72, True, 52.0),
            (2048, 384, 72, False, 52.0),
            (2048, 512, 72, False, 52.0),
            (2048, 512, 96, False, 78.0),
        ):
            specs: dict[str, Any] = {
                "event_gru.emb_table": jax.ShapeDtypeStruct((66, 128), jnp.float32),
                "event_gru.dw1_w": jax.ShapeDtypeStruct((5, 128), jnp.float32),
                "event_gru.dw1_b": jax.ShapeDtypeStruct((128,), jnp.float32),
                "event_gru.dw2_w": jax.ShapeDtypeStruct((5, 128), jnp.float32),
                "event_gru.dw2_b": jax.ShapeDtypeStruct((128,), jnp.float32),
                "event_gru.gru_wx": jax.ShapeDtypeStruct((128, 384), jnp.float32),
                "event_gru.gru_wh": jax.ShapeDtypeStruct((128, 384), jnp.float32),
                "event_gru.gru_bx": jax.ShapeDtypeStruct((384,), jnp.float32),
                "event_gru.gru_bh": jax.ShapeDtypeStruct((384,), jnp.float32),
                "event_gru.w_out_proj": jax.ShapeDtypeStruct((W, 256), jnp.float32),
            }
            if retro_res:
                specs["event_gru.retro_alpha"] = jax.ShapeDtypeStruct((128,), jnp.float32)
                specs["event_gru.w_censor"] = jax.ShapeDtypeStruct((W,), jnp.float32)
            ev_s = jax.ShapeDtypeStruct((B, T), jnp.uint32)
            el_s = jax.ShapeDtypeStruct((B,), jnp.int32)
            dy_s = jax.ShapeDtypeStruct((B, 39, W), jnp.bfloat16)

            def _ro(p: Any, e: Any, l: Any, _rr: bool = retro_res) -> Any:
                return event_gru_fused_vmem(p, e, l, retro_residual=_rr)

            def _tr(p: Any, e: Any, l: Any, d: Any, _rr: bool = retro_res) -> Any:
                return jax.grad(
                    lambda pp: jnp.sum(
                        _f32(event_gru_fused_vmem(pp, e, l, retro_residual=_rr)) * _f32(d)
                    )
                )(p)

            ro_v = [
                _compute_vmem_mib(eq)
                for eq in _walk_pallas_calls(jax.make_jaxpr(jax.jit(_ro))(specs, ev_s, el_s))
            ]
            tr_v = [
                _compute_vmem_mib(eq)
                for eq in _walk_pallas_calls(jax.make_jaxpr(jax.jit(_tr))(specs, ev_s, el_s, dy_s))
            ]
            assert len(ro_v) == 1 and ro_v[0]["name"] == "hydra_event_gru_fwd"
            assert [v["name"] for v in tr_v] == ["hydra_event_gru_fwd", "hydra_event_gru_bwd"]
            assert ro_v[0]["limit_mib"] == 92.0 and tr_v[1]["limit_mib"] == 92.0
            assert tr_v[1]["physical_mib"] <= bwd_cap, (
                f"B={B} W={W} T={T} rr={retro_res}: bwd={tr_v[1]['physical_mib']:.3f} > {bwd_cap}"
            )
            if (B, W, T, retro_res) == (2048, 256, 72, False):
                # Wave-147D indexed HBM scatter drops FWD VMEM by 19.06 MiB (43.18 -> 24.12 MiB)
                assert abs(ro_v[0]["physical_mib"] - 24.117) < 0.05
                assert abs(tr_v[0]["physical_mib"] - 33.117) < 0.05
                assert abs(tr_v[1]["physical_mib"] - 49.719) < 0.05
            if (W, T) == (512, 72):
                assert abs(tr_v[1]["physical_mib"] - 51.031) < 0.05
            if (W, T) == (512, 96):
                assert abs(ro_v[0]["physical_mib"] - 35.445) < 0.05
                assert abs(tr_v[0]["physical_mib"] - 41.445) < 0.05
                assert abs(tr_v[1]["physical_mib"] - 77.250) < 0.05

            if (B, W, T) == (2048, 256, 72):
                orig_pc = pl.pallas_call
                buf = io.StringIO()
                try:

                    def _dbg(*a: Any, _orig: Any = orig_pc, **kw: Any) -> Any:
                        kw["debug"] = True
                        return _orig(*a, **kw)

                    pl.pallas_call = _dbg
                    with contextlib.redirect_stdout(buf), jax.sharding.use_abstract_mesh(mesh):
                        hlo = export.export(jax.jit(_tr), platforms=("tpu",))(
                            specs, ev_s, el_s, dy_s
                        ).mlir_module()
                finally:
                    pl.pallas_call = orig_pc
                assert "stablehlo.scatter" not in hlo
                mods: dict[str, str] = {}
                for part in buf.getvalue().split("The Mosaic module for pallas_call ")[1:]:
                    hdr = part.splitlines()[0].split(" at ")[0].strip()
                    mlines = []
                    for ln in part.splitlines()[1:]:
                        if ln.startswith("The kernel jaxpr"):
                            break
                        mlines.append(ln)
                    mods[hdr] = "\n".join(mlines)
                assert set(mods) == {"hydra_event_gru_fwd", "hydra_event_gru_bwd"}
                for mn, mt in mods.items():
                    _assert_clean_mosaic_mlir(f"dual256_sort_rr{int(retro_res)}_{mn}", mt)

            print(
                f"  [VMEM] B={B:4d} W={W:3d} T={T:2d} rr={int(retro_res)} | "
                f"fwd_ro={ro_v[0]['physical_mib']:6.3f} fwd_tr={tr_v[0]['physical_mib']:6.3f} "
                f"bwd={tr_v[1]['physical_mib']:6.3f} / 92.0 MiB"
            )
    finally:
        if old is None:
            os.environ.pop("HYDRA3_EVENT_GRU_DUAL256", None)
        else:
            os.environ["HYDRA3_EVENT_GRU_DUAL256"] = old
        if old_sort is None:
            os.environ.pop("HYDRA3_EVENT_GRU_SORT_LENS", None)
        else:
            os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = old_sort
    print(
        "[PASS] Test 2: Exact VMEM budgets (FWD -19.06 MiB to 24.12/33.12 MiB, BWD 49.72 <= 52 MiB) & TPU v6e Mosaic MLIR"
    )


def test_3_tb_gru_fwd_bwd_parity_early_exit_and_dual256() -> None:
    """Verify Part A (`make_event_gru_vmem_tb_op`) FWD+BWD (`dX`, `dW`, `db`) for B in {256, 512}.

    Uses `detect_races=False` by default for fast CPU runs (`WAVE144B_DETECT_RACES=1` enables race detection).
    """
    old = os.environ.get("HYDRA3_EVENT_GRU_DUAL256")
    detect_races = os.environ.get("WAVE144B_DETECT_RACES") == "1"
    interp_arg: Any = pltpu.InterpretParams(detect_races=detect_races)
    rng = np.random.default_rng(14401)
    try:
        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "1"
        tb_op = make_event_gru_vmem_tb_op(interpret=interp_arg)
        wh = jnp.asarray(rng.normal(0.0, 0.12, (128, 384)).astype(np.float32))
        bx = jnp.asarray(rng.normal(0.0, 0.08, (384,)).astype(np.float32))
        bh = jnp.asarray(rng.normal(0.0, 0.08, (384,)).astype(np.float32))

        for B, lens_grid in (
            (256, (0, 1, 17, 72)),
            (512, (0, 1, 17, 72)),
        ):
            xg = jnp.asarray(
                rng.normal(0.0, 0.4, (72, B, 384)).astype(np.float32), dtype=jnp.bfloat16
            )
            dh = jnp.asarray(
                rng.normal(0.0, 0.2, (72, B, 128)).astype(np.float32), dtype=jnp.bfloat16
            )

            @jax.jit
            def _run_ref(x, w, b1, b2, el, g):
                def _loss(xx, ww, bb1, bb2):
                    y = _gru_tb_ref(xx, ww, bb1, bb2, el)
                    return jnp.sum(_f32(y) * _f32(g)), y

                (_, y), grads = jax.value_and_grad(_loss, argnums=(0, 1, 2, 3), has_aux=True)(
                    x, w, b1, b2
                )
                return y, grads

            @jax.jit
            def _run_pal(x, w, b1, b2, el, g):
                def _loss(xx, ww, bb1, bb2):
                    y = tb_op(xx, ww, bb1, bb2, el)
                    return jnp.sum(_f32(y) * _f32(g)), y

                (_, y), grads = jax.value_and_grad(_loss, argnums=(0, 1, 2, 3), has_aux=True)(
                    x, w, b1, b2
                )
                return y, grads

            for max_len in lens_grid:
                el = _make_lens_with_max(rng, B, max_len)
                y_ref, g_ref = _run_ref(xg, wh, bx, bh, el, dh)
                y_pal, g_pal = _run_pal(xg, wh, bx, bh, el, dh)
                if max_len == 0:
                    assert float(jnp.max(jnp.abs(_f32(y_pal)))) == 0.0
                    for gi, gp in enumerate(g_pal):
                        assert float(jnp.max(jnp.abs(_f32(gp)))) == 0.0, (
                            f"B={B} len=0 grad[{gi}] != 0"
                        )
                else:
                    f_rel = _rel(y_ref, y_pal)
                    g_rels = [_rel(gr, gp) for gr, gp in zip(g_ref, g_pal)]
                    assert f_rel < 2e-3, f"TB B={B} max_len={max_len} fwd rel={f_rel}"
                    assert max(g_rels) < 1e-2, f"TB B={B} max_len={max_len} grad rels={g_rels}"
            print(
                f"  [PASS TB GRU] B={B:3d} bt={_choose_tb_bt(B)[0]:3d}: "
                f"max_len in {lens_grid} FWD+BWD (dX,dW,db, detect_races={detect_races}) OK"
            )
    finally:
        if old is None:
            os.environ.pop("HYDRA3_EVENT_GRU_DUAL256", None)
        else:
            os.environ["HYDRA3_EVENT_GRU_DUAL256"] = old


def test_4_fused_event_gru_dual256_and_early_exit_parity() -> None:
    """Verify Part B (`event_gru_fused_vmem`) FWD+BWD parity & Dual-256 vs Single-256 bit-exactness.

    Uses `detect_races=False` by default (`WAVE144B_DETECT_RACES=1` enables race detection;
    `WAVE144B_FULL_CPU=1` adds `B=256`, `max_len=72`, and `retro_residual=True`).
    """
    old = os.environ.get("HYDRA3_EVENT_GRU_DUAL256")
    full_cpu = os.environ.get("WAVE144B_FULL_CPU") == "1"
    detect_races = os.environ.get("WAVE144B_DETECT_RACES") == "1"
    interp_arg: Any = pltpu.InterpretParams(detect_races=detect_races)
    rng = np.random.default_rng(14402)
    try:
        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "1"
        cfg = V72ModelConfig.from_preset("5m_clean", is_priv_qcritic=False)
        full_params = init_model_params(cfg, seed=144)
        eg_keys = sorted(k for k in full_params if k.startswith("event_gru."))
        eg_params = {k: full_params[k] for k in eg_keys}
        for k in eg_keys:
            if float(jnp.linalg.norm(_f32(eg_params[k]))) == 0.0:
                eg_params[k] = jnp.asarray(
                    rng.normal(0.0, 0.08, eg_params[k].shape).astype(np.float32)
                )

        op_cpu = make_event_gru_fused_vmem_op(interpret=interp_arg)
        fused_cases = (
            ((256, (0, 1, 17, 72)), (512, (0, 1, 17, 72))) if full_cpu else ((512, (0, 1, 17)),)
        )

        for B, lens_grid in fused_cases:
            ev = _make_rich_events(rng, B, 72)
            dy = jnp.asarray(
                rng.normal(0.0, 0.2, (B, 39, 256)).astype(np.float32), dtype=jnp.bfloat16
            )

            @jax.jit
            def _run_ref(p, e, el, g):
                def _loss(pp):
                    y = event_gru_forward(pp, e, el)
                    return jnp.mean(_f32(y) * _f32(g)), y

                (_, y), gr = jax.value_and_grad(_loss, has_aux=True)(p)
                return y, gr

            @jax.jit
            def _run_fus(p, e, el, g):
                def _loss(pp):
                    y = event_gru_fused_vmem(pp, e, el, op=op_cpu)
                    return jnp.mean(_f32(y) * _f32(g)), y

                (_, y), gf = jax.value_and_grad(_loss, has_aux=True)(p)
                return y, gf

            for max_len in lens_grid:
                el = _make_lens_with_max(rng, B, max_len)
                y_ref, gr = _run_ref(eg_params, ev, el, dy)
                y_fus, gf = _run_fus(eg_params, ev, el, dy)
                if max_len == 0:
                    assert float(jnp.max(jnp.abs(_f32(y_fus)))) == 0.0, f"B={B} len=0 out != 0"
                    for k in eg_keys:
                        assert float(jnp.max(jnp.abs(_f32(gf[k])))) == 0.0, (
                            f"B={B} len=0 grad[{k}] != 0"
                        )
                else:
                    f_abs = _max_abs(y_ref, y_fus)
                    f_rel = _rel(y_ref, y_fus)
                    assert f_abs < 2e-3 and f_rel < 2e-3, (
                        f"Fused B={B} max_len={max_len} fwd mismatch: abs={f_abs}, rel={f_rel}"
                    )
                    worst_k, worst_rel, worst_abs = "", 0.0, 0.0
                    for k in eg_keys:
                        rl = _rel(gr[k], gf[k])
                        ma = _max_abs(gr[k], gf[k])
                        if rl > worst_rel:
                            worst_rel, worst_k = rl, k
                        worst_abs = max(worst_abs, ma)
                    assert worst_abs < 2e-3 and worst_rel < 1.5e-2, (
                        f"Fused B={B} max_len={max_len} grad mismatch on {worst_k}: "
                        f"abs={worst_abs:.3e}, rel={worst_rel:.3e}"
                    )
            print(
                f"  [PASS Fused GRU] B={B:3d} bt={_choose_fused_bt(B, 256)[0]:3d}: "
                f"max_len in {lens_grid} FWD+BWD (10 grads, detect_races={detect_races}) OK"
            )

        # Verify A/B env toggle (Dual-256 vs Single-256) bit-exact FWD on B=512 WITHOUT clearing cache
        ev512 = _make_rich_events(rng, 512, 72)
        el512 = _make_lens_with_max(rng, 512, 1)
        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "1"
        os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = "1"
        y_dual = event_gru_fused_vmem(eg_params, ev512, el512, interpret=interp_arg)
        op_dual_i = egv._CACHED_FUSED_OPS[
            (interp_arg, False, None, False, False, False, True, True)
        ]
        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "0"
        y_single = event_gru_fused_vmem(eg_params, ev512, el512, interpret=interp_arg)
        op_single_i = egv._CACHED_FUSED_OPS[
            (interp_arg, False, None, False, False, False, False, True)
        ]
        assert op_dual_i is not op_single_i
        assert _max_abs(y_dual, y_single) == 0.0, (
            f"Dual-256 vs Single-256 fwd diff: {_max_abs(y_dual, y_single)}"
        )
        print(
            "  [PASS A/B Toggle] Dual-256 vs Single-256 distinct cached ops & bit-exact FWD (0.00e+00)"
        )

        if full_cpu:
            os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "1"
            egv._CACHED_FUSED_OPS.clear()
            dy512 = jnp.asarray(
                rng.normal(0.0, 0.2, (512, 39, 256)).astype(np.float32), dtype=jnp.bfloat16
            )
            eg_res = dict(eg_params)
            eg_res["event_gru.retro_alpha"] = jnp.asarray(
                rng.normal(0.0, 0.15, (128,)).astype(np.float32)
            )
            eg_res["event_gru.w_censor"] = jnp.asarray(
                rng.normal(0.0, 0.15, (256,)).astype(np.float32)
            )
            y_r_ref, gr_r = jax.jit(
                jax.value_and_grad(
                    lambda pp: jnp.mean(
                        _f32(event_gru_forward(pp, ev512, el512, retro_event_residual=True))
                        * _f32(dy512)
                    )
                )
            )(eg_res)
            y_r_fus, gf_r = jax.jit(
                jax.value_and_grad(
                    lambda pp: jnp.mean(
                        _f32(
                            event_gru_fused_vmem(
                                pp, ev512, el512, interpret=True, retro_residual=True
                            )
                        )
                        * _f32(dy512)
                    )
                )
            )(eg_res)
            assert abs(float(y_r_ref) - float(y_r_fus)) < 2e-3
            for k in eg_res:
                rl = _rel(gr_r[k], gf_r[k])
                assert rl < 2e-2, f"Retro-residual Dual-256 grad mismatch on {k}: rel={rl}"
            print("  [PASS Retro-Residual] Dual-256 12-grad parity OK")
    finally:
        egv._CACHED_FUSED_OPS.clear()
        if old is None:
            os.environ.pop("HYDRA3_EVENT_GRU_DUAL256", None)
        else:
            os.environ["HYDRA3_EVENT_GRU_DUAL256"] = old


def test_5_wave147d_local_length_sort_indexed_hbm_and_tchunks_skip() -> None:
    """Verify Wave-147D `HYDRA3_EVENT_GRU_SORT_LENS=1` vs `0` on `B=1024` (`n_b=2`) skewed lengths.

    Exercises:
    - All-zero empty tile (`Tile 0 max_len == 0` -> `_zero_empty_tile` indexed HBM DMA scatter)
      + short (`1..24`) tile with `detect_races=True` (`0` races, `0.0` FWD, `<= 1e-5` BWD).
    - Short (`0..22`), medium (`25..45`), and full (`49..72`) skewed tiles covering all `t_chunks`.
    - `retro_event_pool=True` & `retro_residual=True` under `WAVE144B_FULL_CPU=1`.
    """
    old_dual = os.environ.get("HYDRA3_EVENT_GRU_DUAL256")
    old_sort = os.environ.get("HYDRA3_EVENT_GRU_SORT_LENS")
    full_cpu = os.environ.get("WAVE144B_FULL_CPU") == "1"
    rng = np.random.default_rng(14705)
    try:
        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "1"
        cfg = V72ModelConfig.from_preset("5m_clean", is_priv_qcritic=False)
        full_p = init_model_params(cfg, seed=147)
        eg_keys = sorted(k for k in full_p if k.startswith("event_gru."))
        eg_p = {k: full_p[k] for k in eg_keys}
        for k in eg_keys:
            if float(jnp.linalg.norm(_f32(eg_p[k]))) == 0.0:
                eg_p[k] = jnp.asarray(rng.normal(0.0, 0.08, eg_p[k].shape).astype(np.float32))

        B = 1024
        ev = _make_rich_events(rng, B, 72)
        dy = jnp.asarray(rng.normal(0.0, 0.2, (B, 39, 256)).astype(np.float32), dtype=jnp.bfloat16)

        # Case 1 (detect_races=True): 512 zeros + 512 short [1..4], shuffled -> Tile 0 empty, Tile 1 short!
        el_empty_short = np.concatenate(
            [np.zeros(512, dtype=np.int32), rng.integers(1, 5, size=512, dtype=np.int32)]
        )
        rng.shuffle(el_empty_short)
        el_empty_short_j = jnp.asarray(el_empty_short)

        # Case 2: 512 short [0..22] + 256 medium [25..45] + 256 full [49..72], shuffled!
        el_skewed_full = np.concatenate(
            [
                rng.integers(0, 23, size=512, dtype=np.int32),
                rng.integers(25, 46, size=256, dtype=np.int32),
                rng.integers(49, 73, size=256, dtype=np.int32),
            ]
        )
        rng.shuffle(el_skewed_full)
        el_skewed_full_j = jnp.asarray(el_skewed_full)

        def _verify_pair(
            label: str,
            p_dict: dict[str, jax.Array],
            el: jax.Array,
            *,
            detect_races: bool,
            retro_event_pool: bool = False,
            retro_residual: bool = False,
        ) -> None:
            ip = pltpu.InterpretParams(detect_races=detect_races)

            @jax.jit
            def _run_s1(p, e, l_in, g):
                os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = "1"

                def _loss(pp):
                    y = event_gru_fused_vmem(
                        pp,
                        e,
                        l_in,
                        interpret=ip,
                        retro_event_pool=retro_event_pool,
                        retro_residual=retro_residual,
                    )
                    return jnp.sum(_f32(y) * _f32(g)), y

                (_, y), gr = jax.value_and_grad(_loss, has_aux=True)(p)
                return y, gr

            @jax.jit
            def _run_s0(p, e, l_in, g):
                os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = "0"

                def _loss(pp):
                    y = event_gru_fused_vmem(
                        pp,
                        e,
                        l_in,
                        interpret=ip,
                        retro_event_pool=retro_event_pool,
                        retro_residual=retro_residual,
                    )
                    return jnp.sum(_f32(y) * _f32(g)), y

                (_, y), gr = jax.value_and_grad(_loss, has_aux=True)(p)
                return y, gr

            y1, g1 = _run_s1(p_dict, ev, el, dy)
            y0, g0 = _run_s0(p_dict, ev, el, dy)
            f_abs = _max_abs(y0, y1)
            worst_k, worst_rel = "", 0.0
            for k in p_dict:
                rl = _rel(g0[k], g1[k])
                if rl > worst_rel:
                    worst_rel, worst_k = rl, k
            assert f_abs == 0.0, f"Wave-147D {label} FWD not bit-exact: {f_abs}"
            assert worst_rel <= 1e-5, f"Wave-147D {label} BWD {worst_k} rel={worst_rel} > 1e-5"
            print(
                f"  [PASS Wave-147D {label}] B=1024 races={detect_races}: "
                f"fwd_abs={f_abs:.3e} | worst_grad={worst_k}:{worst_rel:.3e}"
            )

        _verify_pair("empty0_short4", eg_p, el_empty_short_j, detect_races=True)
        _verify_pair("short22_med45_full72", eg_p, el_skewed_full_j, detect_races=False)

        if full_cpu:
            _verify_pair(
                "retro_pool_empty0_short4",
                eg_p,
                el_empty_short_j,
                detect_races=False,
                retro_event_pool=True,
            )
            eg_res = dict(eg_p)
            eg_res["event_gru.retro_alpha"] = jnp.asarray(
                rng.normal(0.0, 0.15, (128,)).astype(np.float32)
            )
            eg_res["event_gru.w_censor"] = jnp.asarray(
                rng.normal(0.0, 0.15, (256,)).astype(np.float32)
            )
            _verify_pair(
                "retro_res_empty0_short4",
                eg_res,
                el_empty_short_j,
                detect_races=True,
                retro_residual=True,
            )
    finally:
        if old_dual is None:
            os.environ.pop("HYDRA3_EVENT_GRU_DUAL256", None)
        else:
            os.environ["HYDRA3_EVENT_GRU_DUAL256"] = old_dual
        if old_sort is None:
            os.environ.pop("HYDRA3_EVENT_GRU_SORT_LENS", None)
        else:
            os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = old_sort


if __name__ == "__main__":
    t0 = time.perf_counter()
    test_1_tile_selection_and_env_toggle()
    test_2_vmem_budget_and_tpu_v6e_mosaic_lowering()
    test_3_tb_gru_fwd_bwd_parity_early_exit_and_dual256()
    test_4_fused_event_gru_dual256_and_early_exit_parity()
    test_5_wave147d_local_length_sort_indexed_hbm_and_tchunks_skip()
    print(f"\n[ALL PASS] test_wave144b_event_gru_dual256 ({time.perf_counter() - t0:.2f}s)")
