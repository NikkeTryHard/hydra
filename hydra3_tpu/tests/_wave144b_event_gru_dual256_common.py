from __future__ import annotations

try:
    from _wave144b_event_gru_dual256_env import _ENV_SETUP_DONE
except ModuleNotFoundError:
    from tests._wave144b_event_gru_dual256_env import _ENV_SETUP_DONE


try:
    from _wave144b_event_gru_dual256_lib import (
        AbstractMesh,
        Any,
        AxisType,
        V72ModelConfig,
        _choose_bt,
        _choose_fused_bt,
        _choose_tb_bt,
        contextlib,
        egv,
        event_gru_forward,
        event_gru_fused_vmem,
        export,
        init_model_params,
        io,
        jax,
        jax_mesh,
        jnp,
        lax,
        make_event_gru_fused_vmem_op,
        make_event_gru_vmem_tb_op,
        np,
        os,
        pl,
        pltpu,
        re,
        time,
    )
except ModuleNotFoundError:
    from tests._wave144b_event_gru_dual256_lib import (
        AbstractMesh,
        Any,
        AxisType,
        V72ModelConfig,
        _choose_bt,
        _choose_fused_bt,
        _choose_tb_bt,
        contextlib,
        egv,
        event_gru_forward,
        event_gru_fused_vmem,
        export,
        init_model_params,
        io,
        jax,
        jax_mesh,
        jnp,
        lax,
        make_event_gru_fused_vmem_op,
        make_event_gru_vmem_tb_op,
        np,
        os,
        pl,
        pltpu,
        re,
        time,
    )


__all__ = [
    "_ENV_SETUP_DONE",
    "AbstractMesh",
    "Any",
    "AxisType",
    "V72ModelConfig",
    "_assert_clean_mosaic_mlir",
    "_choose_bt",
    "_choose_fused_bt",
    "_choose_tb_bt",
    "_compute_vmem_mib",
    "_f32",
    "_gru_tb_ref",
    "_make_lens_with_max",
    "_make_rich_events",
    "_max_abs",
    "_rel",
    "_walk_pallas_calls",
    "contextlib",
    "egv",
    "event_gru_forward",
    "event_gru_fused_vmem",
    "export",
    "init_model_params",
    "io",
    "jax",
    "jax_mesh",
    "jnp",
    "lax",
    "make_event_gru_fused_vmem_op",
    "make_event_gru_vmem_tb_op",
    "np",
    "os",
    "pl",
    "pltpu",
    "re",
    "time",
]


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
