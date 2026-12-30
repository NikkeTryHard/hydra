from __future__ import annotations

try:
    from _wave148d_gru_stem_fused_env import (
        _ENV_SETUP_DONE,
        _JIT_CACHE,
        _REPO_ROOT,
        _TPU_PKG_ROOT,
    )
except ModuleNotFoundError:
    from tests._wave148d_gru_stem_fused_env import (
        _ENV_SETUP_DONE,
        _JIT_CACHE,
        _REPO_ROOT,
        _TPU_PKG_ROOT,
    )


try:
    from _wave148d_gru_stem_fused_lib import (
        SEQ_LEN,
        TOK_META_ROWS,
        TOK_TILE_U32_COLS,
        AbstractMesh,
        Any,
        AxisType,
        Path,
        V72ModelConfig,
        contextlib,
        estimate_event_gru_stem_packed_vmem_mib,
        event_gru_forward,
        event_gru_fused_vmem,
        event_gru_stem_packed_vmem,
        export,
        fused_mod,
        io,
        jax,
        jax_mesh,
        jnp,
        lax,
        np,
        os,
        pltpu,
        re,
        stem_pack_3g_packed_vmem,
        supports_event_gru_stem_packed,
        sys,
        time,
        unpack_tok_pub_packed_jax,
    )
except ModuleNotFoundError:
    from tests._wave148d_gru_stem_fused_lib import (
        SEQ_LEN,
        TOK_META_ROWS,
        TOK_TILE_U32_COLS,
        AbstractMesh,
        Any,
        AxisType,
        Path,
        V72ModelConfig,
        contextlib,
        estimate_event_gru_stem_packed_vmem_mib,
        event_gru_forward,
        event_gru_fused_vmem,
        event_gru_stem_packed_vmem,
        export,
        fused_mod,
        io,
        jax,
        jax_mesh,
        jnp,
        lax,
        np,
        os,
        pltpu,
        re,
        stem_pack_3g_packed_vmem,
        supports_event_gru_stem_packed,
        sys,
        time,
        unpack_tok_pub_packed_jax,
    )


__all__ = [
    "SEQ_LEN",
    "TOK_META_ROWS",
    "TOK_TILE_U32_COLS",
    "_ENV_SETUP_DONE",
    "_JIT_CACHE",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "AbstractMesh",
    "Any",
    "AxisType",
    "Path",
    "V72ModelConfig",
    "_assert_clean_mosaic_mlir",
    "_bf16_ste",
    "_compute_vmem_mib",
    "_cos_sim",
    "_detect_races_enabled",
    "_f32",
    "_full_cpu_enabled",
    "_make_events",
    "_make_params",
    "_pallas_stem_ref_enabled",
    "_phys_bytes",
    "_rel_l2",
    "_walk_pallas_calls",
    "contextlib",
    "estimate_event_gru_stem_packed_vmem_mib",
    "event_gru_forward",
    "event_gru_fused_vmem",
    "event_gru_stem_packed_vmem",
    "export",
    "fused_mod",
    "io",
    "jax",
    "jax_mesh",
    "jnp",
    "lax",
    "np",
    "os",
    "pltpu",
    "re",
    "stem_pack_3g_packed_vmem",
    "supports_event_gru_stem_packed",
    "sys",
    "time",
    "unpack_tok_pub_packed_jax",
]


def _detect_races_enabled() -> bool:
    return os.environ.get("WAVE148D_DETECT_RACES", "0").strip().lower() in ("1", "true", "yes")


def _pallas_stem_ref_enabled() -> bool:
    return os.environ.get("WAVE148D_PALLAS_REF", "0").strip().lower() in ("1", "true", "yes")


def _full_cpu_enabled() -> bool:
    return os.environ.get("WAVE148D_FULL_CPU", "0").strip().lower() in ("1", "true", "yes")


def _f32(x: jax.Array) -> jax.Array:
    return x.astype(jnp.float32)


def _bf16_ste(x: jax.Array) -> jax.Array:
    """Quantize to bf16 in FWD (matching VMEM/MXU casts) with exact f32 identity VJP."""
    xf = x.astype(jnp.float32)
    return xf + lax.stop_gradient(xf.astype(jnp.bfloat16).astype(jnp.float32) - xf)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.linalg.norm(af - bf) / (np.linalg.norm(bf) + 1e-8))


def _phys_bytes(shape: tuple[int, ...], elem_bytes: int) -> int:
    if len(shape) == 1:
        return 8 * (((shape[0] + 127) // 128) * 128) * elem_bytes
    lead = 1
    for d in shape[:-2]:
        lead *= d
    r = ((shape[-2] + 7) // 8) * 8
    c = ((shape[-1] + 127) // 128) * 128
    return lead * r * c * elem_bytes


def _walk_pallas_calls(closed_jaxpr: Any) -> list[Any]:
    found: list[Any] = []

    def _visit(jaxpr: Any) -> None:
        for eq in jaxpr.eqns:
            if eq.primitive.name == "pallas_call":
                found.append(eq)
            for v in eq.params.values():
                if hasattr(v, "jaxpr") and hasattr(v.jaxpr, "eqns"):
                    _visit(v.jaxpr)
                elif hasattr(v, "eqns"):
                    _visit(v)
                elif isinstance(v, (tuple, list)):
                    for item in v:
                        if hasattr(item, "jaxpr") and hasattr(item.jaxpr, "eqns"):
                            _visit(item.jaxpr)
                        elif hasattr(item, "eqns"):
                            _visit(item)

    _visit(closed_jaxpr.jaxpr)
    return found


def _compute_vmem_mib(eqn: Any) -> dict[str, Any]:
    gm = eqn.params["grid_mapping"]
    cp = eqn.params.get("compiler_params")
    name = eqn.params.get("name", "<unnamed>")
    jaxpr = eqn.params["jaxpr"]

    def _is_non_vmem(aval: Any) -> bool:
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

    n_in = int(gm.num_inputs)
    n_out = int(gm.num_outputs)
    n_s = int(gm.num_index_operands)
    avals = [v.aval for v in jaxpr.invars[n_s:]]
    in_avals = avals[:n_in]
    out_avals = avals[n_in : n_in + n_out]
    scr_avals = avals[n_in + n_out :]

    total_phys = 0
    total_log = 0
    for idx, aval in enumerate(in_avals):
        if not _is_non_vmem(aval):
            sh = tuple(int(d) for d in aval.shape)
            eb = int(aval.dtype.itemsize)
            mult = 2 if _is_grid_varying(gm.block_mappings[idx]) else 1
            total_phys += mult * _phys_bytes(sh, eb)
            total_log += mult * int(np.prod(sh)) * eb
    for idx, aval in enumerate(out_avals):
        if not _is_non_vmem(aval):
            sh = tuple(int(d) for d in aval.shape)
            eb = int(aval.dtype.itemsize)
            mult = 2 if _is_grid_varying(gm.block_mappings[n_in + idx]) else 1
            total_phys += mult * _phys_bytes(sh, eb)
            total_log += mult * int(np.prod(sh)) * eb
    for aval in scr_avals:
        if not _is_non_vmem(aval):
            sh = tuple(int(d) for d in aval.shape)
            eb = int(aval.dtype.itemsize)
            total_phys += _phys_bytes(sh, eb)
            total_log += int(np.prod(sh)) * eb
    mib = float(1024 * 1024)
    limit_b = getattr(cp, "vmem_limit_bytes", None)
    return {
        "name": name,
        "physical_mib": total_phys / mib,
        "logical_mib": total_log / mib,
        "limit_mib": (float(limit_b) / mib) if limit_b is not None else 0.0,
    }


def _assert_clean_mosaic_mlir(label: str, mlir_text: str) -> int:
    assert "func.func" in mlir_text, f"{label}: missing Mosaic func.func"
    assert "vector.gather" not in mlir_text, f"{label}: unexpected vector.gather"
    assert "vector.scatter" not in mlir_text, f"{label}: unexpected vector.scatter"
    for ln in mlir_text.splitlines():
        if "tpu.matmul" in ln:
            ts = re.findall(r"vector<[^>]+>", ln)
            assert ("f32>" not in ts[0]) and ("f32>" not in ts[1]), (
                f"{label}: mixed F32xBF16 matmul: {ln.strip()}"
            )
        m_op = re.search(r"=\s*([a-z0-9_]+\.[a-z0-9_]+)\b", ln)
        if m_op is not None:
            op = m_op.group(1)
            if "i1>" in ln and any(k in op for k in ("shape_cast", "extract", "concatenate")):
                raise AssertionError(f"{label}: illegal i1 op ({op}): {ln.strip()}")
            if (
                "i1>" in ln
                and op == "vector.broadcast"
                and ("x1xi1>" not in ln and "<1x" not in ln)
            ):
                raise AssertionError(f"{label}: illegal non-2D i1 broadcast: {ln.strip()}")
    return len(re.findall(r"\btpu\.transpose\b", mlir_text))


def _make_params(
    rng: np.random.Generator,
    W: int,
    *,
    k_pub: int = 128,
    k_priv: int = 0,
    k_ext: int = 0,
    retro_residual: bool = False,
    param_dtype: Any = jnp.float32,
) -> dict[str, jax.Array]:
    p: dict[str, jax.Array] = {
        "event_gru.emb_table": jnp.asarray(rng.normal(0.0, 0.2, (66, 128)), dtype=param_dtype),
        "event_gru.dw1_w": jnp.asarray(rng.normal(0.0, 0.2, (5, 128)), dtype=param_dtype),
        "event_gru.dw1_b": jnp.asarray(rng.normal(0.0, 0.1, (128,)), dtype=param_dtype),
        "event_gru.dw2_w": jnp.asarray(rng.normal(0.0, 0.2, (5, 128)), dtype=param_dtype),
        "event_gru.dw2_b": jnp.asarray(rng.normal(0.0, 0.1, (128,)), dtype=param_dtype),
        "event_gru.gru_wx": jnp.asarray(rng.normal(0.0, 0.15, (128, 384)), dtype=param_dtype),
        "event_gru.gru_wh": jnp.asarray(rng.normal(0.0, 0.15, (128, 384)), dtype=param_dtype),
        "event_gru.gru_bx": jnp.asarray(rng.normal(0.0, 0.1, (384,)), dtype=param_dtype),
        "event_gru.gru_bh": jnp.asarray(rng.normal(0.0, 0.1, (384,)), dtype=param_dtype),
        "event_gru.w_out_proj": jnp.asarray(rng.normal(0.0, 0.15, (W, 256)), dtype=param_dtype),
        "stem.w": jnp.asarray(rng.normal(0.0, 0.15, (W, k_pub + k_priv)), dtype=param_dtype),
        "stem.pos_emb": jnp.asarray(rng.normal(0.0, 0.1, (SEQ_LEN, W)), dtype=param_dtype),
        "stem.gamma": jnp.asarray(rng.uniform(0.8, 1.2, (W,)), dtype=param_dtype),
    }
    if retro_residual:
        p["event_gru.retro_alpha"] = jnp.asarray(rng.normal(0.0, 0.2, (128,)), dtype=param_dtype)
        p["event_gru.w_censor"] = jnp.asarray(rng.normal(0.0, 0.15, (W,)), dtype=param_dtype)
    if k_ext > 0:
        p["stem.w_ext"] = jnp.asarray(rng.normal(0.0, 0.15, (W, k_ext)), dtype=param_dtype)
    return p


def _make_events(
    rng: np.random.Generator, B: int, T: int, lens: np.ndarray
) -> tuple[jax.Array, jax.Array]:
    """Pack exact `_pack_scatter_meta_n` bitfield layout: `rel_seat | (kind << 2) | (tile37 << 6)`."""
    rel_seat = rng.integers(0, 4, size=(B, T), dtype=np.uint32)
    # Include kinds 1..8 (regular) AND 9 (DoraReveal, skips seat tokens 34..37)
    kind = rng.integers(1, 10, size=(B, T), dtype=np.uint32)
    # Include tiles 0..33 (regular), 34..36 (red fives -> faces 4/13/22), and 37 (no tile -> -1)
    tile37 = rng.integers(0, 38, size=(B, T), dtype=np.uint32)
    flags = rng.integers(0, 16, size=(B, T), dtype=np.uint32)
    ev = rel_seat | (kind << 2) | (tile37 << 6) | (flags << 12)
    t_idx = np.arange(T, dtype=np.int32)[None, :]
    ev = np.where(t_idx < lens[:, None], ev, np.uint32(0))
    return jnp.asarray(ev, dtype=jnp.uint32), jnp.asarray(lens, dtype=jnp.int32)
