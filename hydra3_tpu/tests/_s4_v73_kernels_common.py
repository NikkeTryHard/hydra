from __future__ import annotations

try:
    from _s4_v73_kernels_env import _ENV_SETUP_DONE
except ModuleNotFoundError:
    from tests._s4_v73_kernels_env import _ENV_SETUP_DONE


try:
    from _s4_v73_kernels_lib import (
        SEQ_LEN,
        Any,
        V72ModelConfig,
        _bf16,
        _decode_edit_desc,
        _f32,
        contextlib,
        edit_scorer_all_k_vmem,
        edit_scorer_chosen_vmem,
        egv,
        esv,
        event_gru_fused_vmem,
        export,
        io,
        jax,
        jax_mesh,
        jnp,
        lax,
        make_event_gru_fused_vmem_op,
        math,
        np,
        os,
        pl,
        re,
        stem_pack_3g_vmem,
        time,
    )
except ModuleNotFoundError:
    from tests._s4_v73_kernels_lib import (
        SEQ_LEN,
        Any,
        V72ModelConfig,
        _bf16,
        _decode_edit_desc,
        _f32,
        contextlib,
        edit_scorer_all_k_vmem,
        edit_scorer_chosen_vmem,
        egv,
        esv,
        event_gru_fused_vmem,
        export,
        io,
        jax,
        jax_mesh,
        jnp,
        lax,
        make_event_gru_fused_vmem_op,
        math,
        np,
        os,
        pl,
        re,
        stem_pack_3g_vmem,
        time,
    )


__all__ = [
    "SEQ_LEN",
    "_ENV_SETUP_DONE",
    "Any",
    "V72ModelConfig",
    "_assert_clean_mosaic_mlir",
    "_bf16",
    "_chi_geom_one_hot_ref",
    "_compute_vmem_logical_and_physical",
    "_decode_edit_desc",
    "_export_and_audit_mosaic",
    "_f32",
    "_make_event_gru_params",
    "_make_packed_events",
    "_make_tiny_cfg",
    "_make_v73_edit_batch",
    "_make_v73_scorer_params",
    "_max_abs",
    "_pack_enc_3g_sb",
    "_rel",
    "_unpack_enc_3g_sb",
    "_walk_pallas_calls",
    "contextlib",
    "edit_scorer_all_k_vmem",
    "edit_scorer_chosen_vmem",
    "egv",
    "esv",
    "event_gru_fused_vmem",
    "export",
    "io",
    "jax",
    "jax_mesh",
    "jnp",
    "lax",
    "make_event_gru_fused_vmem_op",
    "math",
    "np",
    "os",
    "pl",
    "re",
    "stem_pack_3g_vmem",
    "time",
]


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(_f32(a) - _f32(b))))


def _rel(a: jax.Array, b: jax.Array) -> float:
    af, bf = _f32(a), _f32(b)
    return float(jnp.linalg.norm(af - bf) / jnp.maximum(jnp.linalg.norm(af), 1.0e-8))


def _make_tiny_cfg(W: int = 128, *, is_priv: bool = False) -> V72ModelConfig:
    return V72ModelConfig(
        width=W,
        depth=2,
        heads=4,
        ff_dim=W * 2,
        is_priv_qcritic=is_priv,
        enable_dist_q_rank4=is_priv,
    )


def _pack_enc_3g_sb(enc: jax.Array, *, align_sb: int = 2) -> tuple[jax.Array, int]:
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
    sb = jnp.pad(
        sb, ((0, 0), (0, 128 - 3 * SEQ_LEN), (0, 0)), constant_values=jnp.asarray(0.0, enc.dtype)
    )
    return sb, n_sb


def _unpack_enc_3g_sb(enc_sb: jax.Array, B: int) -> jax.Array:
    n_sb, _, W = enc_sb.shape
    return enc_sb[:, : 3 * SEQ_LEN, :].reshape(n_sb * 3, SEQ_LEN, W)[:B]


def _make_v73_scorer_params(
    W: int, *, is_priv: bool, seed: int, zero_init_v73: bool = False
) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)

    def _rn(shape: tuple[int, ...], scale: float = 0.08) -> jax.Array:
        return jnp.asarray(rng.normal(0.0, scale, shape).astype(np.float32))

    p: dict[str, jax.Array] = {
        "scorer.w_tile_prim": _rn((W, W)),
        "scorer.w_tile_edit": _rn((W, W)),
        "scorer.w_seat": _rn((W, W)),
        "scorer.w_glob": _rn((W, W)),
        "scorer.w_mid": _rn((W, W)),
        "scorer.b_mid": _rn((W,), 0.1),
        "scorer.b": _rn((W,), 0.1),
        "scorer.null_prim": _rn((W,), 0.1),
        "scorer.null_seat": _rn((W,), 0.1),
        "scorer.kind_emb": _rn((13, W), 0.1),
        "scorer.scal_emb": _rn((14, W), 0.1),
        "scorer.edit_cnt_emb": _rn((4, W), 0.1),
        "scorer.edit_red_emb": _rn((W,), 0.1),
        "scorer.w_out": _rn((W,), 0.1),
        "scorer.b_out": _rn((1,), 0.05),
    }
    if is_priv:
        p["scorer.w_q_rank4"] = _rn((4, W), 0.1)
        p["scorer.b_q_rank4"] = _rn((4,), 0.05)
    if zero_init_v73:
        p["scorer.w_hero_seat"] = jnp.zeros((W, W), dtype=jnp.float32)
        p["scorer.chi_geom_emb"] = jnp.zeros((3, W), dtype=jnp.float32)
        p["scorer.w_cand_feat"] = jnp.zeros((W, 16), dtype=jnp.float32)
    else:
        p["scorer.w_hero_seat"] = _rn((W, W))
        p["scorer.chi_geom_emb"] = _rn((3, W), 0.12)
        p["scorer.w_cand_feat"] = _rn((W, 16), 0.12)
    return p


def _chi_geom_one_hot_ref(r: jax.Array) -> jax.Array:
    """Self-contained pure-JAX Chi-L/M/R `[..., 3]` indicator matching Blueprint Section 1.4."""
    raw_kind = r[..., 1]
    kind = jnp.where(raw_kind < 0, 0, jnp.minimum(raw_kind, 12))
    pri = r[..., 3]
    pri_ok = (pri >= 0) & (pri < 34)
    rf0 = r[..., 7]
    rf1 = r[..., 8]
    ro0 = (rf0 >= 0) & (rf0 < 34)
    ro1 = (rf1 >= 0) & (rf1 < 34)
    is_chi = (kind == 4) & pri_ok & ro0 & ro1
    lo_r = jnp.minimum(rf0, rf1)
    hi_r = jnp.maximum(rf0, rf1)
    chi_l = is_chi & (lo_r == pri + 1) & (hi_r == pri + 2)
    chi_m = is_chi & (lo_r == pri - 1) & (hi_r == pri + 1)
    chi_r = is_chi & (lo_r == pri - 2) & (hi_r == pri - 1)
    return jnp.stack([chi_l, chi_m, chi_r], axis=-1).astype(jnp.float32)


def _make_v73_edit_batch(
    rng: np.random.Generator, B: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Generate descriptors covering Chi-L/M/R, synthetic src==0, Pon, Ankan, Pass, lc=0/1/32."""
    lcs = rng.integers(1, 18, size=B, dtype=np.int32)
    lcs[0] = 12
    if B > 1:
        lcs[1] = 0
    if B > 2:
        lcs[2] = 1
    if B > 3:
        lcs[3] = 32
    desc_bk = np.full((B, 32, 16), -1, dtype=np.int8)
    for b in range(B):
        for k in range(int(lcs[b])):
            row = np.full((16,), -1, dtype=np.int8)
            row[0] = np.int8(k)
            row[1] = np.int8(rng.integers(0, 13))
            row[2] = np.int8(rng.integers(-1, 4))
            row[3] = np.int8(rng.integers(-1, 34))
            row[4:7] = rng.integers(0, 2, size=3, dtype=np.int8)
            n_rem = int(rng.integers(0, 5))
            for r in range(n_rem):
                row[7 + r] = np.int8(rng.integers(0, 34)) if r < 2 else row[7]
                row[11 + r] = np.int8(rng.integers(0, 2))
            row[15] = np.int8(rng.integers(0, 2))
            desc_bk[b, k] = row

    edge_rows = [
        # Chi-L (pri=2, rf0=3, rf1=4)
        [0, 4, 3, 2, 0, 0, 0, 3, 4, -1, -1, 0, 0, 0, 0, 0],
        # Chi-L reversed (pri=2, rf0=4, rf1=3)
        [1, 4, 3, 2, 0, 0, 0, 4, 3, -1, -1, 0, 1, 0, 0, 0],
        # Chi-M (pri=5, rf0=4, rf1=6) + synthetic src==0 collision stress!
        [2, 4, 0, 5, 1, 0, 1, 4, 6, -1, -1, 1, 0, 0, 0, 1],
        # Chi-R (pri=8, rf0=6, rf1=7)
        [3, 4, 3, 8, 0, 1, 0, 6, 7, -1, -1, 0, 0, 0, 0, 0],
        # Non-Chi kind=5 with Chi-like rf0/rf1 (must NOT activate chi_geom!)
        [4, 5, 2, 5, 0, 0, 0, 4, 6, -1, -1, 0, 0, 0, 0, 0],
        # Pon with synthetic src==0 (tests d_seat[0] + d_hero exact sum!)
        [5, 5, 0, 13, 1, 0, 1, 13, 13, -1, -1, 0, 1, 0, 0, 1],
        # Ankan (4 identical removals)
        [6, 7, -1, 22, 0, 1, 0, 22, 22, 22, 22, 0, 0, 0, 1, 0],
        # Pass (null pri, null src)
        [7, 0, -1, -1, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0],
    ]
    for k, rv in enumerate(edge_rows):
        desc_bk[0, k] = np.asarray(rv, dtype=np.int8)
        if B > 3:
            desc_bk[3, k] = np.asarray(rv, dtype=np.int8)

    cand_feat = rng.normal(0.0, 0.7, (B, 32, 16)).astype(np.float32)
    return jnp.asarray(desc_bk), jnp.asarray(lcs), jnp.asarray(cand_feat)


def _make_event_gru_params(W: int, seed: int) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)

    def _rn(shape: tuple[int, ...], scale: float = 0.08) -> jax.Array:
        return jnp.asarray(rng.normal(0.0, scale, shape).astype(np.float32))

    return {
        "event_gru.emb_table": _rn((66, 128)),
        "event_gru.dw1_w": _rn((5, 128), 0.12),
        "event_gru.dw1_b": _rn((128,), 0.05),
        "event_gru.dw2_w": _rn((5, 128), 0.12),
        "event_gru.dw2_b": _rn((128,), 0.05),
        "event_gru.gru_wx": _rn((128, 384)),
        "event_gru.gru_wh": _rn((128, 384)),
        "event_gru.gru_bx": _rn((384,), 0.05),
        "event_gru.gru_bh": _rn((384,), 0.05),
        "event_gru.w_out_proj": _rn((W, 256)),
    }


def _make_packed_events(
    rng: np.random.Generator, B: int, T: int, lens_arr: np.ndarray
) -> jax.Array:
    ev = np.zeros((B, T), dtype=np.uint32)
    for b in range(B):
        n = int(lens_arr[b])
        for t in range(n):
            seat = int(rng.integers(0, 4))
            kind = int(rng.integers(1, 10))  # 1..9 incl. Chi=3 and DoraReveal=9
            tile37 = int(rng.integers(0, 37))
            post_rii = int(rng.integers(0, 2))
            turn_b = int(rng.integers(0, 8))
            meld_lo = int(rng.integers(0, 25)) if kind == 3 else 0
            ev[b, t] = np.uint32(
                seat
                | (kind << 2)
                | (tile37 << 6)
                | (post_rii << 12)
                | (turn_b << 13)
                | (meld_lo << 16)
            )
    return jnp.asarray(ev)


def _walk_pallas_calls(closed_jaxpr: Any) -> list[Any]:
    out: list[Any] = []

    def _visit(jxr: Any) -> None:
        for e in jxr.eqns:
            if e.primitive.name == "pallas_call":
                out.append(e)
            for v in e.params.values():
                if hasattr(v, "eqns"):
                    _visit(v)
                elif hasattr(v, "jaxpr") and hasattr(v.jaxpr, "eqns"):
                    _visit(v.jaxpr)

    _visit(closed_jaxpr.jaxpr if hasattr(closed_jaxpr, "jaxpr") else closed_jaxpr)
    return out


def _compute_vmem_logical_and_physical(eqn: Any) -> dict[str, Any]:
    """Compute both logical AND physical `(8, 128)`-tiled VMEM bytes from a traced `pallas_call`."""
    gm = eqn.params["grid_mapping"]
    cp = eqn.params["compiler_params"]
    name = eqn.params.get("name") or "<unnamed>"
    n_grid = len(gm.grid)
    n_in = gm.num_inputs
    n_out = gm.num_outputs
    n_scratch = gm.num_scratch_operands

    def _bytes_pair(aval: Any) -> tuple[int, int]:
        if not hasattr(aval, "shape") or not hasattr(aval, "dtype"):
            return 0, 0
        try:
            bpe = int(np.dtype(aval.dtype).itemsize)
        except TypeError:
            return 0, 0
        shape = tuple(int(d) for d in aval.shape)
        logical = int(math.prod(shape)) * bpe
        if len(shape) >= 2:
            p_rows = ((shape[-2] + 7) // 8) * 8
            p_cols = ((shape[-1] + 127) // 128) * 128
            lead = int(math.prod(shape[:-2])) if len(shape) > 2 else 1
            physical = lead * p_rows * p_cols * bpe
        else:
            physical = logical
        return logical, physical

    def _is_grid_varying(bm: Any) -> bool:
        if n_grid == 0 or bm.index_map_jaxpr is None:
            return False
        ij = bm.index_map_jaxpr.jaxpr
        grid_ids = {id(v) for v in ij.invars[:n_grid]}
        used_ids = {id(v) for v in ij.outvars}
        for e in ij.eqns:
            used_ids.update(id(v) for v in e.invars)
        return bool(grid_ids & used_ids)

    def _is_hbm(aval: Any) -> bool:
        ms = getattr(aval, "memory_space", None)
        return ms is not None and "HBM" in str(ms).upper()

    n_pref = getattr(gm, "num_index_operands", 0)
    inner_invars = eqn.params["jaxpr"].invars
    in_avals = [v.aval for v in inner_invars[n_pref : n_pref + n_in]]
    out_avals = [v.aval for v in inner_invars[n_pref + n_in : n_pref + n_in + n_out]]
    scr_avals = [
        v.aval for v in inner_invars[n_pref + n_in + n_out : n_pref + n_in + n_out + n_scratch]
    ]

    log_tot = 0
    phy_tot = 0
    for idx, aval in enumerate(in_avals):
        if _is_hbm(aval):
            continue
        mult = 2 if _is_grid_varying(gm.block_mappings[idx]) else 1
        lb, pb = _bytes_pair(aval)
        log_tot += lb * mult
        phy_tot += pb * mult
    for idx, aval in enumerate(out_avals):
        if _is_hbm(aval):
            continue
        mult = 2 if _is_grid_varying(gm.block_mappings[n_in + idx]) else 1
        lb, pb = _bytes_pair(aval)
        log_tot += lb * mult
        phy_tot += pb * mult
    for aval in scr_avals:
        if _is_hbm(aval):
            continue
        lb, pb = _bytes_pair(aval)
        log_tot += lb
        phy_tot += pb

    mib = 1024.0 * 1024.0
    limit_b = getattr(cp, "vmem_limit_bytes", None)
    return {
        "name": name,
        "logical_mib": log_tot / mib,
        "physical_mib": phy_tot / mib,
        "limit_mib": (limit_b / mib) if limit_b is not None else None,
    }


def _export_and_audit_mosaic(fn: Any, *specs: Any) -> tuple[str, dict[str, str]]:
    """Lower via offline `jax.export(..., platforms=('tpu',))` on `TPU v6 lite` and capture Mosaic MLIR."""
    dev = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev
    )
    orig_pc = pl.pallas_call
    buf = io.StringIO()
    try:

        def _dbg_pc(*args: Any, **kwargs: Any) -> Any:
            kwargs["debug"] = True
            return orig_pc(*args, **kwargs)

        pl.pallas_call = _dbg_pc
        esv._ALL_K_CORE_CACHE.clear()
        esv._ALL_K_SB_CORE_CACHE.clear()
        esv._CHOSEN_CORE_CACHE.clear()
        esv._CHOSEN_SB_CORE_CACHE.clear()
        egv._CACHED_FUSED_OPS.clear()
        with contextlib.redirect_stdout(buf), jax.sharding.use_abstract_mesh(mesh):
            exp = export.export(jax.jit(fn), platforms=("tpu",))(*specs)
            hlo_text = exp.mlir_module()
    finally:
        pl.pallas_call = orig_pc
        esv._ALL_K_CORE_CACHE.clear()
        esv._ALL_K_SB_CORE_CACHE.clear()
        esv._CHOSEN_CORE_CACHE.clear()
        esv._CHOSEN_SB_CORE_CACHE.clear()
        egv._CACHED_FUSED_OPS.clear()

    mods: dict[str, str] = {}
    parts = buf.getvalue().split("The Mosaic module for pallas_call ")
    for p in parts[1:]:
        hdr = p.splitlines()[0].split(" at ")[0].strip()
        mlines = []
        for ln in p.splitlines()[1:]:
            if ln.startswith("The kernel jaxpr"):
                break
            mlines.append(ln)
        mods[hdr] = "\n".join(mlines)
    return hlo_text, mods


def _assert_clean_mosaic_mlir(name: str, mlir_text: str, *, allow_scf_for: bool) -> None:
    mlines = mlir_text.splitlines()
    for ln in mlines:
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
    if not allow_scf_for:
        assert not re.search(r"\bscf\.for\b", mlir_text), f"{name}: unexpected scf.for fence!"
