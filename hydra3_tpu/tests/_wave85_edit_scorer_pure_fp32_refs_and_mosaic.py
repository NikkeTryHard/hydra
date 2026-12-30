from __future__ import annotations

try:
    from _wave85_edit_scorer_common import (
        Counter,
        V72ModelConfig,
        _decode_edit_desc,
        _f32,
        contextlib,
        esv,
        export,
        io,
        jax,
        jax_mesh,
        jnp,
        lax,
        pl,
        re,
        time,
    )
except ModuleNotFoundError:
    from tests._wave85_edit_scorer_common import (
        Counter,
        V72ModelConfig,
        _decode_edit_desc,
        _f32,
        contextlib,
        esv,
        export,
        io,
        jax,
        jax_mesh,
        jnp,
        lax,
        pl,
        re,
        time,
    )


def _ref_all_k_pure_fp32(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    encoded: jax.Array,
    desc_bk: jax.Array,
    legal_counts: jax.Array,
    *,
    emit_regret_head: bool = False,
    return_q_rank4: bool | None = None,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    tiles = _f32(encoded[:, 0:34, :])
    seats = _f32(encoded[:, 34:38, :])
    glob = _f32(encoded[:, 38, :])
    tp = lax.dot_general(
        tiles,
        _f32(params["scorer.w_tile_prim"]),
        (((2,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    )
    te = lax.dot_general(
        tiles,
        _f32(params["scorer.w_tile_edit"]),
        (((2,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    )
    sp = lax.dot_general(
        seats,
        _f32(params["scorer.w_seat"]),
        (((2,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    )
    gp = lax.dot_general(
        glob,
        _f32(params["scorer.w_glob"]),
        (((1,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    )

    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
    valid_bk = slot_k < jnp.clip(legal_counts.astype(jnp.int32), 0, 32)[:, None]
    w_shared, pri_safe, pri_ok, src_safe, src_ok, rem_f_safe, is_first, _ = _decode_edit_desc(
        desc_bk.astype(jnp.int32)
    )
    shared_tbl = jnp.concatenate(
        [
            _f32(params["scorer.b"])[None, :],
            _f32(params["scorer.null_prim"])[None, :],
            _f32(params["scorer.null_seat"])[None, :],
            _f32(params["scorer.kind_emb"]),
            _f32(params["scorer.scal_emb"]),
            _f32(params["scorer.edit_cnt_emb"]),
            _f32(params["scorer.edit_red_emb"])[None, :],
        ],
        axis=0,
    )
    vf = valid_bk[..., None].astype(jnp.float32)
    m_pri = jax.nn.one_hot(pri_safe, 34, dtype=jnp.float32) * (valid_bk & pri_ok)[..., None].astype(
        jnp.float32
    )
    m_ed = jnp.sum(
        jax.nn.one_hot(rem_f_safe[:, :, :2], 34, dtype=jnp.float32)
        * (valid_bk[:, :, None] & is_first[:, :, :2])[..., None].astype(jnp.float32),
        axis=2,
    )
    m_src = jax.nn.one_hot(src_safe, 4, dtype=jnp.float32) * (valid_bk & src_ok)[..., None].astype(
        jnp.float32
    )
    state_73 = jnp.concatenate([tp, te, sp, gp[:, None, :]], axis=1)
    M_all = jnp.concatenate([m_pri, m_ed, m_src, vf], axis=-1)
    s_state = lax.dot_general(
        M_all, state_73, (((2,), (1,)), ((0,), (0,))), precision=lax.Precision.HIGHEST
    )
    s_shared = lax.dot_general(
        w_shared * vf, shared_tbl, (((2,), (0,)), ((), ())), precision=lax.Precision.HIGHEST
    )
    a_bk = s_state + s_shared
    h1 = jax.nn.silu(a_bk)
    v = (
        lax.dot_general(
            h1,
            _f32(params["scorer.w_mid"]),
            (((2,), (1,)), ((), ())),
            precision=lax.Precision.HIGHEST,
        )
        + _f32(params["scorer.b_mid"])
        + h1
    )
    h2 = jax.nn.silu(v)

    has_q4 = "scorer.w_q_rank4" in params
    use_q4 = (
        (cfg.is_priv_qcritic and cfg.enable_dist_q_rank4 and has_q4)
        if return_q_rank4 is None
        else (return_q_rank4 and has_q4)
    )
    vf2 = valid_bk.astype(jnp.float32)
    if use_q4:
        q_rk4 = (
            lax.dot_general(
                h2,
                _f32(params["scorer.w_q_rank4"]),
                (((2,), (1,)), ((), ())),
                precision=lax.Precision.HIGHEST,
            )
            + _f32(params["scorer.b_q_rank4"])
        ) * vf2[..., None]
        u4_vec = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32)
        logits = jnp.sum(jax.nn.softmax(q_rk4, axis=-1) * u4_vec, axis=-1) * vf2
        reg = None
        if emit_regret_head:
            reg = (
                lax.dot_general(
                    h2,
                    _f32(params["scorer.w_out"])[None, :],
                    (((2,), (1,)), ((), ())),
                    precision=lax.Precision.HIGHEST,
                )[..., 0]
                + _f32(params["scorer.b_out"])[0]
            ) * vf2
        return logits, q_rk4, reg
    raw = (
        lax.dot_general(
            h2,
            _f32(params["scorer.w_out"])[None, :],
            (((2,), (1,)), ((), ())),
            precision=lax.Precision.HIGHEST,
        )[..., 0]
        + _f32(params["scorer.b_out"])[0]
    )
    cap = 0.0 if cfg.is_priv_qcritic else cfg.logit_softcap
    logits = (cap * jnp.tanh(raw / cap) if cap > 0.0 else raw) * vf2
    return logits, None, None


def _ref_chosen_pure_fp32(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    encoded: jax.Array,
    chosen_desc: jax.Array,
    *,
    emit_regret_head: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    tiles = _f32(encoded[:, 0:34, :])
    seats = _f32(encoded[:, 34:38, :])
    glob = _f32(encoded[:, 38, :])
    w_shared, pri_safe, pri_ok, src_safe, src_ok, rem_f_safe, is_first, _ = _decode_edit_desc(
        chosen_desc.astype(jnp.int32)
    )
    shared_tbl = jnp.concatenate(
        [
            _f32(params["scorer.b"])[None, :],
            _f32(params["scorer.null_prim"])[None, :],
            _f32(params["scorer.null_seat"])[None, :],
            _f32(params["scorer.kind_emb"]),
            _f32(params["scorer.scal_emb"]),
            _f32(params["scorer.edit_cnt_emb"]),
            _f32(params["scorer.edit_red_emb"])[None, :],
        ],
        axis=0,
    )
    oh_pri = jax.nn.one_hot(pri_safe, 34, dtype=jnp.float32) * pri_ok[:, None].astype(jnp.float32)
    t_pri = jnp.einsum("bt,btw->bw", oh_pri, tiles, precision=lax.Precision.HIGHEST)
    p_pri = lax.dot_general(
        t_pri,
        _f32(params["scorer.w_tile_prim"]),
        (((1,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    ) * pri_ok[:, None].astype(jnp.float32)
    oh_ed0 = jax.nn.one_hot(rem_f_safe[:, 0], 34, dtype=jnp.float32) * is_first[:, 0:1].astype(
        jnp.float32
    )
    oh_ed1 = jax.nn.one_hot(rem_f_safe[:, 1], 34, dtype=jnp.float32) * is_first[:, 1:2].astype(
        jnp.float32
    )
    t_ed0 = jnp.einsum("bt,btw->bw", oh_ed0, tiles, precision=lax.Precision.HIGHEST)
    t_ed1 = jnp.einsum("bt,btw->bw", oh_ed1, tiles, precision=lax.Precision.HIGHEST)
    p_ed = lax.dot_general(
        t_ed0,
        _f32(params["scorer.w_tile_edit"]),
        (((1,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    ) * is_first[:, 0:1].astype(jnp.float32) + lax.dot_general(
        t_ed1,
        _f32(params["scorer.w_tile_edit"]),
        (((1,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    ) * is_first[:, 1:2].astype(jnp.float32)
    oh_src = jax.nn.one_hot(src_safe, 4, dtype=jnp.float32) * src_ok[:, None].astype(jnp.float32)
    s_src = jnp.einsum("bs,bsw->bw", oh_src, seats, precision=lax.Precision.HIGHEST)
    p_src = lax.dot_general(
        s_src,
        _f32(params["scorer.w_seat"]),
        (((1,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    ) * src_ok[:, None].astype(jnp.float32)
    p_glob = lax.dot_general(
        glob,
        _f32(params["scorer.w_glob"]),
        (((1,), (1,)), ((), ())),
        precision=lax.Precision.HIGHEST,
    )
    p_shared = lax.dot_general(
        w_shared, shared_tbl, (((1,), (0,)), ((), ())), precision=lax.Precision.HIGHEST
    )
    a_c = p_glob + p_pri + p_ed + p_src + p_shared
    h1 = jax.nn.silu(a_c)
    v = (
        lax.dot_general(
            h1,
            _f32(params["scorer.w_mid"]),
            (((1,), (1,)), ((), ())),
            precision=lax.Precision.HIGHEST,
        )
        + _f32(params["scorer.b_mid"])
        + h1
    )
    h2 = jax.nn.silu(v)
    if cfg.is_priv_qcritic and cfg.enable_dist_q_rank4 and ("scorer.w_q_rank4" in params):
        q_rk4 = lax.dot_general(
            h2,
            _f32(params["scorer.w_q_rank4"]),
            (((1,), (1,)), ((), ())),
            precision=lax.Precision.HIGHEST,
        ) + _f32(params["scorer.b_q_rank4"])
        u4_vec = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32)
        logits = jnp.sum(jax.nn.softmax(q_rk4, axis=-1) * u4_vec, axis=-1)
        reg = None
        if emit_regret_head:
            reg = (
                lax.dot_general(
                    h2,
                    _f32(params["scorer.w_out"])[None, :],
                    (((1,), (1,)), ((), ())),
                    precision=lax.Precision.HIGHEST,
                )[..., 0]
                + _f32(params["scorer.b_out"])[0]
            )
        return logits, q_rk4, reg
    raw = (
        lax.dot_general(
            h2,
            _f32(params["scorer.w_out"])[None, :],
            (((1,), (1,)), ((), ())),
            precision=lax.Precision.HIGHEST,
        )[..., 0]
        + _f32(params["scorer.b_out"])[0]
    )
    cap = 0.0 if cfg.is_priv_qcritic else cfg.logit_softcap
    return (cap * jnp.tanh(raw / cap) if cap > 0.0 else raw), None, None


def _weighted_loss(a: jax.Array, q: jax.Array | None, rg: jax.Array | None) -> jax.Array:
    wa = jnp.sin(jnp.arange(a.size, dtype=jnp.float32).reshape(a.shape) * 0.13 + 0.5)
    s = jnp.mean(a * wa)
    if q is not None:
        wq = jnp.cos(jnp.arange(q.size, dtype=jnp.float32).reshape(q.shape) * 0.17 + 0.3)
        s = s + jnp.mean(q * wq)
    if rg is not None:
        s = s + 0.35 * jnp.mean(rg * wa)
    return s


# Test 4: Canonicalized Mosaic TPU v6e MLIR Audit (`B=2048` bg=56 & `B=180` bg=28)


def _parse_mosaic_module_metrics(mlir_text: str) -> dict[str, object]:
    mlines = mlir_text.splitlines()
    func_ln = next(ln for ln in mlines if "func.func @edit_scorer" in ln)
    memrefs = re.findall(r"memref<([^,>]+),\s*#tpu\.memory_space<vmem>>", func_ln)

    # Extract window_params & scratch_operands to compute both 1x and double-buffered streaming VMEM!
    m_scr = re.search(r"scratch_operands\s*=\s*(\d+)", func_ln)
    n_scratch = int(m_scr.group(1)) if m_scr else 0
    m_iter = re.search(r"iteration_bounds\s*=\s*array<i64:\s*(\d+)>", func_ln)
    n_tiles = int(m_iter.group(1)) if m_iter else 1

    # Identify streaming (grid-dependent, 2x double-buffered) vs invariant (1x) memrefs from transform funcs
    transforms = re.findall(
        r"func\.func @transform_(\d+)\(([^)]*)\).*?return ([^\n]+)", mlir_text, re.DOTALL
    )
    streaming_idx: set[int] = set()
    for tid_s, _, ret_body in transforms:
        if "%arg0" in ret_body:
            streaming_idx.add(int(tid_s))

    vmem_1x = 0
    vmem_db = 0
    for idx, mr in enumerate(memrefs):
        toks = mr.split("x")
        bpe = 2 if toks[-1] == "bf16" else 4
        elems = 1
        for t in toks[:-1]:
            elems *= int(t)
        sz = elems * bpe
        vmem_1x += sz
        is_stream = (idx < len(memrefs) - n_scratch) and (idx in streaming_idx) and (n_tiles > 1)
        vmem_db += (2 * sz) if is_stream else sz

    scf_for = len(re.findall(r"\bscf\.for\b", mlir_text))
    w2d_bcasts = sum(
        1
        for ln in mlines
        if ("1024x128xi32" in ln or "2048x128xi32" in ln or "1024x128xui32" in ln)
    )
    v256_f32_vpu = sum(1 for ln in mlines if "vector<256x128xf32>" in ln)
    v128_f32_vpu = sum(1 for ln in mlines if "vector<128x128xf32>" in ln)

    mm_total = 0
    mixed_mm = 0
    fused_dtiles_mm = 0
    for ln in mlines:
        if "tpu.matmul" in ln:
            mm_total += 1
            ts = re.findall(r"vector<[^>]+>", ln)
            if ("f32>" in ts[0]) or ("f32>" in ts[1]):
                mixed_mm += 1
            if "768x384xbf16>" in ts[1] and (
                "1024x768xbf16>" in ts[0] or "2048x768xbf16>" in ts[0]
            ):
                fused_dtiles_mm += 1

    bad_i1 = [
        ln.strip()
        for ln in mlines
        if "i1>" in ln
        and any(b in ln for b in ("shape_cast", "broadcast", "extract", "concatenate"))
    ]
    bad_loads = []
    for ln in mlines:
        if "vector.load" in ln:
            m = re.search(r"vector<([^>]+)>", ln)
            assert m is not None
            dims = [int(d) for d in m.group(1).split("x")[:-1]]
            if len(dims) >= 2 and not (dims[-1] % 128 == 0 and dims[-2] % 8 == 0):
                bad_loads.append(ln.strip())

    ops = Counter()
    for ln in mlines:
        m = re.search(r"=\s*([a-z0-9_]+\.[a-z0-9_]+)\b", ln)
        if m:
            ops[m.group(1)] += 1

    return {
        "n_tiles": n_tiles,
        "lines": len(mlines),
        "vmem_1x_mib": vmem_1x / (1024**2),
        "vmem_db_mib": vmem_db / (1024**2),
        "scf_for": scf_for,
        "w2d_bcasts": w2d_bcasts,
        "v256_f32_vpu": v256_f32_vpu,
        "v128_f32_vpu": v128_f32_vpu,
        "mm_total": mm_total,
        "mixed_mm": mixed_mm,
        "fused_dtiles_mm": fused_dtiles_mm,
        "bad_i1": bad_i1,
        "bad_loads": bad_loads,
        "exp": ops["math.exp"],
        "divf": ops["arith.divf"],
    }


def _capture_mosaic_modules(fn, *specs) -> tuple[dict[str, str], float]:
    dev = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev
    )
    orig_pc = pl.pallas_call
    buf = io.StringIO()
    try:

        def _dbg_pc(*args, **kwargs):
            kwargs["debug"] = True
            return orig_pc(*args, **kwargs)

        pl.pallas_call = _dbg_pc
        esv._ALL_K_CORE_CACHE.clear()
        esv._CHOSEN_CORE_CACHE.clear()
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(buf), jax.sharding.use_abstract_mesh(mesh):
            export.export(jax.jit(fn), platforms=("tpu",))(*specs)
        dt = time.perf_counter() - t0
    finally:
        pl.pallas_call = orig_pc
        esv._ALL_K_CORE_CACHE.clear()
        esv._CHOSEN_CORE_CACHE.clear()

    out: dict[str, str] = {}
    parts = buf.getvalue().split("The Mosaic module for pallas_call ")
    for p in parts[1:]:
        hdr = p.splitlines()[0].split(" at ")[0].strip()
        mlines = []
        for ln in p.splitlines()[1:]:
            if ln.startswith("The kernel jaxpr"):
                break
            mlines.append(ln)
        out[hdr] = "\n".join(mlines)
    return out, dt
