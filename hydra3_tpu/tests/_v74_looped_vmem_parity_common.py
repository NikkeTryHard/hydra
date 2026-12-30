from __future__ import annotations

try:
    from _v74_looped_vmem_parity_env import (
        _ENV_SETUP_DONE,
        _REPO_ROOT,
        _REPO_TPU_ROOT,
    )
except ModuleNotFoundError:
    from tests._v74_looped_vmem_parity_env import (
        _ENV_SETUP_DONE,
        _REPO_ROOT,
        _REPO_TPU_ROOT,
    )


try:
    from _v74_looped_vmem_parity_lib import (
        CAND_DIRECT_KEY,
        CAND_FEAT_COLS_V73,
        MAX_EVENTS_V73,
        PUBLIC_WIRE_WIDTH,
        S3_NUM_PERMS,
        SEQ_LEN,
        TOK_EXT_COLS_V73,
        WIRE_VERSION_V73,
        Any,
        ParamsDict,
        Path,
        StackedBackboneStage01Weights,
        StackedRolloutWeights,
        V72ModelConfig,
        V72RlConfig,
        _backbone_s01_keys,
        _bf16,
        _block_attnres,
        _f32,
        _gemm_bf16,
        _gemm_bf16_to_f32,
        _rmsnorm_bf16,
        actor_minibatch_loss,
        attnres_source_slots,
        attnres_stage_base_slots,
        backbone_forward,
        backbone_vert_train,
        backbone_vert_train_prestacked,
        backbone_vert_train_prestacked_sb,
        build_edge_type_39x39_directed,
        count_params,
        expected_param_specs,
        export,
        forward_model,
        infer_model_cfg_from_ckpt,
        init_model_params,
        init_opt_state,
        init_privq_from_actor,
        jax,
        jnp,
        lax,
        make_backbone_vert_train_op,
        make_kernel_ops,
        make_rollout_mega_6l_op,
        math,
        np,
        optimizer_step,
        os,
        pack_games_3_3d,
        pack_rollout_weights,
        param_allows_wd,
        payoff_vector,
        permute_b1_cd1,
        permute_desc_bk,
        permute_events_u32,
        permute_tok_ext,
        permute_tok_pub,
        project_s3_equiv_params,
        replace,
        rollout_mega_6l_prestacked,
        rollout_mega_6l_prestacked_sb,
        stack_backbone_weights_stage01,
        supports_vertical_vmem_backbone,
        sys,
        time,
        unpack_games_3_3d,
        unstack_backbone_dweights_stage01,
    )
except ModuleNotFoundError:
    from tests._v74_looped_vmem_parity_lib import (
        CAND_DIRECT_KEY,
        CAND_FEAT_COLS_V73,
        MAX_EVENTS_V73,
        PUBLIC_WIRE_WIDTH,
        S3_NUM_PERMS,
        SEQ_LEN,
        TOK_EXT_COLS_V73,
        WIRE_VERSION_V73,
        Any,
        ParamsDict,
        Path,
        StackedBackboneStage01Weights,
        StackedRolloutWeights,
        V72ModelConfig,
        V72RlConfig,
        _backbone_s01_keys,
        _bf16,
        _block_attnres,
        _f32,
        _gemm_bf16,
        _gemm_bf16_to_f32,
        _rmsnorm_bf16,
        actor_minibatch_loss,
        attnres_source_slots,
        attnres_stage_base_slots,
        backbone_forward,
        backbone_vert_train,
        backbone_vert_train_prestacked,
        backbone_vert_train_prestacked_sb,
        build_edge_type_39x39_directed,
        count_params,
        expected_param_specs,
        export,
        forward_model,
        infer_model_cfg_from_ckpt,
        init_model_params,
        init_opt_state,
        init_privq_from_actor,
        jax,
        jnp,
        lax,
        make_backbone_vert_train_op,
        make_kernel_ops,
        make_rollout_mega_6l_op,
        math,
        np,
        optimizer_step,
        os,
        pack_games_3_3d,
        pack_rollout_weights,
        param_allows_wd,
        payoff_vector,
        permute_b1_cd1,
        permute_desc_bk,
        permute_events_u32,
        permute_tok_ext,
        permute_tok_pub,
        project_s3_equiv_params,
        replace,
        rollout_mega_6l_prestacked,
        rollout_mega_6l_prestacked_sb,
        stack_backbone_weights_stage01,
        supports_vertical_vmem_backbone,
        sys,
        time,
        unpack_games_3_3d,
        unstack_backbone_dweights_stage01,
    )


__all__ = [
    "CAND_DIRECT_KEY",
    "CAND_FEAT_COLS_V73",
    "MAX_EVENTS_V73",
    "PUBLIC_WIRE_WIDTH",
    "S3_NUM_PERMS",
    "SEQ_LEN",
    "TOK_EXT_COLS_V73",
    "WIRE_VERSION_V73",
    "_ENV_SETUP_DONE",
    "_REPO_ROOT",
    "_REPO_TPU_ROOT",
    "Any",
    "ParamsDict",
    "Path",
    "StackedBackboneStage01Weights",
    "StackedRolloutWeights",
    "V72ModelConfig",
    "V72RlConfig",
    "_backbone_from_res0_looped_ref",
    "_backbone_s01_keys",
    "_bf16",
    "_block_attnres",
    "_compute_pallas_vmem_budget",
    "_f32",
    "_f32_to_bf16_u16",
    "_gemm_bf16",
    "_gemm_bf16_to_f32",
    "_make_nontrivial_looped_params",
    "_make_v73_batch",
    "_make_v74_cfg",
    "_max_abs",
    "_pack_ev",
    "_rel",
    "_rmsnorm_bf16",
    "_walk_pallas_calls",
    "actor_minibatch_loss",
    "attnres_source_slots",
    "attnres_stage_base_slots",
    "backbone_forward",
    "backbone_vert_train",
    "backbone_vert_train_prestacked",
    "backbone_vert_train_prestacked_sb",
    "build_edge_type_39x39_directed",
    "count_params",
    "expected_param_specs",
    "export",
    "forward_model",
    "infer_model_cfg_from_ckpt",
    "init_model_params",
    "init_opt_state",
    "init_privq_from_actor",
    "jax",
    "jnp",
    "lax",
    "make_backbone_vert_train_op",
    "make_kernel_ops",
    "make_rollout_mega_6l_op",
    "math",
    "np",
    "optimizer_step",
    "os",
    "pack_games_3_3d",
    "pack_rollout_weights",
    "param_allows_wd",
    "payoff_vector",
    "permute_b1_cd1",
    "permute_desc_bk",
    "permute_events_u32",
    "permute_tok_ext",
    "permute_tok_pub",
    "project_s3_equiv_params",
    "replace",
    "rollout_mega_6l_prestacked",
    "rollout_mega_6l_prestacked_sb",
    "stack_backbone_weights_stage01",
    "supports_vertical_vmem_backbone",
    "sys",
    "time",
    "unpack_games_3_3d",
    "unstack_backbone_dweights_stage01",
]


def _rel(a: jax.Array, b: jax.Array) -> float:
    af = _f32(a)
    bf = _f32(b)
    return float(jnp.linalg.norm(af - bf) / (jnp.linalg.norm(af) + 1.0e-8))


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(_f32(a) - _f32(b))))


def _make_v74_cfg(preset: str, *, is_priv_qcritic: bool = False) -> V72ModelConfig:
    return V72ModelConfig.from_preset(
        preset,
        is_priv_qcritic=is_priv_qcritic,
        wire_version=WIRE_VERSION_V73,
        directed_graph_bias=True,
        enable_s3_equiv=True,
        enable_cand_direct=(not is_priv_qcritic),
    )


def _make_nontrivial_looped_params(cfg: V72ModelConfig, seed: int) -> ParamsDict:
    """Init params with non-zero b_graph, attnres.q, rec.loop_emb.1, and distinct rec.exec.1 norms."""
    raw = dict(init_model_params(cfg, seed=seed, zero_init_v73=False))
    rng = np.random.default_rng(seed + 4242)
    for k, v in list(raw.items()):
        shape = tuple(int(d) for d in v.shape)
        if k.endswith(".b_graph"):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.20, size=shape), dtype=jnp.float32)
        elif k.startswith("attnres.q."):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.04, size=shape), dtype=jnp.float32)
        elif k.startswith("rec.loop_emb."):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.15, size=shape), dtype=jnp.float32)
        elif k.startswith("rec.exec."):
            raw[k] = jnp.asarray(1.0 + rng.normal(0.0, 0.12, size=shape), dtype=jnp.float32)
        elif ".gamma_" in k or k == "final_norm.gamma":
            raw[k] = jnp.asarray(1.0 + rng.normal(0.0, 0.08, size=shape), dtype=jnp.float32)
        elif k in ("scorer.w_out", CAND_DIRECT_KEY):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.12, size=shape), dtype=jnp.float32)
    if cfg.enable_s3_equiv:
        raw = project_s3_equiv_params(raw)
    return raw


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rb = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return np.ascontiguousarray(((u32 + rb) >> np.uint32(16)).astype(np.uint16))


def _pack_ev(kind: int, tile: int, actor: int, flags: int = 0, meld_lo: int = 0) -> int:
    post_rii = flags & 0x1
    turn_b = (flags >> 1) & 0x7
    return (
        (actor & 0x3)
        | ((kind & 0xF) << 2)
        | ((tile & 0x3F) << 6)
        | (post_rii << 12)
        | (turn_b << 13)
        | ((meld_lo & 0x3F) << 16)
    )


def _make_v73_batch(B: int, seed: int) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    tok_pub_f = rng.normal(0.0, 0.35, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    tok_pub_f[:, 0:27, 95] = 0.0
    for gf in (19, 20, 21, 23, 25):
        tok_pub_f[:, gf, 95] = 1.0
    tok_pub_f[:, 34:38, 45:48] = rng.uniform(0.0, 1.0, size=(B, 4, 3)).astype(np.float32)
    for m_idx in range(4):
        k_col = 65 + 6 * m_idx
        s_col = 66 + 6 * m_idx
        present = rng.random((B, 4)) < 0.5
        tok_pub_f[:, 34:38, k_col] = np.where(present, 1.0, 0.0).astype(np.float32)
        suit_v = rng.integers(0, 4, size=(B, 4)).astype(np.float32) / 3.0
        tok_pub_f[:, 34:38, s_col] = np.where(present, suit_v, 0.0).astype(np.float32)

    tok_ext = _f32_to_bf16_u16(rng.normal(0.0, 0.4, size=(B, SEQ_LEN, TOK_EXT_COLS_V73)))
    cand_feat = _f32_to_bf16_u16(rng.normal(0.0, 0.4, size=(B, 32, CAND_FEAT_COLS_V73)))
    events = np.zeros((B, MAX_EVENTS_V73), dtype=np.uint32)
    event_lens = rng.integers(6, 36, size=(B,), dtype=np.int32)
    for b in range(B):
        for t in range(int(event_lens[b])):
            kind = int(rng.integers(1, 8))
            tile = int(rng.integers(0, 37))
            meld_lo = int(rng.integers(0, 24)) if (3 <= kind <= 7) else 0
            events[b, t] = np.uint32(
                _pack_ev(kind, tile, int(rng.integers(0, 4)), int(rng.integers(0, 4)), meld_lo)
            )

    desc_bk = np.zeros((B, 32, 16), dtype=np.int8)
    desc_bk[:, :, 2] = -1
    desc_bk[:, :, 3] = -1
    desc_bk[:, :, 7:11] = -1
    legal_counts = np.full((B,), 5, dtype=np.int32)
    for b in range(B):
        f0 = (3 + b) % 27
        desc_bk[b, 0, 0] = f0
        desc_bk[b, 0, 1] = 1
        desc_bk[b, 0, 2] = 0
        desc_bk[b, 0, 3] = f0
        desc_bk[b, 1, 0] = 75
        desc_bk[b, 1, 1] = 4
        desc_bk[b, 1, 2] = 3
        desc_bk[b, 1, 3] = 10
        desc_bk[b, 1, 7] = 11
        desc_bk[b, 1, 8] = 12
        desc_bk[b, 2, 0] = 78
        desc_bk[b, 2, 1] = 5
        desc_bk[b, 2, 2] = 1
        desc_bk[b, 2, 3] = 20
        desc_bk[b, 2, 7] = 20
        desc_bk[b, 2, 8] = 20
        desc_bk[b, 3, 0] = 87 + 5
        desc_bk[b, 3, 1] = 3
        desc_bk[b, 3, 2] = 0
        desc_bk[b, 3, 3] = 5
        desc_bk[b, 3, 6] = 1
        desc_bk[b, 4, 0] = 31
        desc_bk[b, 4, 1] = 1
        desc_bk[b, 4, 2] = 0
        desc_bk[b, 4, 3] = 31

    return {
        "tok_pub": jnp.asarray(_f32_to_bf16_u16(tok_pub_f), dtype=jnp.uint16),
        "tok_ext": jnp.asarray(tok_ext, dtype=jnp.uint16),
        "cand_feat": jnp.asarray(cand_feat, dtype=jnp.uint16),
        "events": jnp.asarray(events, dtype=jnp.uint32),
        "event_lens": jnp.asarray(event_lens, dtype=jnp.int32),
        "desc_bk": jnp.asarray(desc_bk, dtype=jnp.int8),
        "legal_counts": jnp.asarray(legal_counts, dtype=jnp.int32),
    }


def _backbone_from_res0_looped_ref(
    params: ParamsDict,
    cfg: V72ModelConfig,
    res_0: jax.Array,
    edge_np: np.ndarray,
    *,
    return_hist: bool = False,
) -> jax.Array | tuple[jax.Array, list[jax.Array]]:
    """Pure-JAX reference looped Block-AttnRes Transformer directly from `res_0 [B, 39, W]`."""
    B, S, W = res_0.shape
    H = cfg.heads
    F = cfg.ff_dim
    eps = cfg.rms_eps
    eff_d = cfg.eff_depth
    avail = params.keys()
    edge_idx = jnp.asarray(edge_np, dtype=jnp.int32)
    res_hist: list[jax.Array] = [_bf16(res_0)]

    for exec_l in range(eff_d):
        pl = cfg.phys_layer_for_exec(exec_l)
        sub_a = 2 * exec_l
        sub_f = 2 * exec_l + 1

        slots_a = attnres_source_slots(
            sub_a,
            eff_d,
            max_sources=cfg.attnres_max_sources,
            pin_prelude=cfg.pin_prelude_attnres,
        )
        src_a = [res_hist[s] for s in slots_a]
        q_a_key = cfg.attnres_q_key_for_exec(sub_a, avail)
        x_a = _block_attnres(src_a, params[q_a_key], eps)

        le_key = cfg.loop_emb_key_for_exec(exec_l, avail)
        if le_key is not None:
            x_a = _bf16(_f32(x_a) + _f32(params[le_key])[None, None, :])

        ln_a = _rmsnorm_bf16(x_a, params[cfg.norm_key_for_exec(exec_l, "gamma_pre_attn")], eps)
        qgkv = _gemm_bf16(ln_a, params[f"layers.{pl}.w_qgkv"])
        q = _rmsnorm_bf16(
            qgkv[:, :, 0:W].reshape(B, S, H, 64),
            params[cfg.norm_key_for_exec(exec_l, "gamma_q")].reshape(H, 64),
            eps,
        )
        g = qgkv[:, :, W : 2 * W].reshape(B, S, H, 64)
        k = _rmsnorm_bf16(
            qgkv[:, :, 2 * W : 3 * W].reshape(B, S, H, 64),
            params[cfg.norm_key_for_exec(exec_l, "gamma_k")].reshape(H, 64),
            eps,
        )
        v = qgkv[:, :, 3 * W : 4 * W].reshape(B, S, H, 64)
        sc = (
            0.125 * jnp.einsum("brhd,bchd->bhrc", q, k, preferred_element_type=jnp.float32)
            + _f32(params[f"layers.{pl}.b_graph"])[:, edge_idx][None]
        )
        p = _bf16(jax.nn.softmax(sc, axis=-1))
        o = jnp.einsum("bhrc,bchd->brhd", p, v, preferred_element_type=jnp.float32)
        ag = _bf16(o * jax.nn.sigmoid(_f32(g))).reshape(B, S, W)
        delta_a = _gemm_bf16_to_f32(ag, params[f"layers.{pl}.w_o"])
        res_a = _bf16(_f32(res_hist[-1]) + delta_a) if (sub_a % 4) != 0 else _bf16(delta_a)
        res_hist.append(res_a)

        slots_f = attnres_source_slots(
            sub_f,
            eff_d,
            max_sources=cfg.attnres_max_sources,
            pin_prelude=cfg.pin_prelude_attnres,
        )
        src_f = [res_hist[s] for s in slots_f]
        q_f_key = cfg.attnres_q_key_for_exec(sub_f, avail)
        x_f = _block_attnres(src_f, params[q_f_key], eps)
        ln_f = _rmsnorm_bf16(x_f, params[cfg.norm_key_for_exec(exec_l, "gamma_pre_ffn")], eps)
        gu = _gemm_bf16(ln_f, params[f"layers.{pl}.w_gate_up"])
        act = _bf16(jax.nn.silu(_f32(gu[:, :, :F])) * _f32(gu[:, :, F:]))
        delta_f = _gemm_bf16_to_f32(act, params[f"layers.{pl}.w_down"])
        res_f = _bf16(_f32(res_hist[-1]) + delta_f)
        res_hist.append(res_f)

    slots_fin = attnres_source_slots(
        2 * eff_d,
        eff_d,
        max_sources=cfg.attnres_max_sources,
        pin_prelude=cfg.pin_prelude_attnres,
    )
    src_fin = [res_hist[s] for s in slots_fin]
    x_fin = _block_attnres(src_fin, params[cfg.attnres_q_key_for_exec(2 * eff_d, avail)], eps)
    enc = _rmsnorm_bf16(x_fin, params["final_norm.gamma"], eps)
    return (enc, res_hist) if return_hist else enc


def _walk_pallas_calls(jaxpr: Any) -> list[Any]:
    found: list[Any] = []

    def _walk(j: Any) -> None:
        for e in j.eqns:
            if e.primitive.name == "pallas_call":
                found.append(e)
            for v in e.params.values():
                if hasattr(v, "eqns"):
                    _walk(v)
                elif hasattr(v, "jaxpr") and hasattr(v.jaxpr, "eqns"):
                    _walk(v.jaxpr)

    _walk(jaxpr.jaxpr if hasattr(jaxpr, "jaxpr") else jaxpr)
    return found


def _compute_pallas_vmem_budget(eqn: Any) -> dict[str, Any]:
    """Compute exact explicit VMEM bytes directly from a traced `pallas_call` equation."""
    gm = eqn.params["grid_mapping"]
    cp = eqn.params["compiler_params"]
    name = eqn.params.get("name") or "<unnamed>"
    n_grid = len(gm.grid)
    n_in = gm.num_inputs
    n_out = gm.num_outputs
    n_scratch = gm.num_scratch_operands

    def _nbytes(aval: Any) -> int:
        if not hasattr(aval, "shape") or not hasattr(aval, "dtype"):
            return 0
        try:
            itemsize = int(np.dtype(aval.dtype).itemsize)
        except TypeError:
            return 0
        return int(np.prod(aval.shape)) * itemsize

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
    scratch_avals = [
        v.aval for v in inner_invars[n_pref + n_in + n_out : n_pref + n_in + n_out + n_scratch]
    ]

    in_bytes = 0
    for idx, aval in enumerate(in_avals):
        if _is_hbm(aval):
            continue
        in_bytes += _nbytes(aval) * (2 if _is_grid_varying(gm.block_mappings[idx]) else 1)

    out_bytes = 0
    for idx, aval in enumerate(out_avals):
        if _is_hbm(aval):
            continue
        out_bytes += _nbytes(aval) * (2 if _is_grid_varying(gm.block_mappings[n_in + idx]) else 1)

    scratch_bytes = sum(_nbytes(aval) for aval in scratch_avals if not _is_hbm(aval))
    total_bytes = in_bytes + out_bytes + scratch_bytes
    limit_bytes = getattr(cp, "vmem_limit_bytes", None)
    mib = 1024.0 * 1024.0
    return {
        "name": name,
        "total_mib": total_bytes / mib,
        "limit_mib": (limit_bytes / mib) if limit_bytes is not None else None,
        "headroom_mib": ((limit_bytes - total_bytes) / mib) if limit_bytes is not None else None,
    }
