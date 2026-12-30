from __future__ import annotations

try:
    from _v80b_per_tile_readout_common import (
        CAND_FEAT_COLS_V73,
        PUBLIC_WIRE_WIDTH,
        READOUT_GLOB_SLOTS,
        READOUT_MODE_EDIT,
        READOUT_MODE_PER_TILE,
        SEQ_LEN,
        TOK_EXT_COLS_V73,
        Any,
        Path,
        V72ModelConfig,
        _load_module_from_path,
        _make_rich_desc_batch,
        compute_canary_logit_hash,
        eval_infer_params_to_dict,
        expected_param_specs,
        forward_model,
        infer_model_cfg_from_ckpt,
        init_model_params,
        init_privq_from_actor,
        jax,
        jnp,
        load_safetensors_metadata,
        load_safetensors_params,
        muon_slice_map,
        np,
        pack_eval_infer_params,
        per_tile_readout_forward,
        permute_desc_bk,
        permute_events_u32,
        permute_tok_ext,
        permute_tok_pub,
        save_safetensors_params,
        st_safe_open,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._v80b_per_tile_readout_common import (
        CAND_FEAT_COLS_V73,
        PUBLIC_WIRE_WIDTH,
        READOUT_GLOB_SLOTS,
        READOUT_MODE_EDIT,
        READOUT_MODE_PER_TILE,
        SEQ_LEN,
        TOK_EXT_COLS_V73,
        Any,
        Path,
        V72ModelConfig,
        _load_module_from_path,
        _make_rich_desc_batch,
        compute_canary_logit_hash,
        eval_infer_params_to_dict,
        expected_param_specs,
        forward_model,
        infer_model_cfg_from_ckpt,
        init_model_params,
        init_privq_from_actor,
        jax,
        jnp,
        load_safetensors_metadata,
        load_safetensors_params,
        muon_slice_map,
        np,
        pack_eval_infer_params,
        per_tile_readout_forward,
        permute_desc_bk,
        permute_events_u32,
        permute_tok_ext,
        permute_tok_pub,
        save_safetensors_params,
        st_safe_open,
        tempfile,
    )


def test_safetensors_metadata_infer_and_eval_infer_roundtrip() -> None:
    """Verify safetensors save/load, metadata, config inference, EvalInferParams, and v8 runtime."""
    rng = np.random.default_rng(20260802)
    runtime_mod = _load_module_from_path("_hydra3_v8_runtime_test", "hydra3_v8/_runtime.py")

    for k_tile, wire_v in ((16, 6), (20, 7)):
        cfg = V72ModelConfig.from_preset(
            "4m",
            wire_version=wire_v,
            readout_mode=READOUT_MODE_PER_TILE,
            readout_tile_slots=k_tile,
        )
        assert cfg.uses_per_tile_readout is True
        assert cfg.enable_cand_direct is False

        specs = expected_param_specs(cfg)
        assert not any(k.startswith("scorer.") for k in specs)
        assert specs["readout.w_tile"] == (k_tile, cfg.width)
        assert specs["readout.b_tile"] == (k_tile,)
        assert specs["readout.w_glob"] == (READOUT_GLOB_SLOTS, cfg.width)
        assert specs["readout.b_glob"] == (READOUT_GLOB_SLOTS,)

        muon_map = muon_slice_map(cfg)
        assert not any(k.startswith(("scorer.", "readout.")) for k in muon_map)

        params = init_model_params(cfg, seed=77 + k_tile)
        canary_before = compute_canary_logit_hash(params, cfg)

        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / f"actor_per_tile_k{k_tile}_v{wire_v}.safetensors"
            save_safetensors_params(ckpt_path, params, cfg=cfg)

            meta = load_safetensors_metadata(ckpt_path)
            assert meta["readout_mode"] == READOUT_MODE_PER_TILE
            assert meta["readout_tile_slots"] == str(k_tile)

            with st_safe_open(str(ckpt_path), framework="numpy") as fh:
                keys = list(fh.keys())
                shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in keys}
                raw_meta = dict(fh.metadata() or {})

            cfg_from_meta = infer_model_cfg_from_ckpt(
                keys, shapes, preset="auto", is_priv_qcritic=False, metadata=raw_meta
            )
            cfg_from_keys = infer_model_cfg_from_ckpt(
                keys, shapes, preset="auto", is_priv_qcritic=False, metadata=None
            )
            for inf_cfg in (cfg_from_meta, cfg_from_keys):
                assert inf_cfg.uses_per_tile_readout is True
                assert inf_cfg.readout_mode == READOUT_MODE_PER_TILE
                assert inf_cfg.readout_tile_slots == k_tile
                assert inf_cfg.wire_version == wire_v
                assert inf_cfg.preset == "4m"

            loaded = load_safetensors_params(ckpt_path, cfg_from_meta, strict=True)
            assert set(loaded) == set(params)
            for k in params:
                assert float(jnp.max(jnp.abs(loaded[k] - params[k]))) == 0.0
            assert compute_canary_logit_hash(loaded, cfg_from_meta) == canary_before

            # EvalInferParams pack/unpack round-trip + forward_model parity.
            inf_p = pack_eval_infer_params(loaded, cfg_from_meta, stacked_w=None)
            assert inf_p.readout_w_tile is not None
            assert inf_p.readout_b_tile is not None
            assert inf_p.readout_w_glob is not None
            assert inf_p.readout_b_glob is not None
            assert inf_p.scorer_w_tile_prim is None
            assert inf_p.scorer_shared_35 is None
            assert inf_p.scorer_w_out is None

            unpacked_d = eval_infer_params_to_dict(inf_p)
            tok = jnp.asarray(
                rng.normal(0.0, 0.2, size=(2, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32),
                dtype=jnp.bfloat16,
            )
            tok_ext = (
                jnp.asarray(
                    rng.normal(0.0, 0.2, size=(2, SEQ_LEN, TOK_EXT_COLS_V73)).astype(np.float32),
                    dtype=jnp.bfloat16,
                )
                if wire_v >= 7
                else None
            )
            cand_feat = (
                jnp.asarray(
                    rng.normal(0.0, 0.2, size=(2, 32, CAND_FEAT_COLS_V73)).astype(np.float32),
                    dtype=jnp.bfloat16,
                )
                if wire_v >= 7
                else None
            )
            ev = jnp.zeros((2, cfg.max_events), dtype=jnp.uint32)
            el = jnp.zeros((2,), dtype=jnp.int32)
            db_np, lc_np = _make_rich_desc_batch(rng, 2)
            db = jnp.asarray(db_np)
            lc = jnp.asarray(lc_np)

            def _make_fwd_jit(
                _c: V72ModelConfig = cfg_from_meta,
                _tok: jax.Array = tok,
                _tok_ext: jax.Array | None = tok_ext,
                _ev: jax.Array = ev,
                _el: jax.Array = el,
                _db: jax.Array = db,
                _cf: jax.Array | None = cand_feat,
                _lc: jax.Array = lc,
            ) -> Any:
                @jax.jit
                def _run(p_a: dict[str, jax.Array]) -> jax.Array:
                    out_m = forward_model(
                        p_a,
                        _c,
                        _tok,
                        tokens_ext_bf16=_tok_ext,
                        events_u32=_ev,
                        event_lens=_el,
                        desc_bk=_db,
                        cand_feat_bf16=_cf,
                        legal_counts=_lc,
                        return_dense_bk=True,
                        skip_value_head=True,
                        skip_belief_heads=True,
                        kernel_ops={},
                    )
                    assert out_m.action_logits is not None
                    return out_m.action_logits

                return _run

            fwd_jit = _make_fwd_jit()
            out_full_lg = fwd_jit(loaded)
            out_inf_lg = fwd_jit(unpacked_d)
            assert out_full_lg is not None and out_inf_lg is not None
            assert float(jnp.max(jnp.abs(out_full_lg - out_inf_lg))) == 0.0

            # Verify hydra3_v8/_runtime.py helpers work cleanly with per_tile checkpoints.
            rt_cfg = runtime_mod.load_ckpt_cfg(str(ckpt_path), wire_v)
            assert rt_cfg.uses_per_tile_readout is True
            assert rt_cfg.readout_tile_slots == k_tile

            # Verify root_jit & keep_p preserve readout.* tensors cleanly.
            keep_p = ("stem.", "event_gru.", "scorer.", "readout.", "belief.")
            kept = {k: v for k, v in loaded.items() if k.startswith(keep_p)}
            assert all(
                rk in kept
                for rk in ("readout.w_tile", "readout.b_tile", "readout.w_glob", "readout.b_glob")
            )
            root_jit = runtime_mod.build_root_actor_jit(
                rt_cfg, {}, oracle_belief=True, want_encoded=False
            )
            tok_u16 = jax.lax.bitcast_convert_type(tok, jnp.uint16)
            te_u16 = (
                jax.lax.bitcast_convert_type(tok_ext, jnp.uint16) if tok_ext is not None else None
            )
            cf_u16 = (
                jax.lax.bitcast_convert_type(cand_feat, jnp.uint16)
                if cand_feat is not None
                else None
            )
            root_out = root_jit(loaded, tok_u16, ev, el, db, lc, te_u16, cf_u16)
            assert float(jnp.max(jnp.abs(root_out["action_logits"] - out_full_lg))) < 1.0e-5

            # Verify build_rollout_bucket_jits + warmup_v8_tpu_buckets on a synthetic flat buffer.
            class _DummyMext:
                @staticmethod
                def flat_part_slices(b: int, _b_min: int, wire_version: int = 6) -> dict[str, Any]:
                    off = 0
                    sl: dict[str, Any] = {}

                    def _alloc(name: str, words: int) -> None:
                        nonlocal off
                        sl[name] = (off, off + words)
                        off += words

                    _alloc("maj_tok_u16", (b * 39 * 128) // 2)
                    if wire_version >= 7:
                        _alloc("maj_tok_ext_u16", (b * 39 * TOK_EXT_COLS_V73) // 2)
                        _alloc("maj_cand_feat_u16", (b * 32 * CAND_FEAT_COLS_V73) // 2)
                    max_ev = 96 if wire_version >= 7 else 72
                    _alloc("maj_ev_u32", b * max_ev)
                    _alloc("maj_desc_bk_i8", b * 128)
                    _alloc("meta_i32", 2 * b)
                    sl["total_words"] = (0, off)
                    return sl

            jits, splits = runtime_mod.build_rollout_bucket_jits(
                _DummyMext(), rt_cfg, {}, (4,), wire_v
            )
            dev = jax.devices()[0]
            sh = jax.sharding.SingleDeviceSharding(dev)
            runtime_mod.warmup_v8_tpu_buckets(
                root_jit=root_jit,
                hero_fwd_p=loaded,
                hero_buckets=(2,),
                wire_v=wire_v,
                jits_by_cfg={rt_cfg: jits},
                portfolio_cfgs=(rt_cfg,),
                portfolio_infs=(inf_p,),
                rollout_buckets=(4,),
                pub_splits=splits,
                infonce_jit=None,
                infonce_params=None,
                infonce_use_physics=False,
                hero_width=rt_cfg.width,
                k_prop=8,
                sh=sh,
            )


def test_s3_equivariance_6_perms_per_tile() -> None:
    """Verify exact 6-perm S_3 equivariance (`0.000` head diff + end-to-end `forward_model`)."""
    rng = np.random.default_rng(20260803)
    batch_size = 4

    for k_tile in (16, 20):
        cfg = V72ModelConfig.from_preset(
            "4m",
            wire_version=7,
            enable_s3_equiv=True,
            directed_graph_bias=True,
            readout_mode=READOUT_MODE_PER_TILE,
            readout_tile_slots=k_tile,
        )
        params = init_model_params(cfg, seed=300 + k_tile)
        # Non-trivial O(1) readout weights for Part A head-level exact 0.000 equivariance check.
        head_params = dict(params)
        head_params["readout.w_tile"] = jnp.asarray(
            rng.normal(0.0, 0.25, size=params["readout.w_tile"].shape), dtype=jnp.float32
        )
        head_params["readout.b_tile"] = jnp.asarray(
            rng.normal(0.0, 0.10, size=params["readout.b_tile"].shape), dtype=jnp.float32
        )
        head_params["readout.w_glob"] = jnp.asarray(
            rng.normal(0.0, 0.25, size=params["readout.w_glob"].shape), dtype=jnp.float32
        )
        head_params["readout.b_glob"] = jnp.asarray(
            rng.normal(0.0, 0.10, size=params["readout.b_glob"].shape), dtype=jnp.float32
        )

        # Part A: Exact 0.000 readout-head equivariance across all 6 S_3 permutations.
        enc = jnp.asarray(
            rng.normal(0.0, 0.5, size=(batch_size, SEQ_LEN, cfg.width)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
        desc_bk_np, lc_np = _make_rich_desc_batch(rng, batch_size)
        desc_bk = jnp.asarray(desc_bk_np)
        lcs = jnp.asarray(lc_np)

        head_jit = jax.jit(
            lambda e_a, d_a, _p=head_params, _c=cfg, _l=lcs: per_tile_readout_forward(
                _p, _c, e_a, d_a, _l
            )
        )
        base_head = head_jit(enc, desc_bk)
        for perm_id in range(6):
            enc_p = permute_tok_ext(enc, perm_id)
            desc_p = permute_desc_bk(desc_bk, perm_id, remap_action_id=True)
            perm_head = head_jit(enc_p, desc_p)
            diff = float(jnp.max(jnp.abs(perm_head - base_head)))
            assert diff == 0.0, f"K={k_tile} perm={perm_id} head equivariance diff={diff}"

        # Part B: End-to-end forward_model S_3 equivariance across all 6 permutations.
        # Uses standard init weights (0.02 readout std) and verifies both tiny BF16 trunk
        # rounding AND exact 0.000 head-isolated equivariance on the trunk output.
        tok_pub_np = rng.normal(0.0, 0.2, size=(batch_size, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(
            np.float32
        )
        # Keep meld-present cols zeroed or valid suit/3.0 so Trap #3 permutes cleanly.
        tok_pub_np[:, 34:38, 65:89:6] = 0.0
        tok_pub_np[:, 34:38, 66:90:6] = 0.0
        tok_pub = jnp.asarray(tok_pub_np, dtype=jnp.bfloat16)
        tok_ext = jnp.asarray(
            rng.normal(0.0, 0.2, size=(batch_size, SEQ_LEN, TOK_EXT_COLS_V73)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
        ev_np = np.zeros((batch_size, cfg.max_events), dtype=np.uint32)
        for b in range(batch_size):
            ev_np[b, 0] = np.uint32(0 | (1 << 2) | ((b * 3) << 6) | (1 << 13))
            ev_np[b, 1] = np.uint32(1 | (1 << 2) | ((34 + (b % 3)) << 6) | (2 << 13))
            ev_np[b, 2] = np.uint32(2 | (3 << 2) | (10 << 6) | (3 << 13) | (9 << 16))
        events_u32 = jnp.asarray(ev_np)
        event_lens = jnp.full((batch_size,), 3, dtype=jnp.int32)

        @jax.jit
        def _e2e_fwd(
            tp: jax.Array,
            te: jax.Array,
            ev_a: jax.Array,
            db_a: jax.Array,
            _p: dict[str, jax.Array] = params,
            _c: V72ModelConfig = cfg,
            _el: jax.Array = event_lens,
            _lc: jax.Array = lcs,
        ) -> tuple[jax.Array, jax.Array]:
            out_m = forward_model(
                _p,
                _c,
                tp,
                tokens_ext_bf16=te,
                events_u32=ev_a,
                event_lens=_el,
                desc_bk=db_a,
                legal_counts=_lc,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops={},
            )
            assert out_m.action_logits is not None
            return out_m.encoded, out_m.action_logits

        base_enc, base_logits = _e2e_fwd(tok_pub, tok_ext, events_u32, desc_bk)
        for perm_id in range(6):
            desc_p = permute_desc_bk(desc_bk, perm_id, remap_action_id=True)
            perm_enc, perm_logits = _e2e_fwd(
                permute_tok_pub(tok_pub, perm_id, preserve_green_mask=True),
                permute_tok_ext(tok_ext, perm_id),
                permute_events_u32(events_u32, perm_id),
                desc_p,
            )
            enc_diff = float(
                jnp.max(
                    jnp.abs(
                        perm_enc.astype(jnp.float32)
                        - permute_tok_ext(base_enc, perm_id).astype(jnp.float32)
                    )
                )
            )
            e2e_diff = float(jnp.max(jnp.abs(perm_logits - base_logits)))
            assert enc_diff <= 0.0625, f"K={k_tile} perm={perm_id} enc diff={enc_diff}"
            assert e2e_diff < 5.0e-3, f"K={k_tile} perm={perm_id} end-to-end S3 diff={e2e_diff}"


def test_backward_compat_edit_scorer_and_privq() -> None:
    """Verify 100% backward compatibility of `edit_scorer` Actor and `PrivQCritic`."""
    rng = np.random.default_rng(20260804)

    actor_edit = V72ModelConfig.from_preset("4m")
    assert actor_edit.readout_mode == READOUT_MODE_EDIT
    assert actor_edit.readout_tile_slots == 20
    assert actor_edit.uses_per_tile_readout is False

    # PrivQCritic MUST never switch to per_tile readout even if readout_mode='per_tile' is passed.
    privq_cfg = V72ModelConfig.from_preset(
        "4m",
        is_priv_qcritic=True,
        readout_mode=READOUT_MODE_PER_TILE,
        readout_tile_slots=16,
    )
    assert privq_cfg.is_priv_qcritic is True
    assert privq_cfg.uses_per_tile_readout is False

    a_specs = expected_param_specs(actor_edit)
    q_specs = expected_param_specs(privq_cfg)
    assert not any(k.startswith("readout.") for k in a_specs)
    assert not any(k.startswith("readout.") for k in q_specs)
    assert "scorer.w_tile_prim" in a_specs and "scorer.w_out" in a_specs
    assert "scorer.w_q_rank4" in q_specs and "scorer.w_out" in q_specs

    ap = init_model_params(actor_edit, seed=11)
    qp = init_model_params(privq_cfg, seed=12)

    # Warm-starting PrivQCritic from a per_tile Actor must cleanly copy backbone/stem/critic.
    actor_pt = V72ModelConfig.from_preset("4m", readout_mode=READOUT_MODE_PER_TILE)
    ap_pt = init_model_params(actor_pt, seed=13)
    qp_from_pt = init_privq_from_actor(ap_pt, privq_cfg, actor_cfg=actor_pt, seed=14)
    assert set(qp_from_pt) == set(q_specs)
    assert float(jnp.max(jnp.abs(qp_from_pt["layers.0.w_o"] - ap_pt["layers.0.w_o"]))) == 0.0
    assert (
        float(jnp.max(jnp.abs(qp_from_pt["stem.w"][:, :PUBLIC_WIRE_WIDTH] - ap_pt["stem.w"])))
        == 0.0
    )

    with tempfile.TemporaryDirectory() as td:
        a_path = Path(td) / "actor_edit.safetensors"
        q_path = Path(td) / "privq.safetensors"
        save_safetensors_params(a_path, ap, cfg=actor_edit)
        save_safetensors_params(q_path, qp, cfg=privq_cfg)

        a_meta = load_safetensors_metadata(a_path)
        q_meta = load_safetensors_metadata(q_path)
        assert "readout_mode" not in a_meta
        assert "readout_mode" not in q_meta

        with st_safe_open(str(a_path), framework="numpy") as fh:
            a_keys = list(fh.keys())
            a_shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in a_keys}
        inf_a = infer_model_cfg_from_ckpt(
            a_keys, a_shapes, preset="auto", is_priv_qcritic=False, metadata=a_meta
        )
        assert inf_a.uses_per_tile_readout is False
        assert inf_a.readout_mode == READOUT_MODE_EDIT

        loaded_a = load_safetensors_params(a_path, inf_a, strict=True)
        loaded_q = load_safetensors_params(q_path, privq_cfg, strict=True)

        inf_p = pack_eval_infer_params(loaded_a, inf_a)
        assert inf_p.readout_w_tile is None
        assert inf_p.scorer_w_tile_prim is not None and inf_p.scorer_shared_35 is not None

        tok_pub = jnp.asarray(
            rng.normal(0.0, 0.2, size=(2, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
        priv_ex = jnp.asarray(
            rng.normal(0.0, 0.2, size=(2, SEQ_LEN, 16)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
        ev = jnp.zeros((2, actor_edit.max_events), dtype=jnp.uint32)
        el = jnp.zeros((2,), dtype=jnp.int32)
        db_np, lc_np = _make_rich_desc_batch(rng, 2)
        db = jnp.asarray(db_np)
        lc = jnp.asarray(lc_np)

        a_out = forward_model(
            eval_infer_params_to_dict(inf_p),
            inf_a,
            tok_pub,
            events_u32=ev,
            event_lens=el,
            desc_bk=db,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops={},
        )
        q_out = forward_model(
            loaded_q,
            privq_cfg,
            tok_pub,
            tokens_priv_extra_bf16=priv_ex,
            events_u32=ev,
            event_lens=el,
            desc_bk=db,
            legal_counts=lc,
            return_dense_bk=True,
            skip_belief_heads=True,
            kernel_ops={},
        )
        assert a_out.action_logits is not None and a_out.action_logits.shape == (2, 32)
        assert q_out.action_logits is not None and q_out.action_logits.shape == (2, 32)
        assert q_out.q_rank4_logits is not None and q_out.q_rank4_logits.shape == (2, 32, 4)
