from __future__ import annotations

try:
    from _abc_synergy_common import (
        ACTOR_Q_PUB_RANK4_KEYS,
        DRAW_CV37_KEYS,
        SEQ_LEN,
        Any,
        Path,
        V72ModelConfig,
        _actor_cfg,
        _edit_scorer_mid_act,
        _make_synth_batch,
        _privq_cfg,
        edit_scorer_forward,
        es_vmem,
        eval_infer_params_to_dict,
        forward_model,
        init_model_params,
        jax,
        jnp,
        load_safetensors_params,
        np,
        pack_eval_infer_params,
        partial,
        save_safetensors_params,
        strip_train_only_aux_params,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._abc_synergy_common import (
        ACTOR_Q_PUB_RANK4_KEYS,
        DRAW_CV37_KEYS,
        SEQ_LEN,
        Any,
        Path,
        V72ModelConfig,
        _actor_cfg,
        _edit_scorer_mid_act,
        _make_synth_batch,
        _privq_cfg,
        edit_scorer_forward,
        es_vmem,
        eval_infer_params_to_dict,
        forward_model,
        init_model_params,
        jax,
        jnp,
        load_safetensors_params,
        np,
        pack_eval_infer_params,
        partial,
        save_safetensors_params,
        strip_train_only_aux_params,
        tempfile,
    )


def test_abc1b_pack_w_head_8_and_cand_direct_zero_double_softcap() -> None:
    cfg = _actor_cfg(enable_actor_q_pub_rank4=True, enable_cand_direct=True)
    p = init_model_params(cfg, seed=31)
    rng = np.random.default_rng(37)
    # Intentionally large scorer.w_out and scorer.w_cand_direct so raw logits exceed softcap=18
    # (any double-softcap bug would show up as >1.0 error!).
    p["scorer.w_out"] = jnp.asarray(rng.normal(0.0, 2.5, (cfg.width,)), dtype=jnp.float32)
    p["scorer.b_out"] = jnp.asarray([1.5], dtype=jnp.float32)
    p["scorer.w_cand_direct"] = jnp.asarray(
        rng.normal(0.0, 3.0, p["scorer.w_cand_direct"].shape), dtype=jnp.float32
    )
    p["scorer.w_q_pub_rank4"] = jnp.asarray(
        rng.normal(0.0, 0.35, (4, cfg.width)), dtype=jnp.float32
    )
    p["scorer.b_q_pub_rank4"] = jnp.asarray([0.4, -0.2, 0.1, -0.3], dtype=jnp.float32)

    # 1. Verify _pack_w_head_8 packing layout directly
    wh_on = es_vmem._pack_w_head_8(p, use_q_rank4=False, use_actor_q_pub=True, fp32_matmul=True)
    wh_off = es_vmem._pack_w_head_8(p, use_q_rank4=False, use_actor_q_pub=False, fp32_matmul=True)
    assert wh_on.shape == (8, cfg.width)
    assert float(jnp.max(jnp.abs(wh_on[0] - p["scorer.w_out"]))) == 0.0
    assert float(jnp.max(jnp.abs(wh_on[1:5] - p["scorer.w_q_pub_rank4"]))) == 0.0
    assert float(jnp.max(jnp.abs(wh_on[5:8]))) == 0.0
    assert float(jnp.max(jnp.abs(wh_off[0] - p["scorer.w_out"]))) == 0.0
    assert float(jnp.max(jnp.abs(wh_off[1:8]))) == 0.0

    # 2. Pure-JAX substitute for the inner Pallas VMEM core so we exercise 100% of the real
    #    edit_scorer_all_k_vmem wrapper (including _pack_w_head_8, use_actor_q_pub, cap=0.0
    #    CandDirect handling, and autograd) in <0.5s on CPU without slow Pallas interpret!
    def _fake_all_k_core_op(
        *, fp32_matmul: bool = False, interpret: bool = False, n_sb: int = 4, has_v73: bool = False
    ) -> Any:
        del fp32_matmul, interpret, n_sb

        def _core_v73(
            encoded: jax.Array,
            desc_bk: jax.Array,
            valid_bk: jax.Array,
            cand_feat_bk: jax.Array,
            w_tp: jax.Array,
            w_te: jax.Array,
            w_seat: jax.Array,
            w_glob: jax.Array,
            w_hero: jax.Array,
            w_cand_feat: jax.Array,
            w_mid: jax.Array,
            b_mid: jax.Array,
            shared_40: jax.Array,
            w_head_8: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            B_sz, _, W_dim = encoded.shape
            local_p: dict[str, jax.Array] = {
                "scorer.w_tile_prim": w_tp,
                "scorer.w_tile_edit": w_te,
                "scorer.w_seat": w_seat,
                "scorer.w_glob": w_glob,
                "scorer.w_hero_seat": w_hero,
                "scorer.w_cand_feat": w_cand_feat,
                "scorer.w_mid": w_mid,
                "scorer.b_mid": b_mid,
                "scorer.b": shared_40[0],
                "scorer.null_prim": shared_40[1],
                "scorer.null_seat": shared_40[2],
                "scorer.kind_emb": shared_40[3:16],
                "scorer.scal_emb": shared_40[16:30],
                "scorer.edit_cnt_emb": shared_40[30:34],
                "scorer.edit_red_emb": shared_40[34],
                "scorer.chi_geom_emb": shared_40[35:38],
            }
            # Compute exact sc_mid_act [B, 32, W] via the exact same formula as model.py
            from hydra3_tpu.model import (
                _apply_chi_geom_emb,
                _decode_chi_geom_onehot,
                _decode_edit_desc,
                _gemm_bf16,
                _gemm_bf16_to_f32,
                _pack_shared_scorer_table,
            )

            tiles = encoded[:, 0:34, :]
            seats = encoded[:, 34:38, :]
            glob = encoded[:, 38, :]
            w_tile_pe = jnp.concatenate([w_tp, w_te], axis=0)
            tile_pe = _gemm_bf16(tiles, w_tile_pe)
            tile_prim = tile_pe[:, :, :W_dim]
            tile_edit = tile_pe[:, :, W_dim:]
            seat_proj = _gemm_bf16(seats, w_seat)
            glob_proj = _gemm_bf16(glob, w_glob)
            hero_proj = _gemm_bf16(encoded[:, 34, :], w_hero)
            r_bk = desc_bk.astype(jnp.int32)
            w_shared, pri_safe, pri_ok, src_safe, src_ok, rem_f_safe, is_first, _ = (
                _decode_edit_desc(r_bk)
            )
            shared_tbl = _pack_shared_scorer_table(local_p)
            vf_bf = valid_bk[..., None].astype(jnp.bfloat16)
            vf_f32 = valid_bk.astype(jnp.float32)
            m_pri = jax.nn.one_hot(pri_safe, 34, dtype=jnp.bfloat16) * (valid_bk & pri_ok)[
                ..., None
            ].astype(jnp.bfloat16)
            m_ed = jnp.sum(
                jax.nn.one_hot(rem_f_safe[:, :, :2], 34, dtype=jnp.bfloat16)
                * (valid_bk[:, :, None] & is_first[:, :, :2])[..., None].astype(jnp.bfloat16),
                axis=2,
            )
            m_src = jax.nn.one_hot(src_safe, 4, dtype=jnp.bfloat16) * (valid_bk & src_ok)[
                ..., None
            ].astype(jnp.bfloat16)
            state_73 = jnp.concatenate(
                [tile_prim, tile_edit, seat_proj, glob_proj[:, None, :]], axis=1
            )
            m_all = jnp.concatenate([m_pri, m_ed, m_src, vf_bf], axis=-1)
            s_state = jax.lax.dot_general(
                m_all, state_73, (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32
            )
            s_shared = jax.lax.dot_general(
                w_shared.astype(jnp.bfloat16) * vf_bf,
                shared_tbl,
                (((2,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            a_bk = (
                s_state + s_shared + hero_proj.astype(jnp.float32)[:, None, :] * vf_f32[..., None]
            )
            chi_oh_bk = _decode_chi_geom_onehot(r_bk) * vf_f32[..., None]
            a_bk = a_bk + _apply_chi_geom_emb(chi_oh_bk, local_p["scorer.chi_geom_emb"])
            a_bk = a_bk + _gemm_bf16_to_f32(cand_feat_bk.astype(jnp.bfloat16) * vf_bf, w_cand_feat)
            sc_mid_act = _edit_scorer_mid_act(local_p, a_bk)  # [B, 32, W] bf16
            out_8 = _gemm_bf16_to_f32(sc_mid_act, w_head_8)  # [B, 32, 8] f32
            assert out_8.shape == (B_sz, 32, 8)
            return out_8[:, :, 0], out_8[:, :, 1:5]

        assert has_v73
        return _core_v73

    orig_get_core = es_vmem._get_all_k_core_op
    es_vmem._get_all_k_core_op = _fake_all_k_core_op
    try:
        batch = _make_synth_batch(cfg, batch_size=2, seed=41)
        enc = jnp.asarray(
            rng.normal(0.0, 0.8, (2, SEQ_LEN, cfg.width)).astype(np.float32), dtype=jnp.bfloat16
        )

        # Compare pure-JAX edit_scorer_forward vs forward_model(..., kernel_ops={"edit_scorer_all_k": edit_scorer_all_k_vmem})
        # via the exact CandDirect post-VMEM path!
        def _loss_xla(params_in: dict[str, jax.Array]) -> jax.Array:
            out = forward_model(
                params_in,
                cfg,
                batch["tok"],
                tokens_ext_bf16=batch["tok_ext"],
                desc_bk=batch["desc_bk"],
                cand_feat_bf16=batch["cand_feat_bk"],
                legal_counts=batch["legal_counts"],
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops={},
            )
            assert out.action_logits is not None and out.actor_q_pub_rank4_logits is not None
            return jnp.sum(out.action_logits * 0.37) + jnp.sum(out.actor_q_pub_rank4_logits * 0.53)

        def _loss_vmem(params_in: dict[str, jax.Array]) -> jax.Array:
            out = forward_model(
                params_in,
                cfg,
                batch["tok"],
                tokens_ext_bf16=batch["tok_ext"],
                desc_bk=batch["desc_bk"],
                cand_feat_bf16=batch["cand_feat_bk"],
                legal_counts=batch["legal_counts"],
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops={"edit_scorer_all_k": es_vmem.edit_scorer_all_k_vmem},
            )
            assert out.action_logits is not None and out.actor_q_pub_rank4_logits is not None
            return jnp.sum(out.action_logits * 0.37) + jnp.sum(out.actor_q_pub_rank4_logits * 0.53)

        out_xla = forward_model(
            p,
            cfg,
            batch["tok"],
            tokens_ext_bf16=batch["tok_ext"],
            desc_bk=batch["desc_bk"],
            cand_feat_bf16=batch["cand_feat_bk"],
            legal_counts=batch["legal_counts"],
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops={},
        )
        out_vmem = forward_model(
            p,
            cfg,
            batch["tok"],
            tokens_ext_bf16=batch["tok_ext"],
            desc_bk=batch["desc_bk"],
            cand_feat_bf16=batch["cand_feat_bk"],
            legal_counts=batch["legal_counts"],
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops={"edit_scorer_all_k": es_vmem.edit_scorer_all_k_vmem},
        )
        assert out_xla.action_logits is not None and out_vmem.action_logits is not None
        assert (
            out_xla.actor_q_pub_rank4_logits is not None
            and out_vmem.actor_q_pub_rank4_logits is not None
        )

        # Confirm logits are large enough that double-softcap would diverge dramatically
        cap = float(cfg.logit_softcap)
        assert float(jnp.max(jnp.abs(out_xla.action_logits))) > 0.6 * cap
        # Exact forward parity (proves zero double-softcap with CandDirect!)
        assert float(jnp.max(jnp.abs(out_xla.action_logits - out_vmem.action_logits))) < 1.0e-5
        assert (
            float(
                jnp.max(
                    jnp.abs(out_xla.actor_q_pub_rank4_logits - out_vmem.actor_q_pub_rank4_logits)
                )
            )
            < 1.0e-5
        )

        # Exact jax.grad parity across scorer.w_out, scorer.b_out, scorer.w_q_pub_rank4,
        # scorer.b_q_pub_rank4, scorer.w_cand_direct, scorer.w_mid (both BF16 and FP32 pack!)
        def _loss_vmem_f32(params_in: dict[str, jax.Array]) -> jax.Array:
            out = forward_model(
                params_in,
                cfg,
                batch["tok"],
                tokens_ext_bf16=batch["tok_ext"],
                desc_bk=batch["desc_bk"],
                cand_feat_bf16=batch["cand_feat_bk"],
                legal_counts=batch["legal_counts"],
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops={
                    "edit_scorer_all_k": partial(es_vmem.edit_scorer_all_k_vmem, fp32_matmul=True)
                },
            )
            assert out.action_logits is not None and out.actor_q_pub_rank4_logits is not None
            return jnp.sum(out.action_logits * 0.37) + jnp.sum(out.actor_q_pub_rank4_logits * 0.53)

        g_xla = jax.grad(_loss_xla)(p)
        g_vmem = jax.grad(_loss_vmem)(p)
        g_vmem_f32 = jax.grad(_loss_vmem_f32)(p)
        for key in ("scorer.w_out", "scorer.b_out", "scorer.b_q_pub_rank4", "scorer.w_cand_direct"):
            assert float(jnp.max(jnp.abs(g_xla[key]))) > 1.0e-4, f"Zero grad on {key}"
            assert float(jnp.max(jnp.abs(g_xla[key] - g_vmem[key]))) < 1.0e-5, (
                f"Grad mismatch on {key}"
            )
        # _pack_w_head_8(fp32_matmul=False) packs w_q_pub_rank4 in BF16 (exact BF16 ULP match);
        # with fp32_matmul=True it matches XLA FP32 grad to < 1e-5!
        assert float(jnp.max(jnp.abs(g_xla["scorer.w_q_pub_rank4"]))) > 1.0e-4
        assert (
            float(
                jnp.max(
                    jnp.abs(
                        g_xla["scorer.w_q_pub_rank4"].astype(jnp.bfloat16).astype(jnp.float32)
                        - g_vmem["scorer.w_q_pub_rank4"]
                    )
                )
            )
            < 1.0e-5
        )
        assert (
            float(
                jnp.max(jnp.abs(g_xla["scorer.w_q_pub_rank4"] - g_vmem_f32["scorer.w_q_pub_rank4"]))
            )
            < 1.0e-5
        )
        # Shared trunk grad (scorer.w_mid): fused 8-row VJP vs 2-call XLA VJP matches within 1 BF16 ULP
        mid_scale = float(jnp.max(jnp.abs(g_xla["scorer.w_mid"])))
        assert mid_scale > 1.0e-3
        assert (
            float(jnp.max(jnp.abs(g_xla["scorer.w_mid"] - g_vmem["scorer.w_mid"]))) / mid_scale
            < 5.0e-3
        )

        # Direct check of edit_scorer_all_k_vmem with logit_softcap=0.0 vs edit_scorer_forward
        # (strip scorer.w_cand_direct because CandDirect is applied post-VMEM in forward_model)
        p_nocd = {k: v for k, v in p.items() if k != "scorer.w_cand_direct"}
        cfg_nocap = V72ModelConfig(
            preset="tiny_abc",
            width=64,
            depth=1,
            heads=1,
            ff_dim=128,
            is_priv_qcritic=False,
            enable_event_gru=False,
            enable_attn_res=False,
            wire_version=7,
            logit_softcap=0.0,
            enable_cand_direct=False,
            enable_actor_q_pub_rank4=True,
        )
        l_ref, q_ref, _ = edit_scorer_forward(
            p_nocd,
            cfg_nocap,
            enc,
            desc_bk=batch["desc_bk"],
            cand_feat_bf16=batch["cand_feat_bk"],
            legal_counts=batch["legal_counts"],
            return_dense_bk=True,
        )
        l_vm, q_vm, _ = es_vmem.edit_scorer_all_k_vmem(
            p_nocd,
            cfg_nocap,
            enc,
            desc_bk=batch["desc_bk"],
            cand_feat_bf16=batch["cand_feat_bk"],
            legal_counts=batch["legal_counts"],
            return_dense_bk=True,
        )
        assert q_ref is not None and q_vm is not None
        # Verify raw output genuinely exceeds 18.0 (unclipped when logit_softcap=0.0!)
        assert float(jnp.max(jnp.abs(l_vm))) > 18.0
        assert float(jnp.max(jnp.abs(l_ref - l_vm))) < 1.0e-5
        assert float(jnp.max(jnp.abs(q_ref - q_vm))) < 1.0e-5

        # Verify skip_q_pub_head=True on edit_scorer_all_k_vmem returns q_rk4=None & identical logits
        l_vm_skip, q_vm_skip, _ = es_vmem.edit_scorer_all_k_vmem(
            p_nocd,
            cfg_nocap,
            enc,
            desc_bk=batch["desc_bk"],
            cand_feat_bf16=batch["cand_feat_bk"],
            legal_counts=batch["legal_counts"],
            return_dense_bk=True,
            skip_q_pub_head=True,
        )
        assert q_vm_skip is None
        assert float(jnp.max(jnp.abs(l_vm_skip - l_vm))) == 0.0

        # Verify PrivQ use_q_rank4 path is 100% isolated and bit-unchanged
        cfg_q = _privq_cfg(enable_draw_cv37_head=False)
        p_q = init_model_params(cfg_q, seed=43)
        p_q["scorer.w_q_rank4"] = jnp.asarray(
            rng.normal(0.0, 0.3, (4, cfg_q.width)), dtype=jnp.float32
        )
        p_q["scorer.b_q_rank4"] = jnp.asarray([0.2, 0.1, -0.1, -0.2], dtype=jnp.float32)
        l_q_ref, q4_q_ref, _ = edit_scorer_forward(
            p_q,
            cfg_q,
            enc,
            desc_bk=batch["desc_bk"],
            cand_feat_bf16=batch["cand_feat_bk"],
            legal_counts=batch["legal_counts"],
            return_dense_bk=True,
        )
        l_q_vm, q4_q_vm, _ = es_vmem.edit_scorer_all_k_vmem(
            p_q,
            cfg_q,
            enc,
            desc_bk=batch["desc_bk"],
            cand_feat_bf16=batch["cand_feat_bk"],
            legal_counts=batch["legal_counts"],
            return_dense_bk=True,
        )
        assert q4_q_ref is not None and q4_q_vm is not None
        assert float(jnp.max(jnp.abs(l_q_ref - l_q_vm))) < 1.0e-5
        assert float(jnp.max(jnp.abs(q4_q_ref - q4_q_vm))) < 1.0e-5
    finally:
        es_vmem._get_all_k_core_op = orig_get_core


def test_abc1b_and_draw_cv37_safetensors_io_and_eval_tpu_drop() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        cfg_a_on = _actor_cfg(enable_actor_q_pub_rank4=True)
        cfg_a_off = _actor_cfg(enable_actor_q_pub_rank4=False)
        p_a_on = init_model_params(cfg_a_on, seed=51)
        rng = np.random.default_rng(53)
        p_a_on["scorer.w_q_pub_rank4"] = jnp.asarray(
            rng.normal(0.0, 0.2, (4, cfg_a_on.width)), dtype=jnp.float32
        )
        p_a_on["scorer.b_q_pub_rank4"] = jnp.asarray([0.1, 0.2, -0.1, -0.2], dtype=jnp.float32)

        a_on_path = tmp_path / "actor_qpub.safetensors"
        save_safetensors_params(a_on_path, p_a_on, cfg=cfg_a_on)

        # Exact roundtrip when enabled
        loaded_a_on = load_safetensors_params(a_on_path, cfg_a_on, strict=True)
        for k in ACTOR_Q_PUB_RANK4_KEYS:
            assert k in loaded_a_on
            assert float(jnp.max(jnp.abs(loaded_a_on[k] - p_a_on[k]))) == 0.0

        # Clean eval drop when disabled (even with strict=True!)
        loaded_a_eval = load_safetensors_params(a_on_path, cfg_a_off, strict=True)
        for k in ACTOR_Q_PUB_RANK4_KEYS:
            assert k not in loaded_a_eval

        # Clean upgrade from legacy Actor ckpt (missing Q_pub keys -> zero-init)
        p_a_base = init_model_params(cfg_a_off, seed=55)
        a_base_path = tmp_path / "actor_base.safetensors"
        save_safetensors_params(a_base_path, p_a_base, cfg=cfg_a_off)
        upgraded_a = load_safetensors_params(a_base_path, cfg_a_on, strict=True)
        for k in ACTOR_Q_PUB_RANK4_KEYS:
            assert k in upgraded_a
            assert float(jnp.max(jnp.abs(upgraded_a[k]))) == 0.0

        # PrivQ DrawCV-37 save/load roundtrip, eval drop, and upgrade
        cfg_q_on = _privq_cfg(enable_draw_cv37_head=True)
        cfg_q_off = _privq_cfg(enable_draw_cv37_head=False)
        p_q_on = init_model_params(cfg_q_on, seed=61)
        p_q_on["draw_cv37.w_out"] = jnp.asarray(rng.normal(0.0, 0.1, (4, 128)), dtype=jnp.float32)
        p_q_on["draw_cv37.b_out"] = jnp.asarray([0.05, -0.05, 0.02, -0.02], dtype=jnp.float32)

        q_on_path = tmp_path / "privq_dcv37.safetensors"
        save_safetensors_params(q_on_path, p_q_on, cfg=cfg_q_on)

        loaded_q_on = load_safetensors_params(q_on_path, cfg_q_on, strict=True)
        for k in DRAW_CV37_KEYS:
            assert k in loaded_q_on
            assert float(jnp.max(jnp.abs(loaded_q_on[k] - p_q_on[k]))) == 0.0

        loaded_q_eval = load_safetensors_params(q_on_path, cfg_q_off, strict=True)
        for k in DRAW_CV37_KEYS:
            assert k not in loaded_q_eval

        p_q_base = init_model_params(cfg_q_off, seed=65)
        q_base_path = tmp_path / "privq_base.safetensors"
        save_safetensors_params(q_base_path, p_q_base, cfg=cfg_q_off)
        upgraded_q = load_safetensors_params(q_base_path, cfg_q_on, strict=True)
        for k in DRAW_CV37_KEYS:
            assert k in upgraded_q
        assert float(jnp.max(jnp.abs(upgraded_q["draw_cv37.w_out"]))) == 0.0
        assert float(jnp.max(jnp.abs(upgraded_q["draw_cv37.b_out"]))) == 0.0
        assert float(jnp.max(jnp.abs(upgraded_q["draw_cv37.w_ctx"]))) > 1.0e-3
        assert float(jnp.max(jnp.abs(upgraded_q["draw_cv37.w_tile"]))) > 1.0e-3
        assert float(jnp.max(jnp.abs(upgraded_q["draw_cv37.w_red5"]))) > 1.0e-3

        # eval_tpu.py drop compatibility: strip_train_only_aux_params AND EvalInferParams
        stripped_a = strip_train_only_aux_params(p_a_on)
        for k in ACTOR_Q_PUB_RANK4_KEYS:
            assert k not in stripped_a
        stripped_q = strip_train_only_aux_params(p_q_on)
        for k in DRAW_CV37_KEYS:
            assert k not in stripped_q

        inf_a = eval_infer_params_to_dict(pack_eval_infer_params(p_a_on, cfg_a_on))
        for k in ACTOR_Q_PUB_RANK4_KEYS:
            assert k not in inf_a
        inf_q = eval_infer_params_to_dict(pack_eval_infer_params(p_q_on, cfg_q_on))
        for k in DRAW_CV37_KEYS:
            assert k not in inf_q
