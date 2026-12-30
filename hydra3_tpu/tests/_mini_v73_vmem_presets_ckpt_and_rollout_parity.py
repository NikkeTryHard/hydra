from __future__ import annotations

try:
    from _mini_v73_vmem_common import (
        _ALL_VMEM_PRESETS,
        _BACKBONE_S01_KEYS,
        _EXPECTED_ACTOR_V7_PARAMS,
        _MINI_PRESETS,
        WIRE_VERSION_V72,
        WIRE_VERSION_V73,
        Any,
        ParamsDict,
        V72ModelConfig,
        V72RlConfig,
        _backbone_s01_keys,
        _grad_cos_rel,
        _make_nontrivial_params,
        _make_synthetic_v7_batch,
        _max_abs,
        boot_val_infer_params_to_dict,
        count_params,
        eval_infer_params_to_dict,
        expected_param_specs,
        forward_model,
        infer_preset_from_ckpt,
        init_model_params,
        jax,
        jnp,
        make_kernel_ops,
        np,
        pack_boot_val_infer_params,
        pack_eval_infer_params,
        pack_rollout_infer_params,
        payoff_vector,
        privq_fork_pair_loss,
        rollout_infer_params_to_dict,
        supports_vertical_vmem_backbone,
    )
except ModuleNotFoundError:
    from tests._mini_v73_vmem_common import (
        _ALL_VMEM_PRESETS,
        _BACKBONE_S01_KEYS,
        _EXPECTED_ACTOR_V7_PARAMS,
        _MINI_PRESETS,
        WIRE_VERSION_V72,
        WIRE_VERSION_V73,
        Any,
        ParamsDict,
        V72ModelConfig,
        V72RlConfig,
        _backbone_s01_keys,
        _grad_cos_rel,
        _make_nontrivial_params,
        _make_synthetic_v7_batch,
        _max_abs,
        boot_val_infer_params_to_dict,
        count_params,
        eval_infer_params_to_dict,
        expected_param_specs,
        forward_model,
        infer_preset_from_ckpt,
        init_model_params,
        jax,
        jnp,
        make_kernel_ops,
        np,
        pack_boot_val_infer_params,
        pack_eval_infer_params,
        pack_rollout_infer_params,
        payoff_vector,
        privq_fork_pair_loss,
        rollout_infer_params_to_dict,
        supports_vertical_vmem_backbone,
    )


def test_mini_presets_and_ckpt_inference() -> None:
    """Verify exact param counts, infer_preset_from_ckpt round-trip, and VMEM gate helper."""
    for preset in _ALL_VMEM_PRESETS:
        for wire_v in (WIRE_VERSION_V72, WIRE_VERSION_V73):
            for is_priv in (False, True):
                cfg = V72ModelConfig.from_preset(
                    preset, is_priv_qcritic=is_priv, wire_version=wire_v
                )
                assert supports_vertical_vmem_backbone(cfg), (
                    f"{preset} (priv={is_priv}, v{wire_v}) must support vertical VMEM backbone"
                )
                specs = expected_param_specs(cfg)
                n_specs = int(sum(int(np.prod(s)) for s in specs.values()))
                inferred = infer_preset_from_ckpt(specs.keys(), specs)
                assert inferred == preset, (
                    f"infer_preset_from_ckpt failed for {preset} (priv={is_priv}, v{wire_v}): "
                    f"got {inferred!r}"
                )

                # Verify presence/absence of AttnRes and Event-GRU keys matches config flags
                has_ar_keys = any(k.startswith("attnres.q.") for k in specs)
                has_gru_keys = any(k.startswith("event_gru.") for k in specs)
                assert has_ar_keys == cfg.enable_attn_res
                assert has_gru_keys == cfg.enable_event_gru

                # Verify exact v7 Actor and PrivQ parameter counts
                if wire_v == WIRE_VERSION_V73:
                    expected_a = _EXPECTED_ACTOR_V7_PARAMS[preset]
                    if not is_priv:
                        assert n_specs == expected_a, (
                            f"{preset} Actor v7 param count {n_specs} != {expected_a}"
                        )
                    else:
                        expected_q = expected_a - (626 * cfg.width + 150)
                        assert n_specs == expected_q, (
                            f"{preset} PrivQ v7 param count {n_specs} != {expected_q}"
                        )
                elif not is_priv:
                    v7_delta = cfg.width * cfg.width + 35 * cfg.width
                    assert n_specs == _EXPECTED_ACTOR_V7_PARAMS[preset] - v7_delta

                # Verify dynamic _backbone_s01_keys(cfg) matches exact backbone parameter subset
                bb_keys = _backbone_s01_keys(cfg)
                expected_bb_len = (
                    cfg.depth * 9 + (2 * cfg.depth + 1 if cfg.enable_attn_res else 0) + 1
                )
                assert len(bb_keys) == expected_bb_len, (
                    f"{preset}: len(_backbone_s01_keys)={len(bb_keys)} != {expected_bb_len}"
                )
                assert set(bb_keys).issubset(specs)
                if cfg.depth == 6 and cfg.enable_attn_res:
                    assert frozenset(bb_keys) == _BACKBONE_S01_KEYS

    # Verify init_model_params + infer_preset_from_ckpt + Rollout/Eval/BootVal packing on mini presets
    for preset in _MINI_PRESETS:
        for is_priv in (False, True):
            cfg = V72ModelConfig.from_preset(
                preset, is_priv_qcritic=is_priv, wire_version=WIRE_VERSION_V73
            )
            params = init_model_params(cfg, seed=17, zero_init_v73=False)
            shapes = {k: tuple(int(d) for d in v.shape) for k, v in params.items()}
            assert count_params(params) == sum(int(np.prod(s)) for s in shapes.values())
            assert infer_preset_from_ckpt(params.keys(), shapes) == preset

            eval_inf = pack_eval_infer_params(params, cfg, None)
            assert (eval_inf.event_gru is not None) == cfg.enable_event_gru
            eval_dict = eval_infer_params_to_dict(eval_inf)
            assert ("event_gru.emb_table" in eval_dict) == cfg.enable_event_gru
            assert ("attnres.q.0" in eval_dict) == cfg.enable_attn_res

            ro_inf = pack_rollout_infer_params(params, cfg, None)
            assert (ro_inf.event_gru is not None) == cfg.enable_event_gru
            ro_dict = rollout_infer_params_to_dict(ro_inf)
            assert ("event_gru.emb_table" in ro_dict) == cfg.enable_event_gru
            assert ("attnres.q.0" in ro_dict) == cfg.enable_attn_res

            if is_priv:
                boot_inf = pack_boot_val_infer_params(params, cfg, None)
                assert (boot_inf.event_gru is not None) == cfg.enable_event_gru
                boot_dict = boot_val_infer_params_to_dict(boot_inf)
                assert ("event_gru.emb_table" in boot_dict) == cfg.enable_event_gru
                assert ("attnres.q.0" in boot_dict) == cfg.enable_attn_res

    # Verify unsupported presets & shapes return False from supports_vertical_vmem_backbone
    for bad_preset in ("14m_rec", "18m", "27m", "54m"):
        bad_cfg = V72ModelConfig.from_preset(bad_preset, wire_version=WIRE_VERSION_V73)
        assert not supports_vertical_vmem_backbone(bad_cfg), (
            f"{bad_preset} must NOT pass supports_vertical_vmem_backbone"
        )
    assert not supports_vertical_vmem_backbone(
        V72ModelConfig(preset="tiny", width=64, depth=4, heads=1, ff_dim=128)
    )
    assert not supports_vertical_vmem_backbone(
        V72ModelConfig(preset="bad_d", width=256, depth=2, heads=4, ff_dim=512)
    )
    assert not supports_vertical_vmem_backbone(
        V72ModelConfig(preset="bad_f", width=256, depth=4, heads=4, ff_dim=128)
    )
    assert infer_preset_from_ckpt([], {}) is None
    assert infer_preset_from_ckpt(["stem.w"], {"stem.w": (256, 128)}) is None


def test_rollout_mega_and_bvt_parity_all_mini_presets() -> None:
    """Verify forward (rollout_mega + can_tiled_sb) and backward (BVT) parity vs XLA on all mini presets."""
    tr_ops, ro_ops = make_kernel_ops("tier2", interpret=True)
    ro_ops_untiled = {**ro_ops, "use_tiled_enc_sb": False}
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)

    B = 12  # n_sb = 4 (exact single m_tile=512 tile on CPU interpret=True)
    batch = _make_synthetic_v7_batch(B=B, seed=2026)
    valid_k = jnp.arange(32, dtype=jnp.int32)[None, :] < batch["legal_counts"][:, None]

    # 1. Forward parity across ALL 5 mini presets x (Actor, PrivQ)
    for p_idx, preset in enumerate(_MINI_PRESETS):
        for is_priv in (False, True):
            cfg = V72ModelConfig.from_preset(
                preset, is_priv_qcritic=is_priv, wire_version=WIRE_VERSION_V73
            )
            params = _make_nontrivial_params(cfg, seed=100 + p_idx * 10 + int(is_priv))
            priv_ex = batch["tok_priv_ex"] if is_priv else None
            ev_arg = batch["events"] if cfg.enable_event_gru else None
            el_arg = batch["event_lens"] if cfg.enable_event_gru else None

            common_kw: dict[str, Any] = {
                "tokens_priv_extra_bf16": priv_ex,
                "tokens_ext_bf16": batch["tok_ext"],
                "events_u32": ev_arg,
                "event_lens": el_arg,
                "desc_bk": batch["desc_bk"],
                "cand_feat_bf16": batch["cand_feat"],
                "legal_counts": batch["legal_counts"],
                "return_dense_bk": True,
                "u4": u4,
            }
            out_xla = forward_model(params, cfg, batch["tok_pub"], kernel_ops={}, **common_kw)
            out_mega = forward_model(
                params, cfg, batch["tok_pub"], kernel_ops=ro_ops_untiled, **common_kw
            )
            out_ro_sb = forward_model(params, cfg, batch["tok_pub"], kernel_ops=ro_ops, **common_kw)
            out_tr_sb = forward_model(params, cfg, batch["tok_pub"], kernel_ops=tr_ops, **common_kw)

            for tag, out_k in (
                ("rollout_mega_direct", out_mega),
                ("rollout_can_tiled_sb", out_ro_sb),
                ("bvt_can_tiled_sb", out_tr_sb),
            ):
                assert out_xla.action_logits is not None and out_k.action_logits is not None
                act_ref = jnp.where(valid_k, out_xla.action_logits, 0.0)
                act_got = jnp.where(valid_k, out_k.action_logits, 0.0)
                assert bool(jnp.all(jnp.isfinite(act_got))), (
                    f"{preset} priv={is_priv} {tag} NaN act"
                )
                d_act = _max_abs(act_ref, act_got)
                tol_act = max(5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(act_ref))))
                assert d_act < tol_act, (
                    f"{preset} priv={is_priv} {tag} action_logits diff={d_act} >= {tol_act:.4f}"
                )

                assert out_xla.rank4_logits is not None and out_k.rank4_logits is not None
                d_rk4 = _max_abs(out_xla.rank4_logits, out_k.rank4_logits)
                tol_rk4 = max(5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(out_xla.rank4_logits))))
                assert d_rk4 < tol_rk4, (
                    f"{preset} priv={is_priv} {tag} rank4_logits diff={d_rk4} >= {tol_rk4:.4f}"
                )

                assert out_xla.hlgauss_logits is not None and out_k.hlgauss_logits is not None
                d_hlg = _max_abs(out_xla.hlgauss_logits, out_k.hlgauss_logits)
                tol_hlg = max(5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(out_xla.hlgauss_logits))))
                assert d_hlg < tol_hlg, (
                    f"{preset} priv={is_priv} {tag} hlgauss_logits diff={d_hlg} >= {tol_hlg:.4f}"
                )

                if is_priv:
                    assert out_xla.q_rank4_logits is not None and out_k.q_rank4_logits is not None
                    q4_ref = jnp.where(valid_k[:, :, None], out_xla.q_rank4_logits, 0.0)
                    q4_got = jnp.where(valid_k[:, :, None], out_k.q_rank4_logits, 0.0)
                    d_q4 = _max_abs(q4_ref, q4_got)
                    tol_q4 = max(5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(q4_ref))))
                    assert d_q4 < tol_q4, (
                        f"{preset} priv={is_priv} {tag} q_rank4_logits diff={d_q4} >= {tol_q4:.4f}"
                    )
                else:
                    assert out_xla.b1_logits is not None and out_k.b1_logits is not None
                    d_b1 = _max_abs(out_xla.b1_logits, out_k.b1_logits)
                    tol_b1 = max(8.0e-2, 2.0e-2 * float(jnp.max(jnp.abs(out_xla.b1_logits))))
                    assert d_b1 < tol_b1, (
                        f"{preset} priv={is_priv} {tag} b1_logits diff={d_b1} >= {tol_b1:.4f}"
                    )

                    assert out_xla.b2_wait_logits is not None and out_k.b2_wait_logits is not None
                    d_b2w = _max_abs(out_xla.b2_wait_logits, out_k.b2_wait_logits)
                    tol_b2w = max(5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(out_xla.b2_wait_logits))))
                    assert d_b2w < tol_b2w, (
                        f"{preset} priv={is_priv} {tag} b2_wait_logits diff={d_b2w} >= {tol_b2w:.4f}"
                    )

                    assert (
                        out_xla.b2_danger_logits is not None and out_k.b2_danger_logits is not None
                    )
                    d_b2d = _max_abs(out_xla.b2_danger_logits, out_k.b2_danger_logits)
                    tol_b2d = max(
                        5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(out_xla.b2_danger_logits)))
                    )
                    assert d_b2d < tol_b2d, (
                        f"{preset} priv={is_priv} {tag} b2_danger_logits diff={d_b2d} >= {tol_b2d:.4f}"
                    )

            # Verify rollout_can_tiled_sb and bvt_can_tiled_sb match tightly (ep0_init_kl -> ~0)
            assert out_ro_sb.action_logits is not None and out_tr_sb.action_logits is not None
            ro_act = jnp.where(valid_k, out_ro_sb.action_logits, 0.0)
            tr_act = jnp.where(valid_k, out_tr_sb.action_logits, 0.0)
            d_ro_tr = _max_abs(ro_act, tr_act)
            tol_ro_tr = max(2.0e-2, 1.0e-2 * float(jnp.max(jnp.abs(ro_act))))
            assert d_ro_tr < tol_ro_tr, (
                f"{preset} priv={is_priv} rollout vs bvt action_logits diff={d_ro_tr} >= {tol_ro_tr:.4f}"
            )

            # Verify pre-packed EvalInferParams matches rollout_can_tiled_sb bit-for-bit
            if not is_priv:
                mega = ro_ops["rollout_mega_6l"]
                sw = mega.pack_weights(params, cfg)
                eval_inf = pack_eval_infer_params(params, cfg, sw)
                out_inf = forward_model(
                    eval_infer_params_to_dict(eval_inf),
                    cfg,
                    batch["tok_pub"],
                    tokens_ext_bf16=batch["tok_ext"],
                    events_u32=ev_arg,
                    event_lens=el_arg,
                    desc_bk=batch["desc_bk"],
                    cand_feat_bf16=batch["cand_feat"],
                    legal_counts=batch["legal_counts"],
                    return_dense_bk=True,
                    skip_value_head=True,
                    skip_belief_heads=True,
                    kernel_ops=ro_ops,
                )
                assert out_ro_sb.action_logits is not None and out_inf.action_logits is not None
                d_inf = _max_abs(
                    jnp.where(valid_k, out_ro_sb.action_logits, 0.0),
                    jnp.where(valid_k, out_inf.action_logits, 0.0),
                )
                assert d_inf == 0.0, f"{preset} EvalInferParams packed mismatch: {d_inf}"

    # 2. Backward gradient parity across 5m, 5m_clean, 4m, 4m_nogru (Actor + PrivQ on 4m/5m_clean)
    bwd_cases: tuple[tuple[str, bool], ...] = (
        ("5m", False),
        ("5m_clean", False),
        ("4m", False),
        ("4m_nogru", False),
        ("5m_clean", True),
        ("4m", True),
    )
    rng_w = np.random.default_rng(7777)
    w_act = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 32)), dtype=jnp.float32) * valid_k
    w_rk4 = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 4, 4)), dtype=jnp.float32)
    w_hlg = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 21)), dtype=jnp.float32)
    w_b1 = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 4, 37)), dtype=jnp.float32)
    w_b2 = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 3, 34)), dtype=jnp.float32)
    w_q4 = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 32, 4)), dtype=jnp.float32)
    w_q4 = w_q4 * valid_k[:, :, None]

    bb_vert_op = tr_ops["backbone_vert_train"]

    def _make_loss(
        cfg_m: V72ModelConfig,
        is_priv_m: bool,
        priv_ex_m: jax.Array | None,
        ev_m: jax.Array | None,
        el_m: jax.Array | None,
        kops_in: dict[str, Any],
    ):
        def _loss(p: ParamsDict) -> jax.Array:
            out = forward_model(
                p,
                cfg_m,
                batch["tok_pub"],
                tokens_priv_extra_bf16=priv_ex_m,
                tokens_ext_bf16=batch["tok_ext"],
                events_u32=ev_m,
                event_lens=el_m,
                desc_bk=batch["desc_bk"],
                cand_feat_bf16=batch["cand_feat"],
                legal_counts=batch["legal_counts"],
                return_dense_bk=True,
                u4=u4,
                kernel_ops=kops_in,
            )
            assert (
                out.action_logits is not None
                and out.rank4_logits is not None
                and out.hlgauss_logits is not None
            )
            tot = (
                jnp.mean(jnp.where(valid_k, out.action_logits, 0.0) * w_act)
                + jnp.mean(out.rank4_logits * w_rk4)
                + jnp.mean(out.hlgauss_logits * w_hlg)
            )
            if is_priv_m:
                assert out.q_rank4_logits is not None
                tot = tot + jnp.mean(jnp.where(valid_k[:, :, None], out.q_rank4_logits, 0.0) * w_q4)
            else:
                assert (
                    out.b1_logits is not None
                    and out.b2_wait_logits is not None
                    and out.b2_danger_logits is not None
                )
                tot = (
                    tot
                    + 0.25 * jnp.mean(out.b1_logits * w_b1)
                    + 0.25 * jnp.mean(out.b2_wait_logits * w_b2)
                    + 0.25 * jnp.mean(out.b2_danger_logits * w_b2)
                )
            return tot

        return _loss

    for c_idx, (preset, is_priv) in enumerate(bwd_cases):
        cfg = V72ModelConfig.from_preset(
            preset, is_priv_qcritic=is_priv, wire_version=WIRE_VERSION_V73
        )
        params = _make_nontrivial_params(cfg, seed=500 + c_idx * 17)
        priv_ex = batch["tok_priv_ex"] if is_priv else None
        ev_arg = batch["events"] if cfg.enable_event_gru else None
        el_arg = batch["event_lens"] if cfg.enable_event_gru else None

        loss_xla_fn = _make_loss(cfg, is_priv, priv_ex, ev_arg, el_arg, {})
        loss_t2_fn = _make_loss(cfg, is_priv, priv_ex, ev_arg, el_arg, tr_ops)
        g_xla = jax.grad(loss_xla_fn)(params)
        g_t2 = jax.grad(loss_t2_fn)(params)

        assert set(g_xla) == set(g_t2) == set(params)
        bb_keys = frozenset(_backbone_s01_keys(cfg))

        # Check hoisted stack_weights / unstack_dweights round-trip matches g_t2
        sw_h = bb_vert_op.stack_weights(params)
        nbb_h = {k: v for k, v in params.items() if k not in bb_keys}
        g_sw_h, g_nbb_h = jax.grad(
            lambda sw_a, nbb_a, _fn=loss_t2_fn: _fn({**nbb_a, "_stacked_backbone_w": sw_a}),
            argnums=(0, 1),
        )(sw_h, nbb_h)
        g_bb_h = bb_vert_op.unstack_dweights(g_sw_h)
        if len(g_bb_h) != len(bb_keys):
            g_bb_h = {k: g_bb_h[k] for k in bb_keys}
        g_hoisted = {**g_nbb_h, **g_bb_h}

        ref_bb_flat: list[jax.Array] = []
        got_bb_flat: list[jax.Array] = []
        for k in sorted(params):
            gr = g_xla[k]
            gt = g_t2[k]
            gh = g_hoisted[k]
            assert gr.shape == gt.shape == gh.shape
            assert bool(jnp.all(jnp.isfinite(gt))), f"{preset} priv={is_priv} {k} non-finite grad"
            assert _max_abs(gt, gh) < 1.0e-5, (
                f"{preset} priv={is_priv} hoisted grad mismatch on {k}: {_max_abs(gt, gh)}"
            )
            na, cos, rel, max_d = _grad_cos_rel(gr, gt)
            if k in bb_keys:
                ref_bb_flat.append(gr.astype(jnp.float32).reshape(-1))
                got_bb_flat.append(gt.astype(jnp.float32).reshape(-1))
            # Key parameters must receive genuinely non-zero gradients
            if k in (
                "stem.w",
                "stem.w_ext",
                "stem.pos_emb",
                "stem.gamma",
                "final_norm.gamma",
                "scorer.w_hero_seat",
                "scorer.chi_geom_emb",
                "scorer.w_cand_feat",
            ) or k.endswith((".w_qgkv", ".w_o", ".w_gate_up", ".w_down", ".b_graph")):
                assert na > 1.0e-6, f"{preset} priv={is_priv} expected non-zero grad on {k}"
            if na > 1.0e-3:
                assert (cos > 0.985 and rel < 0.12) or max_d < 3.0e-2, (
                    f"{preset} priv={is_priv} grad mismatch on {k}: "
                    f"norm={na:.3e}, cos={cos:.5f}, rel={rel:.4f}, max_abs={max_d:.4e}"
                )
            else:
                assert max_d < 3.0e-2, (
                    f"{preset} priv={is_priv} small-grad mismatch on {k}: max_abs={max_d:.4e}"
                )

        _, bb_cos, bb_rel, _ = _grad_cos_rel(
            jnp.concatenate(ref_bb_flat), jnp.concatenate(got_bb_flat)
        )
        assert bb_cos > 0.998 and bb_rel < 0.05, (
            f"{preset} priv={is_priv} aggregate backbone grad mismatch: "
            f"cos={bb_cos:.6f}, rel={bb_rel:.4f}"
        )

    # 3. Verify rl_loss.privq_fork_pair_loss can_tiled_sb parity on 4m PrivQ (depth=4, AR=False)
    q4_cfg = V72ModelConfig.from_preset("4m", is_priv_qcritic=True, wire_version=WIRE_VERSION_V73)
    q4_params = _make_nontrivial_params(q4_cfg, seed=909)
    rl_fork = V72RlConfig(wire_version=WIRE_VERSION_V73, fork_pair_weight=1.0)
    ch_desc = batch["desc_bk"][:, 0, :]
    alt_desc = batch["desc_bk"][:, 1, :]
    ch_cf = batch["cand_feat"][:, 0, :]
    alt_cf = batch["cand_feat"][:, 1, :]
    dg_tgt = jnp.asarray(rng_w.normal(0.0, 0.4, size=(B,)), dtype=jnp.float32)
    valid_p = jnp.ones((B,), dtype=jnp.bool_)
    unif_p = jnp.ones((B,), dtype=jnp.bool_)

    def _fork_loss(p: ParamsDict, kops_in: dict[str, Any]) -> jax.Array:
        loss_val, _ = privq_fork_pair_loss(
            p,
            q4_cfg,
            rl_fork,
            tokens_priv_bf16=batch["tok_pub"],
            tokens_priv_extra_bf16=batch["tok_priv_ex"],
            events_u32=batch["events"],
            event_lens=batch["event_lens"],
            desc_ch_i8=ch_desc,
            desc_alt_i8=alt_desc,
            dg_target=dg_tgt,
            valid_pair=valid_p,
            unif_mask=unif_p,
            u4=u4,
            use_tiled_enc_sb=True,
            tokens_ext_bf16=batch["tok_ext"],
            cand_feat_ch_bf16=ch_cf,
            cand_feat_alt_bf16=alt_cf,
            kernel_ops=kops_in,
        )
        return loss_val

    l_f_xla, g_f_xla = jax.value_and_grad(lambda p: _fork_loss(p, {}))(q4_params)
    l_f_t2, g_f_t2 = jax.value_and_grad(lambda p: _fork_loss(p, tr_ops))(q4_params)
    assert bool(jnp.isfinite(l_f_t2))
    assert abs(float(l_f_xla) - float(l_f_t2)) < 5.0e-2
    for k in ("layers.0.w_qgkv", "layers.3.w_down", "layers.3.b_graph", "final_norm.gamma"):
        _, f_cos, f_rel, f_max = _grad_cos_rel(g_f_xla[k], g_f_t2[k])
        assert (f_cos > 0.985 and f_rel < 0.12) or f_max < 3.0e-2, (
            f"4m fork_pair_loss grad mismatch on {k}: cos={f_cos:.5f}, rel={f_rel:.4f}"
        )
