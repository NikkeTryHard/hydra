from __future__ import annotations

from ._critic_assign4x4_birkhoff_gauge_and_config import (
    _load_privq_calib_module,
    _load_train_tpu_v72_module,
    _make_tiny_cfg,
)
from ._h3_ca4_common import (
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    S4_PERM_MATRICES,
    SEQ_LEN,
    Path,
    V72ModelConfig,
    critic_assign4x4_ce_loss,
    forward_model,
    init_model_params,
    jax,
    jnp,
    math,
    np,
    payoff_vector,
    rank4_soft_ce_loss,
    save_safetensors_params,
    tempfile,
)


def test_i_p1_2_resume_new_stage_assign4x4_lifecycle() -> None:
    """Test (i): P1-2 --resume-dir / --new-stage / --init-privq / pre-Wave-49A lifecycle."""
    tmod = _load_train_tpu_v72_module()
    cfg_plain = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=True, critic_assign4x4=False)
    cfg_assign = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=True, critic_assign4x4=True)
    p_plain = init_model_params(cfg_plain, seed=301)
    p_assign = init_model_params(cfg_assign, seed=302)

    with tempfile.TemporaryDirectory(prefix="test_assign4x4_p1_2_") as td:
        tmp = Path(td)
        plain_ckpt = tmp / "plain_privq.safetensors"
        assign_ckpt = tmp / "assign4x4_privq.safetensors"
        save_safetensors_params(plain_ckpt, p_plain, cfg=cfg_plain)
        save_safetensors_params(assign_ckpt, p_assign, cfg=cfg_assign)

        # Build an on-disk pre-Wave-49A resume bundle dir (plain privq.latest.safetensors, no key)
        pre_w49a_dir = tmp / "pre_w49a_bundle"
        (pre_w49a_dir / "resume_bundle").mkdir(parents=True)
        save_safetensors_params(
            pre_w49a_dir / "resume_bundle" / "privq.latest.safetensors", p_plain, cfg=cfg_plain
        )

        # (a) --resume-dir <head_bundle with critic_assign4x4=False> --new-stage --critic-assign4x4
        # into a fresh out_dir MUST succeed without conflict.
        fresh_out = tmp / "stage2_out"
        args_a = tmod.parse_args(
            [
                "--tables-dir",
                str(tmp),
                "--out-dir",
                str(fresh_out),
                "--preset",
                "4m_nogru",
                "--resume-dir",
                str(pre_w49a_dir),
                "--new-stage",
                "--critic-assign4x4",
            ]
        )
        same_dir_a = bool(pre_w49a_dir.resolve() == fresh_out.resolve())
        do_reset_a = bool(args_a.new_stage and (not same_dir_a))
        assert same_dir_a is False and do_reset_a is True
        tmod._reconcile_resume_arch_flags(
            args_a,
            {"arch": "4m_nogru", "critic_assign4x4": False},
            {},
            resume_dir=pre_w49a_dir,
            allow_critic_assign4x4_transition=do_reset_a,
            privq_ckpt_path=pre_w49a_dir / "resume_bundle" / "privq.latest.safetensors",
        )
        assert args_a.critic_assign4x4 is True
        _, privq_cfg_a = tmod.resolve_rl_model_configs(
            args_a,
            init_privq_path=str(pre_w49a_dir / "resume_bundle" / "privq.latest.safetensors"),
        )
        assert privq_cfg_a.uses_critic_assign4x4 is True
        _, rescaled_a = tmod.maybe_rescale_privq_assign4x4_warmstart(
            p_plain,
            privq_cfg_a,
            source_ckpt_path=str(pre_w49a_dir / "resume_bundle" / "privq.latest.safetensors"),
            is_resume=bool(args_a.resume_dir and (not do_reset_a)),
        )
        assert rescaled_a is True

        # (b) True in-place resume of a pre-Wave-49A bundle lacking critic_assign4x4 key
        # (WITHOUT --new-stage) + --critic-assign4x4 MUST fail closed with ValueError.
        args_b = tmod.parse_args(
            [
                "--tables-dir",
                str(tmp),
                "--out-dir",
                str(tmp / "resume_out"),
                "--preset",
                "4m_nogru",
                "--resume-dir",
                str(pre_w49a_dir),
                "--critic-assign4x4",
            ]
        )
        for privq_arg in (None, pre_w49a_dir / "resume_bundle" / "privq.latest.safetensors"):
            raised_b = False
            try:
                tmod._reconcile_resume_arch_flags(
                    args_b,
                    {"arch": "4m_nogru"},
                    {"arch": "4m_nogru"},
                    resume_dir=pre_w49a_dir,
                    allow_critic_assign4x4_transition=False,
                    privq_ckpt_path=privq_arg,
                )
            except ValueError as exc:
                raised_b = "critic_assign4x4" in str(exc)
            assert raised_b, (
                "Expected ValueError when resuming pre-Wave-49A bundle with --critic-assign4x4 "
                f"(privq_ckpt_path={privq_arg!r})"
            )

        # Also verify same-out-dir resume with --new-stage + --critic-assign4x4 fails closed
        # because same_out_dir_resume disables do_new_stage_reset.
        args_b_same = tmod.parse_args(
            [
                "--tables-dir",
                str(tmp),
                "--out-dir",
                str(pre_w49a_dir),
                "--preset",
                "4m_nogru",
                "--resume-dir",
                str(pre_w49a_dir),
                "--new-stage",
                "--critic-assign4x4",
            ]
        )
        same_dir_b = bool(pre_w49a_dir.resolve() == Path(args_b_same.out_dir).resolve())
        do_reset_b = bool(args_b_same.new_stage and (not same_dir_b))
        assert same_dir_b is True and do_reset_b is False
        raised_b_same = False
        try:
            tmod._reconcile_resume_arch_flags(
                args_b_same,
                {"arch": "4m_nogru"},
                {},
                resume_dir=pre_w49a_dir,
                allow_critic_assign4x4_transition=do_reset_b,
                privq_ckpt_path=pre_w49a_dir / "resume_bundle" / "privq.latest.safetensors",
            )
        except ValueError as exc:
            raised_b_same = "critic_assign4x4" in str(exc)
        assert raised_b_same, "Expected ValueError on same-out-dir resume with --critic-assign4x4"

        # (c) --resume-dir <assign4x4_bundle> --new-stage --init-privq <plain_ckpt>
        # without explicit --critic-assign4x4 MUST NOT force args.critic_assign4x4=True.
        assign_dir = tmp / "assign4x4_bundle"
        (assign_dir / "resume_bundle").mkdir(parents=True)
        save_safetensors_params(
            assign_dir / "resume_bundle" / "privq.latest.safetensors", p_assign, cfg=cfg_assign
        )
        args_c = tmod.parse_args(
            [
                "--tables-dir",
                str(tmp),
                "--out-dir",
                str(tmp / "stage_plain_out"),
                "--preset",
                "4m_nogru",
                "--resume-dir",
                str(assign_dir),
                "--new-stage",
                "--init-privq",
                str(plain_ckpt),
            ]
        )
        tmod._reconcile_resume_arch_flags(
            args_c,
            {"arch": "4m_nogru", "critic_assign4x4": True},
            {"arch": "4m_nogru", "critic_assign4x4": True},
            resume_dir=assign_dir,
            allow_critic_assign4x4_transition=True,
            privq_ckpt_path=assign_dir / "resume_bundle" / "privq.latest.safetensors",
        )
        assert args_c.critic_assign4x4 is False
        assert tmod.resolve_privq_critic_assign4x4(args_c, init_privq_path=str(plain_ckpt)) is False
        assert args_c.critic_assign4x4 is False

        # Conversely, when --init-privq points to an assign4x4 ckpt, resolve_privq_critic_assign4x4
        # auto-enables critic_assign4x4=True from that effective checkpoint.
        args_c2 = tmod.parse_args(
            [
                "--tables-dir",
                str(tmp),
                "--out-dir",
                str(tmp / "stage_assign_out"),
                "--preset",
                "4m_nogru",
                "--resume-dir",
                str(assign_dir),
                "--new-stage",
                "--init-privq",
                str(assign_ckpt),
            ]
        )
        tmod._reconcile_resume_arch_flags(
            args_c2,
            {"arch": "4m_nogru", "critic_assign4x4": True},
            {},
            resume_dir=assign_dir,
            allow_critic_assign4x4_transition=True,
        )
        assert args_c2.critic_assign4x4 is False
        assert (
            tmod.resolve_privq_critic_assign4x4(args_c2, init_privq_path=str(assign_ckpt)) is True
        )
        assert args_c2.critic_assign4x4 is True

        # Without --init-privq override on --new-stage, bundle's critic_assign4x4=True is preserved.
        args_c3 = tmod.parse_args(
            [
                "--tables-dir",
                str(tmp),
                "--out-dir",
                str(tmp / "stage_keep_out"),
                "--preset",
                "4m_nogru",
                "--resume-dir",
                str(assign_dir),
                "--new-stage",
            ]
        )
        tmod._reconcile_resume_arch_flags(
            args_c3,
            {"arch": "4m_nogru", "critic_assign4x4": True},
            {},
            resume_dir=assign_dir,
            allow_critic_assign4x4_transition=True,
        )
        assert args_c3.critic_assign4x4 is True


def test_j_p2_a_privq_search_calib_assign4x4_loss() -> None:
    """Test (j): P2-A train_privq_search_calib.privq_calib_loss routes critic_assign4x4_ce_loss."""
    cmod = _load_privq_calib_module()
    rng = np.random.default_rng(20270102)
    B = 4
    cfg_on = _make_tiny_cfg(is_priv_qcritic=True, critic_assign4x4=True)
    cfg_off = _make_tiny_cfg(is_priv_qcritic=True, critic_assign4x4=False)
    p = init_model_params(cfg_on, seed=91)
    p["critic.w_rank4"] = jnp.asarray(
        rng.normal(0.0, 0.8, size=(16, cfg_on.width)).astype(np.float32)
    )
    p["critic.b_rank4"] = jnp.asarray(rng.normal(0.0, 0.4, size=(16,)).astype(np.float32))

    tok_pub = jnp.asarray(
        rng.normal(0.0, 0.35, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    priv_ext = jnp.asarray(
        rng.normal(0.0, 0.35, size=(B, SEQ_LEN, PRIV_EXTRA_COLS)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    ev = jnp.zeros((B, cfg_on.max_events), dtype=jnp.uint32)
    el = jnp.zeros((B,), dtype=jnp.int32)
    ch_desc = np.full((B, 16), -1, dtype=np.int8)
    ch_desc[:, 0] = 0
    ch_desc[:, 1] = 1
    ch_desc[:, 3] = 0
    ch_desc[:, 7] = 0
    ch_desc_j = jnp.asarray(ch_desc)

    perm_idx = np.array([2, 8, 15, 21], dtype=np.int32)
    term_oh = S4_PERM_MATRICES[perm_idx].astype(np.float32)
    term_rel_rank4 = np.argmax(term_oh, axis=-1).astype(np.int32)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)
    term_ret_u = jnp.sum(jnp.asarray(term_oh)[:, 0, :] * u4[None, :], axis=-1)

    batch = {
        "tok_pub_u16": tok_pub,
        "priv_extra_u16": priv_ext,
        "events_u32": ev,
        "event_lens": el,
        "chosen_desc_i8": ch_desc_j,
        "fatal_desc_i8": ch_desc_j,
        "has_fatal_ron": jnp.zeros((B,), dtype=jnp.bool_),
        "u_ron_cf": jnp.zeros((B,), dtype=jnp.float32),
        "p_base4": jnp.zeros((B, 4), dtype=jnp.float32),
        "term_rel_rank4": jnp.asarray(term_rel_rank4, dtype=jnp.int32),
        "term_ret_u": term_ret_u,
        "hlgauss_tgt": jnp.zeros((B,), dtype=jnp.float32),
        "hlgauss_mask": jnp.zeros((B,), dtype=jnp.float32),
    }

    out_on = forward_model(
        p,
        cfg_on,
        tok_pub,
        tokens_priv_extra_bf16=priv_ext,
        events_u32=ev,
        event_lens=el,
        chosen_desc_i8=ch_desc_j,
        u4=u4,
        skip_value_head=False,
        skip_belief_heads=True,
        emit_regret_head=False,
        fix_qmse_jacobian=True,
        kernel_ops={},
    )
    assert out_on.assign4x4_logits is not None
    ref_assign_ce = float(critic_assign4x4_ce_loss(out_on.assign4x4_logits, jnp.asarray(term_oh)))

    (_, aux_on), g_on = jax.value_and_grad(
        lambda params: cmod.privq_calib_loss(
            params, cfg_on, batch, u4, ron_cf_weight=0.0, safe_anchor_weight=0.0, kernel_ops={}
        ),
        has_aux=True,
    )(p)
    assert math.isclose(float(aux_on["l_v_rk4"]), ref_assign_ce, abs_tol=1.0e-6)
    assert bool(jnp.all(jnp.isfinite(g_on["critic.w_rank4"])))
    assert float(jnp.linalg.norm(g_on["critic.w_rank4"])) > 1.0e-5

    out_off = forward_model(
        p,
        cfg_off,
        tok_pub,
        tokens_priv_extra_bf16=priv_ext,
        events_u32=ev,
        event_lens=el,
        chosen_desc_i8=ch_desc_j,
        u4=u4,
        skip_value_head=False,
        skip_belief_heads=True,
        emit_regret_head=False,
        fix_qmse_jacobian=True,
        kernel_ops={},
    )
    assert out_off.rank4_logits is not None
    ref_plain_ce = float(rank4_soft_ce_loss(out_off.rank4_logits, jnp.asarray(term_oh)))
    _, aux_off = cmod.privq_calib_loss(
        p, cfg_off, batch, u4, ron_cf_weight=0.0, safe_anchor_weight=0.0, kernel_ops={}
    )
    assert math.isclose(float(aux_off["l_v_rk4"]), ref_plain_ce, abs_tol=1.0e-6)
