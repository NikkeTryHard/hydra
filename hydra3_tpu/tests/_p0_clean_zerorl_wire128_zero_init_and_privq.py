from __future__ import annotations

try:
    from _p0_clean_zerorl_common import (
        Path,
        V72ModelConfig,
        forward_model,
        init_model_params,
        init_opt_state,
        jnp,
        load_opt_state_safetensors,
        load_safetensors_params,
        np,
        tempfile,
        time,
    )
except ModuleNotFoundError:
    from tests._p0_clean_zerorl_common import (
        Path,
        V72ModelConfig,
        forward_model,
        init_model_params,
        init_opt_state,
        jnp,
        load_opt_state_safetensors,
        load_safetensors_params,
        np,
        tempfile,
        time,
    )


def test_10_wire128_zero_init_compat_and_init_privq_from_actor() -> None:
    t0 = time.perf_counter()
    from hydra3_tpu.safetensors_io import (
        init_privq_from_actor,
        opt_state_to_numpy,
        params_to_numpy_f32,
        save_opt_state_numpy,
        save_safetensors_numpy,
    )

    a_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    q_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=True)
    W = a_cfg.width
    ap_new = init_model_params(a_cfg, seed=1120)
    qp_new = init_model_params(q_cfg, seed=1280)

    rng = np.random.default_rng(112128)
    # Construct genuine v5 ([W, 112] Actor, [W, 128] PrivQ) AND v4 ([W, 96] Actor, [W, 104] PrivQ)
    ap_v5_np = params_to_numpy_f32(ap_new)
    ap_v5_np["stem.w"] = np.ascontiguousarray(ap_v5_np["stem.w"][:, :112], dtype=np.float32)
    qp_v5_np = params_to_numpy_f32(qp_new)
    qp_v5_np["stem.w"] = np.ascontiguousarray(
        np.concatenate([qp_v5_np["stem.w"][:, :112], qp_v5_np["stem.w"][:, 128:144]], axis=1),
        dtype=np.float32,
    )

    ap_v4_np = params_to_numpy_f32(ap_new)
    ap_v4_np["stem.w"] = np.ascontiguousarray(ap_v4_np["stem.w"][:, :96], dtype=np.float32)
    qp_v4_np = params_to_numpy_f32(qp_new)
    qp_v4_np["stem.w"] = np.ascontiguousarray(
        np.concatenate([qp_v4_np["stem.w"][:, :96], qp_v4_np["stem.w"][:, 128:136]], axis=1),
        dtype=np.float32,
    )

    ap_v5_jax = {k: jnp.asarray(v) for k, v in ap_v5_np.items()}
    qp_v5_jax = {k: jnp.asarray(v) for k, v in qp_v5_np.items()}
    ap_v4_jax = {k: jnp.asarray(v) for k, v in ap_v4_np.items()}
    qp_v4_jax = {k: jnp.asarray(v) for k, v in qp_v4_np.items()}

    B = 4
    tok96 = jnp.asarray(rng.normal(0.0, 0.4, (B, 39, 96)).astype(np.float32), dtype=jnp.bfloat16)
    pub_96_112 = jnp.asarray(
        rng.normal(0.0, 0.4, (B, 39, 16)).astype(np.float32), dtype=jnp.bfloat16
    )
    tok112 = jnp.concatenate([tok96, pub_96_112], axis=-1)
    priv8 = jnp.asarray(rng.normal(0.0, 0.4, (B, 39, 8)).astype(np.float32), dtype=jnp.bfloat16)
    priv_8_16 = jnp.asarray(rng.normal(0.0, 0.4, (B, 39, 8)).astype(np.float32), dtype=jnp.bfloat16)
    priv16 = jnp.concatenate([priv8, priv_8_16], axis=-1)
    tok104 = jnp.concatenate([tok96, priv8], axis=-1)
    tok128_v5_cat = jnp.concatenate([tok112, priv16], axis=-1)

    # Wild non-zero values in newly added Stage-2B cols 112..127 (plus zeroed cols 112..127)
    extra_s2b = jnp.asarray(
        rng.normal(0.0, 25.0, (B, 39, 16)).astype(np.float32), dtype=jnp.bfloat16
    )
    zeros_16 = jnp.zeros((B, 39, 16), dtype=jnp.bfloat16)
    tok128_wild = jnp.concatenate([tok112, extra_s2b], axis=-1)
    tok128_zero = jnp.concatenate([tok112, zeros_16], axis=-1)
    tok144_wild_cat = jnp.concatenate([tok128_wild, priv16], axis=-1)
    tok144_zero_cat = jnp.concatenate([tok128_zero, priv16], axis=-1)

    ev = jnp.asarray(rng.integers(0, 1 << 20, size=(B, 72), dtype=np.uint32))
    el = jnp.asarray([0, 4, 15, 32], dtype=jnp.int32)
    desc_bk = np.full((B, 32, 16), -1, dtype=np.int8)
    for b in range(B):
        for k in range(5):
            desc_bk[b, k, 0] = k
            desc_bk[b, k, 1] = 1
            desc_bk[b, k, 3] = (b * 3 + k) % 34
    desc_bk_j = jnp.asarray(desc_bk)
    lcs_j = jnp.full((B,), 5, dtype=jnp.int32)

    with tempfile.TemporaryDirectory() as td:
        # 1. v5 (112 -> 128 Actor, 128 -> 144 PrivQ with 112..127 -> 128..143 shift!)
        p_a5 = Path(td) / "actor_v5_112.safetensors"
        p_q5 = Path(td) / "privq_v5_128.safetensors"
        save_safetensors_numpy(p_a5, ap_v5_np)
        save_safetensors_numpy(p_q5, qp_v5_np)

        ap_v5_loaded = load_safetensors_params(p_a5, a_cfg, strict=True)
        qp_v5_loaded = load_safetensors_params(p_q5, q_cfg, strict=True)

        assert ap_v5_loaded["stem.w"].shape == (W, 128)
        assert qp_v5_loaded["stem.w"].shape == (W, 144)
        assert np.array_equal(np.asarray(ap_v5_loaded["stem.w"][:, :112]), ap_v5_np["stem.w"])
        assert float(jnp.max(jnp.abs(ap_v5_loaded["stem.w"][:, 112:]))) == 0.0
        assert np.array_equal(
            np.asarray(qp_v5_loaded["stem.w"][:, :112]), qp_v5_np["stem.w"][:, :112]
        )
        assert float(jnp.max(jnp.abs(qp_v5_loaded["stem.w"][:, 112:128]))) == 0.0
        assert np.array_equal(
            np.asarray(qp_v5_loaded["stem.w"][:, 128:144]), qp_v5_np["stem.w"][:, 112:128]
        )

        # Step-0 Actor v5->v6 parity: exact 0.0 max|dL| (both zeroed & wild cols 112..127)
        out_a5_ref = forward_model(
            ap_v5_jax,
            a_cfg,
            tok112,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        out_a6_wild = forward_model(
            ap_v5_loaded,
            a_cfg,
            tok128_wild,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        out_a6_zero = forward_model(
            ap_v5_loaded,
            a_cfg,
            tok128_zero,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        for field in (
            "encoded",
            "action_logits",
            "rank4_logits",
            "hlgauss_logits",
            "b1_logits",
            "b2_wait_logits",
            "b2_danger_logits",
        ):
            v_ref = getattr(out_a5_ref, field)
            v_w = getattr(out_a6_wild, field)
            v_z = getattr(out_a6_zero, field)
            assert v_ref is not None and v_w is not None and v_z is not None
            dw = float(jnp.max(jnp.abs(v_ref.astype(jnp.float32) - v_w.astype(jnp.float32))))
            dz = float(jnp.max(jnp.abs(v_ref.astype(jnp.float32) - v_z.astype(jnp.float32))))
            assert dw == 0.0 and dz == 0.0, (
                f"Actor v5 112->128 step-0 mismatch on {field}: dw={dw}, dz={dz}"
            )

        # Step-0 PrivQ v5->v6 parity (concat 144 AND split 128+16): exact 0.0 max|dQ|!
        out_q5_cat = forward_model(
            qp_v5_jax,
            q_cfg,
            tok128_v5_cat,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        out_q6_wild_cat = forward_model(
            qp_v5_loaded,
            q_cfg,
            tok144_wild_cat,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        out_q6_zero_cat = forward_model(
            qp_v5_loaded,
            q_cfg,
            tok144_zero_cat,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        out_q5_spl = forward_model(
            qp_v5_jax,
            q_cfg,
            tok112,
            tokens_priv_extra_bf16=priv16,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        out_q6_wild_spl = forward_model(
            qp_v5_loaded,
            q_cfg,
            tok128_wild,
            tokens_priv_extra_bf16=priv16,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        out_q6_zero_spl = forward_model(
            qp_v5_loaded,
            q_cfg,
            tok128_zero,
            tokens_priv_extra_bf16=priv16,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        for field in (
            "encoded",
            "action_logits",
            "q_rank4_logits",
            "rank4_logits",
            "hlgauss_logits",
        ):
            dcw = float(
                jnp.max(
                    jnp.abs(
                        getattr(out_q5_cat, field).astype(jnp.float32)
                        - getattr(out_q6_wild_cat, field).astype(jnp.float32)
                    )
                )
            )
            dcz = float(
                jnp.max(
                    jnp.abs(
                        getattr(out_q5_cat, field).astype(jnp.float32)
                        - getattr(out_q6_zero_cat, field).astype(jnp.float32)
                    )
                )
            )
            dsw = float(
                jnp.max(
                    jnp.abs(
                        getattr(out_q5_spl, field).astype(jnp.float32)
                        - getattr(out_q6_wild_spl, field).astype(jnp.float32)
                    )
                )
            )
            dsz = float(
                jnp.max(
                    jnp.abs(
                        getattr(out_q5_spl, field).astype(jnp.float32)
                        - getattr(out_q6_zero_spl, field).astype(jnp.float32)
                    )
                )
            )
            assert dcw == 0.0 and dcz == 0.0 and dsw == 0.0 and dsz == 0.0, (
                f"PrivQ v5 128->144 step-0 mismatch on {field}: "
                f"dcw={dcw}, dcz={dcz}, dsw={dsw}, dsz={dsz}"
            )

        # 2. v5 opt_state zero-init expansion ([W,112]->[W,128] Actor AND [W,128]->[W,144] PrivQ!)
        opt_a_new = init_opt_state(ap_new, a_cfg, use_muon=True)
        opt_a_np = opt_state_to_numpy(opt_a_new)
        m_a5 = np.arange(W * 112, dtype=np.float32).reshape(W, 112) + 1.0
        v_a5 = np.arange(W * 112, dtype=np.float32).reshape(W, 112) * 0.5 + 2.0
        opt_a_np["adam_m.stem.w"] = m_a5
        opt_a_np["adam_v.stem.w"] = v_a5
        p_oa5 = Path(td) / "actor_opt_v5_112.safetensors"
        save_opt_state_numpy(p_oa5, opt_a_np)
        opt_a5_rt = load_opt_state_safetensors(p_oa5, ap_v5_loaded, a_cfg, use_muon=True)
        assert opt_a5_rt.adam_m["stem.w"].shape == (W, 128)
        assert np.array_equal(np.asarray(opt_a5_rt.adam_m["stem.w"][:, :112]), m_a5)
        assert float(jnp.max(jnp.abs(opt_a5_rt.adam_m["stem.w"][:, 112:]))) == 0.0
        assert np.array_equal(np.asarray(opt_a5_rt.adam_v["stem.w"][:, :112]), v_a5)
        assert float(jnp.max(jnp.abs(opt_a5_rt.adam_v["stem.w"][:, 112:]))) == 0.0

        opt_q_new = init_opt_state(qp_new, q_cfg, use_muon=True)
        opt_q_np = opt_state_to_numpy(opt_q_new)
        m_q5 = np.arange(W * 128, dtype=np.float32).reshape(W, 128) + 3.0
        v_q5 = np.arange(W * 128, dtype=np.float32).reshape(W, 128) * 0.25 + 5.0
        opt_q_np["adam_m.stem.w"] = m_q5
        opt_q_np["adam_v.stem.w"] = v_q5
        p_oq5 = Path(td) / "privq_opt_v5_128.safetensors"
        save_opt_state_numpy(p_oq5, opt_q_np)
        opt_q5_rt = load_opt_state_safetensors(p_oq5, qp_v5_loaded, q_cfg, use_muon=True)
        assert opt_q5_rt.adam_m["stem.w"].shape == (W, 144)
        assert np.array_equal(np.asarray(opt_q5_rt.adam_m["stem.w"][:, :112]), m_q5[:, :112])
        assert float(jnp.max(jnp.abs(opt_q5_rt.adam_m["stem.w"][:, 112:128]))) == 0.0
        assert np.array_equal(np.asarray(opt_q5_rt.adam_m["stem.w"][:, 128:144]), m_q5[:, 112:128])
        assert np.array_equal(np.asarray(opt_q5_rt.adam_v["stem.w"][:, :112]), v_q5[:, :112])
        assert float(jnp.max(jnp.abs(opt_q5_rt.adam_v["stem.w"][:, 112:128]))) == 0.0
        assert np.array_equal(np.asarray(opt_q5_rt.adam_v["stem.w"][:, 128:144]), v_q5[:, 112:128])

        # 3. v4 (96 -> 128 Actor, 104 -> 144 PrivQ with 96..103 -> 128..135 shift!)
        p_a4 = Path(td) / "actor_v4_96.safetensors"
        p_q4 = Path(td) / "privq_v4_104.safetensors"
        save_safetensors_numpy(p_a4, ap_v4_np)
        save_safetensors_numpy(p_q4, qp_v4_np)
        ap_v4_loaded = load_safetensors_params(p_a4, a_cfg, strict=True)
        qp_v4_loaded = load_safetensors_params(p_q4, q_cfg, strict=True)
        assert ap_v4_loaded["stem.w"].shape == (W, 128)
        assert np.array_equal(np.asarray(ap_v4_loaded["stem.w"][:, :96]), ap_v4_np["stem.w"])
        assert float(jnp.max(jnp.abs(ap_v4_loaded["stem.w"][:, 96:]))) == 0.0
        assert qp_v4_loaded["stem.w"].shape == (W, 144)
        assert np.array_equal(
            np.asarray(qp_v4_loaded["stem.w"][:, :96]), qp_v4_np["stem.w"][:, :96]
        )
        assert float(jnp.max(jnp.abs(qp_v4_loaded["stem.w"][:, 96:128]))) == 0.0
        assert np.array_equal(
            np.asarray(qp_v4_loaded["stem.w"][:, 128:136]), qp_v4_np["stem.w"][:, 96:104]
        )
        assert float(jnp.max(jnp.abs(qp_v4_loaded["stem.w"][:, 136:144]))) == 0.0

        out_a4_ref = forward_model(
            ap_v4_jax,
            a_cfg,
            tok96,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        out_a4_exp = forward_model(
            ap_v4_loaded,
            a_cfg,
            tok128_wild,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        assert (
            float(
                jnp.max(
                    jnp.abs(
                        out_a4_ref.action_logits.astype(jnp.float32)
                        - out_a4_exp.action_logits.astype(jnp.float32)
                    )
                )
            )
            == 0.0
        )

        out_q4_ref = forward_model(
            qp_v4_jax,
            q_cfg,
            tok104,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        out_q4_exp = forward_model(
            qp_v4_loaded,
            q_cfg,
            tok144_wild_cat,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        assert (
            float(
                jnp.max(
                    jnp.abs(
                        out_q4_ref.action_logits.astype(jnp.float32)
                        - out_q4_exp.action_logits.astype(jnp.float32)
                    )
                )
            )
            == 0.0
        )

    # init_privq_from_actor: Actor 0..127 -> PrivQ 0..127, 128..143 zeroed, exact 0.0 public value parity!
    qp_from_a = init_privq_from_actor(ap_new, q_cfg, seed=77)
    assert qp_from_a["stem.w"].shape == (W, 144)
    assert float(jnp.max(jnp.abs(qp_from_a["stem.w"][:, :128] - ap_new["stem.w"]))) == 0.0
    assert float(jnp.max(jnp.abs(qp_from_a["stem.w"][:, 128:]))) == 0.0
    assert float(jnp.max(jnp.abs(qp_from_a["scorer.w_q_rank4"]))) == 0.0
    assert float(jnp.max(jnp.abs(qp_from_a["scorer.w_out"]))) == 0.0

    out_a_ref = forward_model(
        ap_new,
        a_cfg,
        tok128_wild,
        events_u32=ev,
        event_lens=el,
        desc_bk=desc_bk_j,
        legal_counts=lcs_j,
        return_dense_bk=True,
        skip_belief_heads=True,
    )
    out_q_fa = forward_model(
        qp_from_a,
        q_cfg,
        tok128_wild,
        tokens_priv_extra_bf16=priv16,
        events_u32=ev,
        event_lens=el,
        desc_bk=desc_bk_j,
        legal_counts=lcs_j,
        return_dense_bk=True,
    )
    for field in ("encoded", "rank4_logits", "hlgauss_logits"):
        diff = float(
            jnp.max(
                jnp.abs(
                    getattr(out_a_ref, field).astype(jnp.float32)
                    - getattr(out_q_fa, field).astype(jnp.float32)
                )
            )
        )
        assert diff == 0.0, f"init_privq_from_actor mismatch on {field}: {diff}"

    print(
        f"[PASS] 10. Legacy v5 [W,112]->[W,128]/[W,128]->[W,144] & v4 [W,96]/[W,104] zero-init 0.0 delta + opt_state + init_privq_from_actor [{time.perf_counter() - t0:.2f}s]"
    )
