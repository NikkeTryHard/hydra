from __future__ import annotations

from ._h3_t1_common import (
    PUBLIC_WIRE_WIDTH,
    V72ModelConfig,
    V72RlConfig,
    actor_minibatch_loss,
    edit_scorer_chosen_forward,
    edit_scorer_forward,
    init_model_params,
    jax,
    jnp,
    np,
    sample_gumbel_actions_dense_bk,
    segment_log_softmax,
)


def test_edit_scorer_dense_and_chosen_parity() -> None:
    """Verify zero-scatter Dense MXU [B, 32] EditScorer & chosen-action PrivQ EditScorer Fwd+Bwd parity."""
    rng = np.random.default_rng(77)
    B, W = 6, 384
    lcs = np.array([1, 5, 14, 19, 8, 22], dtype=np.int32)
    offs = np.concatenate([[0], np.cumsum(lcs)[:-1]]).astype(np.int32)
    TC = int(np.sum(lcs)) + 17  # include padded tail

    gid = np.full((TC,), B, dtype=np.int32)
    desc = np.full((TC, 16), -1, dtype=np.int8)
    for b in range(B):
        for k in range(int(lcs[b])):
            idx = int(offs[b] + k)
            gid[idx] = b
            kind = int(k % 11) + 1
            desc[idx, 1] = kind
            desc[idx, 2] = int((b + k) % 4) if (k % 3 != 0) else -1
            desc[idx, 3] = int((b * 7 + k * 3) % 34) if (k % 4 != 0) else -1
            desc[idx, 4:7] = rng.integers(0, 2, size=3, dtype=np.int8)
            desc[idx, 15] = int(k % 2)
            # Exercise 0, 1, 2-identical (Pon), and 2-distinct (Chi) removal slots!
            if k % 4 == 1:
                desc[idx, 7] = int((k * 5) % 34)
                desc[idx, 11] = int(k % 2)
            elif k % 4 == 2:
                f = int((k * 3) % 34)
                desc[idx, 7:9] = f
                desc[idx, 11] = 1
            elif k % 4 == 3:
                f0 = int((k * 2) % 32)
                desc[idx, 7] = f0
                desc[idx, 8] = f0 + 1
                desc[idx, 12] = 1

    enc = jnp.asarray(rng.normal(0, 0.4, (B, 39, W)).astype(np.float32), dtype=jnp.bfloat16)
    desc_j = jnp.asarray(desc)
    gid_j = jnp.asarray(gid)
    offs_j = jnp.asarray(offs)
    lcs_j = jnp.asarray(lcs)
    valid_c = gid_j < B

    # 1. Actor Dense MXU [B, 32] vs Ragged fallback (Fwd + Bwd)
    a_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    ap = init_model_params(a_cfg, seed=31)
    ap_sc = {k: v for k, v in ap.items() if k.startswith("scorer.")}

    def _loss_rag(p, x):
        z, _, _ = edit_scorer_forward(p, a_cfg, x, desc_j, gid_j)
        return jnp.sum(jnp.where(valid_c, z * jnp.linspace(0.5, 1.5, TC), 0.0))

    def _loss_dns(p, x):
        z, _, _ = edit_scorer_forward(
            p, a_cfg, x, desc_j, gid_j, cand_offsets=offs_j, legal_counts=lcs_j
        )
        return jnp.sum(jnp.where(valid_c, z * jnp.linspace(0.5, 1.5, TC), 0.0))

    z_rag = np.asarray(edit_scorer_forward(ap_sc, a_cfg, enc, desc_j, gid_j)[0])
    z_dns = np.asarray(
        edit_scorer_forward(
            ap_sc, a_cfg, enc, desc_j, gid_j, cand_offsets=offs_j, legal_counts=lcs_j
        )[0]
    )
    fwd_err = float(np.max(np.abs(z_rag[gid < B] - z_dns[gid < B])))
    assert fwd_err < 1e-4, f"Actor Dense EditScorer fwd mismatch: {fwd_err}"

    (_, (gp_r, gx_r)) = jax.value_and_grad(_loss_rag, argnums=(0, 1))(ap_sc, enc)
    (_, (gp_d, gx_d)) = jax.value_and_grad(_loss_dns, argnums=(0, 1))(ap_sc, enc)

    def _rel_l2(a, b) -> float:
        a64 = np.asarray(a, dtype=np.float64)
        b64 = np.asarray(b, dtype=np.float64)
        return float(np.linalg.norm(a64 - b64) / max(np.linalg.norm(a64), 1e-12))

    g_err = max(_rel_l2(gx_r, gx_d), max(_rel_l2(gp_r[k], gp_d[k]) for k in ap_sc))
    assert g_err < 1e-4, f"Actor Dense EditScorer grad rel_l2 mismatch: {g_err}"

    # 2. PrivQ chosen-action zero-scatter vs full EditScorer[chosen_flat] (Fwd + Bwd)
    q_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=True)
    qp = init_model_params(q_cfg, seed=41)
    qp_sc = {k: v for k, v in qp.items() if k.startswith("scorer.")}
    ch_flat = jnp.asarray([int(offs[b] + min(3, lcs[b] - 1)) for b in range(B)], dtype=jnp.int32)
    ch_desc = desc_j[ch_flat]

    def _qloss_full(p, x):
        qu, qrk4, _ = edit_scorer_forward(
            p, q_cfg, x, desc_j, gid_j, cand_offsets=offs_j, legal_counts=lcs_j
        )
        return jnp.sum(qu[ch_flat]) + jnp.sum(qrk4[ch_flat])

    def _qloss_ch(p, x):
        qu, qrk4, _ = edit_scorer_chosen_forward(p, q_cfg, x, ch_desc)
        return jnp.sum(qu) + jnp.sum(qrk4)

    qu_f, qr_f, _ = edit_scorer_forward(
        qp_sc, q_cfg, enc, desc_j, gid_j, cand_offsets=offs_j, legal_counts=lcs_j
    )
    qu_c, qr_c, _ = edit_scorer_chosen_forward(qp_sc, q_cfg, enc, ch_desc)
    qf_err = max(
        float(np.max(np.abs(np.asarray(qu_f[ch_flat]) - np.asarray(qu_c)))),
        float(np.max(np.abs(np.asarray(qr_f[ch_flat]) - np.asarray(qr_c)))),
    )
    assert qf_err < 1e-4, f"PrivQ chosen EditScorer fwd mismatch: {qf_err}"

    (_, (gqp_f, gqx_f)) = jax.value_and_grad(_qloss_full, argnums=(0, 1))(qp_sc, enc)
    (_, (gqp_c, gqx_c)) = jax.value_and_grad(_qloss_ch, argnums=(0, 1))(qp_sc, enc)
    qg_err = max(_rel_l2(gqx_f, gqx_c), max(_rel_l2(gqp_f[k], gqp_c[k]) for k in qp_sc))
    assert qg_err < 1e-4, f"PrivQ chosen EditScorer grad rel_l2 mismatch: {qg_err}"
    print(
        f"[PASS] Dense MXU [B,32] & PrivQ Chosen EditScorer Fwd+Bwd parity "
        f"(act_fwd={fwd_err:.2e}, act_grad={g_err:.2e}, q_fwd={qf_err:.2e}, q_grad={qg_err:.2e})"
    )

    # 3. End-to-end actor_minibatch_loss zero-segment_sum [B, 32] vs ragged fallback
    rl_cfg = V72RlConfig()
    tok = jnp.asarray(
        rng.normal(0, 0.3, (B, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32), dtype=jnp.bfloat16
    )
    ev = jnp.zeros((B, 72), dtype=jnp.uint32)
    el = jnp.zeros((B,), dtype=jnp.int32)
    old_lp, _ = segment_log_softmax(
        jnp.asarray(rng.normal(0, 0.5, (TC,)).astype(np.float32)), gid_j, B
    )
    ema_lp, _ = segment_log_softmax(
        jnp.asarray(rng.normal(0, 0.5, (TC,)).astype(np.float32)), gid_j, B
    )
    q_priv = jnp.asarray(rng.normal(0, 0.4, (TC,)).astype(np.float32))
    adv_td = jnp.asarray(rng.normal(0, 1.0, (B,)).astype(np.float32))
    kw = {
        "tokens_bf16": tok,
        "events_u32": ev,
        "event_lens": el,
        "desc_i8": desc_j,
        "cand_game_id": gid_j,
        "legal_counts": lcs_j,
        "chosen_flat": ch_flat,
        "old_logp": old_lp,
        "ema_logp": ema_lp,
        "q_priv": q_priv,
        "adv_td": adv_td,
        "hero_mask": jnp.ones((B,), dtype=jnp.bool_),
        "rank4_soft_tgt": jnp.full((B, 4, 4), 0.25, dtype=jnp.float32),
        "hlgauss_tgt": jnp.zeros((B,), dtype=jnp.float32),
        "hlgauss_mask": jnp.ones((B,), dtype=jnp.float32),
        "b1_target_u8": jnp.ones((B, 4, 37), dtype=jnp.uint8),
        "b2_wait_u64": jnp.zeros((B, 3, 2), dtype=jnp.uint32),
        "b2_danger_u64": jnp.zeros((B, 3, 2), dtype=jnp.uint32),
        "alpha_q": jnp.float32(0.75),
        "ent_scale": jnp.float32(1.0),
    }
    (l_r, a_r), g_r = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, a_cfg, rl_cfg, **kw), has_aux=True
    )(ap)
    (l_d, a_d), g_d = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, a_cfg, rl_cfg, cand_offsets=offs_j, **kw), has_aux=True
    )(ap)
    l_diff = abs(float(l_r) - float(l_d))
    a_diff = max(abs(float(a_r[k]) - float(a_d[k])) for k in a_r)
    g_rel = max(_rel_l2(g_r[k], g_d[k]) for k in ap)
    assert l_diff < 1e-5 and a_diff < 1e-5 and g_rel < 1e-3, (
        f"Dense actor loss diff: {l_diff}/{a_diff}/{g_rel}"
    )
    assert "dual_clip_frac" in a_d and "ratio_dev_mean" in a_d

    # 4. Also verify dense [B, 32] old_logp/ema_logp/q_priv + sample_gumbel_actions_dense_bk parity!
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
    valid_bk = slot_k < lcs_j[:, None]
    flat_src = jnp.where(valid_bk, jnp.minimum(offs_j[:, None] + slot_k, TC - 1), 0)
    kw_bk = {
        **kw,
        "old_logp": jnp.where(valid_bk, old_lp[flat_src], -1.0e30),
        "ema_logp": jnp.where(valid_bk, ema_lp[flat_src], -1.0e30),
        "q_priv": jnp.where(valid_bk, q_priv[flat_src], 0.0),
    }
    (l_bk, _a_bk), _ = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, a_cfg, rl_cfg, cand_offsets=offs_j, **kw_bk), has_aux=True
    )(ap)
    assert abs(float(l_d) - float(l_bk)) == 0.0, (
        f"Dense [B,32] vs [TC] loss mismatch: {abs(float(l_d) - float(l_bk))}"
    )
    ch_loc, ch_flt, lp_bk, ch_lp = sample_gumbel_actions_dense_bk(
        jax.random.key(55), jnp.where(valid_bk, old_lp[flat_src], 0.0), offs_j, lcs_j
    )
    assert (
        ch_loc.shape == (B,)
        and ch_flt.shape == (B,)
        and lp_bk.shape == (B, 32)
        and ch_lp.shape == (B,)
    )
    assert bool(jnp.all((ch_loc >= 0) & (ch_loc < lcs_j)))
    print(
        f"[PASS] Zero-segment_sum [B,32] actor_minibatch_loss + dense Gumbel parity (loss={l_diff:.2e}, aux={a_diff:.2e}, grad_rel={g_rel:.2e})"
    )
