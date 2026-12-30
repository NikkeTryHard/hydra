from __future__ import annotations

try:
    from _search_opd_tpu_common import (
        DESC_COL_DECLARE_RIICHI,
        DESC_COL_KIND,
        KIND_CHI,
        KIND_PASS,
        KIND_RIICHI_DISCARD,
        MAX_ACTIONS_BK,
        PRIV_EXTRA_COLS,
        SEQ_LEN,
        TOK_MATCH_COL_OORASU,
        TOK_MATCH_COL_OPP_RIICHI_ANY,
        TOK_MATCH_ROW,
        _base_turn_batch,
        compute_ess_bayes_weights,
        compute_hard_turn_mask,
        compute_purified_search_target,
        jax,
        jnp,
        np,
        opd_override_calibration_slope,
        opd_skew_kl_loss,
        select_stage2_escalation,
    )
except ModuleNotFoundError:
    from tests._search_opd_tpu_common import (
        DESC_COL_DECLARE_RIICHI,
        DESC_COL_KIND,
        KIND_CHI,
        KIND_PASS,
        KIND_RIICHI_DISCARD,
        MAX_ACTIONS_BK,
        PRIV_EXTRA_COLS,
        SEQ_LEN,
        TOK_MATCH_COL_OORASU,
        TOK_MATCH_COL_OPP_RIICHI_ANY,
        TOK_MATCH_ROW,
        _base_turn_batch,
        compute_ess_bayes_weights,
        compute_hard_turn_mask,
        compute_purified_search_target,
        jax,
        jnp,
        np,
        opd_override_calibration_slope,
        opd_skew_kl_loss,
        select_stage2_escalation,
    )


def test_hard_turn_mask_public_invariance_and_triggers() -> None:
    """Verify 0% hidden-state bias and exact triggers for margin, Riichi, Call, OppRiichi, Oorasu."""
    # Row 0: easy discard (margin 3.0 >= 1.40) -> False
    # Row 1: close top-2 margin (0.8 < 1.40) -> True
    # Row 2: Riichi/Dama decision (wide margin, kind=3) -> True
    # Row 3: contested Call/Pass (p_call ~ 0.15 in [0.05, 0.95], wide margin > 1.40) -> True
    # Row 4: uncontested Call/Pass (p_call ~ 0.01 < 0.05) -> False
    # Row 5: opponent Riichi with p_max ~ 0.88 < 0.96 (margin 2.0 > 1.40) -> True
    # Row 6: opponent Riichi with p_max ~ 0.985 >= 0.96 -> False
    # Row 7: South-4 Oorasu (wide margin) -> True
    # Row 8: forced single action (lc == 1, even in Oorasu) -> False
    logits, lc, desc, tok = _base_turn_batch(9)
    logits[1, 0], logits[1, 1] = 2.0, 1.2
    desc[2, 1, DESC_COL_KIND] = KIND_RIICHI_DISCARD
    desc[2, 1, DESC_COL_DECLARE_RIICHI] = 1
    lc[3] = 2
    desc[3, 0, DESC_COL_KIND], desc[3, 1, DESC_COL_KIND] = KIND_PASS, KIND_CHI
    logits[3, 0], logits[3, 1] = 1.75, 0.0  # margin=1.75 > 1.40, p_call=0.148 in [0.05, 0.95]
    lc[4] = 2
    desc[4, 0, DESC_COL_KIND], desc[4, 1, DESC_COL_KIND] = KIND_PASS, KIND_CHI
    logits[4, 0], logits[4, 1] = 4.6, 0.0  # p_call ~ 0.0099 < 0.05
    lc[5] = 2
    logits[5, 0], logits[5, 1] = 2.0, 0.0  # p_max = 0.881 < 0.96, margin 2.0 > 1.40
    tok[5, TOK_MATCH_ROW, TOK_MATCH_COL_OPP_RIICHI_ANY] = 1.0
    lc[6] = 2
    logits[6, 0], logits[6, 1] = 4.2, 0.0  # p_max = 0.985 >= 0.96
    tok[6, TOK_MATCH_ROW, TOK_MATCH_COL_OPP_RIICHI_ANY] = 1.0
    tok[7, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0
    lc[8] = 1
    tok[8, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU] = 1.0

    got = np.asarray(
        compute_hard_turn_mask(
            jnp.asarray(logits), jnp.asarray(lc), jnp.asarray(desc), jnp.asarray(tok), 1.40
        )
    )
    expected = np.array([False, True, True, True, False, True, False, True, False], dtype=np.bool_)
    assert np.array_equal(got, expected), f"got={got} expected={expected}"

    # Verify 100% invariance when arbitrary privileged columns [128..143] are appended & perturbed.
    rng = np.random.default_rng(123)
    tok_priv_a = np.concatenate(
        [tok, rng.normal(size=(9, SEQ_LEN, PRIV_EXTRA_COLS)).astype(np.float32)], -1
    )
    tok_priv_b = np.concatenate(
        [tok, rng.normal(scale=99.0, size=(9, SEQ_LEN, PRIV_EXTRA_COLS)).astype(np.float32)], -1
    )
    got_a = np.asarray(
        compute_hard_turn_mask(
            jnp.asarray(logits), jnp.asarray(lc), jnp.asarray(desc), jnp.asarray(tok_priv_a)
        )
    )
    got_b = np.asarray(
        compute_hard_turn_mask(
            jnp.asarray(logits), jnp.asarray(lc), jnp.asarray(desc), jnp.asarray(tok_priv_b)
        )
    )
    assert np.array_equal(got_a, got) and np.array_equal(got_b, got)

    # Verify Stage-2 escalation gate: agreement wide -> False; disagreement/close/Riichi/Oorasu -> True
    q0 = np.zeros((5, MAX_ACTIONS_BK), dtype=np.float32)
    lg5 = np.zeros((5, MAX_ACTIONS_BK), dtype=np.float32)
    lg5[:, 0] = 2.0
    lc5 = np.full((5,), 3, dtype=np.int32)
    q0[0, 0], q0[0, 1], q0[0, 2] = 0.40, 0.00, -0.10  # agrees + wide margin -> Stage 1 resolves
    q0[1, 0], q0[1, 1] = 0.00, 0.30  # disagrees with actor -> escalate
    q0[2, 0], q0[2, 1] = 0.10, 0.09  # razor close with tiny actor gap -> escalate
    lg5[2, 0], lg5[2, 1] = 0.1, 0.0
    q0[3, 0] = 0.50  # Riichi -> escalate
    q0[4, 0] = 0.50  # Oorasu -> escalate
    esc = np.asarray(
        select_stage2_escalation(
            jnp.asarray(lg5),
            jnp.asarray(q0),
            jnp.asarray(lc5),
            jnp.array([False, False, False, True, False]),
            jnp.array([False, False, False, False, True]),
            tau=0.03,
            margin_delta=0.035,
        )
    )
    assert np.array_equal(esc, np.array([False, True, True, True, True], dtype=np.bool_))


def test_ess_bayes_weights_valid_mask_and_ess_floor() -> None:
    """Verify world_valid==0 hard mask, exact sum=1.0, ESS >= target*n_valid, and all-invalid safety."""
    rng = np.random.default_rng(7)
    g_sz, k_w = 8, 32
    ll = rng.normal(scale=8.0, size=(g_sz, k_w)).astype(np.float32)
    valid = np.ones((g_sz, k_w), dtype=np.uint8)
    valid[0, :12] = 0
    ll[0, :12] = 1000.0  # huge log-lik on INVALID worlds must get EXACT 0 weight!
    ll[1] = np.linspace(0.0, 0.1, k_w, dtype=np.float32)  # gentle -> beta* = 1.0
    ll[2, 0] = 500.0  # extreme spike -> bisection tempers to meet ESS floor
    valid[3, :] = 0  # all invalid -> 0 weights, 0 ESS, 0 valid_frac, ZERO NaN!
    valid[4, 16:] = 0
    ll[4, 0] = 1.0e5

    target_r = 0.45
    w_norm, ess_r, v_frac = compute_ess_bayes_weights(
        jnp.asarray(ll), jnp.asarray(valid), target_ess_ratio=target_r
    )
    w_np, ess_np, vf_np = np.asarray(w_norm), np.asarray(ess_r), np.asarray(v_frac)
    assert np.all(np.isfinite(w_np)) and np.all(np.isfinite(ess_np)) and np.all(np.isfinite(vf_np))
    assert np.all(w_np[valid == 0] == 0.0), "Invalid worlds must receive exact 0.0 weight"
    assert np.allclose(w_np[3], 0.0) and ess_np[3] == 0.0 and vf_np[3] == 0.0

    for g in range(g_sz):
        if g == 3:
            continue
        n_v = int(np.sum(valid[g] > 0))
        assert abs(float(np.sum(w_np[g])) - 1.0) < 1.0e-5
        ess_val = 1.0 / float(np.sum(w_np[g] ** 2))
        assert ess_val >= target_r * n_v - 1.0e-3, f"row {g}: ESS={ess_val} < {target_r * n_v}"
        assert abs(vf_np[g] - (n_v / k_w)) < 1.0e-6


def test_theorem_g4_jensen_gap_nonneg_and_strict_on_disagreement() -> None:
    """Verify delta_jensen >= -1e-6 on random multi-world matrices and > 0 when worlds disagree."""
    rng = np.random.default_rng(42)
    g_sz, k_w = 12, 32
    logits = rng.normal(scale=1.5, size=(g_sz, MAX_ACTIONS_BK)).astype(np.float32)
    lc = rng.integers(2, 18, size=(g_sz,), dtype=np.int32)
    q_priv = rng.normal(scale=0.6, size=(g_sz, k_w, MAX_ACTIONS_BK)).astype(np.float32)
    ll = rng.normal(scale=1.5, size=(g_sz, k_w)).astype(np.float32)
    valid = (rng.uniform(size=(g_sz, k_w)) > 0.1).astype(np.uint8)
    valid[:, 0:2] = 1
    w_norm, ess_r, v_frac = compute_ess_bayes_weights(jnp.asarray(ll), jnp.asarray(valid))

    tgt = compute_purified_search_target(
        jnp.asarray(logits),
        jnp.asarray(lc),
        jnp.asarray(q_priv),
        w_norm,
        ess_r,
        v_frac,
        eq_logits=jnp.asarray(logits),
    )
    dj = np.asarray(tgt.delta_jensen)
    assert np.all(np.isfinite(dj)) and float(np.min(dj)) >= -1.0e-6

    # Row 0: pure world shift Q[k, a] = c_k + q_bar[a] -> delta_jensen == 0
    # Row 1: strong world disagreement (half worlds prefer a=0, half prefer a=1) -> delta_jensen > 0
    q2 = np.zeros((2, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    shifts = rng.normal(size=(k_w, 1)).astype(np.float32)
    q2[0, :, :4] = shifts + np.array([[0.3, -0.1, 0.0, 0.2]], dtype=np.float32)
    q2[1, : k_w // 2, 0], q2[1, : k_w // 2, 1] = 1.0, -1.0
    q2[1, k_w // 2 :, 0], q2[1, k_w // 2 :, 1] = -1.0, 1.0
    w_unif = jnp.full((2, k_w), 1.0 / k_w, dtype=jnp.float32)
    z_lg2 = jnp.zeros((2, MAX_ACTIONS_BK), dtype=jnp.float32)
    t2 = compute_purified_search_target(
        z_lg2,
        jnp.array([4, 4], dtype=jnp.int32),
        jnp.asarray(q2),
        w_unif,
        jnp.ones((2,), dtype=jnp.float32),
        jnp.ones((2,), dtype=jnp.float32),
        eq_logits=z_lg2,
        tau_opd=0.10,
        beta_eq=0.02,
    )
    dj2 = np.asarray(t2.delta_jensen)
    assert abs(float(dj2[0])) < 1.0e-5, f"Shift-invariant Jensen gap should be 0, got {dj2[0]}"
    assert float(dj2[1]) > 0.25, (
        f"Disagreeing worlds must yield strict Jensen gap > 0, got {dj2[1]}"
    )


def test_completed_q_positive_support_and_cert_bottom_mask() -> None:
    """Verify Action-Specific Completed-Q has 0 dead zeros, 0 padded mass, and CertBottom <= 1e-5."""
    g_sz, k_w = 3, 16
    lc = np.array([6, 5, 4], dtype=np.int32)
    logits = np.zeros((g_sz, MAX_ACTIONS_BK), dtype=np.float32)
    logits[0, :6] = [12.0, 0.0, -5.0, -12.0, -15.0, -17.0]  # sharp prior
    logits[1, :5] = [1.0, 0.8, 0.5, -0.5, 4.0]  # slot 4 is CertBottom Tsumo!
    logits[2, :4] = [0.2, 0.1, 0.0, -0.1]

    q_priv_0 = np.zeros((g_sz, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    q_priv_0[0, :, :6] = [
        0.1,
        0.3,
        -0.2,
        -0.6,
        0.9,
        -0.9,
    ]  # slot 4 unrolled high outlier -> capped!
    q_priv_0[1, :, :5] = [0.2, 0.5, 0.1, -0.3, 0.95]
    q_priv_0[2, :, :4] = [0.0, 0.4, -0.1, -0.2]

    shortlist = np.zeros((g_sz, MAX_ACTIONS_BK), dtype=np.bool_)
    shortlist[0, :2] = True
    shortlist[1, :3] = True
    shortlist[2, :2] = True
    u_leaf = q_priv_0 + 0.15  # uniform +0.15 Stage-2 level shift
    u_leaf[0, :, 1] += 0.25
    cert_bot = np.zeros((g_sz, MAX_ACTIONS_BK), dtype=np.bool_)
    cert_bot[1, 4] = True

    w_unif = jnp.full((g_sz, k_w), 1.0 / k_w, dtype=jnp.float32)
    tgt = compute_purified_search_target(
        jnp.asarray(logits),
        jnp.asarray(lc),
        jnp.asarray(q_priv_0),
        w_unif,
        jnp.ones((g_sz,), dtype=jnp.float32),
        jnp.ones((g_sz,), dtype=jnp.float32),
        shortlist_mask=jnp.asarray(shortlist),
        u_leaf=jnp.asarray(u_leaf),
        eq_logits=jnp.asarray(logits),
        cert_bottom_mask=jnp.asarray(cert_bot),
    )
    sig = np.asarray(tgt.sigma_star)
    q_comp = np.asarray(tgt.q_completed)

    for g in range(g_sz):
        lcg = int(lc[g])
        assert abs(float(np.sum(sig[g])) - 1.0) < 1.0e-5
        assert float(np.sum(sig[g, lcg:])) == 0.0, "Zero padded mass required"
        for a in range(lcg):
            if cert_bot[g, a]:
                assert sig[g, a] <= 1.0e-5, f"CertBottom slot must be <= 1e-5, got {sig[g, a]}"
            else:
                assert sig[g, a] > 0.0, f"Dead zero sigma* at g={g}, a={a}"

    # Unrolled action-specific ordering preserved & outlier capped by v_mix (not dead zeros!)
    assert q_comp[0, 2] > q_comp[0, 3] > q_comp[0, 5]
    assert q_comp[0, 4] <= max(float(q_comp[0, 0]), float(q_comp[0, 1])) + 1.0e-4
    assert np.all(np.asarray(tgt.w_surp) >= 0.25)


def test_opd_skew_kl_loss_grad_finite_diff_padded_and_revival() -> None:
    """Verify exact gradient parity (<1e-3), NaN-safety on K=1..32, and collapsed 0.001 revival."""
    rng = np.random.default_rng(99)
    b_sz = 6
    lc = jnp.array([2, 3, 5, 8, 17, 32], dtype=jnp.int32)
    logits_np = rng.normal(scale=1.2, size=(b_sz, MAX_ACTIONS_BK)).astype(np.float32)
    raw_t = np.abs(rng.normal(size=(b_sz, MAX_ACTIONS_BK)).astype(np.float32)) + 0.05
    valid_m = np.arange(MAX_ACTIONS_BK)[None, :] < np.asarray(lc)[:, None]
    sigma_np = np.where(valid_m, raw_t, 0.0)
    sigma_np /= np.sum(sigma_np, axis=-1, keepdims=True)
    weights = jnp.array([1.0, 0.5, 2.0, 1.5, 0.8, 1.2], dtype=jnp.float32)

    def _loss_only(lg: jax.Array) -> jax.Array:
        val, _ = opd_skew_kl_loss(lg, jnp.asarray(sigma_np), lc, weights)
        return val

    def _ref_loss_f64(lg64: np.ndarray) -> float:
        w64 = np.asarray(weights, dtype=np.float64)
        tot = 0.0
        for i in range(b_sz):
            k = int(lc[i])
            z = lg64[i, :k] - np.max(lg64[i, :k])
            q = np.exp(z) / np.sum(np.exp(z))
            p = sigma_np[i, :k].astype(np.float64)
            srkl = float(np.sum(q * np.clip(np.log(q) - np.log(0.90 * p + 0.10 * q), -3.0, 3.0)))
            skl = float(np.sum(p * np.clip(np.log(p) - np.log(0.10 * p + 0.90 * q), -3.0, 3.0)))
            tot += float(w64[i]) * (0.85 * srkl + 0.15 * skl)
        return tot / float(np.sum(w64))

    g_ana = np.asarray(jax.grad(_loss_only)(jnp.asarray(logits_np)), dtype=np.float64)
    eps = 1.0e-6
    max_rel = 0.0
    for row in range(b_sz):
        for col in range(int(lc[row])):
            lp = logits_np.astype(np.float64)
            lm = logits_np.astype(np.float64)
            lp[row, col] += eps
            lm[row, col] -= eps
            g_num = (_ref_loss_f64(lp) - _ref_loss_f64(lm)) / (2.0 * eps)
            denom = max(abs(g_num), abs(g_ana[row, col]), 1.0e-6)
            max_rel = max(max_rel, abs(g_ana[row, col] - g_num) / denom)
    assert max_rel < 1.0e-3, f"Analytical vs finite-diff max_rel_err={max_rel:.3e} >= 1e-3"
    # Padded slots must have exact 0.0 gradient!
    assert float(np.max(np.abs(g_ana[~valid_m]))) == 0.0

    # Full K=0..32 sweep (33 rows including lc=0 padding + exact 0.0 CertBottom target slot!)
    lc_sweep = jnp.arange(0, 33, dtype=jnp.int32)
    lg_sweep = jnp.asarray(rng.normal(scale=4.0, size=(33, MAX_ACTIONS_BK)).astype(np.float32))
    sig_sweep = np.zeros((33, MAX_ACTIONS_BK), dtype=np.float32)
    for k in range(1, 33):
        sig_sweep[k, :k] = 1.0 / float(k)
    sig_sweep[4, 3] = 0.0
    sig_sweep[4, :3] = 1.0 / 3.0
    loss_sw, tel_sw = opd_skew_kl_loss(
        lg_sweep,
        jnp.asarray(sig_sweep),
        lc_sweep,
        delta_jensen=jnp.full((33,), 0.05, dtype=jnp.float32),
        gamma_purif=jnp.full((33,), 0.80, dtype=jnp.float32),
    )
    g_sw = jax.grad(lambda z: opd_skew_kl_loss(z, jnp.asarray(sig_sweep), lc_sweep)[0])(lg_sweep)
    assert bool(jnp.isfinite(loss_sw)) and bool(jnp.all(jnp.isfinite(g_sw)))
    for k in (
        "opd_kl_rev",
        "opd_top1_overlap",
        "opd_override_rate",
        "opd_jensen_gap",
        "opd_purif_gamma",
    ):
        assert k in tel_sw and bool(jnp.isfinite(tel_sw[k]))

    # Collapsed 0.001 action revival when sigma* favors it (0.50 mass on collapsed action 1!)
    lg_col = jnp.array([[float(np.log(0.999 / 0.001)), 0.0] + [0.0] * 30], dtype=jnp.float32)
    sig_col = jnp.array([[0.50, 0.50] + [0.0] * 30], dtype=jnp.float32)
    lc_col = jnp.array([2], dtype=jnp.int32)
    g_col = jax.grad(lambda z: opd_skew_kl_loss(z, sig_col, lc_col)[0])(lg_col)
    assert float(g_col[0, 1]) < -1.0e-3, (
        f"Expected strong negative grad pulling up 0.001 action, got {g_col[0, 1]}"
    )
    z_cur = lg_col
    for _ in range(40):
        z_cur = z_cur - 40.0 * jax.grad(lambda z: opd_skew_kl_loss(z, sig_col, lc_col)[0])(z_cur)
    p_after = float(jax.nn.softmax(z_cur[0, :2])[1])
    assert p_after > 0.25, f"Collapsed 0.001 action failed to revive: p_after={p_after:.4f}"

    # Calibration slope canary
    pg = jnp.array([0.05, 0.10, 0.20, 0.30, 0.40], dtype=jnp.float32)
    rg = 0.75 * pg + 0.02
    slope = float(opd_override_calibration_slope(pg, rg, jnp.ones_like(pg)))
    assert abs(slope - 0.75) < 1.0e-4
