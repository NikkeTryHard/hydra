from __future__ import annotations

from ._h3_ret_common import (
    _EVENT_GRU_RES_KEYS,
    S3_NUM_PERMS,
    S3_TOKEN39_GATHER,
    SEQ_LEN,
    V72ModelConfig,
    compute_next_info,
    event_gru_forward,
    event_gru_fused_vmem,
    forward_model,
    init_model_params,
    jax,
    jnp,
    make_event_gru_fused_vmem_op,
    make_event_gru_vmem_tb_op,
    np,
    permute_events_u32,
    project_s3_equiv_params,
)
from ._retro_event_pool_mosaic_vmem_and_safetensors import _next_info_and_censor_oracle_np
from ._retro_event_pool_next_info_and_parity import _make_random_events, _pack_ev


def _make_eg_res_params(
    seed: int, W: int = 128, *, nonzero_res: bool = False
) -> dict[str, jax.Array]:
    cfg = V72ModelConfig(
        preset="test",
        width=W,
        depth=2,
        heads=W // 64,
        ff_dim=W,
        enable_event_gru=True,
        enable_attn_res=False,
        retro_event_residual=True,
    )
    full = init_model_params(cfg, seed=seed)
    out = {k: full[k] for k in _EVENT_GRU_RES_KEYS}
    if nonzero_res:
        rng = np.random.default_rng(seed + 9001)
        out["event_gru.retro_alpha"] = jnp.asarray(
            rng.normal(0.0, 0.35, size=(128,)).astype(np.float32)
        )
        out["event_gru.w_censor"] = jnp.asarray(rng.normal(0.0, 0.25, size=(W,)).astype(np.float32))
    return out


def test_retro_residual_step0_exact_zero_delta() -> None:
    """Test 1: Exact 0.0 step-0 delta between (retro_event_residual=True, alpha=0, w_censor=0) and base."""
    raised_nogru = False
    try:
        V72ModelConfig.from_preset("4m_nogru", retro_event_residual=True)
    except ValueError:
        raised_nogru = True
    assert raised_nogru, (
        "Expected ValueError for retro_event_residual=True with enable_event_gru=False"
    )

    cfg_base = V72ModelConfig.from_preset(
        "5m_clean", retro_event_pool=False, retro_event_residual=False
    )
    cfg_res = V72ModelConfig.from_preset("5m_clean", retro_event_residual=True)
    p_base = init_model_params(cfg_base, seed=101)
    p_res = init_model_params(cfg_res, seed=101)

    assert "event_gru.retro_alpha" in p_res and p_res["event_gru.retro_alpha"].shape == (128,)
    assert "event_gru.w_censor" in p_res and p_res["event_gru.w_censor"].shape == (cfg_res.width,)
    np.testing.assert_array_equal(
        np.asarray(p_res["event_gru.retro_alpha"]), np.zeros((128,), dtype=np.float32)
    )
    np.testing.assert_array_equal(
        np.asarray(p_res["event_gru.w_censor"]), np.zeros((cfg_res.width,), dtype=np.float32)
    )
    for k in p_base:
        np.testing.assert_array_equal(np.asarray(p_base[k]), np.asarray(p_res[k]))

    rng = np.random.default_rng(20261227)
    B = 4
    tok = jnp.asarray(
        rng.normal(0.0, 0.25, (B, SEQ_LEN, cfg_base.wire_width)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    ev, el = _make_random_events(rng, B, 72, [0, 5, 29, 72], dirty_reserved=True)
    desc = np.full((B, 32, 16), -1, dtype=np.int8)
    for b in range(B):
        for k in range(4):
            desc[b, k, 0] = k
            desc[b, k, 1] = 1
            desc[b, k, 3] = k * 3
            desc[b, k, 7] = k * 3
    lcs = jnp.full((B,), 4, dtype=jnp.int32)

    # Pure-JAX XLA Event-GRU (BF16 & FP32)
    for f32_mm in (False, True):
        eg_base = event_gru_forward(
            p_base,
            ev,
            el,
            gru_fp32_matmul=f32_mm,
            retro_event_pool=False,
            retro_event_residual=False,
        )
        eg_res = event_gru_forward(
            p_res, ev, el, gru_fp32_matmul=f32_mm, retro_event_pool=False, retro_event_residual=True
        )
        np.testing.assert_array_equal(np.asarray(eg_res), np.asarray(eg_base))

    # Fused Pallas Event-GRU (BF16 interpret=True)
    eg_vmem_base = jax.jit(
        lambda p: event_gru_fused_vmem(
            p,
            ev,
            el,
            fp32_matmul=False,
            interpret=True,
            retro_event_pool=False,
            retro_residual=False,
        )
    )(p_base)
    eg_vmem_res = jax.jit(
        lambda p: event_gru_fused_vmem(
            p,
            ev,
            el,
            fp32_matmul=False,
            interpret=True,
            retro_event_pool=False,
            retro_residual=True,
        )
    )(p_res)
    np.testing.assert_array_equal(np.asarray(eg_vmem_res), np.asarray(eg_vmem_base))

    # Full Actor forward_model (encoded, action_logits, rank4_logits, hlgauss_logits)
    out_base = forward_model(
        p_base,
        cfg_base,
        tok,
        events_u32=ev,
        event_lens=el,
        desc_bk=jnp.asarray(desc),
        legal_counts=lcs,
        return_dense_bk=True,
        skip_belief_heads=True,
        kernel_ops={},
    )
    out_res = forward_model(
        p_res,
        cfg_res,
        tok,
        events_u32=ev,
        event_lens=el,
        desc_bk=jnp.asarray(desc),
        legal_counts=lcs,
        return_dense_bk=True,
        skip_belief_heads=True,
        kernel_ops={},
    )
    assert out_base.action_logits is not None and out_res.action_logits is not None
    assert out_base.rank4_logits is not None and out_res.rank4_logits is not None
    assert out_base.hlgauss_logits is not None and out_res.hlgauss_logits is not None
    np.testing.assert_array_equal(np.asarray(out_res.encoded), np.asarray(out_base.encoded))
    np.testing.assert_array_equal(
        np.asarray(out_res.action_logits), np.asarray(out_base.action_logits)
    )
    np.testing.assert_array_equal(
        np.asarray(out_res.rank4_logits), np.asarray(out_base.rank4_logits)
    )
    np.testing.assert_array_equal(
        np.asarray(out_res.hlgauss_logits), np.asarray(out_base.hlgauss_logits)
    )


def test_retro_residual_right_censor_edge_cases() -> None:
    """Test 2: Exact c_t at t' == lens[b] - 1 vs right-censored fallback, plus exact R_f^obs and C_f."""
    T = 16
    ev = np.zeros((5, T), dtype=np.uint32)
    lens = np.array([6, 5, 4, 0, 1], dtype=np.int32)

    # Game 0 (L=6, t_last=5):
    # t=0 seat 0 DiscTed tile 5 -> genuine next informative seat 0 at t'=5 == L-1! (c_0 = 1, next=5)
    # t=1 seat 1 DiscTed tile 6 -> NO later seat 1 informative! (c_1 = 0, next=5 fallback!)
    # t=2 seat 2 DiscTed tile 7 -> genuine next informative seat 2 at t'=4 (c_2 = 1, next=4)
    # t=3 seat 3 DiscTed tile 8 -> NO later seat 3 informative (c_3 = 0, next=5)
    # t=4 seat 2 Pon tile 7     -> NO later seat 2 informative (c_4 = 0, next=5)
    # t=5 seat 0 Pon tile 9     -> last valid event (c_5 = 0, next=5)
    # t=6 stale garbage seat 1 DiscTed (MUST be ignored!)
    ev[0, 0] = _pack_ev(0, 1, 5)
    ev[0, 1] = _pack_ev(1, 1, 6)
    ev[0, 2] = _pack_ev(2, 1, 7)
    ev[0, 3] = _pack_ev(3, 1, 8)
    ev[0, 4] = _pack_ev(2, 4, 7)
    ev[0, 5] = _pack_ev(0, 4, 9)
    ev[0, 6] = _pack_ev(1, 1, 6)

    # Game 1 (L=5, t_last=4): Riichi at t=2 with genuine seat-0 info at t=4 == L-1 (c_2=1)
    # vs Riichi at t=0 whose ONLY later seat-1 event is paired discard at t=1 (c_0=0)!
    ev[1, 0] = _pack_ev(1, 8, 10)  # Shimo Riichi -> skips t=1 -> no later seat 1 -> c_0 = 0
    ev[1, 1] = _pack_ev(1, 1, 10)  # Shimo paired discard -> c_1 = 0
    ev[1, 2] = _pack_ev(0, 8, 11)  # Hero Riichi -> skips t=3 -> hits t=4 == L-1 -> c_2 = 1!
    ev[1, 3] = _pack_ev(0, 1, 11)  # Hero paired discard -> hits t=4 == L-1 -> c_3 = 1!
    ev[1, 4] = _pack_ev(0, 4, 12)  # Hero Pon at L-1 -> c_4 = 0

    # Game 2 (L=4, t_last=3): DoraReveal(kind=9) always c_t=0; DiscTsumo(kind=2) sees t'=3 == L-1
    ev[2, 0] = _pack_ev(0, 9, 13)  # DoraReveal -> c_0 = 0 (even though seat 0 acts at t=3)
    ev[2, 1] = _pack_ev(0, 2, 14)  # Hero DiscTsumo -> hits t=3 == L-1 -> c_1 = 1
    ev[2, 2] = _pack_ev(1, 1, 15)  # Shimo DiscTed -> no later seat 1 -> c_2 = 0
    ev[2, 3] = _pack_ev(0, 1, 16)  # Hero DiscTed at L-1 -> c_3 = 0

    # Game 3 (L=0): empty with stale tail -> all c_t = 0
    ev[3, 0] = _pack_ev(0, 1, 1)
    ev[3, 1] = _pack_ev(0, 1, 2)

    # Game 4 (L=1): single event -> c_0 = 0
    ev[4, 0] = _pack_ev(0, 1, 3)
    ev[4, 1] = _pack_ev(0, 1, 4)

    got_ni, got_c = compute_next_info(jnp.asarray(ev), jnp.asarray(lens), return_has_next=True)
    got_ni_np = np.asarray(got_ni)
    got_c_np = np.asarray(got_c)
    exp_ni_np, exp_c_np = _next_info_and_censor_oracle_np(ev, lens)
    np.testing.assert_array_equal(got_ni_np, exp_ni_np)
    np.testing.assert_array_equal(got_c_np, exp_c_np)

    # Key distinction: both ev[0, 0] and ev[0, 1] have next_info == 5 == L-1,
    # yet ev[0, 0] has c_t == True (genuine t' == L-1) while ev[0, 1] has c_t == False!
    assert got_ni_np[0, 0] == 5 and bool(got_c_np[0, 0]) is True
    assert got_ni_np[0, 1] == 5 and bool(got_c_np[0, 1]) is False
    assert got_ni_np[0, 2] == 4 and bool(got_c_np[0, 2]) is True
    assert got_ni_np[0, 4] == 5 and bool(got_c_np[0, 4]) is False
    assert bool(got_c_np[1, 0]) is False
    assert got_ni_np[1, 2] == 4 and bool(got_c_np[1, 2]) is True
    assert bool(got_c_np[2, 0]) is False
    assert got_ni_np[2, 1] == 3 and bool(got_c_np[2, 1]) is True

    # Fuzz return_has_next across T in {72, 96, 112}
    rng = np.random.default_rng(20261228)
    for T_fuzz in (72, 96, 112):
        lens_f = rng.integers(0, T_fuzz + 1, size=(10,), dtype=np.int32)
        lens_f[0], lens_f[1], lens_f[2] = 0, 1, T_fuzz
        ev_f, el_f = _make_random_events(rng, 10, T_fuzz, lens_f, dirty_reserved=True)
        ni_f, c_f = compute_next_info(ev_f, el_f, return_has_next=True)
        eni_f, ec_f = _next_info_and_censor_oracle_np(np.asarray(ev_f), lens_f)
        np.testing.assert_array_equal(np.asarray(ni_f), eni_f)
        np.testing.assert_array_equal(np.asarray(c_f), ec_f)

    # Direct algebraic verification of R_f^obs and C_f on Game 0 (padded to T=72)
    W = 128
    base_p = _make_eg_res_params(seed=17, W=W, nonzero_res=False)
    w_s0 = jnp.concatenate(
        [jnp.eye(128, dtype=jnp.float32), jnp.zeros((128, 128), dtype=jnp.float32)], axis=1
    )
    w_s1 = jnp.concatenate(
        [jnp.zeros((128, 128), dtype=jnp.float32), jnp.eye(128, dtype=jnp.float32)], axis=1
    )
    ev72 = np.zeros((1, 72), dtype=np.uint32)
    ev72[0, :7] = ev[0, :7]
    ev72_j = jnp.asarray(ev72, dtype=jnp.uint32)
    el72_j = jnp.asarray([6], dtype=jnp.int32)

    # Extract exact h_0..h_5 using slot 1 (M_last) on unique tiles + tile 7 (h_4 from last occurrence)
    p_s1 = dict(base_p, **{"event_gru.w_out_proj": w_s1})
    p_s0_z = dict(base_p, **{"event_gru.w_out_proj": w_s0})
    p_s0_a1 = dict(p_s0_z, **{"event_gru.retro_alpha": jnp.ones((128,), dtype=jnp.float32)})
    wc_vec = jnp.linspace(0.25, 1.25, W, dtype=jnp.float32)
    p_s0_wc = dict(p_s0_z, **{"event_gru.w_censor": wc_vec})

    # Verify BOTH pure-JAX XLA (fp32_matmul=True) AND fused Pallas (fp32_matmul=True, interpret=True)
    for label, run_fn in (
        (
            "xla",
            lambda p: event_gru_forward(
                p, ev72_j, el72_j, gru_fp32_matmul=True, retro_event_residual=True
            ),
        ),
        (
            "pallas",
            lambda p: event_gru_fused_vmem(
                p, ev72_j, el72_j, fp32_matmul=True, interpret=True, retro_residual=True
            ),
        ),
    ):
        y_s1 = np.asarray(run_fn(p_s1), dtype=np.float32)[0]
        y_s0_z = np.asarray(run_fn(p_s0_z), dtype=np.float32)[0]
        y_s0_a1 = np.asarray(run_fn(p_s0_a1), dtype=np.float32)[0]
        y_s0_wc = np.asarray(run_fn(p_s0_wc), dtype=np.float32)[0]

        h0 = y_s1[5]  # tile 5 unique at t=0
        h4 = y_s1[7]  # tile 7 last at t=4
        h5 = y_s1[9]  # tile 9 unique at t=5
        # Recover h2 from M_mean[tile 7] = 0.5 * (h2 + h4) => h2 = 2 * y_s0_z[7] - h4
        h2 = 2.0 * y_s0_z[7] - h4

        r_obs = y_s0_a1 - y_s0_z
        # Tile 5: c_0=1 with t'=5 == L-1 => R_5^obs == h5 - h0 (non-zero!)
        np.testing.assert_allclose(
            r_obs[5], h5 - h0, atol=2.5e-2, rtol=2.5e-2, err_msg=f"{label} tile 5 R_obs"
        )
        assert float(np.max(np.abs(r_obs[5]))) > 1e-2
        # Tile 6: c_1=0 (right-censored!) => R_6^obs == exact 0.0!
        np.testing.assert_array_equal(r_obs[6], np.zeros((128,), dtype=np.float32))
        # Tile 7: cnt=2, cnt_obs=1 (t=2 observed->t'=4, t=4 censored) => R_7^obs == (1/1)*(h4 - h2)!
        np.testing.assert_allclose(
            r_obs[7], h4 - h2, atol=2.5e-2, rtol=2.5e-2, err_msg=f"{label} tile 7 R_obs"
        )
        # Tile 8 (c_3=0), Tile 9 (t=L-1, c_5=0), Tile 10 (unseen), Seats 34..37, Match 38 => exact 0.0!
        for tok_i in (8, 9, 10, 34, 35, 36, 37, 38):
            np.testing.assert_array_equal(r_obs[tok_i], np.zeros((128,), dtype=np.float32))

        # Censor term delta = C_f * w_censor
        c_delta = y_s0_wc - y_s0_z
        wc_np = np.asarray(wc_vec, dtype=np.float32)
        expected_c = {
            5: 0.0,  # 1/1 observed (t' == L-1)
            6: 1.0,  # 0/1 observed (right-censored)
            7: 0.5,  # 1/2 observed
            8: 1.0,  # 0/1 observed
            9: 1.0,  # 0/1 observed (t == L-1)
            10: 0.0,  # unseen
            34: 0.0,  # Hero seat (never censored)
            35: 0.0,
            36: 0.0,
            37: 0.0,
            38: 0.0,  # Match token
        }
        for tok_i, exp_cf in expected_c.items():
            np.testing.assert_allclose(
                c_delta[tok_i],
                exp_cf * wc_np,
                atol=1.5e-2,
                rtol=1.5e-2,
                err_msg=f"{label} tok {tok_i} C_f={exp_cf}",
            )


def test_retro_residual_s3_equivariance_6_perms() -> None:
    """Test 3: Strict 0.0 6-perm S_3 suit equivariance on retro_event_residual=True with non-zero alpha & w_censor."""
    rng = np.random.default_rng(20261229)
    B, T = 4, 72
    lens = [0, 15, 43, 72]
    ev, el = _make_random_events(rng, B, T, lens, dirty_reserved=False)

    cfg = V72ModelConfig.from_preset(
        "5m_clean",
        enable_s3_equiv=True,
        retro_event_residual=True,
    )
    params = project_s3_equiv_params(init_model_params(cfg, seed=321))
    params["event_gru.retro_alpha"] = jnp.asarray(
        rng.normal(0.0, 0.4, size=(128,)).astype(np.float32)
    )
    params["event_gru.w_censor"] = jnp.asarray(
        rng.normal(0.0, 0.3, size=(cfg.width,)).astype(np.float32)
    )

    run_jax = jax.jit(
        lambda e: event_gru_forward(params, e, el, gru_fp32_matmul=True, retro_event_residual=True)
    )
    run_vmem = jax.jit(
        lambda e: event_gru_fused_vmem(
            params, e, el, fp32_matmul=False, interpret=True, retro_residual=True
        )
    )

    base_ni, base_c = compute_next_info(ev, el, return_has_next=True)
    base_ni_np, base_c_np = np.asarray(base_ni), np.asarray(base_c)
    base_jax = np.asarray(run_jax(ev), dtype=np.float32)
    base_vmem = np.asarray(run_vmem(ev), dtype=np.float32)

    for p_id in range(S3_NUM_PERMS):
        ev_p = permute_events_u32(ev, p_id)
        ni_p, c_p = compute_next_info(ev_p, el, return_has_next=True)
        np.testing.assert_array_equal(np.asarray(ni_p), base_ni_np)
        np.testing.assert_array_equal(np.asarray(c_p), base_c_np)

        gather_idx = np.asarray(S3_TOKEN39_GATHER[p_id], dtype=np.int32)
        out_jax_p = np.asarray(run_jax(ev_p), dtype=np.float32)
        assert float(np.max(np.abs(out_jax_p - base_jax[:, gather_idx, :]))) == 0.0

        out_vmem_p = np.asarray(run_vmem(ev_p), dtype=np.float32)
        assert float(np.max(np.abs(out_vmem_p - base_vmem[:, gather_idx, :]))) == 0.0


def _run_vmem_res_parity_for_t(
    t_total: int,
    *,
    check_fp32: bool = False,
    check_extra_dispatch: bool = False,
) -> dict[str, float]:
    """Verify Fwd + 12-grad VJP Bwd parity between fused Pallas and pure-JAX for retro_residual=True."""
    rng = np.random.default_rng(2000 + t_total)
    B, W = 8, 128
    lens = [0, 1, 16, 40, t_total, 7, 33, min(65, t_total)]
    ev, el = _make_random_events(rng, B, t_total, lens, dirty_reserved=True)
    ev_np = np.asarray(ev).copy()
    ev_np[5, :7] = np.array(
        [
            _pack_ev(0, 1, 33),  # tile 33 at t=0 (seat 0) -> next_info=6 == L-1 (c_0=1)
            _pack_ev(1, 1, 1),  # tile 1 at t=1 (seat 1) -> censored (c_1=0)
            _pack_ev(2, 1, 2),
            _pack_ev(2, 4, 2),  # tile 2: 1 observed + 1 censored (C_2 = 0.5)
            _pack_ev(3, 1, 4),
            _pack_ev(1, 2, 5),
            _pack_ev(0, 4, 6),  # seat 0 Pon at t=6 == L-1
        ],
        dtype=np.uint32,
    )
    ev = jnp.asarray(ev_np, dtype=jnp.uint32)
    params = _make_eg_res_params(seed=142 + t_total, W=W, nonzero_res=True)
    dy = jnp.asarray(rng.normal(0.0, 0.25, (B, SEQ_LEN, W)).astype(np.float32), dtype=jnp.bfloat16)

    # 1. Native BF16 MXU Fwd + ALL 12 parameter gradients
    def _val_ref_bf(p: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
        y = event_gru_forward(p, ev, el, gru_fp32_matmul=False, retro_event_residual=True)
        return jnp.sum(y.astype(jnp.float32) * dy.astype(jnp.float32)), y

    def _val_vmem_bf(p: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
        y = event_gru_fused_vmem(p, ev, el, fp32_matmul=False, interpret=True, retro_residual=True)
        assert isinstance(y, jax.Array)
        return jnp.sum(y.astype(jnp.float32) * dy.astype(jnp.float32)), y

    (_, y_ref_bf), g_ref_bf = jax.jit(jax.value_and_grad(_val_ref_bf, has_aux=True))(params)
    (_, y_vmem_bf), g_vmem_bf = jax.jit(jax.value_and_grad(_val_vmem_bf, has_aux=True))(params)
    fwd_err_bf = float(
        jnp.max(jnp.abs(y_ref_bf.astype(jnp.float32) - y_vmem_bf.astype(jnp.float32)))
    )
    assert fwd_err_bf <= 1.5e-2, f"T={t_total} retro_res BF16 Fwd max_abs={fwd_err_bf}"

    max_grad_rel_bf = 0.0
    for k in _EVENT_GRU_RES_KEYS:
        gr = np.asarray(g_ref_bf[k], dtype=np.float32)
        gv = np.asarray(g_vmem_bf[k], dtype=np.float32)
        assert np.all(np.isfinite(gv)), f"Non-finite BF16 grad for {k}"
        norm = max(float(np.linalg.norm(gr)), 1e-8)
        rel = float(np.linalg.norm(gr - gv)) / norm
        max_grad_rel_bf = max(max_grad_rel_bf, rel)
        assert rel < 2.0e-2, f"T={t_total} retro_res BF16 grad rel err for {k}: {rel:.4e}"
    assert float(np.linalg.norm(np.asarray(g_vmem_bf["event_gru.retro_alpha"]))) > 1e-4
    assert float(np.linalg.norm(np.asarray(g_vmem_bf["event_gru.w_censor"]))) > 1e-4

    # 2. Pure-FP32 exact Fwd + ALL 12 parameter gradients
    fwd_err_f32 = 0.0
    if check_fp32:

        def _val_ref_f32(p: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
            y = event_gru_forward(p, ev, el, gru_fp32_matmul=True, retro_event_residual=True)
            return jnp.sum(y.astype(jnp.float32) * dy.astype(jnp.float32)), y

        def _val_vmem_f32(p: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
            y = event_gru_fused_vmem(
                p, ev, el, fp32_matmul=True, interpret=True, retro_residual=True
            )
            assert isinstance(y, jax.Array)
            return jnp.sum(y.astype(jnp.float32) * dy.astype(jnp.float32)), y

        (_, y_ref_f32), g_ref_f32 = jax.jit(jax.value_and_grad(_val_ref_f32, has_aux=True))(params)
        (_, y_vmem_f32), g_vmem_f32 = jax.jit(jax.value_and_grad(_val_vmem_f32, has_aux=True))(
            params
        )
        fwd_err_f32 = float(jnp.max(jnp.abs(y_ref_f32.astype(jnp.float32) - y_vmem_f32)))
        assert fwd_err_f32 < 2.5e-2, f"T={t_total} retro_res FP32 Fwd max_abs={fwd_err_f32}"
        for k in _EVENT_GRU_RES_KEYS:
            gr = np.asarray(g_ref_f32[k], dtype=np.float32)
            gv = np.asarray(g_vmem_f32[k], dtype=np.float32)
            assert np.all(np.isfinite(gv)), f"Non-finite FP32 grad for {k}"
            norm = max(float(np.linalg.norm(gr)), 1e-8)
            rel = float(np.linalg.norm(gr - gv)) / norm
            assert rel < 1.5e-2, f"T={t_total} retro_res FP32 grad rel err for {k}: {rel:.4e}"

        # Step-0 zero-init params MUST still receive non-zero gradients on retro_alpha & w_censor!
        params_step0 = _make_eg_res_params(seed=142 + t_total, W=W, nonzero_res=False)
        (_, _), g0_vmem = jax.jit(jax.value_and_grad(_val_vmem_bf, has_aux=True))(params_step0)
        assert float(np.linalg.norm(np.asarray(g0_vmem["event_gru.retro_alpha"]))) > 1e-4
        assert float(np.linalg.norm(np.asarray(g0_vmem["event_gru.w_censor"]))) > 1e-4

    # 3. K2_v3 custom_gru_tb_fn & .retro_res / .retro_res.padded_40 auto-dispatch
    if check_extra_dispatch:
        tb_op = make_event_gru_vmem_tb_op(interpret=True)
        y_tb = jax.jit(
            lambda p: event_gru_forward(
                p,
                ev,
                el,
                gru_fp32_matmul=False,
                custom_gru_tb_fn=tb_op,
                retro_event_residual=True,
            )
        )(params)
        assert (
            float(jnp.max(jnp.abs(y_tb.astype(jnp.float32) - y_ref_bf.astype(jnp.float32))))
            <= 1.5e-2
        )

        base_fused_op = make_event_gru_fused_vmem_op(interpret=True, retro_event_pool=False)
        y_auto = jax.jit(
            lambda p: event_gru_forward(
                p,
                ev,
                el,
                gru_fp32_matmul=False,
                custom_gru_fused_fn=base_fused_op,
                retro_event_residual=True,
            )
        )(params)
        np.testing.assert_array_equal(np.asarray(y_auto), np.asarray(y_vmem_bf))
        y_pad40 = jax.jit(
            lambda p: event_gru_fused_vmem(
                p, ev, el, op=base_fused_op, return_padded_40=True, retro_residual=True
            )
        )(params)
        assert y_pad40.shape[1] == 40
        np.testing.assert_array_equal(np.asarray(y_pad40[:B, :SEQ_LEN, :]), np.asarray(y_vmem_bf))

    return {
        "fwd_err_f32": fwd_err_f32,
        "fwd_err_bf": fwd_err_bf,
        "max_grad_rel_bf": max_grad_rel_bf,
    }
