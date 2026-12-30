from __future__ import annotations

from ._common import (
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    KIND_DISCARD,
    TOK_SEAT_COL_RIICHI,
    Any,
    V8SearchConfig,
    V8SearchEngine,
    apply_root_agari_and_twin_gate_np,
    ensure_tpu_import_path,
    extract_zero_risk_np,
    math,
    np,
    patch,
    select_hard_turn_shortlists_np,
    select_v8_final_action_with_anti_gridlock,
)


def _wave148e_fused_sections3_5(
    _BaseCompactPool: Any,
    _ExtPool: Any,
    _SlicesMext: Any,
) -> None:
    # 3) Dead-work removal #1: `_gate_cohort_hard_roots` passes `zero_risk_3x34=None` so
    #    `extract_zero_risk_np` runs ONLY on the 2 hard rows instead of all 16 rows (0-bit identical).
    n_h16 = 16
    bf1 = np.uint16(0x3F80)
    tok16 = np.zeros((n_h16, 39, 128), dtype=np.uint16)
    tok16[:, 35, TOK_SEAT_COL_RIICHI] = bf1
    tok16[:, 0, 28] = bf1
    desc16 = np.zeros((n_h16, 32, 16), dtype=np.int8)
    for k_i in range(4):
        desc16[:, k_i, DESC_COL_KIND] = KIND_DISCARD
        desc16[:, k_i, DESC_COL_PRIMARY_FACE] = k_i
    lc16 = np.full((n_h16,), 4, dtype=np.int32)
    lg16 = np.full((n_h16, 32), -9.0, dtype=np.float32)
    lg16[:, 0] = 6.0
    lg16[:, 1] = 0.0
    # Only rows 3 and 11 are hard turns!
    lg16[[3, 11], 0] = 1.1
    lg16[[3, 11], 1] = 1.0
    lg16[[3, 11], 2] = 0.5
    lg16[[3, 11], 3] = 0.2

    zr_batch_sizes: list[int] = []
    orig_ezr = extract_zero_risk_np

    def _spy_ezr(arr: np.ndarray, *a: Any, **kw: Any) -> np.ndarray:
        zr_batch_sizes.append(int(arr.shape[0]))
        return orig_ezr(arr, *a, **kw)

    cfg_zr = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        inject_safe_shortlist=True,
        stratify_defensive=True,
        margin_thr=2.0,
    )
    eng_zr = V8SearchEngine(
        cfg=cfg_zr,
        mext=_SlicesMext(),
        eval_pool=_ExtPool(),
        sp=_BaseCompactPool(),
        root_actor_fn=lambda *_a: {},
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits={},
        rollout_buckets=(),
        wave_cap=64,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    try:
        with patch("hydra3_v8._runtime.extract_zero_risk_np", side_effect=_spy_ezr):
            ch_zr, gated_zr = eng_zr._gate_cohort_hard_roots(
                0, n_h16, tok16, desc16, lc16, lg16, None, None, None, None
            )
    finally:
        eng_zr.close()
    assert zr_batch_sizes == [2], (
        f"expected extract_zero_risk_np on 2 hard rows, got {zr_batch_sizes}"
    )
    assert gated_zr is not None and gated_zr["h_slots_l"] == [3, 11]
    eff_ref, _, has_ct_ref, cnt_ref = apply_root_agari_and_twin_gate_np(lg16, desc16, lc16, tok16)
    sl_ref, cands_ref, lps_ref, _ = select_hard_turn_shortlists_np(
        eff_ref,
        desc16,
        lc16,
        tok16,
        has_ct_ref,
        cnt_ref,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        inject_safe_shortlist=True,
        stratify_defensive=True,
        zero_risk_3x34=orig_ezr(tok16),
    )
    assert gated_zr["h_slots_l"] == sl_ref and ch_zr.shape == (n_h16,)
    for c_got, c_exp, lp_got, lp_exp in zip(
        gated_zr["h_cands"], cands_ref, gated_zr["h_lps"], lps_ref
    ):
        np.testing.assert_array_equal(c_got, c_exp)
        np.testing.assert_array_equal(lp_got, lp_exp)

    # 4) Dead-work removal #2: `select_v8_final_action_with_anti_gridlock` reuses `res_mp.pi_out`/
    #    `kl_div` when `override_active=True` and preserves <1e-12 exact Boltzmann tilt across all regimes.
    from hydra3_v8.safe_adapt_mp_pikl import select_mp_leakage_pikl_action_np as _orig_mp_pikl

    lp_ag = np.log(np.array([0.45, 0.35, 0.20], dtype=np.float64))
    w_u = np.ones((4,), dtype=np.float64)
    qo_ag = np.zeros((3, 3, 4), dtype=np.float64)
    qo_ag[0, 1, :] = 1.2
    for q_case, eps_v in (
        (np.array([[0.0] * 4, [0.40] * 4, [0.35] * 4], dtype=np.float64), 0.0),
        (np.array([[0.0] * 4, [0.40] * 4, [0.35] * 4], dtype=np.float64), 0.15),
        (np.array([[0.0] * 4, [0.0] * 4, [0.0] * 4], dtype=np.float64), 0.0),
        (np.array([[0.0] * 4, [-0.50] * 4, [-0.20] * 4], dtype=np.float64), 0.0),
    ):
        captured_mp: list[Any] = []

        def _spy_mp(*a: Any, _cap: list[Any] = captured_mp, **kw: Any) -> Any:
            r = _orig_mp_pikl(*a, **kw)
            _cap.append(r)
            return r

        with patch("hydra3_v8.search_v8_tpu.select_mp_leakage_pikl_action_np", side_effect=_spy_mp):
            out_ag = select_v8_final_action_with_anti_gridlock(
                lp_ag,
                q_case,
                w_u,
                tau=0.025,
                q_opps_worlds=qo_ag,
                incumbent_idx=0,
                mp_pikl_tau=0.08,
                mp_pikl_leak_weight=0.20,
                ggse_eps=eps_v,
                root_seed=148001,
            )
        assert len(captured_mp) == 1
        rmp = captured_mp[0]
        if rmp.override_active and eps_v == 0.0:
            assert out_ag.policy is rmp.pi_out
            assert math.isclose(out_ag.kl_div, float(rmp.kl_div), rel_tol=0.0, abs_tol=1.0e-15)
        # Verify exact <1e-12 match to reference continuous FP64 Boltzmann tilt.
        p0_ref = np.exp(lp_ag)
        p0_ref /= np.sum(p0_ref)
        qt = rmp.q_tilde
        logits_ref = np.log(p0_ref) + (qt - float(np.max(qt))) / 0.08
        pi_ref = np.exp(logits_ref - float(np.max(logits_ref)))
        pi_ref /= np.sum(pi_ref)
        if eps_v > 0.0:
            pi_ref = (1.0 - eps_v) * pi_ref + eps_v * p0_ref
            pi_ref /= np.sum(pi_ref)
        kl_ref = max(0.0, float(np.sum(pi_ref * (np.log(pi_ref) - np.log(p0_ref)))))
        assert out_ag.policy is not None
        np.testing.assert_allclose(out_ag.policy, pi_ref, atol=1.0e-12, rtol=1.0e-12)
        assert math.isclose(out_ag.kl_div, kl_ref, rel_tol=1.0e-11, abs_tol=1.0e-12)

    # 5) Live `_mahcu_tpu_ext` contract smoke check.
    ensure_tpu_import_path()
    try:
        import _mahcu_tpu_ext as mext_live  # type: ignore[import-not-found]
    except ImportError:
        return
    if hasattr(mext_live.BeliefSearchPool, "step_fused_group_and_pack_pub_fast"):
        assert hasattr(mext_live.BeliefSearchPool, "coalesce_slots_flat_pub_u32")
