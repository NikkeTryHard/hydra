from __future__ import annotations

from ._common import (
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    DESC_COL_PRIMARY_RED,
    KIND_ANKAN,
    KIND_CHI,
    KIND_DAIMINKAN,
    KIND_DISCARD,
    KIND_KAKAN,
    KIND_PON,
    KIND_RIICHI_DISCARD,
    KIND_TSUMOGIRI,
    TOK_MATCH_COL_IS_OORASU,
    TOK_MATCH_COL_IS_OVERTIME,
    TOK_MATCH_COL_IS_SOUTH4_PLUS,
    TOK_MATCH_ROW,
    TOK_OPP_SEAT_SLICE,
    TOK_SEAT_COL_MELD_COUNT,
    TOK_SEAT_COL_OPEN_MELD_COUNT,
    TOK_SEAT_COL_RIICHI,
    Any,
    Future,
    V8SearchConfig,
    V8SearchEngine,
    _f32_to_bf16_u16,
    _van_der_corput_phi2_np,
    apply_root_agari_and_twin_gate_np,
    asympcs_prune_survivors,
    create_belief_search_pool,
    detect_threat_turns_np,
    infonce_systematic_resample_np,
    math,
    np,
    patch,
    safebayes_temper_weights_np,
    select_hard_turn_shortlists_np,
    sys,
    types,
)


def test_p0_1_sqmc_dyadic_van_der_corput_prefix_unbiasedness() -> None:
    """Verify P0-1: Van der Corput radical inverse eliminates SQMC prefix-quantile bias."""
    np.testing.assert_allclose(
        _van_der_corput_phi2_np(8),
        [0.0, 0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875],
        atol=1.0e-12,
    )
    np.testing.assert_allclose(_van_der_corput_phi2_np(1), [0.0], atol=1.0e-12)
    np.testing.assert_allclose(
        _van_der_corput_phi2_np(6),
        [0.0, 0.5, 0.25, 0.75, 0.125, 0.625],
        atol=1.0e-12,
    )

    rng = np.random.default_rng(202604)
    k_prop, k_out = 192, 64
    worlds = np.zeros((1, k_prop, 4, 37), dtype=np.uint8)
    for k in range(k_prop):
        worlds[0, k, 0, 0] = k
    wv = np.ones((1, k_prop), dtype=np.uint8)
    scores = rng.normal(0.0, 0.7, size=(1, k_prop))
    threat = rng.uniform(0.0, 10.0, size=(k_prop,))
    sort_keys = threat[None, :]

    w_res, wv_res, _ = infonce_systematic_resample_np(
        worlds, wv, scores, k_out, temp=1.0, seed=91000, sort_keys=sort_keys
    )
    assert int(np.sum(wv_res)) == k_out
    picked = w_res[0, :, 0, 0].astype(np.int32)
    th = threat[picked]

    # Every dyadic prefix/half/quarter spans the entire [0, 1) threat distribution!
    mean_h0 = float(np.mean(th[0:32]))
    mean_h1 = float(np.mean(th[32:64]))
    mean_q0 = float(np.mean(th[0:16]))
    mean_q3 = float(np.mean(th[48:64]))
    assert abs(mean_h0 - mean_h1) < 0.35
    assert abs(mean_q0 - mean_q3) < 0.75

    # Across 200 seeds, dyadic prefix mean bias is O(1/K) instead of O(spread).
    diffs_half = []
    diffs_quarter = []
    for s_i in range(200):
        wr, _, _ = infonce_systematic_resample_np(
            worlds, wv, scores, k_out, temp=1.0, seed=5000 + s_i * 101, sort_keys=sort_keys
        )
        t_s = threat[wr[0, :, 0, 0].astype(np.int32)]
        diffs_half.append(abs(float(np.mean(t_s[0:32])) - float(np.mean(t_s[32:64]))))
        diffs_quarter.append(abs(float(np.mean(t_s[0:16])) - float(np.mean(t_s[48:64]))))
    assert float(np.mean(diffs_half)) < 0.25
    assert float(np.mean(diffs_quarter)) < 0.60


def test_p1_2_safebayes_target_k_worlds_no_shutoff_under_infonce() -> None:
    """Verify P1-2: target_k_worlds=64 prevents SafeBayes shutoff when InfoNCE ESS=35/192."""
    k_prop, k_target = 192, 64
    # Construct base_log_w with exact Kish ESS = 35 / 192 (0.1823 < 0.25):
    # 35 uniform top worlds at 0.0, 157 suppressed worlds at -20.0.
    base_lw = np.full((2, k_prop), -20.0, dtype=np.float64)
    base_lw[:, :35] = 0.0
    wv = np.ones((2, k_prop), dtype=np.uint8)
    hrm = np.array([1, 1], dtype=np.uint8)

    # Row 0: moderate SafeBayes signal favors 20 of the 35 InfoNCE worlds -> ESS >= 16 -> full eta!
    # Row 1: sharp SafeBayes signal favors only 4 of the 35 worlds -> bisection clamps to ESS >= 16!
    lls = np.full((2, k_prop), math.log(1.0e-4 + 0.005), dtype=np.float64)
    lls[0, :20] = math.log(1.0e-4 + 0.85)
    lls[1, :4] = math.log(1.0e-4 + 0.85)

    # Legacy target_k_worlds=0 preserves existing base-collapse guard (ESS/192=0.182 < 0.25 -> 0.0).
    _, _, eta_legacy, _ = safebayes_temper_weights_np(
        base_lw, lls, wv, hrm, eta=1.0, ess_floor=0.25, target_k_worlds=0
    )
    assert float(eta_legacy[0]) == 0.0 and float(eta_legacy[1]) == 0.0

    # With target_k_worlds=64: floor is ESS >= 16 (16/192 = 0.0833) -> SafeBayes runs!
    _, w_out, eta_eff, ess_r = safebayes_temper_weights_np(
        base_lw, lls, wv, hrm, eta=1.0, ess_floor=0.25, target_k_worlds=k_target
    )
    assert math.isclose(float(eta_eff[0]), 1.0, abs_tol=1.0e-12)
    assert float(ess_r[0]) * k_prop >= 16.0
    assert float(np.mean(w_out[0, :20])) > 10.0 * float(np.mean(w_out[0, 20:35]))

    assert 0.0 < float(eta_eff[1]) < 1.0
    assert 16.0 <= float(ess_r[1]) * k_prop < 16.5
    assert float(np.mean(w_out[1, :4])) > 2.0 * float(np.mean(w_out[1, 4:35]))


def test_p1_3_asympcs_bounded_range_variance_floor() -> None:
    """Verify P1-3: AsympCS variance floor blocks zero-var tie pruning while stopping clear wins."""
    k_32 = 32
    w_32 = np.ones((k_32,), dtype=np.float64)
    tau = 0.025
    # Zero empirical variance across all 32 worlds (identical Q), tiny prior gap tau*delta_lp=0.005.
    q_tie = np.tile(np.linspace(-0.3, 0.3, k_32, dtype=np.float64)[None, :], (2, 1))
    lp_tie = np.array([0.0, -0.005 / tau], dtype=np.float64)
    surv_tie = asympcs_prune_survivors(lp_tie, q_tie, w_32, tau=tau, alpha=0.05)
    assert surv_tie.tolist() == [0, 1]

    # Clearly separated arms (delta = 0.20 >> rad_floor ~ 0.015) still early-stop cleanly at K=32!
    q_sep = np.stack([q_tie[0], q_tie[0] - 0.20], axis=0)
    surv_sep = asympcs_prune_survivors(
        np.zeros((2,), dtype=np.float64), q_sep, w_32, tau=0.0, alpha=0.05
    )
    assert surv_sep.tolist() == [0]

    # At K=64 the variance floor shrinks as 1/K^1.5 so a moderate 0.02 gap prunes cleanly.
    k_64 = 64
    q_64 = np.zeros((2, k_64), dtype=np.float64)
    q_64[1] = -0.02
    surv_64 = asympcs_prune_survivors(
        np.zeros((2,), dtype=np.float64),
        q_64,
        np.ones((k_64,), dtype=np.float64),
        tau=0.0,
        alpha=0.05,
    )
    assert surv_64.tolist() == [0]


def test_p1_4_twin_collapse_logaddexp_mass_preservation() -> None:
    """Verify P1-4: identical-tile twin collapse merges logits via exact logaddexp."""
    b_sz = 3
    desc = np.full((b_sz, 32, 16), -1, dtype=np.int8)
    lc = np.array([3, 3, 3], dtype=np.int32)
    logits = np.full((b_sz, 32), -9.0, dtype=np.float32)

    # Row 0: DISCARD(4)=1.0, TSUMOGIRI(4)=0.8 -> DISCARD wins; merged=logaddexp(1.0, 0.8)=1.598 > 1.3!
    desc[0, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 4, 0]
    desc[0, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_TSUMOGIRI,
        4,
        0,
    ]
    desc[0, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 9, 0]
    logits[0, :3] = [1.0, 0.8, 1.3]

    # Row 1: TSUMOGIRI(7) beats DISCARD(7) (0.7 vs 1.2) -> slot 1 survives with logaddexp(1.2, 0.7).
    desc[1, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 7, 0]
    desc[1, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_TSUMOGIRI,
        7,
        0,
    ]
    desc[1, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 2, 0]
    logits[1, :3] = [0.7, 1.2, 0.5]

    # Row 2: Exact tie (2.0 vs 2.0) -> lower slot 0 survives with 2.0 + ln(2).
    desc[2, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 3, 0]
    desc[2, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_TSUMOGIRI,
        3,
        0,
    ]
    desc[2, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 8, 0]
    logits[2, :3] = [2.0, 2.0, 2.5]

    tok = np.zeros((b_sz, 39, 128), dtype=np.uint16)
    eff_lg, chosen, _, eff_cnt = apply_root_agari_and_twin_gate_np(logits, desc, lc, tok)

    assert eff_cnt.tolist() == [2, 2, 2]
    assert chosen.tolist() == [0, 1, 0]
    assert math.isclose(float(eff_lg[0, 0]), float(np.logaddexp(1.0, 0.8)), abs_tol=1.0e-6)
    assert eff_lg[0, 1] <= -1.0e20
    assert math.isclose(float(eff_lg[1, 1]), float(np.logaddexp(1.2, 0.7)), abs_tol=1.0e-6)
    assert eff_lg[1, 0] <= -1.0e20
    assert math.isclose(float(eff_lg[2, 0]), 2.0 + math.log(2.0), abs_tol=1.0e-6)
    assert eff_lg[2, 1] <= -1.0e20

    # Verify exact softmax probability conservation: pi_after(win) == pi_before(twin0) + pi_before(twin1).
    for r, win_s in ((0, 0), (1, 1), (2, 0)):
        raw_p = np.exp(logits[r, :3].astype(np.float64))
        raw_p /= np.sum(raw_p)
        eff_p = np.exp(np.maximum(eff_lg[r, :3].astype(np.float64), -80.0))
        eff_p = np.where(eff_lg[r, :3] > -1.0e20, eff_p, 0.0)
        eff_p /= np.sum(eff_p)
        assert math.isclose(float(eff_p[win_s]), float(raw_p[0] + raw_p[1]), abs_tol=1.0e-6)
        assert math.isclose(float(eff_p[2]), float(raw_p[2]), abs_tol=1.0e-6)


def test_wave6a_four_slot_default_and_small_bucket_inline_h2d() -> None:
    """Verify 6-slot default (with safe clamp to 4), 2-worker H2D, and inline B<=512 dispatch."""
    seen_pool_kwargs: list[dict[str, Any]] = []

    class _MockPoolFactory:
        def BeliefSearchPool(self, tables_dir: str, **kw: Any) -> Any:
            seen_pool_kwargs.append({"tables_dir": tables_dir, **kw})
            return types.SimpleNamespace(num_slots=kw["num_slots"])

    sp6 = create_belief_search_pool(
        _MockPoolFactory(), "mahcu/assets", batch_size=6144, num_threads=16, wire_version=6
    )
    assert sp6.num_slots == 6
    assert seen_pool_kwargs[0]["num_slots"] == 6

    import threading

    big_started = threading.Event()
    release_big = threading.Event()
    small_thread_ids: list[int] = []
    big_thread_ids: list[int] = []
    main_tid = threading.get_ident()

    def _big_jit(inf_p: Any, flat_u32: np.ndarray) -> np.ndarray:
        del inf_p
        big_thread_ids.append(threading.get_ident())
        big_started.set()
        assert release_big.wait(timeout=5.0)
        return np.zeros((int(flat_u32.size) // 2,), dtype=np.int32)

    def _small_jit(inf_p: Any, flat_u32: np.ndarray) -> np.ndarray:
        del inf_p
        small_thread_ids.append(threading.get_ident())
        return np.ones((int(flat_u32.size) // 2,), dtype=np.int32)

    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.bfloat16 = np.uint16  # type: ignore[attr-defined]
    fake_jax = types.ModuleType("jax")
    fake_jax.numpy = fake_jnp  # type: ignore[attr-defined]
    fake_jax.device_put = lambda x, sh: x  # type: ignore[attr-defined]

    cfg = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st")
    with patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}):
        eng = V8SearchEngine(
            cfg=cfg,
            mext=None,
            eval_pool=None,
            sp=types.SimpleNamespace(num_slots=4),
            root_actor_fn=lambda *a: {},
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({256: _small_jit, 512: _small_jit, 6144: _big_jit},),
            pub_splits={256: (256, 512), 512: (512, 1024), 6144: (6144, 12288)},
            rollout_buckets=(256, 512, 6144),
            wave_cap=6144,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding="fake_tpu_sharding",
            b2_logit_bias=-math.log(4.0),
            is_cpu=False,
        )
        try:
            assert eng.num_slots == 4
            assert eng._h2d_exec is not None
            assert eng._h2d_exec._max_workers == 2

            # Saturate BOTH H2D workers with blocked B=6144 jobs; B=256 and B=512 MUST complete
            # immediately inline on the calling thread without waiting behind B=6144!
            fut_big1 = eng._submit_flat(np.zeros((12288,), dtype=np.uint32), 6144, 0)
            fut_big2 = eng._submit_flat(np.zeros((12288,), dtype=np.uint32), 6144, 0)
            assert isinstance(fut_big1, Future) and isinstance(fut_big2, Future)
            assert big_started.wait(timeout=5.0)

            res_256 = eng._submit_flat(np.zeros((512,), dtype=np.uint32), 256, 0)
            res_512 = eng._submit_flat(np.zeros((1024,), dtype=np.uint32), 512, 0)
            assert not isinstance(res_256, Future) and not isinstance(res_512, Future)
            assert int(np.sum(res_256)) == 256 and int(np.sum(res_512)) == 512
            assert small_thread_ids == [main_tid, main_tid]

            release_big.set()
            assert int(fut_big1.result(timeout=5.0).size) == 6144
            assert int(fut_big2.result(timeout=5.0).size) == 6144
            assert all(tid != main_tid for tid in big_thread_ids)
        finally:
            release_big.set()
            eng.close()


def test_wave5a_randomly_shifted_van_der_corput_prefix_stratification() -> None:
    """Verify Randomly Shifted Van der Corput covers BOTH even & odd strata on K, K/2, K/4."""
    np.testing.assert_allclose(
        _van_der_corput_phi2_np(8), [0.0, 0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875], atol=1e-15
    )
    np.testing.assert_allclose(_van_der_corput_phi2_np(1), [0.0], atol=1e-15)
    np.testing.assert_allclose(
        _van_der_corput_phi2_np(6), [0.0, 0.5, 0.25, 0.75, 0.125, 0.625], atol=1e-15
    )

    # 64 uniform worlds labeled 0..63 (each represents interval [j/64, (j+1)/64) in [0, 1)).
    # Under legacy u0 ~ [0, 1/64) + bit-reversal, odd worlds (1, 3, 5, ..., 63) had ZERO
    # probability in the K/2=32 prefix and 3/4 of worlds had ZERO probability in K/4=16!
    k_out = 64
    worlds = np.zeros((1, k_out, 4, 37), dtype=np.uint8)
    for j in range(k_out):
        worlds[0, j, 0, 0] = j
    wv = np.ones((1, k_out), dtype=np.uint8)
    scores = np.zeros((1, k_out), dtype=np.float64)
    sort_keys = np.arange(k_out, dtype=np.float64)[None, :]

    n_trials = 2000
    counts_full = np.zeros((k_out,), dtype=np.float64)
    counts_half = np.zeros((k_out,), dtype=np.float64)
    counts_qtr = np.zeros((k_out,), dtype=np.float64)

    for s_i in range(n_trials):
        w_res, _, _ = infonce_systematic_resample_np(
            worlds, wv, scores, k_out, temp=1.0, seed=70000 + s_i * 4099, sort_keys=sort_keys
        )
        ids = w_res[0, :, 0, 0].astype(np.int32)
        # Exact 1-point-per-stratum check on EVERY single trial for K=64, K/2=32, K/4=16!
        assert np.unique(ids).size == 64
        assert np.unique(ids[:32] // 2).size == 32
        assert np.unique(ids[:16] // 4).size == 16

        counts_full += np.bincount(ids, minlength=k_out)
        counts_half += np.bincount(ids[:32], minlength=k_out)
        counts_qtr += np.bincount(ids[:16], minlength=k_out)

    # Marginal probability across BOTH even and odd subintervals must equal 1/64 for K, K/2, K/4!
    p_full = counts_full / float(n_trials * 64)
    p_half = counts_half / float(n_trials * 32)
    p_qtr = counts_qtr / float(n_trials * 16)
    np.testing.assert_allclose(p_full, 1.0 / 64.0, atol=1.0e-12)
    assert float(np.min(p_half[1::2])) > 0.011 and float(np.max(np.abs(p_half - 1.0 / 64.0))) < 4e-3
    assert float(np.min(p_qtr[1::2])) > 0.010 and float(np.max(np.abs(p_qtr - 1.0 / 64.0))) < 5e-3

    # Non-power-of-2 K (K=6 and K=48): exact unbiasedness E[count_i] = K * p_i!
    rng = np.random.default_rng(202609)
    for k_np2 in (6, 48):
        k_p = 64
        sc_np2 = rng.normal(0.0, 0.7, size=(1, k_p))
        ex = np.exp(sc_np2[0] - np.max(sc_np2[0]))
        p_true = ex / np.sum(ex)
        cnt_np2 = np.zeros((k_p,), dtype=np.float64)
        for s_i in range(n_trials):
            wr, _, _ = infonce_systematic_resample_np(
                worlds, wv, sc_np2, k_np2, temp=1.0, seed=90000 + s_i * 65537, sort_keys=sort_keys
            )
            cnt_np2 += np.bincount(wr[0, :, 0, 0].astype(np.int32), minlength=k_p)
        emp = cnt_np2 / float(n_trials * k_np2)
        assert float(np.max(np.abs(emp - p_true))) < 6.0e-3


def test_wave6b_threat_aware_gate() -> None:
    """Verify --threat-margin-thr widens threat turns (Riichi/2-meld/S4-West/Call) & skips calm."""
    bf1 = _f32_to_bf16_u16(1.0)
    bf05 = _f32_to_bf16_u16(0.5)
    bf025 = _f32_to_bf16_u16(0.25)

    # 8 roots all with logit margin = 3.0 (between margin_thr=2.0 and threat_margin_thr=4.5):
    # 0: Calm East-1 discard, 0 opp Riichi, 1 opp meld (0.25 < 0.5) -> MUST NOT trigger!
    # 1: Opp 1 in Riichi (Seat[36] col 94 = 1.0) -> MUST trigger!
    # 2: Opp 2 has 2 melds (Seat[37] col 93 = 0.5) -> MUST trigger!
    # 3: Opp 0 has 2 open melds (Seat[35] col 33 = 0.5) -> MUST trigger!
    # 4: South-4 Oorasu (Match[38] col 9 = 1.0) -> MUST trigger!
    # 5: West overtime (Match[38] col 10 = 1.0) -> MUST trigger!
    # 6: Hero has legal Riichi (desc_bk kind = KIND_RIICHI_DISCARD) -> MUST trigger!
    # 7: Hero has legal Call (desc_bk kind = KIND_PON) -> MUST trigger!
    b_sz = 8
    tok = np.zeros((b_sz, 39, 128), dtype=np.uint16)
    desc = np.full((b_sz, 32, 16), -1, dtype=np.int8)
    lc = np.full((b_sz,), 2, dtype=np.int32)
    logits = np.full((b_sz, 32), -9.0, dtype=np.float32)
    logits[:, 0] = 4.0
    logits[:, 1] = 1.0  # margin = 3.0; p_1 = exp(-3)/(1+exp(-3)) = 0.0474 >= min_prior=0.01

    for r in range(b_sz):
        desc[r, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_DISCARD,
            1,
            0,
        ]
        desc[r, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_DISCARD,
            2,
            0,
        ]

    tok[0, TOK_OPP_SEAT_SLICE.start, TOK_SEAT_COL_MELD_COUNT] = bf025  # only 1 meld (calm)
    tok[1, TOK_OPP_SEAT_SLICE.start + 1, TOK_SEAT_COL_RIICHI] = bf1
    tok[2, TOK_OPP_SEAT_SLICE.start + 2, TOK_SEAT_COL_MELD_COUNT] = bf05
    tok[3, TOK_OPP_SEAT_SLICE.start, TOK_SEAT_COL_OPEN_MELD_COUNT] = bf05
    tok[4, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU] = bf1
    tok[5, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OVERTIME] = bf1
    desc[6, 1, DESC_COL_KIND] = KIND_RIICHI_DISCARD
    desc[7, 0, DESC_COL_KIND] = 0
    desc[7, 1, DESC_COL_KIND] = KIND_PON

    is_t, o_rii, o_m2, _, _ = detect_threat_turns_np(tok, desc, lc)
    assert is_t.tolist() == [False, True, True, True, True, True, True, True]
    assert o_rii[1].tolist() == [False, True, False]
    assert o_m2[0].tolist() == [False, False, False]
    assert o_m2[2].tolist() == [False, False, True]
    assert o_m2[3].tolist() == [True, False, False]

    # Also verify KIND_CHI, KIND_DAIMINKAN, KIND_ANKAN, KIND_KAKAN & col 107 South-4+ trigger.
    for extra_k in (KIND_CHI, KIND_DAIMINKAN, KIND_ANKAN, KIND_KAKAN):
        d_k = desc[:1].copy()
        d_k[0, 1, DESC_COL_KIND] = extra_k
        assert detect_threat_turns_np(np.zeros((1, 39, 128), dtype=np.uint16), d_k, lc[:1])[0][0]
    t_s4 = np.zeros((1, 39, 128), dtype=np.uint16)
    t_s4[0, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
    assert detect_threat_turns_np(t_s4, desc[:1], lc[:1])[0][0]

    eff_lg, _, has_ct, eff_cnt = apply_root_agari_and_twin_gate_np(logits, desc, lc, tok)

    # Default threat_margin_thr=-1.0: margin 3.0 >= margin_thr=2.0 -> ZERO roots searched!
    slots_off, _, _, _ = select_hard_turn_shortlists_np(
        eff_lg, desc, lc, tok, has_ct, eff_cnt, margin_thr=2.0, shortlist_m=4, min_prior=0.01
    )
    assert slots_off == []

    # Active threat_margin_thr=4.5: roots 1..7 trigger search, calm root 0 stays untouched!
    slots_on, _, _, _ = select_hard_turn_shortlists_np(
        eff_lg,
        desc,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        threat_margin_thr=4.5,
    )
    assert slots_on == [1, 2, 3, 4, 5, 6, 7]

    # Calm turn with narrow margin < 2.0 STILL triggers normally.
    logits_narrow = logits[:1].copy()
    logits_narrow[0, 1] = 2.5  # margin = 1.5 < 2.0
    eff_n, _, ct_n, cnt_n = apply_root_agari_and_twin_gate_np(
        logits_narrow, desc[:1], lc[:1], tok[:1]
    )
    slots_n, _, _, _ = select_hard_turn_shortlists_np(
        eff_n,
        desc[:1],
        lc[:1],
        tok[:1],
        ct_n,
        cnt_n,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        threat_margin_thr=4.5,
    )
    assert slots_n == [0]
