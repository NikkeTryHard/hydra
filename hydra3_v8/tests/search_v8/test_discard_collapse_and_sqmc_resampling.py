from __future__ import annotations

from ._common import (
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    DESC_COL_PRIMARY_RED,
    INFONCE_G_BUCKETS,
    KIND_DISCARD,
    KIND_RIICHI_DISCARD,
    KIND_TSUMOGIRI,
    TOK_OPP_SEAT_SLICE,
    TOK_SEAT_COL_RIICHI,
    Any,
    V8SearchConfig,
    V8SearchEngine,
    V8SearchTelemetry,
    _f32_to_bf16_u16,
    apply_root_agari_and_twin_gate_np,
    build_shortlist,
    compute_world_threat_keys_np,
    infonce_systematic_resample_np,
    math,
    np,
    patch,
    same_tile_discard_twin_mask_np,
    sample_hard_worlds,
    select_v8_seq_halving,
    sys,
    types,
    warmup_v8_tpu_buckets,
)


def test_same_tile_discard_twin_collapse_and_false_hard_turn_suppression() -> None:
    """Verify identical-tile (DISCARD, TSUMOGIRI) collapse prevents false hard-turns & slot waste."""
    # Row 0: top-1 DISCARD(face=4, red=0) = 3.0, top-2 TSUMOGIRI(face=4, red=0) = 2.8,
    #        distinct DISCARD(face=10, red=0) = 0.2. Raw margin=0.2 < 2.0, distinct margin=2.8 >= 2.0!
    # Row 1: distinct top-1 = 2.0, twin pair at #2/#3 (DISCARD(5)=1.5, TSUMOGIRI(5)=1.4),
    #        distinct #4 = 1.2, #5 = 1.0 -> M=4 shortlist MUST pick [0, 1, 3, 4], NOT [0, 1, 2, 3]!
    # Row 2: DISCARD(face=4, red=1) aka-5m vs TSUMOGIRI(face=4, red=0) black-5m -> NOT twins!
    # Row 3: RIICHI_DISCARD(face=4, red=0) vs TSUMOGIRI(face=4, red=0) -> NOT twins!
    b_sz = 4
    desc = np.full((b_sz, 32, 16), -1, dtype=np.int8)
    lc = np.array([3, 5, 2, 2], dtype=np.int32)
    logits = np.full((b_sz, 32), -9.0, dtype=np.float32)

    # Row 0
    desc[0, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 4, 0]
    desc[0, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_TSUMOGIRI,
        4,
        0,
    ]
    desc[0, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 10, 0]
    logits[0, :3] = [3.0, 2.8, 0.2]

    # Row 1
    desc[1, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 1, 0]
    desc[1, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 5, 0]
    desc[1, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_TSUMOGIRI,
        5,
        0,
    ]
    desc[1, 3, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 6, 0]
    desc[1, 4, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 7, 0]
    logits[1, :5] = [2.0, 1.5, 1.4, 1.2, 1.0]

    # Row 2 (red-5 vs black-5)
    desc[2, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 4, 1]
    desc[2, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_TSUMOGIRI,
        4,
        0,
    ]
    logits[2, :2] = [2.0, 1.8]

    # Row 3 (riichi discard vs tsumogiri)
    desc[3, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_RIICHI_DISCARD,
        4,
        0,
    ]
    desc[3, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_TSUMOGIRI,
        4,
        0,
    ]
    logits[3, :2] = [2.0, 1.8]

    dup = same_tile_discard_twin_mask_np(desc, lc, logits)
    assert dup[0, :3].tolist() == [False, True, False]
    assert dup[1, :5].tolist() == [False, False, True, False, False]
    assert dup[2, :2].tolist() == [False, False]
    assert dup[3, :2].tolist() == [False, False]

    tok = np.zeros((b_sz, 39, 128), dtype=np.uint16)
    eff_lg, chosen, _, eff_cnt = apply_root_agari_and_twin_gate_np(logits, desc, lc, tok)
    # Row 1 merges twin (1.5, 1.4) via logaddexp -> 2.1444 > 2.0, so tile 5 (slot 1) beats slot 0!
    assert chosen.tolist() == [0, 1, 0, 0]
    assert eff_cnt.tolist() == [2, 4, 2, 2]
    assert math.isclose(float(eff_lg[0, 0]), float(np.logaddexp(3.0, 2.8)), abs_tol=1.0e-6)
    assert math.isclose(float(eff_lg[1, 1]), float(np.logaddexp(1.5, 1.4)), abs_tol=1.0e-6)
    # Row 0 distinct margin is logaddexp(3.0, 2.8) - 0.2 = 3.398 >= 2.0 -> NOT a hard turn!
    top2 = np.partition(eff_lg, 30, axis=-1)[:, 30:32]
    assert float(top2[0, 1] - top2[0, 0]) > 3.39
    # Row 1 shortlist must use all 4 distinct slots [1, 0, 3, 4], skipping twin slot 2 even at min_prior=0!
    cs1, _ = build_shortlist(eff_lg[1], int(lc[1]), shortlist_m=4, min_prior=0.0)
    assert cs1.tolist() == [1, 0, 3, 4]

    # Verify engine treats Row 0 as non-hard turn (zero search waves)!
    class _FailIfSearchedPool:
        def get_hero_state_bytes_and_actions(self, *args: Any, **kw: Any) -> Any:
            raise AssertionError("Twin pair should NOT trigger false hard turn")

    cfg = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", margin_thr=2.0)
    eng = V8SearchEngine(
        cfg=cfg,
        mext=None,
        eval_pool=_FailIfSearchedPool(),
        sp=types.SimpleNamespace(num_slots=2),
        root_actor_fn=lambda *a: {"action_logits": logits[:1]},
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits={},
        rollout_buckets=(128,),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=-math.log(4.0),
        is_cpu=True,
    )
    out = eng.select_cohort_actions(
        0,
        {
            "n_hero": 1,
            "hero_tok_pad128_u16": tok[:1],
            "hero_events_u32": np.zeros((1, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((1,), dtype=np.int32),
            "hero_desc_bk": desc[:1],
            "hero_legal_counts": lc[:1],
        },
    )
    assert out.tolist() == [0]
    assert eng.telemetry.hard_turns == 0


def test_infonce_warmup_uses_bfloat16_not_float32() -> None:
    """Verify P1-1 fix: warmup_v8_tpu_buckets passes bfloat16 (never float32) to infonce_jit."""
    import ml_dtypes

    bf16_type = ml_dtypes.bfloat16
    seen_calls: list[tuple[tuple[int, ...], np.dtype[Any], bool]] = []

    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.bfloat16 = bf16_type  # type: ignore[attr-defined]
    fake_jax = types.ModuleType("jax")
    fake_jax.numpy = fake_jnp  # type: ignore[attr-defined]
    fake_jax.device_put = lambda x, sh: x  # type: ignore[attr-defined]
    fake_jax.block_until_ready = lambda x: x  # type: ignore[attr-defined]
    fake_cfg = types.ModuleType("hydra3_tpu.config")
    fake_cfg.CAND_FEAT_COLS_V73 = 16  # type: ignore[attr-defined]
    fake_cfg.TOK_EXT_COLS_V73 = 32  # type: ignore[attr-defined]
    fake_pkg = types.ModuleType("hydra3_tpu")
    fake_pkg.config = fake_cfg  # type: ignore[attr-defined]

    def _spy_ic_no_phys(params: Any, ed: np.ndarray, wd: np.ndarray) -> np.ndarray:
        del params
        assert wd.dtype == np.uint8
        seen_calls.append((ed.shape, ed.dtype, False))
        return np.zeros((ed.shape[0], wd.shape[1]), dtype=np.float32)

    def _spy_ic_phys(params: Any, ed: np.ndarray, wd: np.ndarray, pd: np.ndarray) -> np.ndarray:
        del params
        assert wd.dtype == np.uint8 and pd.dtype == np.uint32
        seen_calls.append((ed.shape, ed.dtype, True))
        return np.zeros((ed.shape[0], wd.shape[1]), dtype=np.float32)

    mods = {
        "jax": fake_jax,
        "jax.numpy": fake_jnp,
        "hydra3_tpu": fake_pkg,
        "hydra3_tpu.config": fake_cfg,
    }
    with patch.dict(sys.modules, mods):
        warmup_v8_tpu_buckets(
            root_jit=lambda *a: a,
            hero_fwd_p={},
            hero_buckets=(),
            wire_v=6,
            jits_by_cfg={},
            portfolio_cfgs=(),
            portfolio_infs=(),
            rollout_buckets=(),
            pub_splits={},
            infonce_jit=_spy_ic_no_phys,
            infonce_params={"w": 1},
            infonce_use_physics=False,
            hero_width=512,
            k_prop=192,
            sh=None,
        )
        warmup_v8_tpu_buckets(
            root_jit=lambda *a: a,
            hero_fwd_p={},
            hero_buckets=(),
            wire_v=6,
            jits_by_cfg={},
            portfolio_cfgs=(),
            portfolio_infs=(),
            rollout_buckets=(),
            pub_splits={},
            infonce_jit=_spy_ic_phys,
            infonce_params={"w": 1},
            infonce_use_physics=True,
            hero_width=512,
            k_prop=192,
            sh=None,
        )

    assert len(seen_calls) == 2 * len(INFONCE_G_BUCKETS)
    for idx, g_b in enumerate(INFONCE_G_BUCKETS):
        sh0, dt0, p0 = seen_calls[idx]
        sh1, dt1, p1 = seen_calls[len(INFONCE_G_BUCKETS) + idx]
        assert sh0 == (g_b, 39, 512) and sh1 == (g_b, 39, 512)
        assert dt0 == np.dtype(bf16_type) and dt0 != np.dtype(np.float32)
        assert dt1 == np.dtype(bf16_type) and dt1 != np.dtype(np.float32)
        assert p0 is False and p1 is True


def test_p2_1_crn_se_eliminated_prior_and_fallback_denominator() -> None:
    """Verify P2-1: SeqHalving eliminated-prior crn_se > 0 & fallback-adjusted telemetry."""
    rng = np.random.default_rng(777)
    k_tot = 64
    base = rng.normal(0.0, 0.5, size=k_tot)
    # Candidate 0 (prior) is worst and eliminated in Stage 1 [0, 32); Candidate 1 wins (s[0] != 0)!
    noise1 = rng.normal(0.0, 0.04, size=k_tot)
    q_full = np.stack(
        [
            base + 0.00,
            base + 0.45 + noise1,
            base + 0.20 + rng.normal(0.0, 0.03, size=k_tot),
            base - 0.15 + rng.normal(0.0, 0.03, size=k_tot),
        ],
        axis=0,
    )
    log_pi = np.log(np.array([0.40, 0.25, 0.20, 0.15], dtype=np.float64))
    ww = np.ones((k_tot,), dtype=np.float64)

    dec = select_v8_seq_halving(
        log_pi, lambda c, ws, we: q_full[c, ws:we], ww, tau=0.025, seq_halving=True
    )
    assert dec.best_m == 1
    # Prior 0 was eliminated after Stage 1 [0, 32); winner is surv[0]==1, crn_se MUST be > 0!
    diff_s1 = q_full[1, :32] - q_full[0, :32]
    exp_se = float(np.std(diff_s1, ddof=1) / math.sqrt(32.0))
    assert dec.crn_se > 0.0
    assert math.isclose(dec.crn_se, exp_se, rel_tol=1.0e-12, abs_tol=1.0e-12)

    # Telemetry denominator must be max(hard_turns - world_fallback_roots, 1).
    tel = V8SearchTelemetry(
        decision_turns=20,
        hard_turns=10,
        world_fallback_roots=2,
        ess_ratio_sum=6.4,
        jensen_gap_sum=1.6,
        crn_se_sum=0.8,
        adaptive_k_worlds_used_sum=400,
    )
    td = tel.to_dict()
    assert math.isclose(td["ess_ratio"], 6.4 / 8.0, abs_tol=1.0e-12)
    assert math.isclose(td["jensen_gap"], 1.6 / 8.0, abs_tol=1.0e-12)
    assert math.isclose(td["crn_se"], 0.8 / 8.0, abs_tol=1.0e-12)
    assert math.isclose(td["mean_k_used"], 400.0 / 8.0, abs_tol=1.0e-12)

    # All-fallback edge case stays clean (no ZeroDivisionError, default ess_ratio=1.0).
    tel_all_fb = V8SearchTelemetry(decision_turns=5, hard_turns=3, world_fallback_roots=3)
    td_fb = tel_all_fb.to_dict()
    assert td_fb["ess_ratio"] == 1.0 and td_fb["jensen_gap"] == 0.0 and td_fb["crn_se"] == 0.0


def test_danger_sorted_sqmc_unbiasedness_variance_reduction_and_threat_keys() -> None:
    """Verify SQMC danger-sorted resampling preserves exact E[count/K]=p and slashes variance."""
    rng = np.random.default_rng(12345)
    k_prop, k_out = 96, 32
    worlds = np.zeros((1, k_prop, 4, 37), dtype=np.uint8)
    for k in range(k_prop):
        worlds[0, k, 0, 0] = k  # unique world ID tag
    wv = np.ones((1, k_prop), dtype=np.uint8)
    scores = rng.normal(0.0, 0.8, size=(1, k_prop))
    temp = 1.0
    # True softmax distribution p_i
    sc_s = scores[0] - np.max(scores[0])
    p_true = np.exp(sc_s / temp)
    p_true /= np.sum(p_true)

    # Assign 25% of worlds randomly scattered across indices as "high-danger deal-in" worlds.
    is_danger = np.zeros((k_prop,), dtype=np.float64)
    danger_idx = rng.choice(k_prop, size=24, replace=False)
    is_danger[danger_idx] = 1.0
    sort_keys = (is_danger * 10.0 + rng.uniform(0.0, 1.0, size=k_prop))[None, :]
    p_danger = float(np.dot(p_true, is_danger))

    # Backward compatibility check: sort_keys=None deterministic & valid.
    w_base, wv_base, ess_base = infonce_systematic_resample_np(
        worlds, wv, scores, k_out, temp, seed=42
    )
    assert w_base.shape == (1, k_out, 4, 37) and int(np.sum(wv_base)) == k_out
    assert 0.0 < float(ess_base[0]) <= 1.0

    # Empirical expectation & danger-fraction variance over 4000 distinct seeds.
    n_trials = 4000
    emp_counts = np.zeros((k_prop,), dtype=np.float64)
    danger_frac_sqmc = np.empty((n_trials,), dtype=np.float64)
    for s_i in range(n_trials):
        w_res, _, _ = infonce_systematic_resample_np(
            worlds, wv, scores, k_out, temp, seed=1000 + s_i * 7919, sort_keys=sort_keys
        )
        ids = w_res[0, :, 0, 0].astype(np.int32)
        emp_counts += np.bincount(ids, minlength=k_prop)
        danger_frac_sqmc[s_i] = float(np.mean(is_danger[ids]))

    emp_p = emp_counts / float(n_trials * k_out)
    assert float(np.max(np.abs(emp_p - p_true))) < 4.0e-3
    assert math.isclose(float(np.mean(danger_frac_sqmc)), p_danger, abs_tol=2.0e-3)

    # Analytical i.i.d. binomial variance of danger fraction is p_d*(1-p_d)/K.
    var_iid = p_danger * (1.0 - p_danger) / float(k_out)
    var_sqmc = float(np.var(danger_frac_sqmc))
    # Gerber & Chopin SQMC cuts deal-in indicator variance by > 20x (bound <= 0.25 / K^2)!
    assert var_sqmc <= (0.25 / float(k_out * k_out)) + 1.0e-5
    assert var_sqmc < 0.05 * var_iid

    # Threat key sanity: high-dora + hero-wait-overlap + Riichi opponent scores strictly higher!
    tok = np.zeros((1, 39, 128), dtype=np.uint16)
    tok[0, 4, 0] = _f32_to_bf16_u16(2.0)  # Hero holds face 4 (5m)
    tok[0, 4, 7] = _f32_to_bf16_u16(0.5)  # 2x dora on face 4
    tok[0, TOK_OPP_SEAT_SLICE.start, TOK_SEAT_COL_RIICHI] = _f32_to_bf16_u16(1.0)  # Opp 0 Riichi
    w_cmp = np.zeros((1, 2, 4, 37), dtype=np.uint8)
    w_cmp[0, 0, 0, 27] = 1  # World 0: safe non-dora honor
    w_cmp[0, 1, 0, 4] = 2  # World 1: Riichi opp holds 2x dora 5m + red 5m
    w_cmp[0, 1, 0, 34] = 1
    tk = compute_world_threat_keys_np(w_cmp, tok)
    assert float(tk[0, 1]) > float(tk[0, 0])

    # With physics bitmask: opponent legal_ron on Hero's candidate face 4 dominates threat key!
    phys = np.zeros((1, 2, 3, 4), dtype=np.uint32)
    phys[0, 1, 0, 1] = np.uint32(1 << 4)  # opp 0 legal_ron on face 4
    phys[0, 1, 0, 2] = np.uint32(1 << 4)  # is_tenpai=1, shanten=0
    cand_m = np.zeros((1, 34), dtype=np.float32)
    cand_m[0, 4] = 1.0
    tk_p = compute_world_threat_keys_np(w_cmp, tok, phys=phys, cand_tile_mask=cand_m)
    assert float(tk_p[0, 1]) > float(tk_p[0, 0]) + 20.0

    # Stage-0 opt-in --sqmc-stage0 requests K=k_prop and danger-sorted resamples down to k_worlds!
    seen_k: list[int] = []

    class _MockMextSqmc:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, args, kw
            seen_k.append(int(K))
            g = len(sb_list)
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.linspace(-1.0, 1.0, K, dtype=np.float32)[None, :].repeat(
                    g, axis=0
                ),
                "raw_riichi_invalid": 0,
            }

    tel_s0 = V8SearchTelemetry()
    cfg_s0 = V8SearchConfig(
        cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=32, k_prop=96, sqmc_stage0=True
    )
    cfg_s0.validate()
    w_s0, wv_s0, wt_s0 = sample_hard_worlds(
        cfg=cfg_s0,
        mext=_MockMextSqmc(),
        sp=None,
        telemetry=tel_s0,
        b2_logit_bias=-math.log(4.0),
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[b"R0"],
        tok_h=tok,
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=42,
        cand_tile_mask=cand_m,
    )
    assert seen_k == [96]
    assert w_s0.shape == (1, 32, 4, 37) and int(np.sum(wv_s0)) == 32
    np.testing.assert_array_equal(wt_s0, np.ones((1, 32), dtype=np.float64))
    assert tel_s0.infonce_roots == 1 and 0.0 < tel_s0.infonce_ess_sum <= 1.0
