from __future__ import annotations

try:
    from _blind_fork_eval_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        STRATUM_INSIDE_GATE,
        STRATUM_OUTSIDE_CALM,
        STRATUM_OUTSIDE_THREAT,
        Any,
        _pack_phys_seat,
        compare_shortlist_danger_sources,
        compute_compare_stratum_splits,
        compute_ht_stratum_weights,
        decode_b2_wait_probs_jax,
        extract_bank_ht_weights,
        is_nwm_b2_meta,
        make_quad_cluster_id,
        match_clustered_delta_stats,
        math,
        np,
        plan_stratified_reservoir_batch,
        proposal_coverage_metrics,
        resolve_b2_danger_logit_bias,
        resolve_b2_logit_bias,
        sample_hard_worlds,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._blind_fork_eval_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        STRATUM_INSIDE_GATE,
        STRATUM_OUTSIDE_CALM,
        STRATUM_OUTSIDE_THREAT,
        Any,
        _pack_phys_seat,
        compare_shortlist_danger_sources,
        compute_compare_stratum_splits,
        compute_ht_stratum_weights,
        decode_b2_wait_probs_jax,
        extract_bank_ht_weights,
        is_nwm_b2_meta,
        make_quad_cluster_id,
        match_clustered_delta_stats,
        math,
        np,
        plan_stratified_reservoir_batch,
        proposal_coverage_metrics,
        resolve_b2_danger_logit_bias,
        resolve_b2_logit_bias,
        sample_hard_worlds,
    )


def test_nwm_decode_danger_bias_and_w_true_valid_denominator() -> None:
    """Test 6: Theorems #2-#7 NWM decode + Theorems #16-#18 danger bias & w_true_valid filtering."""
    import jax.numpy as jnp

    # (a) b2_danger_pos_weight="1.0" with b2_pos_weight="4.0" yields exact b2_danger_bias == 0.0.
    meta_probe = {"b2_pos_weight": "4.0", "b2_danger_pos_weight": "1.0"}
    assert math.isclose(resolve_b2_logit_bias(hero_meta=meta_probe), -math.log(4.0), abs_tol=1e-12)
    assert resolve_b2_danger_logit_bias(hero_meta=meta_probe) == 0.0
    # Fallback to b2_bias when b2_danger_pos_weight is absent (legacy checkpoint).
    meta_legacy = {"b2_pos_weight": "4.0"}
    assert math.isclose(
        resolve_b2_danger_logit_bias(hero_meta=meta_legacy), -math.log(4.0), abs_tol=1e-12
    )
    # Explicit non-unit b2_danger_pos_weight overrides wait bias.
    meta_custom = {"b2_pos_weight": "4.0", "b2_danger_pos_weight": "2.5"}
    assert math.isclose(
        resolve_b2_danger_logit_bias(hero_meta=meta_custom), -math.log(2.5), abs_tol=1e-12
    )

    # (b) b2_mode="norm_wait_mass" sets b2_logit_bias=0.0 and decodes exp(z - logaddexp(0, lse)).
    meta_nwm = {
        "b2_mode": "norm_wait_mass",
        "b2_pos_weight": "4.0",
        "b2_danger_pos_weight": "1.0",
    }
    assert is_nwm_b2_meta(meta_nwm) is True
    assert is_nwm_b2_meta(meta_legacy) is False
    assert is_nwm_b2_meta(None) is False
    assert (
        resolve_b2_logit_bias(hero_meta=meta_nwm, infonce_meta={"b2_logit_bias": "-1.386"}) == 0.0
    )
    assert resolve_b2_danger_logit_bias(hero_meta=meta_nwm) == 0.0

    z = np.full((2, 3, 34), -4.0, dtype=np.float32)
    z[0, 0, :4] = 1.5
    z[1, 2, 10] = 0.25
    p_nwm = np.asarray(decode_b2_wait_probs_jax(jnp.asarray(z), is_nwm=True), dtype=np.float64)
    p_sig = np.asarray(decode_b2_wait_probs_jax(jnp.asarray(z), is_nwm=False), dtype=np.float64)
    z64 = z.astype(np.float64)
    mx = np.max(z64, axis=-1, keepdims=True)
    lse = mx + np.log(np.sum(np.exp(z64 - mx), axis=-1, keepdims=True))
    expected_nwm = np.exp(z64 - np.logaddexp(0.0, lse))
    expected_sig = 1.0 / (1.0 + np.exp(-z64))
    np.testing.assert_allclose(p_nwm, expected_nwm, atol=1.0e-6)
    np.testing.assert_allclose(p_sig, expected_sig, atol=1.0e-6)
    # 4 high-logit waits must sum to sigmoid(lse) < 1.0 under NWM, whereas sigmoid sums > 3.2!
    assert float(np.sum(p_nwm[0, 0])) < 1.0
    assert float(np.sum(p_sig[0, 0])) > 3.2

    # Verify sample_hard_worlds forwards b2_is_nwm=True (and forces b2_logit_bias=0.0) when enabled,
    # and omits b2_is_nwm when False for mock compatibility.
    seen_kw: list[dict[str, Any]] = []

    class _SpyMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, **kw: Any
        ) -> dict[str, Any]:
            del sp, args
            seen_kw.append(dict(kw))
            g, k = len(sb_list), int(kw["K"])
            return {
                "worlds_4x37": np.zeros((g, k, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, k), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, k), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _DummyCfg:
        oracle_belief = False
        k_worlds = 4
        k_prop = 4
        sqmc_stage0 = False
        constructive_tenpai = False
        safebayes_eta = 0.0

    class _DummyTel:
        riichi_invalid_worlds = 0

    tok_d = np.zeros((2, 39, 128), dtype=np.uint16)
    sample_hard_worlds(
        cfg=_DummyCfg(),
        mext=_SpyMext(),
        sp=None,
        telemetry=_DummyTel(),
        b2_logit_bias=-math.log(4.0),
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[b"a", b"b"],
        tok_h=tok_d,
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=11,
        b2_is_nwm=False,
    )
    assert "b2_is_nwm" not in seen_kw[0]
    assert math.isclose(seen_kw[0]["b2_logit_bias"], -math.log(4.0), abs_tol=1e-12)

    class _NwmActor:
        b2_is_nwm = True

        def __call__(self, *_a: Any) -> dict[str, Any]:
            return {}

    sample_hard_worlds(
        cfg=_DummyCfg(),
        mext=_SpyMext(),
        sp=None,
        telemetry=_DummyTel(),
        b2_logit_bias=-math.log(4.0),
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[b"a", b"b"],
        tok_h=tok_d,
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=12,
        root_actor_fn=_NwmActor(),
    )
    assert seen_kw[1].get("b2_is_nwm") is True
    assert seen_kw[1]["b2_logit_bias"] == 0.0

    # (c) w_true_valid == 0 rows must be excluded from ALL compare stratum denominators & means.
    # 6 rows: rows 0..3 valid (deltas [0.10, 0.20, 0.30, 0.40]), rows 4..5 invalid (forced 0.0).
    deltas = np.array([0.10, 0.20, 0.30, 0.40, 0.0, 0.0], dtype=np.float64)
    cids = np.array([1, 2, 3, 4, 5, 6], dtype=np.int64)
    margins = np.array([0.5, 1.0, 2.5, 3.0, 0.5, 2.5], dtype=np.float64)
    opp_rii = np.array(
        [[1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 0], [1, 0, 0], [0, 0, 1]],
        dtype=np.uint8,
    )
    is_thr = np.array([1, 1, 0, 0, 1, 1], dtype=np.uint8)
    w_tv = np.array([1, 1, 1, 1, 0, 0], dtype=np.uint8)
    dis_m = np.array([True, True, True, True, False, False], dtype=bool)
    splits = compute_compare_stratum_splits(
        deltas, cids, margins, opp_rii, is_thr, w_tv, dis_m, margin_thr=2.0
    )
    assert splits["all"]["n_total"] == 4.0
    assert math.isclose(splits["all"]["delta"], 0.25, abs_tol=1.0e-12)
    assert splits["inside_gate"]["n_total"] == 2.0
    assert math.isclose(splits["inside_gate"]["delta"], 0.15, abs_tol=1.0e-12)
    assert splits["outside_gate"]["n_total"] == 2.0
    assert math.isclose(splits["outside_gate"]["delta"], 0.35, abs_tol=1.0e-12)
    assert splits["opp_riichi"]["n_total"] == 2.0
    assert math.isclose(splits["opp_riichi"]["delta"], 0.20, abs_tol=1.0e-12)
    assert splits["threat"]["n_total"] == 2.0
    assert math.isclose(splits["threat"]["delta"], 0.15, abs_tol=1.0e-12)


def test_stratified_reservoir_batch_exact_cap_and_uniform_inclusion() -> None:
    """Fix 1: pending-batch quota tracking prevents overfill and gives exact Algorithm R probs."""
    quotas = (5, 3, 2)
    strata: list[list[int]] = [[], [], []]
    seen = [0, 0, 0]
    rng = np.random.default_rng(12345)

    # Single massive batch (30 inside, 20 threat, 10 calm) must NEVER overfill past (5, 3, 2).
    batch1 = (
        [(i, STRATUM_INSIDE_GATE) for i in range(30)]
        + [(100 + i, STRATUM_OUTSIDE_THREAT) for i in range(20)]
        + [(200 + i, STRATUM_OUTSIDE_CALM) for i in range(10)]
    )
    picks1 = plan_stratified_reservoir_batch(batch1, quotas, [len(s) for s in strata], seen, rng)
    for item_id, sid, slot in picks1:
        if slot < len(strata[sid]):
            strata[sid][slot] = item_id
        else:
            assert slot == len(strata[sid])
            strata[sid].append(item_id)
    assert [len(s) for s in strata] == [5, 3, 2]
    assert sum(len(s) for s in strata) == 10
    assert seen == [30, 20, 10]
    assert len(set(strata[0])) == 5 and len(set(strata[1])) == 3 and len(set(strata[2])) == 2

    # Crossing quota mid-batch (cur_len=3, quota=5, incoming=12) + zero-quota stratum seen tracking.
    strata2: list[list[int]] = [[0, 1, 2], [], []]
    seen2 = [3, 0, 0]
    batch2 = [(10 + i, STRATUM_INSIDE_GATE) for i in range(12)] + [
        (50 + i, STRATUM_OUTSIDE_CALM) for i in range(4)
    ]
    picks2 = plan_stratified_reservoir_batch(
        batch2, (5, 0, 0), [len(s) for s in strata2], seen2, rng
    )
    for item_id, sid, slot in picks2:
        if slot < len(strata2[sid]):
            strata2[sid][slot] = item_id
        else:
            assert slot == len(strata2[sid])
            strata2[sid].append(item_id)
    assert [len(s) for s in strata2] == [5, 0, 0]
    assert seen2 == [15, 0, 4]

    # Exact uniform inclusion probability min(1, q / N) = 6 / 24 = 0.25 across multi-batch stream.
    n_trials, n_items, q_lim = 4000, 24, 6
    hit_counts = np.zeros(n_items, dtype=np.int64)
    rng_mc = np.random.default_rng(20261226)
    batch_slices = ((0, 4), (4, 15), (15, 24))
    for _ in range(n_trials):
        res: list[int] = []
        s_cnt = [0, 0, 0]
        for lo, hi in batch_slices:
            b_items = [(idx, STRATUM_INSIDE_GATE) for idx in range(lo, hi)]
            for item_id, _, slot in plan_stratified_reservoir_batch(
                b_items, (q_lim, 0, 0), [len(res), 0, 0], s_cnt, rng_mc
            ):
                if slot < len(res):
                    res[slot] = item_id
                else:
                    res.append(item_id)
        assert len(res) == q_lim
        for item_id in res:
            hit_counts[item_id] += 1
    emp_probs = hit_counts / float(n_trials)
    assert float(np.max(np.abs(emp_probs - (q_lim / n_items)))) < 0.025


def test_horvitz_thompson_stratum_weighting_unbiased_and_clustered_se() -> None:
    """Fix 2: HT reweighting recovers exact deployment mean & linearized clustered SE."""
    # Natural population: seen=[200, 100, 700] (20% inside, 10% threat, 70% calm),
    # oversampled bank: kept=[12, 6, 2] (60% inside, 30% threat, 10% calm).
    seen = np.array([200, 100, 700], dtype=np.int64)
    kept = np.array([12, 6, 2], dtype=np.int64)
    sids = np.array(
        [STRATUM_INSIDE_GATE] * 12 + [STRATUM_OUTSIDE_THREAT] * 6 + [STRATUM_OUTSIDE_CALM] * 2,
        dtype=np.int64,
    )
    margins = np.array([0.5] * 12 + [2.5] * 6 + [3.0] * 2, dtype=np.float64)
    is_thr = np.array([0] * 12 + [1] * 6 + [0] * 2, dtype=np.uint8)
    opp_rii = np.zeros((20, 3), dtype=np.uint8)
    w_tv = np.ones(20, dtype=np.uint8)
    # 5 clusters with unequal stratum mix and exact per-stratum means: in=0.20, out_t=0.50, out_c=-0.10.
    deltas = np.array(
        [0.10, 0.30, 0.15, 0.25, 0.20, 0.20, 0.05, 0.35, 0.10, 0.30, 0.18, 0.22]
        + [0.40, 0.60, 0.45, 0.55, 0.35, 0.65]
        + [-0.20, 0.00],
        dtype=np.float64,
    )
    cids = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 1, 2, 1, 2, 3, 4, 5, 3, 4, 5], dtype=np.int64)
    dis_m = deltas != 0.0

    w_ht = compute_ht_stratum_weights(sids, seen, kept)
    np.testing.assert_allclose(w_ht[:12], 200.0 / 12.0)
    np.testing.assert_allclose(w_ht[12:18], 100.0 / 6.0)
    np.testing.assert_allclose(w_ht[18:], 700.0 / 2.0)

    bm = compute_compare_stratum_splits(
        deltas, cids, margins, opp_rii, is_thr, w_tv, dis_m, margin_thr=2.0
    )
    ht = compute_compare_stratum_splits(
        deltas, cids, margins, opp_rii, is_thr, w_tv, dis_m, margin_thr=2.0, weights=w_ht
    )

    # Unweighted bank_mixture is strongly biased (+0.26 all, +0.35 outside); HT is exact!
    exp_ht_all = (200.0 * 0.20 + 100.0 * 0.50 + 700.0 * (-0.10)) / 1000.0
    exp_ht_out = (100.0 * 0.50 + 700.0 * (-0.10)) / 800.0
    assert math.isclose(bm["all"]["delta"], 0.26, abs_tol=1.0e-12)
    assert math.isclose(ht["all"]["delta"], exp_ht_all, abs_tol=1.0e-12)
    assert math.isclose(bm["outside_gate"]["delta"], 0.35, abs_tol=1.0e-12)
    assert math.isclose(ht["outside_gate"]["delta"], exp_ht_out, abs_tol=1.0e-12)
    # Single-stratum inside_gate has constant weights so HT == unweighted.
    assert math.isclose(ht["inside_gate"]["delta"], bm["inside_gate"]["delta"], abs_tol=1.0e-12)
    assert math.isclose(ht["inside_gate"]["se"], bm["inside_gate"]["se"], abs_tol=1.0e-12)

    # Independent verification of Taylor-linearized weighted clustered SE.
    w_sum = float(np.sum(w_ht))
    resids = np.array(
        [float(np.sum(w_ht[cids == c] * (deltas[cids == c] - exp_ht_all))) for c in range(1, 6)],
        dtype=np.float64,
    )
    exp_se = math.sqrt((5.0 / 4.0) * float(np.sum(resids * resids))) / w_sum
    assert math.isclose(ht["all"]["se"], exp_se, abs_tol=1.0e-12)
    assert math.isclose(
        ht["all"]["paired_decision_utility_delta"], 120.0 * exp_ht_all, abs_tol=1.0e-10
    )
    assert math.isclose(ht["all"]["paired_decision_utility_se"], 120.0 * exp_se, abs_tol=1.0e-10)
    assert math.isclose(ht["all"]["pl120_delta"], 120.0 * exp_ht_all, abs_tol=1.0e-10)
    assert math.isclose(ht["all"]["pl120_se"], 120.0 * exp_se, abs_tol=1.0e-10)

    # extract_bank_ht_weights works from arrays, meta fallback, and returns (None, None) for legacy.
    bank_arr = {"stratum_id": sids, "stratum_seen_cnt": seen, "stratum_kept_cnt": kept}
    w_ex, sw_ex = extract_bank_ht_weights(bank_arr, {}, margin_thr=2.0)
    assert w_ex is not None and sw_ex is not None
    np.testing.assert_allclose(w_ex, w_ht)
    bank_meta_only = {"margin": margins, "is_threat": is_thr}
    meta_only = {"stratum_seen_cnt": seen.tolist(), "stratum_kept_cnt": kept.tolist()}
    w_ex2, _ = extract_bank_ht_weights(bank_meta_only, meta_only, margin_thr=2.0)
    assert w_ex2 is not None
    np.testing.assert_allclose(w_ex2, w_ht)
    assert extract_bank_ht_weights(bank_meta_only, {}, margin_thr=2.0) == (None, None)


def test_shared_deal_quad_cluster_id_and_se_capture() -> None:
    """Fix 3: `(opp_id, quad_id)` groups all 4 seat rotations and prevents SE underestimation."""
    # All 4 seat rotations of a quad produce one shared cluster ID; distinct opps never collide.
    q_m0_d0 = make_quad_cluster_id("mortal0308", lane_quad=7, lane_dir=0, indep_dir_seeds=True)
    q_m0_d1 = make_quad_cluster_id("mortal0308", lane_quad=7, lane_dir=1, indep_dir_seeds=True)
    q_e1_d0 = make_quad_cluster_id("epsilon760", lane_quad=7, lane_dir=0, indep_dir_seeds=True)
    q_h7_d0 = make_quad_cluster_id("hydra711", lane_quad=7, lane_dir=0, indep_dir_seeds=True)
    q_v71_d0 = make_quad_cluster_id("v71", lane_quad=7, lane_dir=0, indep_dir_seeds=True)
    assert q_m0_d0 != q_m0_d1
    assert q_m0_d0 != q_e1_d0
    assert q_h7_d0 == q_v71_d0
    assert q_h7_d0 != q_m0_d0
    # Coupled directions (indep_dir_seeds=False) share deals so dir=0 and dir=1 merge into one ID.
    assert make_quad_cluster_id(
        "mortal0308", lane_quad=7, lane_dir=0, indep_dir_seeds=False
    ) == make_quad_cluster_id("mortal0308", lane_quad=7, lane_dir=1, indep_dir_seeds=False)

    # Shared-deal correlation across 4 seat rotations: quad clustering yields exact ~2x larger SE
    # than the legacy per-rotation ID `(dir << 24) | (quad << 2) | seat`.
    n_quads = 16
    rng = np.random.default_rng(99)
    quad_effects = rng.normal(0.05, 0.25, size=n_quads)
    deltas = np.repeat(quad_effects, 4)
    quad_cids = np.array(
        [make_quad_cluster_id("mortal0308", q, 0) for q in range(n_quads) for _ in range(4)],
        dtype=np.int64,
    )
    rot_cids = np.array(
        [(q << 2) | s for q in range(n_quads) for s in range(4)],
        dtype=np.int64,
    )
    st_quad = match_clustered_delta_stats(deltas, quad_cids)
    st_rot = match_clustered_delta_stats(deltas, rot_cids)
    assert st_quad["n_clusters"] == float(n_quads)
    assert st_rot["n_clusters"] == float(4 * n_quads)
    assert math.isclose(
        st_quad["se"], float(np.std(quad_effects, ddof=1)) / math.sqrt(n_quads), abs_tol=1.0e-12
    )
    assert st_quad["se"] > 1.9 * st_rot["se"]


def test_valid_true_filtering_across_coverage_danger_and_high_value_ron() -> None:
    """Fix 5: `w_true_valid == 0` rows excluded from coverage, |W| hist, danger + mangan+ Ron."""
    # 2 valid roots + 2 invalid roots (w_true_valid=0 with zero phys_true & high fake proposals).
    pt_valid = np.zeros((2, 3, 4), dtype=np.uint32)
    pt_valid[0, 0] = _pack_phys_seat([4, 5], [4, 5], opp_riichi=True, dora_red=4)
    pt_valid[1, 1] = _pack_phys_seat([12], [12], opp_riichi=False, dora_red=3)
    pt_all = np.concatenate([pt_valid, np.zeros((2, 3, 4), dtype=np.uint32)], axis=0)

    pp_valid = np.zeros((2, 2, 3, 4), dtype=np.uint32)
    # Root 0: k=0 hits face 4 with dora_red=3 (mangan+ hit); k=1 hits face 5 with dora_red=1 (cheap!).
    pp_valid[0, 0, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=3)
    pp_valid[0, 1, 0] = _pack_phys_seat([5], [5], opp_riichi=True, dora_red=1)
    # Root 1: k=0 hits face 12 ONLY with dora_red=1 (misses high-value mangan+ danger!).
    pp_valid[1, 0, 1] = _pack_phys_seat([12], [12], opp_riichi=False, dora_red=1)
    pp_inv = np.zeros((2, 2, 3, 4), dtype=np.uint32)
    # Invalid rows carry 4-wait proposals that would corrupt prop_wait_hist and danger Brier!
    pp_inv[:, :, 0] = _pack_phys_seat([1, 2, 3, 4], [1, 2, 3, 4], opp_riichi=True, dora_red=4)
    pp_all = np.concatenate([pp_valid, pp_inv], axis=0)

    rii_valid = np.array([[True, False, False], [False, False, False]], dtype=bool)
    rii_all = np.concatenate([rii_valid, np.ones((2, 3), dtype=bool)], axis=0)
    wtv = np.array([1, 1, 0, 0], dtype=np.uint8)

    cov_clean = proposal_coverage_metrics(pp_valid, pt_valid, rii_valid)
    cov_filt = proposal_coverage_metrics(pp_all, pt_all, rii_all, valid_true=wtv)
    assert cov_filt == cov_clean
    assert cov_filt["n_valid_roots"] == 2.0
    # High-value (dora+red >= 3) legal-Ron coverage:
    #   root 0 opp 0: 1/2 waits covered at dora+red >= 3 (face 4 yes, face 5 only dora_red=1 -> 0.5)
    #   root 1 opp 1: 0/1 waits covered at dora+red >= 3 (face 12 only dora_red=1 -> 0.0)
    assert math.isclose(cov_filt["all_legal_ron_cov"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(cov_filt["high_value_n_legal_ron"], 2.0, abs_tol=1.0e-12)
    assert math.isclose(cov_filt["high_value_legal_ron_cov"], 0.25, abs_tol=1.0e-12)
    assert math.isclose(cov_filt["high_value_legal_ron_hit"], 0.50, abs_tol=1.0e-12)
    assert math.isclose(cov_filt["any_opp_legal_ron_cov"], 1.0, abs_tol=1.0e-12)
    # Without valid_true filtering, the 4-wait invalid proposals pollute prop_wait_hist_4p!
    cov_unfilt = proposal_coverage_metrics(pp_all, pt_all, rii_all)
    assert cov_clean["prop_wait_hist_4p"] == 0.0
    assert cov_unfilt["prop_wait_hist_4p"] > 0.5

    # Danger calibration filtering: invalid zero-truth rows must NOT be treated as safe (y=0).
    desc_valid = np.full((2, 32, 16), -1, dtype=np.int8)
    desc_valid[0, 0, DESC_COL_KIND], desc_valid[0, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 4
    desc_valid[1, 0, DESC_COL_KIND], desc_valid[1, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 12
    desc_inv = np.full((2, 32, 16), -1, dtype=np.int8)
    desc_inv[:, 0, DESC_COL_KIND], desc_inv[:, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 1
    desc_all = np.concatenate([desc_valid, desc_inv], axis=0)
    cands_valid = [np.array([0], dtype=np.int32), np.array([0], dtype=np.int32)]
    cands_all = cands_valid + [np.array([0], dtype=np.int32), np.array([0], dtype=np.int32)]
    w_valid = np.full((2, 2), 0.5, dtype=np.float64)
    w_all = np.full((4, 2), 0.5, dtype=np.float64)
    b2_valid = np.full((2, 3, 34), 0.1, dtype=np.float64)
    b2_valid[0, 0, 4], b2_valid[1, 1, 12] = 0.85, 0.80
    b2_inv = np.full((2, 3, 34), 0.95, dtype=np.float64)
    b2_all = np.concatenate([b2_valid, b2_inv], axis=0)

    d_clean = compare_shortlist_danger_sources(
        pp_valid, w_valid, pt_valid, desc_valid, cands_valid, b2_valid
    )
    d_filt = compare_shortlist_danger_sources(
        pp_all, w_all, pt_all, desc_all, cands_all, b2_all, valid_true=wtv
    )
    assert d_filt == d_clean
    assert d_filt["worlds_any"]["n_pairs"] == 2.0
    assert d_filt["worlds_any"]["mean_true"] == 1.0
    d_unfilt = compare_shortlist_danger_sources(pp_all, w_all, pt_all, desc_all, cands_all, b2_all)
    assert d_unfilt["worlds_any"]["n_pairs"] == 4.0
    assert d_unfilt["worlds_any"]["mean_true"] == 0.5

    # All-invalid edge case yields clean zeros with no NaNs.
    cov_zero = proposal_coverage_metrics(pp_valid, pt_valid, rii_valid, valid_true=np.zeros(2))
    assert all(v == 0.0 for v in cov_zero.values())
    d_zero = compare_shortlist_danger_sources(
        pp_valid, w_valid, pt_valid, desc_valid, cands_valid, b2_valid, valid_true=np.zeros(2)
    )
    assert d_zero["worlds_any"]["n_pairs"] == 0.0
