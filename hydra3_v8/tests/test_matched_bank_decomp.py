"""Pure-CPU unit tests for Report #6.1 (#7) §4 matched-bank decomposition and MIS capacity_stages."""

from __future__ import annotations

try:
    from _matched_bank_decomp_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        Any,
        Path,
        _pack_phys_seat,
        bfe,
        build_arg_parser,
        compute_matched_bank_calibration_decomp,
        exact_snis_covariance_identity,
        math,
        np,
        pytest,
        run_calibrate_sb,
        shortlist_proposal_capacity_stages,
        sys,
        types,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._matched_bank_decomp_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        Any,
        Path,
        _pack_phys_seat,
        bfe,
        build_arg_parser,
        compute_matched_bank_calibration_decomp,
        exact_snis_covariance_identity,
        math,
        np,
        pytest,
        run_calibrate_sb,
        shortlist_proposal_capacity_stages,
        sys,
        types,
    )


def test_exact_enumerable_2state_and_3state_defensive_mis_identities() -> None:
    """Test 1: exact 2-state & 3-state defensive-MIS spaces verify §4.1-§4.2 identities to 1e-12."""
    # Case 1A: 2-state defensive MIS (`k0=2` ordinary, `k1=1` forced-E, N=3).
    # State 0 = non-Ron, State 1 = legal Ron (`E = {1}`).
    # True posterior p* = [0.8, 0.2], ordinary proposal r0 = [0.5, 0.5], forced r1 = [0.0, 1.0].
    p_star_2 = np.array([0.8, 0.2], dtype=np.float64)
    r_br_2 = np.array([[0.5, 0.5], [0.0, 1.0]], dtype=np.float64)
    k_cnt_2 = [2, 1]
    f_vals_2 = np.array([0.0, 1.0], dtype=np.float64)

    res2 = exact_snis_covariance_identity(p_star_2, r_br_2, k_cnt_2, f_vals_2)
    assert math.isclose(res2["prob_sum"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(res2["e_z_b"], 1.0, abs_tol=1.0e-12)
    # Finite-N SNIS bias MUST be strictly non-zero here (non-trivial protocol effect).
    assert abs(res2["total_err"]) > 1.0e-3
    assert abs(res2["protocol_err"]) > 1.0e-3
    # (a) Exact additive conservation.
    assert res2["conservation_err"] < 1.0e-12
    # (b) Exact vanishing conditional posterior calibration error E[f_hat(B^+) - f(X*)] == 0.
    assert abs(res2["calib_err"]) < 1.0e-12
    # (c) Exact finite-N SNIS covariance identity E[f_hat(B) - f(X*)] == -Cov_B(Z_B, f_hat(B)).
    assert res2["snis_identity_err"] < 1.0e-12
    assert math.isclose(res2["total_err"], res2["neg_cov_z_f"], abs_tol=1.0e-12)
    assert math.isclose(res2["protocol_err"], res2["neg_cov_z_f"], abs_tol=1.0e-12)

    # Case 1B: 3-state defensive MIS (`k0=2` ordinary, `k1=1` forced-E, `k2=1` forced-V, N=4).
    # State 0 = safe, State 1 = low-dora legal Ron (`E \ V`), State 2 = high-value Ron (`V`).
    p_star_3 = np.array([0.85, 0.12, 0.03], dtype=np.float64)
    r0_3 = np.array([0.70, 0.24, 0.06], dtype=np.float64)
    p_e_3 = float(r0_3[1] + r0_3[2])
    p_v_3 = float(r0_3[2])
    r_br_3 = np.array(
        [
            r0_3,
            [0.0, r0_3[1] / p_e_3, r0_3[2] / p_e_3],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    k_cnt_3 = [2, 1, 1]
    for f_vec in (
        np.array([0.0, 1.0, 1.0], dtype=np.float64),  # legal_ron
        np.array([0.0, 0.0, 1.0], dtype=np.float64),  # high_value_ron
        np.array([0.0, 2000.0, 12000.0], dtype=np.float64),  # ron_pts
    ):
        res3 = exact_snis_covariance_identity(p_star_3, r_br_3, k_cnt_3, f_vec)
        assert math.isclose(res3["prob_sum"], 1.0, abs_tol=1.0e-12)
        assert math.isclose(res3["e_z_b"], 1.0, abs_tol=1.0e-12)
        assert abs(res3["total_err"]) > 1.0e-4
        assert res3["conservation_err"] < 1.0e-12
        assert abs(res3["calib_err"]) < 1.0e-12
        assert res3["snis_identity_err"] < 1.0e-12
        assert res3["protocol_cov_star_err"] < 1.0e-12

    # Case 1C: Direct exact-enumeration proof on `compute_matched_bank_calibration_decomp` itself!
    # Using exact rational multiplicities for Case 1A (`80` equiprobable joint `(B, X*, j*)` rows):
    #   B = (x0, x1, x2) with x0, x1 in {0, 1} (prob 1/4 each), x2 = 1 (prob 1).
    #   X* = 0 (prob 4/5): Neal resp [2, 0] -> j* in {0, 1} (prob 1/2 each) -> weight 1/10 = 8/80?
    #   Check exact weights per `(x0, x1, x_true, j_star)`:
    #     - x_true=0 (4/5), j* in {0,1} (1/2 each), each (x0,x1) (1/4): prob = 1/10 -> mult 8 -> 4*2*8 = 64?
    #       Wait: 4 * (4/5) * (1/2) * (1/4) = 2/5 per j*, 4/5 total; per (x0,x1,0,j*): 4/5 * 1/4 * 1/2 = 1/10 -> 8/80!
    #     - x_true=1 (1/5): Neal resp [k0=2, k1/p_E = 1/0.5 = 2] -> P(b=0)=1/2 (j*=0: 1/4, j*=1: 1/4), P(b=1)=1/2 (j*=2: 1/2).
    #       - per (x0,x1,1,j*=0 or 1): 1/5 * 1/4 * 1/4 = 1/80 -> mult 1 (4*2*1 = 8 rows).
    #       - per (x0,x1,1,j*=2): 1/5 * 1/4 * 1/2 = 2/80 -> mult 2 (4*1*2 = 8 rows).
    #   Total rows = 4*2*8 + 4*2*1 + 4*1*2 = 64 + 8 + 8 = 80 exact equiprobable rows!
    q_mix_2 = np.array([1.0 / 3.0, 2.0 / 3.0], dtype=np.float64)
    log_w_star_2 = np.log(p_star_2 / q_mix_2)  # exact log(w*(x)) + arbitrary constant c = 1.7
    log_w_shifted = log_w_star_2 + 1.7

    phys_state = np.zeros((2, 3, 4), dtype=np.uint32)
    # State 0: noten, no Ron; State 1: opp 0 high-value legal Ron on face 4 (bp10=200 -> 8000 pts).
    phys_state[1, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=4, bp10=200)

    pb_rows, pt_rows, sb_rows, st_rows, j_rows = [], [], [], [], []
    for x0 in (0, 1):
        for x1 in (0, 1):
            bank_states = (x0, x1, 1)
            # x_true = 0: j* in {0, 1}, mult = 8 each.
            for js in (0, 1):
                for _ in range(8):
                    pb_rows.append(phys_state[list(bank_states)])
                    pt_rows.append(phys_state[0])
                    sb_rows.append(log_w_shifted[list(bank_states)])
                    st_rows.append(log_w_shifted[0])
                    j_rows.append(js)
            # x_true = 1: j* in {0, 1} mult = 1 each; j* = 2 mult = 2.
            for js, mult in ((0, 1), (1, 1), (2, 2)):
                for _ in range(mult):
                    pb_rows.append(phys_state[list(bank_states)])
                    pt_rows.append(phys_state[1])
                    sb_rows.append(log_w_shifted[list(bank_states)])
                    st_rows.append(log_w_shifted[1])
                    j_rows.append(js)
    assert len(pb_rows) == 80
    g_enum = 80
    desc = np.full((g_enum, 4, 16), -1, dtype=np.int8)
    desc[:, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    cands = [np.array([0], dtype=np.int32) for _ in range(g_enum)]
    bid = np.broadcast_to(np.array([[0, 0, 1]], dtype=np.uint8), (g_enum, 3)).copy()
    in_e_t = np.asarray([int(s == log_w_shifted[1]) for s in st_rows], dtype=bool)

    decomp_exact = compute_matched_bank_calibration_decomp(
        phys_bank_u32=np.asarray(pb_rows, dtype=np.uint32),
        phys_true_u32=np.asarray(pt_rows, dtype=np.uint32),
        scores_bank=np.asarray(sb_rows, dtype=np.float64),
        score_true=np.asarray(st_rows, dtype=np.float64),
        world_valid=np.ones((g_enum, 3), dtype=np.uint8),
        desc_bk=desc,
        cand_slots=cands,
        branch_id_u8=bid,
        p_e_f64=np.full((g_enum,), 0.5, dtype=np.float64),
        p_v_f64=np.zeros((g_enum,), dtype=np.float64),
        in_e_true=in_e_t,
        in_v_true=np.zeros((g_enum,), dtype=bool),
        slot_replace_idx=np.asarray(j_rows, dtype=np.int64),
    )
    assert decomp_exact["mode"] == "defensive_mis"
    assert decomp_exact["n_roots_valid"] == 80
    for m_key, scale in (
        ("legal_ron", 1.0),
        ("high_value_ron", 1.0),
        ("ron_pts", 8000.0),
        ("any_opp_ron", 1.0),
        ("opp_tenpai", 1.0 / 3.0),
    ):
        mm = decomp_exact["moments"][m_key]
        assert mm["conservation_err"] < 1.0e-12
        assert abs(mm["calib_err"]) < 1.0e-12
        assert math.isclose(mm["mean_B"], scale * res2["mean_B"], abs_tol=1.0e-12)
        assert math.isclose(mm["mean_B_plus"], scale * res2["mean_B_plus"], abs_tol=1.0e-12)
        assert math.isclose(mm["mean_true"], scale * res2["mean_true"], abs_tol=1.0e-12)
        assert math.isclose(mm["total_err"], scale * res2["total_err"], abs_tol=1.0e-12)
        assert math.isclose(mm["protocol_err"], scale * res2["protocol_err"], abs_tol=1.0e-12)
        assert math.isclose(mm["neg_cov_z_f"], scale * res2["neg_cov_z_f"], abs_tol=1.0e-12)
        assert math.isclose(mm["total_err"], mm["neg_cov_z_f"], abs_tol=1.0e-12)

    # Case 1D: Randomized Neal responsibility sampling path (no slot_replace_idx override) on 3-state MIS.
    rng = np.random.default_rng(20261227)
    g_mc = 12000
    s0 = rng.choice(3, size=(g_mc, 2), p=r_br_3[0])
    s1 = rng.choice(3, size=(g_mc, 1), p=r_br_3[1])
    s2 = rng.choice(3, size=(g_mc, 1), p=r_br_3[2])
    b_mc = np.concatenate([s0, s1, s2], axis=1)
    xt_mc = rng.choice(3, size=(g_mc,), p=p_star_3)
    q_mix_3 = np.asarray(res3["q_mix"], dtype=np.float64)
    lw3 = np.log(p_star_3 / q_mix_3)

    phys3 = np.zeros((3, 3, 4), dtype=np.uint32)
    phys3[1, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=1, bp10=50)  # 2000 pts
    phys3[2, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=4, bp10=300)  # 12000 pts
    desc_mc = np.full((g_mc, 2, 16), -1, dtype=np.int8)
    desc_mc[:, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    cands_mc = [np.array([0], dtype=np.int32) for _ in range(g_mc)]
    bid_mc = np.broadcast_to(np.array([[0, 0, 1, 2]], dtype=np.uint8), (g_mc, 4)).copy()

    dec_mc = compute_matched_bank_calibration_decomp(
        phys_bank_u32=phys3[b_mc],
        phys_true_u32=phys3[xt_mc],
        scores_bank=lw3[b_mc],
        score_true=lw3[xt_mc],
        world_valid=np.ones((g_mc, 4), dtype=np.uint8),
        desc_bk=desc_mc,
        cand_slots=cands_mc,
        branch_id_u8=bid_mc,
        p_e_f64=np.full((g_mc,), p_e_3, dtype=np.float64),
        p_v_f64=np.full((g_mc,), p_v_3, dtype=np.float64),
        in_e_true=(xt_mc >= 1),
        in_v_true=(xt_mc == 2),
        seed=8484,
    )
    hv_exact = exact_snis_covariance_identity(
        p_star_3, r_br_3, k_cnt_3, np.array([0.0, 0.0, 1.0], dtype=np.float64)
    )
    hv_mc = dec_mc["moments"]["high_value_ron"]
    assert hv_mc["conservation_err"] < 1.0e-12
    assert abs(hv_mc["calib_z"]) < 3.0
    assert abs(hv_mc["protocol_err"] - hv_exact["protocol_err"]) < 3.5 * hv_mc["protocol_se"] + 5e-4
    assert abs(hv_mc["neg_cov_z_f"] - hv_exact["neg_cov_z_f"]) < 0.005


def test_miscalibrated_posterior_nonzero_calib_err_and_exact_conservation() -> None:
    """Test 2: miscalibrated posterior yields nonzero calib_err while preserving exact conservation."""
    # Exact enumeration with biased model weights (underweights high-value Ron by 5x).
    p_star = np.array([0.85, 0.12, 0.03], dtype=np.float64)
    r0 = np.array([0.70, 0.24, 0.06], dtype=np.float64)
    p_e = float(r0[1] + r0[2])
    r_br = np.array(
        [r0, [0.0, r0[1] / p_e, r0[2] / p_e], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    k_cnt = [2, 1, 1]
    q_mix = (2.0 * r_br[0] + r_br[1] + r_br[2]) / 4.0
    w_star = p_star / q_mix
    w_miscal = w_star * np.array([1.0, 0.9, 0.15], dtype=np.float64)

    res_bad = exact_snis_covariance_identity(
        p_star, r_br, k_cnt, np.array([0.0, 0.0, 1.0], dtype=np.float64), w_model=w_miscal
    )
    # Exact additive conservation & exact protocol == -Cov_B(Z_B*, f_hat_psi) STILL hold!
    assert res_bad["conservation_err"] < 1.0e-12
    assert res_bad["protocol_cov_star_err"] < 1.0e-12
    # Miscalibrated posterior MUST trigger strongly negative calib_err (underestimates HV Ron).
    assert res_bad["calib_err"] < -0.01

    # End-to-end `compute_matched_bank_calibration_decomp` with miscalibrated log-scores,
    # clustered quad_ids, dead-end bank slots, and invalid-true rows.
    rng = np.random.default_rng(9991)
    g_cnt, n_bank = 600, 8
    phys3 = np.zeros((3, 3, 4), dtype=np.uint32)
    phys3[1, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=1, bp10=50)
    phys3[2, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=4, bp10=300)

    # I.i.d. proposal from r0, miscalibrated scores heavily suppress states 1 & 2.
    b_states = rng.choice(3, size=(g_cnt, n_bank), p=r0)
    xt_states = rng.choice(3, size=(g_cnt,), p=p_star)
    lw_bad = np.log(w_miscal)
    sb = lw_bad[b_states]
    st = lw_bad[xt_states]
    wv = np.ones((g_cnt, n_bank), dtype=np.uint8)
    wv[:, -1] = 0  # Include a dead-end slot in every bank.
    vt = np.ones((g_cnt,), dtype=np.uint8)
    vt[:10] = 0  # Exclude 10 invalid-true roots cleanly from BOTH B and B^+.
    quad_ids = np.repeat(np.arange(g_cnt // 4, dtype=np.int64), 4)

    desc = np.full((g_cnt, 3, 16), -1, dtype=np.int8)
    desc[:, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    desc[:, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 10]
    cands = [np.array([0, 1], dtype=np.int32) for _ in range(g_cnt)]

    dec = compute_matched_bank_calibration_decomp(
        phys_bank_u32=phys3[b_states],
        phys_true_u32=phys3[xt_states],
        scores_bank=sb,
        score_true=st,
        world_valid=wv,
        desc_bk=desc,
        cand_slots=cands,
        valid_true=vt,
        cluster_ids=quad_ids,
        seed=4242,
    )
    assert dec["mode"] == "iid"
    assert dec["n_roots_total"] == g_cnt
    assert dec["n_roots_valid"] == g_cnt - 10
    assert dec["n_roots_dropped_invalid_true"] == 10
    assert dec["n_pairs"] == 2 * (g_cnt - 10)
    assert dec["n_clusters"] == int(np.unique(quad_ids[10:]).size)

    for m_key in ("legal_ron", "high_value_ron", "ron_pts", "any_opp_ron", "opp_tenpai"):
        mm = dec["moments"][m_key]
        assert mm["conservation_err"] < 1.0e-12
        assert math.isfinite(mm["neg_cov_z_f"])
        assert mm["calib_se"] > 0.0
    # High-value Ron and Ron pts are strongly under-predicted even in B^+!
    assert dec["moments"]["high_value_ron"]["calib_err"] < -0.004
    assert dec["moments"]["high_value_ron"]["calib_z"] < -2.0
    assert dec["moments"]["ron_pts"]["calib_err"] < -40.0
    # Conditional ratio conservation is also exact to 1e-12.
    for r_key in ("high_value_share_given_ron", "cond_sev_pts_given_ron"):
        rb_blk = dec["conditional_ratios"][r_key]
        assert rb_blk["conservation_err"] < 1.0e-12
        assert rb_blk["calib_err"] < 0.0


def test_shortlist_capacity_stages_pre_weights_and_calibrate_sb_mis_fix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test 3: `pre_weights` weights `pre_resample.p_sel` while preserving `p_cov`, plus calibrate-sb MIS."""
    # Part 3A: Direct unit test on `shortlist_proposal_capacity_stages(..., pre_weights=...)`.
    # 191 proposal worlds per root (127 ordinary safe, 32 forced legal Ron, 32 forced HV Ron):
    # Raw unweighted proposal mass is 64/191 (~33.5%) legal_ron and 32/191 (~16.8%) hv_ron,
    # whereas MIS-corrected posterior weights put only 0.008 on legal_ron and 0.0008 on hv_ron.
    g_cnt, k_pre, k_post = 8, 191, 64
    pp_pre = np.zeros((g_cnt, k_pre, 3, 4), dtype=np.uint32)
    pt = np.zeros((g_cnt, 3, 4), dtype=np.uint32)
    pt[0, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=4)
    for g in range(g_cnt):
        for k in range(127, 159):
            pp_pre[g, k, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=1)
        for k in range(159, 191):
            pp_pre[g, k, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=4)
    pp_post = pp_pre[:, :k_post].copy()
    desc = np.full((g_cnt, 4, 16), -1, dtype=np.int8)
    desc[:, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    cands = [np.array([0], dtype=np.int32) for _ in range(g_cnt)]

    w_pre = np.zeros((g_cnt, k_pre), dtype=np.float64)
    w_pre[:, :127] = (1.0 - 0.008) / 127.0
    w_pre[:, 127:159] = 0.0072 / 32.0
    w_pre[:, 159:191] = 0.0008 / 32.0

    cap_unweighted = shortlist_proposal_capacity_stages(
        pp_pre, pp_post, pt, desc, cands, sh_prefixes=(32, 16)
    )
    cap_weighted = shortlist_proposal_capacity_stages(
        pp_pre, pp_post, pt, desc, cands, pre_weights=w_pre, sh_prefixes=(32, 16)
    )
    # Unweighted fallback stays backwards-compatible (~33.5% / ~16.8%).
    assert math.isclose(
        cap_unweighted["stages"]["pre_resample"]["legal_ron"]["p_sel"],
        64.0 / 191.0,
        abs_tol=1.0e-12,
    )
    assert math.isclose(
        cap_unweighted["stages"]["pre_resample"]["high_value_ron"]["p_sel"],
        32.0 / 191.0,
        abs_tol=1.0e-12,
    )
    # Weighted `pre_resample` reports exact posterior-weighted `p_sel` while `p_cov` & `p_hit` stay 1.0!
    lr_w = cap_weighted["stages"]["pre_resample"]["legal_ron"]
    hv_w = cap_weighted["stages"]["pre_resample"]["high_value_ron"]
    assert math.isclose(lr_w["p_sel"], 0.008, abs_tol=1.0e-12)
    assert math.isclose(hv_w["p_sel"], 0.0008, abs_tol=1.0e-12)
    assert math.isclose(lr_w["p_cov"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(hv_w["p_cov"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(lr_w["p_hit_given_event"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(hv_w["p_hit_given_event"], 1.0, abs_tol=1.0e-12)

    # Validation checks on bad `pre_weights`.
    with pytest.raises(ValueError, match="pre_weights requires phys_pre_u32"):
        shortlist_proposal_capacity_stages(None, pp_post, pt, desc, cands, pre_weights=w_pre)
    with pytest.raises(ValueError, match="pre_weights shape"):
        shortlist_proposal_capacity_stages(
            pp_pre, pp_post, pt, desc, cands, pre_weights=w_pre[:, :10]
        )
    w_neg = w_pre.copy()
    w_neg[0, 0] = -1.0e-6
    with pytest.raises(ValueError, match=r"pre_weights must be finite and >= 0\.0"):
        shortlist_proposal_capacity_stages(pp_pre, pp_post, pt, desc, cands, pre_weights=w_neg)

    # Part 3B: End-to-end mocked `run_calibrate_sb` under `defensive_mis` includes `log_w_mis_f64`
    # in BOTH `pre_resample` (via `pre_weights`) and `post_resample` (via `sc_opt`), fixing the
    # 10x/54x `p_sel` inflation observed in Stage 3A `s7_calibrate_dcl.json`.
    n_b, k_prop = 24, 97  # k_sample = 96 -> (64 ord, 16 ron, 16 hv)
    bank_p = tmp_path / "cal_mis_bank.npz"
    desc_b = np.full((n_b, 32, 16), -1, dtype=np.int8)
    desc_b[:, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    desc_b[:, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 5]
    w_true_b = np.zeros((n_b, 4, 37), dtype=np.uint8)
    w_true_b[0, 0, 0] = 2  # Only root 0 has true HV Ron (1/48 pairs = 0.0208)
    np.savez(
        bank_p,
        state_bytes=np.zeros((n_b, 8), dtype=np.uint8),
        tok_pub=np.zeros((n_b, 39, 128), dtype=np.uint16),
        events_u32=np.zeros((n_b, 72), dtype=np.uint32),
        event_lens=np.zeros((n_b,), dtype=np.int32),
        desc_bk=desc_b,
        legal_counts=np.full((n_b,), 2, dtype=np.int32),
        snaps_bytes=np.zeros((n_b, 3, 16), dtype=np.uint8),
        snap_mask=np.zeros((n_b,), dtype=np.uint8),
        w_true=w_true_b,
        w_true_valid=np.ones((n_b,), dtype=np.uint8),
        quad_id=np.repeat(np.arange(6, dtype=np.int64), 4),
    )

    class _MisCalMext:
        def sample_defensive_mis_worlds_batch(
            self,
            _sp: Any,
            sb_list: list[bytes],
            *_a: Any,
            k_ordinary: int,
            k_marked_ron: int,
            k_marked_hv: int,
            **_kw: Any,
        ) -> dict[str, Any]:
            g = len(sb_list)
            k_tot = k_ordinary + k_marked_ron + k_marked_hv
            w = np.zeros((g, k_tot, 4, 37), dtype=np.uint8)
            # Mark forced Ron worlds with code 1 and forced HV worlds with code 2.
            w[:, k_ordinary : k_ordinary + k_marked_ron, 0, 0] = 1
            w[:, k_ordinary + k_marked_ron :, 0, 0] = 2
            # True MIS log-weight strongly downweights forced Ron (-4.5) and forced HV (-6.5) worlds!
            lw_base = np.zeros((g, k_tot), dtype=np.float64)
            lw_mis = np.zeros((g, k_tot), dtype=np.float64)
            lw_mis[:, k_ordinary : k_ordinary + k_marked_ron] = -4.5
            lw_mis[:, k_ordinary + k_marked_ron :] = -6.5
            bid_m = np.zeros((g, k_tot), dtype=np.uint8)
            bid_m[:, k_ordinary : k_ordinary + k_marked_ron] = 1
            bid_m[:, k_ordinary + k_marked_ron :] = 2
            in_e = (bid_m >= 1).astype(np.uint8)
            in_v = (bid_m == 2).astype(np.uint8)
            return {
                "worlds_4x37": w,
                "world_valid": np.ones((g, k_tot), dtype=np.uint8),
                "log_w_mis_f64": lw_mis,
                "log_w_base_f64": lw_base,
                "branch_id_u8": bid_m,
                "in_e_u8": in_e,
                "in_v_u8": in_v,
                "p_e_f64": np.full((g,), 0.01, dtype=np.float64),
                "p_v_f64": np.full((g,), 0.001, dtype=np.float64),
                "target_seat_i32": np.zeros((g,), dtype=np.int32),
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_list: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            g, k = len(sb_list), int(worlds.shape[1])
            out = np.zeros((g, k, 3, 4), dtype=np.uint32)
            for r in range(g):
                for j in range(k):
                    code = int(worlds[r, j, 0, 0])
                    if code == 1:
                        out[r, j, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=1)
                    elif code == 2:
                        out[r, j, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=4)
            return out

    fake_ext_pkg = types.ModuleType("hydra3_tpu.ext")
    fake_ext_mod = types.ModuleType("hydra3_tpu.ext.eval_ext_tpu")
    fake_ext_mod.atomic_write_json = lambda _p, _d: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hydra3_tpu", types.ModuleType("hydra3_tpu"))
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext", fake_ext_pkg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext.eval_ext_tpu", fake_ext_mod)
    monkeypatch.setattr(bfe, "_tpu_ext", lambda: _MisCalMext())
    mod_cal = types.SimpleNamespace(
        hero_meta={},
        infonce_meta={"score_offset_mode": "log_w_mis_exact", "proposal_mode": "defensive_mis"},
        infonce_jit=object(),
        infonce_params=object(),
        infonce_use_physics=False,
        sharding=None,
        root_jit=None,
        sb_actor_jit=None,
        b2_is_nwm=False,
    )
    monkeypatch.setattr(bfe, "_load_models_and_pool", lambda *_a, **_kw: (mod_cal, object()))
    monkeypatch.setattr(
        bfe,
        "_run_root_actor_batched",
        lambda *_a, **_kw: {
            "action_logits": np.tile(np.array([0.4, 0.3] + [-9.0] * 30, np.float32), (n_b, 1)),
            "b1_probs": np.full((n_b, 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((n_b, 3, 34), 0.1, dtype=np.float32),
            "encoded": np.zeros((n_b, 39, 8), dtype=np.float32),
        },
    )
    # Flat zero InfoNCE scores -> posterior weights MUST come strictly from log_w_mis_f64!
    monkeypatch.setattr(
        bfe.rt,
        "score_worlds_infonce_batched",
        lambda *_a, **kw: np.zeros((n_b, k_prop), dtype=np.float32),
    )

    ap = build_arg_parser()
    a_cal = ap.parse_args(
        [
            "calibrate-sb",
            "--bank",
            str(bank_p),
            "--cand-ckpt",
            "c.st",
            "--infonce-ckpt",
            "ic.st",
            "--proposal-mode",
            "defensive_mis",
            "--k-prop",
            str(k_prop),
        ]
    )
    cal_out = run_calibrate_sb(a_cal)
    st = cal_out["capacity_stages"]["stages"]
    # Expected MIS posterior mass on face 4 (1 of 2 shortlisted pairs):
    #   Z = 64 * 1 + 16 * exp(-4.5) + 16 * exp(-6.5)
    #   p_sel_lr = 0.5 * (16*exp(-4.5) + 16*exp(-6.5)) / Z ~= 0.00157 (NOT unweighted 0.5 * 32/96 = 0.167!)
    #   p_sel_hv = 0.5 * (16*exp(-6.5)) / Z ~= 0.000187 (NOT unweighted 0.5 * 16/96 = 0.0833!)
    z_ref = 64.0 + 16.0 * math.exp(-4.5) + 16.0 * math.exp(-6.5)
    exp_lr = 0.5 * (16.0 * math.exp(-4.5) + 16.0 * math.exp(-6.5)) / z_ref
    exp_hv = 0.5 * (16.0 * math.exp(-6.5)) / z_ref
    assert math.isclose(st["pre_resample"]["legal_ron"]["p_sel"], exp_lr, abs_tol=1.0e-12)
    assert math.isclose(st["pre_resample"]["high_value_ron"]["p_sel"], exp_hv, abs_tol=1.0e-12)
    # Coverage stays intact at 0.5 (face 4 covered on 100% of roots, face 5 safe on 100% of roots).
    assert math.isclose(st["pre_resample"]["legal_ron"]["p_cov"], 0.5, abs_tol=1.0e-12)
    assert math.isclose(st["pre_resample"]["high_value_ron"]["p_cov"], 0.5, abs_tol=1.0e-12)
    # Post-resample ALSO uses MIS-corrected `sc_opt` -> low posterior p_sel (< 0.02, NOT ~0.167!).
    assert st["post_resample"]["legal_ron"]["p_sel"] < 0.02
    assert st["post_resample"]["high_value_ron"]["p_sel"] < 0.01
