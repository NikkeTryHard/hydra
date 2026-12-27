"""Pure-CPU unit tests for Report #6.1 (#7) §4 matched-bank decomposition and MIS capacity_stages."""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import hydra3_v8.blind_fork_eval as bfe  # noqa: E402
from hydra3_v8._runtime import (  # noqa: E402
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    DESC_COL_PRIMARY_RED,
    KIND_DISCARD,
)
from hydra3_v8.blind_fork_eval import (  # noqa: E402
    _decode_defensive_mis_true_events,
    _recover_dep_phys_scale_np,
    build_arg_parser,
    compute_matched_bank_calibration_decomp,
    evaluate_runtime_ess_tempered_oof,
    exact_snis_covariance_identity,
    fit_dep_phys_frozen_scale,
    fit_deployment_pool_residual,
    fit_infonce_safebayes_calibration,
    run_calibrate_sb,
    run_diagnose_gap,
    shortlist_proposal_capacity_stages,
)


def _pack_phys_seat(
    can_win_faces: list[int],
    legal_ron_faces: list[int],
    *,
    tenpai: bool | None = None,
    opp_riichi: bool = False,
    dora_red: int = 1,
    bp10: int = 0,
) -> np.ndarray:
    """Pack `compute_world_physics_one` 4x uint32 word including `w3` mean base-points (`bp10`)."""
    cw = 0
    for f in can_win_faces:
        cw |= 1 << f
    lr = 0
    for f in legal_ron_faces:
        lr |= 1 << f
    is_ten = (cw != 0) if tenpai is None else tenpai
    w0 = cw & 0xFFFFFFFF
    w1 = lr & 0xFFFFFFFF
    w2 = (
        ((cw >> 32) & 1)
        | (((cw >> 33) & 1) << 1)
        | (((lr >> 32) & 1) << 2)
        | (((lr >> 33) & 1) << 3)
        | ((1 << 4) if is_ten else 0)
        | ((1 << 6) if lr != 0 else 0)
        | ((1 << 7) if opp_riichi else 0)
        | ((min(max(dora_red, 0), 16) & 0xFF) << 24)
    )
    w3 = (min(max(bp10, 0), 0x3FF) & 0x3FF) << 14
    return np.array([w0, w1, w2, w3], dtype=np.uint32)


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


def test_diagnose_gap_wires_matched_bank_decomp_defensive_mis_and_dep_phys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test 4: end-to-end mocked `diagnose-gap` emits matched_bank_decomp with symmetric X* scoring."""
    n_roots = 8
    bank_p = tmp_path / "gap_mis_bank.npz"
    desc = np.full((n_roots, 32, 16), -1, dtype=np.int8)
    desc[:, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 4, 0]
    desc[:, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 5, 0]

    pt = np.zeros((n_roots, 3, 4), dtype=np.uint32)
    w_true = np.zeros((n_roots, 4, 37), dtype=np.uint8)
    # Roots 0..1: true HV Ron on face 4 (code 2); Roots 2..5: safe (code 0);
    # Root 6: w_true_valid == 0; Root 7: C++ w_true_valid_u8 == 0.
    w_true[0:2, 0, 0] = 2
    pt[0:2, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=4, bp10=200)
    wtv = np.array([1, 1, 1, 1, 1, 1, 0, 1], dtype=np.uint8)
    np.savez(
        bank_p,
        state_bytes=np.zeros((n_roots, 8), dtype=np.uint8),
        tok_pub=np.zeros((n_roots, 39, 128), dtype=np.uint16),
        events_u32=np.zeros((n_roots, 72), dtype=np.uint32),
        event_lens=np.zeros((n_roots,), dtype=np.int32),
        desc_bk=desc,
        legal_counts=np.full((n_roots,), 2, dtype=np.int32),
        cand_actions=np.tile(np.array([10, 20] + [0] * 30, dtype=np.int32), (n_roots, 1)),
        w_true=w_true,
        w_true_valid=wtv,
        phys_true=pt,
        quad_id=np.array([10, 10, 20, 20, 30, 30, 40, 40], dtype=np.int64),
        match_cluster_id=np.array([10, 10, 20, 20, 30, 30, 40, 40], dtype=np.int64),
        margin=np.array([0.3, 0.4, 0.5, 0.6, 3.0, 3.5, 0.2, 0.2], dtype=np.float32),
        is_threat=np.ones((n_roots,), dtype=np.uint8),
        opp_riichi=np.zeros((n_roots, 3), dtype=np.uint8),
        meta_json=np.asarray('{"margin_thr": 2.0}'),
    )

    class _MisGapMext:
        def __init__(self) -> None:
            self.mis_calls = 0

        def sample_defensive_mis_worlds_batch(
            self,
            _sp: Any,
            sb_list: list[bytes],
            *_a: Any,
            k_ordinary: int,
            k_marked_ron: int,
            k_marked_hv: int,
            w_true_u8: np.ndarray | None = None,
            **_kw: Any,
        ) -> dict[str, Any]:
            self.mis_calls += 1
            assert w_true_u8 is not None
            g = len(sb_list)
            k_tot = k_ordinary + k_marked_ron + k_marked_hv
            w = np.zeros((g, k_tot, 4, 37), dtype=np.uint8)
            w[:, k_ordinary : k_ordinary + k_marked_ron, 0, 0] = 1
            w[:, k_ordinary + k_marked_ron :, 0, 0] = 2
            bid_m = np.zeros((g, k_tot), dtype=np.uint8)
            bid_m[:, k_ordinary : k_ordinary + k_marked_ron] = 1
            bid_m[:, k_ordinary + k_marked_ron :] = 2
            lam = np.array([k_ordinary, k_marked_ron, k_marked_hv], dtype=np.float64) / float(k_tot)
            p_e, p_v = 0.05, 0.01
            r00 = lam[0]
            r10 = lam[0] + lam[1] / p_e
            r11 = r10 + lam[2] / p_v
            lw_base = np.zeros((g, k_tot), dtype=np.float64)
            lw_mis = np.where(
                bid_m == 2,
                -math.log(r11),
                np.where(bid_m == 1, -math.log(r10), -math.log(r00)),
            )
            wt_code = w_true_u8[:, 0, 0]
            wt_lwb = np.zeros((g,), dtype=np.float64)
            wt_lwm = np.where(
                wt_code == 2,
                -math.log(r11),
                np.where(wt_code == 1, -math.log(r10), -math.log(r00)),
            )
            wt_val = np.ones((g,), dtype=np.uint8)
            if g >= 8:
                wt_val[7] = 0  # Root 7 rejected by C++ eval_3seat_defensive_mis_world.
            return {
                "worlds_4x37": w,
                "world_valid": np.ones((g, k_tot), dtype=np.uint8),
                "log_w_mis_f64": lw_mis,
                "log_w_base_f64": lw_base,
                "branch_id_u8": bid_m,
                "in_e_u8": (bid_m >= 1).astype(np.uint8),
                "in_v_u8": (bid_m == 2).astype(np.uint8),
                "p_e_f64": np.full((g,), p_e, dtype=np.float64),
                "p_v_f64": np.full((g,), p_v, dtype=np.float64),
                "target_seat_i32": np.zeros((g,), dtype=np.int32),
                "eff_g_mask_u64": np.zeros((g,), dtype=np.uint64),
                "lam_f64": np.broadcast_to(lam[None, :], (g, 3)).copy(),
                "w_true_log_w_base_f64": wt_lwb,
                "w_true_log_w_mis_f64": wt_lwm,
                "w_true_valid_u8": wt_val,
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
                        out[r, j, 0] = _pack_phys_seat(
                            [4], [4], opp_riichi=True, dora_red=1, bp10=50
                        )
                    elif code == 2:
                        out[r, j, 0] = _pack_phys_seat(
                            [4], [4], opp_riichi=True, dora_red=4, bp10=200
                        )
            return out

        def inject_worlds_priv_extra_and_dealin_batch(
            self, _sp: Any, sb_list: list[bytes], worlds: np.ndarray, *_a: Any, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            return {
                "deal_in_prob": np.zeros((g, 34), dtype=np.float32),
                "expected_ron_pts": np.zeros((g, 34), dtype=np.float32),
                "ron_util_delta": np.zeros((g, 34), dtype=np.float32),
                "ron_util_delta_red5": np.zeros((g, 3), dtype=np.float32),
            }

    class _FakeMod:
        def __init__(self) -> None:
            self.wave_cap = 16
            self.sharding = None
            self.infonce_jit = object()
            self.infonce_params = object()
            self.infonce_use_physics = True
            self.hero_meta: dict[str, str] = {}
            self.infonce_meta = {
                "score_offset_mode": "log_w_mis_exact",
                "proposal_mode": "defensive_mis",
            }
            self.b2_is_nwm = False

    class _FakeSP:
        def load_vgrp(self, _p: str) -> None:
            return None

    fake_pkg = types.ModuleType("hydra3_tpu")
    fake_cfg = types.ModuleType("hydra3_tpu.config")
    fake_cfg.payoff_vector = lambda _m="arena": np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)  # type: ignore[attr-defined]
    fake_ext_pkg = types.ModuleType("hydra3_tpu.ext")
    fake_ext_mod = types.ModuleType("hydra3_tpu.ext.eval_ext_tpu")
    saved_json: dict[str, Any] = {}
    fake_ext_mod.atomic_write_json = lambda _p, d: saved_json.update(d)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hydra3_tpu", fake_pkg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.config", fake_cfg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext", fake_ext_pkg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext.eval_ext_tpu", fake_ext_mod)

    mext_mock = _MisGapMext()
    monkeypatch.setattr(bfe, "_tpu_ext", lambda: mext_mock)
    monkeypatch.setattr(bfe.rt, "resolve_vgrp_ckpt_path", lambda _p: Path("vgrp.bin"))
    monkeypatch.setattr(bfe.rt, "load_tpu_search_models", lambda **_kw: _FakeMod())
    monkeypatch.setattr(bfe.rt, "create_belief_search_pool", lambda *_a, **_kw: _FakeSP())
    logits_mock = np.tile(np.array([0.6, 0.5] + [-9.0] * 30, dtype=np.float32), (n_roots, 1))
    logits_mock[4:6, 0] = 5.0  # Roots 4..5 have margin 4.5 > margin_thr=2.0 (outside hard gate).
    logits_mock[4:6, 1] = 0.5
    monkeypatch.setattr(
        bfe,
        "_run_root_actor_batched",
        lambda *_a, **_kw: {
            "action_logits": logits_mock,
            "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            "b2_danger_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            "encoded": np.zeros((n_roots, 39, 8), dtype=np.float32),
        },
    )
    score_calls: list[int] = []

    def _fake_score_infonce(
        _jit: Any, _params: Any, _enc: Any, worlds: np.ndarray, *_a: Any, **_kw: Any
    ) -> np.ndarray:
        score_calls.append(int(worlds.shape[1]))
        # Candidate-level score depends ONLY on world code (100% symmetric between B and X*).
        return (worlds[:, :, 0, 0].astype(np.float32)) * np.float32(0.5)

    monkeypatch.setattr(bfe.rt, "score_worlds_infonce_batched", _fake_score_infonce)

    ap = build_arg_parser()
    a_gap = ap.parse_args(
        [
            "diagnose-gap",
            "--bank",
            str(bank_p),
            "--cand-ckpt",
            "c.st",
            "--proposal-mode",
            "defensive_mis",
            "--config",
            '{"k_prop": 12, "k_worlds": 4, "infonce_temp": 1.25, "dep_phys_gamma": [-0.2, 0.0, 0.0, 0.0, 0.0, -0.3]}',
            "--json-out",
            str(tmp_path / "gap.json"),
        ]
    )
    out = run_diagnose_gap(a_gap)
    # Sampled K_prop bank B ONCE (zero double-sampling, zero rollouts); scored X* (K=1) and B (K=12).
    assert mext_mock.mis_calls == 1
    assert 1 in score_calls and 12 in score_calls
    mb = out["matched_bank_decomp"]
    assert mb["mode"] == "defensive_mis"
    assert mb["clustered_by"] == "quad_id"
    assert mb["k_bank"] == 12
    assert mb["n_roots_total"] == 8
    # Roots 6 (w_true_valid=0) and 7 (C++ w_true_valid_u8=0) cleanly excluded!
    assert mb["n_roots_valid"] == 6
    assert mb["n_roots_dropped_invalid_true"] == 2
    assert set(mb["moments"].keys()) == {
        "legal_ron",
        "high_value_ron",
        "ron_pts",
        "any_opp_ron",
        "opp_tenpai",
    }
    for mk, mv in mb["moments"].items():
        assert mv["conservation_err"] < 1.0e-12, f"{mk} failed conservation"
        assert math.isfinite(mv["neg_cov_z_f"])
    for rk, rv in mb["conditional_ratios"].items():
        assert rv["conservation_err"] < 1.0e-12, f"{rk} failed ratio conservation"
    assert "matched_bank_decomp" in saved_json
    assert "matched_bank_decomp_hard_gate" in out
    assert out["matched_bank_decomp_hard_gate"]["n_roots_valid"] == 4

    # Helper checks: _recover_dep_phys_scale_np and _decode_defensive_mis_true_events ratio refinement.
    base_lw = np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    delta = np.array([[0.0, 1.0, -0.5, 0.25]], dtype=np.float64)
    c_rec = _recover_dep_phys_scale_np(
        base_lw, base_lw + 0.625 * delta, np.ones((1, 4), np.uint8), delta
    )
    assert math.isclose(float(c_rec[0]), 0.625, abs_tol=1.0e-12)

    # C++ ratio refinement detects in_v=True even when dora_red in phys_true lacked meld dora.
    pt_meld = np.zeros((1, 3, 4), dtype=np.uint32)
    pt_meld[0, 0] = _pack_phys_seat([4], [4], dora_red=2)  # < 3 in phys alone
    lam_1 = np.array([[0.7, 0.15, 0.15]], dtype=np.float64)
    r11_v = 0.7 + 0.15 / 0.1 + 0.15 / 0.02
    in_e_r, in_v_r = _decode_defensive_mis_true_events(
        pt_meld,
        np.zeros((1, 3, 34), dtype=np.uint8),
        np.array([[4]], dtype=np.int32),
        np.array([0], dtype=np.int32),
        wt_lw_base=np.array([0.0]),
        wt_lw_mis=np.array([-math.log(r11_v)]),
        wt_valid=np.array([1], dtype=np.uint8),
        lam_f64=lam_1,
        p_e_f64=np.array([0.1]),
        p_v_f64=np.array([0.02]),
    )
    assert bool(in_e_r[0]) is True and bool(in_v_r[0]) is True


def test_wave86c_base_offset_eliminates_mis_alpha_and_dep_phys_bias() -> None:
    """Wave-86C: fixed 1.0 `base_offset` restores unbiased alpha*=1.0, Bayes NLL, and zero gamma."""
    rng = np.random.default_rng(20268601)
    n_rows, k_tot = 800, 65
    quad_ids = np.repeat(np.arange(n_rows // 4, dtype=np.int64), 4)

    # Synthetic defensive_mis bank: cols 0..32 ordinary, 33..48 oversampled Ron (-3.5),
    # 49..64 oversampled HV Ron (-5.0), shifted by arbitrary per-root constants.
    in_e_raw = np.zeros((n_rows, k_tot), dtype=np.float64)
    in_v_raw = np.zeros((n_rows, k_tot), dtype=np.float64)
    in_e_raw[:, 33:] = 1.0
    in_v_raw[:, 49:] = 1.0
    per_root_c = rng.uniform(-80.0, 80.0, size=(n_rows, 1))
    log_w_mis_raw = per_root_c - 3.5 * in_e_raw - 1.5 * in_v_raw

    # Exact residual g_psi (alpha_true=1.0, beta_true=0.0, gamma_true=0.0) correlated with in_e/in_v.
    s_raw = rng.normal(0.0, 1.0, size=(n_rows, k_tot)) + 1.0 * in_e_raw + 0.5 * in_v_raw
    phi_raw = np.zeros((n_rows, k_tot, 6), dtype=np.float64)
    phi_raw[:, :, 0] = in_e_raw
    phi_raw[:, :, 1] = in_v_raw
    phi_raw[:, :, 2:] = rng.uniform(0.0, 1.0, size=(n_rows, k_tot, 4))

    # Draw true world H* from exact Bayes posterior p*(k) proportional to exp(log_w_mis + 1.0 * g_psi).
    z_true = log_w_mis_raw + 1.0 * s_raw
    z_true -= np.max(z_true, axis=1, keepdims=True)
    p_true = np.exp(z_true)
    p_true /= np.sum(p_true, axis=1, keepdims=True)
    pos = np.clip(np.sum(rng.random((n_rows, 1)) > np.cumsum(p_true, axis=1), axis=1), 0, k_tot - 1)
    rows = np.arange(n_rows)
    s_cat = s_raw.copy()
    o_cat = log_w_mis_raw.copy()
    phi_cat = phi_raw.copy()
    s_cat[rows, 0], s_cat[rows, pos] = s_raw[rows, pos], s_raw[rows, 0]
    o_cat[rows, 0], o_cat[rows, pos] = log_w_mis_raw[rows, pos], log_w_mis_raw[rows, 0]
    phi_cat[rows, 0], phi_cat[rows, pos] = phi_raw[rows, pos], phi_raw[rows, 0]

    # Per-root median-centered base_offset matching `run_calibrate_sb`.
    base_off = o_cat - np.median(o_cat, axis=1, keepdims=True)
    l_cat = np.zeros_like(s_cat, dtype=np.float64)
    vp_cat = np.ones((n_rows, k_tot - 1), dtype=np.uint8)
    pf4_cat = phi_cat[:, :, :4]

    z_opt = base_off + s_cat
    mx_opt = np.max(z_opt, axis=1, keepdims=True)
    true_nll = float(
        np.mean(mx_opt[:, 0] + np.log(np.sum(np.exp(z_opt - mx_opt), axis=1)) - z_opt[:, 0])
    )

    # WITHOUT base_offset: biased alpha* != 1.0, inflated NLL, and spurious all-negative dep_phys gamma!
    cal_no = fit_infonce_safebayes_calibration(s_cat, l_cat, group_ids=quad_ids)
    dep6_no = fit_dep_phys_frozen_scale(
        s_cat,
        l_cat,
        phi_cat,
        vp_cat,
        alpha_star=cal_no["alpha_star"],
        beta_star=cal_no["beta_star"],
        group_ids=quad_ids,
    )
    dep_cv_no = fit_deployment_pool_residual(
        s_cat, l_cat, pf4_cat, vp_cat, k_folds=5, ridge_l2=0.1, group_ids=quad_ids
    )
    rt_oof_no = evaluate_runtime_ess_tempered_oof(
        s_cat, l_cat, vp_cat, group_ids=quad_ids, k_folds=5, ess_floor=0.05, target_k_worlds=64
    )
    assert cal_no["alpha_star"] < 0.70
    assert cal_no["configs"]["optimal"]["nll"] > true_nll + 0.30
    assert dep6_no["accepted"] is True
    assert dep6_no["gamma"][0] < -0.8
    assert dep6_no["gamma"][1] < -0.2

    # WITH fixed 1.0 base_offset: recovers alpha* ~= 1.0, Bayes NLL, and zero spurious negative gamma!
    cal_yes = fit_infonce_safebayes_calibration(
        s_cat, l_cat, group_ids=quad_ids, base_offset=base_off
    )
    dep6_yes = fit_dep_phys_frozen_scale(
        s_cat,
        l_cat,
        phi_cat,
        vp_cat,
        alpha_star=cal_yes["alpha_star"],
        beta_star=cal_yes["beta_star"],
        group_ids=quad_ids,
        base_offset=base_off,
    )
    dep_cv_yes = fit_deployment_pool_residual(
        s_cat,
        l_cat,
        pf4_cat,
        vp_cat,
        k_folds=5,
        ridge_l2=0.1,
        group_ids=quad_ids,
        base_offset=base_off,
    )
    rt_oof_yes = evaluate_runtime_ess_tempered_oof(
        s_cat,
        l_cat,
        vp_cat,
        group_ids=quad_ids,
        k_folds=5,
        ess_floor=0.05,
        target_k_worlds=64,
        base_offset=base_off,
    )
    assert abs(cal_yes["alpha_star"] - 1.0) < 0.08
    assert abs(cal_yes["beta_star"]) < 1.0e-12
    assert cal_yes["grad_norm"] < 1.0e-8
    assert abs(cal_yes["configs"]["optimal"]["nll"] - true_nll) < 0.01
    assert cal_yes["configs"]["optimal"]["nll"] < cal_no["configs"]["optimal"]["nll"] - 0.30
    assert cal_yes["oof_cv"]["nll"] < cal_no["oof_cv"]["nll"] - 0.30
    assert max(abs(x) for x in dep6_yes["gamma"]) < 0.15
    assert dep_cv_yes["cv_arms"]["infonce_plus_sb"]["nll"] < (
        dep_cv_no["cv_arms"]["infonce_plus_sb"]["nll"] - 0.30
    )
    assert abs(dep_cv_yes["full_fit"]["dep_2d"]["alpha"] - 1.0) < 0.10
    assert max(abs(x) for x in dep_cv_yes["full_fit"]["dep_phys"]["gamma"]) < 0.20
    assert rt_oof_yes["oof_nll"] < rt_oof_no["oof_nll"] - 0.30
    assert abs(rt_oof_yes["oof_nll"] - true_nll) < 0.02

    # Exact per-root shift invariance across all 4 calibration functions.
    shift = np.linspace(-120.0, 240.0, n_rows, dtype=np.float64)[:, None]
    cal_sh = fit_infonce_safebayes_calibration(
        s_cat, l_cat, group_ids=quad_ids, base_offset=base_off + shift
    )
    dep6_sh = fit_dep_phys_frozen_scale(
        s_cat,
        l_cat,
        phi_cat,
        vp_cat,
        alpha_star=cal_sh["alpha_star"],
        beta_star=cal_sh["beta_star"],
        group_ids=quad_ids,
        base_offset=base_off + shift,
    )
    dep_cv_sh = fit_deployment_pool_residual(
        s_cat,
        l_cat,
        pf4_cat,
        vp_cat,
        k_folds=5,
        ridge_l2=0.1,
        group_ids=quad_ids,
        base_offset=base_off + shift,
    )
    rt_oof_sh = evaluate_runtime_ess_tempered_oof(
        s_cat,
        l_cat,
        vp_cat,
        group_ids=quad_ids,
        k_folds=5,
        ess_floor=0.05,
        target_k_worlds=64,
        base_offset=base_off + shift,
    )
    assert math.isclose(cal_sh["alpha_star"], cal_yes["alpha_star"], abs_tol=1.0e-10)
    assert math.isclose(
        cal_sh["configs"]["optimal"]["nll"], cal_yes["configs"]["optimal"]["nll"], abs_tol=1.0e-10
    )
    assert np.allclose(dep6_sh["gamma"], dep6_yes["gamma"], atol=1.0e-10)
    assert math.isclose(
        dep_cv_sh["cv_arms"]["dep_phys"]["nll"],
        dep_cv_yes["cv_arms"]["dep_phys"]["nll"],
        abs_tol=1.0e-10,
    )
    assert math.isclose(rt_oof_sh["oof_nll"], rt_oof_yes["oof_nll"], abs_tol=1.0e-10)

    # Validation checks: mismatched shape raises ValueError; non-finite col-0 row is dropped cleanly.
    bad_off = base_off[:, :-1]
    with pytest.raises(ValueError, match="base_offset shape"):
        fit_infonce_safebayes_calibration(s_cat, l_cat, base_offset=bad_off)
    with pytest.raises(ValueError, match="base_offset shape"):
        fit_deployment_pool_residual(s_cat, l_cat, pf4_cat, vp_cat, base_offset=bad_off)
    with pytest.raises(ValueError, match="base_offset shape"):
        fit_dep_phys_frozen_scale(
            s_cat, l_cat, phi_cat, vp_cat, alpha_star=1.0, beta_star=0.0, base_offset=bad_off
        )
    with pytest.raises(ValueError, match="base_offset shape"):
        evaluate_runtime_ess_tempered_oof(s_cat, l_cat, vp_cat, base_offset=bad_off)

    o_nan = base_off.copy()
    o_nan[0, 0] = np.nan
    cal_nan = fit_infonce_safebayes_calibration(s_cat, l_cat, base_offset=o_nan, k_folds=1)
    assert cal_nan["n_roots"] == n_rows - 1


def test_wave86c_run_calibrate_sb_wires_w_true_mis_and_scarcity_seq_offsets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Wave-86C: end-to-end `run_calibrate_sb` passes `w_true_u8`, drops invalid-true, logs mode."""
    rng = np.random.default_rng(20268602)
    n_b, k_prop = (
        200,
        33,
    )  # k_sample = 32 -> (21 ord, 5 ron, 6 hv) or split_defensive_mis_budget(32)
    bank_p = tmp_path / "cal_w86c_bank.npz"
    desc_b = np.full((n_b, 32, 16), -1, dtype=np.int8)
    desc_b[:, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    desc_b[:, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 5]

    # Sample synthetic exact Bayes world codes (0=ord, 1=ron, 2=hv) for each root using known scores.
    # For defensive_mis, offset is (0.0, -3.5, -5.0) + per-root constant +73.0.
    k_ord, k_ron, _k_hv = bfe.split_defensive_mis_budget(k_prop - 1)
    k_neg = k_prop - 1
    codes_neg = np.zeros((n_b, k_neg), dtype=np.uint8)
    codes_neg[:, k_ord : k_ord + k_ron] = 1
    codes_neg[:, k_ord + k_ron :] = 2
    g_neg = (
        rng.normal(0.0, 1.0, size=(n_b, k_neg)) + 1.0 * (codes_neg >= 1) + 0.5 * (codes_neg == 2)
    )
    g_true_cand = rng.normal(0.0, 1.0, size=(n_b, k_prop))
    codes_pool = np.concatenate([np.zeros((n_b, 1), dtype=np.uint8), codes_neg], axis=1)
    g_pool = np.concatenate([g_true_cand[:, :1], g_neg], axis=1)
    off_pool = np.where(codes_pool == 2, -5.0, np.where(codes_pool == 1, -3.5, 0.0))
    z_pool = off_pool + g_pool
    z_pool -= np.max(z_pool, axis=1, keepdims=True)
    p_pool = np.exp(z_pool)
    p_pool /= np.sum(p_pool, axis=1, keepdims=True)
    pick = np.clip(np.sum(rng.random((n_b, 1)) > np.cumsum(p_pool, axis=1), axis=1), 0, k_prop - 1)
    rows_b = np.arange(n_b)
    w_true_codes = codes_pool[rows_b, pick]
    g_true = g_pool[rows_b, pick]
    # Poison roots 0..1 (rejected via w_true_valid_u8 == 0 in all modes) with extreme score!
    g_true[:2] = -40.0

    # Encode each root's world identity in byte [0, 0] (class 0/1/2) and byte [0, 1] (slot id)
    # so score_worlds_infonce_batched returns exact g_true / g_neg with zero duplicate collisions.
    w_true_b = np.zeros((n_b, 4, 37), dtype=np.uint8)
    w_true_b[:, 0, 0] = w_true_codes
    w_true_b[:, 0, 1] = 250  # distinct from negative slot indices 0..31
    w_true_b[:, 0, 2] = np.arange(n_b, dtype=np.uint8)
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
        quad_id=np.repeat(np.arange(n_b // 4, dtype=np.int64), 4),
    )

    class _W86CMext:
        def __init__(self, *, non_zero_base: bool = False) -> None:
            self.non_zero_base = non_zero_base
            self.mis_saw_w_true = False
            self.seq_saw_w_true = False

        def sample_defensive_mis_worlds_batch(
            self,
            _sp: Any,
            sb_list: list[bytes],
            *_a: Any,
            k_ordinary: int,
            k_marked_ron: int,
            k_marked_hv: int,
            w_true_u8: np.ndarray | None = None,
            **_kw: Any,
        ) -> dict[str, Any]:
            assert w_true_u8 is not None
            self.mis_saw_w_true = True
            g = len(sb_list)
            r_ids = w_true_u8[:, 0, 2].astype(np.int64)
            k_tot = k_ordinary + k_marked_ron + k_marked_hv
            w = np.zeros((g, k_tot, 4, 37), dtype=np.uint8)
            w[:, :, 0, 0] = codes_neg[r_ids]
            w[:, :, 0, 1] = np.arange(k_tot, dtype=np.uint8)[None, :]
            w[:, :, 0, 2] = r_ids.astype(np.uint8)[:, None]
            bid_m = codes_neg[r_ids].copy()
            # Arbitrary per-root offset +73.0 and optional non-zero log_w_base to verify ratio_only.
            c_root = 73.0 + 0.2 * r_ids.astype(np.float64)
            lw_ratio_neg = np.where(bid_m == 2, -5.0, np.where(bid_m == 1, -3.5, 0.0))
            lw_base_neg = (
                (1.5 * g_neg[r_ids]) if self.non_zero_base else np.zeros((g, k_tot), np.float64)
            )
            lw_mis_neg = c_root[:, None] + lw_base_neg + lw_ratio_neg
            wt_code = w_true_u8[:, 0, 0]
            wt_ratio = np.where(wt_code == 2, -5.0, np.where(wt_code == 1, -3.5, 0.0))
            wt_lwb = (1.5 * g_true[r_ids]) if self.non_zero_base else np.zeros((g,), np.float64)
            wt_lwm = c_root + wt_lwb + wt_ratio
            wt_val = (r_ids >= 4).astype(np.uint8)
            wt_lwm = np.where(wt_val > 0, wt_lwm, -np.inf)
            return {
                "worlds_4x37": w,
                "world_valid": np.ones((g, k_tot), dtype=np.uint8),
                "log_w_mis_f64": lw_mis_neg,
                "log_w_base_f64": lw_base_neg,
                "branch_id_u8": bid_m,
                "in_e_u8": (bid_m >= 1).astype(np.uint8),
                "in_v_u8": (bid_m == 2).astype(np.uint8),
                "p_e_f64": np.full((g,), 0.05, dtype=np.float64),
                "p_v_f64": np.full((g,), 0.01, dtype=np.float64),
                "target_seat_i32": np.zeros((g,), dtype=np.int32),
                "w_true_log_w_mis_f64": wt_lwm,
                "w_true_log_w_base_f64": wt_lwb,
                "w_true_valid_u8": wt_val,
            }

        def sample_joint_dfa_worlds_batch(
            self,
            _sp: Any,
            sb_list: list[bytes],
            *_a: Any,
            K: int,
            w_true_u8: np.ndarray | None = None,
            **_kw: Any,
        ) -> dict[str, Any]:
            assert w_true_u8 is not None
            self.seq_saw_w_true = True
            g = len(sb_list)
            r_ids = w_true_u8[:, 0, 2].astype(np.int64)
            w = np.zeros((g, K, 4, 37), dtype=np.uint8)
            w[:, :, 0, 0] = codes_neg[r_ids]
            w[:, :, 0, 1] = np.arange(K, dtype=np.uint8)[None, :]
            w[:, :, 0, 2] = r_ids.astype(np.uint8)[:, None]
            c_root = -40.0 + 0.1 * r_ids.astype(np.float64)
            lw_neg = c_root[:, None] + np.where(
                codes_neg[r_ids] == 2, -5.0, np.where(codes_neg[r_ids] == 1, -3.5, 0.0)
            )
            wt_code = w_true_u8[:, 0, 0]
            wt_lwb = c_root + np.where(wt_code == 2, -5.0, np.where(wt_code == 1, -3.5, 0.0))
            wt_val = (r_ids >= 2).astype(np.uint8)
            wt_lwb = np.where(wt_val > 0, wt_lwb, -np.inf)
            return {
                "worlds_4x37": w,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_weight_f64": lw_neg,
                "accept_rate_f64": np.ones((g,), dtype=np.float64),
                "w_true_log_w_base_f64": wt_lwb,
                "w_true_valid_u8": wt_val,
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

    def _score_exact_g(
        _jit: Any, _params: Any, _enc: Any, worlds: np.ndarray, *_a: Any, **_kw: Any
    ) -> np.ndarray:
        r_ids = worlds[:, 0, 0, 2].astype(np.int64)
        out = np.empty((int(worlds.shape[0]), int(worlds.shape[1])), dtype=np.float32)
        out[:, 0] = g_true[r_ids].astype(np.float32)
        out[:, 1:] = g_neg[r_ids].astype(np.float32)
        return out

    monkeypatch.setattr(bfe.rt, "score_worlds_infonce_batched", _score_exact_g)
    ap = build_arg_parser()

    # (A) defensive_mis + log_w_mis_exact
    mext_a = _W86CMext(non_zero_base=False)
    monkeypatch.setattr(bfe, "_tpu_ext", lambda: mext_a)
    mod_a = types.SimpleNamespace(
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
    monkeypatch.setattr(bfe, "_load_models_and_pool", lambda *_a, **_kw: (mod_a, object()))
    cal_a = run_calibrate_sb(
        ap.parse_args(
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
    )
    assert mext_a.mis_saw_w_true is True
    assert cal_a["base_offset_mode"] == "log_w_mis_exact"
    assert cal_a["n_true_invalid_dropped"] == 4
    assert cal_a["n_roots"] == n_b - 4
    assert abs(cal_a["alpha_star"] - 1.0) < 0.15
    assert max(abs(x) for x in cal_a["dep_phys_6d_frozen_scale"]["gamma"]) < 0.25

    # (B) defensive_mis + legacy ratio_only (non-zero log_w_base cancels exactly via lw_mis - lw_base)
    mext_b = _W86CMext(non_zero_base=True)
    monkeypatch.setattr(bfe, "_tpu_ext", lambda: mext_b)
    mod_b = types.SimpleNamespace(
        hero_meta={},
        infonce_meta={"score_offset_mode": "ratio_only", "proposal_mode": "defensive_mis"},
        infonce_jit=object(),
        infonce_params=object(),
        infonce_use_physics=False,
        sharding=None,
        root_jit=None,
        sb_actor_jit=None,
        b2_is_nwm=False,
    )
    monkeypatch.setattr(bfe, "_load_models_and_pool", lambda *_a, **_kw: (mod_b, object()))
    cal_b = run_calibrate_sb(
        ap.parse_args(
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
    )
    assert mext_b.mis_saw_w_true is True
    assert cal_b["base_offset_mode"] == "ratio_only"
    assert cal_b["n_true_invalid_dropped"] == 4
    assert cal_b["n_roots"] == n_b - 4
    assert math.isclose(cal_b["alpha_star"], cal_a["alpha_star"], abs_tol=1.0e-10)

    # (C) joint_dfa_lpl + scarcity_seq (`log_w_base_exact`)
    mext_c = _W86CMext(non_zero_base=False)
    monkeypatch.setattr(bfe, "_tpu_ext", lambda: mext_c)
    mod_c = types.SimpleNamespace(
        hero_meta={},
        infonce_meta={
            "score_offset_mode": "log_w_base_exact",
            "proposal_mode": "joint_dfa_lpl",
            "joint_dfa_mode": "scarcity_seq",
        },
        infonce_jit=object(),
        infonce_params=object(),
        infonce_use_physics=False,
        sharding=None,
        root_jit=None,
        sb_actor_jit=None,
        b2_is_nwm=False,
    )
    monkeypatch.setattr(bfe, "_load_models_and_pool", lambda *_a, **_kw: (mod_c, object()))
    cal_c = run_calibrate_sb(
        ap.parse_args(
            [
                "calibrate-sb",
                "--bank",
                str(bank_p),
                "--cand-ckpt",
                "c.st",
                "--infonce-ckpt",
                "ic.st",
                "--proposal-mode",
                "joint_dfa_lpl",
                "--joint-dfa-mode",
                "scarcity_seq",
                "--k-prop",
                str(k_prop),
            ]
        )
    )
    assert mext_c.seq_saw_w_true is True
    assert cal_c["base_offset_mode"] == "log_w_base_exact"
    assert cal_c["n_true_invalid_dropped"] == 2
    assert cal_c["n_roots"] == n_b - 2
    assert abs(cal_c["alpha_star"] - 1.0) < 0.15
