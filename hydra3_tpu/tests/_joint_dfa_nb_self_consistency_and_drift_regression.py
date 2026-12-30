from __future__ import annotations

try:
    from _joint_dfa_nb_common import (
        _REPO_ROOT,
        Any,
        _assert_conserved_4x37,
        _fold_hands_37_to_34,
        _harvest_real_mahcu_roots,
        _import_mext,
        np,
    )
except ModuleNotFoundError:
    from tests._joint_dfa_nb_common import (
        _REPO_ROOT,
        Any,
        _assert_conserved_4x37,
        _fold_hands_37_to_34,
        _harvest_real_mahcu_roots,
        _import_mext,
        np,
    )


def test_w_true_self_consistency_and_mis_contract() -> None:
    """Verify Theorem #111 eff_g_mask/lam contract and exact w_true self-consistency identity."""
    mext = _import_mext()
    tables_dir = str(_REPO_ROOT / "mahcu" / "assets")
    bpool = mext.BeliefSearchPool(
        tables_dir, batch_size=32, num_threads=4, wire_version=mext.WIRE_VERSION_V73
    )

    harvested = _harvest_real_mahcu_roots(mext, bpool)
    closed_red5 = harvested["closed_red5"]
    open_melds = harvested["open_melds"]
    riichi_roots = harvested["riichi"]
    assert len(closed_red5) >= 2 and len(open_melds) >= 2

    diverse = closed_red5[:2] + open_melds + riichi_roots[:2]
    sb_div = [item[0] for item in diverse]
    rmask_div = np.array([item[3] for item in diverse], dtype=np.int32)
    g_div = len(diverse)
    rows = np.arange(g_div, dtype=np.int32)

    rng = np.random.default_rng(20261227)
    b1_div = np.ascontiguousarray(rng.uniform(0.15, 0.35, size=(g_div, 4, 37)), dtype=np.float32)
    b1_div /= np.sum(b1_div, axis=1, keepdims=True)
    b2_div = np.zeros((g_div, 3, 34), dtype=np.float32)
    b2_div[:, 0, :] = np.float32(0.35 / 34.0)
    b2_div[:, 1, :] = np.float32(0.15 / 34.0)
    beta_bag = np.ascontiguousarray(rng.uniform(-0.08, 0.08, size=(34,)), dtype=np.float64)
    beta_tenpai = np.ascontiguousarray(rng.uniform(-0.08, 0.08, size=(34,)), dtype=np.float64)
    shortlist = np.ascontiguousarray(
        np.tile(np.array([2, 3, 5, 11, 12, 14], dtype=np.int32), (g_div, 1))
    )

    # 1. Defensive MIS eff_g_mask_u64 + lam_f64 contract (128/32/32 -> lam[:, 0] >= 2/3).
    mis_kw: dict[str, Any] = {
        "k_ordinary": 128,
        "k_marked_ron": 32,
        "k_marked_hv": 32,
        "seed": 99101,
        "b2_logit_bias": 0.0,
        "b2_is_nwm": True,
        "alpha_bag": 0.9785,
        "alpha_tenpai": 0.4271,
        "beta_bag_34": beta_bag,
        "beta_tenpai_34": beta_tenpai,
        "use_a2_mixture": True,
        "scarcity_delta": 0.25,
        "non_riichi_genbutsu": True,
    }
    base_mis = mext.sample_defensive_mis_worlds_batch(
        bpool, sb_div, b1_div, b2_div, shortlist, **mis_kw
    )
    assert "w_true_log_w_base_f64" not in base_mis
    assert "w_true_log_w_mis_f64" not in base_mis
    assert "w_true_valid_u8" not in base_mis

    eff_g = np.asarray(base_mis["eff_g_mask_u64"], dtype=np.uint64)
    lam = np.asarray(base_mis["lam_f64"], dtype=np.float64)
    assert eff_g.shape == (g_div,) and eff_g.dtype == np.uint64
    assert bool(eff_g.flags["C_CONTIGUOUS"])
    assert bool(np.all((eff_g >> np.uint64(34)) == 0))
    assert lam.shape == (g_div, 3) and lam.dtype == np.float64
    assert bool(lam.flags["C_CONTIGUOUS"])
    assert bool(np.all(np.isfinite(lam))) and bool(np.all(lam >= 0.0))
    assert np.allclose(lam.sum(axis=-1), 1.0, atol=1e-12, rtol=0.0)
    assert bool(np.all(lam[:, 0] >= (2.0 / 3.0) - 1e-12)), f"lam[:, 0] < 2/3: {lam[:, 0]}"

    # 2. Defensive MIS exact self-consistency identity across ordinary (0) and marked (1/2) slots.
    mis_worlds = np.asarray(base_mis["worlds_4x37"], dtype=np.uint8)
    mis_valid = np.asarray(base_mis["world_valid"], dtype=np.uint8) == 1
    mis_bid = np.asarray(base_mis["branch_id_u8"], dtype=np.uint8)
    mis_lwb = np.asarray(base_mis["log_w_base_f64"], dtype=np.float64)
    mis_lwm = np.asarray(base_mis["log_w_mis_f64"], dtype=np.float64)

    pick_ord = np.zeros((g_div,), dtype=np.int32)
    pick_marked = np.zeros((g_div,), dtype=np.int32)
    for g in range(g_div):
        b0 = np.flatnonzero(mis_valid[g] & (mis_bid[g] == 0))
        assert b0.size > 0, f"Root {g}: expected >= 1 valid ordinary world"
        pick_ord[g] = int(b0[0])
        b2 = np.flatnonzero(mis_valid[g] & (mis_bid[g] == 2))
        b1 = np.flatnonzero(mis_valid[g] & (mis_bid[g] == 1))
        if b2.size > 0:
            pick_marked[g] = int(b2[0])
        elif b1.size > 0:
            pick_marked[g] = int(b1[0])
        else:
            pick_marked[g] = int(b0[-1])

    max_mis_base_err = 0.0
    max_mis_wt_err = 0.0
    for pick_k in (pick_ord, pick_marked):
        w_pick = np.ascontiguousarray(mis_worlds[rows, pick_k], dtype=np.uint8)
        out_wt = mext.sample_defensive_mis_worlds_batch(
            bpool, sb_div, b1_div, b2_div, shortlist, w_true_u8=w_pick, **mis_kw
        )
        assert np.array_equal(out_wt["worlds_4x37"], base_mis["worlds_4x37"])
        assert np.array_equal(out_wt["eff_g_mask_u64"], base_mis["eff_g_mask_u64"])
        assert np.array_equal(out_wt["lam_f64"], base_mis["lam_f64"])
        wt_val = np.asarray(out_wt["w_true_valid_u8"], dtype=np.uint8)
        wt_lwb = np.asarray(out_wt["w_true_log_w_base_f64"], dtype=np.float64)
        wt_lwm = np.asarray(out_wt["w_true_log_w_mis_f64"], dtype=np.float64)
        assert wt_val.shape == (g_div,) and bool(np.all(wt_val == 1))
        assert wt_lwb.shape == (g_div,) and wt_lwm.shape == (g_div,)
        err_base = float(np.max(np.abs(wt_lwb - mis_lwb[rows, pick_k])))
        err_mis = float(np.max(np.abs(wt_lwm - mis_lwm[rows, pick_k])))
        assert err_base <= 1e-12, f"MIS w_true log_w_base mismatch: {err_base:.3e}"
        assert err_mis <= 1e-12, f"MIS w_true log_w_mis mismatch: {err_mis:.3e}"
        max_mis_base_err = max(max_mis_base_err, err_base)
        max_mis_wt_err = max(max_mis_wt_err, err_mis)

    # 4D [G, 1, 4, 37] and folded [G, 4, 34] inputs plus infeasible all-zero w_true handling.
    w_pick_4d = np.ascontiguousarray(mis_worlds[rows, pick_marked][:, None, :, :], dtype=np.uint8)
    out_4d = mext.sample_defensive_mis_worlds_batch(
        bpool, sb_div, b1_div, b2_div, shortlist, w_true_u8=w_pick_4d, **mis_kw
    )
    assert bool(np.all(out_4d["w_true_valid_u8"] == 1))
    assert (
        float(np.max(np.abs(out_4d["w_true_log_w_mis_f64"] - mis_lwm[rows, pick_marked]))) <= 1e-12
    )

    w_pick_34 = _fold_hands_37_to_34(mis_worlds[rows, pick_ord])
    raised_34_hv = False
    try:
        mext.sample_defensive_mis_worlds_batch(
            bpool, sb_div, b1_div, b2_div, shortlist, w_true_u8=w_pick_34, **mis_kw
        )
    except ValueError:
        raised_34_hv = True
    assert raised_34_hv, "34-wide w_true_u8 with k_marked_hv > 0 must raise ValueError"

    mis_kw_no_hv = dict(mis_kw)
    mis_kw_no_hv["k_marked_hv"] = 0
    out_34 = mext.sample_defensive_mis_worlds_batch(
        bpool, sb_div, b1_div, b2_div, shortlist, w_true_u8=w_pick_34, **mis_kw_no_hv
    )
    assert bool(np.all(out_34["w_true_valid_u8"] == 1))
    assert float(np.max(np.abs(out_34["w_true_log_w_base_f64"] - mis_lwb[rows, pick_ord]))) <= 1e-12

    w_zero = np.zeros((g_div, 4, 37), dtype=np.uint8)
    out_zero = mext.sample_defensive_mis_worlds_batch(
        bpool, sb_div, b1_div, b2_div, shortlist, w_true_u8=w_zero, **mis_kw
    )
    assert bool(np.all(out_zero["w_true_valid_u8"] == 0))
    assert bool(np.all(out_zero["w_true_log_w_base_f64"] == 0.0))
    assert bool(np.all(out_zero["w_true_log_w_mis_f64"] == 0.0))

    # Post-relaxation genbutsu parity on Riichi roots with impossible all-1 genbutsu.
    if riichi_roots:
        sb_rii = [item[0] for item in riichi_roots[:2]]
        g_rii = len(sb_rii)
        gb_all = np.ones((g_rii, 3, 34), dtype=np.uint8)
        sl_rii = np.ascontiguousarray(
            np.tile(np.array([2, 3, 5, 11, 12, 14], dtype=np.int32), (g_rii, 1))
        )
        out_rlx = mext.sample_defensive_mis_worlds_batch(
            bpool,
            sb_rii,
            None,
            None,
            sl_rii,
            k_ordinary=32,
            k_marked_ron=8,
            k_marked_hv=8,
            seed=99102,
            genbutsu_3x34=gb_all,
            b2_is_nwm=True,
        )
        assert bool(np.all(out_rlx["eff_g_mask_u64"] == 0))
        rlx_v = np.asarray(out_rlx["world_valid"], dtype=np.uint8) == 1
        pick_r = np.array([int(np.flatnonzero(rlx_v[g])[0]) for g in range(g_rii)], dtype=np.int32)
        w_rlx = np.ascontiguousarray(
            out_rlx["worlds_4x37"][np.arange(g_rii), pick_r], dtype=np.uint8
        )
        out_rlx_wt = mext.sample_defensive_mis_worlds_batch(
            bpool,
            sb_rii,
            None,
            None,
            sl_rii,
            k_ordinary=32,
            k_marked_ron=8,
            k_marked_hv=8,
            seed=99102,
            genbutsu_3x34=gb_all,
            b2_is_nwm=True,
            w_true_u8=w_rlx,
        )
        assert bool(np.all(out_rlx_wt["w_true_valid_u8"] == 1))
        assert (
            float(
                np.max(
                    np.abs(
                        out_rlx_wt["w_true_log_w_mis_f64"]
                        - out_rlx["log_w_mis_f64"][np.arange(g_rii), pick_r]
                    )
                )
            )
            <= 1e-12
        )

    # 3. Joint-DFA scarcity_seq exact self-consistency (single-mode + multi-mode).
    b2_zero = np.zeros((g_div, 3, 34), dtype=np.float32)
    b2_multi = np.zeros((g_div, 3, 34), dtype=np.float32)
    b2_multi[rmask_div == 0, 0, :] = np.float32(0.5 / 34.0)

    max_jdfa_err = 0.0
    for b2_case in (b2_zero, b2_multi):
        seq_kw: dict[str, Any] = {
            "K": 32,
            "seed": 99103,
            "b2_logit_bias": 0.0,
            "b2_is_nwm": True,
            "alpha_bag": 0.9785,
            "alpha_tenpai": 0.4271,
            "beta_bag_34": beta_bag,
            "beta_tenpai_34": beta_tenpai,
            "mode": "scarcity_seq",
            "delta": 0.25,
            "non_riichi_genbutsu": True,
        }
        base_seq = mext.sample_joint_dfa_worlds_batch(bpool, sb_div, b1_div, b2_case, **seq_kw)
        assert "w_true_log_w_base_f64" not in base_seq
        assert "w_true_valid_u8" not in base_seq
        seq_v = np.asarray(base_seq["world_valid"], dtype=np.uint8) == 1
        seq_lw = np.asarray(base_seq["log_weight_f64"], dtype=np.float64)
        pick_last = np.array(
            [int(np.flatnonzero(seq_v[g])[-1]) for g in range(g_div)], dtype=np.int32
        )
        w_seq = np.ascontiguousarray(base_seq["worlds_4x37"][rows, pick_last], dtype=np.uint8)
        out_seq_wt = mext.sample_joint_dfa_worlds_batch(
            bpool, sb_div, b1_div, b2_case, w_true_u8=w_seq, **seq_kw
        )
        assert np.array_equal(out_seq_wt["worlds_4x37"], base_seq["worlds_4x37"])
        assert np.array_equal(out_seq_wt["log_weight_f64"], base_seq["log_weight_f64"])
        assert bool(np.all(out_seq_wt["w_true_valid_u8"] == 1))
        err_seq = float(
            np.max(np.abs(out_seq_wt["w_true_log_w_base_f64"] - seq_lw[rows, pick_last]))
        )
        assert err_seq <= 1e-12, f"Joint-DFA scarcity_seq w_true mismatch: {err_seq:.3e}"
        max_jdfa_err = max(max_jdfa_err, err_seq)

    # Infeasible all-zero w_true and G=0 empty shape check for Joint-DFA + MIS.
    out_seq_zero = mext.sample_joint_dfa_worlds_batch(
        bpool,
        sb_div,
        b1_div,
        b2_zero,
        K=16,
        seed=99104,
        b2_is_nwm=True,
        mode="scarcity_seq",
        w_true_u8=w_zero,
    )
    assert bool(np.all(out_seq_zero["w_true_valid_u8"] == 0))
    assert bool(np.all(out_seq_zero["w_true_log_w_base_f64"] == 0.0))

    empty_w = np.zeros((0, 4, 37), dtype=np.uint8)
    empty_mis_wt = mext.sample_defensive_mis_worlds_batch(
        bpool, [], None, None, None, k_ordinary=8, k_marked_ron=4, k_marked_hv=4, w_true_u8=empty_w
    )
    assert empty_mis_wt["w_true_log_w_base_f64"].shape == (0,)
    assert empty_mis_wt["w_true_log_w_mis_f64"].shape == (0,)
    assert empty_mis_wt["w_true_valid_u8"].shape == (0,)

    empty_seq_wt = mext.sample_joint_dfa_worlds_batch(
        bpool, [], None, None, K=8, mode="scarcity_seq", w_true_u8=empty_w
    )
    assert empty_seq_wt["w_true_log_w_base_f64"].shape == (0,)
    assert empty_seq_wt["w_true_valid_u8"].shape == (0,)

    print(
        f"PASS[test_w_true_self_consistency_and_mis_contract]: G={g_div} | "
        f"max_mis_base_err={max_mis_base_err:.2e} | max_mis_wt_err={max_mis_wt_err:.2e} | "
        f"max_jdfa_err={max_jdfa_err:.2e}"
    )


def test_drift_w74_2_scarcity_seq_unified_a2_regression() -> None:
    """Verify DRIFT-W74-2 fix: unified A2 mixture in scarcity_seq keeps single plan and tenpai mass."""
    mext = _import_mext()
    tables_dir = str(_REPO_ROOT / "mahcu" / "assets")
    bpool_4t = mext.BeliefSearchPool(
        tables_dir, batch_size=32, num_threads=4, wire_version=mext.WIRE_VERSION_V73
    )
    bpool_1t = mext.BeliefSearchPool(
        tables_dir, batch_size=32, num_threads=1, wire_version=mext.WIRE_VERSION_V73
    )

    harvested = _harvest_real_mahcu_roots(mext, bpool_4t)
    closed_red5 = harvested["closed_red5"]
    open_melds = harvested["open_melds"]
    riichi_roots = harvested["riichi"]
    assert len(closed_red5) >= 2 and len(open_melds) >= 2

    diverse = closed_red5[:2] + open_melds + riichi_roots[:2]
    sb_div = [item[0] for item in diverse]
    u37_div = np.stack([item[1] for item in diverse], axis=0)
    zsz_div = np.stack([item[2] for item in diverse], axis=0)
    rmask_div = np.array([item[3] for item in diverse], dtype=np.int32)
    g_div = len(diverse)
    rows = np.arange(g_div, dtype=np.int32)

    rng = np.random.default_rng(20261228)
    b1_div = np.ascontiguousarray(rng.uniform(0.15, 0.35, size=(g_div, 4, 37)), dtype=np.float32)
    b1_div /= np.sum(b1_div, axis=1, keepdims=True)
    b2_multi = np.zeros((g_div, 3, 34), dtype=np.float32)
    b2_multi[:, 0, :] = np.float32(0.5 / 34.0)
    b2_multi[:, 1, :] = np.float32(0.5 / 34.0)
    beta_bag = np.ascontiguousarray(rng.uniform(-0.08, 0.08, size=(34,)), dtype=np.float64)
    beta_tenpai = np.ascontiguousarray(rng.uniform(-0.08, 0.08, size=(34,)), dtype=np.float64)

    k_seq = 64
    seq_kw: dict[str, Any] = {
        "K": k_seq,
        "seed": 99201,
        "b2_logit_bias": 0.0,
        "b2_is_nwm": True,
        "alpha_bag": 0.9785,
        "alpha_tenpai": 0.4271,
        "beta_bag_34": beta_bag,
        "beta_tenpai_34": beta_tenpai,
        "mode": "scarcity_seq",
        "delta": 0.25,
        "non_riichi_genbutsu": True,
    }
    base_4t = mext.sample_joint_dfa_worlds_batch(bpool_4t, sb_div, b1_div, b2_multi, **seq_kw)
    base_1t = mext.sample_joint_dfa_worlds_batch(bpool_1t, sb_div, b1_div, b2_multi, **seq_kw)
    for key in ("worlds_4x37", "world_valid", "log_weight_f64", "accept_rate_f64"):
        assert np.array_equal(base_4t[key], base_1t[key]), f"scarcity_seq 1T vs 4T mismatch: {key}"
    assert base_4t["active_modes_total"] == g_div, (
        f"Expected unified A2 scarcity_seq active_modes_total == G ({g_div}), "
        f"got {base_4t['active_modes_total']}"
    )
    _assert_conserved_4x37(base_4t, u37_div, zsz_div, expect_zero_lw=False)
    assert base_4t["raw_riichi_invalid"] == 0

    seq_v = np.asarray(base_4t["world_valid"], dtype=np.uint8) == 1
    seq_lw = np.asarray(base_4t["log_weight_f64"], dtype=np.float64)
    pick_first = np.array([int(np.flatnonzero(seq_v[g])[0]) for g in range(g_div)], dtype=np.int32)
    pick_last = np.array([int(np.flatnonzero(seq_v[g])[-1]) for g in range(g_div)], dtype=np.int32)

    errs: list[float] = []
    for label, pick_k in (("first", pick_first), ("last", pick_last)):
        w_pick = np.ascontiguousarray(base_4t["worlds_4x37"][rows, pick_k], dtype=np.uint8)
        out_wt = mext.sample_joint_dfa_worlds_batch(
            bpool_4t, sb_div, b1_div, b2_multi, w_true_u8=w_pick, **seq_kw
        )
        assert np.array_equal(out_wt["worlds_4x37"], base_4t["worlds_4x37"])
        assert np.array_equal(out_wt["log_weight_f64"], base_4t["log_weight_f64"])
        assert bool(np.all(out_wt["w_true_valid_u8"] == 1))
        err = float(np.max(np.abs(out_wt["w_true_log_w_base_f64"] - seq_lw[rows, pick_k])))
        assert err <= 1e-12, f"DRIFT-W74-2 scarcity_seq pick_{label} mismatch: {err:.3e}"
        errs.append(err)

    # Under unified A2 mixture with p_ten = [0.5, 0.5, 0.0], softmax posterior mass on tenpai
    # worlds must stay calibrated (never collapsed < 0.01 by cross-mode log_A0_c scale drift).
    post_ten_vals: list[float] = []
    for g in range(g_div):
        if int(rmask_div[g]) != 0:
            continue
        lw_g = seq_lw[g]
        w_norm = np.exp(lw_g - float(np.max(lw_g)))
        w_norm /= float(np.sum(w_norm))
        for seat in (0, 1):
            h34_s = _fold_hands_37_to_34(base_4t["worlds_4x37"][g, :, seat, :])
            rc_s = np.full((k_seq,), int(zsz_div[g, seat]), dtype=np.int32)
            is_ten = np.asarray(
                mext.fast_exact_non_furiten_tenpai_batch(h34_s, rc_s), dtype=np.float64
            )
            post_ten = float(np.sum(w_norm * is_ten))
            assert post_ten > 0.05, (
                f"Root {g} seat {seat}: softmax posterior tenpai mass collapsed to {post_ten:.4f}"
            )
            if int(zsz_div[g, seat]) == 13:
                assert post_ten < 0.95, (
                    f"Root {g} seat {seat}: softmax posterior tenpai mass saturated at "
                    f"{post_ten:.4f}"
                )
            post_ten_vals.append(post_ten)

    assert len(post_ten_vals) >= 4
    print(
        f"PASS[test_drift_w74_2_scarcity_seq_unified_a2_regression]: G={g_div} "
        f"active_modes={base_4t['active_modes_total']} | err_first={errs[0]:.2e} "
        f"err_last={errs[1]:.2e} | post_tenpai_range=[{min(post_ten_vals):.3f}, "
        f"{max(post_ten_vals):.3f}]"
    )
