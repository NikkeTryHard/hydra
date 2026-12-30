from __future__ import annotations

try:
    from _joint_dfa_nb_common import (
        _REPO_ROOT,
        _fold_hands_37_to_34,
        _harvest_real_mahcu_roots,
        _import_mext,
        _mask_from_faces,
        np,
    )
except ModuleNotFoundError:
    from tests._joint_dfa_nb_common import (
        _REPO_ROOT,
        _fold_hands_37_to_34,
        _harvest_real_mahcu_roots,
        _import_mext,
        _mask_from_faces,
        np,
    )


def test_sample_defensive_mis_and_4cell_batch() -> None:
    """Verify Report #6 A2+A3+A4+A5 marked_wait_4cell_batch and sample_defensive_mis_worlds_batch."""
    mext = _import_mext()

    # 1. marked_wait_4cell_batch: simplex sum, (f, g) swap symmetry, f == g diagonal, 1T == 4T.
    rng = np.random.default_rng(20260725)
    g_4c = 12
    supply_4c = np.full((g_4c, 34), 3, dtype=np.uint8)
    for g in range(g_4c):
        supply_4c[g, rng.choice(34, size=7, replace=False)] = np.uint8(4)
        supply_4c[g, rng.choice(34, size=6, replace=False)] = np.uint8(2)

    rc_o_4c = np.array([13, 13, 13, 13, 10, 10, 7, 7, 4, 4, 13, 13], dtype=np.int32)
    theta_4c = np.ascontiguousarray(rng.uniform(-0.6, 0.6, size=(g_4c, 34)), dtype=np.float64)
    gb_4c = np.zeros((g_4c,), dtype=np.uint64)
    gb_4c[0] = _mask_from_faces(0, 8, 27)
    gb_4c[1] = _mask_from_faces(1, 10, 19, 31)
    gb_4c[4] = _mask_from_faces(2, 11, 20)
    gb_4c[6] = _mask_from_faces(6, 15, 24)
    gb_4c[10] = _mask_from_faces(3, 12, 21)  # face_f[10] == 3 is inside genbutsu

    face_f_4c = np.array([3, 4, 12, 27, 4, 13, 5, 22, 1, 28, 3, 0], dtype=np.int32)
    face_g_4c = np.array([5, 13, 27, 31, 6, 22, 14, 29, 2, 32, 14, 8], dtype=np.int32)

    res_4c_1t = mext.marked_wait_4cell_batch(
        supply_4c, rc_o_4c, theta_4c, gb_4c, face_f_4c, face_g_4c, num_threads=1
    )
    res_4c_4t = mext.marked_wait_4cell_batch(
        supply_4c, rc_o_4c, theta_4c, gb_4c, face_f_4c, face_g_4c, num_threads=4
    )
    for key in ("probs_4", "valid_u8"):
        assert np.array_equal(res_4c_1t[key], res_4c_4t[key]), f"4cell 1T vs 4T mismatch on '{key}'"

    probs_4 = np.asarray(res_4c_1t["probs_4"], dtype=np.float64)
    valid_4c = np.asarray(res_4c_1t["valid_u8"], dtype=np.uint8)
    assert probs_4.dtype == np.float64 and bool(probs_4.flags["C_CONTIGUOUS"])
    assert valid_4c.dtype == np.uint8 and bool(valid_4c.flags["C_CONTIGUOUS"])
    assert probs_4.shape == (g_4c, 4)
    assert valid_4c.shape == (g_4c,)
    assert bool(np.all(valid_4c == 1)), f"Expected all 4cell rows valid, got {valid_4c}"
    assert bool(np.all(np.isfinite(probs_4)))
    assert bool(np.all((probs_4 >= 0.0) & (probs_4 <= 1.0)))
    assert np.allclose(probs_4.sum(axis=1), 1.0, atol=1e-12, rtol=0.0)
    # Row 10 has face_f in genbutsu, so p_fp_gn == 0 and p_fp_gp == 0 identically.
    assert float(probs_4[10, 1]) == 0.0 and float(probs_4[10, 3]) == 0.0

    # Symmetric swap (f, g) -> (g, f) swaps col 1 (p_fp_gn) and col 2 (p_fn_gp) to < 1e-12.
    res_swap = mext.marked_wait_4cell_batch(
        supply_4c, rc_o_4c, theta_4c, gb_4c, face_g_4c, face_f_4c, num_threads=4
    )
    assert bool(np.all(res_swap["valid_u8"] == 1))
    probs_swap = np.asarray(res_swap["probs_4"], dtype=np.float64)
    swap_err = float(np.max(np.abs(probs_swap[:, [0, 2, 1, 3]] - probs_4)))
    assert swap_err < 1e-12, f"4cell swap symmetry error {swap_err:.3e} >= 1e-12"

    # Diagonal f == g zeros cols 1 and 2 identically.
    res_diag = mext.marked_wait_4cell_batch(
        supply_4c, rc_o_4c, theta_4c, gb_4c, face_f_4c, face_f_4c, num_threads=4
    )
    assert bool(np.all(res_diag["valid_u8"] == 1))
    probs_diag = np.asarray(res_diag["probs_4"], dtype=np.float64)
    assert bool(np.all(probs_diag[:, 1] == 0.0))
    assert bool(np.all(probs_diag[:, 2] == 0.0))
    assert np.allclose(probs_diag[:, 0] + probs_diag[:, 3], 1.0, atol=1e-12, rtol=0.0)

    # Edge cases: genbutsu_u64=None matches zeros, G=0 empty batch, invalid rc_o/face.
    zeros_gb_4c = np.zeros((g_4c,), dtype=np.uint64)
    res_none_gb = mext.marked_wait_4cell_batch(
        supply_4c, rc_o_4c, theta_4c, None, face_f_4c, face_g_4c, num_threads=2
    )
    res_zero_gb = mext.marked_wait_4cell_batch(
        supply_4c, rc_o_4c, theta_4c, zeros_gb_4c, face_f_4c, face_g_4c, num_threads=2
    )
    assert np.array_equal(res_none_gb["probs_4"], res_zero_gb["probs_4"])
    assert np.array_equal(res_none_gb["valid_u8"], res_zero_gb["valid_u8"])

    empty_4c = mext.marked_wait_4cell_batch(
        np.zeros((0, 34), dtype=np.uint8),
        np.zeros((0,), dtype=np.int32),
        np.zeros((0, 34), dtype=np.float64),
        np.zeros((0,), dtype=np.uint64),
        np.zeros((0,), dtype=np.int32),
        np.zeros((0,), dtype=np.int32),
        num_threads=1,
    )
    assert empty_4c["probs_4"].shape == (0, 4)
    assert empty_4c["valid_u8"].shape == (0,)

    bad_4c = mext.marked_wait_4cell_batch(
        supply_4c[:2],
        np.array([5, 13], dtype=np.int32),
        theta_4c[:2],
        zeros_gb_4c[:2],
        np.array([3, -1], dtype=np.int32),
        np.array([5, 6], dtype=np.int32),
        num_threads=1,
    )
    assert bool(np.all(bad_4c["valid_u8"] == 0))
    assert bool(np.all(bad_4c["probs_4"] == 0.0))

    # 2. sample_defensive_mis_worlds_batch on real MahCu roots.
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
    assert len(closed_red5) >= 2, "Failed to harvest closed-hand red-5 MahCu states"
    assert len(open_melds) >= 2, "Failed to harvest open-meld MahCu states"

    diverse = closed_red5[:2] + open_melds + riichi_roots[:2]
    sb_div = [item[0] for item in diverse]
    u37_div = np.stack([item[1] for item in diverse], axis=0)
    zsz_div = np.stack([item[2] for item in diverse], axis=0)
    rmask_div = np.array([item[3] for item in diverse], dtype=np.int32)
    g_div = len(diverse)

    b1_div = np.ascontiguousarray(rng.uniform(0.15, 0.35, size=(g_div, 4, 37)), dtype=np.float32)
    b1_div /= np.sum(b1_div, axis=1, keepdims=True)
    b2_div = np.zeros((g_div, 3, 34), dtype=np.float32)
    b2_div[:, 0, :] = np.float32(0.35 / 34.0)
    b2_div[:, 1, :] = np.float32(0.15 / 34.0)
    beta_bag = np.ascontiguousarray(rng.uniform(-0.08, 0.08, size=(34,)), dtype=np.float64)
    beta_tenpai = np.ascontiguousarray(rng.uniform(-0.08, 0.08, size=(34,)), dtype=np.float64)
    shortlist = np.ascontiguousarray(
        np.tile(np.array([2, 3, 5, 11, 12, -1], dtype=np.int32), (g_div, 1))
    )

    k_ord = 64
    k_ron = 32
    k_hv = 32
    k_tot = k_ord + k_ron + k_hv

    out_4t = mext.sample_defensive_mis_worlds_batch(
        bpool_4t,
        sb_div,
        b1_div,
        b2_div,
        shortlist,
        k_ordinary=k_ord,
        k_marked_ron=k_ron,
        k_marked_hv=k_hv,
        seed=88801,
        b2_logit_bias=0.0,
        b2_is_nwm=True,
        alpha_bag=0.9785,
        alpha_tenpai=0.4271,
        beta_bag_34=beta_bag,
        beta_tenpai_34=beta_tenpai,
        use_a2_mixture=True,
        scarcity_delta=0.25,
        non_riichi_genbutsu=True,
    )
    out_1t = mext.sample_defensive_mis_worlds_batch(
        bpool_1t,
        sb_div,
        b1_div,
        b2_div,
        shortlist,
        k_ordinary=k_ord,
        k_marked_ron=k_ron,
        k_marked_hv=k_hv,
        seed=88801,
        b2_logit_bias=0.0,
        b2_is_nwm=True,
        alpha_bag=0.9785,
        alpha_tenpai=0.4271,
        beta_bag_34=beta_bag,
        beta_tenpai_34=beta_tenpai,
        use_a2_mixture=True,
        scarcity_delta=0.25,
        non_riichi_genbutsu=True,
    )

    arr_keys = (
        "worlds_4x37",
        "world_valid",
        "log_w_mis_f64",
        "log_w_base_f64",
        "branch_id_u8",
        "in_e_u8",
        "in_v_u8",
        "p_e_f64",
        "p_v_f64",
        "target_seat_i32",
        "eff_g_mask_u64",
        "lam_f64",
    )
    scalar_keys = ("dead_end_count", "fallback_count", "raw_riichi_invalid")
    for key in arr_keys:
        assert np.array_equal(out_4t[key], out_1t[key]), f"MIS 1T vs 4T mismatch on '{key}'"
    for key in scalar_keys:
        assert out_4t[key] == out_1t[key], f"MIS 1T vs 4T scalar mismatch on '{key}'"
        assert isinstance(out_4t[key], int)

    worlds = np.asarray(out_4t["worlds_4x37"], dtype=np.uint8)
    valid = np.asarray(out_4t["world_valid"], dtype=np.uint8)
    log_w_mis = np.asarray(out_4t["log_w_mis_f64"], dtype=np.float64)
    log_w_base = np.asarray(out_4t["log_w_base_f64"], dtype=np.float64)
    branch_id = np.asarray(out_4t["branch_id_u8"], dtype=np.uint8)
    in_e = np.asarray(out_4t["in_e_u8"], dtype=np.uint8)
    in_v = np.asarray(out_4t["in_v_u8"], dtype=np.uint8)
    p_e = np.asarray(out_4t["p_e_f64"], dtype=np.float64)
    p_v = np.asarray(out_4t["p_v_f64"], dtype=np.float64)
    target_seat = np.asarray(out_4t["target_seat_i32"], dtype=np.int32)

    assert worlds.shape == (g_div, k_tot, 4, 37) and bool(worlds.flags["C_CONTIGUOUS"])
    assert valid.shape == (g_div, k_tot)
    assert log_w_mis.shape == (g_div, k_tot)
    assert log_w_base.shape == (g_div, k_tot)
    assert branch_id.shape == (g_div, k_tot)
    assert in_e.shape == (g_div, k_tot)
    assert in_v.shape == (g_div, k_tot)
    assert p_e.shape == (g_div,) and p_v.shape == (g_div,) and target_seat.shape == (g_div,)
    assert bool(np.all((target_seat >= 0) & (target_seat < 3)))
    assert bool(np.all((p_e >= 0.0) & (p_e <= 1.0)))
    assert bool(np.all((p_v >= 0.0) & (p_v <= p_e + 1e-12)))
    assert out_4t["raw_riichi_invalid"] == 0

    valid_mask = valid == 1
    invalid_mask = valid == 0
    assert int(np.sum(valid_mask)) >= (g_div * k_tot) // 2
    assert out_4t["dead_end_count"] == int(np.sum(invalid_mask))
    assert bool(np.all(np.isfinite(log_w_mis[valid_mask])))
    assert bool(np.all(np.isfinite(log_w_base[valid_mask])))
    if bool(np.any(invalid_mask)):
        assert bool(np.all(np.isneginf(log_w_mis[invalid_mask])))
        assert bool(np.all(np.isneginf(log_w_base[invalid_mask])))

    # Exact 37-tile conservation (including red-5s) and zone sizes on 100% of valid worlds.
    for g in range(g_div):
        vm_g = valid_mask[g]
        assert bool(np.any(vm_g)), f"Root {g} produced zero valid worlds"
        w_g = worlds[g, vm_g]
        col_sums = w_g.sum(axis=1, dtype=np.int32)
        row_sums = w_g.sum(axis=2, dtype=np.int32)
        assert np.array_equal(col_sums, np.broadcast_to(u37_div[g][None, :], col_sums.shape)), (
            f"Root {g}: 37-tile conservation violated (including red fives)"
        )
        assert np.array_equal(row_sums, np.broadcast_to(zsz_div[g][None, :], row_sums.shape)), (
            f"Root {g}: opponent rc_o / wall zone size conservation violated"
        )
        assert bool(np.all(in_e[g, vm_g] >= in_v[g, vm_g]))
        if int(rmask_div[g]) > 0:
            assert ((int(rmask_div[g]) >> int(target_seat[g])) & 1) != 0, (
                f"Root {g}: expected Riichi seat prioritized as target_seat, "
                f"got seat={target_seat[g]} rmask={rmask_div[g]}"
            )

    # Active HV roots (p_e > 0, p_v > 0) must cover all 3 branches {0, 1, 2}.
    active_hv = [g for g in range(g_div) if float(p_e[g]) > 1e-11 and float(p_v[g]) > 1e-11]
    assert active_hv, f"Expected >= 1 root with p_e > 0 and p_v > 0, got p_e={p_e}, p_v={p_v}"
    for g in active_hv:
        assert set(branch_id[g].tolist()) == {0, 1, 2}, (
            f"Root {g}: expected branch_id coverage {{0, 1, 2}}, got {set(branch_id[g].tolist())}"
        )
        b1_valid = (branch_id[g] == 1) & valid_mask[g]
        b2_valid = (branch_id[g] == 2) & valid_mask[g]
        assert bool(np.any(b1_valid)) and bool(np.all(in_e[g, b1_valid] == 1))
        assert bool(np.any(b2_valid))
        assert bool(np.all(in_e[g, b2_valid] == 1)) and bool(np.all(in_v[g, b2_valid] == 1))

    # Enrichment vs ordinary-only baseline (same total K = 128).
    out_ord = mext.sample_defensive_mis_worlds_batch(
        bpool_4t,
        sb_div,
        b1_div,
        b2_div,
        shortlist,
        k_ordinary=k_tot,
        k_marked_ron=0,
        k_marked_hv=0,
        seed=88801,
        b2_logit_bias=0.0,
        b2_is_nwm=True,
        alpha_bag=0.9785,
        alpha_tenpai=0.4271,
        beta_bag_34=beta_bag,
        beta_tenpai_34=beta_tenpai,
        use_a2_mixture=True,
        scarcity_delta=0.25,
        non_riichi_genbutsu=True,
    )
    assert bool(np.all(out_ord["branch_id_u8"] == 0))
    mis_e_cnt = int(np.sum(in_e[active_hv]))
    ord_e_cnt = int(np.sum(out_ord["in_e_u8"][active_hv]))
    mis_v_cnt = int(np.sum(in_v[active_hv]))
    ord_v_cnt = int(np.sum(out_ord["in_v_u8"][active_hv]))
    assert mis_e_cnt > ord_e_cnt, (
        f"Expected MIS in_e enrichment ({mis_e_cnt}) > ordinary ({ord_e_cnt})"
    )
    assert mis_v_cnt > ord_v_cnt, (
        f"Expected MIS in_v enrichment ({mis_v_cnt}) > ordinary ({ord_v_cnt})"
    )
    assert mis_v_cnt >= 16 * len(active_hv), (
        f"Expected substantial MIS in_v worlds across {len(active_hv)} active roots, got {mis_v_cnt}"
    )

    # 0% furiten on non-furiten Riichi seats (with explicit extra genbutsu faces).
    if riichi_roots:
        sb_rii = [item[0] for item in riichi_roots[:2]]
        zsz_rii = np.stack([item[2] for item in riichi_roots[:2]], axis=0)
        rm_rii = np.array([item[3] for item in riichi_roots[:2]], dtype=np.int32)
        g_rii = len(sb_rii)
        gb_extra = np.zeros((g_rii, 3, 34), dtype=np.uint8)
        gb_extra_mask = np.zeros((g_rii, 3), dtype=np.uint64)
        for g in range(g_rii):
            for s in range(3):
                if ((int(rm_rii[g]) >> s) & 1) != 0:
                    for f in (0, 8, 27):
                        gb_extra[g, s, f] = np.uint8(1)
                    gb_extra_mask[g, s] = _mask_from_faces(0, 8, 27)
        sl_rii = np.ascontiguousarray(
            np.tile(np.array([2, 3, 5, 11, 12, 14], dtype=np.int32), (g_rii, 1))
        )
        out_rii = mext.sample_defensive_mis_worlds_batch(
            bpool_4t,
            sb_rii,
            None,
            None,
            sl_rii,
            k_ordinary=32,
            k_marked_ron=16,
            k_marked_hv=16,
            seed=88802,
            genbutsu_3x34=gb_extra,
            b2_is_nwm=True,
        )
        assert out_rii["raw_riichi_invalid"] == 0
        assert out_rii["fallback_count"] == 0
        rii_w = np.asarray(out_rii["worlds_4x37"], dtype=np.uint8)
        rii_v = np.asarray(out_rii["world_valid"], dtype=np.uint8) == 1
        for g in range(g_rii):
            for s in range(3):
                if ((int(rm_rii[g]) >> s) & 1) == 0:
                    continue
                h34 = _fold_hands_37_to_34(rii_w[g, rii_v[g], s, :])
                rc_arr = np.full((h34.shape[0],), int(zsz_rii[g, s]), dtype=np.int32)
                gb_arr = np.full((h34.shape[0],), gb_extra_mask[g, s], dtype=np.uint64)
                acc = np.asarray(
                    mext.fast_exact_non_furiten_tenpai_batch(h34, rc_arr, gb_arr), dtype=np.uint8
                )
                assert int(np.sum(acc == 0)) == 0, (
                    f"Detected {int(np.sum(acc == 0))}/{acc.size} furiten/non-tenpai Riichi worlds"
                )

        # Impossible all-1 genbutsu on Riichi seat relaxes genbutsu without dropping tenpai.
        gb_all = np.ones((g_rii, 3, 34), dtype=np.uint8)
        out_rii_fb = mext.sample_defensive_mis_worlds_batch(
            bpool_4t,
            sb_rii,
            None,
            None,
            sl_rii,
            k_ordinary=16,
            k_marked_ron=8,
            k_marked_hv=8,
            seed=88803,
            genbutsu_3x34=gb_all,
            b2_is_nwm=True,
        )
        assert out_rii_fb["fallback_count"] > 0
        assert out_rii_fb["raw_riichi_invalid"] == 0

    # A2 mixture calibration toggle: use_a2_mixture=True boosts non-Riichi tenpai vs False.
    sb_a2 = [item[0] for item in closed_red5[:2]]
    b2_a2 = np.zeros((2, 3, 34), dtype=np.float32)
    b2_a2[:, 0, :] = np.float32(0.55 / 34.0)
    out_a2_on = mext.sample_defensive_mis_worlds_batch(
        bpool_4t,
        sb_a2,
        None,
        b2_a2,
        None,
        k_ordinary=64,
        k_marked_ron=0,
        k_marked_hv=0,
        seed=88804,
        b2_is_nwm=True,
        use_a2_mixture=True,
    )
    out_a2_off = mext.sample_defensive_mis_worlds_batch(
        bpool_4t,
        sb_a2,
        None,
        b2_a2,
        None,
        k_ordinary=64,
        k_marked_ron=0,
        k_marked_hv=0,
        seed=88804,
        b2_is_nwm=True,
        use_a2_mixture=False,
    )
    assert bool(np.all(out_a2_on["branch_id_u8"] == 0))
    assert bool(np.all(out_a2_on["p_e_f64"] == 0.0))
    assert bool(np.all(out_a2_on["p_v_f64"] == 0.0))

    h34_on = _fold_hands_37_to_34(out_a2_on["worlds_4x37"][out_a2_on["world_valid"] == 1, 0, :])
    h34_off = _fold_hands_37_to_34(out_a2_off["worlds_4x37"][out_a2_off["world_valid"] == 1, 0, :])
    rate_on = float(
        np.mean(
            mext.fast_exact_non_furiten_tenpai_batch(
                h34_on, np.full((h34_on.shape[0],), 13, dtype=np.int32)
            )
        )
    )
    rate_off = float(
        np.mean(
            mext.fast_exact_non_furiten_tenpai_batch(
                h34_off, np.full((h34_off.shape[0],), 13, dtype=np.int32)
            )
        )
    )
    assert rate_on > rate_off + 0.25, (
        f"Expected A2 mixture tenpai rate ({rate_on:.3f}) >> pure bag ({rate_off:.3f})"
    )

    # Empty G=0 batch returns cleanly shaped zero-length arrays.
    empty_mis = mext.sample_defensive_mis_worlds_batch(
        bpool_4t, [], None, None, None, k_ordinary=8, k_marked_ron=4, k_marked_hv=4, seed=1
    )
    assert empty_mis["worlds_4x37"].shape == (0, 16, 4, 37)
    assert empty_mis["world_valid"].shape == (0, 16)
    assert empty_mis["log_w_mis_f64"].shape == (0, 16)
    assert empty_mis["p_e_f64"].shape == (0,)
    assert empty_mis["target_seat_i32"].shape == (0,)
    assert empty_mis["eff_g_mask_u64"].shape == (0,)
    assert empty_mis["eff_g_mask_u64"].dtype == np.uint64
    assert empty_mis["lam_f64"].shape == (0, 3)
    assert empty_mis["lam_f64"].dtype == np.float64
    assert empty_mis["dead_end_count"] == 0

    print(
        f"PASS[test_sample_defensive_mis_and_4cell_batch]: 4cell_swap_err={swap_err:.2e} | "
        f"MIS G={g_div} active_hv={len(active_hv)} | in_e={mis_e_cnt} vs ord={ord_e_cnt} | "
        f"in_v={mis_v_cnt} vs ord={ord_v_cnt} | A2 tenpai={rate_on:.3f} vs bag={rate_off:.3f} | "
        f"dead={out_4t['dead_end_count']}"
    )
