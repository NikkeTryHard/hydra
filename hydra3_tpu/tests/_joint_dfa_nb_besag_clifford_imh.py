from __future__ import annotations

try:
    from _joint_dfa_nb_common import (
        _REPO_ROOT,
        Any,
        _assert_conserved_4x37,
        _harvest_real_mahcu_roots,
        _import_mext,
        np,
    )
except ModuleNotFoundError:
    from tests._joint_dfa_nb_common import (
        _REPO_ROOT,
        Any,
        _assert_conserved_4x37,
        _harvest_real_mahcu_roots,
        _import_mext,
        np,
    )


def test_besag_clifford_imh_batch() -> None:
    """Verify Report #6 §9.3 / Lean #107-#108 zero-burn-in Besag-Clifford reversible-path IMH."""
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
    g_div = len(diverse)
    rows = np.arange(g_div, dtype=np.int32)

    rng = np.random.default_rng(20261229)
    b1_div = np.ascontiguousarray(rng.uniform(0.15, 0.35, size=(g_div, 4, 37)), dtype=np.float32)
    b1_div /= np.sum(b1_div, axis=1, keepdims=True)
    b2_div = np.zeros((g_div, 3, 34), dtype=np.float32)
    b2_div[:, 0, :] = np.float32(0.5 / 34.0)
    b2_div[:, 1, :] = np.float32(0.25 / 34.0)
    beta_bag = np.ascontiguousarray(rng.uniform(-0.08, 0.08, size=(34,)), dtype=np.float64)
    beta_tenpai = np.ascontiguousarray(rng.uniform(-0.08, 0.08, size=(34,)), dtype=np.float64)

    # 1. Missing w_true_u8 must raise ValueError/RuntimeError (including G=0).
    for sb_case in (sb_div, []):
        raised = False
        try:
            mext.sample_joint_dfa_worlds_batch(
                bpool_4t,
                sb_case,
                None,
                None,
                K=16,
                seed=99301,
                mode="besag_clifford_imh",
            )
        except (ValueError, RuntimeError):
            raised = True
        assert raised, f"mode='besag_clifford_imh' without w_true_u8 must raise (G={len(sb_case)})"

    # 2. Real non-Riichi MahCu roots with genuine extract_true_worlds_batch H* (4D [G, 1, 4, 37]).
    nr_items = [item for item in (closed_red5[:2] + open_melds) if item[3] == 0]
    assert len(nr_items) >= 2
    sb_nr = [item[0] for item in nr_items]
    u37_nr = np.stack([item[1] for item in nr_items], axis=0)
    zsz_nr = np.stack([item[2] for item in nr_items], axis=0)
    g_nr = len(nr_items)
    tw_nr = mext.extract_true_worlds_batch(sb_nr)
    w_true_nr = np.ascontiguousarray(tw_nr["worlds_4x37"], dtype=np.uint8)
    assert w_true_nr.shape == (g_nr, 1, 4, 37)

    b2_nr = np.zeros((g_nr, 3, 34), dtype=np.float32)
    b2_nr[:, 0, :] = np.float32(0.5 / 34.0)
    b2_nr[:, 1, :] = np.float32(0.5 / 34.0)
    out_bc_nr = mext.sample_joint_dfa_worlds_batch(
        bpool_4t,
        sb_nr,
        None,
        b2_nr,
        K=32,
        seed=99302,
        b2_is_nwm=True,
        alpha_bag=0.9785,
        alpha_tenpai=0.4271,
        beta_bag_34=beta_bag,
        beta_tenpai_34=beta_tenpai,
        mode="besag_clifford_imh",
        delta=0.25,
        non_riichi_genbutsu=True,
        w_true_u8=w_true_nr,
    )
    _assert_conserved_4x37(out_bc_nr, u37_nr, zsz_nr, expect_zero_lw=True)
    assert out_bc_nr["active_modes_total"] == g_nr
    assert bool(np.all(out_bc_nr["w_true_valid_u8"] == 1))
    assert bool(np.all(np.isfinite(out_bc_nr["w_true_log_w_base_f64"])))

    # Same unified A2 plan: w_true_log_w_base_f64 matches scarcity_seq to <= 1e-12.
    out_seq_nr = mext.sample_joint_dfa_worlds_batch(
        bpool_4t,
        sb_nr,
        None,
        b2_nr,
        K=8,
        seed=99302,
        b2_is_nwm=True,
        alpha_bag=0.9785,
        alpha_tenpai=0.4271,
        beta_bag_34=beta_bag,
        beta_tenpai_34=beta_tenpai,
        mode="scarcity_seq",
        delta=0.25,
        non_riichi_genbutsu=True,
        w_true_u8=w_true_nr,
    )
    assert bool(np.all(out_seq_nr["w_true_valid_u8"] == 1))
    cross_err = float(
        np.max(np.abs(out_bc_nr["w_true_log_w_base_f64"] - out_seq_nr["w_true_log_w_base_f64"]))
    )
    assert cross_err <= 1e-12, f"Besag-Clifford vs scarcity_seq w_true mismatch: {cross_err:.3e}"

    # 3. Full diverse roots (closed + open melds + Riichi): 1T vs 4T bit-determinism & conservation.
    ref_seq = mext.sample_joint_dfa_worlds_batch(
        bpool_4t,
        sb_div,
        b1_div,
        b2_div,
        K=8,
        seed=99303,
        b2_is_nwm=True,
        alpha_bag=0.9785,
        alpha_tenpai=0.4271,
        beta_bag_34=beta_bag,
        beta_tenpai_34=beta_tenpai,
        mode="scarcity_seq",
        delta=0.25,
        non_riichi_genbutsu=True,
    )
    ref_v = np.asarray(ref_seq["world_valid"], dtype=np.uint8) == 1
    pick_0 = np.array([int(np.flatnonzero(ref_v[g])[0]) for g in range(g_div)], dtype=np.int32)
    w_true_div = np.ascontiguousarray(ref_seq["worlds_4x37"][rows, pick_0], dtype=np.uint8)

    bc_kw: dict[str, Any] = {
        "K": 32,
        "seed": 99304,
        "b2_logit_bias": 0.0,
        "b2_is_nwm": True,
        "alpha_bag": 0.9785,
        "alpha_tenpai": 0.4271,
        "beta_bag_34": beta_bag,
        "beta_tenpai_34": beta_tenpai,
        "mode": "besag_clifford_imh",
        "burn_in": 8,
        "n_chains": 8,
        "delta": 0.25,
        "non_riichi_genbutsu": True,
        "w_true_u8": w_true_div,
    }
    bc_4t = mext.sample_joint_dfa_worlds_batch(bpool_4t, sb_div, b1_div, b2_div, **bc_kw)
    bc_1t = mext.sample_joint_dfa_worlds_batch(bpool_1t, sb_div, b1_div, b2_div, **bc_kw)
    for key in (
        "worlds_4x37",
        "world_valid",
        "log_weight_f64",
        "accept_rate_f64",
        "w_true_log_w_base_f64",
        "w_true_valid_u8",
    ):
        assert np.array_equal(bc_4t[key], bc_1t[key]), f"Besag-Clifford 1T vs 4T mismatch: {key}"
    for key in ("fallback_count", "active_modes_total", "raw_riichi_invalid"):
        assert bc_4t[key] == bc_1t[key], f"Besag-Clifford 1T vs 4T scalar mismatch: {key}"

    _assert_conserved_4x37(bc_4t, u37_div, zsz_div, expect_zero_lw=True)
    assert bc_4t["active_modes_total"] == g_div
    assert bc_4t["raw_riichi_invalid"] == 0
    assert bool(np.all(bc_4t["w_true_valid_u8"] == 1))
    assert bool(np.all(bc_4t["accept_rate_f64"] > 0.0))
    anchor_err = float(
        np.max(np.abs(bc_4t["w_true_log_w_base_f64"] - ref_seq["log_weight_f64"][rows, pick_0]))
    )
    assert anchor_err <= 1e-12, f"Besag-Clifford anchor log_w mismatch: {anchor_err:.3e}"

    # 4. Infeasible all-zero w_true -> w_true_valid_u8 == 0 + valid IMH fallback on unmodified spec.
    w_zero = np.zeros((g_div, 4, 37), dtype=np.uint8)
    bc_fb = mext.sample_joint_dfa_worlds_batch(
        bpool_4t,
        sb_div,
        b1_div,
        b2_div,
        K=32,
        seed=99305,
        b2_is_nwm=True,
        alpha_bag=0.9785,
        alpha_tenpai=0.4271,
        beta_bag_34=beta_bag,
        beta_tenpai_34=beta_tenpai,
        mode="besag_clifford_imh",
        burn_in=6,
        n_chains=8,
        delta=0.25,
        non_riichi_genbutsu=True,
        w_true_u8=w_zero,
    )
    _assert_conserved_4x37(bc_fb, u37_div, zsz_div, expect_zero_lw=True)
    assert bool(np.all(bc_fb["w_true_valid_u8"] == 0))
    assert bool(np.all(bc_fb["w_true_log_w_base_f64"] == 0.0))
    assert bc_fb["fallback_count"] >= g_div
    assert bc_fb["raw_riichi_invalid"] == 0

    # 5. G=0 and K=0 edge shapes.
    empty_g = mext.sample_joint_dfa_worlds_batch(
        bpool_4t,
        [],
        None,
        None,
        K=16,
        seed=1,
        mode="besag_clifford_imh",
        w_true_u8=np.zeros((0, 4, 37), dtype=np.uint8),
    )
    assert empty_g["worlds_4x37"].shape == (0, 16, 4, 37)
    assert empty_g["world_valid"].shape == (0, 16)
    assert empty_g["log_weight_f64"].shape == (0, 16)
    assert empty_g["accept_rate_f64"].shape == (0,)
    assert empty_g["w_true_log_w_base_f64"].shape == (0,)
    assert empty_g["w_true_valid_u8"].shape == (0,)
    assert empty_g["active_modes_total"] == 0

    empty_k = mext.sample_joint_dfa_worlds_batch(
        bpool_4t,
        sb_div,
        None,
        None,
        K=0,
        seed=1,
        mode="besag_clifford_imh",
        w_true_u8=w_true_div,
    )
    assert empty_k["worlds_4x37"].shape == (g_div, 0, 4, 37)
    assert empty_k["world_valid"].shape == (g_div, 0)
    assert empty_k["log_weight_f64"].shape == (g_div, 0)
    assert empty_k["accept_rate_f64"].shape == (g_div,)
    assert empty_k["w_true_log_w_base_f64"].shape == (g_div,)
    assert empty_k["w_true_valid_u8"].shape == (g_div,)
    assert empty_k["active_modes_total"] == 0

    print(
        f"PASS[test_besag_clifford_imh_batch]: G_nr={g_nr} G_div={g_div} | "
        f"1T==4T exact | cross_err={cross_err:.2e} | anchor_err={anchor_err:.2e} | "
        f"mean_acc={100.0 * float(np.mean(bc_4t['accept_rate_f64'])):.1f}% | "
        f"fb_zero={bc_fb['fallback_count']}"
    )
