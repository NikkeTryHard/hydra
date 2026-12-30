from __future__ import annotations

try:
    from _joint_dfa_nb_common import (
        _REPO_ROOT,
        _assert_conserved_4x37,
        _fold_hands_37_to_34,
        _harvest_real_mahcu_roots,
        _import_mext,
        np,
    )
except ModuleNotFoundError:
    from tests._joint_dfa_nb_common import (
        _REPO_ROOT,
        _assert_conserved_4x37,
        _fold_hands_37_to_34,
        _harvest_real_mahcu_roots,
        _import_mext,
        np,
    )


def test_sample_joint_dfa_worlds_batch() -> None:
    """Verify Stage-7 L_PL Scarcity Joint DFA world sampling binding across real MahCu states."""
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
    assert len(closed_red5) >= 2, "Failed to harvest closed-hand red-5 MahCu states"
    assert len(open_melds) >= 2, "Failed to harvest open-meld MahCu states"

    # 1. Exact 37-tile conservation & rc_o (closed 13 + open melds) + 1T vs 4T determinism.
    diverse = closed_red5[:2] + open_melds + riichi_roots[:2]
    sb_div = [item[0] for item in diverse]
    u37_div = np.stack([item[1] for item in diverse], axis=0)
    zsz_div = np.stack([item[2] for item in diverse], axis=0)
    g_div = len(diverse)
    assert bool(np.any(zsz_div[:, :3] == 13))
    assert bool(np.any(zsz_div[:, :3] < 13))

    rng = np.random.default_rng(20260721)
    b1_div = np.ascontiguousarray(rng.uniform(0.1, 0.4, size=(g_div, 4, 37)), dtype=np.float32)
    b1_div /= np.sum(b1_div, axis=1, keepdims=True)
    b2_div = np.ascontiguousarray(rng.uniform(0.0, 0.01, size=(g_div, 3, 34)), dtype=np.float32)
    beta_bag = np.ascontiguousarray(rng.uniform(-0.1, 0.1, size=(34,)), dtype=np.float64)
    beta_tenpai = np.ascontiguousarray(rng.uniform(-0.1, 0.1, size=(34,)), dtype=np.float64)

    out_4t = mext.sample_joint_dfa_worlds_batch(
        bpool_4t,
        sb_div,
        b1_div,
        b2_div,
        K=32,
        seed=77701,
        b2_logit_bias=0.0,
        b2_is_nwm=False,
        alpha_bag=0.9785,
        alpha_tenpai=0.4271,
        beta_bag_34=beta_bag,
        beta_tenpai_34=beta_tenpai,
        mode="scarcity_imh",
        burn_in=6,
        n_chains=8,
        delta=0.25,
        non_riichi_genbutsu=True,
    )
    out_1t = mext.sample_joint_dfa_worlds_batch(
        bpool_1t,
        sb_div,
        b1_div,
        b2_div,
        K=32,
        seed=77701,
        b2_logit_bias=0.0,
        b2_is_nwm=False,
        alpha_bag=0.9785,
        alpha_tenpai=0.4271,
        beta_bag_34=beta_bag,
        beta_tenpai_34=beta_tenpai,
        mode="scarcity_imh",
        burn_in=6,
        n_chains=8,
        delta=0.25,
        non_riichi_genbutsu=True,
    )
    _assert_conserved_4x37(out_4t, u37_div, zsz_div, expect_zero_lw=True)
    assert out_4t["raw_riichi_invalid"] == 0
    assert out_4t["active_modes_total"] >= g_div
    for key in ("worlds_4x37", "world_valid", "log_weight_f64", "accept_rate_f64"):
        assert np.array_equal(out_4t[key], out_1t[key]), f"1T vs 4T mismatch on '{key}'"
    for key in ("fallback_count", "active_modes_total", "raw_riichi_invalid"):
        assert out_4t[key] == out_1t[key], f"1T vs 4T scalar mismatch on '{key}'"

    # Empty G=0 and K=0 edge cases.
    empty_g = mext.sample_joint_dfa_worlds_batch(bpool_4t, [], None, None, K=16, seed=1)
    assert empty_g["worlds_4x37"].shape == (0, 16, 4, 37)
    assert empty_g["world_valid"].shape == (0, 16)
    assert empty_g["log_weight_f64"].shape == (0, 16)
    assert empty_g["accept_rate_f64"].shape == (0,)
    assert empty_g["active_modes_total"] == 0

    empty_k = mext.sample_joint_dfa_worlds_batch(bpool_4t, sb_div, None, None, K=0, seed=1)
    assert empty_k["worlds_4x37"].shape == (g_div, 0, 4, 37)
    assert empty_k["world_valid"].shape == (g_div, 0)
    assert empty_k["active_modes_total"] == 0

    # 2. Non-Riichi P(tenpai) mixture: high NWM mass activates multiple modes & tenpai draws;
    # zero NWM mass keeps pure bag mode.
    nr_items = closed_red5[:2]
    sb_nr = [item[0] for item in nr_items]
    u37_nr = np.stack([item[1] for item in nr_items], axis=0)
    zsz_nr = np.stack([item[2] for item in nr_items], axis=0)

    b2_zero = np.zeros((2, 3, 34), dtype=np.float32)
    out_bag = mext.sample_joint_dfa_worlds_batch(
        bpool_4t, sb_nr, None, b2_zero, K=32, seed=77702, b2_is_nwm=True, mode="scarcity_imh"
    )
    _assert_conserved_4x37(out_bag, u37_nr, zsz_nr, expect_zero_lw=True)
    assert out_bag["active_modes_total"] == 2, (
        f"Zero NWM mass must activate only bag mode per root, got {out_bag['active_modes_total']}"
    )

    b2_mix = np.zeros((2, 3, 34), dtype=np.float32)
    b2_mix[:, 0, :] = np.float32(0.5 / 34.0)
    b2_mix[:, 1, :] = np.float32(0.5 / 34.0)
    out_mix = mext.sample_joint_dfa_worlds_batch(
        bpool_4t, sb_nr, None, b2_mix, K=32, seed=77702, b2_is_nwm=True, mode="scarcity_imh"
    )
    _assert_conserved_4x37(out_mix, u37_nr, zsz_nr, expect_zero_lw=True)
    assert out_mix["active_modes_total"] == 8, (
        f"Expected 4 active modes/root (8 total), got {out_mix['active_modes_total']}"
    )
    s0_h34_mix = _fold_hands_37_to_34(out_mix["worlds_4x37"][:, :, 0, :]).reshape(-1, 34)
    s0_rc_mix = np.full((s0_h34_mix.shape[0],), 13, dtype=np.int32)
    s0_ten_mix = np.asarray(
        mext.fast_exact_non_furiten_tenpai_batch(s0_h34_mix, s0_rc_mix), dtype=np.uint8
    )
    assert float(np.mean(s0_ten_mix)) >= 0.5, (
        f"Expected >= 50% seat-0 tenpai worlds under P(tenpai)=0.5, got {float(np.mean(s0_ten_mix)):.3f}"
    )

    # 3. Furiten-Riichi / tenpai empty-support fallback under impossible all-1 genbutsu mask.
    fb_items = (riichi_roots[:1] if riichi_roots else []) + closed_red5[:1]
    sb_fb = [item[0] for item in fb_items]
    u37_fb = np.stack([item[1] for item in fb_items], axis=0)
    zsz_fb = np.stack([item[2] for item in fb_items], axis=0)
    g_fb = len(fb_items)
    b2_fb = np.zeros((g_fb, 3, 34), dtype=np.float32)
    b2_fb[:, 0, :] = np.float32(1.0 / 34.0)
    gb_impossible = np.ones((g_fb, 3, 34), dtype=np.uint8)

    out_fb = mext.sample_joint_dfa_worlds_batch(
        bpool_4t,
        sb_fb,
        None,
        b2_fb,
        K=32,
        seed=77703,
        genbutsu_3x34=gb_impossible,
        b2_is_nwm=True,
        mode="scarcity_imh",
        non_riichi_genbutsu=True,
    )
    _assert_conserved_4x37(out_fb, u37_fb, zsz_fb, expect_zero_lw=True)
    assert out_fb["fallback_count"] > 0, "Expected genbutsu relaxation fallback_count > 0"
    assert out_fb["raw_riichi_invalid"] == 0, (
        "Genbutsu relaxation alone must keep Riichi tenpai valid (raw_riichi_invalid == 0)"
    )

    # 4. B1-weighted red-five (0m) physical lift vs uniform n_z.
    r5_item = closed_red5[0]
    sb_r5 = [r5_item[0]]
    u37_r5 = r5_item[1][None, :]
    zsz_r5 = r5_item[2][None, :]
    k_r5 = 256

    b1_unif = np.full((1, 4, 37), 0.25, dtype=np.float32)
    b1_skew = np.full((1, 4, 37), 0.25, dtype=np.float32)
    b1_skew[0, 0, 34] = np.float32(0.90)
    b1_skew[0, 0, 4] = np.float32(0.05)
    b1_skew[0, 1, 34] = np.float32(0.045)
    b1_skew[0, 1, 4] = np.float32(0.30)
    b1_skew[0, 2, 34] = np.float32(0.045)
    b1_skew[0, 2, 4] = np.float32(0.30)
    b1_skew[0, 3, 34] = np.float32(0.01)
    b1_skew[0, 3, 4] = np.float32(0.35)

    out_r5_unif = mext.sample_joint_dfa_worlds_batch(
        bpool_4t, sb_r5, b1_unif, None, K=k_r5, seed=77704, b2_is_nwm=True, mode="scarcity_imh"
    )
    out_r5_skew = mext.sample_joint_dfa_worlds_batch(
        bpool_4t, sb_r5, b1_skew, None, K=k_r5, seed=77704, b2_is_nwm=True, mode="scarcity_imh"
    )
    _assert_conserved_4x37(out_r5_unif, u37_r5, zsz_r5, expect_zero_lw=True)
    _assert_conserved_4x37(out_r5_skew, u37_r5, zsz_r5, expect_zero_lw=True)

    w_unif = out_r5_unif["worlds_4x37"][0]
    w_skew = out_r5_skew["worlds_4x37"][0]
    rate_unif = float(np.mean(w_unif[:, 0, 34]))
    rate_skew = float(np.mean(w_skew[:, 0, 34]))
    sup5m = float(int(u37_r5[0, 4]) + int(u37_r5[0, 34]))
    cond_unif_exp = float(np.mean((w_skew[:, 0, 4] + w_skew[:, 0, 34]) / sup5m))
    assert rate_skew > rate_unif + 0.08, (
        f"Expected skewed red-5m rate ({rate_skew:.3f}) >> uniform ({rate_unif:.3f})"
    )
    assert rate_skew > cond_unif_exp + 0.08, (
        f"Expected skewed red-5m rate ({rate_skew:.3f}) >> conditional n_z ({cond_unif_exp:.3f})"
    )

    # 5. Both mode="scarcity_imh" and mode="scarcity_seq" on real states.
    rmask_div = np.array([item[3] for item in diverse], dtype=np.int32)
    b2_seq = np.zeros((g_div, 3, 34), dtype=np.float32)
    b2_seq[rmask_div == 0, 0, :] = np.float32(0.5 / 34.0)
    out_seq = mext.sample_joint_dfa_worlds_batch(
        bpool_4t,
        sb_div,
        b1_div,
        b2_seq,
        K=32,
        seed=77705,
        b2_is_nwm=True,
        mode="scarcity_seq",
        delta=0.25,
    )
    _assert_conserved_4x37(out_seq, u37_div, zsz_div, expect_zero_lw=False)
    assert out_seq["raw_riichi_invalid"] == 0

    print(
        f"PASS[test_sample_joint_dfa_worlds_batch]: G={g_div} "
        f"(open_rc={sorted({int(x) for x in zsz_div[:, :3].ravel() if x < 13})}, "
        f"riichi={len(riichi_roots)}) | fb={out_fb['fallback_count']} | "
        f"red5m_skew={rate_skew:.3f} vs unif={rate_unif:.3f} (n_z={cond_unif_exp:.3f})"
    )
