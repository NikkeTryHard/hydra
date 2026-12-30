"""Wave-147B CPU verification suite: Zero-SparseCore pure-VPU GAE & opt-in zero-gather Gumbel.

Verifies:
1. Bit-exact (0.000e+00 max abs diff) parity of pure-VPU `compute_semimdp_gae` against the
   original gather-based reference across every feature combination (Q-Boost on/off, Decoupled
   critic lambda, `gae_lam_inter`, `V_GRP` full/half/masked, `boot_v_exp_abs`, per-seat
   `u4_seat_b44`, V-trace `q_beh_is_ratio`, 4-seat Q-Boost + `return_opp_cv_trace`, forced
   `legal_counts <= 1` skip, and out-of-range/negative `actor_seat` edge cases).
2. NaN/Inf isolation in `_gather_seat4_f32` and `_barrel_left_roll_axis1_4` (unselected seats
   containing NaN/Inf never contaminate selected seats).
3. Zero `gather(` and zero `scatter(` in both lowered HLO and TPU StableHLO across
   `compute_semimdp_gae` (base, full-feature, c_inter), `compute_vr2_trace_and_gram` (V_GRP),
   and `compute_draw_cv37_trace` (actor-relative rotation).
4. `sample_gumbel_actions_dense_bk(..., compute_chosen_logp=False)`: 0 mismatches in
   `chosen_local`, `chosen_flat`, and `logp_bk` vs `compute_chosen_logp=True`, exact zeros
   for `chosen_logp`, and 0 `gather(` / 0 `scatter(` in lowered HLO & TPU StableHLO.
"""

from __future__ import annotations

try:
    from _wave147_gae_sol_common import (
        Any,
        _assert_bit_exact_gae,
        _barrel_left_roll_axis1_4,
        _barrel_right_roll_last4,
        _gather_seat4_f32,
        _make_gae_fixture,
        _ref_compute_semimdp_gae_gather,
        compute_draw_cv37_trace,
        compute_semimdp_gae,
        compute_vr2_trace_and_gram,
        jax,
        jax_export,
        jnp,
        np,
        sample_gumbel_actions_dense_bk,
        time,
    )
except ModuleNotFoundError:
    from tests._wave147_gae_sol_common import (
        Any,
        _assert_bit_exact_gae,
        _barrel_left_roll_axis1_4,
        _barrel_right_roll_last4,
        _gather_seat4_f32,
        _make_gae_fixture,
        _ref_compute_semimdp_gae_gather,
        compute_draw_cv37_trace,
        compute_semimdp_gae,
        compute_vr2_trace_and_gram,
        jax,
        jax_export,
        jnp,
        np,
        sample_gumbel_actions_dense_bk,
        time,
    )


def test_1_semimdp_gae_bit_exact_all_combinations() -> None:
    t0 = time.perf_counter()
    fx = _make_gae_fixture(T=24, B=12, seed=14701)
    base_kw: dict[str, Any] = {
        k: fx[k]
        for k in (
            "actor_seat",
            "rewards4",
            "ds4_pts",
            "term_done",
            "kyoku_done",
            "term_rank4_abs",
            "v_exp",
            "q_chosen",
            "boot_rp_abs",
            "u4",
        )
    }

    configs: list[tuple[str, dict[str, Any]]] = [
        ("base_qboost", {"gamma": 0.99, "gae_lambda": 0.95, "gae_lambda_critic": 1.0}),
        (
            "no_qboost_decoupled_critic",
            {"gamma": 1.0, "gae_lambda": 0.92, "gae_lambda_critic": 0.98, "use_q_boost": False},
        ),
        (
            "gae_lam_inter_050",
            {"gamma": 0.99, "gae_lambda": 0.95, "gae_lam_inter": 0.50, "use_q_boost": True},
        ),
        (
            "gae_lam_inter_000_no_qboost",
            {"gamma": 1.0, "gae_lambda": 0.95, "gae_lam_inter": 0.0, "use_q_boost": False},
        ),
        (
            "vgrp_full",
            {
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "kyoku_vgrp_rp_abs": fx["kyoku_vgrp_rp_abs"],
                "vgrp_blend": 1.0,
            },
        ),
        (
            "vgrp_half_boot_v_multi_u4",
            {
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "gae_lambda_critic": 0.97,
                "boot_v_exp_abs": fx["boot_v_exp_abs"],
                "kyoku_vgrp_rp_abs": fx["kyoku_vgrp_rp_abs"],
                "vgrp_blend": 0.5,
                "u4_seat_b44": fx["u4_seat_b44"],
            },
        ),
        (
            "vtrace_is_ratio",
            {
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "q_beh_is_ratio": fx["q_beh_is_ratio"],
            },
        ),
        (
            "qb4_c_inter_lc_skip_trace",
            {
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "gae_lam_inter": 0.50,
                "v_exp4_rel": fx["v_exp4_rel"],
                "q_chosen4_rel": fx["q_chosen4_rel"],
                "opp_cv_scale": 0.73,
                "legal_counts": fx["legal_counts"],
                "return_opp_cv_trace": True,
            },
        ),
        (
            "all_features_on",
            {
                "gamma": 0.985,
                "gae_lambda": 0.94,
                "gae_lambda_critic": 0.99,
                "use_q_boost": True,
                "boot_v_exp_abs": fx["boot_v_exp_abs"],
                "kyoku_vgrp_rp_abs": fx["kyoku_vgrp_rp_abs"],
                "vgrp_blend": 0.65,
                "q_beh_is_ratio": fx["q_beh_is_ratio"],
                "v_exp4_rel": fx["v_exp4_rel"],
                "q_chosen4_rel": fx["q_chosen4_rel"],
                "opp_cv_scale": 0.82,
                "u4_seat_b44": fx["u4_seat_b44"],
                "legal_counts": fx["legal_counts"],
                "return_opp_cv_trace": True,
            },
        ),
    ]

    for label, extra in configs:
        kw = {**base_kw, **extra}
        got = compute_semimdp_gae(**kw)
        ref = _ref_compute_semimdp_gae_gather(**kw)
        _assert_bit_exact_gae(label, got, ref)

    # Edge actor_seat values (negative, out-of-range, int8 dtype) with full qb4 + vtrace + lc_skip
    edge_seats = jnp.asarray(
        np.resize(np.array([-5, -2, -1, 0, 1, 2, 3, 4, 7], dtype=np.int32), (24, 12))
    )
    for dt_name, seat_arr in (("edge_i32", edge_seats), ("edge_i8", edge_seats.astype(jnp.int8))):
        kw_edge = {
            **base_kw,
            "actor_seat": seat_arr,
            "q_beh_is_ratio": fx["q_beh_is_ratio"],
            "v_exp4_rel": fx["v_exp4_rel"],
            "q_chosen4_rel": fx["q_chosen4_rel"],
            "opp_cv_scale": 0.6,
            "legal_counts": fx["legal_counts"],
            "return_opp_cv_trace": True,
        }
        _assert_bit_exact_gae(
            dt_name, compute_semimdp_gae(**kw_edge), _ref_compute_semimdp_gae_gather(**kw_edge)
        )

    print(
        f"[PASS] 1. compute_semimdp_gae 0.000e+00 bit-exact parity across {len(configs) + 2} "
        f"modes (incl. edge s_t) [{time.perf_counter() - t0:.2f}s]"
    )


def test_2_nan_isolation_and_roll_primitives() -> None:
    t0 = time.perf_counter()
    # Unselected seats with NaN / +/-Inf must NEVER contaminate the selected seat!
    arr = jnp.array(
        [
            [1.25, jnp.nan, jnp.inf, -jnp.inf],
            [jnp.nan, -2.5, jnp.inf, jnp.nan],
            [jnp.inf, -jnp.inf, 3.75, jnp.nan],
            [jnp.nan, jnp.inf, -jnp.inf, 0.5],
        ],
        dtype=jnp.float32,
    )
    s_t = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    m_s_bool = jnp.arange(4, dtype=jnp.int32)[None, :] == s_t[:, None]
    got = _gather_seat4_f32(arr, m_s_bool)
    expected = jnp.array([1.25, -2.5, 3.75, 0.5], dtype=jnp.float32)
    assert jnp.all(jnp.isfinite(got)), f"Non-finite leak in _gather_seat4_f32: {got}"
    assert float(jnp.max(jnp.abs(got - expected))) == 0.0

    # Verify both barrel rolls across all signed ints [-6..7]
    s_all = jnp.arange(-6, 8, dtype=jnp.int32)
    B = int(s_all.shape[0])
    b_idx = jnp.arange(B, dtype=jnp.int32)
    rel_offs = jnp.arange(4, dtype=jnp.int32)[None, :]
    rp = jnp.arange(B * 16, dtype=jnp.float32).reshape(B, 4, 4)
    got_l = _barrel_left_roll_axis1_4(rp, s_all)
    ref_l = rp[b_idx[:, None], (s_all[:, None] + rel_offs) & 3]
    assert jnp.array_equal(got_l, ref_l)

    d_rel = jnp.arange(B * 4, dtype=jnp.float32).reshape(B, 4)
    got_r = _barrel_right_roll_last4(d_rel, s_all)
    ref_r = d_rel[b_idx[:, None], (rel_offs - s_all[:, None]) & 3]
    assert jnp.array_equal(got_r, ref_r)
    print(f"[PASS] 2. NaN/Inf isolation & barrel roll primitives [{time.perf_counter() - t0:.2f}s]")


def test_3_hlo_zero_gather_zero_scatter_proof() -> None:
    t0 = time.perf_counter()
    T, B = 512, 128

    def _sd(sh: tuple[int, ...], dt: Any) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(sh, dt)

    base_args = (
        _sd((T, B), jnp.int32),
        _sd((T, B, 4), jnp.float32),
        _sd((T, B, 4), jnp.float32),
        _sd((T, B), jnp.bool_),
        _sd((T, B), jnp.bool_),
        _sd((T, B, 4), jnp.int32),
        _sd((T, B), jnp.float32),
        _sd((T, B), jnp.float32),
        _sd((B, 4, 4), jnp.float32),
        _sd((4,), jnp.float32),
    )

    def _assert_zero_gs(name: str, fn: Any, args: tuple[Any, ...]) -> None:
        hlo = jax.jit(fn).lower(*args).as_text("hlo")
        shlo = jax_export.export(jax.jit(fn), platforms=("tpu",))(*args).mlir_module()
        g_hlo = hlo.count("gather(")
        s_hlo = hlo.count("scatter(")
        g_shlo = shlo.count("stablehlo.gather")
        s_shlo = shlo.count("stablehlo.scatter")
        assert g_hlo == 0 and s_hlo == 0, f"{name}: HLO had gather={g_hlo}, scatter={s_hlo}"
        assert g_shlo == 0 and s_shlo == 0, (
            f"{name}: TPU StableHLO had stablehlo.gather={g_shlo}, stablehlo.scatter={s_shlo}"
        )

    _assert_zero_gs(
        "compute_semimdp_gae(base)",
        lambda a, r, d, td, kd, tr, ve, qc, br, u4: compute_semimdp_gae(
            actor_seat=a,
            rewards4=r,
            ds4_pts=d,
            term_done=td,
            kyoku_done=kd,
            term_rank4_abs=tr,
            v_exp=ve,
            q_chosen=qc,
            boot_rp_abs=br,
            u4=u4,
        ),
        base_args,
    )

    full_args = base_args + (
        _sd((B, 4), jnp.float32),
        _sd((T, B, 4, 4), jnp.float32),
        _sd((T, B), jnp.float32),
        _sd((T, B, 4), jnp.float32),
        _sd((T, B, 4), jnp.float32),
        _sd((B, 4, 4), jnp.float32),
        _sd((T, B), jnp.int32),
    )
    _assert_zero_gs(
        "compute_semimdp_gae(all_features)",
        lambda a, r, d, td, kd, tr, ve, qc, br, u4, bv, vr, isr, ve4, qc4, u44, lc: (
            compute_semimdp_gae(
                actor_seat=a,
                rewards4=r,
                ds4_pts=d,
                term_done=td,
                kyoku_done=kd,
                term_rank4_abs=tr,
                v_exp=ve,
                q_chosen=qc,
                boot_rp_abs=br,
                u4=u4,
                boot_v_exp_abs=bv,
                kyoku_vgrp_rp_abs=vr,
                vgrp_blend=0.7,
                q_beh_is_ratio=isr,
                v_exp4_rel=ve4,
                q_chosen4_rel=qc4,
                u4_seat_b44=u44,
                legal_counts=lc,
                return_opp_cv_trace=True,
            )
        ),
        full_args,
    )

    _assert_zero_gs(
        "compute_semimdp_gae(c_inter+no_qboost)",
        lambda a, r, d, td, kd, tr, ve, qc, br, u4: compute_semimdp_gae(
            actor_seat=a,
            rewards4=r,
            ds4_pts=d,
            term_done=td,
            kyoku_done=kd,
            term_rank4_abs=tr,
            v_exp=ve,
            q_chosen=qc,
            boot_rp_abs=br,
            u4=u4,
            gae_lam_inter=0.5,
            use_q_boost=False,
        ),
        base_args,
    )

    # Sibling scan & rotation helpers in rl_loss.py: also 0 gather / 0 scatter!
    _assert_zero_gs(
        "compute_vr2_trace_and_gram(vgrp)",
        lambda adv, s, td, kd, dch, wl, h, lc, desc, olp, qp, ch, vr: compute_vr2_trace_and_gram(
            adv_raw_tb=adv,
            actor_seat_tb=s,
            term_done_tb=td,
            kyoku_done_tb=kd,
            delta_ch_tb=dch,
            w_lag=wl,
            hero_tb=h,
            legal_counts_tb=lc,
            desc_bk_tb=desc,
            old_lp_tb=olp,
            q_priv_tb=qp,
            ch_local_tb=ch,
            use_vgrp=True,
            vgrp_blend=0.5,
            kyoku_vgrp_rp_abs=vr,
        ),
        (
            _sd((64, B), jnp.float32),
            _sd((64, B), jnp.int32),
            _sd((64, B), jnp.bool_),
            _sd((64, B), jnp.bool_),
            _sd((64, B, 4, 28), jnp.float32),
            _sd((28,), jnp.float32),
            _sd((64, B), jnp.bool_),
            _sd((64, B), jnp.int32),
            _sd((64, B, 32, 16), jnp.int8),
            _sd((64, B, 32), jnp.float32),
            _sd((64, B, 32), jnp.float32),
            _sd((64, B), jnp.int32),
            _sd((64, B, 4, 4), jnp.float32),
        ),
    )

    _assert_zero_gs(
        "compute_draw_cv37_trace(actor_seat_b)",
        lambda dh, ot, u37, ds, dv, act: compute_draw_cv37_trace(
            dh, ot, u37, ds, dv, actor_seat_b=act
        ),
        (
            _sd((B, 37, 4), jnp.float32),
            _sd((B,), jnp.int32),
            _sd((B, 37), jnp.float32),
            _sd((B,), jnp.int32),
            _sd((B,), jnp.bool_),
            _sd((B,), jnp.int32),
        ),
    )

    print(
        "[PASS] 3. HLO + TPU StableHLO proof: 0 gather & 0 scatter across GAE/VR2/DrawCV37 "
        f"[{time.perf_counter() - t0:.2f}s]"
    )


def test_4_gumbel_dense_bk_opt_in_zero_gather() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(14702)
    B, K = 128, 32
    logits = jnp.asarray(rng.normal(0.0, 1.5, size=(B, K)).astype(np.float32))
    lc = jnp.asarray(rng.choice(np.array([1, 2, 3, 7, 14, 32], dtype=np.int32), size=(B,)))
    offs = jnp.asarray(np.cumsum(np.concatenate([[0], np.asarray(lc[:-1])]), dtype=np.int32))
    rk = jax.random.PRNGKey(20261228)

    for temp in (1.0, 0.7, 1.35):
        for cand_offs in (None, offs):
            ch_l_t, ch_f_t, lp_t, ch_lp_t = sample_gumbel_actions_dense_bk(
                rk, logits, cand_offs, lc, temperature=temp
            )
            ch_l_f, ch_f_f, lp_f, ch_lp_f = sample_gumbel_actions_dense_bk(
                rk, logits, cand_offs, lc, temperature=temp, compute_chosen_logp=False
            )
            assert jnp.array_equal(ch_l_t, ch_l_f), f"chosen_local mismatch at temp={temp}"
            assert jnp.array_equal(ch_f_t, ch_f_f), f"chosen_flat mismatch at temp={temp}"
            assert jnp.array_equal(lp_t, lp_f), f"logp_bk mismatch at temp={temp}"
            # Default compute_chosen_logp=True matches exact indexed logp_bk
            ref_lp = lp_t[jnp.arange(B, dtype=jnp.int32), ch_l_t]
            assert float(jnp.max(jnp.abs(ch_lp_t - ref_lp))) == 0.0
            # Opt-in compute_chosen_logp=False returns exact float32 zeros
            assert ch_lp_f.shape == (B,) and ch_lp_f.dtype == jnp.float32
            assert float(jnp.max(jnp.abs(ch_lp_f))) == 0.0

    # HLO & TPU StableHLO verification: 0 gather / 0 scatter when compute_chosen_logp=False
    logits_sd = jax.ShapeDtypeStruct((B, K), jnp.float32)
    lc_sd = jax.ShapeDtypeStruct((B,), jnp.int32)

    fn_true = jax.jit(
        lambda k, lg, l: sample_gumbel_actions_dense_bk(k, lg, None, l, compute_chosen_logp=True)
    )
    fn_false = jax.jit(
        lambda k, lg, l: sample_gumbel_actions_dense_bk(k, lg, None, l, compute_chosen_logp=False)
    )

    hlo_true = fn_true.lower(rk, logits_sd, lc_sd).as_text("hlo")
    hlo_false = fn_false.lower(rk, logits_sd, lc_sd).as_text("hlo")
    shlo_false = jax_export.export(fn_false, platforms=("tpu",))(rk, logits_sd, lc_sd).mlir_module()

    assert hlo_true.count("gather(") == 1
    assert hlo_false.count("gather(") == 0 and hlo_false.count("scatter(") == 0
    assert shlo_false.count("stablehlo.gather") == 0 and shlo_false.count("stablehlo.scatter") == 0

    print(
        "[PASS] 4. sample_gumbel_actions_dense_bk(compute_chosen_logp=False): 0 mismatches, "
        f"0 gather/scatter in HLO & TPU StableHLO [{time.perf_counter() - t0:.2f}s]"
    )


def test_5_sibling_vr2_vgrp_and_draw_cv37_bit_exact() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(14703)
    B = 16
    d_hat = jnp.asarray(rng.normal(0.0, 0.5, size=(B, 37, 4)).astype(np.float32))
    obs_t = jnp.asarray(rng.integers(0, 37, size=(B,), dtype=np.int32))
    u37 = jnp.asarray(rng.integers(0, 4, size=(B, 37)).astype(np.float32))
    d_seat = jnp.asarray(rng.integers(0, 4, size=(B,), dtype=np.int32))
    d_valid = jnp.asarray(rng.integers(0, 2, size=(B,)).astype(np.bool_))
    act_seat = jnp.asarray(rng.integers(0, 4, size=(B,), dtype=np.int32))

    # Compare compute_draw_cv37_trace(..., actor_seat_b=act_seat) against explicit take_along_axis
    unrot = compute_draw_cv37_trace(d_hat, obs_t, u37, d_seat, d_valid, actor_seat_b=None)
    got_rot = compute_draw_cv37_trace(d_hat, obs_t, u37, d_seat, d_valid, actor_seat_b=act_seat)
    rel_for_abs = (jnp.arange(4, dtype=jnp.int32) - (act_seat & 3)[:, None]) & 3
    ref_rot = jnp.take_along_axis(unrot, rel_for_abs, axis=-1)
    assert float(jnp.max(jnp.abs(got_rot - ref_rot))) == 0.0

    # Verify compute_vr2_trace_and_gram with V_GRP matches hand-verified post_start_col masking
    T = 10
    adv_raw = jnp.asarray(rng.normal(0.0, 0.4, size=(T, B)).astype(np.float32))
    seat_tb = jnp.asarray(rng.integers(0, 4, size=(T, B), dtype=np.int32))
    td = jnp.zeros((T, B), dtype=jnp.bool_).at[8, 0].set(True)
    kd = jnp.zeros((T, B), dtype=jnp.bool_).at[4, :].set(True).at[8, :].set(True)
    dch = jnp.asarray(rng.normal(0.0, 0.2, size=(T, B, 4, 28)).astype(np.float32))
    w_lag = jnp.asarray(rng.normal(0.0, 0.1, size=(28,)).astype(np.float32))
    hero = jnp.ones((T, B), dtype=jnp.bool_)
    lc = jnp.full((T, B), 6, dtype=jnp.int32)
    desc = jnp.zeros((T, B, 32, 16), dtype=jnp.int8)
    old_lp = jnp.full((T, B, 32), -1.0e30, dtype=jnp.float32).at[:, :, :6].set(np.log(1.0 / 6.0))
    q_priv = jnp.zeros((T, B, 32), dtype=jnp.float32)
    ch_loc = jnp.zeros((T, B), dtype=jnp.int32)
    vgrp_rp = jnp.zeros((T, B, 4, 4), dtype=jnp.float32).at[4, :, :, :].set(0.25)

    # Compare vgrp_blend=1.0 scaling: at t=4 (kd & ~td & active vgrp_rp), cols 1..27 are zeroed
    # while col 0 (pre-step ura-dora) is preserved identically.
    dch_masked = dch.at[4, :, :, 1:28].set(0.0)
    out_vgrp = compute_vr2_trace_and_gram(
        adv_raw_tb=adv_raw,
        actor_seat_tb=seat_tb,
        term_done_tb=td,
        kyoku_done_tb=kd,
        delta_ch_tb=dch,
        w_lag=w_lag,
        hero_tb=hero,
        legal_counts_tb=lc,
        desc_bk_tb=desc,
        old_lp_tb=old_lp,
        q_priv_tb=q_priv,
        ch_local_tb=ch_loc,
        use_vgrp=True,
        vgrp_blend=1.0,
        kyoku_vgrp_rp_abs=vgrp_rp,
    )
    out_premasked = compute_vr2_trace_and_gram(
        adv_raw_tb=adv_raw,
        actor_seat_tb=seat_tb,
        term_done_tb=td,
        kyoku_done_tb=kd,
        delta_ch_tb=dch_masked,
        w_lag=w_lag,
        hero_tb=hero,
        legal_counts_tb=lc,
        desc_bk_tb=desc,
        old_lp_tb=old_lp,
        q_priv_tb=q_priv,
        ch_local_tb=ch_loc,
        use_vgrp=True,
        vgrp_blend=1.0,
        kyoku_vgrp_rp_abs=vgrp_rp,
    )
    for arr_a, arr_b in zip(out_vgrp, out_premasked):
        assert float(jnp.max(jnp.abs(arr_a - arr_b))) == 0.0
    print(f"[PASS] 5. Sibling DrawCV-37 & VR-2 V_GRP parity [{time.perf_counter() - t0:.2f}s]")


if __name__ == "__main__":
    test_1_semimdp_gae_bit_exact_all_combinations()
    test_2_nan_isolation_and_roll_primitives()
    test_3_hlo_zero_gather_zero_scatter_proof()
    test_4_gumbel_dense_bk_opt_in_zero_gather()
    test_5_sibling_vr2_vgrp_and_draw_cv37_bit_exact()
    print("[ALL PASS] Wave-147B pure-VPU GAE + zero-gather Gumbel suite!")
