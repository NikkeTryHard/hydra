from __future__ import annotations

try:
    from _fix4_stage2c_tpu_common import (
        Any,
        Hydra3TpuTrainer,
        V72RlConfig,
        _MockPool,
        _select_prism_bifurcation_slots,
        _tiny_cfgs,
        init_model_params,
        make_initial_train_state,
        np,
        sys,
        tmod,
    )
except ModuleNotFoundError:
    from tests._fix4_stage2c_tpu_common import (
        Any,
        Hydra3TpuTrainer,
        V72RlConfig,
        _MockPool,
        _select_prism_bifurcation_slots,
        _tiny_cfgs,
        init_model_params,
        make_initial_train_state,
        np,
        sys,
        tmod,
    )


def test_riichi_penalty_zero_sum_actor_only() -> None:
    """Verify riichi_penalty=0.04 applies zero-sum (-0.04 / +0.04/3) to actor advantage only, leaving PrivQ untainted."""
    a_cfg, q_cfg = _tiny_cfgs()
    rl_off = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        kl_ema_beta=0.0,
        gamma=1.0,
        gae_lambda=0.95,
        riichi_penalty=0.0,
    )
    rl_on = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        kl_ema_beta=0.0,
        gamma=1.0,
        gae_lambda=0.95,
        riichi_penalty=0.04,
    )
    tr_off = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_off, pack_steps=2, seed=72, auto_warmup_compile=False
    )
    tr_on = Hydra3TpuTrainer(a_cfg, q_cfg, rl_on, pack_steps=2, seed=72, auto_warmup_compile=False)
    try:
        ap = init_model_params(a_cfg, seed=41)
        qp = init_model_params(q_cfg, seed=42)
        st_off = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=43)
        st_on = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=43)

        # Schedule seats 1 -> 2 -> 3 -> 0 across t=0..3 so all 4 seats act once before/at t=3.
        # At t=3, lane 0 seat 0 declares Riichi; lanes 1..3 do not declare Riichi.
        next_seat = {
            (0, 0): np.full((4,), 2, dtype=np.int32),
            (0, 1): np.full((4,), 3, dtype=np.int32),
            (0, 2): np.full((4,), 0, dtype=np.int32),
        }
        rii_steps = {(0, 3): np.array([1, 0, 0, 0], dtype=np.uint8)}
        pool_off = _MockPool(1, 4, riichi_steps=rii_steps, next_actor_seat=next_seat)
        pool_on = _MockPool(1, 4, riichi_steps=rii_steps, next_actor_seat=next_seat)
        pool_off.views(0)["actor_seat"][:] = 1
        pool_on.views(0)["actor_seat"][:] = 1

        captured_ret: dict[str, np.ndarray] = {}
        captured_adv: dict[str, np.ndarray] = {}
        orig_sweep_off = tr_off._sweep_and_gae_no_ema
        orig_sweep_on = tr_on._sweep_and_gae_no_ema

        def _wrap(tag: str, fn: Any):
            def _wrapped(*args: Any, **kwargs: Any):
                out = fn(*args, **kwargs)
                outcomes_arg = args[6]
                if tag == "off":
                    assert outcomes_arg.riichi_decl4 is None, (
                        "Expected riichi_decl4=None when riichi_penalty=0.0!"
                    )
                else:
                    assert outcomes_arg.riichi_decl4 is not None
                    rd = np.asarray(outcomes_arg.riichi_decl4)
                    expected = np.zeros((4, 4, 4), dtype=np.bool_)
                    expected[3, 0, 0] = True
                    assert np.array_equal(rd, expected), f"Bad riichi_decl4 mask: {rd}"
                captured_ret[tag] = np.asarray(out[6].returns).reshape(4, 4).copy()
                captured_adv[tag] = np.asarray(out[2]).reshape(4, 4).copy()
                return out

            return _wrapped

        tr_off._sweep_and_gae_no_ema = _wrap("off", orig_sweep_off)
        tr_on._sweep_and_gae_no_ema = _wrap("on", orig_sweep_on)
        tr_off.run_generation(st_off, pool_off, gen=1)
        tr_on.run_generation(st_on, pool_on, gen=1)

        ret_diff = captured_ret["on"] - captured_ret["off"]
        assert np.allclose(ret_diff, 0.0, atol=1e-6), (
            f"PrivQ returns must remain 100% untainted under riichi_penalty, got {ret_diff}"
        )
        adv_diff = captured_adv["on"] - captured_adv["off"]
        assert abs(float(adv_diff[3, 0]) - (-0.04)) < 1e-5, (
            f"Expected -0.04 on Riichi-declaring seat 0 at t=3, got {adv_diff[:, 0]}"
        )
        expected_other = 0.04 / 3.0
        for t_o in (0, 1, 2):
            assert abs(float(adv_diff[t_o, 0]) - expected_other) < 1e-5, (
                f"Expected +{expected_other:.6f} on non-declaring seat at t={t_o}, got {adv_diff[:, 0]}"
            )
        assert abs(float(np.sum(adv_diff[:, 0]))) < 1e-6, (
            f"Zero-sum conservation violated on lane 0: sum={float(np.sum(adv_diff[:, 0]))}"
        )
        assert np.allclose(adv_diff[:, 1:], 0.0, atol=1e-6), (
            f"Expected 0.0 on non-Riichi lanes 1..3, got {adv_diff[:, 1:]}"
        )
    finally:
        tr_off.close()
        tr_on.close()


def test_fork_prism_regime_splits_forces_call_riichi_kan() -> None:
    """Verify PRISM 4-regime bifurcation forces Call/Pass, Riichi/Dama, Kan/NoKan even at pi=1e-4."""
    P, K = 6, 32
    logits = np.full((P, K), -20.0, dtype=np.float32)
    qvals = np.zeros((P, K), dtype=np.float32)
    lcs = np.array([4, 3, 4, 4, 4, 1], dtype=np.int32)
    desc = np.zeros((P, K, 16), dtype=np.int8)
    aids = np.tile(np.arange(K, dtype=np.int32)[None, :], (P, 1))
    eps_logit = float(np.log(1.0e-4))

    # Row 0 (Regime 1: Call vs Pass, collapsed pi(call)=1e-4; PON at slot 2 beats CHI/DAIMINKAN)
    desc[0, 0, 1] = 0  # PASS
    desc[0, 1, 1] = 4  # CHI
    desc[0, 2, 1] = 5  # PON (best_call)
    desc[0, 3, 1] = 6  # DAIMINKAN
    logits[0, :4] = [0.0, eps_logit - 1.5, eps_logit, eps_logit - 0.7]

    # Row 1 (Regime 1: Call vs Pass, collapsed pi(pass)=1e-4; actor top-2 is CHI vs PON)
    desc[1, 0, 1] = 4  # CHI (best_call)
    desc[1, 1, 1] = 5  # PON
    desc[1, 2, 1] = 0  # PASS (collapsed)
    logits[1, :3] = [0.0, -0.4, eps_logit]

    # Row 2 (Regime 2: Riichi vs Dama, collapsed pi(dama)=1e-4; actor top-2 are both Riichi)
    desc[2, 0, 1], desc[2, 0, 6] = 3, 1  # RIICHI_DISCARD (best_riichi)
    desc[2, 1, 1], desc[2, 1, 6] = 3, 1  # RIICHI_DISCARD #2
    desc[2, 2, 1], desc[2, 2, 6] = 1, 0  # DISCARD (best_dama)
    desc[2, 3, 1], desc[2, 3, 6] = 2, 0  # TSUMOGIRI
    logits[2, :4] = [0.0, -0.2, eps_logit, eps_logit - 1.2]

    # Row 3 (Regime 3: Kan vs NoKan, collapsed pi(kan)=1e-4; actor top-2 are both discards)
    desc[3, 0, 1] = 1  # DISCARD (best_non_kan)
    desc[3, 1, 1] = 1  # DISCARD #2
    desc[3, 2, 1] = 7  # ANKAN
    desc[3, 3, 1] = 8  # KAKAN (best_kan)
    logits[3, :4] = [0.0, -0.1, eps_logit - 1.0, eps_logit]

    # Row 4 (Regime 4: Regular Discard -> exact fallback preserved)
    desc[4, :3, 1] = 1
    desc[4, 3, 1] = 2
    logits[4, :4] = [1.0, 0.5, -0.5, -1.0]

    # Row 5 (lc=1 edge case; invalid slot 1 has PON to prove valid_bk masking)
    desc[5, 0, 1] = 0
    desc[5, 1, 1] = 5
    logits[5, :2] = [0.0, 5.0]

    base_k0 = np.array([0, 0, 0, 0, 0, 0], dtype=np.int32)
    base_k1 = np.array([1, 1, 1, 1, 2, 0], dtype=np.int32)
    k0, k1, forced = _select_prism_bifurcation_slots(logits, lcs, desc, base_k0, base_k1)

    assert np.array_equal(forced, np.array([True, True, True, True, False, False]))
    assert (int(k0[0]), int(k1[0])) == (0, 2)
    assert (int(k0[1]), int(k1[1])) == (0, 2)
    assert (int(k0[2]), int(k1[2])) == (0, 2)
    assert (int(k0[3]), int(k1[3])) == (0, 3)
    assert (int(k0[4]), int(k1[4])) == (0, 2)
    assert (int(k0[5]), int(k1[5])) == (0, 0)
    assert bool(np.all(k0[:5] != k1[:5]))

    # Verify full trainer K=2 and K=3 selectors preserve distinctness and backward compatibility
    rng = np.random.default_rng(1234)
    aid0, aid1, _, _, valid_p, f_k2 = Hydra3TpuTrainer._select_fork_root_actions_vec(
        logits, qvals, lcs, aids, desc, rng, None, prism_regime_splits=True
    )
    assert np.array_equal(valid_p, np.array([True, True, True, True, True, False]))
    assert np.array_equal(f_k2, forced)
    assert bool(np.all(aid0[:5] != aid1[:5]))
    assert {int(aid0[0]), int(aid1[0])} == {0, 2}
    assert {int(aid0[1]), int(aid1[1])} == {0, 2}
    assert {int(aid0[2]), int(aid1[2])} == {0, 2}
    assert {int(aid0[3]), int(aid1[3])} == {0, 3}

    _, _, _, _, _, f_off = Hydra3TpuTrainer._select_fork_root_actions_vec(
        logits, qvals, lcs, aids, desc, rng, None, prism_regime_splits=False
    )
    assert not bool(np.any(f_off))

    a0_3, a1_3, a2_3, _, _, _, vp_3, va2_3, f_k3 = (
        Hydra3TpuTrainer._select_fork_root_actions_k3_vec(
            logits, qvals, lcs, aids, desc, rng, None, prism_regime_splits=True
        )
    )
    assert np.array_equal(f_k3, forced)
    assert np.array_equal(vp_3, np.array([True, True, True, True, True, False]))
    assert np.array_equal(va2_3, np.array([True, True, True, True, True, False]))
    for i in range(5):
        assert len({int(a0_3[i]), int(a1_3[i]), int(a2_3[i])}) == 3

    # Verify CLI defaults & flag wiring for both --riichi-penalty and --fork-prism-regime-splits
    orig_argv = list(sys.argv)
    try:
        sys.argv = ["train_tpu_v72.py", "--tables-dir", "/tmp/t", "--out-dir", "/tmp/o"]
        args_def = tmod.parse_args()
        assert args_def.riichi_penalty == 0.0
        assert args_def.fork_prism_regime_splits is False

        sys.argv = [
            "train_tpu_v72.py",
            "--tables-dir",
            "/tmp/t",
            "--out-dir",
            "/tmp/o",
            "--riichi-penalty",
            "0.04",
            "--fork-prism-regime-splits",
        ]
        args_on = tmod.parse_args()
        assert abs(args_on.riichi_penalty - 0.04) < 1e-9
        assert args_on.fork_prism_regime_splits is True
    finally:
        sys.argv = orig_argv
