from __future__ import annotations

try:
    from _wave57_sol_parity_common import (
        Any,
        Hydra3TpuTrainer,
        V72RlConfig,
        _assert_tv_rings_bit_exact,
        _fast_cfgs,
        _prep_south4_pool,
        _reset_trainer_rng_counters,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        os,
        time,
    )
except ModuleNotFoundError:
    from tests._wave57_sol_parity_common import (
        Any,
        Hydra3TpuTrainer,
        V72RlConfig,
        _assert_tv_rings_bit_exact,
        _fast_cfgs,
        _prep_south4_pool,
        _reset_trainer_rng_counters,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        os,
        time,
    )


def test_i_wave64_pass4_sol_3opp_1barrier_and_launch_gate() -> None:
    """Verify Wave-64 Pass-4: 3-opp 1-barrier parity, roll_launch_seq gate, spin reset, & close."""
    import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assets_dir = os.path.join(repo_root, "mahcu", "assets")
    Bc = 128
    C = 2
    T = 16
    K = 8  # resolves to K_stage=4 for pipelined sweep (C=2, Bc=128)
    wire_v = 7
    dev = jax.devices()[0]
    a_cfg, q_cfg = _fast_cfgs(wire_version=wire_v)
    ap = init_model_params(a_cfg, seed=6401)
    qp = init_model_params(q_cfg, seed=6402)
    opps_4 = [init_model_params(a_cfg, seed=6403 + i) for i in range(4)]

    # (a) 1-barrier 3-opp step_encode_and_pack_flat_3opp_split 0.00e+00 E2E parity vs
    # HYDRA3_DISABLE_1BARRIER_STEP_PACK=1 across Gen 1-2 (with South-4 resets & rotation stragglers)
    prev_disable_env = os.environ.get("HYDRA3_DISABLE_1BARRIER_STEP_PACK")
    try:
        for crn_g in (1, 4):
            rl_cfg = V72RlConfig(
                gens=2,
                batch_per_cohort=Bc,
                num_cohorts=C,
                horizon=T,
                ppo_epochs=1,
                critic_epochs=1,
                num_minibatches=1,
                critic_warmup_gens=0,
                use_muon=False,
                opt_mode="adamw",
                use_q_boost=False,
                alpha_q_start=0.0,
                alpha_q_end=0.0,
                kl_ema_beta=0.04,
                b1_weight=0.0,
                b2_weight=0.0,
                skip_actor_value_head=True,
                crn_group=crn_g,
                tv_critic_slots=4,
                tv_critic_cap=512,
                tv_batch_size=32,
                tv_min_fill=32,
                tv_critic_weight=1.0,
                tv_critic_passes=1,
                tv_uniform_train=True,
                tv_c_train=0.40,
                tv_p_calib=0.40,
                fork_max_count=0,
                critic_replay_gens=0,
                league_table_mix=(0.60, 0.25, 0.05, 0.10),
                league_rotate_gens=1,
            )
            st_f = make_initial_train_state(
                ap,
                qp,
                a_cfg,
                q_cfg,
                seed=6410 + crn_g,
                device=dev,
                use_muon=False,
                opt_mode="adamw",
            )
            st_r = make_initial_train_state(
                ap,
                qp,
                a_cfg,
                q_cfg,
                seed=6410 + crn_g,
                device=dev,
                use_muon=False,
                opt_mode="adamw",
            )
            tr_f = Hydra3TpuTrainer(
                a_cfg, q_cfg, rl_cfg, pack_steps=K, device=dev, seed=6415, auto_warmup_compile=False
            )
            tr_r = Hydra3TpuTrainer(
                a_cfg, q_cfg, rl_cfg, pack_steps=K, device=dev, seed=6415, auto_warmup_compile=False
            )
            try:
                pool_f = mext.MahCuTpuPool(
                    assets_dir,
                    batch_per_cohort=Bc,
                    num_cohorts=C,
                    num_threads=2,
                    seed=6420 + crn_g,
                    wire_version=wire_v,
                    crn_group=crn_g,
                )
                pool_r = mext.MahCuTpuPool(
                    assets_dir,
                    batch_per_cohort=Bc,
                    num_cohorts=C,
                    num_threads=2,
                    seed=6420 + crn_g,
                    wire_version=wire_v,
                    crn_group=crn_g,
                )
                _prep_south4_pool(
                    pool_f,
                    num_cohorts=C,
                    batch_per_cohort=Bc,
                    seed_base=64200 + crn_g * 997,
                    warmup_steps=72,
                )
                _prep_south4_pool(
                    pool_r,
                    num_cohorts=C,
                    batch_per_cohort=Bc,
                    seed_base=64200 + crn_g * 997,
                    warmup_steps=72,
                )
                pack_f_tot = 0.0
                pack_r_tot = 0.0
                hanchans_tot = 0.0
                for gen_i in (1, 2):
                    league_cur = opps_4[:3] if gen_i == 1 else opps_4
                    os.environ["HYDRA3_DISABLE_1BARRIER_STEP_PACK"] = "0"
                    st_f, m_f = tr_f.run_generation(st_f, pool_f, gen=gen_i, league_pool=league_cur)
                    os.environ["HYDRA3_DISABLE_1BARRIER_STEP_PACK"] = "1"
                    st_r, m_r = tr_r.run_generation(st_r, pool_r, gen=gen_i, league_pool=league_cur)

                    assert tr_f._last_gen_used_1barrier_3opp_step_pack is True, (
                        f"[crn={crn_g} gen={gen_i}] expected 1-barrier 3-opp active"
                    )
                    assert tr_f._last_gen_used_1barrier_step_pack is True
                    assert tr_r._last_gen_used_1barrier_3opp_step_pack is False, (
                        f"[crn={crn_g} gen={gen_i}] HYDRA3_DISABLE_1BARRIER_STEP_PACK=1 ignored"
                    )
                    assert tr_r._last_gen_used_1barrier_step_pack is False
                    assert m_f["nonfinite"] == 0.0 and m_r["nonfinite"] == 0.0
                    assert m_f["hanchans_done"] == m_r["hanchans_done"]
                    assert m_f["ev_trunc_rate"] == m_r["ev_trunc_rate"]
                    hanchans_tot += m_f["hanchans_done"]
                    pack_f_tot += m_f["roll_host_pack_cpp_ms"]
                    pack_r_tot += m_r["roll_host_pack_cpp_ms"]
                    for k_stat in (
                        "hero_riichi_rate",
                        "hero_call_rate",
                        "hero_dama_win_share",
                        "hero_dealin_per_kyoku",
                    ):
                        assert m_f[k_stat] == m_r[k_stat], (
                            f"[crn={crn_g} gen={gen_i}] {k_stat}: {m_f[k_stat]} != {m_r[k_stat]}"
                        )

                    actor_diff = max(
                        float(jnp.max(jnp.abs(st_f.actor[k] - st_r.actor[k]))) for k in st_f.actor
                    )
                    privq_diff = max(
                        float(jnp.max(jnp.abs(st_f.privq[k] - st_r.privq[k]))) for k in st_f.privq
                    )
                    assert actor_diff == 0.0, (
                        f"[crn={crn_g} gen={gen_i}] 3-opp 1-barrier actor diff={actor_diff}"
                    )
                    assert privq_diff == 0.0, (
                        f"[crn={crn_g} gen={gen_i}] 3-opp 1-barrier privq diff={privq_diff}"
                    )
                    assert tr_f._seat_opp_slot is not None and tr_r._seat_opp_slot is not None
                    assert tr_f._seat_hero_mask is not None and tr_r._seat_hero_mask is not None
                    for c_i in range(C):
                        assert np.array_equal(tr_f._seat_opp_slot[c_i], tr_r._seat_opp_slot[c_i])
                        assert np.array_equal(tr_f._seat_hero_mask[c_i], tr_r._seat_hero_mask[c_i])
                    assert tr_f._tv_ring is not None and tr_r._tv_ring is not None
                    _assert_tv_rings_bit_exact(
                        tr_f._tv_ring, tr_r._tv_ring, tag=f"w64_3opp_crn={crn_g}_g{gen_i}"
                    )
                assert hanchans_tot > 0.0, f"[crn={crn_g}] Expected South-4 hanchans_done > 0"
                assert pack_f_tot < pack_r_tot, (
                    f"[crn={crn_g}] Expected 1-barrier pack_ms ({pack_f_tot:.2f}) < "
                    f"2-barrier ({pack_r_tot:.2f})"
                )
                print(
                    f"  [PASS-a] 3-opp 1-barrier parity crn={crn_g} "
                    f"(hanchans={int(hanchans_tot)}, actor_diff=0.00e+00, privq_diff=0.00e+00, "
                    f"pack_ms={pack_f_tot:.2f} vs {pack_r_tot:.2f} "
                    f"[{pack_r_tot / max(pack_f_tot, 1e-6):.2f}x])"
                )
            finally:
                tr_f.close()
                tr_r.close()
    finally:
        if prev_disable_env is None:
            os.environ.pop("HYDRA3_DISABLE_1BARRIER_STEP_PACK", None)
        else:
            os.environ["HYDRA3_DISABLE_1BARRIER_STEP_PACK"] = prev_disable_env

    # (b) Hit #1 roll_launch_seq launch-order invariant under decoupled _h2d_exec vs _raw_h2d_exec
    rl_gate = V72RlConfig(
        gens=1,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.04,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.60, 0.25, 0.05, 0.10),
    )
    st_g = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=6430, device=dev, use_muon=False, opt_mode="adamw"
    )
    tr_g = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_gate, pack_steps=K, device=dev, seed=6431, auto_warmup_compile=False
    )
    assert tr_g._h2d_exec is not None and tr_g._raw_h2d_exec is not None
    orig_h2d_g = tr_g._h2d_exec
    orig_raw_g = tr_g._raw_h2d_exec
    orig_get_pq = tr_g._get_pipe_privq_group_fn
    orig_get_ema = tr_g._get_pipe_actor_ema_group_fn
    pipe_req_seqs: list[int] = []
    pipe_arrived_early = 0
    pipe_exec_checks: list[tuple[str, int, int]] = []
    cur_req_seq_box: list[int] = [0]

    class _SlowH2dSpy:
        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            nm = getattr(fn, "__name__", "")

            def _delayed() -> Any:
                if nm == "_h2d_and_dispatch":
                    time.sleep(0.004)
                return fn(*args, **kwargs)

            return orig_h2d_g.submit(_delayed)

        def shutdown(self, wait: bool = True) -> None:
            orig_h2d_g.shutdown(wait=wait)

    class _SeqCheckRawSpy:
        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            nm = getattr(fn, "__name__", "")
            if nm == "_run_pipe_task" and len(args) >= 8:
                req_seq = int(args[7])
                pipe_req_seqs.append(req_seq)

                def _run_checked() -> Any:
                    nonlocal pipe_arrived_early
                    with tr_g._roll_seq_lock:
                        if tr_g._roll_launched_seq < req_seq:
                            pipe_arrived_early += 1
                    cur_req_seq_box[0] = req_seq
                    return fn(*args, **kwargs)

                return orig_raw_g.submit(_run_checked)
            return orig_raw_g.submit(fn, *args, **kwargs)

        def shutdown(self, wait: bool = True) -> None:
            orig_raw_g.shutdown(wait=wait)

    def _wrap_pipe_fn(tag: str, orig_getter: Any) -> Any:
        def _getter(*ga: Any, **gk: Any) -> Any:
            inner = orig_getter(*ga, **gk)

            def _wrapped(*fa: Any, **fk: Any) -> Any:
                with tr_g._roll_seq_lock:
                    launched_now = int(tr_g._roll_launched_seq)
                pipe_exec_checks.append((tag, cur_req_seq_box[0], launched_now))
                return inner(*fa, **fk)

            return _wrapped

        return _getter

    tr_g._h2d_exec = _SlowH2dSpy()  # type: ignore[assignment]
    tr_g._raw_h2d_exec = _SeqCheckRawSpy()  # type: ignore[assignment]
    tr_g._get_pipe_privq_group_fn = _wrap_pipe_fn("privq", orig_get_pq)  # type: ignore[method-assign]
    tr_g._get_pipe_actor_ema_group_fn = _wrap_pipe_fn("actor_ema", orig_get_ema)  # type: ignore[method-assign]
    pool_g = mext.MahCuTpuPool(
        assets_dir,
        batch_per_cohort=Bc,
        num_cohorts=C,
        num_threads=2,
        seed=6432,
        wire_version=wire_v,
    )
    try:
        _, m_g = tr_g.run_generation(st_g, pool_g, gen=1, league_pool=opps_4[:3])
        assert m_g["nonfinite"] == 0.0
        assert tr_g._last_gen_used_1barrier_3opp_step_pack is True
        assert tr_g._last_gen_used_pipelined_sweep is True
        assert len(pipe_req_seqs) == 2 * ((C * T) // 4)
        assert all(s > 0 for s in pipe_req_seqs), f"Expected req_seq > 0, got {pipe_req_seqs}"
        assert len(pipe_exec_checks) == len(pipe_req_seqs)
        assert pipe_arrived_early > 0, (
            "Expected _raw_h2d_exec to race ahead of delayed _h2d_exec at least once"
        )
        for tag, req_s, launched_s in pipe_exec_checks:
            assert launched_s >= req_s, (
                f"Hit #1 violation on {tag}: pipe_fn ran at launched_seq={launched_s} < req_seq={req_s}"
            )
        assert tr_g._roll_launched_seq >= tr_g._roll_submitted_seq > 0
        print(
            f"  [PASS-b] roll_launch_seq gate ({len(pipe_exec_checks)} pipe calls, "
            f"early_arrivals_gated={pipe_arrived_early}, max_seq={tr_g._roll_submitted_seq})"
        )
    finally:
        tr_g._h2d_exec = orig_h2d_g
        tr_g._raw_h2d_exec = orig_raw_g
        tr_g.close()

    # (c) set_rollout_spin_us reset invariant on normal completion AND mid-rollout exception
    class _SpinTracePoolProxy:
        def __init__(self, inner: Any, *, fail_after_steps: int | None = None) -> None:
            self._inner = inner
            self._fail_after_steps = fail_after_steps
            self.spin_calls: list[int] = []
            self.spin_seen_during_step: list[int] = []
            self._step_cnt = 0

        def set_rollout_spin_us(self, us: int) -> None:
            self.spin_calls.append(int(us))
            self._inner.set_rollout_spin_us(us)

        def step_encode_and_pack_flat_3opp_split(self, *args: Any, **kwargs: Any) -> Any:
            self.spin_seen_during_step.append(int(self._inner.rollout_spin_us))
            self._step_cnt += 1
            if self._fail_after_steps is not None and self._step_cnt >= self._fail_after_steps:
                raise RuntimeError("wave64_expected_spin_exc")
            return self._inner.step_encode_and_pack_flat_3opp_split(*args, **kwargs)

        def step_and_encode(self, *args: Any, **kwargs: Any) -> Any:
            self.spin_seen_during_step.append(int(self._inner.rollout_spin_us))
            self._step_cnt += 1
            if self._fail_after_steps is not None and self._step_cnt >= self._fail_after_steps:
                raise RuntimeError("wave64_expected_spin_exc")
            return self._inner.step_and_encode(*args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    prev_spin_env = os.environ.get("HYDRA3_ROLLOUT_SPIN_US")
    os.environ["HYDRA3_ROLLOUT_SPIN_US"] = "250"
    try:
        pool_sp_ok = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=6440,
            wire_version=wire_v,
        )
        proxy_ok = _SpinTracePoolProxy(pool_sp_ok)
        tr_sp = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_gate, pack_steps=K, device=dev, seed=6441, auto_warmup_compile=False
        )
        try:
            st_sp = make_initial_train_state(
                ap, qp, a_cfg, q_cfg, seed=6442, device=dev, use_muon=False, opt_mode="adamw"
            )
            st_sp, _ = tr_sp.run_generation(st_sp, proxy_ok, gen=1, league_pool=opps_4[:3])
            assert 250 in proxy_ok.spin_calls and proxy_ok.spin_calls[-1] == 0
            assert 250 in proxy_ok.spin_seen_during_step
            assert int(pool_sp_ok.rollout_spin_us) == 0

            pool_sp_err = mext.MahCuTpuPool(
                assets_dir,
                batch_per_cohort=Bc,
                num_cohorts=C,
                num_threads=2,
                seed=6443,
                wire_version=wire_v,
            )
            proxy_err = _SpinTracePoolProxy(pool_sp_err, fail_after_steps=2)
            _reset_trainer_rng_counters(tr_sp, C)
            raised_spin = False
            try:
                tr_sp.run_generation(st_sp, proxy_err, gen=1, league_pool=opps_4[:3])
            except RuntimeError as exc:
                assert "wave64_expected_spin_exc" in str(exc)
                raised_spin = True
            assert raised_spin, "Expected injected rollout exception to propagate"
            assert 250 in proxy_err.spin_calls and proxy_err.spin_calls[-1] == 0
            assert int(pool_sp_err.rollout_spin_us) == 0
            assert tr_sp._roll_aborted is True
            print("  [PASS-c] set_rollout_spin_us reset invariant (normal + exception -> 0)")
        finally:
            tr_sp.close()
    finally:
        if prev_spin_env is None:
            os.environ.pop("HYDRA3_ROLLOUT_SPIN_US", None)
        else:
            os.environ["HYDRA3_ROLLOUT_SPIN_US"] = prev_spin_env

    # (d) trainer.close() + TvHostRingBridge.unbind() idempotency check
    rl_close = V72RlConfig(
        **{
            **rl_gate.__dict__,
            "tv_critic_slots": 4,
            "tv_critic_cap": 256,
            "tv_batch_size": 16,
            "tv_min_fill": 16,
            "tv_uniform_train": True,
        }
    )
    tr_cl = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_close, pack_steps=K, device=dev, seed=6450, auto_warmup_compile=False
    )
    assert tr_cl._tv_ring is not None
    bridge = tr_cl._tv_ring._cpp_bridge
    assert bridge is not None
    assert bridge.is_pool_bound is True and bridge.is_rings_bound is True
    tr_cl.close()
    assert tr_cl._h2d_exec is None
    assert tr_cl._raw_h2d_exec is None
    assert tr_cl._stage_worker is None
    assert tr_cl._tv_worker is None
    assert tr_cl._tv_ring._cpp_bridge is None
    assert bridge.is_pool_bound is False and bridge.is_rings_bound is False
    # Idempotent repeated close() / unbind() calls must never raise
    tr_cl.close()
    tr_cl._tv_ring.close()
    tr_cl._tv_ring.unbind()
    bridge.unbind()
    bridge.unbind()
    assert bridge.is_pool_bound is False and bridge.is_rings_bound is False
    print("  [PASS-d] trainer.close() + TvHostRingBridge.unbind() idempotency OK")
    print("[PASS] test_i_wave64_pass4_sol_3opp_1barrier_and_launch_gate")
