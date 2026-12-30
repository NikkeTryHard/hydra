from __future__ import annotations

from ._h3_w144c_common import (
    _ASSETS_DIR,
    Any,
    Hydra3TpuTrainer,
    Iterator,
    TerminalVerifiedRing,
    V72ModelConfig,
    V72RlConfig,
    _FastSerialWorker,
    _flat_raw_k_split_bounds,
    _flat_slice_span,
    _flat_slice_start,
    _flat_total_words,
    _make_lean_raw1_slices,
    contextlib,
    init_model_params,
    jax,
    make_initial_train_state,
    mext,
    np,
    os,
)


@contextlib.contextmanager
def _env_override(**updates: str | None) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, prev in old.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _tiny_cfgs(*, wire_version: int = 8) -> tuple[V72ModelConfig, V72ModelConfig]:
    a_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=wire_version,
        readout_mode="edit_scorer",
        enable_event_gru=False,
        is_priv_qcritic=False,
    )
    q_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=wire_version,
        readout_mode="edit_scorer",
        enable_event_gru=False,
        is_priv_qcritic=True,
    )
    return a_cfg, q_cfg


def _make_pool(
    C: int,
    Bc: int,
    *,
    seed: int = 123,
    wire_version: int = 8,
    packed_tok_pub: bool = False,
) -> Any:
    pool = mext.MahCuTpuPool(
        _ASSETS_DIR,
        Bc,
        C,
        2,
        seed,
        crn_group=4,
        wire_version=wire_version,
        packed_tok_pub=packed_tok_pub,
    )
    for c in range(C):
        pool.reset_cohort(c, True)
    return pool


def _max_tree_abs_diff(tree_a: Any, tree_b: Any) -> float:
    la = jax.tree.leaves(tree_a)
    lb = jax.tree.leaves(tree_b)
    assert len(la) == len(lb)
    return max(
        (
            float(np.max(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32))))
            for a, b in zip(la, lb)
        ),
        default=0.0,
    )


class _ReadOnlyRaw1PoolProxy:
    """Thin proxy exposing read-only `raw1_u32` so lean raw1 relocation stays disabled for A/B parity."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def views(self, cohort: int) -> dict[str, Any]:
        v = dict(self._inner.views(cohort))
        ro = v["raw1_u32"].view()
        ro.setflags(write=False)
        v["raw1_u32"] = ro
        return v

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _FinalTickTerminalPoolProxy:
    """Proxy wrapping a real `MahCuTpuPool` to trigger deterministic terminal rows on the final tick."""

    def __init__(self, inner: Any, *, trigger_step: int) -> None:
        self._inner = inner
        self._trigger_step = int(trigger_step)
        self._step_cnt: dict[int, int] = {}

    def step_and_encode(self, cohort: int, *args: Any, **kwargs: Any) -> Any:
        res = self._inner.step_and_encode(cohort, *args, **kwargs)
        c_i = int(cohort)
        self._step_cnt[c_i] = self._step_cnt.get(c_i, 0) + 1
        if self._step_cnt[c_i] == self._trigger_step:
            v = self._inner.views(c_i)
            td = v["term_done"]
            rk4 = v["term_rank4"]
            # Non-heldout training lanes (`(gl >> 2) & 7 != 0` -> lanes 4..7)
            td[4:8] = True
            rk4[4:8] = np.array([0, 1, 2, 3], dtype=rk4.dtype)
            if "step_stats_ext_u32" in v:
                v["step_stats_ext_u32"][9] = max(int(v["step_stats_ext_u32"][9]), 4)
            elif "step_stats_u32" in v:
                v["step_stats_u32"][9] = max(int(v["step_stats_u32"][9]), 4)
        return res

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _reset_trainer_gen_state(tr: Hydra3TpuTrainer, c_cnt: int) -> None:
    tr._seat_hero_mask = None
    tr._seat_opp_slot = None
    tr._league_rng = np.random.default_rng(tr.seed + 31337)
    tr._league_was_active = False
    tr._cohort_palette = [(0, 0, 0) for _ in range(c_cnt)]
    tr._cohort_cur_opp_slot = [0] * c_cnt
    tr._crn_loo_beta_lag = 0.0
    tr._ema_crn_num = 0.0
    tr._ema_crn_den = 0.0
    tr._ema_crn_inited = False
    tr._cstar_cat_np = np.ones((4,), dtype=np.float32)
    tr._ema_cstar_num = np.zeros((4,), dtype=np.float64)
    tr._ema_cstar_den = np.zeros((4,), dtype=np.float64)
    tr._ema_cstar_has = np.zeros((4,), dtype=np.bool_)
    tr._ema_cstar_inited = False
    tr.actor_opt_steps = 0
    tr.critic_opt_steps = 0
    tr.tv_opt_steps = 0
    tr.total_decisions = 0
    tr.hanchans_total = 0
    tr.kyokus_total = 0


def test_1_async_tv_worker_ordering_exceptions_and_parity() -> None:
    """Verify async `_tv_worker` FIFO ordering, exception propagation, & 0-bit TV capture parity."""
    worker = _FastSerialWorker(name="test_w144c_tv")
    try:
        events: list[str] = []

        def _rec(tag: str) -> str:
            events.append(tag)
            return tag

        def _boom() -> None:
            events.append("boom")
            raise RuntimeError("synthetic tv failure")

        f0 = worker.submit(_rec, "cap0")
        f1 = worker.submit(_rec, "com0")
        f_err = worker.submit(_boom)
        f2 = worker.submit(_rec, "cap1")
        assert f0.result() == "cap0"
        assert f1.result() == "com0"
        raised = False
        try:
            f_err.result()
        except RuntimeError as exc:
            assert "synthetic tv failure" in str(exc)
            raised = True
        assert raised, "expected RuntimeError to propagate from _FastSerialWorker"
        assert f2.result() == "cap1"
        assert events == ["cap0", "com0", "boom", "cap1"]
    finally:
        worker.shutdown(wait=True)

    # Exact 0-bit parity on real MahCuTpuPool (both standard and multi-utility)
    C, Bc = 2, 64
    u4 = np.array([1.0, 0.3, -0.3, -1.0], dtype=np.float32)
    mu_tbl = np.array(
        [[1.0, 0.3, -0.3, -1.0], [1.5, 0.5, -0.5, -1.5]],
        dtype=np.float32,
    )
    for use_mu in (False, True):
        pool_sync = _make_pool(C, Bc, seed=404, wire_version=8)
        pool_async = _make_pool(C, Bc, seed=404, wire_version=8)
        ring_sync = TerminalVerifiedRing(
            C,
            Bc,
            u4,
            capacity=1024,
            unif_eval_cap=256,
            seed=909,
            p_calib=0.15,
            c_tv=0.12,
            crn_group=4,
            wire_version=8,
            multi_utility=use_mu,
            uniform_train=True,
        )
        ring_async = TerminalVerifiedRing(
            C,
            Bc,
            u4,
            capacity=1024,
            unif_eval_cap=256,
            seed=909,
            p_calib=0.15,
            c_tv=0.12,
            crn_group=4,
            wire_version=8,
            multi_utility=use_mu,
            uniform_train=True,
        )
        tv_worker = _FastSerialWorker(name="test_w144c_tv_parity")
        rng_step = np.random.default_rng(77)
        prof_c = [rng_step.integers(0, 2, size=(Bc, 4), dtype=np.int32) for _ in range(C)]
        commit_futs: list[Any] = []
        sync_verified = 0
        try:
            for t in range(16):
                for c in range(C):
                    v_s = pool_sync.views(c)
                    v_a = pool_async.views(c)
                    lcs = np.asarray(v_s["legal_counts"], dtype=np.int32)
                    ch = (rng_step.integers(0, 32, size=(Bc,), dtype=np.int32)) % np.maximum(lcs, 1)
                    hm = (rng_step.random(Bc) < 0.75) if (t % 2 == 0) else None
                    prof_arg = prof_c[c] if use_mu else None
                    mu_arg = mu_tbl if use_mu else None

                    ring_sync.capture_uniform_cpp_into(
                        pool_sync,
                        c,
                        ch,
                        hero_mask=hm,
                        u4_seat_prof_c=prof_arg,
                        mu_u4_table=mu_arg,
                    )
                    cap_fut = ring_async.submit_capture_uniform_cpp_into(
                        tv_worker,
                        pool_async,
                        c,
                        ch,
                        hero_mask=hm,
                        u4_seat_prof_c=prof_arg,
                        mu_u4_table=mu_arg,
                    )
                    aid_s = v_s["cand_action_id_bk"][np.arange(Bc), ch].astype(np.int32)
                    aid_a = v_a["cand_action_id_bk"][np.arange(Bc), ch].astype(np.int32)
                    assert np.array_equal(aid_s, aid_a)
                    cap_fut.result()

                    pool_sync.step_and_encode(c, aid_s, True, True, skip_compact=True)
                    pool_async.step_and_encode(c, aid_a, True, True, skip_compact=True)

                    td = np.asarray(pool_sync.views(c)["term_done"], dtype=np.bool_).copy()
                    rk4 = np.asarray(pool_sync.views(c)["term_rank4"], dtype=np.int8).copy()
                    if t in (5, 11, 15):
                        td[::4] = True
                        rk4[::4] = np.array([0, 1, 2, 3], dtype=np.int8)
                    if bool(np.any(td)):
                        sync_verified += ring_sync.commit_terminals(c, td, rk4)
                        commit_futs.append(
                            tv_worker.submit(ring_async.commit_terminals, c, td, rk4)
                        )
                        if use_mu:
                            done_idx = np.flatnonzero(td)
                            prof_c[c][done_idx] = rng_step.integers(
                                0, 2, size=(int(done_idx.size), 4), dtype=np.int32
                            )

            async_verified = sum(int(f.result()) for f in commit_futs)
            assert async_verified == sync_verified > 0
            assert ring_async.v_fill == ring_sync.v_fill > 0
            assert ring_async.v_ptr == ring_sync.v_ptr
            assert ring_async.u_fill == ring_sync.u_fill > 0
            assert ring_async.u_ptr == ring_sync.u_ptr
            assert ring_async.verified_total == ring_sync.verified_total
            vf = ring_sync.v_fill
            uf = ring_sync.u_fill
            assert np.array_equal(ring_async.v_tok_pub[:vf], ring_sync.v_tok_pub[:vf])
            assert np.array_equal(ring_async.v_priv_ex[:vf], ring_sync.v_priv_ex[:vf])
            assert np.array_equal(ring_async.v_events[:vf], ring_sync.v_events[:vf])
            assert np.array_equal(ring_async.v_ev_lens[:vf], ring_sync.v_ev_lens[:vf])
            assert np.array_equal(ring_async.v_ch_desc[:vf], ring_sync.v_ch_desc[:vf])
            assert np.array_equal(ring_async.v_ret[:vf], ring_sync.v_ret[:vf])
            assert np.array_equal(ring_async.v_rk4[:vf], ring_sync.v_rk4[:vf])
            assert ring_async.v_tok_ext is not None and ring_sync.v_tok_ext is not None
            assert np.array_equal(ring_async.v_tok_ext[:vf], ring_sync.v_tok_ext[:vf])
            assert np.array_equal(ring_async.u_tok_pub[:uf], ring_sync.u_tok_pub[:uf])
            assert np.array_equal(ring_async.u_ret[:uf], ring_sync.u_ret[:uf])
            assert np.array_equal(ring_async.u_rk4[:uf], ring_sync.u_rk4[:uf])
            if use_mu:
                assert ring_async.v_u4_act is not None and ring_sync.v_u4_act is not None
                assert np.array_equal(ring_async.v_u4_act[:vf], ring_sync.v_u4_act[:vf])
        finally:
            tv_worker.shutdown(wait=True)
            ring_sync.close()
            ring_async.close()
    print("[PASS] test_1_async_tv_worker_ordering_exceptions_and_parity")


def test_2_lean_raw1_selfplay_slice_bounds_and_e2e_parity() -> None:
    """Verify lean `raw1_selfplay` drops 196 B/lane of dead b1/b2 while keeping actor_seat & 0-bit parity."""
    for wv in (6, 7, 8):
        for Bc in (64, 128, 256):
            raw1_slices = mext.flat_raw_k_slices(1, Bc, wv)
            can_split_orig, _, _, _, _, s_tail_orig = _flat_raw_k_split_bounds(raw1_slices, Bc)
            assert can_split_orig
            orig_total = _flat_total_words(raw1_slices)
            orig_seat_s = _flat_slice_start(raw1_slices, "actor_seat")
            orig_seat_span = _flat_slice_span(raw1_slices, "actor_seat")

            (
                can_lean,
                lean_slices,
                lean_end,
                ret_orig_seat_s,
                lean_seat_s,
                seat_span,
            ) = _make_lean_raw1_slices(raw1_slices, Bc)
            assert can_lean
            assert ret_orig_seat_s == orig_seat_s
            assert seat_span == orig_seat_span >= Bc
            assert lean_end <= orig_seat_s, (
                "relocated actor_seat must never overlap host actor_seat"
            )
            assert _flat_total_words(lean_slices) == lean_end
            assert _flat_slice_start(lean_slices, "actor_seat") == lean_seat_s
            assert _flat_slice_span(lean_slices, "actor_seat") == seat_span
            for dead_k in ("b1_cd1_u8", "b2_wait_u32", "b2_danger_u32"):
                assert lean_slices[dead_k] == (lean_end, lean_end)
            for live_k in (
                "tok_pub_pad128_u16",
                "priv_extra_u16",
                "events_u32",
                "event_lens",
                "desc_bk",
                "legal_counts",
            ):
                assert lean_slices[live_k] == raw1_slices[live_k]
            can_split_lean, _, _, _, _, s_tail_lean = _flat_raw_k_split_bounds(lean_slices, Bc)
            assert can_split_lean and s_tail_lean == s_tail_orig
            expected_dead_words = (
                _flat_slice_span(raw1_slices, "b1_cd1_u8")
                + _flat_slice_span(raw1_slices, "b2_wait_u32")
                + _flat_slice_span(raw1_slices, "b2_danger_u32")
            )
            assert orig_total - lean_end == expected_dead_words
            saved_bytes_per_lane = ((orig_total - lean_end) * 4) / float(Bc)
            assert saved_bytes_per_lane >= 196.0 - 1e-6
            if Bc % 128 == 0:
                assert abs(saved_bytes_per_lane - 196.0) < 1e-6

    # Safety guard: if actor_seat sits BEFORE b1/b2, never corrupt layout
    bad_slices = dict(mext.flat_raw_k_slices(1, 64, 8))
    bad_slices["actor_seat"] = (
        _flat_slice_start(bad_slices, "legal_counts"),
        _flat_slice_start(bad_slices, "legal_counts") + 64,
    )
    ok_bad, out_bad, _, _, _, _ = _make_lean_raw1_slices(bad_slices, 64)
    assert not ok_bad
    assert out_bad == bad_slices

    # End-to-end pure self-play `raw1_selfplay` + async TV 0-bit parity on real MahCuTpuPool
    C, Bc, T, K = 2, 64, 8, 4
    a_cfg, q_cfg = _tiny_cfgs(wire_version=8)
    rl_cfg = V72RlConfig(
        num_cohorts=C,
        batch_per_cohort=Bc,
        horizon=T,
        ppo_epochs=1,
        num_minibatches=2,
        critic_epochs=1,
        critic_warmup_gens=0,
        critic_replay_gens=0,
        frozen_league_frac=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        kl_ema_beta=0.02,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        adaptive_dr_cstar=False,
        tv_critic_slots=4,
        tv_critic_cap=256,
        tv_batch_size=32,
        tv_min_fill=32,
        tv_c_train=0.10,
        tv_p_calib=0.10,
        tv_uniform_train=True,
        fork_max_count=0,
        aivat_in_rl=False,
        crn_group=4,
        use_q_boost=False,
    )
    actor_p = init_model_params(a_cfg, seed=11)
    privq_p = init_model_params(q_cfg, seed=22)
    st_lean = make_initial_train_state(actor_p, privq_p, a_cfg, q_cfg, seed=7)
    st_ref = make_initial_train_state(actor_p, privq_p, a_cfg, q_cfg, seed=7)

    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=K, seed=7, auto_warmup_compile=False)
    assert isinstance(tr._tv_worker, _FastSerialWorker)
    pool_lean = _make_pool(C, Bc, seed=555, wire_version=8)
    pool_ref = _ReadOnlyRaw1PoolProxy(_make_pool(C, Bc, seed=555, wire_version=8))
    try:
        st_lean_out, m_lean = tr.run_generation(st_lean, pool_lean, gen=1)
        assert tr._last_gen_used_lean_raw1 is True
        assert tr._last_gen_used_pipelined_sweep is True
        assert tr._last_gen_used_cpp_tv_uniform_into is True
        lean_v_fill = tr._tv_ring.v_fill if tr._tv_ring is not None else 0

        _reset_trainer_gen_state(tr, C)
        assert tr._tv_ring is not None
        tr._tv_worker.shutdown(wait=True)
        tr._tv_worker = None
        tr._tv_ring.close()
        tr._tv_ring = TerminalVerifiedRing(
            C,
            Bc,
            tr.u4_np,
            slots_per_lane=rl_cfg.tv_critic_slots,
            capacity=rl_cfg.tv_critic_cap,
            seed=tr.seed + 77,
            p_calib=rl_cfg.tv_p_calib,
            c_tv=rl_cfg.tv_c_train,
            crn_group=rl_cfg.crn_group,
            wire_version=tr._wire_version,
            multi_utility=tr._use_multi_utility,
            uniform_train=True,
        )
        st_ref_out, m_ref = tr.run_generation(st_ref, pool_ref, gen=1)
        assert tr._last_gen_used_lean_raw1 is False
        assert tr._last_gen_used_pipelined_sweep is True
        assert tr._tv_ring.v_fill == lean_v_fill
        assert _max_tree_abs_diff(st_lean_out.actor, st_ref_out.actor) == 0.0
        assert _max_tree_abs_diff(st_lean_out.privq, st_ref_out.privq) == 0.0
        assert _max_tree_abs_diff(st_lean_out.actor_ema, st_ref_out.actor_ema) == 0.0
        assert m_lean["tv_verified_gen"] == m_ref["tv_verified_gen"]
        for c in range(C):
            assert np.array_equal(
                pool_lean.views(c)["actor_seat"], pool_ref._inner.views(c)["actor_seat"]
            )
    finally:
        tr.close()
    print("[PASS] test_2_lean_raw1_selfplay_slice_bounds_and_e2e_parity")
