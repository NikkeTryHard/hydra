from __future__ import annotations

try:
    from _wave57_sol_parity_common import (
        PUBLIC_WIRE_WIDTH,
        Any,
        Hydra3TpuTrainer,
        ThreadPoolExecutor,
        V72RlConfig,
        _fast_cfgs,
        _FastSerialWorker,
        _put_one,
        _put_tuple,
        _reset_trainer_rng_counters,
        _SlotFuture,
        _StampedFlatRawKPool,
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
        PUBLIC_WIRE_WIDTH,
        Any,
        Hydra3TpuTrainer,
        ThreadPoolExecutor,
        V72RlConfig,
        _fast_cfgs,
        _FastSerialWorker,
        _put_one,
        _put_tuple,
        _reset_trainer_rng_counters,
        _SlotFuture,
        _StampedFlatRawKPool,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        os,
        time,
    )


def test_a_fast_serial_worker() -> None:
    """Verify _FastSerialWorker FIFO order, result, exception propagation, & throughput vs TPE."""
    w = _FastSerialWorker(name="test_w57")
    try:
        order: list[int] = []

        def _append(i: int, scale: int = 1) -> int:
            order.append(i)
            return i * scale

        futs = [w.submit(_append, i, scale=3) for i in range(64)]
        assert all(isinstance(f, _SlotFuture) for f in futs)
        vals = [f.result() for f in futs]
        assert order == list(range(64)), f"Out-of-order FIFO execution: {order[:10]}"
        assert vals == [i * 3 for i in range(64)]
        assert all(f.done() for f in futs)

        def _boom() -> None:
            raise ValueError("wave57_expected_err")

        f_err = w.submit(_boom)
        raised = False
        try:
            f_err.result()
        except ValueError as exc:
            assert "wave57_expected_err" in str(exc)
            raised = True
        assert raised, "_SlotFuture did not propagate exception"
        # Worker must survive exceptions cleanly for subsequent jobs.
        assert w.submit(lambda x: x + 1, 41).result() == 42

        # Microbenchmark vs ThreadPoolExecutor(max_workers=1) on 2,048 rollout-shaped roundtrips.
        n_iters = 2048

        def _noop(x: int) -> int:
            return x

        t0 = time.perf_counter()
        for i in range(n_iters):
            w.submit(_noop, i).result()
        t_fast = (time.perf_counter() - t0) * 1000.0

        tpe = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ref_tpe")
        try:
            t1 = time.perf_counter()
            for i in range(n_iters):
                tpe.submit(_noop, i).result()
            t_tpe = (time.perf_counter() - t1) * 1000.0
        finally:
            tpe.shutdown(wait=True)
    finally:
        w.shutdown(wait=True)
        w.shutdown(wait=True)  # idempotent shutdown check

    raised_closed = False
    try:
        w.submit(lambda: 1)
    except RuntimeError:
        raised_closed = True
    assert raised_closed, "Expected RuntimeError submitting after shutdown"
    print(
        "[PASS] test_a_fast_serial_worker "
        f"(2048 roundtrips: FastSerialWorker={t_fast:.2f} ms vs TPE={t_tpe:.2f} ms, "
        f"{t_tpe / max(t_fast, 1e-6):.2f}x)"
    )


def test_b_batched_device_put_parity_and_safety() -> None:
    """Verify cached xc.batched_device_put vs jax.device_put exact parity & CPU no-alias safety."""
    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    bf16 = np.dtype(jnp.bfloat16)
    rng = np.random.default_rng(5702)

    raw_items: tuple[Any, ...] = (
        rng.standard_normal((16, 39, 128)).astype(bf16),
        rng.integers(0, 1 << 30, size=(2048,), dtype=np.uint32),
        rng.integers(-128, 127, size=(16, 32, 16), dtype=np.int8),
        rng.integers(0, 2, size=(128,), dtype=np.uint8).astype(np.bool_),
        np.int32(17),
        np.float32(0.125),
        rng.standard_normal((8, 16)).astype(np.float32)[:, ::2],  # non-contiguous slice
        np.float64(3.25),  # non-canonical f64 fallback when x64=False
        None,
    )

    for target_dev in (dev, sh):
        got_tup = _put_tuple(raw_items, target_dev, is_cpu=True)
        ref_tup = jax.device_put(raw_items, target_dev)
        assert len(got_tup) == len(ref_tup)
        for idx, (g, r) in enumerate(zip(got_tup, ref_tup, strict=True)):
            if r is None:
                assert g is None
            else:
                assert g.shape == r.shape and g.dtype == r.dtype, (
                    f"item {idx} shape/dtype mismatch: {g.shape}/{g.dtype} vs {r.shape}/{r.dtype}"
                )
                assert np.array_equal(np.asarray(g), np.asarray(r)), f"item {idx} value mismatch"

    # Explicit _put_one check on BF16 view of uint16 + 4 KiB-aligned CPU buffer mutation isolation!
    raw_u8 = np.zeros(8192 + 4096, dtype=np.uint8)
    off = (-raw_u8.ctypes.data) % 4096
    aligned_u16 = raw_u8[off : off + 8192].view(np.uint16).reshape(32, 128)
    aligned_u16[:] = np.arange(32 * 128, dtype=np.uint16).reshape(32, 128)
    bf16_view = aligned_u16.view(bf16)
    expected_u16 = aligned_u16.copy()
    d_one = _put_one(bf16_view, sh, is_cpu=True)
    d_tup = _put_tuple((bf16_view, np.int32(9)), sh, is_cpu=True)[0]
    aligned_u16[:] = 0x5A5A
    assert np.array_equal(np.asarray(d_one).view(np.uint16), expected_u16)
    assert np.array_equal(np.asarray(d_tup).view(np.uint16), expected_u16)

    # Microbenchmark _put_tuple(is_cpu=False) vs jax.device_put on TPU-shaped (bf16, tail) pair.
    a_bf = np.zeros((120, 39, 128), dtype=np.uint16).view(bf16)
    b_u32 = np.zeros((16384,), dtype=np.uint32)
    for _ in range(10):
        _put_tuple((a_bf, b_u32), sh, is_cpu=False)
        jax.device_put((a_bf, b_u32), sh)
    n_bench = 1000
    t0 = time.perf_counter()
    for _ in range(n_bench):
        _put_tuple((a_bf, b_u32), sh, is_cpu=False)
    us_fast = (time.perf_counter() - t0) / n_bench * 1e6
    t1 = time.perf_counter()
    for _ in range(n_bench):
        jax.device_put((a_bf, b_u32), sh)
    us_ref = (time.perf_counter() - t1) / n_bench * 1e6
    print(
        "[PASS] test_b_batched_device_put_parity_and_safety "
        f"(0.00e+00 parity, fast={us_fast:.2f} us vs jax.device_put={us_ref:.2f} us, "
        f"{us_ref / max(us_fast, 1e-6):.2f}x)"
    )


def test_c_raw_uint32_rng_key_rollout_parity() -> None:
    """Verify raw uint32[2] RNG key vs typed PRNGKeyArray exact 0.00e+00 on real MahCuTpuPool."""
    import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assets_dir = os.path.join(repo_root, "mahcu", "assets")
    Bc = 128
    C = 2
    wire_v = 7
    bf16_np = np.dtype(jnp.bfloat16)
    a_cfg, q_cfg = _fast_cfgs(wire_version=wire_v)
    rl_cfg = V72RlConfig(
        gens=1,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=8,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.60, 0.25, 0.05, 0.10),
    )
    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=5711)
    opp0 = init_model_params(a_cfg, seed=5712)
    opp1 = init_model_params(a_cfg, seed=5713)
    opp2 = init_model_params(a_cfg, seed=5714)

    tr = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=4, device=dev, seed=5715, auto_warmup_compile=False
    )
    try:
        pool = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=5716,
            wire_version=wire_v,
        )
        part_sl = mext.flat_part_slices(tr._b_hero, tr._b_opp, wire_v)
        part4_sl = mext.flat_part4_slices(
            tr._b_hero_3, tr._b_opp_3, tr._b_opp_3, tr._b_opp_3, wire_v
        )
        raw1_sl = mext.flat_raw_k_slices(1, Bc, wire_v)
        fn_1 = tr._get_rollout_step_league_flat_split_bf16_fn(part_sl)
        fn_3 = tr._get_rollout_step_league_3opp_flat_split_bf16_fn(part4_sl)
        fn_sp = tr._get_rollout_step_selfplay_raw1_fn(raw1_sl)
        a_inf = tr._with_actor_infer(ap, cache_kind="actor")
        o0_inf = tr._with_actor_infer(opp0, cache_kind="o0_c")
        o1_inf = tr._with_actor_infer(opp1, cache_kind="o1_c")
        o2_inf = tr._with_actor_infer(opp2, cache_kind="o2_c")

        is_frz = np.zeros((Bc,), dtype=np.bool_)
        is_frz[1::6] = True
        bf16_1, tail_1, _, _, ovf1, _, _ = pool.pack_and_stage_flat_split(
            0, is_frz, tr._b_hero, tr._b_opp, stage_buf_slot=-1
        )
        assert not ovf1
        b1_d, t1_d = _put_tuple((bf16_1.view(bf16_np), tail_1), tr._sharding, is_cpu=True)

        rk_typed = jax.random.key(5717)
        rk_raw = jax.random.key_data(rk_typed)
        assert rk_raw.shape == (2,) and rk_raw.dtype == jnp.uint32

        # 3 chained ticks on 1-opp flat_split_bf16: typed PRNGKeyArray vs raw uint32[2]
        cur_t, cur_r = rk_typed, rk_raw
        for _ in range(3):
            cur_t, ch_t, lp_t = fn_1(a_inf, o0_inf, b1_d, t1_d, cur_t, tr._temp_one_d)
            cur_r, ch_r, lp_r = fn_1(a_inf, o0_inf, b1_d, t1_d, cur_r, tr._temp_one_d)
            assert cur_r.shape == (2,) and cur_r.dtype == jnp.uint32
            assert np.array_equal(np.asarray(jax.random.key_data(cur_t)), np.asarray(cur_r))
            assert np.array_equal(np.asarray(ch_t), np.asarray(ch_r))
            assert np.array_equal(np.asarray(lp_t), np.asarray(lp_r))

        # 3-opp flat_split_bf16
        bid4 = np.zeros((Bc,), dtype=np.uint8)
        bid4[0:10] = 1
        bid4[10:20] = 2
        bid4[20:30] = 3
        bf16_4, tail_4, _, ovf4, *_ = pool.pack_and_stage_flat_3opp_split(
            0, bid4, tr._b_hero_3, tr._b_opp_3, tr._b_opp_3, tr._b_opp_3, stage_buf_slot=-1
        )
        assert not ovf4
        b4_d, t4_d = _put_tuple((bf16_4.view(bf16_np), tail_4), tr._sharding, is_cpu=True)
        nk3_t, ch3_t, lp3_t = fn_3(
            a_inf, o0_inf, o1_inf, o2_inf, b4_d, t4_d, rk_typed, tr._temp_one_d
        )
        nk3_r, ch3_r, lp3_r = fn_3(
            a_inf, o0_inf, o1_inf, o2_inf, b4_d, t4_d, rk_raw, tr._temp_one_d
        )
        assert np.array_equal(np.asarray(jax.random.key_data(nk3_t)), np.asarray(nk3_r))
        assert np.array_equal(np.asarray(ch3_t), np.asarray(ch3_r))
        assert np.array_equal(np.asarray(lp3_t), np.asarray(lp3_r))

        # Selfplay raw1 split-BF16
        v0 = pool.views(0)
        raw1_u32 = v0["raw1_u32"]
        s_tail_r1 = int(raw1_sl["events_u32"][0])
        r1_bf_d, r1_tl_d = _put_tuple(
            (raw1_u32[:s_tail_r1].view(bf16_np), raw1_u32[s_tail_r1:]),
            tr._sharding,
            is_cpu=True,
        )
        nk_sp_t, ch_sp_t, lp_sp_t = fn_sp(a_inf, r1_bf_d, r1_tl_d, rk_typed, tr._temp_one_d)
        nk_sp_r, ch_sp_r, lp_sp_r = fn_sp(a_inf, r1_bf_d, r1_tl_d, rk_raw, tr._temp_one_d)
        assert np.array_equal(np.asarray(jax.random.key_data(nk_sp_t)), np.asarray(nk_sp_r))
        assert np.array_equal(np.asarray(ch_sp_t), np.asarray(ch_sp_r))
        assert np.array_equal(np.asarray(lp_sp_t), np.asarray(lp_sp_r))

        print("[PASS] test_c_raw_uint32_rng_key_rollout_parity (0.00e+00 on 1opp, 3opp, raw1)")
    finally:
        tr.close()


def test_d_triple_buffer_and_decoupled_pipe_exec() -> None:
    """Verify 4*C raw_k ring + _run_pipe_task on _raw_h2d_exec: 0 corrupt rows & 0.00e+00 E2E."""
    a_cfg, q_cfg = _fast_cfgs(wire_version=7)
    Bc = 128
    C = 2
    T = 24  # 6 chunks of K_stage=4 per cohort -> wraps 4-slot raw_k ring cleanly!
    K = 8
    rl_cfg = V72RlConfig(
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
    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=5721)
    qp = init_model_params(q_cfg, seed=5722)
    opp_p = init_model_params(a_cfg, seed=5723)
    st_fast = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=5724, device=dev, use_muon=False, opt_mode="adamw"
    )
    st_ref = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=5724, device=dev, use_muon=False, opt_mode="adamw"
    )
    tr = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=K, device=dev, seed=5725, auto_warmup_compile=False
    )
    assert tr._raw_k_slots_per_cohort == 4
    assert isinstance(tr._h2d_exec, _FastSerialWorker)
    assert isinstance(tr._raw_h2d_exec, _FastSerialWorker)

    orig_h2d = tr._h2d_exec
    orig_raw = tr._raw_h2d_exec
    h2d_fns: list[str] = []
    raw_fns: list[str] = []
    captured_pkts: list[Any] = []
    orig_get_pack = tr._get_stack_and_pack_raw_groups_flat_fn

    def _spy_pack(*args: Any, **kwargs: Any) -> Any:
        fn = orig_get_pack(*args, **kwargs)

        def _wrapped(*fa: Any, **fk: Any) -> Any:
            out = fn(*fa, **fk)
            captured_pkts.append(out[0])
            return out

        return _wrapped

    class _SpyH2d:
        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            h2d_fns.append(getattr(fn, "__name__", ""))
            return orig_h2d.submit(fn, *args, **kwargs)

        def shutdown(self, wait: bool = True) -> None:
            orig_h2d.shutdown(wait=wait)

    class _DelayedSpyRaw:
        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            nm = getattr(fn, "__name__", "")
            raw_fns.append(nm)

            def _run() -> Any:
                if nm.startswith("_h2d_raw_slot"):
                    time.sleep(0.002)
                return fn(*args, **kwargs)

            return orig_raw.submit(_run)

        def shutdown(self, wait: bool = True) -> None:
            orig_raw.shutdown(wait=wait)

    tr._get_stack_and_pack_raw_groups_flat_fn = _spy_pack  # type: ignore[method-assign]
    tr._h2d_exec = _SpyH2d()  # type: ignore[assignment]
    tr._raw_h2d_exec = _DelayedSpyRaw()  # type: ignore[assignment]

    pool_fast = _StampedFlatRawKPool(num_cohorts=C, batch_per_cohort=Bc, wire_version=7, seed=5726)
    pool_ref = _StampedFlatRawKPool(num_cohorts=C, batch_per_cohort=Bc, wire_version=7, seed=5726)
    try:
        st_out_f, _ = tr.run_generation(st_fast, pool_fast, gen=1, league_opp=opp_p)
        assert len(pool_fast._raw_k_slabs) == 4 * C, (
            f"Expected 4*C={4 * C} raw_k slots, got {len(pool_fast._raw_k_slabs)}"
        )
        assert "_run_pipe_task" not in h2d_fns, (
            f"_run_pipe_task leaked to _h2d_exec: {set(h2d_fns)}"
        )
        assert "_run_unpart_lp_chunk" not in h2d_fns
        assert "_run_si_chunk_task" not in h2d_fns
        n_raw_h2d = sum(1 for nm in raw_fns if nm.startswith("_h2d_raw_slot"))
        n_pipe_raw = sum(1 for nm in raw_fns if nm == "_run_pipe_task")
        assert n_raw_h2d == (C * T) // 4
        assert n_pipe_raw == 2 * ((C * T) // 4)

        assert len(captured_pkts) == 1
        pkts = captured_pkts[0]
        got_tok = np.asarray(
            jax.lax.bitcast_convert_type(pkts.tok_pub_bf16, jnp.uint16), dtype=np.uint16
        ).reshape(C, T, Bc, 39, PUBLIC_WIRE_WIDTH)
        got_ev = np.asarray(pkts.events_u32, dtype=np.uint32).reshape(C, T, Bc, a_cfg.max_events)
        got_seat = np.asarray(pkts.actor_seat, dtype=np.int32).reshape(C, T, Bc)
        for c in range(C):
            assert np.array_equal(got_tok[c], np.stack(pool_fast._stamped_tok[c][:T], axis=0))
            assert np.array_equal(got_ev[c], np.stack(pool_fast._stamped_ev[c][:T], axis=0))
            assert np.array_equal(got_seat[c], np.stack(pool_fast._stamped_seat[c][:T], axis=0))

        # Compare E2E against synchronous (single-thread) execution to confirm 0.00e+00 parity!
        tr._h2d_exec = None
        tr._raw_h2d_exec = None
        _reset_trainer_rng_counters(tr, C)
        st_out_r, _ = tr.run_generation(st_ref, pool_ref, gen=1, league_opp=opp_p)
        max_a = max(
            float(jnp.max(jnp.abs(st_out_f.actor[k] - st_out_r.actor[k]))) for k in st_out_f.actor
        )
        max_q = max(
            float(jnp.max(jnp.abs(st_out_f.privq[k] - st_out_r.privq[k]))) for k in st_out_f.privq
        )
        assert max_a == 0.0, f"Async vs sync actor diff={max_a}"
        assert max_q == 0.0, f"Async vs sync privq diff={max_q}"
        print(
            "[PASS] test_d_triple_buffer_and_decoupled_pipe_exec "
            f"(4*C={4 * C} slots, raw_h2d={n_raw_h2d}, pipe_on_raw={n_pipe_raw}, "
            f"0 corrupt rows, E2E diff={max_a:.2e}/{max_q:.2e})"
        )
    finally:
        tr._h2d_exec = orig_h2d
        tr._raw_h2d_exec = orig_raw
        tr.close()
