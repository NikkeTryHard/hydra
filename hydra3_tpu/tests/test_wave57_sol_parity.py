"""Wave-57B Python/TPU SOL bit-exact parity & microbenchmark tests (fast CPU JAX, <15s).

Verifies all 6 Wave-57B 100% bit-exact optimizations:
  (a) _FastSerialWorker FIFO ordering, result, exception propagation, shutdown, & speedup.
  (b) Cached xc.batched_device_put _put_one/_put_tuple vs jax.device_put exact 0.00e+00 parity
      (incl. BF16 views, 0D scalars, None passthrough, float64 fallback, & CPU no-alias safety).
  (c) Raw uint32[2] RNG key rollout JIT vs PRNGKeyArray exact 0.00e+00 parity on real pool
      (1-opp flat_split_bf16, 3-opp flat_split_bf16, and selfplay raw1).
  (d) Quad-buffered raw_k (4*C slots) + _run_pipe_task decoupled onto _raw_h2d_exec:
      0.00e+00 E2E parity + 0 corrupt rows across 4-slot wrap cycles under artificial H2D delay.
  (e) End-of-gen batched _accumulate_hero_kyoku_outcomes exact 0-diff vs per-tick reference
      across all combat telemetry keys, plus 512-batch _sample_league_tables & TPU ds4*100 parity.
  (f) skip_priv_extra=True pack_flat_fn exact 0.00e+00 actor & critic weight parity under Pure-TV,
      reading-target safety guard, and warmup_compile nopriv lowering.
  (g) Wave-57A TvHostRingBridge (-1 grow retry, wrap, u4) + 1-barrier step+pack E2E 0.00e+00 parity.
  (h) Combined Phase-2B Arm A (wire_version=8 + retro_event_pool + retro_event_residual +
      critic_assign4x4 + single_interv_eps=0.25 + rb_gate_kappa=0.0) Wave-57 SOL integration +
      TvHostRingBridge wire_version=8 (tok_ext [cap, 39, 16], ch_cand_feat=None) 0.00e+00 parity.
  (i) Wave-64 Pass-4 SOL: 1-barrier 3-opp `step_encode_and_pack_flat_3opp_split` 0.00e+00 E2E
      parity vs `HYDRA3_DISABLE_1BARRIER_STEP_PACK=1`, Hit #1 `roll_launch_seq` gate ordering,
      `set_rollout_spin_us` reset invariant (normal + exception), & `trainer.close()`/`unbind()`.
  (j) Wave-70 Pass-5 SOL: Path-2 (`Bc=256, C=2, T=16, pack_steps=8 -> K_pipe=2, B_pipe=512`)
      3-opp FCP league + `tv_uniform_train=True` 0.00e+00 1-barrier vs 2-barrier parity, plus
      zero mid-run overflow recompile (`full_w8` + `ovf_merge_slot` + `ovf_pad_lp` + `_actor_ro`
      pre-pack during `warmup_compile`) and `_block_if_not_ready(None)` fast-path.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        ".pixi",
        "jax-cache-tpu-v1",
    ),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    PUBLIC_WIRE_WIDTH,
    SCORE_UNIT_PTS,
    V72ModelConfig,
    V72RlConfig,
)
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.tpu_buffers import TerminalVerifiedRing, _FastSerialWorker, _SlotFuture
from hydra3_tpu.trainer import (
    Hydra3TpuTrainer,
    _accumulate_hero_kyoku_outcomes,
    _block_if_not_ready,
    _put_one,
    _put_tuple,
    make_initial_train_state,
)
from tests.test_wave52_sol_parity import _StampedFlatRawKPool


def _fast_cfgs(*, wire_version: int = 7) -> tuple[V72ModelConfig, V72ModelConfig]:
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


def _reset_trainer_rng_counters(tr: Hydra3TpuTrainer, c_cnt: int) -> None:
    tr._seat_hero_mask = None
    tr._seat_opp_slot = None
    tr._league_rng = np.random.default_rng(tr.seed + 31337)
    tr._league_was_active = False
    tr._cohort_palette = [(0, 0, 0) for _ in range(c_cnt)]
    tr._cohort_cur_opp_slot = [0] * c_cnt
    tr.actor_opt_steps = 0
    tr.critic_opt_steps = 0
    tr.tv_opt_steps = 0
    tr.total_decisions = 0
    tr.hanchans_total = 0
    tr.kyokus_total = 0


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


def test_e_batched_kyoku_outcomes_league_ring_and_ds4_tpu() -> None:
    """Verify end-of-gen _accumulate_hero_kyoku_outcomes 0-diff, 512-batch league ring, & ds4*100."""
    rng = np.random.default_rng(5731)
    C, T, Bc = 4, 64, 128
    outs_kd = rng.random((C, T, Bc)) < 0.03
    outs_ds4_raw = np.zeros((C, T, Bc, 4), dtype=np.float32)
    kd_ron = np.zeros((C, T, Bc), dtype=np.uint8)
    kd_open = rng.integers(0, 16, size=(C, T, Bc), dtype=np.uint8)
    kd_dama = rng.integers(0, 16, size=(C, T, Bc), dtype=np.uint8)
    kd_hm = rng.random((C, T, Bc, 4)) < 0.75

    # Populate diverse Ron, double-Ron, triple-Ron, Tsumo, and mock-zero kyoku settlements.
    for c in range(C):
        for t in range(T):
            idx = np.flatnonzero(outs_kd[c, t])
            for k_i, lane in enumerate(idx.tolist()):
                mode = k_i % 5
                if mode == 0:  # 1v1 Ron
                    outs_ds4_raw[c, t, lane] = [80.0, 0.0, -80.0, 0.0]
                    kd_ron[c, t, lane] = 1
                elif mode == 1:  # double Ron
                    outs_ds4_raw[c, t, lane] = [39.0, 52.0, -91.0, 0.0]
                    kd_ron[c, t, lane] = 1
                elif mode == 2:  # triple Ron
                    outs_ds4_raw[c, t, lane] = [20.0, 30.0, 40.0, -90.0]
                    kd_ron[c, t, lane] = 1
                elif mode == 3:  # Tsumo (3 losers)
                    outs_ds4_raw[c, t, lane] = [80.0, -40.0, -20.0, -20.0]
                    kd_ron[c, t, lane] = 0
                else:  # mock-zero Ron fallback
                    outs_ds4_raw[c, t, lane] = [0.0, 0.0, 0.0, 0.0]
                    kd_ron[c, t, lane] = 1

    # Reference: per-tick _accumulate_hero_kyoku_outcomes (with * SCORE_UNIT_PTS)
    t_ref0 = time.perf_counter()
    ref_hk = ref_hf = ref_hd = 0
    ref_hdl = 0.0
    for c in range(C):
        for t in range(T):
            idx = np.flatnonzero(outs_kd[c, t])
            if idx.size > 0:
                hk, hf, hd, hdl = _accumulate_hero_kyoku_outcomes(
                    outs_ds4_raw[c, t, idx] * SCORE_UNIT_PTS,
                    kd_ron[c, t, idx] > 0,
                    kd_hm[c, t, idx],
                    kyoku_open_mask_kd=kd_open[c, t, idx],
                    kyoku_dama_win_mask_kd=kd_dama[c, t, idx],
                )
                ref_hk += hk
                ref_hf += hf
                ref_hd += hd
                ref_hdl += hdl
    ms_ref_kd = (time.perf_counter() - t_ref0) * 1000.0

    # Batched end-of-gen call directly on raw unscaled outs_ds4_raw (exact sign invariance!)
    t_bat0 = time.perf_counter()
    kd_flat = np.flatnonzero(outs_kd.reshape(-1))
    bat_hk, bat_hf, bat_hd, bat_hdl = _accumulate_hero_kyoku_outcomes(
        outs_ds4_raw.reshape(-1, 4)[kd_flat],
        kd_ron.reshape(-1)[kd_flat] > 0,
        kd_hm.reshape(-1, 4)[kd_flat],
        kyoku_open_mask_kd=kd_open.reshape(-1)[kd_flat],
        kyoku_dama_win_mask_kd=kd_dama.reshape(-1)[kd_flat],
    )
    ms_bat_kd = (time.perf_counter() - t_bat0) * 1000.0
    assert (bat_hk, bat_hf, bat_hd, bat_hdl) == (ref_hk, ref_hf, ref_hd, ref_hdl), (
        f"Batched kyoku mismatch: {(bat_hk, bat_hf, bat_hd, bat_hdl)} vs "
        f"{(ref_hk, ref_hf, ref_hd, ref_hdl)}"
    )

    # Verify TPU _scale_ds4_pts exact 0.00e+00 parity vs host np.multiply(..., SCORE_UNIT_PTS)
    a_cfg, q_cfg = _fast_cfgs(wire_version=7)
    rl_cfg = V72RlConfig(
        gens=1,
        batch_per_cohort=128,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        use_muon=False,
        opt_mode="adamw",
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.60, 0.25, 0.05, 0.10),
    )
    dev = jax.devices()[0]
    tr = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=4, device=dev, seed=5732, auto_warmup_compile=False
    )
    try:
        ds4_in = rng.standard_normal((8, 128, 4)).astype(np.float32)
        ds4_host = np.empty_like(ds4_in)
        np.multiply(ds4_in, SCORE_UNIT_PTS, out=ds4_host)
        ds4_tpu = np.asarray(tr._scale_ds4_pts(_put_one(ds4_in, tr._sharding, is_cpu=True)))
        assert np.array_equal(ds4_tpu, ds4_host), "TPU ds4 * 100.0 not bitwise exact"

        # Verify 512-batch pre-sampled _sample_league_tables: distribution, quad roll, & RNG reset!
        tr._league_rng = np.random.default_rng(5733)
        hms_a: list[np.ndarray] = []
        soss_a: list[np.ndarray] = []
        t_lg0 = time.perf_counter()
        for _ in range(400):
            hm_i, sos_i = tr._sample_league_tables(
                2, 3, palette=(0, 1, 2), opp_mass=1.0, crn_quad_aligned=False
            )
            hms_a.append(hm_i)
            soss_a.append(sos_i)
        ms_lg = (time.perf_counter() - t_lg0) * 1000.0
        hm_cat_a = np.concatenate(hms_a, axis=0)
        sos_cat_a = np.concatenate(soss_a, axis=0)
        assert np.array_equal(hm_cat_a, sos_cat_a == -1)

        # Resetting _league_rng MUST invalidate the 512-batch cache and reproduce 100% identically!
        tr._league_rng = np.random.default_rng(5733)
        hms_b = [
            tr._sample_league_tables(2, 3, palette=(0, 1, 2), opp_mass=1.0, crn_quad_aligned=False)
            for _ in range(400)
        ]
        assert np.array_equal(hm_cat_a, np.concatenate([x[0] for x in hms_b], axis=0))
        assert np.array_equal(sos_cat_a, np.concatenate([x[1] for x in hms_b], axis=0))

        # Check CRN quad alignment rolling invariant: row k == np.roll(row 0, k)
        hm_q, sos_q = tr._sample_league_tables(
            4, 3, palette=(0, 1, 2), opp_mass=1.0, crn_quad_aligned=True
        )
        for k in range(4):
            assert np.array_equal(sos_q[k], np.roll(sos_q[0], k))
            assert np.array_equal(hm_q[k], sos_q[k] == -1)

        # Check exact statistical mix on 8,000 tables (0.60, 0.25, 0.05, 0.10)
        hm_stat, _ = tr._sample_league_tables(8000, 3, palette=(0, 1, 2), opp_mass=1.0)
        n_opps = np.sum(~hm_stat, axis=1)
        emp = np.array([float(np.mean(n_opps == k)) for k in range(4)])
        exp = np.array([0.60, 0.25, 0.05, 0.10])
        assert float(np.max(np.abs(emp - exp))) < 0.02, f"Mix drift: emp={emp} vs exp={exp}"
        print(
            "[PASS] test_e_batched_kyoku_outcomes_league_ring_and_ds4_tpu "
            f"(kyoku 0-diff: batched={ms_bat_kd:.2f} ms vs per_tick={ms_ref_kd:.2f} ms "
            f"[{ms_ref_kd / max(ms_bat_kd, 1e-6):.1f}x], 400x league_sample={ms_lg:.2f} ms)"
        )
    finally:
        tr.close()


def test_f_skip_priv_extra_pure_tv_parity_and_guards() -> None:
    """Verify skip_priv_extra=True exact 0.00e+00 actor & critic parity + reading-target guard."""
    import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assets_dir = os.path.join(repo_root, "mahcu", "assets")
    Bc = 128
    C = 2
    T = 16
    K = 8
    wire_v = 7
    a_cfg, q_cfg = _fast_cfgs(wire_version=wire_v)

    rl_pure_tv = V72RlConfig(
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
        critic_rollout_weight=0.0,
        critic_replay_gens=0,
        tv_critic_slots=4,
        tv_critic_cap=512,
        tv_batch_size=32,
        tv_min_fill=32,
        tv_critic_weight=1.0,
        tv_critic_passes=1,
        tv_uniform_train=True,
        tv_c_train=0.30,
        tv_p_calib=0.30,
        fork_max_count=0,
        league_table_mix=(0.60, 0.25, 0.05, 0.10),
    )
    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=5741)
    qp = init_model_params(q_cfg, seed=5742)
    opp0 = init_model_params(a_cfg, seed=5743)
    st_skip = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=5744, device=dev, use_muon=False, opt_mode="adamw"
    )
    st_keep = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=5744, device=dev, use_muon=False, opt_mode="adamw"
    )

    tr_skip = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_pure_tv, pack_steps=K, device=dev, seed=5745, auto_warmup_compile=False
    )
    tr_keep = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_pure_tv, pack_steps=K, device=dev, seed=5745, auto_warmup_compile=False
    )
    try:
        assert tr_skip._can_skip_crit_slab_pure_tv is True
        assert tr_skip._use_reading_target is False
        # Pre-fill both TV rings identically past tv_min_fill=32 so skip_crit_slab activates on Gen 1!
        for tr_cur in (tr_skip, tr_keep):
            assert tr_cur._tv_ring is not None
            tr_cur._tv_ring.v_fill = 64
            tr_cur._tv_ring.v_ptr = 64
            tr_cur._tv_ring.v_committed_total = 64
            tr_cur._tv_ring._v_dirty_count = 64
            tr_cur._tv_ring.v_rk4[:64, :, 0] = 1.0
            tr_cur._tv_ring.v_ret[:64] = 1.0

        # Force tr_keep to keep priv_extra_bf16 while still skipping crit_slab (via _get_stack_and_pack wrapper)
        orig_pack_keep = tr_keep._get_stack_and_pack_raw_groups_flat_fn

        def _force_keep_priv(*args: Any, **kwargs: Any) -> Any:
            kwargs["skip_priv_extra"] = False
            return orig_pack_keep(*args, **kwargs)

        tr_keep._get_stack_and_pack_raw_groups_flat_fn = _force_keep_priv  # type: ignore[method-assign]

        pool_s = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=5746,
            wire_version=wire_v,
        )
        pool_k = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=5746,
            wire_version=wire_v,
        )

        st_out_s, m_s = tr_skip.run_generation(st_skip, pool_s, gen=1, league_opp=opp0)
        st_out_k, m_k = tr_keep.run_generation(st_keep, pool_k, gen=1, league_opp=opp0)
        assert tr_skip._last_gen_used_pipelined_sweep is True
        assert tr_skip._last_gen_skipped_priv_extra is True
        assert tr_keep._last_gen_skipped_priv_extra is False
        assert m_s["nonfinite"] == 0.0 and m_k["nonfinite"] == 0.0

        max_a = max(
            float(jnp.max(jnp.abs(st_out_s.actor[k] - st_out_k.actor[k]))) for k in st_out_s.actor
        )
        max_q = max(
            float(jnp.max(jnp.abs(st_out_s.privq[k] - st_out_k.privq[k]))) for k in st_out_s.privq
        )
        assert max_a == 0.0, f"skip_priv_extra actor weight diff={max_a}"
        assert max_q == 0.0, f"skip_priv_extra privq weight diff={max_q}"

        # Verify warmup_compile pre-lowers nopriv pack, sweep, actor, and scale_ds4_pts cleanly!
        orig_strag = tr_skip._b_strag
        tr_skip._b_strag = 0
        try:
            timings = tr_skip.warmup_compile(
                st_out_s,
                league_opp=opp0,
                use_host_partition=True,
                use_flat_rollout=True,
                use_flat_raw_k=True,
                flat_part_slices_fn=mext.flat_part_slices,
                flat_part4_slices_fn=mext.flat_part4_slices,
                flat_raw_k_slices_fn=mext.flat_raw_k_slices,
                has_raw_k_slot_views=True,
                use_flat_rollout_split=True,
                force_on_cpu=True,
            )
        finally:
            tr_skip._b_strag = orig_strag
        assert "compile_stack_and_pack_raw_groups_nopriv_s" in timings
        assert "compile_sweep_post_gae_pipe_ema_noslab_s" in timings
        assert "compile_actor_mb_step_nopriv_s" in timings
        assert "compile_scale_ds4_pts_s" in timings

        # Verify safety guard: when reading_target_weight > 0.0, priv_extra_bf16 MUST NOT be skipped!
        rl_rt = V72RlConfig(
            **{
                **rl_pure_tv.__dict__,
                "reading_target_weight": 0.05,
            }
        )
        tr_rt = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_rt, pack_steps=K, device=dev, seed=5747, auto_warmup_compile=False
        )
        try:
            assert tr_rt._use_reading_target is True
            assert tr_rt._tv_ring is not None
            tr_rt._tv_ring.v_fill = 64
            tr_rt._tv_ring.v_ptr = 64
            tr_rt._tv_ring.v_committed_total = 64
            tr_rt._tv_ring._v_dirty_count = 64
            tr_rt._tv_ring.v_rk4[:64, :, 0] = 1.0
            tr_rt._tv_ring.v_ret[:64] = 1.0
            st_rt = make_initial_train_state(
                ap, qp, a_cfg, q_cfg, seed=5750, device=dev, use_muon=False, opt_mode="adamw"
            )
            pool_rt = mext.MahCuTpuPool(
                assets_dir,
                batch_per_cohort=Bc,
                num_cohorts=C,
                num_threads=2,
                seed=5751,
                wire_version=wire_v,
            )
            _, m_rt = tr_rt.run_generation(st_rt, pool_rt, gen=1, league_opp=opp0)
            assert tr_rt._last_gen_skipped_priv_extra is False
            assert m_rt["nonfinite"] == 0.0
        finally:
            tr_rt.close()

        print(
            "[PASS] test_f_skip_priv_extra_pure_tv_parity_and_guards "
            f"(actor_diff={max_a:.2e}, privq_diff={max_q:.2e}, reading_guard=OK, warmup_nopriv=OK)"
        )
    finally:
        tr_skip.close()
        tr_keep.close()


class _Legacy2BarrierProxy:
    """Thin proxy hiding ONLY Wave-57A `step_encode_and_pack_flat_split` for exact 1b vs 2b parity."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        if name == "step_encode_and_pack_flat_split":
            raise AttributeError(name)
        return getattr(self._inner, name)


def _prep_south4_pool(
    pool: Any,
    *,
    num_cohorts: int,
    batch_per_cohort: int,
    seed_base: int,
    warmup_steps: int,
) -> None:
    """Reset every cohort into South-4 with a >=30k leader and advance so term_done>0 fires fast."""
    bc = batch_per_cohort
    round_idx = np.full((bc,), 7, dtype=np.int32)
    honba = np.zeros((bc,), dtype=np.int32)
    riichi_sticks = np.zeros((bc,), dtype=np.int32)
    scores_4 = np.tile(np.array([[360, 260, 200, 180]], dtype=np.int32), (bc, 1))
    init_dealer = np.zeros((bc,), dtype=np.int32)
    bc_ar = np.arange(bc, dtype=np.int32)
    for c in range(num_cohorts):
        seeds = (np.arange(bc, dtype=np.uint64) + np.uint64(seed_base + c * 100003)) | np.uint64(1)
        pool.reset_cohort_from_kyoku_specs(
            c,
            round_idx,
            honba,
            riichi_sticks,
            scores_4,
            init_dealer,
            seeds,
            encode_priv=True,
            skip_compact=True,
            scores_in_pts=False,
        )
    for step_i in range(warmup_steps):
        for c in range(num_cohorts):
            v = pool.views(c)
            lc = np.maximum(np.asarray(v["legal_counts"], dtype=np.int32), 1)
            ch = ((bc_ar + step_i) % lc).astype(np.int32)
            act = np.asarray(v["cand_action_id_bk"][bc_ar, ch], dtype=np.int32)
            pool.step_and_encode(c, act, True, True, skip_compact=True)


def _assert_tv_rings_bit_exact(
    r_fast: TerminalVerifiedRing,
    r_ref: TerminalVerifiedRing,
    *,
    tag: str,
) -> None:
    assert r_fast.v_fill == r_ref.v_fill, f"[{tag}] v_fill {r_fast.v_fill} != {r_ref.v_fill}"
    assert r_fast.v_ptr == r_ref.v_ptr, f"[{tag}] v_ptr {r_fast.v_ptr} != {r_ref.v_ptr}"
    assert r_fast.v_committed_total == r_ref.v_committed_total, (
        f"[{tag}] v_committed_total {r_fast.v_committed_total} != {r_ref.v_committed_total}"
    )
    assert r_fast.u_fill == r_ref.u_fill, f"[{tag}] u_fill {r_fast.u_fill} != {r_ref.u_fill}"
    assert r_fast.u_ptr == r_ref.u_ptr, f"[{tag}] u_ptr {r_fast.u_ptr} != {r_ref.u_ptr}"
    assert r_fast.u_committed_total == r_ref.u_committed_total, (
        f"[{tag}] u_committed_total {r_fast.u_committed_total} != {r_ref.u_committed_total}"
    )
    assert r_fast.verified_total == r_ref.verified_total
    pairs: list[tuple[str, np.ndarray | None, np.ndarray | None]] = [
        ("v_tok_pub", r_fast.v_tok_pub, r_ref.v_tok_pub),
        ("v_priv_ex", r_fast.v_priv_ex, r_ref.v_priv_ex),
        ("v_events", r_fast.v_events, r_ref.v_events),
        ("v_ev_lens", r_fast.v_ev_lens, r_ref.v_ev_lens),
        ("v_ch_desc", r_fast.v_ch_desc, r_ref.v_ch_desc),
        ("v_ret", r_fast.v_ret, r_ref.v_ret),
        ("v_rk4", r_fast.v_rk4, r_ref.v_rk4),
        ("v_tok_ext", r_fast.v_tok_ext, r_ref.v_tok_ext),
        ("v_ch_cf", r_fast.v_ch_cf, r_ref.v_ch_cf),
        ("v_u4_act", r_fast.v_u4_act, r_ref.v_u4_act),
        ("u_tok_pub", r_fast.u_tok_pub, r_ref.u_tok_pub),
        ("u_priv_ex", r_fast.u_priv_ex, r_ref.u_priv_ex),
        ("u_events", r_fast.u_events, r_ref.u_events),
        ("u_ev_lens", r_fast.u_ev_lens, r_ref.u_ev_lens),
        ("u_ch_desc", r_fast.u_ch_desc, r_ref.u_ch_desc),
        ("u_ret", r_fast.u_ret, r_ref.u_ret),
        ("u_rk4", r_fast.u_rk4, r_ref.u_rk4),
        ("u_tok_ext", r_fast.u_tok_ext, r_ref.u_tok_ext),
        ("u_ch_cf", r_fast.u_ch_cf, r_ref.u_ch_cf),
        ("u_u4_act", r_fast.u_u4_act, r_ref.u_u4_act),
    ]
    for name, a, b in pairs:
        if a is None or b is None:
            assert a is None and b is None, f"[{tag}] {name} None mismatch"
            continue
        assert np.array_equal(a, b), f"[{tag}] {name} bitwise mismatch"


def test_g_wave57a_tv_bridge_and_1barrier_step_pack_parity() -> None:
    """Verify Wave-57A TvHostRingBridge (-1 grow retry, wrap, u4) + 1-barrier E2E 0.00e+00 parity."""
    import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assets_dir = os.path.join(repo_root, "mahcu", "assets")
    Bc = 128
    C = 2
    wire_v = 7
    u4_def = np.array([1.0, 0.25, -0.35, -0.90], dtype=np.float32)

    # Part 1: Direct TerminalVerifiedRing TvHostRingBridge vs bridge-disabled legacy (single + u4)
    for mu_mode in (False, True):
        pool_tv = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=5770 + int(mu_mode),
            wire_version=wire_v,
        )
        _prep_south4_pool(
            pool_tv,
            num_cohorts=C,
            batch_per_cohort=Bc,
            seed_base=57700 + int(mu_mode) * 997,
            warmup_steps=46,
        )
        r_bridge = TerminalVerifiedRing(
            C,
            Bc,
            u4_def,
            capacity=256,
            unif_eval_cap=256,
            seed=5771,
            p_calib=0.75,
            c_tv=0.75,
            crn_group=1,
            wire_version=wire_v,
            multi_utility=mu_mode,
            uniform_train=True,
            use_cpp_bridge=True,
        )
        r_legacy = TerminalVerifiedRing(
            C,
            Bc,
            u4_def,
            capacity=256,
            unif_eval_cap=256,
            seed=5771,
            p_calib=0.75,
            c_tv=0.75,
            crn_group=1,
            wire_version=wire_v,
            multi_utility=mu_mode,
            uniform_train=True,
            use_cpp_bridge=False,
        )
        assert r_bridge._cpp_bridge is not None and r_bridge._cpp_bridge.is_rings_bound
        assert r_legacy._cpp_bridge is None

        # Force atomic -1 free-slot exhaustion -> _grow_pool -> rebind -> retry on tick 0!
        init_pool_cap = r_bridge._pool_cap
        r_bridge._free_top = 2
        r_legacy._free_top = 2

        mu_rng = np.random.default_rng(5772)
        mu_table = np.array(
            [
                [1.0, 0.25, -0.35, -0.90],
                [0.9, 0.40, -0.10, -1.20],
                [1.5, 0.00, -0.50, -1.00],
                [0.6, 0.30, 0.10, -1.00],
            ],
            dtype=np.float32,
        )
        prof_by_c = [mu_rng.integers(0, 4, size=(Bc, 4), dtype=np.int32) for _ in range(C)]
        bc_ar = np.arange(Bc, dtype=np.int32)
        hero_rng = np.random.default_rng(5773)

        for t_i in range(32):
            for c_i in range(C):
                v = pool_tv.views(c_i)
                lc = np.maximum(np.asarray(v["legal_counts"], dtype=np.int32), 1)
                ch = ((bc_ar + t_i * 3 + c_i) % lc).astype(np.int32)
                hmask = hero_rng.random(Bc) < 0.80
                prof_arg = prof_by_c[c_i] if mu_mode else None
                tab_arg = mu_table if mu_mode else None
                n_b = r_bridge.capture_uniform_cpp_into(
                    pool_tv,
                    c_i,
                    ch,
                    hero_mask=hmask,
                    u4_seat_prof_c=prof_arg,
                    mu_u4_table=tab_arg,
                )
                n_l = r_legacy.capture_uniform_cpp_into(
                    pool_tv,
                    c_i,
                    ch,
                    hero_mask=hmask,
                    u4_seat_prof_c=prof_arg,
                    mu_u4_table=tab_arg,
                )
                assert n_b == n_l, f"mu={mu_mode} t={t_i} c={c_i}: n_sel {n_b} != {n_l}"
                act = np.asarray(v["cand_action_id_bk"][bc_ar, ch], dtype=np.int32)
                pool_tv.step_and_encode(c_i, act, True, True, skip_compact=True)
                vn = pool_tv.views(c_i)
                td = np.asarray(vn["term_done"], dtype=np.bool_)
                if bool(np.any(td)):
                    rk4 = np.asarray(vn["term_rank4"], dtype=np.int32)
                    c_b = r_bridge.commit_terminals(c_i, td, rk4)
                    c_l = r_legacy.commit_terminals(c_i, td, rk4)
                    assert c_b == c_l, f"mu={mu_mode} t={t_i} c={c_i}: commit {c_b} != {c_l}"

        # Flush remaining pending lanes with synthetic wrap-around ranks so both v_* and u_* wrap!
        synth_rk4 = np.tile(np.array([[2, 0, 3, 1]], dtype=np.int32), (Bc, 1))
        all_td = np.ones((Bc,), dtype=np.bool_)
        for c_i in range(C):
            assert r_bridge.commit_terminals(c_i, all_td, synth_rk4) == r_legacy.commit_terminals(
                c_i, all_td, synth_rk4
            )
        assert r_bridge._pool_cap > init_pool_cap, "Expected -1 free-slot grow+rebind retry!"
        assert r_bridge.v_committed_total > r_bridge.cap, (
            f"Expected train v_* wrap-around (committed={r_bridge.v_committed_total}, "
            f"cap={r_bridge.cap})"
        )
        assert r_bridge.u_committed_total > r_bridge.unif_cap, (
            f"Expected calib u_* wrap-around (committed={r_bridge.u_committed_total}, "
            f"unif_cap={r_bridge.unif_cap})"
        )
        _assert_tv_rings_bit_exact(r_bridge, r_legacy, tag=f"tv_bridge_mu={mu_mode}")

    # Part 2: Full E2E Hydra3TpuTrainer.run_generation 1-barrier + TvHostRingBridge vs 2-barrier
    # across both crn_group=1 and crn_group=4 with real South-4 term_done > 0 resets!
    dev = jax.devices()[0]
    a_cfg, q_cfg = _fast_cfgs(wire_version=wire_v)
    ap = init_model_params(a_cfg, seed=5781)
    qp = init_model_params(q_cfg, seed=5782)
    opp0 = init_model_params(a_cfg, seed=5783)

    for crn_g in (1, 4):
        T = 16
        K = 8  # resolves to K_stage=4 for pipelined sweep (C=2, Bc=128)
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
        )
        st_f = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=5784 + crn_g, device=dev, use_muon=False, opt_mode="adamw"
        )
        st_l = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=5784 + crn_g, device=dev, use_muon=False, opt_mode="adamw"
        )
        tr_f = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_cfg, pack_steps=K, device=dev, seed=5785, auto_warmup_compile=False
        )
        tr_l = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_cfg, pack_steps=K, device=dev, seed=5785, auto_warmup_compile=False
        )
        try:
            assert tr_f._tv_ring is not None and tr_l._tv_ring is not None
            assert tr_f._tv_ring._cpp_bridge is not None
            tr_l._tv_ring._cpp_bridge = None

            pool_f = mext.MahCuTpuPool(
                assets_dir,
                batch_per_cohort=Bc,
                num_cohorts=C,
                num_threads=2,
                seed=5786 + crn_g,
                wire_version=wire_v,
                crn_group=crn_g,
            )
            pool_l_inner = mext.MahCuTpuPool(
                assets_dir,
                batch_per_cohort=Bc,
                num_cohorts=C,
                num_threads=2,
                seed=5786 + crn_g,
                wire_version=wire_v,
                crn_group=crn_g,
            )
            _prep_south4_pool(
                pool_f,
                num_cohorts=C,
                batch_per_cohort=Bc,
                seed_base=57800 + crn_g * 997,
                warmup_steps=72,
            )
            _prep_south4_pool(
                pool_l_inner,
                num_cohorts=C,
                batch_per_cohort=Bc,
                seed_base=57800 + crn_g * 997,
                warmup_steps=72,
            )
            pool_l = _Legacy2BarrierProxy(pool_l_inner)

            st_out_f, m_f = tr_f.run_generation(st_f, pool_f, gen=1, league_opp=opp0)
            st_out_l, m_l = tr_l.run_generation(st_l, pool_l, gen=1, league_opp=opp0)

            assert tr_f._last_gen_used_1barrier_step_pack is True
            assert tr_l._last_gen_used_1barrier_step_pack is False
            assert m_f["nonfinite"] == 0.0 and m_l["nonfinite"] == 0.0
            assert m_f["hanchans_done"] > 0.0, (
                f"[crn={crn_g}] Expected South-4 term_done > 0 resets during T={T}!"
            )
            assert m_f["hanchans_done"] == m_l["hanchans_done"]
            assert m_f["tv_verified_gen"] > 0.0
            assert m_f["tv_verified_gen"] == m_l["tv_verified_gen"]
            assert m_f["ev_trunc_rate"] == m_l["ev_trunc_rate"], (
                f"[crn={crn_g}] ev_trunc_rate {m_f['ev_trunc_rate']} != {m_l['ev_trunc_rate']}"
            )
            for k_stat in (
                "hero_riichi_rate",
                "hero_call_rate",
                "hero_dama_win_share",
                "hero_dealin_per_kyoku",
            ):
                assert m_f[k_stat] == m_l[k_stat], (
                    f"[crn={crn_g}] {k_stat}: {m_f[k_stat]} != {m_l[k_stat]}"
                )

            max_a = max(
                float(jnp.max(jnp.abs(st_out_f.actor[k] - st_out_l.actor[k])))
                for k in st_out_f.actor
            )
            max_q = max(
                float(jnp.max(jnp.abs(st_out_f.privq[k] - st_out_l.privq[k])))
                for k in st_out_f.privq
            )
            assert max_a == 0.0, f"[crn={crn_g}] 1-barrier E2E actor diff={max_a}"
            assert max_q == 0.0, f"[crn={crn_g}] 1-barrier E2E privq diff={max_q}"
            _assert_tv_rings_bit_exact(tr_f._tv_ring, tr_l._tv_ring, tag=f"e2e_crn={crn_g}")

            assert tr_f._seat_hero_mask is not None and tr_l._seat_hero_mask is not None
            for c_i in range(C):
                assert np.array_equal(tr_f._seat_hero_mask[c_i], tr_l._seat_hero_mask[c_i]), (
                    f"[crn={crn_g}] cohort {c_i} post-term_done seat_hero_mask mismatch!"
                )
            print(
                f"[PASS] test_g_wave57a_tv_bridge_and_1barrier_step_pack_parity (crn={crn_g}: "
                f"hanchans={int(m_f['hanchans_done'])}, tv_ver={int(m_f['tv_verified_gen'])}, "
                f"ev_trunc={m_f['ev_trunc_rate']:.4f}, actor_diff={max_a:.2e}, "
                f"privq_diff={max_q:.2e}, pack_ms={m_f['roll_host_pack_cpp_ms']:.2f} vs "
                f"{m_l['roll_host_pack_cpp_ms']:.2f})"
            )
        finally:
            tr_f.close()
            tr_l.close()


def test_h_phase2b_all_arms_wave57_sol_integration() -> None:
    """Verify combined Phase-2B Arm A through Wave-57 SOL + TvHostRingBridge wire_version=8 parity."""
    import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assets_dir = os.path.join(repo_root, "mahcu", "assets")
    Bc = 128
    C = 2
    T = 8
    K = 4
    wire_v = 8

    # Part 1: Arm A combined Phase-2B E2E through Wave-57 SOL stack
    # (wire_version=8 + retro_event_pool + retro_event_residual + critic_assign4x4
    #  + single_interv_eps=0.25 + rb_gate_kappa=0.0 + Pure-TV skip_priv_extra + 1-barrier)
    a_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=wire_v,
        readout_mode="edit_scorer",
        enable_event_gru=True,
        retro_event_pool=True,
        retro_event_residual=True,
        is_priv_qcritic=False,
    )
    q_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=wire_v,
        readout_mode="edit_scorer",
        enable_event_gru=True,
        retro_event_pool=True,
        retro_event_residual=True,
        critic_assign4x4=True,
        is_priv_qcritic=True,
    )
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
        critic_rollout_weight=0.0,
        critic_replay_gens=0,
        tv_critic_slots=4,
        tv_critic_cap=256,
        tv_batch_size=16,
        tv_min_fill=1,
        tv_critic_weight=1.0,
        tv_critic_passes=1,
        tv_uniform_train=True,
        tv_c_train=0.50,
        tv_p_calib=0.50,
        fork_max_count=0,
        league_table_mix=(0.60, 0.25, 0.05, 0.10),
        wire_version=wire_v,
        single_interv_eps=0.25,
        rb_gate_kappa=0.0,
    )

    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=5801)
    qp = init_model_params(q_cfg, seed=5802)
    opp0 = jax.device_put(init_model_params(a_cfg, seed=5803), dev)
    st = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=5804, device=dev, use_muon=False, opt_mode="adamw"
    )
    tr = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=K, device=dev, seed=5805, auto_warmup_compile=False
    )
    try:
        assert tr._tv_ring is not None
        assert tr._tv_ring._cpp_bridge is not None
        assert tr._tv_ring._cpp_bridge.is_pool_bound
        assert tr._tv_ring._cpp_bridge.is_rings_bound
        assert tr._tv_ring.v_tok_ext is not None
        assert tr._tv_ring.v_tok_ext.shape == (tr._tv_ring.cap, 39, 16)
        assert tr._tv_ring.v_ch_cf is None
        assert tr._tv_ring.u_ch_cf is None
        assert tr._tv_ring.v_fill == 0

        timings = tr.warmup_compile(
            st,
            league_opp=opp0,
            use_host_partition=True,
            use_flat_rollout=True,
            use_flat_raw_k=True,
            flat_part_slices_fn=mext.flat_part_slices,
            flat_part4_slices_fn=mext.flat_part4_slices,
            flat_raw_k_slices_fn=mext.flat_raw_k_slices,
            has_raw_k_slot_views=True,
            use_flat_rollout_split=True,
            force_on_cpu=True,
        )
        for req_key in (
            "compile_rollout_league_flat_split_bf16_s",
            "compile_stack_and_pack_raw_groups_nopriv_s",
            "compile_sweep_post_gae_pipe_ema_noslab_s",
            "compile_actor_mb_step_nopriv_s",
            "compile_si_begin_segment_s",
            "compile_si_reset_tables_s",
            "compile_si_update_chunk_s",
            "compile_si_concat_cohorts_s",
        ):
            assert req_key in timings, (
                f"Missing warmup_compile key {req_key}; got {sorted(timings)}"
            )

        pool = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=5806,
            wire_version=wire_v,
        )
        _prep_south4_pool(
            pool,
            num_cohorts=C,
            batch_per_cohort=Bc,
            seed_base=58000,
            warmup_steps=72,
        )

        metrics_by_gen: dict[int, dict[str, Any]] = {}
        skip_priv_by_gen: dict[int, bool] = {}
        for gen_i in (1, 2):
            st, m = tr.run_generation(st, pool, gen=gen_i, league_opp=opp0)
            metrics_by_gen[gen_i] = m
            skip_priv_by_gen[gen_i] = tr._last_gen_skipped_priv_extra
            assert tr._last_gen_used_1barrier_step_pack is True, (
                f"gen {gen_i}: expected 1-barrier step_encode_and_pack_flat_split"
            )
            assert tr._last_gen_used_pipelined_sweep is True, (
                f"gen {gen_i}: expected pipelined sweep ON"
            )
            assert tr._pure_v_sweep is True, f"gen {gen_i}: expected _pure_v_sweep=True"
            assert m["nonfinite"] == 0.0, f"gen {gen_i}: nonfinite={m['nonfinite']}"
            assert 0.0 < m["si_w_traj_max"] <= (4.0 / 3.0) + 1.0e-5, (
                f"gen {gen_i}: si_w_traj_max={m['si_w_traj_max']}"
            )
            assert m["si_ess_frac"] >= 0.75 - 1.0e-4, f"gen {gen_i}: si_ess_frac={m['si_ess_frac']}"
            assert (
                tr._tv_ring._cpp_bridge is not None
                and tr._tv_ring._cpp_bridge.is_pool_bound
                and tr._tv_ring._cpp_bridge.is_rings_bound
            )
            assert tr._tv_ring.v_tok_ext is not None and tr._tv_ring.v_tok_ext.shape[-1] == 16
            assert all(bool(jnp.all(jnp.isfinite(v))) for v in st.actor.values()), (
                f"gen {gen_i}: non-finite actor weight"
            )
            assert all(bool(jnp.all(jnp.isfinite(v))) for v in st.privq.values()), (
                f"gen {gen_i}: non-finite privq weight"
            )
            if gen_i == 1:
                assert tr._tv_ring.pending_count() > 0 or tr._tv_ring.v_fill > 0, (
                    "gen 1 must capture TV snapshots into TvHostRingBridge"
                )
                assert tr._last_gen_skipped_priv_extra is False, (
                    f"gen 1 expected pre-TV full slab (v_fill={tr._tv_ring.v_fill})"
                )
            else:
                assert tr._tv_ring.v_fill >= tr._tv_min_fill, (
                    f"gen 2 must cross _tv_min_fill={tr._tv_min_fill}, got v_fill={tr._tv_ring.v_fill}"
                )
                assert tr._last_gen_skipped_priv_extra is True, (
                    f"gen 2 must flip skip_crit_slab & skip_priv_extra=True "
                    f"(v_fill={tr._tv_ring.v_fill}, tv_min_fill={tr._tv_min_fill})"
                )

        assert int(np.count_nonzero(tr._tv_ring.v_tok_ext[: tr._tv_ring.v_fill])) > 0, (
            "Expected non-zero wire_version=8 v_tok_ext rows committed via TvHostRingBridge"
        )
        m2 = metrics_by_gen[2]
        print(
            "[PASS] test_h_phase2b_arm_a_wave57_sol "
            f"(v_fill={tr._tv_ring.v_fill}, skip_priv={skip_priv_by_gen[1]}->{skip_priv_by_gen[2]}, "
            f"si_w_max={m2['si_w_traj_max']:.4f}, si_ess={m2['si_ess_frac']:.4f}, "
            f"warmup_s={timings.get('total_s', 0.0):.2f})"
        )
    finally:
        tr.close()

    # Part 2: Direct TvHostRingBridge wire_version=8 (tok_ext [cap, 39, 16], ch_cand_feat=None)
    # capture+commit 0.00e+00 bitwise parity vs bridge-disabled ring (single + multi-utility)
    u4_def = np.array([1.0, 0.25, -0.35, -0.90], dtype=np.float32)
    mu_table = np.array(
        [
            [1.0, 0.25, -0.35, -0.90],
            [0.9, 0.40, -0.10, -1.20],
            [1.5, 0.00, -0.50, -1.00],
            [0.6, 0.30, 0.10, -1.00],
        ],
        dtype=np.float32,
    )
    bc_ar = np.arange(Bc, dtype=np.int32)
    for mu_mode in (False, True):
        pool_v8 = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=5810 + int(mu_mode),
            wire_version=wire_v,
        )
        _prep_south4_pool(
            pool_v8,
            num_cohorts=C,
            batch_per_cohort=Bc,
            seed_base=58100 + int(mu_mode) * 997,
            warmup_steps=46,
        )
        r_bridge = TerminalVerifiedRing(
            C,
            Bc,
            u4_def,
            capacity=256,
            unif_eval_cap=256,
            seed=5811,
            p_calib=0.75,
            c_tv=0.75,
            crn_group=1,
            wire_version=wire_v,
            multi_utility=mu_mode,
            uniform_train=True,
            use_cpp_bridge=True,
        )
        r_legacy = TerminalVerifiedRing(
            C,
            Bc,
            u4_def,
            capacity=256,
            unif_eval_cap=256,
            seed=5811,
            p_calib=0.75,
            c_tv=0.75,
            crn_group=1,
            wire_version=wire_v,
            multi_utility=mu_mode,
            uniform_train=True,
            use_cpp_bridge=False,
        )
        assert (
            r_bridge._cpp_bridge is not None
            and r_bridge._cpp_bridge.is_pool_bound
            and r_bridge._cpp_bridge.is_rings_bound
        )
        assert r_legacy._cpp_bridge is None
        assert r_bridge.v_tok_ext is not None and r_bridge.v_tok_ext.shape == (256, 39, 16)
        assert r_bridge.u_tok_ext is not None and r_bridge.u_tok_ext.shape == (256, 39, 16)
        assert r_bridge.v_ch_cf is None and r_bridge.u_ch_cf is None
        assert r_bridge._pool_ch_cf is None
        assert r_legacy.v_ch_cf is None and r_legacy.u_ch_cf is None

        # Exercise -1 free-slot exhaustion grow+rebind retry on wire_version=8 too
        init_pool_cap = r_bridge._pool_cap
        r_bridge._free_top = 2
        r_legacy._free_top = 2

        mu_rng = np.random.default_rng(5812)
        prof_by_c = [mu_rng.integers(0, 4, size=(Bc, 4), dtype=np.int32) for _ in range(C)]
        hero_rng = np.random.default_rng(5813)

        for t_i in range(24):
            for c_i in range(C):
                v = pool_v8.views(c_i)
                lc = np.maximum(np.asarray(v["legal_counts"], dtype=np.int32), 1)
                ch = ((bc_ar + t_i * 3 + c_i) % lc).astype(np.int32)
                hmask = hero_rng.random(Bc) < 0.80
                prof_arg = prof_by_c[c_i] if mu_mode else None
                tab_arg = mu_table if mu_mode else None
                n_b = r_bridge.capture_uniform_cpp_into(
                    pool_v8,
                    c_i,
                    ch,
                    hero_mask=hmask,
                    u4_seat_prof_c=prof_arg,
                    mu_u4_table=tab_arg,
                )
                n_l = r_legacy.capture_uniform_cpp_into(
                    pool_v8,
                    c_i,
                    ch,
                    hero_mask=hmask,
                    u4_seat_prof_c=prof_arg,
                    mu_u4_table=tab_arg,
                )
                assert n_b == n_l, f"v8 mu={mu_mode} t={t_i} c={c_i}: n_sel {n_b} != {n_l}"
                act = np.asarray(v["cand_action_id_bk"][bc_ar, ch], dtype=np.int32)
                pool_v8.step_and_encode(c_i, act, True, True, skip_compact=True)
                vn = pool_v8.views(c_i)
                td = np.asarray(vn["term_done"], dtype=np.bool_)
                if bool(np.any(td)):
                    rk4 = np.asarray(vn["term_rank4"], dtype=np.int32)
                    c_b = r_bridge.commit_terminals(c_i, td, rk4)
                    c_l = r_legacy.commit_terminals(c_i, td, rk4)
                    assert c_b == c_l, f"v8 mu={mu_mode} t={t_i} c={c_i}: commit {c_b} != {c_l}"

        synth_rk4 = np.tile(np.array([[2, 0, 3, 1]], dtype=np.int32), (Bc, 1))
        all_td = np.ones((Bc,), dtype=np.bool_)
        for c_i in range(C):
            assert r_bridge.commit_terminals(c_i, all_td, synth_rk4) == r_legacy.commit_terminals(
                c_i, all_td, synth_rk4
            )
        assert r_bridge._pool_cap > init_pool_cap, "Expected v8 -1 free-slot grow+rebind retry"
        assert r_bridge.v_committed_total > r_bridge.cap
        assert r_bridge.u_committed_total > r_bridge.unif_cap
        assert int(np.count_nonzero(r_bridge.v_tok_ext)) > 0
        assert int(np.count_nonzero(r_bridge.u_tok_ext)) > 0
        _assert_tv_rings_bit_exact(r_bridge, r_legacy, tag=f"tv_bridge_v8_mu={mu_mode}")

    print(
        "[PASS] test_h_phase2b_all_arms_wave57_sol_integration "
        "(Arm A 2-gen + TvHostRingBridge wire_version=8 0.00e+00 bitwise parity)"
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


def test_j_wave70_pass5_bc256_path2_and_zero_ovf_recompile() -> None:
    """Verify Wave-70 Pass-5: Path-2 Bc=256 3-opp parity + zero-recompile overflow warmup."""
    import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

    # Wave-65-Audit P2-5: _block_if_not_ready(None) fast-path must be a safe no-op.
    _block_if_not_ready(None)

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assets_dir = os.path.join(repo_root, "mahcu", "assets")
    Bc = 256
    C = 2
    T = 16
    K = 8  # Path-2: Bc=256, K=8 -> K_pipe=2, B_pipe=512, B_micro=2048
    wire_v = 7
    dev = jax.devices()[0]
    a_cfg, q_cfg = _fast_cfgs(wire_version=wire_v)
    ap = init_model_params(a_cfg, seed=7001)
    qp = init_model_params(q_cfg, seed=7002)
    opps_3 = [init_model_params(a_cfg, seed=7003 + i) for i in range(3)]

    rl_path2 = V72RlConfig(
        gens=1,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=2,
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
        league_table_mix=(0.70, 0.10, 0.05, 0.15),
    )

    st_f = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=7010, device=dev, use_muon=False, opt_mode="adamw"
    )
    st_r = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=7010, device=dev, use_muon=False, opt_mode="adamw"
    )
    tr_f = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_path2, pack_steps=K, device=dev, seed=7011, auto_warmup_compile=False
    )
    tr_r = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_path2, pack_steps=K, device=dev, seed=7011, auto_warmup_compile=False
    )
    prev_disable_env = os.environ.get("HYDRA3_DISABLE_1BARRIER_STEP_PACK")
    try:
        # (a) Verify Path-2 Bc=256 geometry & zero-hero-overflow capacities
        assert tr_f._resolve_pipe_k(can_pipeline=True, pipe_mode="flat_split_bf16") == 2, (
            f"Expected K_pipe=2 for Bc=256, K=8; got "
            f"{tr_f._resolve_pipe_k(can_pipeline=True, pipe_mode='flat_split_bf16')}"
        )
        assert tr_f._b_hero_3 == 256, f"Expected _b_hero_3==256 (0% hero ovf), got {tr_f._b_hero_3}"
        assert tr_f._b_hero in (252, 256), f"Expected _b_hero in (252, 256), got {tr_f._b_hero}"
        assert K * Bc == 2048
        assert (C * 512) // K == 128

        pool_f = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=7012,
            wire_version=wire_v,
        )
        pool_r = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=7012,
            wire_version=wire_v,
        )
        os.environ["HYDRA3_DISABLE_1BARRIER_STEP_PACK"] = "0"
        st_f, m_f = tr_f.run_generation(st_f, pool_f, gen=1, league_pool=opps_3)
        os.environ["HYDRA3_DISABLE_1BARRIER_STEP_PACK"] = "1"
        st_r, m_r = tr_r.run_generation(st_r, pool_r, gen=1, league_pool=opps_3)

        assert tr_f._last_gen_used_1barrier_3opp_step_pack is True
        assert tr_f._last_gen_used_pipelined_sweep is True
        assert tr_f._last_gen_pipelined_k == 2
        assert tr_r._last_gen_used_1barrier_3opp_step_pack is False
        assert tr_r._last_gen_used_pipelined_sweep is True
        assert m_f["nonfinite"] == 0.0 and m_r["nonfinite"] == 0.0

        actor_diff = max(float(jnp.max(jnp.abs(st_f.actor[k] - st_r.actor[k]))) for k in st_f.actor)
        privq_diff = max(float(jnp.max(jnp.abs(st_f.privq[k] - st_r.privq[k]))) for k in st_f.privq)
        assert actor_diff == 0.0, f"Path-2 Bc=256 1-barrier actor diff={actor_diff}"
        assert privq_diff == 0.0, f"Path-2 Bc=256 1-barrier privq diff={privq_diff}"
        assert tr_f._tv_ring is not None and tr_r._tv_ring is not None
        _assert_tv_rings_bit_exact(tr_f._tv_ring, tr_r._tv_ring, tag="w70_bc256_path2")
        print(
            "  [PASS-a] Path-2 Bc=256 C=2 T=16 K=8 (K_pipe=2, B_pipe=512, "
            f"_b_hero_3={tr_f._b_hero_3}, _b_hero={tr_f._b_hero}, "
            "1-barrier vs 2-barrier diff=0.00e+00)"
        )
    finally:
        if prev_disable_env is None:
            os.environ.pop("HYDRA3_DISABLE_1BARRIER_STEP_PACK", None)
        else:
            os.environ["HYDRA3_DISABLE_1BARRIER_STEP_PACK"] = prev_disable_env
        tr_f.close()
        tr_r.close()

    # (b) Verify warmup_compile pre-warms full_w8 + ovf_merge_slot + ovf_pad_lp + _actor_ro
    # and delivers ZERO mid-run cache misses & ZERO lazy _pack_actor_ro calls on forced multi_slot_ovf!
    rl_ovf = V72RlConfig(
        gens=1,
        batch_per_cohort=128,
        num_cohorts=2,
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
        kl_ema_beta=0.04,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.70, 0.10, 0.05, 0.15),
    )
    st_w = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=7020, device=dev, use_muon=False, opt_mode="adamw"
    )
    tr_w = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_ovf, pack_steps=4, device=dev, seed=7021, auto_warmup_compile=False
    )
    try:
        # Install a lightweight spy _pack_actor_ro to prove warmup_compile pre-packs & caches
        # state.actor so run_generation never lazily calls _pack_actor_ro during overflow ticks.
        pack_ro_calls = 0
        orig_pack_actor_ro = tr_w._pack_actor_ro

        def _spy_pack_actor_ro(p: dict[str, jax.Array]) -> dict[str, jax.Array]:
            nonlocal pack_ro_calls
            pack_ro_calls += 1
            if orig_pack_actor_ro is not None:
                return orig_pack_actor_ro(p)
            return p

        tr_w._pack_actor_ro = _spy_pack_actor_ro
        assert tr_w._rollout_step_league_full_w8._cache_size() == 0
        assert tr_w._ovf_merge_slot._cache_size() == 0
        assert tr_w._ovf_pad_lp._cache_size() == 0

        orig_strag = tr_w._b_strag
        tr_w._b_strag = 0
        try:
            timings = tr_w.warmup_compile(
                st_w,
                league_opp=opps_3[0],
                use_host_partition=True,
                use_flat_rollout=True,
                use_flat_raw_k=True,
                flat_part_slices_fn=mext.flat_part_slices,
                flat_part4_slices_fn=mext.flat_part4_slices,
                flat_raw_k_slices_fn=mext.flat_raw_k_slices,
                has_raw_k_slot_views=True,
                use_flat_rollout_split=True,
                force_on_cpu=True,
            )
        finally:
            tr_w._b_strag = orig_strag

        assert "compile_rollout_league_full_s" in timings
        assert "compile_ovf_merge_slot_s" in timings
        assert "compile_ovf_pad_lp_s" in timings
        assert "prime_ovf_dispatch_s" in timings
        assert tr_w._actor_ro_cache is not None and tr_w._actor_ro_cache[0] is st_w.actor
        assert pack_ro_calls == 1, f"Expected 1 warmup _pack_actor_ro call, got {pack_ro_calls}"

        full_cs_before = tr_w._rollout_step_league_full_w8._cache_size()
        merge_cs_before = tr_w._ovf_merge_slot._cache_size()
        pad_cs_before = tr_w._ovf_pad_lp._cache_size()
        assert full_cs_before == 1, f"Expected full_w8 cache_size==1, got {full_cs_before}"
        assert merge_cs_before == 1, f"Expected ovf_merge_slot cache_size==1, got {merge_cs_before}"
        assert pad_cs_before == 1, f"Expected ovf_pad_lp cache_size==1, got {pad_cs_before}"

        # Force every tick through multi_slot_ovf / full_league_ovf (valid positive 24-aligned cap
        # far below E[n_hero]~107 on Bc=128) and verify 0 mid-run cache misses & 0 lazy actor packs.
        tr_w._b_hero_3 = 24
        tr_w._b_hero = 24
        pool_ovf = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=128,
            num_cohorts=2,
            num_threads=2,
            seed=7022,
            wire_version=wire_v,
        )
        # Count _pack_actor_ro calls for state.actor only (opp slots pack once upfront pre-rollout).
        actor_pack_during_roll = 0
        orig_with_ro = tr_w._with_actor_ro

        def _spy_with_actor_ro(p: dict[str, jax.Array], *, cache_kind: str = "") -> Any:
            nonlocal actor_pack_during_roll
            if cache_kind == "actor" and (
                tr_w._actor_ro_cache is None or tr_w._actor_ro_cache[0] is not p
            ):
                actor_pack_during_roll += 1
            return orig_with_ro(p, cache_kind=cache_kind)

        tr_w._with_actor_ro = _spy_with_actor_ro  # type: ignore[method-assign]
        _, m_ovf = tr_w.run_generation(st_w, pool_ovf, gen=1, league_pool=opps_3)
        assert m_ovf["nonfinite"] == 0.0
        assert actor_pack_during_roll == 0, (
            f"Expected 0 lazy _actor_ro packs during forced overflow gen, got {actor_pack_during_roll}"
        )
        assert tr_w._rollout_step_league_full_w8._cache_size() == full_cs_before, (
            "Mid-run cache miss on _rollout_step_league_full_w8 during forced overflow!"
        )
        assert tr_w._ovf_merge_slot._cache_size() == merge_cs_before, (
            "Mid-run cache miss on _ovf_merge_slot during forced overflow!"
        )
        assert tr_w._ovf_pad_lp._cache_size() == pad_cs_before, (
            "Mid-run cache miss on _ovf_pad_lp during forced overflow!"
        )
        print(
            "  [PASS-b] warmup_compile zero-recompile overflow priming "
            f"(full_w8/merge/pad cache_size={full_cs_before}/{merge_cs_before}/{pad_cs_before} "
            f"-> unchanged across forced multi_slot_ovf, lazy_actor_ro_packs=0, "
            f"prime_s={timings['prime_ovf_dispatch_s']:.3f})"
        )
    finally:
        tr_w.close()
    print("[PASS] test_j_wave70_pass5_bc256_path2_and_zero_ovf_recompile")


def main() -> None:
    t0 = time.perf_counter()
    for fn in (
        test_a_fast_serial_worker,
        test_b_batched_device_put_parity_and_safety,
        test_c_raw_uint32_rng_key_rollout_parity,
        test_d_triple_buffer_and_decoupled_pipe_exec,
        test_e_batched_kyoku_outcomes_league_ring_and_ds4_tpu,
        test_f_skip_priv_extra_pure_tv_parity_and_guards,
        test_g_wave57a_tv_bridge_and_1barrier_step_pack_parity,
        test_h_phase2b_all_arms_wave57_sol_integration,
        test_i_wave64_pass4_sol_3opp_1barrier_and_launch_gate,
        test_j_wave70_pass5_bc256_path2_and_zero_ovf_recompile,
    ):
        ts = time.perf_counter()
        fn()
        print(f"  -> {fn.__name__} took {time.perf_counter() - ts:.2f}s")
    print(f"ALL WAVE-57 SOL PARITY TESTS PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
