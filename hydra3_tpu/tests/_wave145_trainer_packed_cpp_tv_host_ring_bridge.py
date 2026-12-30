from __future__ import annotations

try:
    from _wave145_trainer_packed_common import (
        _REPO_ROOT,
        PRIV_EXTRA_COLS,
        TOK_EXT_COLS_V73,
        TOK_META_ROWS,
        TOK_TILE_U32_COLS,
        WIRE_VERSION_V8,
        Any,
        Hydra3TpuTrainer,
        V72RlConfig,
        _assert_raises,
        _make_tiny_model_cfgs,
        create_mahcu_tpu_pool,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        unpack_tok_pub_packed_jax,
    )
    from _wave145_trainer_packed_cpp_direct_bridge import _packed_cpp_direct_bridge_parity
except ModuleNotFoundError:
    from tests._wave145_trainer_packed_common import (
        _REPO_ROOT,
        PRIV_EXTRA_COLS,
        TOK_EXT_COLS_V73,
        TOK_META_ROWS,
        TOK_TILE_U32_COLS,
        WIRE_VERSION_V8,
        Any,
        Hydra3TpuTrainer,
        V72RlConfig,
        _assert_raises,
        _make_tiny_model_cfgs,
        create_mahcu_tpu_pool,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        unpack_tok_pub_packed_jax,
    )
    from tests._wave145_trainer_packed_cpp_direct_bridge import _packed_cpp_direct_bridge_parity


def test_packed_cpp_tv_host_ring_bridge_parity() -> None:
    """Wave-146F-Py: packed C++ TvHostRingBridge parity (wv=6/8, mu=F/T, grow+rebind, wrap, delta sync, E2E, guards)."""
    try:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
    except ImportError:
        print("[SKIP] _mahcu_tpu_ext not available in this Python environment")
        return
    if not (
        hasattr(mext, "TvHostRingBridge") and hasattr(mext.TvHostRingBridge, "is_packed_tok_pub")
    ):
        print("[SKIP] _mahcu_tpu_ext TvHostRingBridge lacks Wave-146 packed_tok_pub support")
        return

    tables_dir = _REPO_ROOT / "mahcu" / "assets"
    if not tables_dir.is_dir():
        print(f"[SKIP] tables_dir missing: {tables_dir}")
        return

    bc = 64
    c_num = 1
    cap = 256
    dev = jax.devices()[0]
    u4_np = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)
    mu_u4_tbl = np.array(
        [
            [1.0, 0.6, 0.0, -1.2],
            [1.432023, 0.1, -0.344008, -0.788015],
            [0.579565, 0.579565, 0.579565, -1.338695],
        ],
        dtype=np.float32,
    )
    td_all = np.ones((bc,), dtype=np.bool_)
    rk4_all = np.tile(np.array([[0, 1, 2, 3]], dtype=np.int32), (bc, 1))
    bc_ar = np.arange(bc, dtype=np.int32)

    # 1. Direct bridge (use_cpp_bridge=True) vs fallback (use_cpp_bridge=False) vs unpacked (packed_tok_pub=False)
    #    0-bit parity across wv in (6, 8) and multi_utility in (False, True), forcing -1 grow+rebind retry,
    #    verified ring wrap-around (>256 commits), and sync_verified_to_device delta sync.
    _packed_cpp_direct_bridge_parity(
        mext,
        tables_dir,
        bc,
        c_num,
        cap,
        dev,
        u4_np,
        mu_u4_tbl,
        td_all,
        rk4_all,
        bc_ar,
    )

    # 2. Live E2E Hydra3TpuTrainer.run_generation with tv_uniform_train=True, wire_version=8,
    #    and async _tv_worker capture + commit using native packed TvHostRingBridge!
    horizon = 4
    pack_steps = 2
    b_micro = pack_steps * bc  # 128
    actor_cfg_v8, privq_cfg_v8 = _make_tiny_model_cfgs(wire_version=WIRE_VERSION_V8)
    e2e_kw: dict[str, Any] = {
        "gens": 4,
        "batch_per_cohort": bc,
        "num_cohorts": c_num,
        "horizon": horizon,
        "ppo_epochs": 1,
        "num_minibatches": 1,
        "use_muon": False,
        "opt_mode": "adamw",
        "use_q_boost": False,
        "alpha_q_start": 0.0,
        "alpha_q_end": 0.0,
        "b1_weight": 0.0,
        "b2_weight": 0.0,
        "kl_ema_beta": 0.01,
        "q_rk4_weight": 0.0,
        "q_mse_weight": 0.0,
        "rank4_weight": 1.0,
        "hlgauss_weight": 0.15,
        "tv_critic_slots": 4,
        "tv_critic_cap": cap,
        "tv_batch_size": b_micro,
        "tv_min_fill": b_micro,
        "tv_critic_weight": 0.25,
        "tv_critic_passes": 1,
        "tv_c_train": 1.0,
        "tv_p_calib": 1.0,
        "tv_uniform_train": True,
        "critic_rollout_weight": 1.0,
        "wire_version": WIRE_VERSION_V8,
    }
    rl_u8 = V72RlConfig(**e2e_kw, packed_tok_pub=False)
    rl_p8 = V72RlConfig(**e2e_kw, packed_tok_pub=True)
    pool_u8 = create_mahcu_tpu_pool(
        mext.MahCuTpuPool,
        str(tables_dir),
        bc,
        c_num,
        2,
        14688,
        0,
        16,
        wire_version=WIRE_VERSION_V8,
        packed_tok_pub=False,
    )
    pool_p8 = create_mahcu_tpu_pool(
        mext.MahCuTpuPool,
        str(tables_dir),
        bc,
        c_num,
        2,
        14688,
        0,
        16,
        wire_version=WIRE_VERSION_V8,
        packed_tok_pub=True,
    )
    pool_u8.reset_cohort(0, True)
    pool_p8.reset_cohort(0, True)

    ap8 = init_model_params(actor_cfg_v8, seed=801)
    qp8 = init_model_params(privq_cfg_v8, seed=802)
    st_u8 = make_initial_train_state(
        ap8, qp8, actor_cfg_v8, privq_cfg_v8, seed=803, use_muon=False, opt_mode="adamw"
    )
    st_p8 = make_initial_train_state(
        ap8, qp8, actor_cfg_v8, privq_cfg_v8, seed=803, use_muon=False, opt_mode="adamw"
    )
    tr_u8 = Hydra3TpuTrainer(
        actor_cfg_v8, privq_cfg_v8, rl_u8, pack_steps=pack_steps, auto_warmup_compile=False
    )
    tr_p8 = Hydra3TpuTrainer(
        actor_cfg_v8, privq_cfg_v8, rl_p8, pack_steps=pack_steps, auto_warmup_compile=False
    )
    try:
        assert tr_p8._tv_ring is not None and tr_u8._tv_ring is not None
        assert tr_p8._tv_worker is not None and tr_u8._tv_worker is not None
        assert tr_p8._tv_ring._cpp_bridge is not None
        assert tr_p8._tv_ring._cpp_bridge.is_packed_tok_pub is True

        st_u8, _ = tr_u8.run_generation(st_u8, pool_u8, gen=1)
        st_p8, _ = tr_p8.run_generation(st_p8, pool_p8, gen=1)
        assert tr_p8._last_gen_used_cpp_tv_uniform_into is True
        assert tr_u8._last_gen_used_cpp_tv_uniform_into is True
        assert tr_p8._last_gen_used_pipelined_sweep is True
        assert tr_p8._last_gen_used_donated_raw1_ring is True
        assert tr_u8._last_gen_used_donated_raw1_ring is True
        assert tr_p8._use_contig_tv is True
        assert tr_p8._last_gen_used_lean_raw1 is True

        max_a1 = max(float(jnp.max(jnp.abs(st_u8.actor[k] - st_p8.actor[k]))) for k in st_u8.actor)
        max_q1 = max(float(jnp.max(jnp.abs(st_u8.privq[k] - st_p8.privq[k]))) for k in st_u8.privq)
        assert max_a1 == 0.0 and max_q1 == 0.0

        # Commit terminals on both rings via C++ commit_slots_direct and check 0.000e+00 parity.
        n_cu = tr_u8._tv_ring.commit_terminals(0, td_all, rk4_all)
        n_cp = tr_p8._tv_ring.commit_terminals(0, td_all, rk4_all)
        assert n_cu == n_cp and tr_p8._tv_ring.v_fill >= b_micro
        vf8 = tr_p8._tv_ring.v_fill
        uf8 = tr_p8._tv_ring.u_fill
        assert tr_p8._tv_ring.v_tok_tile is not None and tr_p8._tv_ring.v_tok_meta is not None
        assert tr_p8._tv_ring.u_tok_tile is not None and tr_p8._tv_ring.u_tok_meta is not None
        v_diff8 = float(
            jnp.max(
                jnp.abs(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(tr_u8._tv_ring.v_tok_pub[:vf8]), jnp.bfloat16
                    ).astype(jnp.float32)
                    - unpack_tok_pub_packed_jax(
                        jnp.asarray(tr_p8._tv_ring.v_tok_tile[:vf8]),
                        jnp.asarray(tr_p8._tv_ring.v_tok_meta[:vf8]),
                    ).astype(jnp.float32)
                )
            )
        )
        u_diff8 = float(
            jnp.max(
                jnp.abs(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(tr_u8._tv_ring.u_tok_pub[:uf8]), jnp.bfloat16
                    ).astype(jnp.float32)
                    - unpack_tok_pub_packed_jax(
                        jnp.asarray(tr_p8._tv_ring.u_tok_tile[:uf8]),
                        jnp.asarray(tr_p8._tv_ring.u_tok_meta[:uf8]),
                    ).astype(jnp.float32)
                )
            )
        )
        assert v_diff8 == 0.0 and u_diff8 == 0.0

        # Gen 2 exercises packed TV sync + unified TV critic_mb_step + async _tv_worker capture.
        st_u8, _ = tr_u8.run_generation(st_u8, pool_u8, gen=2)
        st_p8, _ = tr_p8.run_generation(st_p8, pool_p8, gen=2)
        max_a2 = max(float(jnp.max(jnp.abs(st_u8.actor[k] - st_p8.actor[k]))) for k in st_u8.actor)
        max_q2 = max(float(jnp.max(jnp.abs(st_u8.privq[k] - st_p8.privq[k]))) for k in st_u8.privq)
        assert max_a2 == 0.0 and max_q2 == 0.0

        ub_u8 = tr_u8._tv_ring.sample_uniform_eval_batch_split(8, dev)
        ub_p8 = tr_p8._tv_ring.sample_uniform_eval_batch_split(8, dev)
        ev_u8 = tr_u8._tv_unif_eval(st_u8.privq_ema, *ub_u8)
        ev_p8 = tr_p8._tv_unif_eval(st_p8.privq_ema, (ub_p8[0], ub_p8[1]), *ub_p8[2:])
        assert float(jnp.abs(ev_u8["tv_v_rk4_ce"] - ev_p8["tv_v_rk4_ce"])) == 0.0

        # 3. Negative nanobind & Python guards.
        ch_z = np.zeros((bc,), dtype=np.int32)
        _assert_raises(
            ValueError,
            "packed pool",
            lambda: tr_p8._tv_ring.capture_uniform_cpp_into(pool_u8, 0, ch_z),  # type: ignore[union-attr]
        )
        _assert_raises(
            ValueError,
            "packed pool",
            lambda: tr_u8._tv_ring.capture_uniform_cpp_into(pool_p8, 0, ch_z),  # type: ignore[union-attr]
        )

        br_neg = mext.TvHostRingBridge(u4_np)
        p_tok = np.zeros((16, 39, 128), dtype=np.uint16)
        p_tile = np.zeros((16, TOK_TILE_U32_COLS), dtype=np.uint32)
        p_meta = np.zeros((16, TOK_META_ROWS, 128), dtype=np.uint16)
        p_priv = np.zeros((16, 39, PRIV_EXTRA_COLS), dtype=np.uint16)
        p_ev = np.zeros((16, 72), dtype=np.uint32)
        p_el = np.zeros((16,), dtype=np.int32)
        p_desc = np.zeros((16, 16), dtype=np.int8)
        p_seat = np.zeros((16,), dtype=np.int8)
        p_ret = np.zeros((16,), dtype=np.float32)
        p_rk4 = np.zeros((16, 4, 4), dtype=np.float32)

        def _assert_cpp_err(fn: Any) -> None:
            try:
                fn()
            except (ValueError, RuntimeError):
                return
            raise AssertionError("Expected ValueError or RuntimeError from C++ guard")

        # bind_pending_pool XOR violations
        _assert_cpp_err(
            lambda: br_neg.bind_pending_pool(
                p_tok,
                p_priv,
                p_ev,
                p_el,
                p_desc,
                p_seat,
                pool_tok_tile=p_tile,
                pool_tok_meta=p_meta,
            )
        )
        _assert_cpp_err(
            lambda: br_neg.bind_pending_pool(
                None, p_priv, p_ev, p_el, p_desc, p_seat, pool_tok_tile=p_tile, pool_tok_meta=None
            )
        )
        _assert_cpp_err(lambda: br_neg.bind_pending_pool(None, p_priv, p_ev, p_el, p_desc, p_seat))

        # bind_verified_rings mixed unpacked/packed violations
        _assert_cpp_err(
            lambda: br_neg.bind_verified_rings(
                p_tok,
                p_priv,
                p_ev,
                p_el,
                p_desc,
                None,
                p_priv,
                p_ev,
                p_el,
                p_desc,
                v_ret=p_ret,
                v_rk4=p_rk4,
                u_ret=p_ret,
                u_rk4=p_rk4,
                u_tok_tile=p_tile,
                u_tok_meta=p_meta,
            )
        )
        _assert_cpp_err(
            lambda: br_neg.bind_verified_rings(
                None,
                p_priv,
                p_ev,
                p_el,
                p_desc,
                None,
                p_priv,
                p_ev,
                p_el,
                p_desc,
                v_ret=p_ret,
                v_rk4=p_rk4,
                u_ret=p_ret,
                u_rk4=p_rk4,
                v_tok_tile=p_tile,
                v_tok_meta=p_meta,
                u_tok_tile=p_tile,
                u_tok_meta=None,
            )
        )
        br_neg.unbind()

        # select_tv_uniform_into mismatched unpacked/packed pool guards
        gid_s = np.empty((bc,), dtype=np.int32)
        tok_s = np.empty((bc, 39, 128), dtype=np.uint16)
        tile_s = np.empty((bc, TOK_TILE_U32_COLS), dtype=np.uint32)
        meta_s = np.empty((bc, TOK_META_ROWS, 128), dtype=np.uint16)
        priv_s = np.empty((bc, 39, PRIV_EXTRA_COLS), dtype=np.uint16)
        ev_s = np.empty((bc, 72), dtype=np.uint32)
        el_s = np.empty((bc,), dtype=np.int32)
        desc_s = np.empty((bc, 16), dtype=np.int8)
        seat_s = np.empty((bc,), dtype=np.int8)
        w_s = np.ones((bc,), dtype=np.float32)
        ext_s = np.empty((bc, 39, TOK_EXT_COLS_V73), dtype=np.uint16)
        _assert_cpp_err(
            lambda: pool_u8.select_tv_uniform_into(
                0,
                1.0,
                1.0,
                1,
                bc,
                1234,
                gid_s,
                ch_local=ch_z,
                out_tok_pub=None,
                out_priv_extra=priv_s,
                out_events=ev_s,
                out_event_lens=el_s,
                out_ch_desc=desc_s,
                out_seat=seat_s,
                out_weight=w_s,
                out_tok_ext=ext_s,
                out_tok_tile_u32=tile_s,
                out_tok_meta_u16=meta_s,
            )
        )
        # Packed pool intentionally supports unpacking into out_tok_pub (TEST 43 contract):
        # verify exact 0-bit parity vs unpacked pool, and verify out_tok_meta_u16-only on unpacked
        # pool also raises.
        tok_u = np.zeros_like(tok_s)
        n_p = int(
            pool_p8.select_tv_uniform_into(
                0,
                1.0,
                1.0,
                1,
                bc,
                1234,
                gid_s,
                ch_local=ch_z,
                out_tok_pub=tok_s,
                out_priv_extra=priv_s,
                out_events=ev_s,
                out_event_lens=el_s,
                out_ch_desc=desc_s,
                out_seat=seat_s,
                out_weight=w_s,
                out_tok_ext=ext_s,
            )
        )
        n_u = int(
            pool_u8.select_tv_uniform_into(
                0,
                1.0,
                1.0,
                1,
                bc,
                1234,
                gid_s,
                ch_local=ch_z,
                out_tok_pub=tok_u,
                out_priv_extra=priv_s,
                out_events=ev_s,
                out_event_lens=el_s,
                out_ch_desc=desc_s,
                out_seat=seat_s,
                out_weight=w_s,
                out_tok_ext=ext_s,
            )
        )
        assert n_p == n_u and n_p > 0
        assert np.array_equal(tok_s[:n_p], tok_u[:n_u])
        _assert_cpp_err(
            lambda: pool_u8.select_tv_uniform_into(
                0,
                1.0,
                1.0,
                1,
                bc,
                1234,
                gid_s,
                ch_local=ch_z,
                out_tok_pub=None,
                out_tok_meta_u16=meta_s,
            )
        )
    finally:
        tr_u8.close()
        tr_p8.close()
