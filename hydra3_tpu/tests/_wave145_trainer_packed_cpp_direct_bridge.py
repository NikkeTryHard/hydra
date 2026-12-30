from __future__ import annotations

try:
    from _wave145_trainer_packed_common import (
        WIRE_VERSION_V8,
        WIRE_VERSION_V72,
        Any,
        Path,
        TerminalVerifiedRing,
        create_mahcu_tpu_pool,
        jax,
        jnp,
        np,
        unpack_tok_pub_packed_jax,
    )
except ModuleNotFoundError:
    from tests._wave145_trainer_packed_common import (
        WIRE_VERSION_V8,
        WIRE_VERSION_V72,
        Any,
        Path,
        TerminalVerifiedRing,
        create_mahcu_tpu_pool,
        jax,
        jnp,
        np,
        unpack_tok_pub_packed_jax,
    )


def _packed_cpp_direct_bridge_parity(
    mext: Any,
    tables_dir: Path,
    bc: int,
    c_num: int,
    cap: int,
    dev: Any,
    u4_np: Any,
    mu_u4_tbl: Any,
    td_all: Any,
    rk4_all: Any,
    bc_ar: Any,
) -> None:
    for wv in (WIRE_VERSION_V72, WIRE_VERSION_V8):
        for use_mu in (False, True):
            pool_pk = create_mahcu_tpu_pool(
                mext.MahCuTpuPool,
                str(tables_dir),
                bc,
                c_num,
                2,
                14600 + wv * 10 + int(use_mu),
                0,
                16,
                wire_version=wv,
                packed_tok_pub=True,
            )
            pool_unp = create_mahcu_tpu_pool(
                mext.MahCuTpuPool,
                str(tables_dir),
                bc,
                c_num,
                2,
                14600 + wv * 10 + int(use_mu),
                0,
                16,
                wire_version=wv,
                packed_tok_pub=False,
            )
            pool_pk.reset_cohort(0, True)
            pool_unp.reset_cohort(0, True)

            tv_br = TerminalVerifiedRing(
                c_num,
                bc,
                u4_np,
                capacity=cap,
                unif_eval_cap=cap,
                seed=777,
                c_tv=1.0,
                p_calib=1.0,
                wire_version=wv,
                multi_utility=use_mu,
                uniform_train=True,
                use_cpp_bridge=True,
                packed_tok_pub=True,
            )
            tv_fb = TerminalVerifiedRing(
                c_num,
                bc,
                u4_np,
                capacity=cap,
                unif_eval_cap=cap,
                seed=777,
                c_tv=1.0,
                p_calib=1.0,
                wire_version=wv,
                multi_utility=use_mu,
                uniform_train=True,
                use_cpp_bridge=False,
                packed_tok_pub=True,
            )
            tv_unp = TerminalVerifiedRing(
                c_num,
                bc,
                u4_np,
                capacity=cap,
                unif_eval_cap=cap,
                seed=777,
                c_tv=1.0,
                p_calib=1.0,
                wire_version=wv,
                multi_utility=use_mu,
                uniform_train=True,
                use_cpp_bridge=True,
                packed_tok_pub=False,
            )
            try:
                assert tv_br._cpp_bridge is not None
                assert tv_br._cpp_bridge.is_packed_tok_pub is True
                assert tv_fb._cpp_bridge is None
                assert tv_unp._cpp_bridge is not None
                assert tv_unp._cpp_bridge.is_packed_tok_pub is False

                # Force -1 free-slot exhaustion -> _grow_pool -> _bind_cpp_bridge_pool retry on tick 0.
                old_cap = tv_br._pool_cap
                tv_br._free_top = 2
                tv_fb._free_top = 2
                tv_unp._free_top = 2

                rng_mu = np.random.default_rng(146 + wv + int(use_mu))
                for t_i in range(6):
                    v_pk = pool_pk.views(0)
                    lcs = np.asarray(v_pk["legal_counts"], dtype=np.int32)
                    ch_local = np.zeros((bc,), dtype=np.int32)
                    prof_c = (
                        rng_mu.integers(0, mu_u4_tbl.shape[0], size=(bc, 4), dtype=np.int32)
                        if use_mu
                        else None
                    )
                    mu_arg = mu_u4_tbl if use_mu else None
                    s_seed = 2000 + t_i
                    n_br = tv_br.capture_uniform_cpp_into(
                        pool_pk,
                        0,
                        ch_local,
                        step_seed=s_seed,
                        u4_seat_prof_c=prof_c,
                        mu_u4_table=mu_arg,
                    )
                    n_fb = tv_fb.capture_uniform_cpp_into(
                        pool_pk,
                        0,
                        ch_local,
                        step_seed=s_seed,
                        u4_seat_prof_c=prof_c,
                        mu_u4_table=mu_arg,
                    )
                    n_unp = tv_unp.capture_uniform_cpp_into(
                        pool_unp,
                        0,
                        ch_local,
                        step_seed=s_seed,
                        u4_seat_prof_c=prof_c,
                        mu_u4_table=mu_arg,
                    )
                    assert n_br == n_fb == n_unp and n_br > 2
                    if t_i == 0:
                        assert tv_br._pool_cap > old_cap

                    c_br = tv_br.commit_terminals(0, td_all, rk4_all)
                    c_fb = tv_fb.commit_terminals(0, td_all, rk4_all)
                    c_unp = tv_unp.commit_terminals(0, td_all, rk4_all)
                    assert c_br == c_fb == c_unp == n_br

                    if t_i in (1, 3, 5):
                        tv_br.sync_verified_to_device(dev)

                    aid_bk = np.asarray(v_pk["cand_action_id_bk"], dtype=np.int32)
                    act_ids = np.where(lcs > 0, aid_bk[bc_ar, ch_local], np.int32(0))
                    pool_pk.step_and_encode(0, act_ids, True)
                    pool_unp.step_and_encode(0, act_ids, True)

                assert tv_br.v_committed_total > cap, "Expected v_* ring wrap-around"
                assert tv_br.v_fill == tv_fb.v_fill == tv_unp.v_fill == cap
                assert tv_br.v_ptr == tv_fb.v_ptr == tv_unp.v_ptr
                assert tv_br.u_fill == tv_fb.u_fill == tv_unp.u_fill > 0
                assert tv_br._sync_delta_chunks >= 2

                assert tv_br.v_tok_tile is not None and tv_br.v_tok_meta is not None
                assert tv_fb.v_tok_tile is not None and tv_fb.v_tok_meta is not None
                assert tv_br.u_tok_tile is not None and tv_br.u_tok_meta is not None
                assert tv_fb.u_tok_tile is not None and tv_fb.u_tok_meta is not None

                # 0-bit parity: direct packed bridge vs fallback packed select_tv_uniform_into.
                assert np.array_equal(tv_br.v_tok_tile, tv_fb.v_tok_tile)
                assert np.array_equal(tv_br.v_tok_meta, tv_fb.v_tok_meta)
                assert np.array_equal(tv_br.v_priv_ex, tv_fb.v_priv_ex)
                assert np.array_equal(tv_br.v_events, tv_fb.v_events)
                assert np.array_equal(tv_br.v_ev_lens, tv_fb.v_ev_lens)
                assert np.array_equal(tv_br.v_ch_desc, tv_fb.v_ch_desc)
                assert np.array_equal(tv_br.v_ret, tv_fb.v_ret)
                assert np.array_equal(tv_br.v_rk4, tv_fb.v_rk4)
                uf = tv_br.u_fill
                assert np.array_equal(tv_br.u_tok_tile[:uf], tv_fb.u_tok_tile[:uf])
                assert np.array_equal(tv_br.u_tok_meta[:uf], tv_fb.u_tok_meta[:uf])
                assert np.array_equal(tv_br.u_ret[:uf], tv_fb.u_ret[:uf])

                # 0-bit parity: packed bridge unpacked vs unpacked bridge.
                v_pk_u16 = np.asarray(
                    jax.lax.bitcast_convert_type(
                        unpack_tok_pub_packed_jax(
                            jnp.asarray(tv_br.v_tok_tile), jnp.asarray(tv_br.v_tok_meta)
                        ),
                        jnp.uint16,
                    )
                )
                assert np.array_equal(v_pk_u16, tv_unp.v_tok_pub)
                u_pk_u16 = np.asarray(
                    jax.lax.bitcast_convert_type(
                        unpack_tok_pub_packed_jax(
                            jnp.asarray(tv_br.u_tok_tile[:uf]), jnp.asarray(tv_br.u_tok_meta[:uf])
                        ),
                        jnp.uint16,
                    )
                )
                assert np.array_equal(u_pk_u16, tv_unp.u_tok_pub[:uf])
                assert np.array_equal(tv_br.v_priv_ex, tv_unp.v_priv_ex)
                assert np.array_equal(tv_br.v_events, tv_unp.v_events)
                assert np.array_equal(tv_br.v_ev_lens, tv_unp.v_ev_lens)
                assert np.array_equal(tv_br.v_ch_desc, tv_unp.v_ch_desc)
                assert np.array_equal(tv_br.v_ret, tv_unp.v_ret)
                assert np.array_equal(tv_br.v_rk4, tv_unp.v_rk4)
                if wv == WIRE_VERSION_V8:
                    assert tv_br.v_tok_ext is not None and tv_fb.v_tok_ext is not None
                    assert tv_unp.v_tok_ext is not None
                    assert np.array_equal(tv_br.v_tok_ext, tv_fb.v_tok_ext)
                    assert np.array_equal(tv_br.v_tok_ext, tv_unp.v_tok_ext)
                if use_mu:
                    assert tv_br.v_u4_act is not None and tv_fb.v_u4_act is not None
                    assert tv_unp.v_u4_act is not None
                    assert np.array_equal(tv_br.v_u4_act, tv_fb.v_u4_act)
                    assert np.array_equal(tv_br.v_u4_act, tv_unp.v_u4_act)

                # Device delta-synced ring matches host ring bit-for-bit after wrap-around.
                dev_ring = tv_br.sync_verified_to_device(dev)
                assert np.array_equal(np.asarray(dev_ring[0]), tv_br.v_tok_tile)
                assert np.array_equal(
                    np.asarray(jax.lax.bitcast_convert_type(dev_ring[1], jnp.uint16)),
                    tv_br.v_tok_meta,
                )
                assert np.array_equal(np.asarray(dev_ring[6]), tv_br.v_ret)
            finally:
                tv_br.close()
                tv_fb.close()
                tv_unp.close()
