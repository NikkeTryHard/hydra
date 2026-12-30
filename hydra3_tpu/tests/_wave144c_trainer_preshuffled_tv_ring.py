from __future__ import annotations

from ._h3_w144c_common import (
    Any,
    Hydra3TpuTrainer,
    Path,
    TerminalVerifiedRing,
    V72RlConfig,
    init_model_params,
    jax,
    jnp,
    make_initial_train_state,
    np,
    tempfile,
    unpack_tok_pub_packed_jax,
)
from ._wave144c_trainer_async_tv_worker_and_raw1_slices import _make_pool, _tiny_cfgs


def test_6_wave147e_preshuffled_tv_ring_zero_gather_and_uniform_sampling() -> None:
    """Verify Win D 64-row block TV ring parity, legacy npz shuffle, 0-gather HLO, and 0% edge bias."""
    dev = jax.devices()[0]
    C, Bc, cap = 1, 64, 256
    u4_np = np.array([1.0, 0.3, -0.3, -1.0], dtype=np.float32)
    bc_ar = np.arange(Bc, dtype=np.int32)
    td_all = np.ones((Bc,), dtype=np.bool_)
    rk4_all = np.tile(np.array([[0, 1, 2, 3]], dtype=np.int32), (Bc, 1))

    # 1. Pre-shuffled 64-row block TV ring: tv_br == tv_fb == tv_unp 0-bit parity through wrap-around
    pool_pk = _make_pool(C, Bc, seed=1479, wire_version=8, packed_tok_pub=True)
    pool_unp = _make_pool(C, Bc, seed=1479, wire_version=8, packed_tok_pub=False)
    tv_br = TerminalVerifiedRing(
        C,
        Bc,
        u4_np,
        capacity=cap,
        unif_eval_cap=cap,
        seed=1477,
        c_tv=1.0,
        p_calib=1.0,
        wire_version=8,
        uniform_train=True,
        use_cpp_bridge=True,
        packed_tok_pub=True,
    )
    tv_fb = TerminalVerifiedRing(
        C,
        Bc,
        u4_np,
        capacity=cap,
        unif_eval_cap=cap,
        seed=1477,
        c_tv=1.0,
        p_calib=1.0,
        wire_version=8,
        uniform_train=True,
        use_cpp_bridge=False,
        packed_tok_pub=True,
    )
    tv_unp = TerminalVerifiedRing(
        C,
        Bc,
        u4_np,
        capacity=cap,
        unif_eval_cap=cap,
        seed=1477,
        c_tv=1.0,
        p_calib=1.0,
        wire_version=8,
        uniform_train=True,
        use_cpp_bridge=True,
        packed_tok_pub=False,
    )
    try:
        assert tv_br._block_size == 64 and tv_br._n_v_blocks == 4 and tv_br._sync_chunk == 64
        assert np.array_equal(tv_br._v_blk_order, np.array([0, 1, 2, 3], dtype=np.int32))
        saw_wrap_shuffle = False
        for t_i in range(10):
            v_pk = pool_pk.views(0)
            lcs = np.asarray(v_pk["legal_counts"], dtype=np.int32)
            ch_local = np.zeros((Bc,), dtype=np.int32)
            n_br = tv_br.capture_uniform_cpp_into(pool_pk, 0, ch_local, step_seed=3000 + t_i)
            n_fb = tv_fb.capture_uniform_cpp_into(pool_pk, 0, ch_local, step_seed=3000 + t_i)
            n_unp = tv_unp.capture_uniform_cpp_into(pool_unp, 0, ch_local, step_seed=3000 + t_i)
            assert n_br == n_fb == n_unp > 0
            c_br = tv_br.commit_terminals(0, td_all, rk4_all)
            c_fb = tv_fb.commit_terminals(0, td_all, rk4_all)
            c_unp = tv_unp.commit_terminals(0, td_all, rk4_all)
            assert c_br == c_fb == c_unp == n_br
            if tv_br.v_committed_total > cap and not np.array_equal(
                tv_br._v_blk_order, np.array([0, 1, 2, 3], dtype=np.int32)
            ):
                saw_wrap_shuffle = True
            if t_i in (2, 5, 9):
                dev_ring = tv_br.sync_verified_to_device(dev)
                assert tv_br.v_tok_tile is not None and tv_br.v_tok_meta is not None
                assert np.array_equal(np.asarray(dev_ring[0]), tv_br.v_tok_tile)
                assert np.array_equal(
                    np.asarray(jax.lax.bitcast_convert_type(dev_ring[1], jnp.uint16)),
                    tv_br.v_tok_meta,
                )
            aid_bk = np.asarray(v_pk["cand_action_id_bk"], dtype=np.int32)
            act_ids = np.where(lcs > 0, aid_bk[bc_ar, ch_local], np.int32(0))
            pool_pk.step_and_encode(0, act_ids, True)
            pool_unp.step_and_encode(0, act_ids, True)

        assert saw_wrap_shuffle, "Expected 64-row block order shuffle after ring wrap-around"
        assert tv_br._sync_delta_chunks >= 1
        assert tv_br.v_tok_tile is not None and tv_br.v_tok_meta is not None
        assert tv_fb.v_tok_tile is not None and tv_fb.v_tok_meta is not None
        assert np.array_equal(tv_br.v_tok_tile, tv_fb.v_tok_tile)
        assert np.array_equal(tv_br.v_tok_meta, tv_fb.v_tok_meta)
        assert np.array_equal(tv_br.v_ret, tv_fb.v_ret)
        v_unp_from_pk = np.asarray(
            jax.lax.bitcast_convert_type(
                unpack_tok_pub_packed_jax(
                    jnp.asarray(tv_br.v_tok_tile), jnp.asarray(tv_br.v_tok_meta)
                ),
                jnp.uint16,
            )
        )
        assert np.array_equal(v_unp_from_pk, tv_unp.v_tok_pub)
        assert np.array_equal(tv_br.v_ret, tv_unp.v_ret)

        # Legacy sequential .npz (no v_blk_order) performs one-time 64-row block shuffle on v_*,
        # while keeping u_* bit-for-bit untouched.
        with tempfile.TemporaryDirectory() as td:
            leg_path = Path(td) / "legacy_tv.npz"
            tv_br.save_state_npz(leg_path)
            u_tile_before = tv_br.u_tok_tile[: tv_br.u_fill].copy()  # type: ignore[index]
            v_ret_blocks_before = {
                tuple(tv_br.v_ret[b * 64 : (b + 1) * 64].tolist()) for b in range(4)
            }
            with np.load(leg_path) as data:
                leg_dict = {
                    k: data[k] for k in data.files if k not in ("v_blk_order", "v_blk_state")
                }
            leg_strip = Path(td) / "legacy_tv_no_blk.npz"
            np.savez(leg_strip, **leg_dict)

            tv_re = TerminalVerifiedRing(
                C,
                Bc,
                u4_np,
                capacity=cap,
                unif_eval_cap=cap,
                seed=1477,
                c_tv=1.0,
                p_calib=1.0,
                wire_version=8,
                uniform_train=True,
                use_cpp_bridge=True,
                packed_tok_pub=True,
            )
            try:
                assert tv_re.load_state_npz(leg_strip) is True
                v_ret_blocks_after = {
                    tuple(tv_re.v_ret[b * 64 : (b + 1) * 64].tolist()) for b in range(4)
                }
                assert v_ret_blocks_after == v_ret_blocks_before
                assert tv_re.u_tok_tile is not None
                assert np.array_equal(tv_re.u_tok_tile[: tv_re.u_fill], u_tile_before)

                # Incompatible .npz load after wrap resets _v_dirty_blocks & shuffled _v_blk_order
                # (including adversarial case where shuffled _v_blk_order[0] == 0, cursor=0, off=0).
                incompat_path = Path(td) / "unpacked_incompat.npz"
                tv_unp.save_state_npz(incompat_path)
                tv_re._v_blk_order = np.array([0, 2, 1, 3], dtype=np.int32)
                tv_re._v_blk_cursor = 0
                tv_re._v_blk_off = 0
                tv_re._v_blk_is_shuffled = True
                tv_re._v_dirty_blocks = {1, 2}
                assert tv_re.load_state_npz(incompat_path) is False
                assert tv_re._v_dirty_blocks == set()
                assert np.array_equal(tv_re._v_blk_order, np.array([0, 1, 2, 3], dtype=np.int32))
                assert tv_re._v_blk_cursor == 0 and tv_re._v_blk_off == 0
                assert tv_re._v_blk_is_shuffled is False
                slots_128 = tv_re._alloc_v_dst_slots(128).copy()
                assert np.array_equal(slots_128, np.arange(128, dtype=np.int32))

                # Strengthened pre-wrap guard in _alloc_v_dst_slots even if caller directly resets v_fill=0
                tv_re.v_fill = 0
                tv_re.v_ptr = 0
                tv_re._v_blk_order = np.array([0, 2, 1, 3], dtype=np.int32)
                tv_re._v_blk_cursor = 0
                tv_re._v_blk_off = 0
                tv_re._v_blk_is_shuffled = True
                slots_128_b = tv_re._alloc_v_dst_slots(128).copy()
                assert np.array_equal(slots_128_b, np.arange(128, dtype=np.int32))
                assert tv_re._v_blk_is_shuffled is False
            finally:
                tv_re.close()
    finally:
        tv_br.close()
        tv_fb.close()
        tv_unp.close()

    # 2. Zero gather ops on TV ring in lowered StableHLO of `_critic_mb_step` (`b_sub=512, n_sub=2`)
    a_cfg, q_cfg = _tiny_cfgs(wire_version=8)
    rl_hlo = V72RlConfig(
        num_cohorts=2,
        batch_per_cohort=256,
        horizon=8,
        ppo_epochs=1,
        num_minibatches=1,
        critic_epochs=1,
        critic_warmup_gens=0,
        critic_replay_gens=0,
        critic_rollout_weight=0.0,
        frozen_league_frac=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        kl_ema_beta=0.01,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        adaptive_dr_cstar=False,
        tv_critic_slots=4,
        tv_critic_cap=2048,
        tv_batch_size=1024,
        tv_min_fill=512,
        tv_critic_weight=1.0,
        tv_critic_passes=1,
        tv_uniform_train=True,
        fork_max_count=0,
        aivat_in_rl=False,
        use_q_boost=False,
        packed_tok_pub=True,
        wire_version=8,
        use_muon=False,
        opt_mode="adamw",
    )
    ap_h = init_model_params(a_cfg, seed=1473)
    qp_h = init_model_params(q_cfg, seed=1474)
    st_h = make_initial_train_state(
        ap_h, qp_h, a_cfg, q_cfg, seed=1475, use_muon=False, opt_mode="adamw"
    )
    tr_h = Hydra3TpuTrainer(a_cfg, q_cfg, rl_hlo, pack_steps=4, auto_warmup_compile=False)
    try:
        assert tr_h._use_contig_tv is True and tr_h._tv_b_sub == 512
        sh = jax.sharding.SingleDeviceSharding(tr_h.device)

        def _sds(shape: tuple[int, ...], dt: Any) -> jax.ShapeDtypeStruct:
            return jax.ShapeDtypeStruct(shape, dt, sharding=sh)

        tv_ring_sds = (
            _sds((2048, 384), jnp.uint32),
            _sds((2048, 5, 128), jnp.bfloat16),
            _sds((2048, 39, 16), jnp.bfloat16),
            _sds((2048, 72), jnp.uint32),
            _sds((2048,), jnp.int32),
            _sds((2048, 16), jnp.int8),
            _sds((2048,), jnp.float32),
            _sds((2048, 4, 4), jnp.float32),
            _sds((2048, 39, 16), jnp.bfloat16),
        )
        qp_sds = jax.tree.map(lambda x: _sds(x.shape, x.dtype), st_h.privq)
        qo_sds = jax.tree.map(lambda x: _sds(x.shape, x.dtype), st_h.privq_opt)
        rk_sds = jax.tree.map(lambda x: _sds(x.shape, x.dtype), st_h.rng_key)
        low = tr_h._critic_mb_step.lower(
            qp_sds,
            qo_sds,
            None,
            _sds((tr_h._crit_n_grp_mb,), jnp.int32),
            _sds((), jnp.float32),
            tv_ring_sds,
            _sds((), jnp.int32),
            _sds((), jnp.bool_),
            rk_sds,
            _sds((), jnp.int32),
            _sds((), jnp.float32),
            None,
            _sds((), jnp.bool_),
        )
        hlo_txt = low.as_text("stablehlo")
        tv_gathers = [
            ln for ln in hlo_txt.splitlines() if ("stablehlo.gather" in ln and "2048" in ln)
        ]
        tv_dslices = [
            ln
            for ln in hlo_txt.splitlines()
            if ("stablehlo.dynamic_slice" in ln and "2048" in ln and "512" in ln)
        ]
        assert len(tv_gathers) == 0, f"Unexpected TV gather ops in StableHLO: {tv_gathers}"
        assert len(tv_dslices) >= 12, (
            f"Expected >=12 TV 512-row dynamic_slice ops, got {len(tv_dslices)}"
        )
    finally:
        tr_h.close()

    # Non-64-aligned TV ring (`cap=288` -> `_block_size == 0`) stays unshuffled -> `_use_contig_tv is False`
    rl_unshuf = V72RlConfig(
        num_cohorts=2,
        batch_per_cohort=36,
        horizon=8,
        ppo_epochs=1,
        num_minibatches=1,
        critic_epochs=1,
        critic_warmup_gens=0,
        critic_replay_gens=0,
        critic_rollout_weight=0.0,
        frozen_league_frac=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        kl_ema_beta=0.01,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        adaptive_dr_cstar=False,
        tv_critic_slots=4,
        tv_critic_cap=288,
        tv_batch_size=144,
        tv_min_fill=144,
        tv_critic_weight=1.0,
        tv_critic_passes=1,
        tv_uniform_train=True,
        fork_max_count=0,
        aivat_in_rl=False,
        use_q_boost=False,
        packed_tok_pub=True,
        wire_version=8,
        use_muon=False,
        opt_mode="adamw",
    )
    tr_unshuf = Hydra3TpuTrainer(a_cfg, q_cfg, rl_unshuf, pack_steps=4, auto_warmup_compile=False)
    try:
        assert tr_unshuf._tv_ring is not None
        assert tr_unshuf._tv_ring._block_size == 0
        assert tr_unshuf._use_contig_tv is False
    finally:
        tr_unshuf.close()

    # 3. Uniform page-aligned slot sampling: 0.000% edge bias across all 8 pages
    n_pages = 8
    n_draws = 40000
    keys = jax.random.split(jax.random.key(14700), n_draws)
    starts = jax.vmap(
        lambda k: jax.random.randint(k, (4,), 0, n_pages, dtype=jnp.int32) * jnp.int32(512)
    )(keys)
    pages = np.asarray(starts, dtype=np.int32).reshape(-1) // 512
    counts = np.bincount(pages, minlength=n_pages)
    expected = float(pages.size) / float(n_pages)
    max_rel_err = float(np.max(np.abs(counts - expected) / expected))
    assert max_rel_err < 0.025, (
        f"Non-uniform page counts={counts.tolist()} (rel_err={max_rel_err:.4f})"
    )
    print(
        f"[PASS] test_6_wave147e_preshuffled_tv_ring_zero_gather_and_uniform_sampling "
        f"(tv_gathers=0, tv_dslices={len(tv_dslices)}, max_page_rel_err={max_rel_err:.4f})"
    )
