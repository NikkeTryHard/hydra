from __future__ import annotations

try:
    from _p0_clean_zerorl_common import (
        _REPO_ROOT,
        PUBLIC_WIRE_WIDTH,
        CriticReplayGroup,
        H3GrpOracle,
        Hydra3TpuTrainer,
        V72ModelConfig,
        V72RlConfig,
        _build_batched_vgrp_rp,
        _flat_raw_k_split_bounds,
        _flat_total_words,
        init_model_params,
        init_opt_state,
        jax,
        jax_export,
        jax_mesh,
        jnp,
        json,
        make_kernel_ops,
        np,
    )
except ModuleNotFoundError:
    from tests._p0_clean_zerorl_common import (
        _REPO_ROOT,
        PUBLIC_WIRE_WIDTH,
        CriticReplayGroup,
        H3GrpOracle,
        Hydra3TpuTrainer,
        V72ModelConfig,
        V72RlConfig,
        _build_batched_vgrp_rp,
        _flat_raw_k_split_bounds,
        _flat_total_words,
        init_model_params,
        init_opt_state,
        jax,
        jax_export,
        jax_mesh,
        jnp,
        json,
        make_kernel_ops,
        np,
    )


def _wave_perfmax_11b_deferred_batched_vgrp_rp() -> float:
    # 11b. Deferred batched vgrp matches synchronous per-tick predict_marginals_batch!
    grp_bin = _REPO_ROOT / "v7" / "v7.1" / "assets" / "grp_v71.bin"
    oracle = H3GrpOracle(grp_bin if grp_bin.exists() else None)
    C_v, T_v, Bc_v = 2, 16, 32
    rng_v = np.random.default_rng(1122)
    vgrp_ref_c: list[list[np.ndarray]] = [[] for _ in range(C_v)]
    vgrp_req_c: list[
        list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    ] = [[] for _ in range(C_v)]
    for c_i in range(C_v):
        for t_i in range(T_v):
            kd_v = rng_v.random(Bc_v) < (0.0 if t_i == 3 else 0.18)
            td_v = kd_v & (rng_v.random(Bc_v) < 0.25)
            sc_v = rng_v.integers(50, 500, size=(Bc_v, 4), dtype=np.int32)
            rk_v = (rng_v.integers(0, 8, size=(Bc_v,), dtype=np.int32) << 8) | rng_v.integers(
                0, 4, size=(Bc_v,), dtype=np.int32
            )
            kyo_v = rng_v.integers(0, 4, size=(Bc_v,), dtype=np.int32)
            idlr_v = rng_v.integers(0, 4, size=(Bc_v,), dtype=np.int32)
            k_mask = kd_v & (~td_v)
            rp_sync = np.zeros((Bc_v, 4, 4), dtype=np.float32)
            if k_mask.any():
                k_idx = np.flatnonzero(k_mask).astype(np.int32)
                sc_pts = sc_v[k_idx].astype(np.float32) * 100.0
                rp_sync[k_idx] = oracle.predict_marginals_batch(
                    sc_pts, rk_v[k_idx] >> 8, rk_v[k_idx] & 0xFF, kyo_v[k_idx], idlr_v[k_idx]
                )
                vgrp_req_c[c_i].append(
                    (t_i, k_idx, sc_pts, rk_v[k_idx], kyo_v[k_idx], idlr_v[k_idx])
                )
            vgrp_ref_c[c_i].append(rp_sync)
    vgrp_ref_all = np.stack([x for c_i in range(C_v) for x in vgrp_ref_c[c_i]], axis=0)
    vgrp_batched = _build_batched_vgrp_rp(oracle, vgrp_req_c, C_v, T_v, Bc_v)
    vgrp_diff = float(np.max(np.abs(vgrp_batched - vgrp_ref_all)))
    assert vgrp_diff <= 1e-6, f"Deferred batched vgrp diverged from per-tick oracle: {vgrp_diff}"
    return vgrp_diff


def _wave_perfmax_11c_typed_prngkey_roundtrip() -> None:
    # 11c. Typed JAX PRNGKey save/restore (`key_data` / `wrap_key_data`) bit-exact round-trip!
    k0 = jax.random.key(20261216)
    k1, _ = jax.random.split(k0)
    k2, _ = jax.random.split(k1)
    assert jax.dtypes.issubdtype(k2.dtype, jax.dtypes.prng_key)
    raw_u32 = [
        int(x)
        for x in np.asarray(jax.device_get(jax.random.key_data(k2)), dtype=np.uint32)
        .reshape(-1)
        .tolist()
    ]
    raw_u32_rt = json.loads(json.dumps(raw_u32))
    assert len(raw_u32_rt) == 2
    k2_rt = jax.random.wrap_key_data(jnp.asarray(raw_u32_rt, dtype=jnp.uint32))
    assert k2_rt.dtype == k2.dtype
    assert np.array_equal(
        np.asarray(jax.random.key_data(k2_rt)), np.asarray(jax.random.key_data(k2))
    )
    u_orig = np.asarray(jax.random.uniform(k2, (128,), dtype=jnp.float32))
    u_rt = np.asarray(jax.random.uniform(k2_rt, (128,), dtype=jnp.float32))
    assert np.array_equal(u_orig, u_rt), (
        "PRNGKey wrap_key_data round-trip did not reproduce bit-exact draws!"
    )
    sk_a, sk_b = jax.random.split(k2)
    sk_a_rt, sk_b_rt = jax.random.split(k2_rt)
    assert np.array_equal(
        np.asarray(jax.random.key_data(sk_a)), np.asarray(jax.random.key_data(sk_a_rt))
    )
    assert np.array_equal(
        np.asarray(jax.random.key_data(sk_b)), np.asarray(jax.random.key_data(sk_b_rt))
    )


def _wave_perfmax_11e_offline_tpu_hlo() -> None:
    # 11e. Offline TPU v6e 14m tier2 StableHLO proof: 28-iter critic, 24-iter EMA, 0 u32->u16/bf16 bitcasts, {3,2,1,0} layout!
    a_14 = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    q_14 = V72ModelConfig.from_preset("14m", is_priv_qcritic=True)
    rl_14 = V72RlConfig(
        gens=2560,
        batch_per_cohort=512,
        num_cohorts=2,
        horizon=64,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        critic_replay_gens=4,
        critic_replay_passes=3,
        frozen_league_frac=0.25,
        tv_critic_slots=4,
        tv_critic_cap=16384,
        tv_batch_size=2048,
        tv_min_fill=2048,
        tv_critic_weight=0.25,
        tv_critic_passes=1,
        kl_ema_beta=0.04,
        kl_ema_forward=True,
    )
    tr_ops, ro_ops = make_kernel_ops("tier2")
    tr_14 = Hydra3TpuTrainer(
        a_14,
        q_14,
        rl_14,
        pack_steps=4,
        kernel_ops=tr_ops,
        rollout_kernel_ops=ro_ops,
        auto_warmup_compile=False,
    )
    assert (
        tr_14._can_compact_crit_78 and tr_14._crit_n_grp_total == 28 and tr_14._crit_n_grp_mb == 28
    )
    assert tr_14._replay_ring.groups_per_gen == 28 and tr_14._ema_compact_groups == 24

    dev_tpu = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev_tpu
    )

    def _s(sh: tuple[int, ...], dt: object) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(sh, jnp.dtype(dt))

    def _ts(tree: object) -> object:
        return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), tree)

    M_p = 2048

    def _align128(n: int) -> int:
        return ((n + 127) // 128) * 128

    cur_w = 0
    raw_slices: dict[str, tuple[int, int] | int] = {}
    for k_nm, n_w in (
        ("tok_pub_pad128_u16", M_p * 39 * 64),
        ("priv_extra_u16", M_p * 39 * 8),
        ("events_u32", M_p * 72),
        ("event_lens", M_p),
        ("desc_bk", M_p * 32 * 4),
        ("legal_counts", M_p),
        ("b1_cd1_u8", M_p * 37),
        ("b2_wait_u32", M_p * 6),
        ("b2_danger_u32", M_p * 6),
        ("actor_seat", M_p),
    ):
        raw_slices[k_nm] = (cur_w, cur_w + _align128(n_w))
        cur_w += _align128(n_w)
    raw_slices["total_words"] = cur_w

    can_sp, _, _, _, _, s_tail = _flat_raw_k_split_bounds(raw_slices, M_p)
    assert can_sp
    pack_flat_fn = tr_14._get_stack_and_pack_raw_groups_flat_fn(
        raw_slices, use_both_lp=True, split_bf16=True
    )
    with jax.sharding.use_abstract_mesh(mesh):
        hlo_pk = jax_export.export(pack_flat_fn, platforms=("tpu",))(
            tuple(_s((s_tail * 2,), jnp.bfloat16) for _ in range(32)),
            tuple(_s((_flat_total_words(raw_slices) - s_tail,), jnp.uint32) for _ in range(32)),
            _s((32, M_p), jnp.int32),
            tuple(_s((tr_14._b_hero + tr_14._b_opp, 32), jnp.float32) for _ in range(128)),
            _s((128, 512), jnp.int32),
            _s((32, M_p), jnp.bool_),
        ).mlir_module()
    bc_lines = [ln for ln in hlo_pk.splitlines() if "bitcast_convert" in ln]
    assert not any("ui16" in ln or "bf16" in ln for ln in bc_lines), (
        "u32->u16/bf16 bitcast remained in flat pack!"
    )
    pk_hdr = next(ln for ln in hlo_pk.splitlines() if "func.func public @main" in ln)
    assert 'mhlo.layout_mode = "{3,2,1,0:T(8,128)(2,1)}"' in pk_hdr

    qp_14 = init_model_params(q_14, seed=1142)
    opt_q14 = init_opt_state(qp_14, q_14)
    crit_112_s = CriticReplayGroup(
        tok_pub_bf16=_s((4 * 28, M_p, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
        priv_extra_bf16=_s((4 * 28, M_p, 39, 16), jnp.bfloat16),
        events_u32=_s((4 * 28, M_p, 72), jnp.uint32),
        event_lens=_s((4 * 28, M_p), jnp.int32),
        chosen_desc_i8=_s((4 * 28, M_p, 16), jnp.int8),
        returns=_s((4 * 28, M_p), jnp.float32),
        rank4_soft_tgt=_s((4 * 28, M_p, 4, 4), jnp.float32),
        hlgauss_tgt=_s((4 * 28, M_p), jnp.float32),
        hlgauss_mask=_s((4 * 28, M_p), jnp.float32),
    )
    tv_14_s = (
        _s((16384, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
        _s((16384, 39, 16), jnp.bfloat16),
        _s((16384, 72), jnp.uint32),
        _s((16384,), jnp.int32),
        _s((16384, 16), jnp.int8),
        _s((16384,), jnp.float32),
        _s((16384, 4, 4), jnp.float32),
    )
    rk_s = jax.eval_shape(jax.random.key, 0)
    with jax.sharding.use_abstract_mesh(mesh):
        hlo_cr = jax_export.export(tr_14._critic_mb_step, platforms=("tpu",))(
            _ts(qp_14),
            _ts(opt_q14),
            crit_112_s,
            _s((28,), jnp.int32),
            _s((), jnp.float32),
            tv_14_s,
            _s((), jnp.int32),
            _s((), jnp.bool_),
            rk_s,
            _s((), jnp.int32),
            _s((), jnp.float32),
            None,
            _s((), jnp.bool_),
        ).mlir_module()
    assert (
        "dense<28> : tensor<i32>" in hlo_cr
        and f"tensor<112x2048x39x{PUBLIC_WIRE_WIDTH}xbf16>" in hlo_cr
    )
    assert '"stablehlo.scatter"' not in hlo_cr
    tr_14.close()
