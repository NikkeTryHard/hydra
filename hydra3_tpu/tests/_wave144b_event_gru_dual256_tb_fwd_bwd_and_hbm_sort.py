from __future__ import annotations

try:
    from _wave144b_event_gru_dual256_common import (
        Any,
        V72ModelConfig,
        _choose_fused_bt,
        _choose_tb_bt,
        _f32,
        _gru_tb_ref,
        _make_lens_with_max,
        _make_rich_events,
        _max_abs,
        _rel,
        egv,
        event_gru_forward,
        event_gru_fused_vmem,
        init_model_params,
        jax,
        jnp,
        make_event_gru_fused_vmem_op,
        make_event_gru_vmem_tb_op,
        np,
        os,
        pltpu,
    )
except ModuleNotFoundError:
    from tests._wave144b_event_gru_dual256_common import (
        Any,
        V72ModelConfig,
        _choose_fused_bt,
        _choose_tb_bt,
        _f32,
        _gru_tb_ref,
        _make_lens_with_max,
        _make_rich_events,
        _max_abs,
        _rel,
        egv,
        event_gru_forward,
        event_gru_fused_vmem,
        init_model_params,
        jax,
        jnp,
        make_event_gru_fused_vmem_op,
        make_event_gru_vmem_tb_op,
        np,
        os,
        pltpu,
    )


def test_3_tb_gru_fwd_bwd_parity_early_exit_and_dual256() -> None:
    """Verify Part A (`make_event_gru_vmem_tb_op`) FWD+BWD (`dX`, `dW`, `db`) for B in {256, 512}.

    Uses `detect_races=False` by default for fast CPU runs (`WAVE144B_DETECT_RACES=1` enables race detection).
    """
    old = os.environ.get("HYDRA3_EVENT_GRU_DUAL256")
    detect_races = os.environ.get("WAVE144B_DETECT_RACES") == "1"
    interp_arg: Any = pltpu.InterpretParams(detect_races=detect_races)
    rng = np.random.default_rng(14401)
    try:
        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "1"
        tb_op = make_event_gru_vmem_tb_op(interpret=interp_arg)
        wh = jnp.asarray(rng.normal(0.0, 0.12, (128, 384)).astype(np.float32))
        bx = jnp.asarray(rng.normal(0.0, 0.08, (384,)).astype(np.float32))
        bh = jnp.asarray(rng.normal(0.0, 0.08, (384,)).astype(np.float32))

        for B, lens_grid in (
            (256, (0, 1, 17, 72)),
            (512, (0, 1, 17, 72)),
        ):
            xg = jnp.asarray(
                rng.normal(0.0, 0.4, (72, B, 384)).astype(np.float32), dtype=jnp.bfloat16
            )
            dh = jnp.asarray(
                rng.normal(0.0, 0.2, (72, B, 128)).astype(np.float32), dtype=jnp.bfloat16
            )

            @jax.jit
            def _run_ref(x, w, b1, b2, el, g):
                def _loss(xx, ww, bb1, bb2):
                    y = _gru_tb_ref(xx, ww, bb1, bb2, el)
                    return jnp.sum(_f32(y) * _f32(g)), y

                (_, y), grads = jax.value_and_grad(_loss, argnums=(0, 1, 2, 3), has_aux=True)(
                    x, w, b1, b2
                )
                return y, grads

            @jax.jit
            def _run_pal(x, w, b1, b2, el, g):
                def _loss(xx, ww, bb1, bb2):
                    y = tb_op(xx, ww, bb1, bb2, el)
                    return jnp.sum(_f32(y) * _f32(g)), y

                (_, y), grads = jax.value_and_grad(_loss, argnums=(0, 1, 2, 3), has_aux=True)(
                    x, w, b1, b2
                )
                return y, grads

            for max_len in lens_grid:
                el = _make_lens_with_max(rng, B, max_len)
                y_ref, g_ref = _run_ref(xg, wh, bx, bh, el, dh)
                y_pal, g_pal = _run_pal(xg, wh, bx, bh, el, dh)
                if max_len == 0:
                    assert float(jnp.max(jnp.abs(_f32(y_pal)))) == 0.0
                    for gi, gp in enumerate(g_pal):
                        assert float(jnp.max(jnp.abs(_f32(gp)))) == 0.0, (
                            f"B={B} len=0 grad[{gi}] != 0"
                        )
                else:
                    f_rel = _rel(y_ref, y_pal)
                    g_rels = [_rel(gr, gp) for gr, gp in zip(g_ref, g_pal)]
                    assert f_rel < 2e-3, f"TB B={B} max_len={max_len} fwd rel={f_rel}"
                    assert max(g_rels) < 1e-2, f"TB B={B} max_len={max_len} grad rels={g_rels}"
            print(
                f"  [PASS TB GRU] B={B:3d} bt={_choose_tb_bt(B)[0]:3d}: "
                f"max_len in {lens_grid} FWD+BWD (dX,dW,db, detect_races={detect_races}) OK"
            )
    finally:
        if old is None:
            os.environ.pop("HYDRA3_EVENT_GRU_DUAL256", None)
        else:
            os.environ["HYDRA3_EVENT_GRU_DUAL256"] = old


def test_4_fused_event_gru_dual256_and_early_exit_parity() -> None:
    """Verify Part B (`event_gru_fused_vmem`) FWD+BWD parity & Dual-256 vs Single-256 bit-exactness.

    Uses `detect_races=False` by default (`WAVE144B_DETECT_RACES=1` enables race detection;
    `WAVE144B_FULL_CPU=1` adds `B=256`, `max_len=72`, and `retro_residual=True`).
    """
    old = os.environ.get("HYDRA3_EVENT_GRU_DUAL256")
    full_cpu = os.environ.get("WAVE144B_FULL_CPU") == "1"
    detect_races = os.environ.get("WAVE144B_DETECT_RACES") == "1"
    interp_arg: Any = pltpu.InterpretParams(detect_races=detect_races)
    rng = np.random.default_rng(14402)
    try:
        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "1"
        cfg = V72ModelConfig.from_preset("5m_clean", is_priv_qcritic=False)
        full_params = init_model_params(cfg, seed=144)
        eg_keys = sorted(k for k in full_params if k.startswith("event_gru."))
        eg_params = {k: full_params[k] for k in eg_keys}
        for k in eg_keys:
            if float(jnp.linalg.norm(_f32(eg_params[k]))) == 0.0:
                eg_params[k] = jnp.asarray(
                    rng.normal(0.0, 0.08, eg_params[k].shape).astype(np.float32)
                )

        op_cpu = make_event_gru_fused_vmem_op(interpret=interp_arg)
        fused_cases = (
            ((256, (0, 1, 17, 72)), (512, (0, 1, 17, 72))) if full_cpu else ((512, (0, 1, 17)),)
        )

        for B, lens_grid in fused_cases:
            ev = _make_rich_events(rng, B, 72)
            dy = jnp.asarray(
                rng.normal(0.0, 0.2, (B, 39, 256)).astype(np.float32), dtype=jnp.bfloat16
            )

            @jax.jit
            def _run_ref(p, e, el, g):
                def _loss(pp):
                    y = event_gru_forward(pp, e, el)
                    return jnp.mean(_f32(y) * _f32(g)), y

                (_, y), gr = jax.value_and_grad(_loss, has_aux=True)(p)
                return y, gr

            @jax.jit
            def _run_fus(p, e, el, g):
                def _loss(pp):
                    y = event_gru_fused_vmem(pp, e, el, op=op_cpu)
                    return jnp.mean(_f32(y) * _f32(g)), y

                (_, y), gf = jax.value_and_grad(_loss, has_aux=True)(p)
                return y, gf

            for max_len in lens_grid:
                el = _make_lens_with_max(rng, B, max_len)
                y_ref, gr = _run_ref(eg_params, ev, el, dy)
                y_fus, gf = _run_fus(eg_params, ev, el, dy)
                if max_len == 0:
                    assert float(jnp.max(jnp.abs(_f32(y_fus)))) == 0.0, f"B={B} len=0 out != 0"
                    for k in eg_keys:
                        assert float(jnp.max(jnp.abs(_f32(gf[k])))) == 0.0, (
                            f"B={B} len=0 grad[{k}] != 0"
                        )
                else:
                    f_abs = _max_abs(y_ref, y_fus)
                    f_rel = _rel(y_ref, y_fus)
                    assert f_abs < 2e-3 and f_rel < 2e-3, (
                        f"Fused B={B} max_len={max_len} fwd mismatch: abs={f_abs}, rel={f_rel}"
                    )
                    worst_k, worst_rel, worst_abs = "", 0.0, 0.0
                    for k in eg_keys:
                        rl = _rel(gr[k], gf[k])
                        ma = _max_abs(gr[k], gf[k])
                        if rl > worst_rel:
                            worst_rel, worst_k = rl, k
                        worst_abs = max(worst_abs, ma)
                    assert worst_abs < 2e-3 and worst_rel < 1.5e-2, (
                        f"Fused B={B} max_len={max_len} grad mismatch on {worst_k}: "
                        f"abs={worst_abs:.3e}, rel={worst_rel:.3e}"
                    )
            print(
                f"  [PASS Fused GRU] B={B:3d} bt={_choose_fused_bt(B, 256)[0]:3d}: "
                f"max_len in {lens_grid} FWD+BWD (10 grads, detect_races={detect_races}) OK"
            )

        # Verify A/B env toggle (Dual-256 vs Single-256) bit-exact FWD on B=512 WITHOUT clearing cache
        ev512 = _make_rich_events(rng, 512, 72)
        el512 = _make_lens_with_max(rng, 512, 1)
        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "1"
        os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = "1"
        y_dual = event_gru_fused_vmem(eg_params, ev512, el512, interpret=interp_arg)
        op_dual_i = egv._CACHED_FUSED_OPS[
            (interp_arg, False, None, False, False, False, True, True)
        ]
        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "0"
        y_single = event_gru_fused_vmem(eg_params, ev512, el512, interpret=interp_arg)
        op_single_i = egv._CACHED_FUSED_OPS[
            (interp_arg, False, None, False, False, False, False, True)
        ]
        assert op_dual_i is not op_single_i
        assert _max_abs(y_dual, y_single) == 0.0, (
            f"Dual-256 vs Single-256 fwd diff: {_max_abs(y_dual, y_single)}"
        )
        print(
            "  [PASS A/B Toggle] Dual-256 vs Single-256 distinct cached ops & bit-exact FWD (0.00e+00)"
        )

        if full_cpu:
            os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "1"
            egv._CACHED_FUSED_OPS.clear()
            dy512 = jnp.asarray(
                rng.normal(0.0, 0.2, (512, 39, 256)).astype(np.float32), dtype=jnp.bfloat16
            )
            eg_res = dict(eg_params)
            eg_res["event_gru.retro_alpha"] = jnp.asarray(
                rng.normal(0.0, 0.15, (128,)).astype(np.float32)
            )
            eg_res["event_gru.w_censor"] = jnp.asarray(
                rng.normal(0.0, 0.15, (256,)).astype(np.float32)
            )
            y_r_ref, gr_r = jax.jit(
                jax.value_and_grad(
                    lambda pp: jnp.mean(
                        _f32(event_gru_forward(pp, ev512, el512, retro_event_residual=True))
                        * _f32(dy512)
                    )
                )
            )(eg_res)
            y_r_fus, gf_r = jax.jit(
                jax.value_and_grad(
                    lambda pp: jnp.mean(
                        _f32(
                            event_gru_fused_vmem(
                                pp, ev512, el512, interpret=True, retro_residual=True
                            )
                        )
                        * _f32(dy512)
                    )
                )
            )(eg_res)
            assert abs(float(y_r_ref) - float(y_r_fus)) < 2e-3
            for k in eg_res:
                rl = _rel(gr_r[k], gf_r[k])
                assert rl < 2e-2, f"Retro-residual Dual-256 grad mismatch on {k}: rel={rl}"
            print("  [PASS Retro-Residual] Dual-256 12-grad parity OK")
    finally:
        egv._CACHED_FUSED_OPS.clear()
        if old is None:
            os.environ.pop("HYDRA3_EVENT_GRU_DUAL256", None)
        else:
            os.environ["HYDRA3_EVENT_GRU_DUAL256"] = old


def test_5_wave147d_local_length_sort_indexed_hbm_and_tchunks_skip() -> None:
    """Verify Wave-147D `HYDRA3_EVENT_GRU_SORT_LENS=1` vs `0` on `B=1024` (`n_b=2`) skewed lengths.

    Exercises:
    - All-zero empty tile (`Tile 0 max_len == 0` -> `_zero_empty_tile` indexed HBM DMA scatter)
      + short (`1..24`) tile with `detect_races=True` (`0` races, `0.0` FWD, `<= 1e-5` BWD).
    - Short (`0..22`), medium (`25..45`), and full (`49..72`) skewed tiles covering all `t_chunks`.
    - `retro_event_pool=True` & `retro_residual=True` under `WAVE144B_FULL_CPU=1`.
    """
    old_dual = os.environ.get("HYDRA3_EVENT_GRU_DUAL256")
    old_sort = os.environ.get("HYDRA3_EVENT_GRU_SORT_LENS")
    full_cpu = os.environ.get("WAVE144B_FULL_CPU") == "1"
    rng = np.random.default_rng(14705)
    try:
        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "1"
        cfg = V72ModelConfig.from_preset("5m_clean", is_priv_qcritic=False)
        full_p = init_model_params(cfg, seed=147)
        eg_keys = sorted(k for k in full_p if k.startswith("event_gru."))
        eg_p = {k: full_p[k] for k in eg_keys}
        for k in eg_keys:
            if float(jnp.linalg.norm(_f32(eg_p[k]))) == 0.0:
                eg_p[k] = jnp.asarray(rng.normal(0.0, 0.08, eg_p[k].shape).astype(np.float32))

        B = 1024
        ev = _make_rich_events(rng, B, 72)
        dy = jnp.asarray(rng.normal(0.0, 0.2, (B, 39, 256)).astype(np.float32), dtype=jnp.bfloat16)

        # Case 1 (detect_races=True): 512 zeros + 512 short [1..4], shuffled -> Tile 0 empty, Tile 1 short!
        el_empty_short = np.concatenate(
            [np.zeros(512, dtype=np.int32), rng.integers(1, 5, size=512, dtype=np.int32)]
        )
        rng.shuffle(el_empty_short)
        el_empty_short_j = jnp.asarray(el_empty_short)

        # Case 2: 512 short [0..22] + 256 medium [25..45] + 256 full [49..72], shuffled!
        el_skewed_full = np.concatenate(
            [
                rng.integers(0, 23, size=512, dtype=np.int32),
                rng.integers(25, 46, size=256, dtype=np.int32),
                rng.integers(49, 73, size=256, dtype=np.int32),
            ]
        )
        rng.shuffle(el_skewed_full)
        el_skewed_full_j = jnp.asarray(el_skewed_full)

        def _verify_pair(
            label: str,
            p_dict: dict[str, jax.Array],
            el: jax.Array,
            *,
            detect_races: bool,
            retro_event_pool: bool = False,
            retro_residual: bool = False,
        ) -> None:
            ip = pltpu.InterpretParams(detect_races=detect_races)

            @jax.jit
            def _run_s1(p, e, l_in, g):
                os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = "1"

                def _loss(pp):
                    y = event_gru_fused_vmem(
                        pp,
                        e,
                        l_in,
                        interpret=ip,
                        retro_event_pool=retro_event_pool,
                        retro_residual=retro_residual,
                    )
                    return jnp.sum(_f32(y) * _f32(g)), y

                (_, y), gr = jax.value_and_grad(_loss, has_aux=True)(p)
                return y, gr

            @jax.jit
            def _run_s0(p, e, l_in, g):
                os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = "0"

                def _loss(pp):
                    y = event_gru_fused_vmem(
                        pp,
                        e,
                        l_in,
                        interpret=ip,
                        retro_event_pool=retro_event_pool,
                        retro_residual=retro_residual,
                    )
                    return jnp.sum(_f32(y) * _f32(g)), y

                (_, y), gr = jax.value_and_grad(_loss, has_aux=True)(p)
                return y, gr

            y1, g1 = _run_s1(p_dict, ev, el, dy)
            y0, g0 = _run_s0(p_dict, ev, el, dy)
            f_abs = _max_abs(y0, y1)
            worst_k, worst_rel = "", 0.0
            for k in p_dict:
                rl = _rel(g0[k], g1[k])
                if rl > worst_rel:
                    worst_rel, worst_k = rl, k
            assert f_abs == 0.0, f"Wave-147D {label} FWD not bit-exact: {f_abs}"
            assert worst_rel <= 1e-5, f"Wave-147D {label} BWD {worst_k} rel={worst_rel} > 1e-5"
            print(
                f"  [PASS Wave-147D {label}] B=1024 races={detect_races}: "
                f"fwd_abs={f_abs:.3e} | worst_grad={worst_k}:{worst_rel:.3e}"
            )

        _verify_pair("empty0_short4", eg_p, el_empty_short_j, detect_races=True)
        _verify_pair("short22_med45_full72", eg_p, el_skewed_full_j, detect_races=False)

        if full_cpu:
            _verify_pair(
                "retro_pool_empty0_short4",
                eg_p,
                el_empty_short_j,
                detect_races=False,
                retro_event_pool=True,
            )
            eg_res = dict(eg_p)
            eg_res["event_gru.retro_alpha"] = jnp.asarray(
                rng.normal(0.0, 0.15, (128,)).astype(np.float32)
            )
            eg_res["event_gru.w_censor"] = jnp.asarray(
                rng.normal(0.0, 0.15, (256,)).astype(np.float32)
            )
            _verify_pair(
                "retro_res_empty0_short4",
                eg_res,
                el_empty_short_j,
                detect_races=True,
                retro_residual=True,
            )
    finally:
        if old_dual is None:
            os.environ.pop("HYDRA3_EVENT_GRU_DUAL256", None)
        else:
            os.environ["HYDRA3_EVENT_GRU_DUAL256"] = old_dual
        if old_sort is None:
            os.environ.pop("HYDRA3_EVENT_GRU_SORT_LENS", None)
        else:
            os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = old_sort
