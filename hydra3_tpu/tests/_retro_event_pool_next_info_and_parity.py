from __future__ import annotations

from ._h3_ret_common import (
    _EVENT_GRU_KEYS,
    _INFORMATIVE_KINDS,
    _REPO_ROOT,
    S3_NUM_PERMS,
    S3_TOKEN39_GATHER,
    SEQ_LEN,
    Any,
    V72ModelConfig,
    compute_next_info,
    event_gru_forward,
    event_gru_fused_vmem,
    importlib,
    init_model_params,
    jax,
    jnp,
    make_event_gru_fused_vmem_op,
    make_event_gru_vmem_tb_op,
    np,
    permute_events_u32,
    project_s3_equiv_params,
    sys,
)


def _pack_ev(
    rel_seat: int,
    kind: int,
    tile37: int,
    post_riichi: int = 0,
    turn_bucket: int = 0,
    meld_lo: int = 0,
    reserved: int = 0,
) -> np.uint32:
    word = (
        (rel_seat & 0x3)
        | ((kind & 0xF) << 2)
        | ((tile37 & 0x3F) << 6)
        | ((post_riichi & 0x1) << 12)
        | ((turn_bucket & 0x7) << 13)
        | ((meld_lo & 0x3F) << 16)
        | ((reserved & 0x3FF) << 22)
    )
    return np.uint32(word)


def _next_info_oracle_np(events_u32: np.ndarray, event_lens: np.ndarray) -> np.ndarray:
    """Reference scalar oracle implementing the exact Wave-10C retrospective spec."""
    B, T = events_u32.shape
    out = np.zeros((B, T), dtype=np.int32)
    for b in range(B):
        L = max(0, min(int(event_lens[b]), T))
        t_last = max(L - 1, 0)
        seats = np.zeros(T, dtype=np.int32)
        kinds = np.zeros(T, dtype=np.int32)
        for t in range(T):
            w = int(events_u32[b, t])
            seats[t] = w & 3
            rk = (w >> 2) & 0xF
            kinds[t] = 0 if rk > 9 else rk
        for t in range(T):
            if t >= L or kinds[t] in (0, 9):
                out[b, t] = t_last
                continue
            start = (t + 2) if kinds[t] == 8 else (t + 1)
            found = t_last
            for tp in range(start, L):
                if seats[tp] == seats[t] and kinds[tp] in _INFORMATIVE_KINDS:
                    found = tp
                    break
            out[b, t] = found
    return out


def _make_random_events(
    rng: np.random.Generator,
    B: int,
    T: int,
    lens: list[int] | np.ndarray,
    *,
    dirty_reserved: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    ev = np.zeros((B, T), dtype=np.uint32)
    lens_arr = np.asarray(lens, dtype=np.int32)
    for b in range(B):
        # Populate full T (including stale tail >= lens[b]) to prove tail is ignored!
        for t in range(T):
            seat = int(rng.integers(0, 4))
            kind = int(rng.integers(1, 10))
            if kind == 9:
                seat = 0  # DoraReveal dummy rel_seat == 0
            tile37 = int(rng.integers(0, 37))
            meld_lo = int(rng.integers(0, 25)) if kind == 3 else 0
            res = int(rng.integers(0, 1024)) if dirty_reserved else 0
            ev[b, t] = _pack_ev(
                seat,
                kind,
                tile37,
                post_riichi=int(rng.integers(0, 2)),
                turn_bucket=int(rng.integers(0, 8)),
                meld_lo=meld_lo,
                reserved=res,
            )
    return jnp.asarray(ev, dtype=jnp.uint32), jnp.asarray(lens_arr, dtype=jnp.int32)


def _make_eg_params(seed: int, W: int = 128) -> dict[str, jax.Array]:
    cfg = V72ModelConfig(
        preset="test",
        width=W,
        depth=2,
        heads=W // 64,
        ff_dim=W,
        enable_event_gru=True,
        enable_attn_res=False,
        retro_event_pool=True,
    )
    full = init_model_params(cfg, seed=seed)
    return {k: full[k] for k in _EVENT_GRU_KEYS}


def _load_script_module(rel_path: str, module_name: str) -> Any:
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_next_info_edge_cases() -> None:
    """Verify every `compute_next_info` edge case & exact algebraic delta on single-occurrence tiles."""
    T = 16
    ev = np.zeros((6, T), dtype=np.uint32)
    lens = np.array([10, 7, 6, 4, 0, 1], dtype=np.int32)

    # Game 0 (L=10, t_last=9): DoraReveal(kind=9, seat=0) + DiscTsumo(kind=2) skipped for Hero
    ev[0, 0] = _pack_ev(0, 1, 5)  # Hero DiscTed 6m -> next info at t=4 (skips t=1 Dora, t=2 Tsumo)
    ev[0, 1] = _pack_ev(0, 9, 10)  # DoraReveal (dummy seat=0) -> fallback t_last=9
    ev[0, 2] = _pack_ev(0, 2, 11)  # Hero DiscTsumo -> next info at t=4
    ev[0, 3] = _pack_ev(1, 3, 12, meld_lo=10)  # Shimo Chi -> next info for Shimo at t=6
    ev[0, 4] = _pack_ev(0, 4, 15)  # Hero Pon -> next info for Hero at t=8
    ev[0, 5] = _pack_ev(2, 5, 20)  # Toimen Daiminkan -> none after -> fallback t_last=9
    ev[0, 6] = _pack_ev(1, 6, 21)  # Shimo Kakan -> none after -> fallback t_last=9
    ev[0, 7] = _pack_ev(3, 7, 22)  # Kami Ankan -> none after -> fallback t_last=9
    ev[0, 8] = _pack_ev(0, 1, 25)  # Hero DiscTed -> none after (t=10 is >= L!) -> fallback t_last=9
    ev[0, 9] = _pack_ev(2, 2, 30)  # Latest event (t == L-1) -> fallback t_last=9 (NEVER T-1=15!)
    ev[0, 10] = _pack_ev(0, 1, 1)  # Stale garbage beyond L=10 (MUST be ignored!)

    # Game 1 (L=7, t_last=6): Riichi(kind=8) skips paired t+1 declaration discard
    ev[1, 0] = _pack_ev(2, 1, 3)  # Toimen DiscTed -> next info at t=1 (Riichi IS informative)
    ev[1, 1] = _pack_ev(2, 8, 4)  # Toimen Riichi -> skips t=2 DiscTed, lands on t=5 DiscTed!
    ev[1, 2] = _pack_ev(2, 1, 4)  # Paired Riichi declaration discard -> next info at t=5
    ev[1, 3] = _pack_ev(2, 2, 7)  # Toimen DiscTsumo -> next info at t=5
    ev[1, 4] = _pack_ev(0, 9, 8)  # DoraReveal -> fallback t_last=6
    ev[1, 5] = _pack_ev(2, 1, 9)  # Toimen DiscTed -> fallback t_last=6
    ev[1, 6] = _pack_ev(1, 1, 10)  # Latest -> fallback t_last=6

    # Game 2 (L=6, t_last=5): Riichi whose ONLY subsequent seat event is the paired t+1 discard
    ev[2, 0] = _pack_ev(1, 8, 2)  # Shimo Riichi -> skips t=1, no later Shimo info -> t_last=5!
    ev[2, 1] = _pack_ev(1, 1, 2)  # Shimo paired discard -> no later Shimo info -> t_last=5
    ev[2, 2] = _pack_ev(1, 2, 6)  # Shimo DiscTsumo -> no later Shimo info -> t_last=5
    ev[2, 3] = _pack_ev(0, 0, 0)  # Pad inside L -> fallback t_last=5
    ev[2, 4] = _pack_ev(3, 8, 8)  # Kami Riichi at L-2 -> start=6 >= L -> fallback t_last=5!
    ev[2, 5] = _pack_ev(3, 1, 8)  # Kami paired discard at L-1 -> fallback t_last=5

    # Game 3 (L=4, t_last=3): Riichi at very last valid index L-1
    ev[3, 0] = _pack_ev(0, 1, 0)  # Multi-occurrence tile 0 (seat 0) -> t=2
    ev[3, 1] = _pack_ev(1, 1, 0)  # Multi-occurrence tile 0 (seat 1) -> t_last=3
    ev[3, 2] = _pack_ev(0, 1, 1)  # Hero DiscTed -> t=3 (Riichi)
    ev[3, 3] = _pack_ev(0, 8, 2)  # Hero Riichi at L-1 -> start=5 >= L -> fallback t_last=3

    # Game 4 (L=0): empty event stream with stale tail -> all 0
    ev[4, 0] = _pack_ev(0, 1, 4)
    ev[4, 1] = _pack_ev(0, 1, 5)

    # Game 5 (L=1, t_last=0): single event -> 0
    ev[5, 0] = _pack_ev(0, 1, 6)
    ev[5, 1] = _pack_ev(0, 1, 7)

    got = np.asarray(compute_next_info(jnp.asarray(ev), jnp.asarray(lens)))
    exp = _next_info_oracle_np(ev, lens)
    np.testing.assert_array_equal(got, exp)

    # Spot-check exact expectations explicitly
    assert got[0, 0] == 4
    assert got[0, 1] == 9  # DoraReveal -> t_last
    assert got[0, 2] == 4  # DiscTsumo -> next Hero info
    assert got[0, 8] == 9  # Stale tail at t=10 ignored
    assert got[0, 9] == 9  # Latest falls back to L-1, never T-1
    assert got[1, 0] == 1  # Riichi counts as informative
    assert got[1, 1] == 5  # Riichi skips paired t=2 discard
    assert got[2, 0] == 5  # Riichi with only paired t+1 discard falls back to L-1
    assert got[2, 4] == 5  # Riichi at L-2 falls back to L-1
    assert got[3, 3] == 3  # Riichi at L-1 falls back to L-1
    assert np.all(got[4] == 0)
    assert got[5, 0] == 0

    # Fuzz across all supported Event-GRU sequence lengths T in {72, 96, 112}
    rng = np.random.default_rng(20261226)
    for T_fuzz in (72, 96, 112):
        lens_f = rng.integers(0, T_fuzz + 1, size=(12,), dtype=np.int32)
        lens_f[0] = 0
        lens_f[1] = 1
        lens_f[2] = T_fuzz
        ev_f, el_f = _make_random_events(rng, 12, T_fuzz, lens_f, dirty_reserved=True)
        got_f = np.asarray(compute_next_info(ev_f, el_f))
        exp_f = _next_info_oracle_np(np.asarray(ev_f), lens_f)
        np.testing.assert_array_equal(got_f, exp_f)
        for b in range(12):
            hi = max(int(lens_f[b]) - 1, 0)
            assert int(np.min(got_f[b])) >= 0 and int(np.max(got_f[b])) <= hi

    # Direct algebraic identity test: W_out = [I_128, 0] isolates slot 0 (retro);
    # single-occurrence tile at t=0 -> h[next_info(0)] - h[0], tile at t=L-1 -> 0.0!
    params_id = _make_eg_params(seed=7, W=128)
    w_slot0_only = jnp.concatenate(
        [jnp.eye(128, dtype=jnp.float32), jnp.zeros((128, 128), dtype=jnp.float32)], axis=1
    )
    w_slot1_only = jnp.concatenate(
        [jnp.zeros((128, 128), dtype=jnp.float32), jnp.eye(128, dtype=jnp.float32)], axis=1
    )
    params_s0 = dict(params_id, **{"event_gru.w_out_proj": w_slot0_only})
    params_s1 = dict(params_id, **{"event_gru.w_out_proj": w_slot1_only})

    ev72 = np.zeros((1, 72), dtype=np.uint32)
    ev72[0, 0] = _pack_ev(0, 1, 5)  # Tile 5 occurs once at t=0 -> next_info(0) = 2
    ev72[0, 1] = _pack_ev(1, 1, 6)  # Tile 6 occurs once at t=1 -> next_info(1) = t_last = 3
    ev72[0, 2] = _pack_ev(0, 4, 7)  # Tile 7 occurs once at t=2 -> next_info(2) = t_last = 3
    ev72[0, 3] = _pack_ev(2, 1, 8)  # Tile 8 occurs once at t=3 == L-1 -> next_info(3) = 3 => 0!
    el72 = jnp.asarray([4], dtype=jnp.int32)
    ev72_j = jnp.asarray(ev72, dtype=jnp.uint32)

    out_s0 = np.asarray(
        event_gru_forward(params_s0, ev72_j, el72, gru_fp32_matmul=True, retro_event_pool=True),
        dtype=np.float32,
    )
    out_s1 = np.asarray(
        event_gru_forward(params_s1, ev72_j, el72, gru_fp32_matmul=True, retro_event_pool=True),
        dtype=np.float32,
    )
    # Slot 1 gives h[t] directly for each unique tile: tile 5 -> h[0], tile 7 -> h[2], tile 8 -> h[3]
    h0, h1, h2, h3 = out_s1[0, 5], out_s1[0, 6], out_s1[0, 7], out_s1[0, 8]
    np.testing.assert_allclose(out_s0[0, 5], h2 - h0, atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(out_s0[0, 6], h3 - h1, atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(out_s0[0, 7], h3 - h2, atol=2e-2, rtol=2e-2)
    # Latest event t == L - 1 has next_info(3) == 3 => h[3] - h[3] == exact 0.0!
    np.testing.assert_array_equal(out_s0[0, 8], np.zeros((128,), dtype=np.float32))
    # Unseen tile 9 has exact 0.0!
    np.testing.assert_array_equal(out_s0[0, 9], np.zeros((128,), dtype=np.float32))


def _run_vmem_fwd_bwd_parity_for_t(
    t_total: int,
    *,
    check_fp32: bool = False,
    check_extra_dispatch: bool = False,
) -> dict[str, float]:
    """Verify exact Fwd + Bwd (all 10 grads) Pallas vs pure-JAX parity & Seat/Match invariance."""
    rng = np.random.default_rng(1000 + t_total)
    B, W = 8, 128
    lens = [0, 1, 16, 40, t_total, 7, 33, min(65, t_total)]
    ev, el = _make_random_events(rng, B, t_total, lens, dirty_reserved=True)
    # Force game 5 to have a single-occurrence tile at t=0 with later same-seat info at t=3
    ev_np = np.asarray(ev).copy()
    ev_np[5, :7] = np.array(
        [
            _pack_ev(0, 1, 33),  # tile 33 once at t=0 (seat 0) -> next_info=3
            _pack_ev(1, 1, 1),
            _pack_ev(2, 1, 2),
            _pack_ev(0, 4, 3),  # seat 0 Pon at t=3
            _pack_ev(3, 1, 4),
            _pack_ev(1, 1, 5),
            _pack_ev(2, 1, 6),
        ],
        dtype=np.uint32,
    )
    ev = jnp.asarray(ev_np, dtype=jnp.uint32)
    params = _make_eg_params(seed=42 + t_total, W=W)
    dy = jnp.asarray(rng.normal(0.0, 0.25, (B, SEQ_LEN, W)).astype(np.float32), dtype=jnp.bfloat16)

    # 1. Native BF16 MXU parity (Fwd + all 10 parameter grads via single value_and_grad!)
    def _val_ref_bf16(p: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
        y = event_gru_forward(p, ev, el, gru_fp32_matmul=False, retro_event_pool=True)
        return jnp.sum(y.astype(jnp.float32) * dy.astype(jnp.float32)), y

    def _val_vmem_bf16(p: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
        y = event_gru_fused_vmem(
            p, ev, el, fp32_matmul=False, interpret=True, retro_event_pool=True
        )
        assert isinstance(y, jax.Array)
        return jnp.sum(y.astype(jnp.float32) * dy.astype(jnp.float32)), y

    (_, y_ref_bf), g_ref_bf = jax.jit(jax.value_and_grad(_val_ref_bf16, has_aux=True))(params)
    (_, y_vmem_bf), g_vmem_bf = jax.jit(jax.value_and_grad(_val_vmem_bf16, has_aux=True))(params)
    fwd_err_bf = float(
        jnp.max(jnp.abs(y_ref_bf.astype(jnp.float32) - y_vmem_bf.astype(jnp.float32)))
    )
    assert fwd_err_bf <= 1.5e-2, f"T={t_total} BF16 Fwd max_abs={fwd_err_bf}"

    max_grad_rel_bf = 0.0
    for k in _EVENT_GRU_KEYS:
        gr = np.asarray(g_ref_bf[k], dtype=np.float32)
        gv = np.asarray(g_vmem_bf[k], dtype=np.float32)
        assert np.all(np.isfinite(gv)), f"Non-finite BF16 grad for {k}"
        norm = max(float(np.linalg.norm(gr)), 1e-8)
        rel = float(np.linalg.norm(gr - gv)) / norm
        max_grad_rel_bf = max(max_grad_rel_bf, rel)
        assert rel < 2.0e-2, f"T={t_total} BF16 grad rel err for {k}: {rel:.4e}"

    # 2. Optional pure-FP32 exact check (verifies algorithmic/gradient math below BF16 noise)
    fwd_err_f32 = 0.0
    if check_fp32:

        def _val_ref_f32(p: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
            y = event_gru_forward(p, ev, el, gru_fp32_matmul=True, retro_event_pool=True)
            return jnp.sum(y.astype(jnp.float32) * dy.astype(jnp.float32)), y

        def _val_vmem_f32(p: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
            y = event_gru_fused_vmem(
                p, ev, el, fp32_matmul=True, interpret=True, retro_event_pool=True
            )
            assert isinstance(y, jax.Array)
            return jnp.sum(y.astype(jnp.float32) * dy.astype(jnp.float32)), y

        (_, y_ref_f32), g_ref_f32 = jax.jit(jax.value_and_grad(_val_ref_f32, has_aux=True))(params)
        (_, y_vmem_f32), g_vmem_f32 = jax.jit(jax.value_and_grad(_val_vmem_f32, has_aux=True))(
            params
        )
        fwd_err_f32 = float(jnp.max(jnp.abs(y_ref_f32.astype(jnp.float32) - y_vmem_f32)))
        assert fwd_err_f32 < 2.5e-2, f"T={t_total} FP32 Fwd max_abs={fwd_err_f32}"
        for k in _EVENT_GRU_KEYS:
            gr = np.asarray(g_ref_f32[k], dtype=np.float32)
            gv = np.asarray(g_vmem_f32[k], dtype=np.float32)
            assert np.all(np.isfinite(gv)), f"Non-finite FP32 grad for {k}"
            norm = max(float(np.linalg.norm(gr)), 1e-8)
            rel = float(np.linalg.norm(gr - gv)) / norm
            assert rel < 1.5e-2, f"T={t_total} FP32 grad rel err for {k}: {rel:.4e}"

    # 3. Seat tokens 34..37 & Match token 38 MUST be bit-identical to retro_event_pool=False,
    #    while single-occurrence Tile token 33 in game 5 MUST differ!
    y_ref_base = jax.jit(
        lambda p: event_gru_forward(p, ev, el, gru_fp32_matmul=False, retro_event_pool=False)
    )(params)
    y_vmem_base = jax.jit(
        lambda p: event_gru_fused_vmem(
            p, ev, el, fp32_matmul=False, interpret=True, retro_event_pool=False
        )
    )(params)
    np.testing.assert_array_equal(
        np.asarray(y_ref_bf[:, 34:39, :]), np.asarray(y_ref_base[:, 34:39, :])
    )
    np.testing.assert_array_equal(
        np.asarray(y_vmem_bf[:, 34:39, :]), np.asarray(y_vmem_base[:, 34:39, :])
    )
    tile33_diff_ref = float(
        jnp.max(
            jnp.abs(
                y_ref_bf[5, 33, :].astype(jnp.float32) - y_ref_base[5, 33, :].astype(jnp.float32)
            )
        )
    )
    tile33_diff_vmem = float(
        jnp.max(
            jnp.abs(
                y_vmem_bf[5, 33, :].astype(jnp.float32) - y_vmem_base[5, 33, :].astype(jnp.float32)
            )
        )
    )
    assert tile33_diff_ref > 1e-3, (
        f"Expected single-occurrence tile 33 to change, got {tile33_diff_ref}"
    )
    assert tile33_diff_vmem > 1e-3, f"Expected VMEM tile 33 to change, got {tile33_diff_vmem}"
    # Empty game (b=0, lens=0) stays exact zero!
    np.testing.assert_array_equal(
        np.asarray(y_vmem_bf[0], dtype=np.float32), np.zeros((SEQ_LEN, W), dtype=np.float32)
    )

    # 4. Also check K2_v3 `custom_gru_tb_fn` path & `.retro` / `.retro.padded_40` auto-dispatch!
    if check_extra_dispatch:
        tb_op = make_event_gru_vmem_tb_op(interpret=True)
        y_tb = jax.jit(
            lambda p: event_gru_forward(
                p, ev, el, gru_fp32_matmul=False, custom_gru_tb_fn=tb_op, retro_event_pool=True
            )
        )(params)
        tb_err = float(jnp.max(jnp.abs(y_tb.astype(jnp.float32) - y_ref_bf.astype(jnp.float32))))
        assert tb_err <= 1.5e-2, f"TB path max_abs={tb_err}"

        base_fused_op = make_event_gru_fused_vmem_op(interpret=True, retro_event_pool=False)
        y_via_auto = jax.jit(
            lambda p: event_gru_forward(
                p,
                ev,
                el,
                gru_fp32_matmul=False,
                custom_gru_fused_fn=base_fused_op,
                retro_event_pool=True,
            )
        )(params)
        np.testing.assert_array_equal(np.asarray(y_via_auto), np.asarray(y_vmem_bf))
        y_pad40 = jax.jit(
            lambda p: event_gru_fused_vmem(
                p, ev, el, op=base_fused_op, return_padded_40=True, retro_event_pool=True
            )
        )(params)
        assert y_pad40.shape[1] == 40
        np.testing.assert_array_equal(np.asarray(y_pad40[:B, :SEQ_LEN, :]), np.asarray(y_vmem_bf))

    return {
        "fwd_err_f32": fwd_err_f32,
        "fwd_err_bf": fwd_err_bf,
        "max_grad_rel_bf": max_grad_rel_bf,
        "tile33_diff_vmem": tile33_diff_vmem,
    }


def test_vmem_fwd_bwd_parity_and_seat_match_invariance() -> None:
    """Verify exact Fwd + Bwd (all 10 grads) parity on T=72 (single-pass) & T=96 (sub-tiled)."""
    for t_total, do_f32, do_extra in ((72, True, True), (96, False, False)):
        stats = _run_vmem_fwd_bwd_parity_for_t(
            t_total, check_fp32=do_f32, check_extra_dispatch=do_extra
        )
        print(
            f"  [PASS] T={t_total}: fwd_f32={stats['fwd_err_f32']:.4e} "
            f"fwd_bf16={stats['fwd_err_bf']:.4e} max_grad_rel_bf16={stats['max_grad_rel_bf']:.4e} "
            f"tile33_delta={stats['tile33_diff_vmem']:.4e}"
        )


def test_s3_equivariance_6_perms() -> None:
    """Verify exact 0.000 6-perm S3 suit-permutation equivariance for retro_event_pool=True."""
    rng = np.random.default_rng(20260731)
    B, T = 4, 72
    lens = [0, 14, 41, 72]
    ev, el = _make_random_events(rng, B, T, lens, dirty_reserved=False)

    cfg = V72ModelConfig.from_preset(
        "5m_clean",
        enable_s3_equiv=True,
        retro_event_pool=True,
    )
    params = project_s3_equiv_params(init_model_params(cfg, seed=123))

    run_jax = jax.jit(
        lambda e: event_gru_forward(params, e, el, gru_fp32_matmul=True, retro_event_pool=True)
    )
    run_vmem = jax.jit(
        lambda e: event_gru_fused_vmem(
            params, e, el, fp32_matmul=False, interpret=True, retro_event_pool=True
        )
    )

    base_ni = np.asarray(compute_next_info(ev, el))
    base_jax = np.asarray(run_jax(ev), dtype=np.float32)
    base_vmem = np.asarray(run_vmem(ev), dtype=np.float32)

    for p_id in range(S3_NUM_PERMS):
        ev_p = permute_events_u32(ev, p_id)
        ni_p = np.asarray(compute_next_info(ev_p, el))
        np.testing.assert_array_equal(ni_p, base_ni)

        gather_idx = np.asarray(S3_TOKEN39_GATHER[p_id], dtype=np.int32)
        out_jax_p = np.asarray(run_jax(ev_p), dtype=np.float32)
        expected_jax = base_jax[:, gather_idx, :]
        max_err_jax = float(np.max(np.abs(out_jax_p - expected_jax)))
        assert max_err_jax == 0.0, f"S3 perm {p_id} pure-JAX max_err={max_err_jax}"

        out_vmem_p = np.asarray(run_vmem(ev_p), dtype=np.float32)
        expected_vmem = base_vmem[:, gather_idx, :]
        max_err_vmem = float(np.max(np.abs(out_vmem_p - expected_vmem)))
        assert max_err_vmem == 0.0, f"S3 perm {p_id} VMEM max_err={max_err_vmem}"


def _walk_pallas_calls(closed_jaxpr: Any) -> list[Any]:
    out: list[Any] = []

    def _visit(jxr: Any) -> None:
        for e in jxr.eqns:
            if e.primitive.name == "pallas_call":
                out.append(e)
            for v in e.params.values():
                if hasattr(v, "eqns"):
                    _visit(v)
                elif hasattr(v, "jaxpr") and hasattr(v.jaxpr, "eqns"):
                    _visit(v.jaxpr)

    _visit(closed_jaxpr.jaxpr if hasattr(closed_jaxpr, "jaxpr") else closed_jaxpr)
    return out
