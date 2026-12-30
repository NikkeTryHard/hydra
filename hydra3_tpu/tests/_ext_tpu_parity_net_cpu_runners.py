from __future__ import annotations

try:
    from _ext_tpu_parity_common import (
        DEFAULT_EPSILON_CKPT,
        DEFAULT_MORTAL_CKPT,
        DEFAULT_V71_CKPT,
        EPS_CAND_CODES,
        EPS_EXPECTED_PARAMS,
        EPS_EXPECTED_TENSORS,
        EPS_FIXED,
        EPS_GATE_KINDS,
        MORTAL_ACT_SPACE,
        MORTAL_CONV_CH,
        MORTAL_EXPECTED_TENSORS,
        MORTAL_FALLBACK_ACT,
        MORTAL_ILLEGAL_Q,
        MORTAL_IN_CH,
        MORTAL_NUM_BLOCKS,
        MORTAL_SEQ_LEN,
        V71_ACTION_WIDTH,
        V71_LOGIT_SOFTCAP,
        V71_MAX_LEGAL_CANDS,
        V71_SEQ_LEN,
        V71_TOKEN_WIDTH,
        Any,
        EpsilonPrismParams,
        Hydra711Params,
        Mapping,
        MortalV4Params,
        Path,
        Sequence,
        count_epsilon_params,
        epsilon_forward_batch,
        epsilon_forward_single,
        expected_mortal_v4_specs,
        get_epsilon_forward_jit,
        hydra711_forward_batch,
        init_synthetic_hydra711_params,
        jax,
        jnp,
        load_epsilon_v760_params,
        load_hydra711_params,
        load_mortal_v4_params,
        make_hydra711_jit,
        make_synthetic_mortal_v4_params,
        mortal_b54_pallas,
        mortal_v4_forward_xla,
        mortal_v4_head_dqn,
        mortal_v4_stem,
        mortal_v4_trunk_xla,
        np,
        pack_hydra711_params,
        pack_mortal_b54_vmem_weights,
        time,
    )
except ModuleNotFoundError:
    from tests._ext_tpu_parity_common import (
        DEFAULT_EPSILON_CKPT,
        DEFAULT_MORTAL_CKPT,
        DEFAULT_V71_CKPT,
        EPS_CAND_CODES,
        EPS_EXPECTED_PARAMS,
        EPS_EXPECTED_TENSORS,
        EPS_FIXED,
        EPS_GATE_KINDS,
        MORTAL_ACT_SPACE,
        MORTAL_CONV_CH,
        MORTAL_EXPECTED_TENSORS,
        MORTAL_FALLBACK_ACT,
        MORTAL_ILLEGAL_Q,
        MORTAL_IN_CH,
        MORTAL_NUM_BLOCKS,
        MORTAL_SEQ_LEN,
        V71_ACTION_WIDTH,
        V71_LOGIT_SOFTCAP,
        V71_MAX_LEGAL_CANDS,
        V71_SEQ_LEN,
        V71_TOKEN_WIDTH,
        Any,
        EpsilonPrismParams,
        Hydra711Params,
        Mapping,
        MortalV4Params,
        Path,
        Sequence,
        count_epsilon_params,
        epsilon_forward_batch,
        epsilon_forward_single,
        expected_mortal_v4_specs,
        get_epsilon_forward_jit,
        hydra711_forward_batch,
        init_synthetic_hydra711_params,
        jax,
        jnp,
        load_epsilon_v760_params,
        load_hydra711_params,
        load_mortal_v4_params,
        make_hydra711_jit,
        make_synthetic_mortal_v4_params,
        mortal_b54_pallas,
        mortal_v4_forward_xla,
        mortal_v4_head_dqn,
        mortal_v4_stem,
        mortal_v4_trunk_xla,
        np,
        pack_hydra711_params,
        pack_mortal_b54_vmem_weights,
        time,
    )


def _make_synthetic_epsilon_params(seed: int = 0) -> EpsilonPrismParams:
    """Build exact 66-leaf, 1,766,610-param finite synthetic `EpsilonPrismParams`."""
    rng = np.random.default_rng(seed)

    def _rn(shape: tuple[int, ...], s: float = 0.02) -> jax.Array:
        return jnp.asarray(rng.normal(0.0, s, size=shape).astype(np.float32), dtype=jnp.float32)

    def _enc() -> tuple[jax.Array, ...]:
        return (
            jnp.ones((256,), dtype=jnp.float32),
            _rn((256, 384)),
            _rn((384,), 0.01),
            _rn((112, 8)),
            _rn((128, 256)),
            _rn((256,), 0.01),
            jnp.ones((256,), dtype=jnp.float32),
            _rn((256, 512)),
            _rn((512,), 0.01),
            _rn((512, 256)),
            _rn((256,), 0.01),
        )

    ones256 = jnp.ones((256,), dtype=jnp.float32)
    return EpsilonPrismParams(
        _rn((149, 16)),
        _rn((187, 256)),
        _rn((256,), 0.01),
        _rn((238, 16)),
        _rn((248, 256)),
        _rn((256,), 0.01),
        _rn((91, 8)),
        _rn((102, 256)),
        _rn((256,), 0.01),
        _rn((193, 8)),
        _rn((69, 256)),
        _rn((256,), 0.01),
        *_enc(),
        *_enc(),
        ones256,
        _rn((255, 8)),
        _rn((144, 256)),
        _rn((256,), 0.01),
        _rn((256, 256)),
        ones256,
        _rn((256, 128)),
        _rn((128,), 0.01),
        _rn((256, 256)),
        _rn((256,), 0.01),
        _rn((EPS_CAND_CODES, 128)),
        _rn((EPS_CAND_CODES, 128)),
        _rn((128, 256)),
        _rn((256,), 0.01),
        ones256,
        _rn((256, 512)),
        _rn((512,), 0.01),
        _rn((512, 256)),
        _rn((256,), 0.01),
        ones256,
        _rn((256, 256)),
        _rn((256,), 0.01),
        _rn((256,), 0.05),
        _rn((8,), 0.05),
        ones256,
        _rn((768, 256)),
        _rn((256,), 0.01),
        _rn((EPS_GATE_KINDS, 256)),
        _rn((EPS_GATE_KINDS, 10, 256)),
        _rn((EPS_GATE_KINDS, 256)),
        _rn((EPS_GATE_KINDS,), 0.01),
        _rn((EPS_GATE_KINDS, 10)),
    )


def _make_synthetic_epsilon_row(
    rng: np.random.Generator,
    *,
    n_events: int = 6,
) -> dict[str, Any]:
    """Create one valid Epsilon-Prism tokenized row exercising roles 0..6 and tiebreak."""
    seq = EPS_FIXED + n_events
    n_trans = 6
    n_actions = 9

    round_cat = rng.integers(0, 2, size=(21,), dtype=np.int32)
    round_scalar = rng.normal(0.0, 0.3, size=(1,)).astype(np.float32)
    seat_cat = rng.integers(0, 2, size=(4, 21), dtype=np.int32)
    seat_scalar = rng.normal(0.0, 0.3, size=(4, 2)).astype(np.float32)
    tile_cat = rng.integers(0, 2, size=(34, 18), dtype=np.int32)
    event_cat = rng.integers(0, 2, size=(n_events, 12), dtype=np.int32)
    event_scalar = rng.normal(0.0, 0.3, size=(n_events,)).astype(np.float32)

    rel_codes = np.zeros((seq, seq, 2), dtype=np.int16)
    rel_codes[:, :, 0] = rng.integers(0, 0x7FFF, size=(seq, seq), dtype=np.int16)
    rel_codes[:, :, 1] = rng.integers(0, 0x0FFF, size=(seq, seq), dtype=np.int16)

    trans_cat = rng.integers(0, 2, size=(n_trans, 18), dtype=np.int32)
    trans_cat[:, 1] = rng.integers(1, 35, size=(n_trans,), dtype=np.int32)
    trans_cat[:, 3] = rng.integers(0, 35, size=(n_trans,), dtype=np.int32)
    trans_scalar = rng.normal(0.0, 0.3, size=(n_trans, 6)).astype(np.float32)
    trans_code = rng.integers(0, EPS_CAND_CODES, size=(n_trans, EPS_FIXED), dtype=np.int32)
    discard_exact = rng.normal(0.0, 0.3, size=(n_trans, 8)).astype(np.float32)

    # Columns: [action_id, first_t, cnt_t, role, base_act, rep] covering all roles 0..6.
    action_col = np.array(
        [
            [0, 0, 1, 0, -1, 0],
            [1, 1, 1, 0, -1, 1],
            [2, 1, 1, 0, -1, 1],
            [3, 2, 1, 1, 0, 3],
            [4, 3, 2, 2, 1, 4],
            [5, 5, 1, 3, -1, 5],
            [6, 5, 1, 4, -1, 6],
            [7, 0, 1, 5, 0, 7],
            [8, 0, 1, 6, -1, 8],
        ],
        dtype=np.int32,
    )
    action_exact = rng.normal(0.0, 0.3, size=(n_actions, 10)).astype(np.float32)
    raw_prior = rng.uniform(0.05, 1.0, size=(n_actions,)).astype(np.float32)
    prior = (raw_prior / np.sum(raw_prior)).astype(np.float32)
    return {
        "n_events": n_events,
        "n_trans": n_trans,
        "n_actions": n_actions,
        "round_cat": round_cat,
        "round_scalar": round_scalar,
        "seat_cat": seat_cat,
        "seat_scalar": seat_scalar,
        "tile_cat": tile_cat,
        "event_cat": event_cat,
        "event_scalar": event_scalar,
        "rel_codes": rel_codes,
        "trans_cat": trans_cat,
        "trans_scalar": trans_scalar,
        "trans_code": trans_code,
        "discard_exact": discard_exact,
        "action_col": action_col,
        "action_exact": action_exact,
        "prior": prior,
    }


def _pack_epsilon_rows_to_batch(rows: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """Pack variable-length single Epsilon rows into a contiguous zero-padded batch dict."""
    bsz = len(rows)
    max_ev = max(int(r["n_events"]) for r in rows)
    max_tr = max(int(r["n_trans"]) for r in rows)
    max_act = max(int(r["n_actions"]) for r in rows)
    seq = EPS_FIXED + max_ev

    batch: dict[str, np.ndarray] = {
        "round_cat": np.zeros((bsz, 21), dtype=np.int32),
        "round_scalar": np.zeros((bsz, 1), dtype=np.float32),
        "seat_cat": np.zeros((bsz, 4, 21), dtype=np.int32),
        "seat_scalar": np.zeros((bsz, 4, 2), dtype=np.float32),
        "tile_cat": np.zeros((bsz, 34, 18), dtype=np.int32),
        "event_cat": np.zeros((bsz, max_ev, 12), dtype=np.int32),
        "event_scalar": np.zeros((bsz, max_ev, 1), dtype=np.float32),
        "rel_codes": np.zeros((bsz, seq, seq, 2), dtype=np.int16),
        "n_events": np.zeros((bsz,), dtype=np.int32),
        "trans_cat": np.zeros((bsz, max_tr, 18), dtype=np.int32),
        "trans_scalar": np.zeros((bsz, max_tr, 6), dtype=np.float32),
        "trans_code": np.zeros((bsz, max_tr, EPS_FIXED), dtype=np.int32),
        "discard_exact": np.zeros((bsz, max_tr, 8), dtype=np.float32),
        "n_trans": np.zeros((bsz,), dtype=np.int32),
        "action_col": np.zeros((bsz, max_act, 6), dtype=np.int32),
        "action_exact": np.zeros((bsz, max_act, 10), dtype=np.float32),
        "prior": np.zeros((bsz, max_act), dtype=np.float32),
        "n_actions": np.zeros((bsz,), dtype=np.int32),
    }
    for i, r in enumerate(rows):
        ne = int(r["n_events"])
        nt = int(r["n_trans"])
        na = int(r["n_actions"])
        s_i = EPS_FIXED + ne
        batch["round_cat"][i] = np.asarray(r["round_cat"], dtype=np.int32)
        batch["round_scalar"][i] = np.asarray(r["round_scalar"], dtype=np.float32).reshape(1)
        batch["seat_cat"][i] = np.asarray(r["seat_cat"], dtype=np.int32).reshape(4, 21)
        batch["seat_scalar"][i] = np.asarray(r["seat_scalar"], dtype=np.float32).reshape(4, 2)
        batch["tile_cat"][i] = np.asarray(r["tile_cat"], dtype=np.int32).reshape(34, 18)
        if ne > 0:
            batch["event_cat"][i, :ne] = np.asarray(r["event_cat"], dtype=np.int32).reshape(ne, 12)
            batch["event_scalar"][i, :ne, 0] = np.asarray(
                r["event_scalar"], dtype=np.float32
            ).reshape(ne)
        batch["rel_codes"][i, :s_i, :s_i] = np.asarray(r["rel_codes"], dtype=np.int16).reshape(
            s_i, s_i, 2
        )
        batch["n_events"][i] = ne
        batch["trans_cat"][i, :nt] = np.asarray(r["trans_cat"], dtype=np.int32).reshape(nt, 18)
        batch["trans_scalar"][i, :nt] = np.asarray(r["trans_scalar"], dtype=np.float32).reshape(
            nt, 6
        )
        batch["trans_code"][i, :nt] = np.asarray(r["trans_code"], dtype=np.int32).reshape(
            nt, EPS_FIXED
        )
        batch["discard_exact"][i, :nt] = np.asarray(r["discard_exact"], dtype=np.float32).reshape(
            nt, 8
        )
        batch["n_trans"][i] = nt
        batch["action_col"][i, :na] = np.asarray(r["action_col"], dtype=np.int32).reshape(na, 6)
        batch["action_exact"][i, :na] = np.asarray(r["action_exact"], dtype=np.float32).reshape(
            na, 10
        )
        batch["prior"][i, :na] = np.asarray(r["prior"], dtype=np.float32).reshape(na)
        batch["n_actions"][i] = na
    return batch


def _run_mortal_net_and_pallas_cpu(
    mortal_ckpt: Path = DEFAULT_MORTAL_CKPT,
    *,
    full_pallas: bool = False,
) -> MortalV4Params:
    """Verify Mortal v4 loading, NLC/NCHW XLA forward, and Pallas interpret race+value parity."""
    t0 = time.perf_counter()
    assert len(expected_mortal_v4_specs()) == MORTAL_EXPECTED_TENSORS
    if mortal_ckpt.is_file():
        params = load_mortal_v4_params(mortal_ckpt)
        src = f"real:{mortal_ckpt.name}"
    else:
        params = make_synthetic_mortal_v4_params(seed=0)
        src = "synthetic"

    assert params.stem_w.shape == (3, MORTAL_IN_CH, MORTAL_CONV_CH)
    assert params.conv0_w.shape == (MORTAL_NUM_BLOCKS, 3, MORTAL_CONV_CH, MORTAL_CONV_CH)
    for idx, leaf in enumerate(params):
        assert bool(jnp.all(jnp.isfinite(leaf))), f"Non-finite Mortal leaf {idx}"

    rng = np.random.default_rng(101)
    obs_nlc = jnp.asarray(
        rng.normal(0.0, 0.25, size=(2, MORTAL_SEQ_LEN, MORTAL_IN_CH)).astype(np.float32)
    )
    obs_nchw = jnp.swapaxes(obs_nlc, 1, 2)
    mask46 = np.zeros((2, MORTAL_ACT_SPACE), dtype=np.uint8)
    mask46[0, [0, 4, 12, 27, 45]] = 1
    mask46_j = jnp.asarray(mask46)

    q_nlc, act_nlc = mortal_v4_forward_xla(params, obs_nlc, mask46_j, nlc=True, precision="fp32")
    q_nchw, act_nchw = mortal_v4_forward_xla(
        params, obs_nchw, mask46_j, nlc=False, precision="fp32"
    )
    assert q_nlc.shape == (2, MORTAL_ACT_SPACE) and act_nlc.shape == (2,)
    assert int(act_nlc[1]) == MORTAL_FALLBACK_ACT, f"Zero-mask fallback failed: {act_nlc[1]}"
    assert mask46[0, int(act_nlc[0])] == 1, f"Illegal Mortal action: {act_nlc[0]}"
    assert bool(jnp.all(jnp.isfinite(q_nlc[0, mask46[0] == 1])))
    assert bool(jnp.all(q_nlc[0, mask46[0] == 0] == jnp.float32(MORTAL_ILLEGAL_Q)))
    nlc_diff = float(jnp.max(jnp.abs(q_nlc[0, mask46[0] == 1] - q_nchw[0, mask46[0] == 1])))
    assert nlc_diff < 2.0e-5 and int(act_nlc[0]) == int(act_nchw[0]), f"NLC/NCHW diff={nlc_diff}"

    q_bf16, act_bf16 = mortal_v4_forward_xla(params, obs_nlc, mask46_j, nlc=True, precision="bf16")
    assert bool(jnp.all(jnp.isfinite(q_bf16[0, mask46[0] == 1])))
    assert mask46[0, int(act_bf16[0])] == 1

    # Pallas VMEM trunk with interpret=True (automatically runs detect_races=True).
    # num_blocks=4 exercises prologue, even block, odd non-last bridge, odd last block, epilogue.
    n_blk = MORTAL_NUM_BLOCKS if full_pallas else 4
    obs_p = jnp.asarray(
        rng.normal(0.0, 0.2, size=(16, MORTAL_SEQ_LEN, MORTAL_IN_CH)).astype(np.float32)
    )
    mask_p = np.zeros((16, MORTAL_ACT_SPACE), dtype=np.uint8)
    for b in range(16):
        mask_p[b, [b % 34, (b + 7) % 34, 45]] = 1
    x_stem = mortal_v4_stem(params, obs_p, nlc=True, precision="fp32")
    packed = pack_mortal_b54_vmem_weights(params, precision="fp32")
    y_ref = mortal_v4_trunk_xla(params, x_stem, precision="fp32", num_blocks=n_blk)
    y_pal = mortal_b54_pallas(x_stem, packed, precision="fp32", num_blocks=n_blk, interpret=True)
    pal_diff = float(jnp.max(jnp.abs(y_ref - y_pal)))
    assert pal_diff < 1.0e-4, f"mortal_b54_pallas(detect_races=True) trunk diff={pal_diff}"
    _, a_ref = mortal_v4_head_dqn(params, y_ref, jnp.asarray(mask_p), precision="fp32")
    _, a_pal = mortal_v4_head_dqn(params, y_pal, jnp.asarray(mask_p), precision="fp32")
    assert bool(jnp.array_equal(a_ref, a_pal)), f"Pallas head argmax mismatch: {a_ref} vs {a_pal}"

    print(
        f"[PASS] mortal_net + mortal_b54_pallas(interpret=True, detect_races=True) "
        f"[{src}, blocks={n_blk}, nlc_diff={nlc_diff:.2e}, pal_diff={pal_diff:.2e}, "
        f"{time.perf_counter() - t0:.2f}s]"
    )
    return params


def _run_epsilon_net_cpu(
    epsilon_ckpt: Path = DEFAULT_EPSILON_CKPT,
) -> EpsilonPrismParams:
    """Verify Epsilon-Prism v760 DJL loading, single-vs-batch parity, and tiebreak/precision."""
    t0 = time.perf_counter()
    if epsilon_ckpt.is_file():
        params = load_epsilon_v760_params(epsilon_ckpt)
        src = f"real:{epsilon_ckpt.name}"
    else:
        params = _make_synthetic_epsilon_params(seed=0)
        src = "synthetic"

    assert len(params) == EPS_EXPECTED_TENSORS
    assert count_epsilon_params(params) == EPS_EXPECTED_PARAMS
    for idx, leaf in enumerate(params):
        assert bool(jnp.all(jnp.isfinite(leaf))), f"Non-finite Epsilon leaf {idx}"

    rng = np.random.default_rng(202)
    row0 = _make_synthetic_epsilon_row(rng, n_events=0)
    row1 = _make_synthetic_epsilon_row(rng, n_events=6)
    batch = _pack_epsilon_rows_to_batch([row0, row1])

    sc_b, idx_b = epsilon_forward_batch(params, batch, precision="fp32")
    assert sc_b.shape == (2, 9) and idx_b.shape == (2,)
    max_sb_diff = 0.0
    for i, row in enumerate((row0, row1)):
        na = int(row["n_actions"])
        sc_s, idx_s = epsilon_forward_single(params, row, precision="fp32")
        assert bool(jnp.all(jnp.isfinite(sc_b[i, :na])))
        assert 0 <= int(idx_b[i]) < na
        assert int(idx_b[i]) == int(idx_s), f"Epsilon row {i} argmax {idx_b[i]} != {idx_s}"
        # Actions 1 and 2 share rep=1 -> exact identical score before prior tiebreak.
        assert float(jnp.abs(sc_s[1] - sc_s[2])) < 1.0e-6
        max_sb_diff = max(max_sb_diff, float(jnp.max(jnp.abs(sc_b[i, :na] - sc_s))))
    assert max_sb_diff < 1.0e-4, f"Epsilon single vs batch max_diff={max_sb_diff}"

    for prec in ("tf32", "bf16"):
        sc_p, idx_p = get_epsilon_forward_jit(precision=prec)(params, batch)
        assert bool(jnp.all(jnp.isfinite(sc_p)))
        assert bool(jnp.all((idx_p >= 0) & (idx_p < 9)))

    print(
        f"[PASS] epsilon_net [{src}, tensors={len(params)}, params={EPS_EXPECTED_PARAMS}, "
        f"single_vs_batch={max_sb_diff:.2e}, {time.perf_counter() - t0:.2f}s]"
    )
    return params


def _run_hydra711_net_cpu(
    v71_ckpt: Path = DEFAULT_V71_CKPT,
) -> Hydra711Params:
    """Verify Hydra 7.1.1 loading, factored vs direct scorer parity, and raw BF16 wire bits."""
    t0 = time.perf_counter()
    if v71_ckpt.is_file():
        params = load_hydra711_params(v71_ckpt, precision="fp32", verify_all_tensors=True)
        src = f"real:{v71_ckpt.name}"
    else:
        params = init_synthetic_hydra711_params(precision="fp32")
        src = "synthetic"

    assert params.feat_w.shape == (512, V71_TOKEN_WIDTH)
    assert params.blk_qgkv_w.shape == (8, 2048, 512)
    for idx, leaf in enumerate(params):
        assert bool(jnp.all(jnp.isfinite(leaf))), f"Non-finite Hydra711 leaf {idx}"

    rng = np.random.default_rng(303)
    tokens_f32 = rng.normal(0.0, 0.35, size=(2, V71_SEQ_LEN, V71_TOKEN_WIDTH)).astype(np.float32)
    tokens_f32[:, :34, 0] = rng.integers(0, 5, size=(2, 34)).astype(np.float32)
    tokens_f32[:, :34, 1] = rng.integers(0, 2, size=(2, 34)).astype(np.float32)

    cands = np.full((2, V71_MAX_LEGAL_CANDS, V71_ACTION_WIDTH), -1, dtype=np.int8)
    n_legal = np.array([10, 6], dtype=np.int32)
    for b in range(2):
        for k in range(int(n_legal[b])):
            cands[b, k, 0] = k
            cands[b, k, 1] = k % 13
            cands[b, k, 2] = (k % 4) if k % 3 == 0 else -1
            cands[b, k, 3] = (k * 3) % 34 if k != 5 else -1
            cands[b, k, 4] = 1 if k == 2 else 0
            cands[b, k, 5] = 1 if k == 3 else 0
            cands[b, k, 6] = 1 if k == 4 else 0
            cands[b, k, 7] = (k * 3) % 34
            if k == 4:
                cands[b, k, 8] = (k * 3) % 34  # duplicate removed face
                cands[b, k, 11] = 1
            cands[b, k, 15] = 1 if k == 1 else 0

    lg_fac, idx_fac = hydra711_forward_batch(
        params,
        jnp.asarray(tokens_f32),
        jnp.asarray(cands),
        jnp.asarray(n_legal),
        precision="fp32",
        factored_scorer=True,
    )
    lg_dir, idx_dir = hydra711_forward_batch(
        params,
        jnp.asarray(tokens_f32),
        jnp.asarray(cands),
        jnp.asarray(n_legal),
        precision="fp32",
        factored_scorer=False,
    )
    fac_diff = 0.0
    for b in range(2):
        nl = int(n_legal[b])
        assert 0 <= int(idx_fac[b]) < nl
        assert int(idx_fac[b]) == int(idx_dir[b])
        assert bool(jnp.all(jnp.isfinite(lg_fac[b, :nl])))
        assert float(jnp.max(jnp.abs(lg_fac[b, :nl]))) <= V71_LOGIT_SOFTCAP + 1.0e-5
        assert bool(jnp.all(lg_fac[b, nl:] == jnp.float32(-1.0e30)))
        fac_diff = max(fac_diff, float(jnp.max(jnp.abs(lg_fac[b, :nl] - lg_dir[b, :nl]))))
    assert fac_diff < 5.0e-4, f"Hydra711 factored vs direct scorer diff={fac_diff}"

    # BF16 wire bits check: raw uint16 BF16 tokens vs unpacked float32 must match bit-for-bit.
    p_bf16 = pack_hydra711_params(params, "bf16")
    tok_bf16_u16 = jax.lax.bitcast_convert_type(
        jnp.asarray(tokens_f32, dtype=jnp.bfloat16), jnp.uint16
    )
    tok_unpacked_f32 = jax.lax.bitcast_convert_type(tok_bf16_u16, jnp.bfloat16).astype(jnp.float32)
    jit_bf16 = make_hydra711_jit(precision="bf16")
    lg_u16, idx_u16 = jit_bf16(p_bf16, tok_bf16_u16, jnp.asarray(cands), jnp.asarray(n_legal))
    lg_f32, idx_f32 = jit_bf16(p_bf16, tok_unpacked_f32, jnp.asarray(cands), jnp.asarray(n_legal))
    wire_diff = float(jnp.max(jnp.abs(lg_u16 - lg_f32)))
    assert wire_diff == 0.0 and bool(jnp.array_equal(idx_u16, idx_f32))

    print(
        f"[PASS] hydra711_net [{src}, factored_vs_direct={fac_diff:.2e}, "
        f"bf16_u16_wire_diff={wire_diff:.1e}, {time.perf_counter() - t0:.2f}s]"
    )
    return params
