from __future__ import annotations

try:
    from _bnet_vgrp_tpu_common import (
        _TINY_BNET_CFG,
        BNET_NOT_TENPAI,
        K_PERMS_24,
        Path,
        _load_train_bnet_module,
        _load_train_h3grp2_module,
        _make_synthetic_hidden_batch,
        bnet_v73_log_prob,
        bnet_v73_sample_worlds,
        encode_h3grp2_features,
        init_bnet_v73_params,
        init_h3grp2_state,
        jax,
        jnp,
        load_bnet_v73_safetensors,
        math,
        np,
        sample_wait_targets_from_mask,
        save_bnet_v73_safetensors,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._bnet_vgrp_tpu_common import (
        _TINY_BNET_CFG,
        BNET_NOT_TENPAI,
        K_PERMS_24,
        Path,
        _load_train_bnet_module,
        _load_train_h3grp2_module,
        _make_synthetic_hidden_batch,
        bnet_v73_log_prob,
        bnet_v73_sample_worlds,
        encode_h3grp2_features,
        init_bnet_v73_params,
        init_h3grp2_state,
        jax,
        jnp,
        load_bnet_v73_safetensors,
        math,
        np,
        sample_wait_targets_from_mask,
        save_bnet_v73_safetensors,
        tempfile,
    )


def test_bnet_v73_sampler_vs_log_prob_exact_parity() -> None:
    """Verify exact 1:1 agreement (`max|diff| < 1e-4`) between sampler and `bnet_v73_log_prob`."""
    cfg = _TINY_BNET_CFG
    params = init_bnet_v73_params(cfg, seed=404)
    B = 4
    rng = np.random.default_rng(404)
    enc = jnp.asarray(rng.normal(0.0, 0.35, size=(B, 39, cfg.enc_dim)), dtype=jnp.bfloat16)
    b2_logits = jnp.asarray(rng.normal(0.0, 0.4, size=(B, 3, 34)), dtype=jnp.float32)
    counts, row_s, col_s = _make_synthetic_hidden_batch(B, seed=404)
    opp_rii = np.array(
        [[True, False, False], [False, True, False], [False, False, True], [True, True, False]]
    )
    gb = np.zeros((B, 3, 34), dtype=np.bool_)
    gb[:, :, 0:4] = True
    ex = col_s[:, :34] == 0
    forbid = (counts == 0) & (rng.random(counts.shape) < 0.3)
    forbid[:, 3, :] = False

    for use_forbid, temp, wtemp, k_per in (
        (False, 1.0, 1.0, 1),
        (True, 0.8, 0.9, 1),
        (True, 1.15, 0.75, 4),
    ):
        forb_j = jnp.asarray(forbid) if use_forbid else None
        samp = bnet_v73_sample_worlds(
            params,
            cfg,
            jax.random.PRNGKey(404 + k_per),
            enc,
            jnp.asarray(row_s),
            jnp.asarray(col_s),
            num_worlds_per_state=k_per,
            b2_wait_logits=b2_logits,
            opp_riichi=jnp.asarray(opp_rii),
            genbutsu_mask=jnp.asarray(gb),
            exhausted_mask=jnp.asarray(ex),
            forbid_4x37=forb_j,
            temperature=temp,
            wait_temperature=wtemp,
        )
        lp = bnet_v73_log_prob(
            params,
            cfg,
            jnp.repeat(enc, k_per, axis=0),
            samp.worlds,
            samp.wait_u,
            jnp.repeat(jnp.asarray(row_s), k_per, axis=0),
            jnp.repeat(jnp.asarray(col_s), k_per, axis=0),
            b2_wait_logits=jnp.repeat(b2_logits, k_per, axis=0),
            opp_riichi=jnp.repeat(jnp.asarray(opp_rii), k_per, axis=0),
            genbutsu_mask=jnp.repeat(jnp.asarray(gb), k_per, axis=0),
            exhausted_mask=jnp.repeat(jnp.asarray(ex), k_per, axis=0),
            forbid_4x37=None if forb_j is None else jnp.repeat(forb_j, k_per, axis=0),
            temperature=temp,
            wait_temperature=wtemp,
        )
        dw = float(np.max(np.abs(np.asarray(samp.log_prob_wait) - np.asarray(lp.log_prob_wait))))
        dt = float(np.max(np.abs(np.asarray(samp.log_prob_tiles) - np.asarray(lp.log_prob_tiles))))
        d_all = float(np.max(np.abs(np.asarray(samp.log_prob) - np.asarray(lp.log_prob))))
        assert dw < 1.0e-4, f"Wait log_prob mismatch {dw}"
        assert dt < 1.0e-4, f"Tiles log_prob mismatch {dt}"
        assert d_all < 1.0e-4, f"Total log_prob mismatch {d_all}"


def test_bnet_v73_safetensors_metadata_and_gate2_helpers() -> None:
    """Verify P1-25 safetensors metadata round-trip, exact shanten DP, and trainer script helpers."""
    cfg = _TINY_BNET_CFG
    params = init_bnet_v73_params(cfg, seed=505)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "bnet_v73.safetensors"
        save_bnet_v73_safetensors(
            path,
            params,
            cfg,
            raw_riichi_tenpai_rate=0.9125,
            b2_wait_ece=0.0142,
            opp_shanten_emd=0.0831,
            bnet_nll_per_tile=0.7420,
            extra_metadata={"step": 1200},
        )
        loaded_p, loaded_cfg, meta = load_bnet_v73_safetensors(path)
        assert loaded_cfg.enc_dim == cfg.enc_dim and loaded_cfg.d_model == cfg.d_model
        assert meta["wire_version"] == "6"
        assert meta["bnet_version"] == "7.3"
        assert meta["raw_riichi_tenpai_rate"] == "0.912500"
        assert meta["b2_wait_ece"] == "0.014200"
        assert meta["opp_shanten_emd"] == "0.083100"
        assert meta["bnet_nll_per_tile"] == "0.742000"
        assert meta["step"] == "1200"
        for k, v in params.items():
            assert np.array_equal(np.asarray(v), np.asarray(loaded_p[k]))

    # Exact Mahjong shanten verification + Gate-2 metrics + trainer CLI smoke.
    mod = _load_train_bnet_module()
    # 123m 456m 789m 23p 55s -> standard tenpai (shanten=0).
    h_tenpai = np.zeros(34, dtype=np.int32)
    for f in (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 22, 22):
        h_tenpai[f] += 1
    assert mod.compute_hand_shanten_34(h_tenpai, 0) == 0

    # 1111m 456m 789m 234p -> 4-copy karaten tanki on 1m is NOT tenpai (shanten=1).
    h_karaten = np.zeros(34, dtype=np.int32)
    for f in (0, 0, 0, 0, 3, 4, 5, 6, 7, 8, 10, 11, 12):
        h_karaten[f] += 1
    assert mod.compute_hand_shanten_34(h_karaten, 0) == 1

    # Chiitoi tenpai: 11m 22m 33m 44p 55p 66s 7s -> shanten=0.
    h_chii = np.zeros(34, dtype=np.int32)
    for f in (0, 0, 1, 1, 2, 2, 12, 12, 13, 13, 23, 23, 24):
        h_chii[f] += 1
    assert mod.compute_hand_shanten_34(h_chii, 0) == 0

    # Kokushi 13-way tenpai -> shanten=0.
    h_koku = np.zeros(34, dtype=np.int32)
    for f in (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33):
        h_koku[f] = 1
    assert mod.compute_hand_shanten_34(h_koku, 0) == 0

    # Open 1-meld tenpai (10 tiles: 123m 456m 23p 55s, meld_count=1) -> shanten=0.
    h_open = np.zeros(34, dtype=np.int32)
    for f in (0, 1, 2, 3, 4, 5, 10, 11, 22, 22):
        h_open[f] += 1
    assert mod.compute_hand_shanten_34(h_open, 1) == 0

    # Wait target sampling + Gate-2 metric dict + CLI parser smoke.
    b2_mask = np.zeros((2, 3, 34), dtype=np.float32)
    b2_mask[0, 0, [9, 12]] = 1.0
    u_samp = np.asarray(sample_wait_targets_from_mask(jax.random.PRNGKey(1), jnp.asarray(b2_mask)))
    assert u_samp[0, 0] in (9, 12) and u_samp[0, 1] == BNET_NOT_TENPAI

    counts, _, _ = _make_synthetic_hidden_batch(2, seed=505)
    g2 = mod.compute_gate2_metrics(
        sampled_worlds_4x37=counts,
        target_counts_4x37=counts,
        wait_probs_3x35=np.full((2, 3, 35), 1.0 / 35.0, dtype=np.float32),
        b2_wait_mask_3x34=b2_mask,
        opp_riichi_3=np.array([[True, False, False], [False, False, False]]),
        nll_per_tile=0.8,
    )
    assert g2["opp_shanten_emd"] == 0.0 and g2["max_row_err"] == 0.0 and g2["max_col_err"] == 0.0

    # Wire public mask extraction smoke.
    tok = np.zeros((2, 39, 128), dtype=np.float32)
    tok[0, 35, 94] = 1.0  # opp 0 in Riichi
    tok[0, 5, 28] = 1.0  # opp 0 genbutsu face 5
    tok[0, 6, 96] = 1.0  # opp 0 passed_this_cycle face 6
    tok[0, 12, 12] = 1.0  # face 12 exhausted
    tok[0, 36, 93] = 0.5  # opp 1 has 2 melds
    rii_m, gb_m, ex_m, mc_m = mod.extract_bnet_public_masks(jnp.asarray(tok, dtype=jnp.bfloat16))
    assert bool(rii_m[0, 0]) and not bool(rii_m[0, 1])
    assert bool(gb_m[0, 0, 5]) and bool(gb_m[0, 0, 6]) and bool(ex_m[0, 12])
    assert int(mc_m[0, 1]) == 2

    ns = mod.build_arg_parser().parse_args(["--actor-ckpt", "a.safetensors", "--out-dir", "/tmp/x"])
    assert ns.batch_size == 2048 and math.isclose(ns.ood_eps, 0.12)
    assert math.isclose(
        mod.cosine_lr_schedule(500, total_steps=1000, warmup_steps=500, peak_lr=6e-4, min_lr=6e-5),
        6e-4,
    )


def test_h3grp2_v2_markov_specs_grouped_split_and_5check_physics_gate() -> None:
    """Verify H3GRP2 v2 Markov spec generator, source_hanchan_id split, hybrid weights & 5-Check Gate."""
    mod = _load_train_h3grp2_module()

    # 1. Auto Markov branch counts at 50k natural -> (+20k W4, +15k W1-3, +15k S4); tiny -> (0,0,0).
    assert mod.resolve_markov_counts(50000, -1, -1, -1) == (20000, 15000, 15000)
    assert mod.resolve_markov_counts(256, -1, -1, -1) == (0, 0, 0)
    assert mod.resolve_markov_counts(256, 12, 8, 10) == (12, 8, 10)

    # 2. Default CLI parser has --loss-mode hybrid, --markov-sample-weight 0.35, --hanchans 50000.
    ns = mod.build_arg_parser().parse_args([])
    assert ns.loss_mode == "hybrid"
    assert math.isclose(ns.markov_sample_weight, 0.35, abs_tol=1.0e-6)
    assert ns.hanchans == 50000
    assert (
        ns.markov_w4_hanchans == -1 and ns.markov_w13_hanchans == -1 and ns.markov_s4_hanchans == -1
    )

    # 3. Synthetic natural dataset + Stage-2 Markov kyoku specs -> exact conservation & sub-30k West.
    n_nat = 40
    rng = np.random.default_rng(721)
    gk_nat = np.full((n_nat,), 7, dtype=np.int32)
    hb_nat = np.zeros((n_nat,), dtype=np.int32)
    ky_nat = np.zeros((n_nat,), dtype=np.int32)
    sc_nat = np.tile(np.array([[28000.0, 26000.0, 24000.0, 22000.0]], dtype=np.float32), (n_nat, 1))
    iw_nat = np.tile(np.array([[0, 1, 2, 3]], dtype=np.int32), (n_nat, 1))
    x_nat = np.asarray(
        encode_h3grp2_features(gk_nat, hb_nat, ky_nat, sc_nat, init_wind=iw_nat), dtype=np.float32
    )
    hid_nat = np.arange(n_nat, dtype=np.int32)
    nat_ds = mod.KyokuDataset(
        x_cur=x_nat,
        x_next=x_nat,
        is_last_kyoku=np.ones((n_nat,), dtype=np.bool_),
        term_perm=rng.integers(0, 24, size=(n_nat,), dtype=np.int32),
        hanchan_id=hid_nat,
        grand_kyoku=gk_nat,
        honba=hb_nat,
        kyotaku=ky_nat,
        scores_pts=sc_nat,
        init_wind=iw_nat,
        n_hanchans=n_nat,
        n_west_hanchans=0,
        n_oorasu_states=n_nat,
        n_low_score_states=0,
        source_hanchan_id=hid_nat.copy(),
        sample_weight=np.ones((n_nat,), dtype=np.float32),
        n_markov_hanchans=0,
    )

    specs = mod.generate_markov_kyoku_specs(nat_ds, n_w4=30, n_w13=24, n_s4=24, seed=721)
    assert specs.round_idx.shape == (78,)
    assert int(np.sum(specs.round_idx == 11)) == 30
    assert int(np.sum((specs.round_idx >= 8) & (specs.round_idx <= 10))) == 24
    assert int(np.sum(specs.round_idx == 7)) == 24
    # Exact 100,000-pt conservation (`sum(scores_100) + 10*kyotaku == 1000`) & sub-30k on West rounds.
    tot_100 = np.sum(specs.scores_100, axis=-1) + 10 * specs.riichi_sticks
    assert np.all(tot_100 == 1000), f"Score conservation violated: {tot_100[:10]}"
    assert np.all(np.min(specs.scores_100, axis=-1) >= 0)
    west_m = specs.round_idx >= 8
    assert np.all(np.max(specs.scores_100[west_m], axis=-1) < 300), "West specs must be <30k"

    # 4. Grouped train/val split by source_hanchan_id prevents parent-child branch leakage.
    mk_hid = np.arange(n_nat, n_nat + 20, dtype=np.int32)
    mk_src = np.arange(0, 20, dtype=np.int32)  # branches derived from natural hanchans 0..19!
    mk_ds = mod.KyokuDataset(
        x_cur=x_nat[:20],
        x_next=x_nat[:20],
        is_last_kyoku=np.ones((20,), dtype=np.bool_),
        term_perm=rng.integers(0, 24, size=(20,), dtype=np.int32),
        hanchan_id=mk_hid,
        grand_kyoku=np.full((20,), 11, dtype=np.int32),
        honba=np.zeros((20,), dtype=np.int32),
        kyotaku=np.zeros((20,), dtype=np.int32),
        scores_pts=sc_nat[:20],
        init_wind=iw_nat[:20],
        n_hanchans=20,
        n_west_hanchans=20,
        n_oorasu_states=20,
        n_low_score_states=0,
        source_hanchan_id=mk_src,
        sample_weight=np.full((20,), 0.35, dtype=np.float32),
        n_markov_hanchans=20,
    )
    comb = mod.KyokuDataset.concat([nat_ds, mk_ds])
    tr_ds, va_ds = mod.split_by_hanchan_id(comb, val_frac=0.20, seed=721)
    assert set(tr_ds.resolved_source_ids().tolist()).isdisjoint(
        set(va_ds.resolved_source_ids().tolist())
    ), "source_hanchan_id leakage detected across train/val split!"

    # 5. Sample-weighted hybrid step runs finite and respects 0.35 Markov weights.
    st0 = init_h3grp2_state(seed=721)
    st1, aux1 = mod._h3grp2_weighted_train_step(
        st0,
        x_cur=jnp.asarray(comb.x_cur[:16]),
        x_next=jnp.asarray(comb.x_next[:16]),
        is_last_kyoku=jnp.array([False] * 8 + [True] * 8, dtype=jnp.bool_),
        term_perm_idx=jnp.asarray(comb.term_perm[:16]),
        row_weight=jnp.array([1.0] * 8 + [0.35] * 8, dtype=jnp.float32),
        mc_mix_nonterm=0.5,
        lr=jnp.float32(1.0e-3),
        weight_decay=1.0e-4,
        ema_decay=0.99,
        grad_clip=1.0,
    )
    assert math.isfinite(float(aux1["loss"])) and float(aux1["nonfinite"]) == 0.0
    assert int(st1.step) == 1

    # 6. 5-Check Physics Gate: passes on physically consistent oracle, catches W4 dealer inversion!
    class _GoodOracle:
        def predict_marginals_batch(
            self,
            scores_pts: np.ndarray,
            grand_kyoku: np.ndarray,
            honba: np.ndarray,
            kyotaku: np.ndarray,
            init_dealers: np.ndarray,
        ) -> np.ndarray:
            del honba, kyotaku, init_dealers
            n = int(scores_pts.shape[0])
            out = np.zeros((n, 4, 4), dtype=np.float32)
            for i in range(n):
                gk = int(grand_kyoku[i])
                sc = scores_pts[i].astype(np.float64)
                if gk == 0:
                    out[i] = np.full((4, 4), 0.25, dtype=np.float32)
                    continue
                # Score + dealer renchan advantage + kamicha exact tie-break!
                dlr = gk % 4
                strength = (sc - 25000.0) / 5000.0
                strength[dlr] += 0.65
                strength += np.array([0.12, 0.04, -0.04, -0.12])
                # Softmax over 24 perms -> exact doubly-stochastic marginals.
                lp = np.zeros((24,), dtype=np.float64)
                for pi, perm in enumerate(K_PERMS_24):
                    lp[pi] = (
                        3.0 * strength[perm[0]]
                        + 1.0 * strength[perm[1]]
                        - 1.0 * strength[perm[2]]
                        - 3.0 * strength[perm[3]]
                    )
                lp -= np.max(lp)
                p24 = np.exp(lp)
                p24 /= np.sum(p24)
                for pi, perm in enumerate(K_PERMS_24):
                    for rk, s_id in enumerate(perm):
                        out[i, s_id, rk] += float(p24[pi])
            return out

    good_gate = mod.run_h3grp2_physics_gate(
        _GoodOracle(), val_ece=0.0008, oracle_max_diff=1.0e-6, cpp_max_diff=2.0e-6, verbose=False
    )
    assert good_gate["passed"], (
        f"Expected 5-Check Physics Gate PASS, got {good_gate['failed_checks']}"
    )
    assert all(good_gate["checks"].values())

    # Inject W4 dealer inversion & high ECE -> Check 2 and Check 4 MUST FAIL!
    class _InvertedW4Oracle(_GoodOracle):
        def predict_marginals_batch(
            self,
            scores_pts: np.ndarray,
            grand_kyoku: np.ndarray,
            honba: np.ndarray,
            kyotaku: np.ndarray,
            init_dealers: np.ndarray,
        ) -> np.ndarray:
            m = super().predict_marginals_batch(
                scores_pts, grand_kyoku, honba, kyotaku, init_dealers
            )
            for i in range(int(scores_pts.shape[0])):
                if int(grand_kyoku[i]) == 11:
                    # Swap seat 3 (W4 dealer) and seat 2 -> reproduces live v1 W4 dealer inversion!
                    tmp = m[i, 3].copy()
                    m[i, 3] = m[i, 2]
                    m[i, 2] = tmp
            return m

    bad_gate = mod.run_h3grp2_physics_gate(
        _InvertedW4Oracle(), val_ece=0.0045, oracle_max_diff=1.0e-6, verbose=False
    )
    assert not bad_gate["passed"]
    assert not bad_gate["checks"]["check2_close24_w4_dealer"]
    assert not bad_gate["checks"]["check4_val_ece"]
