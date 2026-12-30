from __future__ import annotations

from ._common import (
    _REPO_ROOT,
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    DESC_COL_PRIMARY_RED,
    KIND_DISCARD,
    KIND_RIICHI_DISCARD,
    KIND_TSUMOGIRI,
    TOK_MATCH_COL_OORASU_SUB30K,
    TOK_MATCH_ROW,
    TOK_OPP_SEAT_SLICE,
    TOK_SEAT_COL_RIICHI,
    TOK_TILE_COL_IS_MIN_D_SH,
    Any,
    Path,
    V8SearchConfig,
    V8SearchTelemetry,
    _f32_to_bf16_u16,
    apply_root_agari_and_twin_gate_np,
    build_arg_parser,
    build_v8_summary_dict,
    infonce_systematic_resample_np,
    make_sb_actor_wrapper,
    math,
    np,
    patch,
    safebayes_temper_weights_np,
    same_tile_discard_twin_mask_np,
    sample_hard_worlds,
    select_hard_turn_shortlists_np,
    sys,
    types,
)


def test_wave18_stratify_defensive_two_pass_dedup_and_backfill() -> None:
    """Verify 2-pass pure-fold dedup keeps pushes in Pass 1 and backfills pure-betaori in Pass 2."""
    bf1 = _f32_to_bf16_u16(1.0)
    tok = np.zeros((1, 39, 128), dtype=np.uint16)
    tok[0, TOK_OPP_SEAT_SLICE.start, TOK_SEAT_COL_RIICHI] = bf1
    # Faces 27, 28, 29, 30 are genbutsu pure-folds (col 22 = 0); faces 4, 5 are pushes (col 22 = 1).
    for f in (27, 28, 29, 30):
        tok[0, f, 28] = bf1
    for f in (4, 5):
        tok[0, f, TOK_TILE_COL_IS_MIN_D_SH] = bf1

    desc = np.full((1, 32, 16), -1, dtype=np.int8)
    for s, f in enumerate((27, 28, 29, 30, 4, 5)):
        desc[0, s, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, f]
    probs = np.array([0.35, 0.25, 0.20, 0.10, 0.06, 0.04], dtype=np.float64)
    lg = np.full((1, 32), -9.0, dtype=np.float32)
    lg[0, :6] = np.log(probs).astype(np.float32)
    lc = np.array([6], dtype=np.int32)
    eff, _, ct, cnt = apply_root_agari_and_twin_gate_np(lg, desc, lc, tok)

    # Disabled: 4 pure folds crowd out pushes [0, 1, 2, 3].
    _, hc_off, _, _ = select_hard_turn_shortlists_np(
        eff, desc, lc, tok, ct, cnt, margin_thr=2.0, shortlist_m=4, min_prior=0.01
    )
    assert hc_off[0].tolist() == [0, 1, 2, 3]

    # Enabled: Pass 1 keeps Fold0 + Push4 + Push5; Pass 2 backfills Fold1 -> [0, 4, 5, 1], no logaddexp!
    _, hc_on, hl_on, _ = select_hard_turn_shortlists_np(
        eff,
        desc,
        lc,
        tok,
        ct,
        cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        stratify_defensive=True,
    )
    assert hc_on[0].tolist() == [0, 4, 5, 1]
    np.testing.assert_allclose(hl_on[0], np.log(probs[[0, 4, 5, 1]]), atol=1.0e-5)

    # Pure-betaori turn (all >= min_prior are pure folds): Pass 2 backfills all 4 without logaddexp!
    p_beta = np.array([0.40, 0.30, 0.20, 0.095, 0.003, 0.002], dtype=np.float64)
    lg_b = np.full((1, 32), -9.0, dtype=np.float32)
    lg_b[0, :6] = np.log(p_beta).astype(np.float32)
    eff_b, _, ct_b, cnt_b = apply_root_agari_and_twin_gate_np(lg_b, desc, lc, tok)
    _, hc_b, hl_b, _ = select_hard_turn_shortlists_np(
        eff_b,
        desc,
        lc,
        tok,
        ct_b,
        cnt_b,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        stratify_defensive=True,
    )
    assert hc_b[0].tolist() == [0, 1, 2, 3]
    np.testing.assert_allclose(hl_b[0], np.log(p_beta[:4]), atol=1.0e-5)

    # Zero-mocked tok (col 22 all 0 -> has_sh_info=False) guards tests cleanly (no-op).
    tok_nosh = tok.copy()
    tok_nosh[0, :, TOK_TILE_COL_IS_MIN_D_SH] = 0
    _, hc_nosh, _, _ = select_hard_turn_shortlists_np(
        eff,
        desc,
        lc,
        tok_nosh,
        ct,
        cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        stratify_defensive=True,
    )
    assert hc_nosh[0].tolist() == [0, 1, 2, 3]


def test_wave18_collapse_red5_dominated_and_oorasu_guard() -> None:
    """Verify opt-in red-5 -> black-5 logaddexp dominance, Oorasu col 97 guard, and False default."""
    bf1 = _f32_to_bf16_u16(1.0)
    b_sz = 3
    desc = np.full((b_sz, 32, 16), -1, dtype=np.int8)
    lg = np.full((b_sz, 32), -9.0, dtype=np.float32)
    lc = np.array([5, 5, 2], dtype=np.int32)
    tok = np.zeros((b_sz, 39, 128), dtype=np.uint16)

    for row in (0, 1):
        desc[row, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_DISCARD,
            4,
            1,
        ]
        desc[row, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_TSUMOGIRI,
            4,
            0,
        ]
        desc[row, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_DISCARD,
            10,
            0,
        ]
        desc[row, 3, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_RIICHI_DISCARD,
            13,
            1,
        ]
        desc[row, 4, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_RIICHI_DISCARD,
            13,
            0,
        ]
        lg[row, :5] = [2.0, 1.8, 1.9, 0.5, 0.4]
    # Row 1: Oorasu sub-30k West-entry guard active (tok[1, 38, 97] == 1.0) -> MUST skip!
    tok[1, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU_SUB30K] = bf1
    # Row 2: cross-group isolation (dama red-5m vs Riichi black-5m) -> MUST NOT collapse!
    desc[2, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 4, 1]
    desc[2, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_RIICHI_DISCARD,
        4,
        0,
    ]
    lg[2, :2] = [2.0, 1.8]

    # Default False leaves all rows untouched & same_tile_discard_twin_mask_np stays untouched.
    assert not bool(np.any(same_tile_discard_twin_mask_np(desc, lc, lg)))
    eff_off, ch_off, _, cnt_off = apply_root_agari_and_twin_gate_np(lg, desc, lc, tok)
    assert ch_off.tolist() == [0, 0, 0] and cnt_off.tolist() == [5, 5, 2]
    assert math.isclose(float(eff_off[0, 0]), 2.0, abs_tol=1.0e-6)

    # Opt-in True collapses Group 1 & Group 2 independently on Row 0, skips Row 1 & Row 2!
    eff_on, ch_on, _, cnt_on = apply_root_agari_and_twin_gate_np(
        lg, desc, lc, tok, collapse_red5_dominated=True
    )
    assert ch_on.tolist() == [1, 0, 0]
    assert cnt_on.tolist() == [3, 5, 2]
    assert float(eff_on[0, 0]) <= -1.0e20 and float(eff_on[0, 3]) <= -1.0e20
    assert math.isclose(float(eff_on[0, 1]), float(np.logaddexp(2.0, 1.8)), abs_tol=1.0e-5)
    assert math.isclose(float(eff_on[0, 4]), float(np.logaddexp(0.5, 0.4)), abs_tol=1.0e-5)
    assert math.isclose(float(eff_on[1, 0]), 2.0, abs_tol=1.0e-6)
    assert math.isclose(float(eff_on[2, 0]), 2.0, abs_tol=1.0e-6)

    # Verify summary dict emits the new Wave-18 config flags.
    cfg_w18 = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        stratify_defensive=True,
        collapse_red5_dominated=True,
    )
    summ = build_v8_summary_dict(
        {"arena_pl_raw": 0.0},
        V8SearchTelemetry().to_dict(),
        cfg_w18,
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=False,
        b2_bias=0.0,
    )
    assert summ["search_stratify_defensive"] is True
    assert summ["search_collapse_red5_dominated"] is True


def test_wave20_safebayes_ess_floor_and_policy_only_sb_jit() -> None:
    """Verify Wave-20 P0-1 SafeBayes ESS-floor fixes and P1-2 policy-only sb_actor_fn dispatch."""
    k_prop, k_target = 192, 64
    wv = np.ones((3, k_prop), dtype=np.uint8)
    hrm = np.ones((3,), dtype=np.uint8)

    # 1) P0-1a: Never disable SafeBayes when it preserves or INCREASES ESS (even if ess_lo < floor).
    base_inc = np.full((3, k_prop), -20.0, dtype=np.float64)
    base_inc[:, 0] = 6.0  # Single dominant world => ess_lo ~ 1.02/192 << eff_floor
    base_inc[:, 1:6] = 0.0
    lls_inc = np.full((3, k_prop), -20.0, dtype=np.float64)
    # Penalizes the spike world, broadening across worlds 0..5 -> ess_hi ~ 6/192 (< 16/192).
    lls_inc[:, 0] = -17.0
    lls_inc[:, 1:6] = 0.0
    _, _, _, ess_inc_0 = safebayes_temper_weights_np(
        base_inc[:1], lls_inc[:1], wv[:1], hrm[:1], eta=0.0, ess_floor=0.25, target_k_worlds=0
    )
    for tk in (0, k_target):
        _, w_inc, eta_inc, ess_inc = safebayes_temper_weights_np(
            base_inc[:1], lls_inc[:1], wv[:1], hrm[:1], eta=0.35, ess_floor=0.25, target_k_worlds=tk
        )
        assert math.isclose(float(eta_inc[0]), 0.35, abs_tol=1.0e-12)
        assert float(ess_inc[0]) > float(ess_inc_0[0])
        assert float(ess_inc[0]) > 5.0 / float(k_prop)
        assert float(w_inc[0, 1]) > float(w_inc[0, 10])

    # 2) P0-1b: Sharp InfoNCE root (target_k_worlds=64, ess_lo = 12/192 < 16/192) uses relative
    #    floor max(2/192, 0.5 * ess_lo) = 6/192 instead of clamping e_star to 0.0!
    base_sharp = np.full((3, k_prop), -20.0, dtype=np.float64)
    base_sharp[0, :12] = 0.0  # ess_lo = 12/192 < 16/192
    base_sharp[1, :12] = 0.0  # ess_lo = 12/192 < 16/192
    base_sharp[2, 0] = 8.0  # Already collapsed: ess_lo ~ 1.0/192 <= 2/192 hard floor
    lls_sharp = np.full((3, k_prop), math.log(1.0e-4 + 0.005), dtype=np.float64)
    lls_sharp[0, :8] = math.log(1.0e-4 + 0.85)  # ess_hi ~ 8/192 >= 6/192 -> accepts full eta!
    lls_sharp[1, :3] = math.log(1.0e-4 + 0.85)  # ess_hi ~ 3/192 < 6/192 -> bisects to ~6/192!
    lls_sharp[2, :2] = math.log(1.0e-4 + 0.85)  # ess_hi < ess_lo <= 2/192 -> stays clamped at 0.0!
    _, w_sh, eta_sh, ess_sh = safebayes_temper_weights_np(
        base_sharp, lls_sharp, wv, hrm, eta=1.0, ess_floor=0.25, target_k_worlds=k_target
    )
    assert math.isclose(float(eta_sh[0]), 1.0, abs_tol=1.0e-12)
    assert float(ess_sh[0]) * k_prop >= 6.0
    assert float(np.mean(w_sh[0, :8])) > 10.0 * float(np.mean(w_sh[0, 8:12]))

    assert 0.0 < float(eta_sh[1]) < 1.0
    assert 6.0 <= float(ess_sh[1]) * k_prop < 6.5
    assert float(np.mean(w_sh[1, :3])) > 2.0 * float(np.mean(w_sh[1, 3:12]))

    assert float(eta_sh[2]) == 0.0

    # 3) P1-2: sample_hard_worlds dispatches SafeBayes to sb_actor_fn (not root_actor_fn) when set.
    class _SbDispMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

        def encode_safebayes_riichi_batch(self, *_a: Any) -> dict[str, Any]:
            return {
                "n_items": 4,
                "tok_pad128_u16": np.zeros((4, 39, 128), dtype=np.uint16),
                "events_u32": np.zeros((4, 72), dtype=np.uint32),
                "event_lens": np.zeros((4,), dtype=np.int32),
                "desc_bk": np.zeros((4, 32, 16), dtype=np.int8),
                "legal_counts": np.full((4,), 2, dtype=np.int32),
                "item_g": np.zeros((4,), dtype=np.int32),
                "item_k": np.arange(4, dtype=np.int32),
                "target_c_idx": np.zeros((4,), dtype=np.int32),
                "has_riichi_mask": np.array([1], dtype=np.uint8),
                "post_tR_furiten_pen": np.zeros((1, 4), dtype=np.float32),
            }

    calls: list[str] = []

    def _root_fn(tok: np.ndarray, *_a: Any) -> dict[str, Any]:
        calls.append("root")
        return {"action_logits": np.zeros((int(tok.shape[0]), 32), dtype=np.float32)}

    def _sb_fn(tok: np.ndarray, *_a: Any) -> dict[str, Any]:
        calls.append("sb")
        return {"action_logits": np.zeros((int(tok.shape[0]), 32), dtype=np.float32)}

    cfg_sb = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=4, safebayes_eta=0.35)
    sample_hard_worlds(
        cfg=cfg_sb,
        mext=_SbDispMext(),
        sp=None,
        telemetry=V8SearchTelemetry(),
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[b"S0"],
        tok_h=np.zeros((1, 39, 128), dtype=np.uint16),
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=1,
        snaps_bytes=np.zeros((1, 4, 16), dtype=np.uint8),
        snap_mask=np.array([1], dtype=np.uint8),
        root_actor_fn=_root_fn,
        sb_actor_fn=_sb_fn,
        hero_buckets=(4,),
    )
    assert calls == ["sb"]

    # Default sb_actor_fn=None falls back cleanly to root_actor_fn.
    calls.clear()
    sample_hard_worlds(
        cfg=cfg_sb,
        mext=_SbDispMext(),
        sp=None,
        telemetry=V8SearchTelemetry(),
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[b"S0"],
        tok_h=np.zeros((1, 39, 128), dtype=np.uint16),
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=1,
        snaps_bytes=np.zeros((1, 4, 16), dtype=np.uint8),
        snap_mask=np.array([1], dtype=np.uint8),
        root_actor_fn=_root_fn,
        hero_buckets=(4,),
    )
    assert calls == ["root"]

    # make_sb_actor_wrapper uses models.sb_actor_jit (not root_jit).
    jit_hits: list[str] = []
    fake_mod = types.SimpleNamespace(
        hero_meta={},
        b2_is_nwm=False,
        hero_fwd_p="hp",
        sharding=None,
        root_jit=lambda *_a: jit_hits.append("root") or {"action_logits": np.zeros((2, 32))},
        sb_actor_jit=lambda *_a: jit_hits.append("sb") or {"action_logits": np.zeros((2, 32))},
    )
    fake_jax = types.SimpleNamespace(device_put=lambda x, _sh: x)
    with patch.dict(sys.modules, {"jax": fake_jax}):
        sb_wrap = make_sb_actor_wrapper(fake_mod)  # type: ignore[arg-type]
        out_sb = sb_wrap(
            np.zeros((2, 39, 128), dtype=np.uint16),
            np.zeros((2, 72), dtype=np.uint32),
            np.zeros((2,), dtype=np.int32),
            np.zeros((2, 32, 16), dtype=np.int8),
            np.ones((2,), dtype=np.int32),
            None,
            None,
        )
    assert jit_hits == ["sb"] and "action_logits" in out_sb


def test_wave22_safebayes_nonfinite_lls_masked_to_neginf_and_excluded_from_resample() -> None:
    """Verify non-finite lls/pre_tR_pen worlds on active SafeBayes roots map to -inf and 0 weight."""
    base = np.array(
        [
            [0.0, 0.5, 5.0, 5.0],
            [0.2, 5.0, 5.0, 5.0],
            [0.0, 1.0, 2.0, 3.0],
            [0.5, -0.5, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    lls = np.array(
        [
            [-0.2, -0.4, np.nan, np.inf],
            [-0.1, np.nan, np.inf, -np.inf],
            [np.nan, np.nan, np.inf, -np.inf],
            [np.nan, np.inf, -np.inf, 0.0],
        ],
        dtype=np.float64,
    )
    wv = np.ones((4, 4), dtype=np.uint8)
    hrm = np.array([1, 1, 1, 0], dtype=np.uint8)

    lw_out, w_out, eta_eff, ess_r = safebayes_temper_weights_np(
        base, lls, wv, hrm, eta=0.5, ess_floor=0.25
    )

    # Active root 0 (n_v=2): corrupted worlds 2 & 3 get -inf log_w and 0.0 posterior weight.
    assert bool(np.all(np.isfinite(lw_out[0, :2])))
    assert bool(np.all(np.isneginf(lw_out[0, 2:])))
    assert math.isclose(float(np.sum(w_out[0, :2])), 1.0, abs_tol=1.0e-12)
    assert float(w_out[0, 2]) == 0.0 and float(w_out[0, 3]) == 0.0

    # Active root 1 (n_v=1): single valid world 0 keeps finite log_w and weight 1.0; others -inf/0.
    assert math.isfinite(float(lw_out[1, 0]))
    assert bool(np.all(np.isneginf(lw_out[1, 1:])))
    assert float(w_out[1, 0]) == 1.0 and float(np.sum(w_out[1, 1:])) == 0.0

    # Active root 2 (n_v=0): all -inf log_w, zero weights, zero ess_ratio, zero NaNs.
    assert bool(np.all(np.isneginf(lw_out[2])))
    assert bool(np.all(w_out[2] == 0.0))
    assert float(eta_eff[2]) == 0.0 and float(ess_r[2]) == 0.0
    assert not bool(np.any(np.isnan(lw_out))) and not bool(np.any(np.isnan(w_out)))

    # Non-active root 3 (hrm=0): base_log_w untouched even when lls has NaN/Inf.
    np.testing.assert_allclose(lw_out[3], base[3], atol=1.0e-12)
    assert math.isclose(float(np.sum(w_out[3])), 1.0, abs_tol=1.0e-12)

    # Downstream infonce_systematic_resample_np never re-includes corrupted worlds.
    world_ids = np.broadcast_to(np.arange(4, dtype=np.uint8)[None, :, None], (4, 4, 1)).copy()
    w_res, wv_res, ess_res = infonce_systematic_resample_np(
        world_ids, wv, lw_out, k_out=16, temp=1.0, seed=42
    )
    assert set(w_res[0, :, 0].tolist()).issubset({0, 1}) and bool(np.all(wv_res[0] == 1))
    assert set(w_res[1, :, 0].tolist()) == {0} and bool(np.all(wv_res[1] == 1))
    assert bool(np.all(wv_res[2] == 0)) and float(ess_res[2]) == 0.0
    assert not bool(np.any(np.isnan(ess_res)))

    # Non-finite pre_tR_pen on an active root is also masked to -inf and 0.0 weight.
    pre_pen = np.array([[0.0, -0.5, np.nan, 0.0]], dtype=np.float64)
    lw_p, w_p, _, _ = safebayes_temper_weights_np(
        np.array([[0.0, 0.0, 5.0, 0.0]], dtype=np.float64),
        np.array([[-0.2, -0.3, -0.1, -0.4]], dtype=np.float64),
        np.ones((1, 4), dtype=np.uint8),
        np.array([1], dtype=np.uint8),
        eta=0.5,
        ess_floor=0.25,
        pre_tR_pen=pre_pen,
    )
    assert bool(np.isneginf(lw_p[0, 2])) and float(w_p[0, 2]) == 0.0
    assert math.isclose(float(np.sum(w_p[0])), 1.0, abs_tol=1.0e-12)


def test_wave24_rank1_defaults_and_small_games_cohort_cap() -> None:
    """Verify Rank 1 defaults: cohort_batch=1024 for >=2048g, auto-cap for small games, threads=18."""
    import importlib.util

    runner_p = Path(_REPO_ROOT) / "v8" / "infra" / "run_v8_tpu_phase1_phase2.py"
    spec = importlib.util.spec_from_file_location("_v8_runner_w24", runner_p)
    assert spec is not None and spec.loader is not None
    runner_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner_mod)
    assert runner_mod._default_cohort_batch(8192) == 1024
    assert runner_mod._default_cohort_batch(2048) == 1024
    assert runner_mod._default_cohort_batch(1024) == 512
    assert runner_mod._default_cohort_batch(512) == 512

    parser = build_arg_parser()
    cfg_2k = V8SearchConfig(
        **vars(parser.parse_args(["--cand-ckpt", "a.st", "--opp-ckpt", "b.st"]))
    )
    assert cfg_2k.games == 2048 and cfg_2k.cohort_batch == 1024 and cfg_2k.num_threads == 18

    cfg_64 = V8SearchConfig(
        **vars(parser.parse_args(["--cand-ckpt", "a.st", "--opp-ckpt", "b.st", "--games", "64"]))
    )
    assert cfg_64.cohort_batch == 32 and cfg_64.num_threads == 18

    cfg_512 = V8SearchConfig(
        **vars(parser.parse_args(["--cand-ckpt", "a.st", "--opp-ckpt", "b.st", "--games", "512"]))
    )
    assert cfg_512.cohort_batch == 256

    cfg_override = V8SearchConfig(
        **vars(
            parser.parse_args(
                [
                    "--cand-ckpt",
                    "a.st",
                    "--opp-ckpt",
                    "b.st",
                    "--games",
                    "64",
                    "--cohort-batch",
                    "64",
                    "--num-threads",
                    "12",
                ]
            )
        )
    )
    assert cfg_override.cohort_batch == 64 and cfg_override.num_threads == 12
