from __future__ import annotations

from ._common import (
    _REPO_ROOT,
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    KIND_DISCARD,
    KIND_RIICHI_DISCARD,
    TOK_OPP_SEAT_SLICE,
    TOK_SEAT_COL_MELD_COUNT,
    TOK_SEAT_COL_MELD_COUNT_V71,
    TOK_SEAT_COL_RIICHI,
    TOK_TILE_COL_SEEN4,
    Any,
    Path,
    V8SearchConfig,
    V8SearchEngine,
    V8SearchTelemetry,
    _f32_to_bf16_u16,
    apply_root_agari_and_twin_gate_np,
    b1_sinkhorn_probs_from_logits,
    compute_world_threat_keys_np,
    ensure_tpu_import_path,
    extract_genbutsu_np,
    extract_zero_risk_np,
    inject_safe_shortlist_cand_np,
    math,
    np,
    patch,
    sample_hard_worlds,
    select_hard_turn_shortlists_np,
    sys,
)


def test_wave16_lean_conformance_sinkhorn_mis_safebayes_threat_and_bonferroni() -> None:
    """Verify Wave-16 P1/P2 Lean conformance fixes across Sinkhorn, MIS, SafeBayes, AsympCS, SQMC."""
    import jax.numpy as jnp

    ensure_tpu_import_path()
    scripts_dir = str(Path(_REPO_ROOT) / "hydra3_tpu" / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import eval_search_tpu as es_mod  # type: ignore[import-not-found]
    from hydra3_tpu.trainer import _compute_b1_mis_ll_batch_np

    # 1) P1: b1_sinkhorn_probs_from_logits handles uint16 BF16 bitcast identically to bfloat16,
    # and eval_search_tpu aliases the single gauge-invariant source of truth (no softmax fallback).
    assert es_mod._b1_sinkhorn_probs is b1_sinkhorn_probs_from_logits
    rng = np.random.default_rng(1601)
    tok_f32 = np.zeros((2, 39, 128), dtype=np.float32)
    tok_f32[0, :34, 5] = 0.5  # 2 unseen per face
    tok_f32[0, 0, 5] = 0.0  # fully seen face 0 -> exact uniform 0.25 (NOT softmax!)
    tok_f32[0, 35:38, 32] = 0.0
    tok_bf16 = jnp.asarray(tok_f32, dtype=jnp.bfloat16)
    tok_u16 = jnp.asarray(
        (tok_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16), dtype=jnp.uint16
    )
    b1_lg = jnp.asarray(rng.normal(0.0, 2.0, size=(2, 4, 37)).astype(np.float32))
    p_bf = np.asarray(b1_sinkhorn_probs_from_logits(b1_lg, tok_bf16), dtype=np.float32)
    p_u16 = np.asarray(b1_sinkhorn_probs_from_logits(b1_lg, tok_u16), dtype=np.float32)
    np.testing.assert_allclose(p_u16, p_bf, atol=1.0e-6)
    np.testing.assert_allclose(p_u16[0, :, 0], 0.25, atol=1.0e-6)
    np.testing.assert_allclose(p_u16[1], 0.25, atol=1.0e-6)

    # 2) P1: Python MIS fallbacks omit `/ rc` and match 1e-6 floor (invariant to zone_sz scaling).
    w_mis = np.zeros((1, 4, 4, 37), dtype=np.uint8)
    w_mis[0, 0, 0, 0] = 2
    w_mis[0, 1, 1, 1] = 2
    w_mis[0, 2, 2, 2] = 2
    w_mis[0, 3, 3, 3] = 2
    wv_mis = np.ones((1, 4), dtype=np.uint8)
    b1_mis = np.full((1, 4, 37), 0.25, dtype=np.float32)
    b1_mis[0, 0, 0] = 1.0e-5
    b1_mis[0, 1, 1] = 5.0e-7  # clamped to 1e-6 (NOT 1e-5!)
    b1_mis[0, 3, 3] = 0.8
    z1 = np.array([[13, 13, 13, 45]], dtype=np.int32)
    z2 = np.array([[1, 1, 1, 1]], dtype=np.int32)
    ll_tr_1 = _compute_b1_mis_ll_batch_np(w_mis, wv_mis, b1_mis, z1, def_cnt=1, def_temp=1.35)
    ll_tr_2 = _compute_b1_mis_ll_batch_np(w_mis, wv_mis, b1_mis, z2, def_cnt=1, def_temp=1.35)
    np.testing.assert_allclose(ll_tr_1, ll_tr_2, atol=1.0e-7)
    ll_es_1 = es_mod._compute_b1_residual_bayes_ll(
        w_mis[0],
        wv_mis[0],
        b1_mis[0],
        z1[0],
        def_count=1,
        def_temp=1.35,
        riichi_mask=0,
        genbutsu_3x34=None,
    )
    ll_es_2 = es_mod._compute_b1_residual_bayes_ll(
        w_mis[0],
        wv_mis[0],
        b1_mis[0],
        z2[0],
        def_count=1,
        def_temp=1.35,
        riichi_mask=0,
        genbutsu_3x34=None,
    )
    np.testing.assert_allclose(ll_es_1, ll_es_2, atol=1.0e-7)
    np.testing.assert_allclose(ll_es_1, ll_tr_1[0], atol=1.0e-6)
    # World 0 (b1=1e-5) vs world 1 (b1=5e-7 -> floor 1e-6) MUST differ (proving 1e-6 floor, not 1e-5).
    assert abs(float(ll_tr_1[0, 0]) - float(ll_tr_1[0, 1])) > 1.0e-3

    # 3) P1: SafeBayes pre_tR_pen clamped <= 0 when ll > post_pen (river overflow / positive MIS).
    class _OverflowMext:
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
            post = np.zeros((1, 4), dtype=np.float32)
            post[0, 0] = -2.5  # River-overflow post-t_R furiten missed by ll=0.0!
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
                "post_tR_furiten_pen": post,
            }

    def _eq_act(tok: np.ndarray, *_a: Any) -> dict[str, Any]:
        lg = np.full((int(tok.shape[0]), 32), -9.0, dtype=np.float32)
        lg[:, :2] = [0.0, 0.0]
        return {"action_logits": lg}

    cfg_ovf = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=4,
        safebayes_eta=0.35,
        safebayes_eps=1.0e-4,
        safebayes_ess_floor=0.10,
    )
    _, _, wt_ovf = sample_hard_worlds(
        cfg=cfg_ovf,
        mext=_OverflowMext(),
        sp=None,
        telemetry=V8SearchTelemetry(),
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[b"O0"],
        tok_h=np.zeros((1, 39, 128), dtype=np.uint16),
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=16,
        snaps_bytes=np.zeros((1, 4, 16), dtype=np.uint8),
        snap_mask=np.array([1], dtype=np.uint8),
        root_actor_fn=_eq_act,
        hero_buckets=(4,),
    )
    # Without clamping pre_tR_pen <= 0, world 0 would get -2.5 + 0.65*(+2.5) = -0.875;
    # with clamping, world 0 preserves the full -2.5 post-t_R furiten penalty!
    assert math.isclose(float(wt_ovf[0, 0] / wt_ovf[0, 1]), math.exp(-2.5), rel_tol=1.0e-6)

    # 4) P1: V8SearchEngine passes m_init=int(h_cands[g].size) into asympcs_prune_survivors.
    seen_minit: list[int | None] = []

    def _spy_asympcs(
        lp_s: np.ndarray,
        q_s: np.ndarray,
        wc_s: np.ndarray,
        tau_s: float,
        alpha_s: float,
        *,
        m_init: int | None = None,
    ) -> np.ndarray:
        del lp_s, q_s, wc_s, tau_s, alpha_s
        seen_minit.append(m_init)
        return np.array([0, 1], dtype=np.int32)  # Shrink 5 -> 2 after stage 0, keep 2 in stage 1.

    cfg_ak = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=8,
        adaptive_k=True,
        adaptive_k_min=2,
        shortlist_m=5,
        margin_thr=5.0,
        min_prior=0.0,
    )

    class _DummyEp:
        def get_hero_state_bytes_and_actions(
            self, _cohort_idx: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [b"A0"] * n, np.arange(32, dtype=np.int32)[None, :].repeat(n, axis=0)

    def _root_fn_5(tok: np.ndarray, *_a: Any) -> dict[str, Any]:
        lg = np.full((int(tok.shape[0]), 32), -20.0, dtype=np.float32)
        lg[:, :5] = 0.0
        return {"action_logits": lg}

    eng_ak = V8SearchEngine(
        cfg=cfg_ak,
        mext=None,
        eval_pool=_DummyEp(),
        sp=None,
        root_actor_fn=_root_fn_5,
        portfolio_infer_params=(),
        portfolio_rollout_jits=(),
        pub_splits={},
        rollout_buckets=(4,),
        wave_cap=16,
        u4_payoff=np.array([1.0, 0.0, 0.0, -1.0], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
        hero_buckets=(4,),
    )
    eng_ak._sample_hard_worlds = lambda *_a, **_kw: (  # type: ignore[method-assign]
        np.zeros((1, 8, 4, 37), dtype=np.uint8),
        np.ones((1, 8), dtype=np.uint8),
        np.ones((1, 8), dtype=np.float64),
    )

    def _fill_q(
        _sb: Any,
        _w: Any,
        _wv: Any,
        s_cpos: list[np.ndarray],
        _s_cact: Any,
        w_s: int,
        w_e: int,
        _ws: int,
        q_acc: list[np.ndarray],
    ) -> None:
        for gi, cp in enumerate(s_cpos):
            for c in cp.tolist():
                q_acc[gi][int(c), w_s:w_e] = 0.0

    eng_ak._run_stage_rollouts = _fill_q  # type: ignore[method-assign]
    desc_ak = np.zeros((1, 32, 16), dtype=np.int8)
    for c_i in range(5):
        desc_ak[0, c_i, DESC_COL_KIND] = KIND_DISCARD
        desc_ak[0, c_i, DESC_COL_PRIMARY_FACE] = c_i
    prep_ak = {
        "n_hero": 1,
        "hero_tok_pad128_u16": np.zeros((1, 39, 128), dtype=np.uint16),
        "hero_events_u32": np.zeros((1, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((1,), dtype=np.int32),
        "hero_desc_bk": desc_ak,
        "hero_legal_counts": np.array([5], dtype=np.int32),
    }
    with patch("hydra3_v8.search_v8_tpu.asympcs_prune_survivors", side_effect=_spy_asympcs):
        eng_ak.select_cohort_actions(0, prep_ak)
    # Stages for (k_min=2, k_max=8) are (0,2), (2,4), (4,8) -> 2 pruning calls, BOTH with m_init=5!
    assert seen_minit == [5, 5]

    # 5) P2: compute_world_threat_keys_np wait x dora_red supermodular interaction (+1.5 * c_hits * dora_red).
    tok_t = np.zeros((1, 39, 128), dtype=np.uint16)
    tok_t[0, TOK_OPP_SEAT_SLICE.start, TOK_SEAT_COL_RIICHI] = _f32_to_bf16_u16(1.0)  # seat_w = 3.0
    w_t = np.zeros((1, 4, 4, 37), dtype=np.uint8)
    phys_t = np.zeros((1, 4, 3, 4), dtype=np.uint32)
    # 4 worlds: (c_hits=0,dora=0), (c_hits=0,dora=4), (c_hits=1,dora=0), (c_hits=1,dora=4)
    phys_t[0, 1, 0, 2] = np.uint32(4 << 24)
    phys_t[0, 2, 0, 1] = np.uint32(1 << 4)
    phys_t[0, 3, 0, 1] = np.uint32(1 << 4)
    phys_t[0, 3, 0, 2] = np.uint32(4 << 24)
    cm_t = np.zeros((1, 34), dtype=np.float32)
    cm_t[0, 4] = 1.0
    tk_t = compute_world_threat_keys_np(w_t, tok_t, phys=phys_t, cand_tile_mask=cm_t)[0]
    cross_diff = (float(tk_t[3]) - float(tk_t[2])) - (float(tk_t[1]) - float(tk_t[0]))
    assert math.isclose(cross_diff, 3.0 * 1.5 * 4.0, abs_tol=1.0e-4)


def test_wave18_extract_zero_risk_and_kokushi_guard() -> None:
    """Verify 4th-honor + dead-kabe 1m/2m zero-risk mask and exact Kokushi orphan guard."""
    bf1 = _f32_to_bf16_u16(1.0)
    bf025 = _f32_to_bf16_u16(0.25)

    tok = np.zeros((5, 39, 128), dtype=np.uint16)
    # Row 0: all 3 opps closed; 1 seen-4 orphan (East=27) + dead-kabe 2m (1 & 2 seen-4) + live 4m.
    tok[0, 27, TOK_TILE_COL_SEEN4] = bf1
    tok[0, 1, TOK_TILE_COL_SEEN4] = bf1
    tok[0, 2, TOK_TILE_COL_SEEN4] = bf1
    tok[0, 3, TOK_TILE_COL_SEEN4] = bf1
    # Row 1: dead-kabe 1m (0 & 1 seen-4, only 1 orphan); Opp 0 open (col 32), Opp 1 meld (col 93), Opp 2 closed.
    tok[1, 0, TOK_TILE_COL_SEEN4] = bf1
    tok[1, 1, TOK_TILE_COL_SEEN4] = bf1
    tok[1, TOK_OPP_SEAT_SLICE.start + 0, TOK_SEAT_COL_MELD_COUNT_V71] = bf025
    tok[1, TOK_OPP_SEAT_SLICE.start + 1, TOK_SEAT_COL_MELD_COUNT] = bf025
    # Row 2: 4th honor East only; Opp 0 open (col 32), Opp 1 Ankan/meld (col 93), Opp 2 closed (genb on South=28).
    tok[2, 27, TOK_TILE_COL_SEEN4] = bf1
    tok[2, TOK_OPP_SEAT_SLICE.start + 0, TOK_SEAT_COL_MELD_COUNT_V71] = bf025
    tok[2, TOK_OPP_SEAT_SLICE.start + 1, TOK_SEAT_COL_MELD_COUNT] = bf025
    tok[2, 28, 40] = bf1  # genbutsu vs opp 2
    # Row 3: all 3 opps closed, 2 seen-4 orphans (1m=0 dead-kabe via 3m=2, plus East=27) -> Kokushi dead!
    tok[3, 0, TOK_TILE_COL_SEEN4] = bf1
    tok[3, 2, TOK_TILE_COL_SEEN4] = bf1
    tok[3, 27, TOK_TILE_COL_SEEN4] = bf1
    # Row 4: zero-initialized seen4 with genb only -> matches extract_genbutsu_np identically.
    tok[4, 29, 28] = bf1

    zr = extract_zero_risk_np(tok)
    assert zr.shape == (5, 3, 34) and zr.dtype == np.uint8
    # Row 0: closed opps block 4th East (Kokushi alive), allow non-orphan dead-kabe 2m, reject 4m & 1m.
    assert zr[0, :, 27].tolist() == [0, 0, 0]
    assert zr[0, :, 1].tolist() == [1, 1, 1]
    assert zr[0, :, 3].tolist() == [0, 0, 0]
    assert zr[0, :, 0].tolist() == [0, 0, 0]
    # Row 1: dead-kabe 1m unblocked for Opp 0 (v71 col 32) & Opp 1 (v72 col 93), blocked for closed Opp 2.
    assert zr[1, :, 0].tolist() == [1, 1, 0]
    # Row 2: 4th East unblocked for Opp 0 & Opp 1, blocked for closed Opp 2; genbutsu preserved on South.
    assert zr[2, :, 27].tolist() == [1, 1, 0]
    assert zr[2, :, 28].tolist() == [0, 0, 1]
    # Row 3: 2nd seen-4 orphan kills Kokushi for all closed opps -> both dead-kabe 1m & 4th East safe!
    assert zr[3, :, 0].tolist() == [1, 1, 1]
    assert zr[3, :, 27].tolist() == [1, 1, 1]
    # Row 4: matches raw genbutsu identically.
    np.testing.assert_array_equal(zr[4], extract_genbutsu_np(tok[4:5])[0])


def test_wave18_b2_danger_fallback_and_zero_risk_injection() -> None:
    """Verify Tier-1 non-genb 0%-risk injection and Tier-3 argmin b2_danger fallback."""
    bf1 = _f32_to_bf16_u16(1.0)
    # 1) Tier-3 argmin b2_danger when 0 zero-risk dama discards exist; skips KIND_RIICHI_DISCARD!
    desc = np.full((32, 16), -1, dtype=np.int8)
    desc[0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    desc[1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 5]
    desc[2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_RIICHI_DISCARD, 27]
    desc[3, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 28]
    lg = np.full((32,), -9.0, dtype=np.float32)
    lg[:4] = [2.0, 1.8, -2.0, -4.0]
    zr0 = np.zeros((3, 34), dtype=np.uint8)
    b2d = np.full((3, 34), 0.30, dtype=np.float32)
    b2d[0, 4], b2d[1, 4] = 0.15, 0.10  # p_any = 0.235
    b2d[0, 5], b2d[1, 5] = 0.20, 0.05  # p_any = 0.240
    b2d[0, 27], b2d[1, 27] = 0.005, 0.005  # lowest, but KIND_RIICHI_DISCARD -> MUST skip!
    b2d[0, 28], b2d[1, 28] = 0.03, 0.02  # p_any = 0.0494 -> MUST inject!
    opp_r = np.array([True, False, False])
    opp_m = np.array([False, True, False])

    sl_out, lp_out, did = inject_safe_shortlist_cand_np(
        np.array([0, 1], dtype=np.int32),
        np.array([-0.6, -0.8], dtype=np.float64),
        lg,
        desc,
        4,
        4,
        zr0,
        opp_r,
        opp_m,
        zero_risk_3x34=zr0,
        b2_danger_3x34=b2d,
    )
    assert did is True and sl_out.tolist() == [0, 1, 3]
    assert lp_out.size == 3

    # No-op when shortlist already contains the lowest-danger dama discard (or diff <= 1e-4).
    sl_noop, _, did_noop = inject_safe_shortlist_cand_np(
        np.array([0, 3], dtype=np.int32),
        np.array([-0.6, -6.0], dtype=np.float64),
        lg,
        desc,
        4,
        4,
        zr0,
        opp_r,
        opp_m,
        zero_risk_3x34=zr0,
        b2_danger_3x34=b2d,
    )
    assert did_noop is False and sl_noop.tolist() == [0, 3]

    # 2) Non-genbutsu dead-kabe 2m is injected via select_hard_turn_shortlists_np when genb == 0.
    tok = np.zeros((1, 39, 128), dtype=np.uint16)
    tok[0, TOK_OPP_SEAT_SLICE.start, TOK_SEAT_COL_RIICHI] = bf1
    tok[0, 1, TOK_TILE_COL_SEEN4] = bf1  # dead-kabe 2m (faces 1 & 2 seen-4)
    tok[0, 2, TOK_TILE_COL_SEEN4] = bf1
    desc1 = np.full((1, 32, 16), -1, dtype=np.int8)
    for s, f in enumerate((4, 5, 6, 7, 1)):
        desc1[0, s, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, f]
    lg1 = np.full((1, 32), -9.0, dtype=np.float32)
    lg1[0, :5] = np.log([0.40, 0.25, 0.20, 0.149, 0.001]).astype(np.float32)
    lc1 = np.array([5], dtype=np.int32)
    eff1, _, ct1, cnt1 = apply_root_agari_and_twin_gate_np(lg1, desc1, lc1, tok)
    _, hc1, _, inj1 = select_hard_turn_shortlists_np(
        eff1,
        desc1,
        lc1,
        tok,
        ct1,
        cnt1,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        inject_safe_shortlist=True,
    )
    assert inj1 == 1 and hc1[0].tolist() == [0, 1, 2, 4]

    # 3) End-to-end V8SearchEngine wires b2_danger_probs into Tier-3 fallback (only when enabled).
    seen_cands: list[list[int]] = []

    class _SpyEp:
        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [b"T3"] * n, np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))

    class _SpySp:
        def __init__(self) -> None:
            self.num_slots = 2
            self.slots: list[dict[str, Any]] = [{}, {}]

        def load_stage2_wave_ragged(
            self, sid: int, _sb: Any, w_arr: np.ndarray, _rl: Any, ca: np.ndarray, **_kw: Any
        ) -> int:
            seen_cands.append(ca.tolist())
            n_l = int(ca.size) * int(w_arr.shape[1])
            self.slots[sid] = {
                "active": np.zeros((n_l,), dtype=np.uint8),
                "latched": np.ones((n_l,), dtype=np.uint8),
                "leaf_util": np.zeros((n_l,), dtype=np.float32),
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    class _SpyMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb)
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    tok_e2e = np.zeros((1, 39, 128), dtype=np.uint16)
    tok_e2e[0, TOK_OPP_SEAT_SLICE.start, TOK_SEAT_COL_RIICHI] = bf1
    tok_e2e[0, TOK_OPP_SEAT_SLICE.start + 1, TOK_SEAT_COL_MELD_COUNT] = _f32_to_bf16_u16(0.5)
    eng = V8SearchEngine(
        cfg=V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=4,
            shortlist_m=4,
            margin_thr=2.0,
            min_prior=0.05,
            inject_safe_shortlist=True,
        ),
        mext=_SpyMext(),
        eval_pool=_SpyEp(),
        sp=_SpySp(),
        root_actor_fn=lambda *_a: {
            "action_logits": lg[None, :],
            "b2_danger_probs": b2d[None, :, :],
        },
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({},),
        pub_splits={},
        rollout_buckets=(128,),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    eng.select_cohort_actions(
        0,
        {
            "n_hero": 1,
            "hero_tok_pad128_u16": tok_e2e,
            "hero_events_u32": np.zeros((1, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((1,), dtype=np.int32),
            "hero_desc_bk": desc[None, :, :],
            "hero_legal_counts": np.array([4], dtype=np.int32),
        },
    )
    assert seen_cands == [[0, 1, 3]]
    assert eng.telemetry.safe_shortlist_injections == 1
