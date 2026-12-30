from __future__ import annotations

from ._common import (
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    DESC_COL_PRIMARY_RED,
    KIND_DISCARD,
    KIND_RIICHI_DISCARD,
    TOK_MATCH_COL_IS_OORASU,
    TOK_MATCH_ROW,
    TOK_OPP_SEAT_SLICE,
    TOK_SEAT_COL_RIICHI,
    Any,
    Path,
    V8SearchConfig,
    V8SearchEngine,
    V8SearchTelemetry,
    _f32_to_bf16_u16,
    apply_prior_kl_floor_np,
    apply_root_agari_and_twin_gate_np,
    build_v8_summary_dict,
    inject_safe_shortlist_cand_np,
    math,
    np,
    sample_hard_worlds,
    select_hard_turn_shortlists_np,
    select_v8_search_action,
    select_v8_seq_halving,
)


def test_wave6b_inject_safe_shortlist() -> None:
    """Verify guaranteed genbutsu injection (bypassing min_prior & mass_target) and no-op cases."""
    bf1 = _f32_to_bf16_u16(1.0)
    bf05 = _f32_to_bf16_u16(0.5)

    # Case 1: Opp 0 in Riichi. Top-4 moves (slots 0..3, faces 1..4) are non-genbutsu pushes.
    # Slot 4 (face 27) and Slot 5 (face 28) are BOTH genbutsu to Opp 0 (tile col 28 = 1.0),
    # with p_4 ~ 0.001 < min_prior=0.01 and p_5 ~ 0.0002 < p_4.
    # -> Must inject slot 4 (highest-prior legal genbutsu), replacing slot 3 (shortlist_m - 1),
    #    keeping slot 0 intact!
    tok = np.zeros((1, 39, 128), dtype=np.uint16)
    tok[0, TOK_OPP_SEAT_SLICE.start, TOK_SEAT_COL_RIICHI] = bf1
    tok[0, 27, 28] = bf1  # face 27 genbutsu vs opp 0 (col 28)
    tok[0, 28, 96] = bf1  # face 28 passed-this-cycle genbutsu vs opp 0 (col 96)

    desc = np.full((1, 32, 16), -1, dtype=np.int8)
    faces = (1, 2, 3, 4, 27, 28)
    for s, f in enumerate(faces):
        desc[0, s, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_DISCARD,
            f,
            0,
        ]
    lc = np.array([6], dtype=np.int32)
    # p = [0.40, 0.25, 0.20, 0.1488, 0.001, 0.0002]
    probs = np.array([0.40, 0.25, 0.20, 0.1488, 0.001, 0.0002], dtype=np.float64)
    logits = np.full((1, 32), -9.0, dtype=np.float32)
    logits[0, :6] = np.log(probs).astype(np.float32)

    eff_lg, _, has_ct, eff_cnt = apply_root_agari_and_twin_gate_np(logits, desc, lc, tok)

    # Disabled -> top-4 pushes only [0, 1, 2, 3].
    hs_off, hc_off, _, inj_off = select_hard_turn_shortlists_np(
        eff_lg, desc, lc, tok, has_ct, eff_cnt, margin_thr=2.0, shortlist_m=4, min_prior=0.01
    )
    assert hs_off == [0] and hc_off[0].tolist() == [0, 1, 2, 3] and inj_off == 0

    # Enabled -> injects slot 4 replacing slot 3 -> [0, 1, 2, 4]!
    hs_on, hc_on, hl_on, inj_on = select_hard_turn_shortlists_np(
        eff_lg,
        desc,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        inject_safe_shortlist=True,
    )
    assert hs_on == [0] and hc_on[0].tolist() == [0, 1, 2, 4] and inj_on == 1
    assert math.isclose(float(hl_on[0][3]), math.log(0.001), abs_tol=1.0e-4)

    # Case 2: No-op when a genbutsu discard (slot 2, face 3) is ALREADY in the shortlist!
    tok_cov = tok.copy()
    tok_cov[0, 3, 28] = bf1
    _, hc_cov, _, inj_cov = select_hard_turn_shortlists_np(
        eff_lg,
        desc,
        lc,
        tok_cov,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        inject_safe_shortlist=True,
    )
    assert hc_cov[0].tolist() == [0, 1, 2, 3] and inj_cov == 0

    # Case 3: No-op when NO opp threat exists (even on South-4 without opp Riichi/2-meld).
    tok_calm = np.zeros((1, 39, 128), dtype=np.uint16)
    tok_calm[0, 27, 28] = bf1
    tok_calm[0, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU] = bf1
    _, hc_calm, _, inj_calm = select_hard_turn_shortlists_np(
        eff_lg,
        desc,
        lc,
        tok_calm,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        inject_safe_shortlist=True,
    )
    assert hc_calm[0].tolist() == [0, 1, 2, 3] and inj_calm == 0

    # Case 4: Bypass mass_target=0.98 early-exit on opp threat + append when len < shortlist_m!
    # Top-2 cover 0.982 > 0.98, slot 2 has p=0.017 >= min_prior=0.01 (would be dropped by 0.98),
    # slot 3 is genbutsu with p=0.001 < min_prior -> must keep [0, 1, 2, 3]!
    p4 = np.array([0.80, 0.182, 0.017, 0.001], dtype=np.float64)
    lg4 = np.full((1, 32), -9.0, dtype=np.float32)
    lg4[0, :4] = np.log(p4).astype(np.float32)
    desc4 = np.full((1, 32, 16), -1, dtype=np.int8)
    for s, f in enumerate((1, 2, 3, 27)):
        desc4[0, s, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_DISCARD,
            f,
            0,
        ]
    lc4 = np.array([4], dtype=np.int32)
    eff4, _, ct4, cnt4 = apply_root_agari_and_twin_gate_np(lg4, desc4, lc4, tok)
    _, hc4_off, _, _ = select_hard_turn_shortlists_np(
        eff4, desc4, lc4, tok, ct4, cnt4, margin_thr=2.0, shortlist_m=4, min_prior=0.01
    )
    assert hc4_off[0].tolist() == [0, 1]  # mass_target=0.98 stopped at 2!
    _, hc4_on, _, inj4 = select_hard_turn_shortlists_np(
        eff4,
        desc4,
        lc4,
        tok,
        ct4,
        cnt4,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        inject_safe_shortlist=True,
    )
    assert hc4_on[0].tolist() == [0, 1, 2, 3] and inj4 == 1

    # Case 5: Sharp prior where only slot 0 has p >= min_prior (len=1) + threat_margin_thr=99.0:
    # injecting genbutsu slot 1 appends -> len=2, unlocking search without touching slot 0!
    p2 = np.array([0.995, 0.005], dtype=np.float64)
    lg2 = np.full((1, 32), -9.0, dtype=np.float32)
    lg2[0, :2] = np.log(p2).astype(np.float32)
    desc2 = np.full((1, 32, 16), -1, dtype=np.int8)
    desc2[0, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 1, 0]
    desc2[0, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_DISCARD,
        27,
        0,
    ]
    lc2 = np.array([2], dtype=np.int32)
    eff2, _, ct2, cnt2 = apply_root_agari_and_twin_gate_np(lg2, desc2, lc2, tok)
    hs2, hc2, _, inj2 = select_hard_turn_shortlists_np(
        eff2,
        desc2,
        lc2,
        tok,
        ct2,
        cnt2,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        threat_margin_thr=99.0,
        inject_safe_shortlist=True,
    )
    assert hs2 == [0] and hc2[0].tolist() == [0, 1] and inj2 == 1

    # Case 6: Multi-threat priority (Opp 0 has 2 melds, Opp 1 in Riichi).
    # Face 27 safe vs Opp 0 only (higher prior); face 28 safe vs Opp 1 only (lower prior);
    # face 29 safe vs BOTH (lowest prior) -> universal genbutsu (face 29) wins first;
    # without face 29, Riichi opp 1 (face 28) takes priority over 2-meld opp 0 (face 27)!
    genb_multi = np.zeros((3, 34), dtype=np.uint8)
    genb_multi[0, 27] = 1
    genb_multi[1, 28] = 1
    genb_multi[0, 29] = 1
    genb_multi[1, 29] = 1
    desc_m = np.full((32, 16), -1, dtype=np.int8)
    for s, f in enumerate((1, 2, 27, 28, 29)):
        desc_m[s, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_DISCARD,
            f,
            0,
        ]
    lg_m = np.full((32,), -9.0, dtype=np.float32)
    lg_m[:5] = np.array([2.0, 1.5, -4.0, -5.0, -6.0], dtype=np.float32)
    sl_init = np.array([0, 1], dtype=np.int32)
    lp_init = np.array([-0.5, -1.0], dtype=np.float64)
    sl_u, _, inj_u = inject_safe_shortlist_cand_np(
        sl_init,
        lp_init,
        lg_m,
        desc_m,
        5,
        4,
        genb_multi,
        opp_riichi_3=np.array([False, True, False]),
        opp_meld2_3=np.array([True, False, False]),
    )
    assert inj_u and sl_u.tolist() == [0, 1, 4]  # universal genbutsu face 29!

    # Remove face 29 -> Riichi opp 1 (slot 3, face 28) beats 2-meld opp 0 (slot 2, face 27)!
    sl_r, _, inj_r = inject_safe_shortlist_cand_np(
        sl_init,
        lp_init,
        lg_m,
        desc_m,
        4,
        4,
        genb_multi,
        opp_riichi_3=np.array([False, True, False]),
        opp_meld2_3=np.array([True, False, False]),
        opp_dealer_3=np.array([True, False, False]),
        opp_meld_cnt_3=np.array([bf05, 0.0, 0.0], dtype=np.float32),
    )
    assert inj_r and sl_r.tolist() == [0, 1, 3]

    # Case 7: KIND_RIICHI_DISCARD of genbutsu tile does NOT block injecting dama KIND_DISCARD!
    desc_rd = np.full((32, 16), -1, dtype=np.int8)
    desc_rd[0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_RIICHI_DISCARD, 28]
    desc_rd[1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 28]
    lg_rd = np.full((32,), -9.0, dtype=np.float32)
    lg_rd[:2] = [3.0, -4.0]
    sl_rd, _, inj_rd = inject_safe_shortlist_cand_np(
        np.array([0], dtype=np.int32),
        np.array([0.0], dtype=np.float64),
        lg_rd,
        desc_rd,
        2,
        4,
        genb_multi,
        opp_riichi_3=np.array([False, True, False]),
        opp_meld2_3=np.array([False, False, False]),
    )
    assert inj_rd and sl_rd.tolist() == [0, 1]


def test_wave6b_ataraxos_prior_kl_floor() -> None:
    """Verify prior_kl_floor=-3.0 bounds rare safe-fold KL without disturbing top-2 moves."""
    tau = 0.025
    # Direct helper check: p = [0.85, 0.149, 0.001].
    # Top-2 relative log-prior is ln(0.149/0.85) = -1.7413 > -3.0 (untouched!).
    # Safe fold p=0.001 has ln(0.001/0.85) = -6.7452 -> floored at -3.0!
    probs = np.array([0.85, 0.149, 0.001], dtype=np.float64)
    log_pi = np.log(probs)
    lp_fl = apply_prior_kl_floor_np(log_pi, -3.0)
    assert math.isclose(float(lp_fl[0]), 0.0, abs_tol=1.0e-12)
    assert math.isclose(float(lp_fl[1]), float(log_pi[1] - log_pi[0]), abs_tol=1.0e-12)
    assert math.isclose(float(lp_fl[2]), -3.0, abs_tol=1.0e-12)
    np.testing.assert_array_equal(apply_prior_kl_floor_np(log_pi, 0.0), log_pi)

    # 2-cand test matching exact KL penalty numbers: p = [0.999, 0.001], Q_CRN advantage = +0.10.
    # Unfloored penalty = 0.025 * ln(999) = 0.17267 > 0.10 -> blueprint push wins!
    # Floored (-3.0) penalty = 0.025 * 3.0 = 0.075 < 0.10 -> safe fold wins!
    lp2 = np.log(np.array([0.999, 0.001], dtype=np.float64))
    q2 = np.array([[0.0, 0.0, 0.0, 0.0], [0.10, 0.10, 0.10, 0.10]], dtype=np.float64)
    w2 = np.ones((4,), dtype=np.float64)
    dec_off = select_v8_search_action(lp2, q2, w2, tau=tau, prior_kl_floor=0.0)
    dec_on = select_v8_search_action(lp2, q2, w2, tau=tau, prior_kl_floor=-3.0)
    assert dec_off.best_m == 0
    assert dec_on.best_m == 1
    assert math.isclose(float(dec_on.scores[1] - dec_on.scores[0]), 0.10 - 0.075, abs_tol=1.0e-12)

    # Top-2 moves within 3.0 nats keep IDENTICAL relative score gap with prior_kl_floor=-3.0!
    q3 = np.array(
        [
            [0.00, 0.00, 0.00, 0.00],
            [0.04, 0.04, 0.04, 0.04],  # delta_Q=0.04 < tau*1.7413=0.0435 -> slot 0 still beats 1
            [0.10, 0.10, 0.10, 0.10],  # delta_Q=0.10 > tau*3.0=0.075 -> wins ONLY when floored!
        ],
        dtype=np.float64,
    )
    d3_off = select_v8_search_action(log_pi, q3, w2, tau=tau, prior_kl_floor=0.0)
    d3_on = select_v8_search_action(log_pi, q3, w2, tau=tau, prior_kl_floor=-3.0)
    assert d3_off.best_m == 0
    assert d3_on.best_m == 2
    assert math.isclose(
        float(d3_on.scores[1] - d3_on.scores[0]),
        float(d3_off.scores[1] - d3_off.scores[0]),
        abs_tol=1.0e-12,
    )

    # SeqHalving coherence when prior slot 0 is eliminated in Stage 1: floor stays anchored to
    # root log_pi[0] across Stage 2 (not re-anchored to surv[0]!).
    lp4 = np.log(np.array([0.80, 0.19, 0.009, 0.001], dtype=np.float64))
    # Cand 0 crushed (-0.50); Cand 1 = 0.00 (rel -1.4375); Cand 3 = +0.05 (rel floored -3.0).
    # Root-anchored gap between cand 3 and cand 1 = 0.05 + 0.025 * (-3.0 - (-1.4375)) = +0.0109 > 0!
    # Re-anchoring to surv[0]=1 would wrongly penalize cand 3 by -0.075 -> -0.025 < 0!
    k_sh = 32
    q4 = np.zeros((4, k_sh), dtype=np.float64)
    q4[0, :] = -0.50
    q4[1, :] = 0.00
    q4[2, :] = -0.40
    q4[3, :] = 0.05
    dec_sh = select_v8_seq_halving(
        lp4,
        lambda c, ws, we: q4[c, ws:we],
        np.ones((k_sh,), dtype=np.float64),
        tau=tau,
        seq_halving=True,
        prior_kl_floor=-3.0,
    )
    assert dec_sh.best_m == 3

    # End-to-end V8SearchEngine combining ALL 3 Wave-6B flags (threat_margin_thr=4.5,
    # inject_safe_shortlist=True, prior_kl_floor=-3.0) on an opp-Riichi turn!
    bf1 = _f32_to_bf16_u16(1.0)
    tok = np.zeros((1, 39, 128), dtype=np.uint16)
    tok[0, TOK_OPP_SEAT_SLICE.start, TOK_SEAT_COL_RIICHI] = bf1
    tok[0, 27, 28] = bf1  # face 27 genbutsu vs opp 0
    desc = np.full((1, 32, 16), -1, dtype=np.int8)
    for s, f in enumerate((1, 2, 3, 4, 27)):
        desc[0, s, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_DISCARD,
            f,
            0,
        ]
    lc = np.array([5], dtype=np.int32)
    # Margin = log(0.95) - log(0.03) = 3.455 (between 2.0 and 4.5); safe slot 4 has p = 0.001!
    p5 = np.array([0.95, 0.03, 0.015, 0.004, 0.001], dtype=np.float64)
    lg5 = np.full((1, 32), -9.0, dtype=np.float32)
    lg5[0, :5] = np.log(p5).astype(np.float32)

    class _W6BExtPool:
        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            del cohort
            n = int(slots.size)
            return [b"W6B0" for _ in range(n)], np.tile(
                np.arange(32, dtype=np.int32)[None, :], (n, 1)
            )

    class _W6BMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, args, kw
            g = len(sb_list)
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _W6BSearchPool:
        def __init__(self) -> None:
            self.num_slots = 4
            self.slots: list[dict[str, Any]] = [{}, {}, {}, {}]

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            del sb_w, pair_root_local, kw
            k_w = int(w_arr.shape[1])
            n_lanes = int(pair_cand_act_id.size) * k_w
            act_ids = np.repeat(pair_cand_act_id, k_w)
            # Safe fold (action 4) beats push (action 0) by +0.10 Q_CRN across all worlds!
            leaf_u = np.where(act_ids == 4, 0.10, 0.0).astype(np.float32)
            self.slots[sid] = {
                "active": np.zeros((n_lanes,), dtype=np.uint8),
                "latched": np.ones((n_lanes,), dtype=np.uint8),
                "leaf_util": leaf_u,
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    prep = {
        "n_hero": 1,
        "hero_tok_pad128_u16": tok,
        "hero_events_u32": np.zeros((1, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((1,), dtype=np.int32),
        "hero_desc_bk": desc,
        "hero_legal_counts": lc,
    }

    def _run_e2e(*, kl_floor: float) -> tuple[np.ndarray, dict[str, Any], V8SearchConfig]:
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=16,
            shortlist_m=4,
            tau=tau,
            margin_thr=2.0,
            threat_margin_thr=4.5,
            inject_safe_shortlist=True,
            prior_kl_floor=kl_floor,
        )
        cfg.validate()
        eng = V8SearchEngine(
            cfg=cfg,
            mext=_W6BMext(),
            eval_pool=_W6BExtPool(),
            sp=_W6BSearchPool(),
            root_actor_fn=lambda *a: {"action_logits": lg5},
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({},),
            pub_splits={},
            rollout_buckets=(128,),
            wave_cap=128,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=-math.log(4.0),
            is_cpu=True,
        )
        return eng.select_cohort_actions(0, prep), eng.telemetry.to_dict(), cfg

    out_veto, td_veto, _ = _run_e2e(kl_floor=0.0)
    out_win, td_win, cfg_win = _run_e2e(kl_floor=-3.0)
    assert out_veto.tolist() == [0] and td_veto["safe_shortlist_injections"] == 1
    assert out_win.tolist() == [4] and td_win["safe_shortlist_injections"] == 1
    assert td_win["search_overrides"] == 1

    summ = build_v8_summary_dict(
        {"arena_pl_raw": 0.1},
        td_win,
        cfg_win,
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=False,
        b2_bias=-math.log(4.0),
    )
    assert math.isclose(summ["search_threat_margin_thr"], 4.5)
    assert summ["search_inject_safe_shortlist"] is True
    assert math.isclose(summ["search_prior_kl_floor"], -3.0)
    assert summ["search_constructive_tenpai"] is False

    # Verify constructive_tenpai kwarg forwarding: omitted when False, forwarded when True.
    seen_sw_kw: list[dict[str, Any]] = []

    class _MockMextCT:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, **kw: Any
        ) -> dict[str, Any]:
            del sp, args
            seen_sw_kw.append(dict(kw))
            g, k_i = len(sb_list), int(kw["K"])
            return {
                "worlds_4x37": np.zeros((g, k_i, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, k_i), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, k_i), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    for flag in (False, True):
        cfg_ct = V8SearchConfig(
            cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=8, constructive_tenpai=flag
        )
        cfg_ct.validate()
        sample_hard_worlds(
            cfg=cfg_ct,
            mext=_MockMextCT(),
            sp=None,
            telemetry=V8SearchTelemetry(),
            b2_logit_bias=-math.log(4.0),
            infonce_score_fn=None,
            infonce_params=None,
            infonce_use_physics=False,
            sharding=None,
            sb_list=[b"CT0"],
            tok_h=np.zeros((1, 39, 128), dtype=np.uint16),
            b1_h=None,
            b2_h=None,
            enc_h=None,
            seed_u64=7,
        )
    assert "constructive_tenpai" not in seen_sw_kw[0]
    assert seen_sw_kw[1].get("constructive_tenpai") is True
    summ_ct = build_v8_summary_dict(
        {"arena_pl_raw": 0.1},
        td_win,
        V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", constructive_tenpai=True),
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=False,
        b2_bias=-math.log(4.0),
    )
    assert summ_ct["search_constructive_tenpai"] is True
