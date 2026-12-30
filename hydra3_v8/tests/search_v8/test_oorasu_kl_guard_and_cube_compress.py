from __future__ import annotations

from ._common import (
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    KIND_CHI,
    KIND_DISCARD,
    KIND_RIICHI_DISCARD,
    KIND_TSUMOGIRI,
    TOK_HERO_SEAT_ROW,
    TOK_MATCH_COL_IS_OORASU,
    TOK_MATCH_COL_IS_OVERTIME,
    TOK_MATCH_COL_IS_SOUTH4_PLUS,
    TOK_MATCH_COL_OORASU_SUB30K,
    TOK_MATCH_ROW,
    TOK_OPP_SEAT_SLICE,
    TOK_SEAT_COL_RANK_4TH,
    TOK_SEAT_COL_RIICHI,
    Any,
    Path,
    V8SearchConfig,
    V8SearchEngine,
    V8SearchTelemetry,
    apply_prior_kl_floor_np,
    build_v8_summary_dict,
    detect_oorasu_4th_must_push_np,
    extract_shortlist_tile_faces_np,
    math,
    np,
    sample_hard_worlds,
)


def test_wave31a_oorasu_4th_must_push_kl_guard() -> None:
    """Verify detect_oorasu_4th_must_push_np and opt-in --oorasu-4th-kl-guard end-to-end."""
    bf1 = np.uint16(0x3F80)

    # 1) Exhaustive 8-state truth table for (is_s4w, hero_4th, is_sub30k) + overtime/south4_plus.
    tok8 = np.zeros((10, 39, 128), dtype=np.uint16)
    expected = []
    idx = 0
    for is_s4w in (False, True):
        for is_4th in (False, True):
            for is_sub30k in (False, True):
                if is_s4w:
                    tok8[idx, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU] = bf1
                if is_4th:
                    tok8[idx, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RANK_4TH] = bf1
                if is_sub30k:
                    tok8[idx, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU_SUB30K] = bf1
                expected.append(is_s4w and is_4th and (not is_sub30k))
                idx += 1
    # Row 8: overtime + hero_4th + ~sub30k -> True; Row 9: south4_plus + hero_4th + ~sub30k -> True.
    tok8[8, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OVERTIME] = bf1
    tok8[8, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RANK_4TH] = bf1
    expected.append(True)
    tok8[9, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
    tok8[9, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RANK_4TH] = bf1
    expected.append(True)

    got_mask = detect_oorasu_4th_must_push_np(tok8)
    assert got_mask.dtype == bool and got_mask.tolist() == expected
    assert detect_oorasu_4th_must_push_np(np.zeros((0, 39, 128), dtype=np.uint16)).shape == (0,)
    assert detect_oorasu_4th_must_push_np(np.zeros((2, 39, 64), dtype=np.uint16)).tolist() == [
        False,
        False,
    ]

    # 2) apply_prior_kl_floor_np with skip_floor=True vs False.
    raw_lp = np.array([-0.10, -8.10], dtype=np.float64)
    np.testing.assert_allclose(
        apply_prior_kl_floor_np(raw_lp, -3.0, skip_floor=False), [0.0, -3.0], atol=1.0e-12
    )
    np.testing.assert_allclose(
        apply_prior_kl_floor_np(raw_lp, -3.0, skip_floor=True), [0.0, -8.0], atol=1.0e-12
    )

    # 3) End-to-end V8SearchEngine check on 4 roots:
    #    - Root 0: Oorasu 4th must-push (is_oorasu=1, hero_4th=1, sub30k=0)
    #    - Root 1: E1-S3 (is_oorasu=0, hero_4th=1, sub30k=0)
    #    - Root 2: Oorasu 1st-3rd (is_oorasu=1, hero_4th=0, sub30k=0)
    #    - Root 3: Oorasu 4th sub30k West-entry (is_oorasu=1, hero_4th=1, sub30k=1)
    #    All 4 have an opponent Riichi + injected safe fold (cand 2) at delta_log_pi = -8.0 nats!
    #    With tau=0.025:
    #      - Unclamped anti-fold barrier: 0.025 * (-8.0) = -0.200 (-24 PL120)
    #      - Clamped prior_kl_floor=-3.0: 0.025 * (-3.0) = -0.075 (-9 PL120)
    #    Set Q(fold) - Q(push) = +0.120 (+14.4 PL120):
    #      - Clamped -> +0.120 - 0.075 = +0.045 > 0 -> overrides to fold (slot 2)!
    #      - Unclamped -> +0.120 - 0.200 = -0.080 < 0 -> preserves push (slot 0)!
    tok4 = np.zeros((4, 39, 128), dtype=np.uint16)
    # Opponent 0 in Riichi on all 4 roots + face 27 genbutsu against opp 0.
    tok4[:, TOK_OPP_SEAT_SLICE.start + 0, TOK_SEAT_COL_RIICHI] = bf1
    tok4[:, 27, 28] = bf1  # genbutsu col 28 for opp 0
    # Root 0: Oorasu 4th must-push
    tok4[0, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU] = bf1
    tok4[0, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RANK_4TH] = bf1
    # Root 1: E1-S3 4th
    tok4[1, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RANK_4TH] = bf1
    # Root 2: Oorasu 1st-3rd (rank_4th = 0)
    tok4[2, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU] = bf1
    # Root 3: Oorasu 4th sub30k West-entry
    tok4[3, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU] = bf1
    tok4[3, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RANK_4TH] = bf1
    tok4[3, TOK_MATCH_ROW, TOK_MATCH_COL_OORASU_SUB30K] = bf1

    desc4 = np.full((4, 32, 16), -1, dtype=np.int8)
    for r in range(4):
        desc4[r, 0, DESC_COL_KIND] = KIND_DISCARD
        desc4[r, 0, DESC_COL_PRIMARY_FACE] = 4  # push tile (non-genbutsu)
        desc4[r, 1, DESC_COL_KIND] = KIND_DISCARD
        desc4[r, 1, DESC_COL_PRIMARY_FACE] = 5  # second push tile (non-genbutsu)
        desc4[r, 2, DESC_COL_KIND] = KIND_DISCARD
        desc4[r, 2, DESC_COL_PRIMARY_FACE] = 27  # safe genbutsu fold tile
    lc4 = np.full((4,), 3, dtype=np.int32)
    lg4 = np.full((4, 32), -30.0, dtype=np.float32)
    lg4[:, 0] = 0.0
    lg4[:, 1] = -0.5  # margin = 0.5 < margin_thr=2.0 -> hard turn
    lg4[:, 2] = -8.0  # rare fold injected via inject_safe_shortlist=True

    prep4 = {
        "n_hero": 4,
        "hero_tok_pad128_u16": tok4,
        "hero_events_u32": np.zeros((4, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((4,), dtype=np.int32),
        "hero_desc_bk": desc4,
        "hero_legal_counts": lc4,
    }

    class _GuardExtPool:
        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            del cohort
            n = int(slots.size)
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))
            return [b"G" * 16 for _ in range(n)], aids

    class _GuardMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *a: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, a, kw
            g = len(sb_list)
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _GuardSearchPool:
        def __init__(self) -> None:
            self.num_slots = 2
            self.slots: list[dict[str, Any]] = [{}, {}]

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
            act_l = np.repeat(pair_cand_act_id, k_w)
            # Safe fold (act 2) has Q = +0.12 over push (act 0, Q = 0.00); act 1 has Q = -0.10.
            lu = np.where(act_l == 2, 0.12, np.where(act_l == 1, -0.10, 0.0)).astype(np.float32)
            self.slots[sid] = {
                "active": np.zeros((act_l.size,), dtype=np.uint8),
                "latched": np.ones((act_l.size,), dtype=np.uint8),
                "leaf_util": lu,
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    def _run_guard(guard_on: bool, *, merged: bool = False) -> tuple[list[int], dict[str, Any]]:
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=8,
            shortlist_m=3,
            tau=0.025,
            margin_thr=2.0,
            inject_safe_shortlist=True,
            prior_kl_floor=-3.0,
            oorasu_4th_kl_guard=guard_on,
        )
        eng = V8SearchEngine(
            cfg=cfg,
            mext=_GuardMext(),
            eval_pool=_GuardExtPool(),
            sp=_GuardSearchPool(),
            root_actor_fn=lambda tok, *a: {
                "action_logits": np.tile(lg4[:1], (int(tok.shape[0]), 1)),
                "b1_probs": np.full((int(tok.shape[0]), 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((int(tok.shape[0]), 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({32: lambda *_a: np.zeros((32,), dtype=np.int32)},),
            pub_splits={32: (32, 64)},
            rollout_buckets=(32,),
            wave_cap=64,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=-math.log(4.0),
            is_cpu=True,
            hero_buckets=(8, 16),
        )
        if merged:
            res = eng.select_merged_cohort_actions([(0, prep4), (1, prep4)])
            assert res[0].tolist() == res[1].tolist()
            out = res[0].tolist()
        else:
            out = eng.select_cohort_actions(0, prep4).tolist()
        summ = build_v8_summary_dict(
            {},
            eng.telemetry.to_dict(),
            cfg,
            vgrp_path=Path("vgrp.bin"),
            portfolio_paths=("a.st",),
            infonce_use_physics=False,
            b2_bias=0.0,
        )
        return out, summ

    off_acts, off_summ = _run_guard(False)
    on_acts, on_summ = _run_guard(True)
    on_mrg_acts, _ = _run_guard(True, merged=True)
    # Without guard: all 4 clamp fold barrier to -3.0 (-0.075) < +0.12 -> fold (slot 2)!
    assert off_acts == [2, 2, 2, 2], f"Expected all folds without guard, got {off_acts}"
    # With guard: ONLY Root 0 (Oorasu 4th must-push) preserves raw -8.0 (-0.20) -> pushes (slot 0)!
    # Roots 1 (E1-S3), 2 (Oorasu 1st-3rd), and 3 (Oorasu 4th sub30k) still clamp to -3.0 -> fold (2)!
    assert on_acts == [0, 2, 2, 2], f"Expected [0, 2, 2, 2] with guard, got {on_acts}"
    assert on_mrg_acts == [0, 2, 2, 2]
    assert off_summ["search_oorasu_4th_kl_guard"] is False
    assert on_summ["search_oorasu_4th_kl_guard"] is True


def test_wave32b_cube_compress_sample_hard_worlds_moments_and_noop() -> None:
    """Verify cube_compress=True moment preservation (<1e-11), weighting, padding, and noop."""
    from hydra3_v8.balanced_compress import build_mahjong_compression_features_np

    # 1) extract_shortlist_tile_faces_np deduplication, non-discard filtering, and -1 padding.
    desc_f = np.full((2, 32, 16), -1, dtype=np.int8)
    desc_f[0, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    desc_f[0, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_RIICHI_DISCARD, 4]  # dup face
    desc_f[0, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_CHI, 5]  # non-discard
    desc_f[0, 3, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_TSUMOGIRI, 17]
    desc_f[1, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 31]
    sl_ex = extract_shortlist_tile_faces_np(
        desc_f,
        [np.array([0, 1, 2, 3], dtype=np.int32), np.array([0], dtype=np.int32)],
    )
    assert sl_ex.dtype == np.int32 and sl_ex.shape == (2, 2)
    assert sl_ex.tolist() == [[4, 17], [31, -1]]

    # 2) Build synthetic 192-world pool across G=5 roots:
    #    - Roots 0..2: full 192 valid worlds with varied physics & shortlist Ron bits
    #    - Root 3: sparse support (only 12 valid worlds < 32 -> zero-weight padding slots)
    #    - Root 4: 0 valid worlds (all invalid fallback edge case)
    rng = np.random.default_rng(32026)
    g_cnt, k_prop, k_w = 5, 192, 64
    worlds_192 = rng.integers(0, 4, size=(g_cnt, k_prop, 4, 37), dtype=np.uint8)
    wv_192 = np.ones((g_cnt, k_prop), dtype=np.uint8)
    wv_192[3, 12:] = 0
    wv_192[4, :] = 0
    ll_192 = rng.normal(0.0, 0.8, size=(g_cnt, k_prop)).astype(np.float32)
    ic_scores = rng.normal(0.0, 1.1, size=(g_cnt, k_prop)).astype(np.float32)

    sl_faces = np.array(
        [[4, 13, 22, 31], [0, 8, 9, 17], [2, 11, 20, -1], [4, 13, -1, -1], [4, 13, -1, -1]],
        dtype=np.int32,
    )
    tok_h = np.zeros((g_cnt, 39, 128), dtype=np.uint16)
    bf1 = np.uint16(0x3F80)
    tok_h[0, TOK_OPP_SEAT_SLICE.start + 0, 4] = bf1  # opp 0 dealer
    tok_h[:, 5, 16] = bf1  # hero own wait on face 5

    # Build rich synthetic uint32 physics [G, K_prop, 3, 4] matching bit layout.
    phys_192 = np.zeros((g_cnt, k_prop, 3, 4), dtype=np.uint32)
    for g in range(g_cnt):
        for k in range(k_prop):
            if wv_192[g, k] == 0:
                continue
            for o in range(3):
                is_ten = int(rng.random() < 0.45)
                lr_mask = 0
                if is_ten:
                    for f in sl_faces[g].tolist():
                        if 0 <= f < 34 and rng.random() < 0.35:
                            lr_mask |= 1 << f
                    if rng.random() < 0.25:
                        lr_mask |= 1 << 32
                w1 = lr_mask & 0xFFFFFFFF
                lr_hi = (lr_mask >> 32) & 3
                dora = int(rng.integers(0, 6))
                wlive = int(rng.integers(1, 13)) if is_ten else 0
                w2 = (lr_hi << 2) | (is_ten << 4) | (wlive << 16) | (dora << 24)
                phys_192[g, k, o, 0] = w1
                phys_192[g, k, o, 1] = w1
                phys_192[g, k, o, 2] = w2

    class _CubeMext:
        def __init__(self) -> None:
            self.seen_k: list[int] = []
            self.phys_calls = 0

        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            self.seen_k.append(int(K))
            assert len(sb_list) == g_cnt
            return {
                "worlds_4x37": worlds_192[:, :K].copy(),
                "world_valid": wv_192[:, :K].copy(),
                "log_lik_delta": ll_192[:, :K].copy(),
                "raw_riichi_invalid": 0,
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_list: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            self.phys_calls += 1
            assert len(sb_list) == g_cnt
            return phys_192[:, : int(worlds.shape[1])].copy()

    sb_list = [f"CUBE{i}".encode() for i in range(g_cnt)]
    phi_ref = build_mahjong_compression_features_np(
        worlds_192, phys_192, tok_h, sl_faces, max_features=31
    )
    assert phi_ref.shape[2] <= 31 and phi_ref.shape[2] >= 10

    # 2a) InfoNCE + Cube (192 -> 32 + 32): exact moments < 1e-11 on BOTH halves!
    mext_ic2 = _CubeMext()
    tel_ic2 = V8SearchTelemetry()
    cfg_ic = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        k_prop=k_prop,
        infonce_ckpt="ic.st",
        infonce_temp=1.25,
        cube_compress=True,
    )
    cfg_ic.validate()

    def _ic_scorer(_p: Any, _e: Any, w_pad: np.ndarray, *_r: Any) -> np.ndarray:
        b = int(w_pad.shape[0])
        out = np.zeros((b, k_prop), dtype=np.float32)
        out[:g_cnt] = ic_scores
        return out

    w_ic, wv_ic, wt_ic = sample_hard_worlds(
        cfg=cfg_ic,
        mext=mext_ic2,
        sp=None,
        telemetry=tel_ic2,
        b2_logit_bias=0.0,
        infonce_score_fn=_ic_scorer,
        infonce_params="ic_p",
        infonce_use_physics=True,
        sharding=None,
        sb_list=sb_list,
        tok_h=tok_h,
        b1_h=None,
        b2_h=None,
        enc_h=np.zeros((g_cnt, 39, 8), dtype=np.float32),
        seed_u64=123456789,
        shortlist_tile_faces=sl_faces,
    )
    assert mext_ic2.seen_k == [k_prop]
    assert mext_ic2.phys_calls == 1  # Computed once and reused for both InfoNCE & Cube!
    assert w_ic.shape == (g_cnt, k_w, 4, 37) and w_ic.dtype == np.uint8
    assert wv_ic.shape == (g_cnt, k_w) and wv_ic.dtype == np.uint8
    assert wt_ic.shape == (g_cnt, k_w) and wt_ic.dtype == np.float64
    assert bool(np.all(wt_ic >= 0.0)) and bool(np.all(np.isfinite(wt_ic)))
    assert tel_ic2.infonce_roots == g_cnt and 0.0 < tel_ic2.to_dict()["infonce_ess_frac"] <= 1.0

    # Verify exact weights & moments on roots 0..3 and clean zero fallback on root 4.
    assert int(np.sum(wv_ic[4])) == 0 and float(np.sum(wt_ic[4])) == 0.0
    for g in range(4):
        assert math.isclose(float(np.sum(wt_ic[g])), 1.0, abs_tol=1.0e-12)
        assert math.isclose(float(np.sum(wt_ic[g, :32])), 0.5, abs_tol=1.0e-12)
        assert math.isclose(float(np.sum(wt_ic[g, 32:64])), 0.5, abs_tol=1.0e-12)
        np.testing.assert_array_equal(wv_ic[g] > 0, wt_ic[g] > 0.0)
        # Reconstruct exact softmax target on valid worlds.
        vg = wv_192[g] > 0
        sc = ic_scores[g].astype(np.float64) / 1.25
        sc_m = np.where(vg, sc, -1.0e30)
        ex = np.where(vg, np.exp(sc_m - np.max(sc_m)), 0.0)
        p_tgt = ex / np.sum(ex)
        mu_tgt = p_tgt @ phi_ref[g]
        # Map each selected world in Stage 0 and Stage 1 back to its source index in 0..191.
        for sl_half in (slice(0, 32), slice(32, 64)):
            w_half = 2.0 * wt_ic[g, sl_half]
            assert math.isclose(float(np.sum(w_half)), 1.0, abs_tol=1.0e-12)
            # Match each output world to its exact row in worlds_192[g].
            matches = np.all(
                w_ic[g, sl_half][:, None, :, :] == worlds_192[g][None, :, :, :], axis=(2, 3)
            )
            idx_half = np.argmax(matches, axis=1)
            assert bool(np.all(matches[np.arange(32), idx_half]))
            mu_half = w_half @ phi_ref[g, idx_half]
            max_err = float(np.max(np.abs(mu_half - mu_tgt)))
            assert max_err < 1.0e-11, f"Root {g} half {sl_half} moment err {max_err}"
    # Root 3 had only 12 valid worlds -> exactly 12 valid/positive slots per half (20 skipped!).
    assert int(np.sum(wv_ic[3, :32])) == 12 and int(np.sum(wv_ic[3, 32:64])) == 12
    # Independent draws: Stage 0 and Stage 1 are not identical on full-support roots 0..2.
    assert not bool(np.array_equal(w_ic[:3, :32], w_ic[:3, 32:64]))

    # 2b) Non-InfoNCE + Cube still samples k_prop=192 and compresses 192 -> 32 + 32!
    mext_noic = _CubeMext()
    tel_noic = V8SearchTelemetry()
    cfg_noic = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        k_prop=k_prop,
        cube_compress=True,
    )
    w_ni, wv_ni, wt_ni = sample_hard_worlds(
        cfg=cfg_noic,
        mext=mext_noic,
        sp=None,
        telemetry=tel_noic,
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=sb_list,
        tok_h=tok_h,
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=987654321,
        shortlist_tile_faces=sl_faces,
    )
    assert mext_noic.seen_k == [k_prop]
    assert mext_noic.phys_calls == 1
    assert w_ni.shape == (g_cnt, k_w, 4, 37)
    assert int(np.sum(wv_ni[4])) == 0 and float(np.sum(wt_ni[4])) == 0.0
    for g in range(4):
        assert math.isclose(float(np.sum(wt_ni[g, :32])), 0.5, abs_tol=1.0e-12)
        assert math.isclose(float(np.sum(wt_ni[g, 32:64])), 0.5, abs_tol=1.0e-12)
        np.testing.assert_array_equal(wv_ni[g] > 0, wt_ni[g] > 0.0)
        vg = wv_192[g] > 0
        sc_m = np.where(vg, np.clip(ll_192[g].astype(np.float64), -12.0, 12.0), -1.0e30)
        ex = np.where(vg, np.exp(sc_m - np.max(sc_m)), 0.0)
        mu_tgt = (ex / np.sum(ex)) @ phi_ref[g]
        for sl_half in (slice(0, 32), slice(32, 64)):
            matches = np.all(
                w_ni[g, sl_half][:, None, :, :] == worlds_192[g][None, :, :, :], axis=(2, 3)
            )
            idx_half = np.argmax(matches, axis=1)
            mu_half = (2.0 * wt_ni[g, sl_half]) @ phi_ref[g, idx_half]
            assert float(np.max(np.abs(mu_half - mu_tgt))) < 1.0e-11

    # 2c) cube_compress=False is 0-byte unchanged and makes 0 physics calls when not needed!
    mext_off1, mext_off2 = _CubeMext(), _CubeMext()
    cfg_off = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        k_prop=k_prop,
        cube_compress=False,
    )
    w_o1, wv_o1, wt_o1 = sample_hard_worlds(
        cfg=cfg_off,
        mext=mext_off1,
        sp=None,
        telemetry=V8SearchTelemetry(),
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=sb_list,
        tok_h=tok_h,
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=55555,
    )
    w_o2, wv_o2, wt_o2 = sample_hard_worlds(
        cfg=cfg_off,
        mext=mext_off2,
        sp=None,
        telemetry=V8SearchTelemetry(),
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=sb_list,
        tok_h=tok_h,
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=55555,
        shortlist_tile_faces=sl_faces,
    )
    assert mext_off1.seen_k == [k_w] and mext_off1.phys_calls == 0
    assert mext_off2.seen_k == [k_w] and mext_off2.phys_calls == 0
    np.testing.assert_array_equal(w_o1, w_o2)
    np.testing.assert_array_equal(wv_o1, wv_o2)
    np.testing.assert_array_equal(wt_o1, wt_o2)
