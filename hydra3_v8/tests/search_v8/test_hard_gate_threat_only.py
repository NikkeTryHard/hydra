from __future__ import annotations

from ._common import (
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    DESC_COL_PRIMARY_RED,
    KIND_DISCARD,
    KIND_PON,
    KIND_RIICHI_DISCARD,
    TOK_MATCH_COL_IS_SOUTH4_PLUS,
    TOK_MATCH_ROW,
    TOK_OPP_SEAT_SLICE,
    TOK_SEAT_COL_MELD_COUNT,
    TOK_SEAT_COL_RIICHI,
    Any,
    Path,
    V8SearchConfig,
    V8SearchEngine,
    V8SearchTelemetry,
    _assert_raises,
    apply_root_agari_and_twin_gate_np,
    build_arg_parser,
    build_v8_summary_dict,
    math,
    np,
    patch,
    select_hard_turn_shortlists_np,
    types,
)


def test_wave120a_hard_gate_threat_only_and_b2_thr() -> None:
    """Verify Win #2 --hard-gate-threat-only & --hard-gate-b2-danger-thr across all 5 regimes."""
    bf1 = np.uint16(0x3F80)
    bf05 = np.uint16(0x3F00)
    # 7 roots with narrow margin 0.8 < margin_thr=2.0:
    # 0: calm (low b2_danger=0.05) -> skipped when threat_only=True
    # 1: calm + high b2_danger=0.35 -> skipped when thr=0.0, RESCUED when thr=0.25!
    # 2: calm + boundary b2_danger=0.12 (float32 exact boundary test) -> rescued at thr=0.12!
    # 3: opp_rii -> ALWAYS searched
    # 4: opp_m2 -> ALWAYS searched
    # 5: is_s4w -> ALWAYS searched
    # 6: hero_rc (legal Riichi) -> ALWAYS searched
    n_r = 7
    tok = np.zeros((n_r, 39, 128), dtype=np.uint16)
    tok[3, TOK_OPP_SEAT_SLICE.start + 1, TOK_SEAT_COL_RIICHI] = bf1
    tok[4, TOK_OPP_SEAT_SLICE.start + 2, TOK_SEAT_COL_MELD_COUNT] = bf05
    tok[5, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
    desc = np.full((n_r, 32, 16), -1, dtype=np.int8)
    for r in range(n_r):
        for s in range(4):
            desc[r, s, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
                KIND_DISCARD,
                s + 1,
                0,
            ]
    desc[6, 1, DESC_COL_KIND] = KIND_RIICHI_DISCARD
    lc = np.full((n_r,), 4, dtype=np.int32)
    logits = np.full((n_r, 32), -9.0, dtype=np.float32)
    logits[:, :4] = np.array([2.0, 1.2, 0.5, 0.1], dtype=np.float32)
    b2d = np.full((n_r, 3, 34), 0.05, dtype=np.float32)
    b2d[1, 0, 10] = np.float32(0.35)
    b2d[2, 2, 20] = np.float32(0.12)
    b2d[0, 1, 5] = np.float32(np.nan)  # NaN must never spuriously rescue calm root 0!

    eff_lg, _, has_ct, eff_cnt = apply_root_agari_and_twin_gate_np(logits, desc, lc, tok)

    # 1) Default hard_gate_threat_only=False: 100% bit-exact parity with HEAD (all 7 roots).
    s_def, c_def, l_def, inj_def = select_hard_turn_shortlists_np(
        eff_lg, desc, lc, tok, has_ct, eff_cnt, margin_thr=2.0, shortlist_m=4, min_prior=0.01
    )
    s_off, c_off, l_off, inj_off = select_hard_turn_shortlists_np(
        eff_lg,
        desc,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        b2_danger_3x34=b2d,
        hard_gate_threat_only=False,
        hard_gate_b2_danger_thr=0.25,
    )
    assert s_def == s_off == [0, 1, 2, 3, 4, 5, 6]
    assert inj_def == inj_off
    for a, b in zip(c_def, c_off):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(l_def, l_off):
        np.testing.assert_array_equal(a, b)

    # 2) hard_gate_threat_only=True, b2_thr=0.0: skips 100% of calm roots (0, 1, 2); keeps 3..6!
    s_th, _, _, _ = select_hard_turn_shortlists_np(
        eff_lg,
        desc,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        b2_danger_3x34=b2d,
        hard_gate_threat_only=True,
        hard_gate_b2_danger_thr=0.0,
    )
    assert s_th == [3, 4, 5, 6]

    # 3) hard_gate_threat_only=True, b2_thr=0.25: rescues dama root 1 (0.35), skips 0 and 2!
    s_b25, _, _, _ = select_hard_turn_shortlists_np(
        eff_lg,
        desc,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        b2_danger_3x34=b2d,
        hard_gate_threat_only=True,
        hard_gate_b2_danger_thr=0.25,
    )
    assert s_b25 == [1, 3, 4, 5, 6]

    # 4) Exact float32 boundary thr=0.12 rescues root 2 as well; b2_danger=None safely keeps [3..6].
    s_b12, _, _, _ = select_hard_turn_shortlists_np(
        eff_lg,
        desc,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        b2_danger_3x34=b2d,
        hard_gate_threat_only=True,
        hard_gate_b2_danger_thr=0.12,
    )
    assert s_b12 == [1, 2, 3, 4, 5, 6]
    s_none, _, _, _ = select_hard_turn_shortlists_np(
        eff_lg,
        desc,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        b2_danger_3x34=None,
        hard_gate_threat_only=True,
        hard_gate_b2_danger_thr=0.12,
    )
    assert s_none == [3, 4, 5, 6]

    # 4b) hard_gate_exclude_calm_hero_rc=True excludes pure calm hero_rc (root 6), keeps opp_rii,
    #     opp_m2, is_s4w (even when S4W ALSO has hero_rc!), and still honors b2_danger rescue!
    desc_s4_rc = desc.copy()
    desc_s4_rc[5, 1, DESC_COL_KIND] = KIND_PON  # S4W root 5 also has legal call
    s_no_rc, _, _, _ = select_hard_turn_shortlists_np(
        eff_lg,
        desc_s4_rc,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        b2_danger_3x34=b2d,
        hard_gate_threat_only=True,
        hard_gate_b2_danger_thr=0.0,
        hard_gate_exclude_calm_hero_rc=True,
    )
    assert s_no_rc == [3, 4, 5]
    s_no_rc_b2, _, _, _ = select_hard_turn_shortlists_np(
        eff_lg,
        desc_s4_rc,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        b2_danger_3x34=b2d,
        hard_gate_threat_only=True,
        hard_gate_b2_danger_thr=0.25,
        hard_gate_exclude_calm_hero_rc=True,
    )
    assert s_no_rc_b2 == [1, 3, 4, 5]
    # When hard_gate_threat_only=False, hard_gate_exclude_calm_hero_rc=True is a 100% no-op!
    s_no_rc_off, _, _, _ = select_hard_turn_shortlists_np(
        eff_lg,
        desc_s4_rc,
        lc,
        tok,
        has_ct,
        eff_cnt,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        b2_danger_3x34=b2d,
        hard_gate_threat_only=False,
        hard_gate_exclude_calm_hero_rc=True,
    )
    assert s_no_rc_off == [0, 1, 2, 3, 4, 5, 6]

    # 4c) Consistent eff_thr under hard_gate_threat_only=True + threat_margin_thr=4.5 (Wave-121G P2-2):
    #     A calm b2_danger-rescued root (margin 3.0 in [2.0, 4.5)) gets uniform threat_eff=4.5!
    lg_wide = logits.copy()
    lg_wide[:, 0] = 4.2  # margin = 4.2 - 1.2 = 3.0 (> margin_thr=2.0, < threat_margin_thr=4.5)
    eff_w, _, ct_w, cnt_w = apply_root_agari_and_twin_gate_np(lg_wide, desc, lc, tok)
    s_wide_b2, _, _, _ = select_hard_turn_shortlists_np(
        eff_w,
        desc,
        lc,
        tok,
        ct_w,
        cnt_w,
        margin_thr=2.0,
        shortlist_m=4,
        min_prior=0.01,
        threat_margin_thr=4.5,
        b2_danger_3x34=b2d,
        hard_gate_threat_only=True,
        hard_gate_b2_danger_thr=0.25,
        hard_gate_exclude_calm_hero_rc=True,
    )
    assert s_wide_b2 == [1, 3, 4, 5]

    # 5) CLI, validation, and summary dict keys.
    ap = build_arg_parser()
    ns = ap.parse_args(
        [
            "--cand-ckpt",
            "a.st",
            "--opp-ckpt",
            "b.st",
            "--hard-gate-threat-only",
            "--hard-gate-b2-danger-thr",
            "0.22",
            "--hard-gate-exclude-calm-hero-rc",
        ]
    )
    cfg_ok = V8SearchConfig(**vars(ns))
    cfg_ok.validate()
    assert cfg_ok.hard_gate_threat_only is True and math.isclose(
        cfg_ok.hard_gate_b2_danger_thr, 0.22
    )
    assert cfg_ok.hard_gate_exclude_calm_hero_rc is True
    summary = build_v8_summary_dict(
        {"games": 1},
        V8SearchTelemetry().to_dict(),
        cfg_ok,
        vgrp_path=Path("v.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=False,
        b2_bias=0.0,
    )
    assert summary["search_hard_gate_threat_only"] is True
    assert math.isclose(summary["search_hard_gate_b2_danger_thr"], 0.22)
    assert summary["search_hard_gate_exclude_calm_hero_rc"] is True
    for bad_v in (-0.01, float("nan"), float("inf")):
        _assert_raises(
            ValueError,
            "hard-gate-b2-danger-thr",
            V8SearchConfig(
                cand_ckpt="a.st", opp_ckpt="b.st", hard_gate_b2_danger_thr=bad_v
            ).validate,
        )

    # 6) End-to-end V8SearchEngine enables want_b2d for BOTH select_cohort_actions and merged!
    class _SpyExt:
        def __init__(self) -> None:
            self.hard_seen: list[list[int]] = []

        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            self.hard_seen.append([int(x) for x in slots.tolist()])
            n = int(slots.size)
            return [b"S" * 8 for _ in range(n)], np.tile(
                np.arange(32, dtype=np.int32)[None, :], (n, 1)
            )

    class _ZeroPool:
        num_slots = 2

        def load_stage2_wave_ragged(self, _sid: int, *_a: Any, **_kw: Any) -> int:
            return 0

        def get_slot_views(self, _sid: int) -> dict[str, Any]:
            z = np.zeros((1024,), dtype=np.float32)
            return {
                "active": z.astype(np.uint8),
                "latched": np.ones((1024,), dtype=np.uint8),
                "leaf_util": z,
            }

    class _ZeroMext:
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

    prep_g = {
        "n_hero": n_r,
        "hero_tok_pad128_u16": tok,
        "hero_events_u32": np.zeros((n_r, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_r,), dtype=np.int32),
        "hero_desc_bk": desc,
        "hero_legal_counts": lc,
    }
    spy_ext = _SpyExt()
    eng_hg = V8SearchEngine(
        cfg=V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=4,
            shortlist_m=4,
            margin_thr=2.0,
            hard_gate_threat_only=True,
            hard_gate_b2_danger_thr=0.25,
        ),
        mext=_ZeroMext(),
        eval_pool=spy_ext,
        sp=_ZeroPool(),
        root_actor_fn=lambda t, *_a: {
            "action_logits": np.tile(logits, (int(t.shape[0]) // n_r, 1)),
            "b1_probs": np.full((int(t.shape[0]), 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((int(t.shape[0]), 3, 34), 0.1, dtype=np.float32),
            "b2_danger_probs": np.tile(b2d, (int(t.shape[0]) // n_r, 1, 1)),
        },
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({128: lambda *_a: np.zeros((128,), dtype=np.int32)},),
        pub_splits={128: (128, 256)},
        rollout_buckets=(128,),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    eng_hg.select_cohort_actions(0, prep_g)
    eng_hg.select_merged_cohort_actions([(0, prep_g), (1, prep_g)])
    assert spy_ext.hard_seen == [[1, 3, 4, 5, 6], [1, 3, 4, 5, 6], [1, 3, 4, 5, 6]]

    spy_ext_nrc = _SpyExt()
    eng_hg_nrc = V8SearchEngine(
        cfg=V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=4,
            shortlist_m=4,
            margin_thr=2.0,
            hard_gate_threat_only=True,
            hard_gate_b2_danger_thr=0.25,
            hard_gate_exclude_calm_hero_rc=True,
        ),
        mext=_ZeroMext(),
        eval_pool=spy_ext_nrc,
        sp=_ZeroPool(),
        root_actor_fn=lambda t, *_a: {
            "action_logits": np.tile(logits, (int(t.shape[0]) // n_r, 1)),
            "b1_probs": np.full((int(t.shape[0]), 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((int(t.shape[0]), 3, 34), 0.1, dtype=np.float32),
            "b2_danger_probs": np.tile(b2d, (int(t.shape[0]) // n_r, 1, 1)),
        },
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({128: lambda *_a: np.zeros((128,), dtype=np.int32)},),
        pub_splits={128: (128, 256)},
        rollout_buckets=(128,),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    eng_hg_nrc.select_cohort_actions(0, prep_g)
    assert spy_ext_nrc.hard_seen == [[1, 3, 4, 5]]

    # 7) want_b2d skips b2_danger_probs D2H when hard_gate_threat_only=False (even if b2_thr > 0)!
    fetched_keys_log: list[tuple[str, ...]] = []

    class _SpyFwdDict(dict[str, Any]):
        def __getitem__(self, k: str) -> Any:
            fetched_keys_log.append((k,))
            return super().__getitem__(k)

    eng_no_b2d = V8SearchEngine(
        cfg=V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=4,
            shortlist_m=4,
            margin_thr=2.0,
            hard_gate_threat_only=False,
            hard_gate_b2_danger_thr=0.25,
        ),
        mext=_ZeroMext(),
        eval_pool=_SpyExt(),
        sp=_ZeroPool(),
        root_actor_fn=lambda t, *_a: _SpyFwdDict(
            {
                "action_logits": np.tile(logits, (int(t.shape[0]) // n_r, 1)),
                "b1_probs": np.full((int(t.shape[0]), 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((int(t.shape[0]), 3, 34), 0.1, dtype=np.float32),
                "b2_danger_probs": np.tile(b2d, (int(t.shape[0]) // n_r, 1, 1)),
            }
        ),
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({128: lambda *_a: np.zeros((128,), dtype=np.int32)},),
        pub_splits={128: (128, 256)},
        rollout_buckets=(128,),
        wave_cap=128,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    eng_no_b2d.select_cohort_actions(0, prep_g)
    eng_no_b2d.select_merged_cohort_actions([(0, prep_g), (1, prep_g)])
    assert ("b2_danger_probs",) not in fetched_keys_log

    # 8) blind_fork_eval._eval_config_on_bank forwards Win #2 flags + b2d_all cleanly (Wave-121G P2-1).
    from hydra3_v8 import blind_fork_eval as bfe_mod

    bfe_bank = {
        "tok_pub": tok,
        "desc_bk": desc,
        "legal_counts": lc,
        "cand_actions": np.tile(np.arange(32, dtype=np.int32)[None, :], (n_r, 1)),
        "opp_riichi": np.zeros((n_r, 3), dtype=np.uint8),
    }
    bfe_actor = {"action_logits": logits, "b2_danger_probs": b2d}
    bfe_mod_stub = types.SimpleNamespace(
        hero_meta={},
        infonce_meta={},
        b2_is_nwm=False,
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        portfolio_cfgs=("c0",),
        portfolio_infs=(None,),
        jits_by_cfg={"c0": {}},
        pub_splits={},
        rollout_buckets=(4,),
        wave_cap=16,
        is_cpu=True,
        sharding=None,
        root_jit=None,
    )
    bfe_base = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=4, shortlist_m=4)
    bfe_u4 = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)
    bfe_seen: list[tuple[list[int], bool, bool, float, bool]] = []
    orig_sel = bfe_mod.rt.select_hard_turn_shortlists_np

    def _spy_bfe_sel(
        *a: Any, **kw: Any
    ) -> tuple[list[int], list[np.ndarray], list[np.ndarray], int]:
        res = orig_sel(*a, **kw)
        bfe_seen.append(
            (
                list(res[0]),
                kw.get("b2_danger_3x34") is not None,
                bool(kw.get("hard_gate_threat_only", False)),
                float(kw.get("hard_gate_b2_danger_thr", 0.0)),
                bool(kw.get("hard_gate_exclude_calm_hero_rc", False)),
            )
        )
        return [], res[1], res[2], res[3]

    with patch.object(bfe_mod.rt, "select_hard_turn_shortlists_np", side_effect=_spy_bfe_sel):
        bfe_mod._eval_config_on_bank(
            "hg_on",
            {
                "hard_gate_threat_only": True,
                "hard_gate_b2_danger_thr": 0.25,
                "hard_gate_exclude_calm_hero_rc": True,
            },
            bfe_base,
            bfe_bank,
            [b"S"] * n_r,
            bfe_actor,
            bfe_mod_stub,
            None,
            None,
            bfe_u4,
        )
        bfe_mod._eval_config_on_bank(
            "hg_off",
            {"hard_gate_threat_only": False, "hard_gate_b2_danger_thr": 0.25},
            bfe_base,
            bfe_bank,
            [b"S"] * n_r,
            bfe_actor,
            bfe_mod_stub,
            None,
            None,
            bfe_u4,
        )
    assert bfe_seen == [
        ([1, 3, 4, 5], True, True, 0.25, True),
        ([0, 1, 2, 3, 4, 5, 6], False, False, 0.25, False),
    ]
