from __future__ import annotations

from ._common import (
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    KIND_DISCARD,
    TOK_MATCH_COL_IS_OORASU,
    TOK_MATCH_ROW,
    Any,
    Path,
    V8SearchConfig,
    V8SearchEngine,
    build_v8_summary_dict,
    math,
    np,
)


def test_wave32b_engine_cube_compress_seq_halving_end_to_end() -> None:
    """Verify V8SearchEngine end-to-end with cube_compress=True + seq_halving=True (0..31 -> 32..63)."""
    rng = np.random.default_rng(32027)
    g_cnt, k_prop, k_w = 3, 192, 64
    worlds_192 = rng.integers(0, 4, size=(g_cnt, k_prop, 4, 37), dtype=np.uint8)
    # Tag world index mod 251 in slot (0, 0) so mock rollouts have distinct world-dependent Q!
    for k in range(k_prop):
        worlds_192[:, k, 0, 0] = k
    wv_192 = np.ones((g_cnt, k_prop), dtype=np.uint8)
    # Root 2 has only 18 valid worlds (< 32) to exercise zero-weight padding slot skipping!
    wv_192[2, 18:] = 0
    ll_192 = rng.normal(0.0, 0.7, size=(g_cnt, k_prop)).astype(np.float32)

    phys_192 = np.zeros((g_cnt, k_prop, 3, 4), dtype=np.uint32)
    for g in range(g_cnt):
        for k in range(k_prop):
            if wv_192[g, k] == 0:
                continue
            is_ten = int(k % 3 == 0)
            lr = (1 << (4 + (k % 4))) if is_ten else 0
            phys_192[g, k, 0, 0] = lr
            phys_192[g, k, 0, 1] = lr
            phys_192[g, k, 0, 2] = (is_ten << 4) | (((k % 5) + 1) << 16) | ((k % 5) << 24)

    class _ExtPool:
        def get_hero_state_bytes_and_actions(
            self, _cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))
            return [f"E{int(s)}".encode() for s in slots.tolist()], aids

    class _Mext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            assert len(sb_list) == g_cnt and int(K) == k_prop
            return {
                "worlds_4x37": worlds_192.copy(),
                "world_valid": wv_192.copy(),
                "log_lik_delta": ll_192.copy(),
                "raw_riichi_invalid": 0,
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_list: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            assert len(sb_list) == g_cnt and int(worlds.shape[1]) == k_prop
            return phys_192.copy()

    seen_stage_cols: list[tuple[int, int]] = []
    skipped_invalid_lanes = [0]

    class _SearchPool:
        def __init__(self) -> None:
            self.num_slots = 4
            self.slots: list[dict[str, Any]] = [{} for _ in range(4)]

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            wv_w = np.asarray(kw["world_valid"], dtype=np.uint8)
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            seen_stage_cols.append((int(src_kw.min()), int(src_kw.max())))
            k_st = int(w_arr.shape[1])
            n_pairs = int(pair_cand_act_id.size)
            n_lanes = n_pairs * k_st
            lu = np.zeros((n_lanes,), dtype=np.float32)
            latched = np.zeros((n_lanes,), dtype=np.uint8)
            # Action 2 dominates (+0.35), Action 1 is second (+0.15), Action 0 (0.0), Action 3 (-0.25).
            cand_bonus = np.array([0.0, 0.15, 0.35, -0.25], dtype=np.float32)
            for p_i in range(n_pairs):
                rl = int(pair_root_local[p_i])
                ca = int(pair_cand_act_id[p_i])
                for j in range(k_st):
                    lane = p_i * k_st + j
                    if int(wv_w[rl, j]) == 0:
                        skipped_invalid_lanes[0] += 1
                        lu[lane] = 0.0
                        latched[lane] = 0
                    else:
                        w_tag = float(w_arr[rl, j, 0, 0]) / 192.0
                        lu[lane] = cand_bonus[ca] + 0.05 * w_tag
                        latched[lane] = 1
            self.slots[sid] = {
                "active": np.zeros((n_lanes,), dtype=np.uint8),
                "latched": latched,
                "leaf_util": lu,
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    tok3 = np.zeros((g_cnt, 39, 128), dtype=np.uint16)
    # Mark root 1 as S4/West so cross-stage overlap (E1-S3 + S4/West) runs too!
    tok3[1, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU] = np.uint16(0x3F80)
    desc3 = np.full((g_cnt, 32, 16), -1, dtype=np.int8)
    for r in range(g_cnt):
        for c_i in range(4):
            desc3[r, c_i, DESC_COL_KIND] = KIND_DISCARD
            desc3[r, c_i, DESC_COL_PRIMARY_FACE] = 4 + c_i
    lg3 = np.full((g_cnt, 32), -20.0, dtype=np.float32)
    lg3[:, 0] = 0.5
    lg3[:, 1] = 0.3
    lg3[:, 2] = 0.2
    lg3[:, 3] = 0.1
    prep3 = {
        "n_hero": g_cnt,
        "hero_tok_pad128_u16": tok3,
        "hero_events_u32": np.zeros((g_cnt, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((g_cnt,), dtype=np.int32),
        "hero_desc_bk": desc3,
        "hero_legal_counts": np.full((g_cnt,), 4, dtype=np.int32),
    }

    cfg = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=k_w,
        k_prop=k_prop,
        shortlist_m=4,
        tau=0.025,
        margin_thr=2.0,
        seq_halving=True,
        cube_compress=True,
    )
    cfg.validate()
    eng = V8SearchEngine(
        cfg=cfg,
        mext=_Mext(),
        eval_pool=_ExtPool(),
        sp=_SearchPool(),
        root_actor_fn=lambda *_a: {
            "action_logits": lg3,
            "b1_probs": np.full((g_cnt, 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((g_cnt, 3, 34), 0.1, dtype=np.float32),
        },
        portfolio_infer_params=("p0",),
        portfolio_rollout_jits=({512: lambda *_a: np.zeros((512,), dtype=np.int32)},),
        pub_splits={512: (512, 1024)},
        rollout_buckets=(512,),
        wave_cap=512,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    chosen = eng.select_cohort_actions(0, prep3)
    assert chosen.tolist() == [2, 2, 2]
    # Verify both Stage 0 (0..31) and Stage 1 (32..63) executed cleanly!
    assert any(lo == 0 and hi == 31 for lo, hi in seen_stage_cols)
    assert any(lo == 32 and hi == 63 for lo, hi in seen_stage_cols)
    # Root 2 skipped 14 zero-weight padding slots per candidate in Stage 0 (4*14) & Stage 1 (2*14)!
    assert skipped_invalid_lanes[0] == (4 * 14 + 2 * 14)
    td = eng.telemetry.to_dict()
    assert td["search_overrides"] == 3
    assert td["world_fallback_roots"] == 0
    assert math.isfinite(td["ess_ratio"]) and td["ess_ratio"] > 0.0
    assert math.isfinite(td["crn_se"])
    summ = build_v8_summary_dict(
        {},
        td,
        cfg,
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=False,
        b2_bias=0.0,
    )
    assert summ["search_cube_compress"] is True
