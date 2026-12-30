from __future__ import annotations

from ._common import (
    ROLLOUT_BUCKETS,
    Any,
    V8SearchConfig,
    V8SearchEngine,
    math,
    np,
    pick_bucket,
    plan_crn_waves,
    plan_model_grouped_crn_waves,
)


def test_engine_portfolio_crn_and_open_leaf_vgrp_fallback() -> None:
    """Exercise V8SearchEngine 3-model portfolio CRN dispatch and open-leaf V_GRP fallback."""
    model_calls: dict[int, int] = {0: 0, 1: 0, 2: 0}

    class _MockExtPool:
        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            del cohort
            n = int(slots.size)
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))
            return [b"S" * 16 for _ in range(n)], aids

    class _MockMext:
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

    class _MockSearchPool:
        def __init__(self) -> None:
            self.slots: list[dict[str, Any]] = [{}, {}]
            self.vgrp_calls = 0
            self.zero_copy_packs = 0
            self.seen_src_kw: list[tuple[int, ...]] = []

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            del sb_w, pair_root_local
            k_st = int(w_arr.shape[1])
            n_lanes = int(pair_cand_act_id.size) * k_st
            act_ids = np.repeat(pair_cand_act_id, k_st)
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            assert kw.get("auto_step_forced") is True
            self.seen_src_kw.append(tuple(int(x) for x in src_kw[0].tolist()))
            lane_kw = np.tile(src_kw[0], int(pair_cand_act_id.size))
            self.slots[sid] = {
                "active": np.ones((n_lanes,), dtype=np.uint8),
                "latched": np.zeros((n_lanes,), dtype=np.uint8),
                "leaf_util": np.zeros((n_lanes,), dtype=np.float32),
                "act_ids": act_ids,
                "lane_kw": lane_kw,
                "ply": 0,
            }
            return n_lanes

        def pack_slot_flat_pub_u32(self, sid: int, bucket: int) -> np.ndarray:
            del sid
            self.zero_copy_packs += 1
            return np.zeros((bucket * 2,), dtype=np.uint32)

        def pack_slot_flat_pub_indexed_u32(
            self, sid: int, lane_ids: np.ndarray, bucket: int
        ) -> np.ndarray:
            del sid, lane_ids
            return np.zeros((bucket * 2,), dtype=np.uint32)

        def step_wave(self, sid: int, acts: np.ndarray, **kw: Any) -> int:
            del acts, kw
            st = self.slots[sid]
            st["ply"] += 1
            # Latch all lanes except global world 5 & candidate 1 on ply 1 so eval_open_leaves_vgrp runs.
            if st["ply"] == 1:
                keep_open = (st["act_ids"] == 1) & (st["lane_kw"] == 5)
                latch_m = ~keep_open
                st["active"][latch_m] = 0
                st["latched"][latch_m] = 1
                # Candidate action 1 beats blueprint action 0 by +0.40 on every shared world!
                st["leaf_util"][latch_m] = np.where(st["act_ids"][latch_m] == 1, 0.50, 0.10)
            return int(np.sum(st["active"] > 0))

        def eval_open_leaves_vgrp(self, sid: int, payoff: Any = None) -> int:
            del payoff
            st = self.slots[sid]
            open_m = st["active"] > 0
            st["leaf_util"][open_m] = np.where(st["act_ids"][open_m] == 1, 0.50, 0.10)
            self.vgrp_calls += int(np.sum(open_m))
            return int(np.sum(open_m))

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    def _make_mock_jit(model_id: int) -> dict[int, Any]:
        def _fn(inf_p: Any, flat_u32: np.ndarray) -> np.ndarray:
            del inf_p
            model_calls[model_id] += 1
            return np.zeros((int(flat_u32.size) // 2,), dtype=np.int32)

        return {16: _fn, 32: _fn}

    cfg = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        rollout_ckpts="bc.st,mid.st,final.st",
        k_worlds=6,
        shortlist_m=2,
        tau=0.025,
        margin_thr=2.0,
        max_rollout_ply=2,
    )
    sp_mock = _MockSearchPool()
    engine = V8SearchEngine(
        cfg=cfg,
        mext=_MockMext(),
        eval_pool=_MockExtPool(),
        sp=sp_mock,
        root_actor_fn=lambda *a: {
            "action_logits": np.array([[1.2, 1.0] + [-9.0] * 30], dtype=np.float32),
            "b1_probs": np.full((1, 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((1, 3, 34), 0.1, dtype=np.float32),
        },
        portfolio_infer_params=("p0", "p1", "p2"),
        portfolio_rollout_jits=(_make_mock_jit(0), _make_mock_jit(1), _make_mock_jit(2)),
        pub_splits={16: (16, 32), 32: (32, 64)},
        rollout_buckets=(16, 32),
        wave_cap=32,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=-math.log(4.0),
        is_cpu=True,
    )
    prep = {
        "n_hero": 1,
        "hero_tok_pad128_u16": np.zeros((1, 39, 128), dtype=np.uint16),
        "hero_events_u32": np.zeros((1, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((1,), dtype=np.int32),
        "hero_desc_bk": np.zeros((1, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.array([2], dtype=np.int32),
    }
    chosen = engine.select_cohort_actions(0, prep)
    assert chosen.tolist() == [1]  # Overrode blueprint action 0 with higher-EV action 1!
    assert model_calls == {0: 1, 1: 1, 2: 2}  # Pure P=1 waves; model 2 runs 1 extra open-lane ply!
    assert sorted(sp_mock.seen_src_kw) == [(0, 3), (1, 4), (2, 5)]
    assert sp_mock.zero_copy_packs == 4  # Includes ply 1 (n_act=1 < n_lanes=4, same bucket 16)!
    assert sp_mock.vgrp_calls == 1
    td = engine.telemetry.to_dict()
    assert td["search_overrides"] == 1
    assert td["open_leaf_vgrp_evals"] == 1
    assert math.isclose(td["latch_frac"], 11.0 / 12.0, abs_tol=1.0e-12)


def test_midpoint_buckets_and_model_grouped_balanced_waves() -> None:
    """Verify 24-aligned tail + 128-aligned hot buckets (up to 6144), model-grouped P=1 waves."""
    assert ROLLOUT_BUCKETS == (
        24,
        48,
        96,
        128,
        256,
        384,
        512,
        768,
        1024,
        1536,
        2048,
        2560,
        3072,
        3584,
        4096,
        4608,
        5120,
        5632,
        6144,
    )
    assert all((b % 24) == 0 for b in ROLLOUT_BUCKETS if b < 128)
    assert all((b % 128) == 0 for b in ROLLOUT_BUCKETS if b >= 128)
    expected_picks = (
        (1, 24),
        (24, 24),
        (25, 48),
        (48, 48),
        (49, 96),
        (96, 96),
        (97, 128),
        (128, 128),
        (129, 256),
        (257, 384),
        (385, 512),
        (513, 768),
        (769, 1024),
        (1025, 1536),
        (1537, 2048),
        (2049, 2560),
        (2560, 2560),
        (2561, 3072),
        (3073, 3584),
        (3585, 4096),
        (4096, 4096),
        (4097, 4608),
        (4609, 5120),
        (5121, 5632),
        (5633, 6144),
        (6144, 6144),
        (7000, 6144),
    )
    for n_items, exp_b in expected_picks:
        assert pick_bucket(n_items, ROLLOUT_BUCKETS) == exp_b

    # Model-grouped CRN waves on SeqHalving Stage 2 [32, 64) with P=3 portfolio.
    root_cpos = [np.arange(3, dtype=np.int32) for _ in range(70)]
    root_cact = [np.arange(3, dtype=np.int32) + 10 for _ in range(70)]
    waves = plan_model_grouped_crn_waves(
        root_cpos, root_cact, 32, 64, num_models=3, wave_cap=1100, buckets=ROLLOUT_BUCKETS
    )
    # First 3 waves interleave models 0, 1, 2 for 3-slot lockstep execution.
    assert [w.model_idx for w in waves[:3]] == [0, 1, 2]
    covered: set[tuple[int, int, int]] = set()
    for w in waves:
        assert w.world_cols.size > 0
        assert all(32 <= int(k) < 64 and (int(k) % 3) == w.model_idx for k in w.world_cols.tolist())
        assert int(w.pair_cand_pos.size) * int(w.world_cols.size) <= 1100
        for rg, cp in zip(w.pair_root_global.tolist(), w.pair_cand_pos.tolist()):
            for k in w.world_cols.tolist():
                key = (rg, cp, int(k))
                assert key not in covered
                covered.add(key)
    assert len(covered) == 70 * 3 * 32

    # Balanced N-way wave split: 2.1 waves (210 pairs, max_p=100) -> 3 balanced waves, no leftover.
    bal_waves = plan_crn_waves(
        root_cpos, root_cact, k_st=10, wave_cap=1000, buckets=ROLLOUT_BUCKETS
    )
    sizes = [int(w.pair_cand_pos.size) for w in bal_waves]
    assert len(sizes) == 3
    assert sum(sizes) == 210
    assert max(sizes) - min(sizes) <= 3  # (69, 69, 72), never greedy (99, 99, 12)!

    # Balanced 4-cand roots (53 * 4 = 212 pairs, max_p=100) -> 3 balanced waves, no leftover.
    cpos4 = [np.arange(4, dtype=np.int32) for _ in range(53)]
    cact4 = [np.arange(4, dtype=np.int32) for _ in range(53)]
    bal4 = plan_crn_waves(cpos4, cact4, k_st=10, wave_cap=1000, buckets=ROLLOUT_BUCKETS)
    sizes4 = [int(w.pair_cand_pos.size) for w in bal4]
    assert len(sizes4) == 3 and sum(sizes4) == 212 and max(sizes4) - min(sizes4) <= 4

    # Single-model (num_models=1) non-S4W single-wave >=2048 lanes splits evenly into 2 waves.
    cpos_sm = [np.arange(4, dtype=np.int32) for _ in range(25)]
    cact_sm = [np.arange(4, dtype=np.int32) for _ in range(25)]
    sm_waves = plan_crn_waves(
        cpos_sm, cact_sm, k_st=22, wave_cap=4096, buckets=ROLLOUT_BUCKETS, num_models=1
    )
    sm_sizes = [int(w.pair_cand_pos.size) for w in sm_waves]
    assert sm_sizes == [48, 52]

    # Single-model non-S4W wave <2048 lanes stays 1 wave (no forced 2-wave split on small waves).
    sm_small = plan_crn_waves(
        cpos_sm, cact_sm, k_st=10, wave_cap=4096, buckets=ROLLOUT_BUCKETS, num_models=1
    )
    assert len(sm_small) == 1 and int(sm_small[0].pair_cand_pos.size) == 100

    # Single-model S4W wave NEVER forces 2-wave split even when >=2048 lanes (halves tail launches).
    sm_s4w = plan_crn_waves(
        cpos_sm,
        cact_sm,
        k_st=22,
        wave_cap=4096,
        buckets=ROLLOUT_BUCKETS,
        num_models=1,
        is_s4w=True,
    )
    assert len(sm_s4w) == 1 and int(sm_s4w[0].pair_cand_pos.size) == 100 and sm_s4w[0].is_s4w

    # Multi-model (num_models=3) already fills 3 slots in lockstep; do NOT split a <=wave_cap wave!
    mm_waves = plan_crn_waves(
        cpos_sm, cact_sm, k_st=22, wave_cap=4096, buckets=ROLLOUT_BUCKETS, num_models=3
    )
    assert len(mm_waves) == 1 and int(mm_waves[0].pair_cand_pos.size) == 100

    # Empty model partitions (fewer worlds than models) are skipped cleanly.
    tiny = plan_model_grouped_crn_waves(
        cpos_sm[:2], cact_sm[:2], 0, 2, num_models=3, wave_cap=512, buckets=ROLLOUT_BUCKETS
    )
    assert [w.model_idx for w in tiny] == [0, 1]
