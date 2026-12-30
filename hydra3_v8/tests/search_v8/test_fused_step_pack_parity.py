from __future__ import annotations

from ._common import (
    Any,
    V8SearchConfig,
    V8SearchEngine,
    math,
    np,
    pick_bucket,
)


def test_three_slot_fused_step_pack_parity_and_compaction() -> None:
    """Verify 3-slot fused step+pack (zero-copy & compacted) matches 2-slot legacy bit-for-bit."""
    buckets = (128, 256, 384, 512)
    pub_splits = {b: (b, 2 * b) for b in buckets}

    class _MockExtPool:
        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            del cohort
            n = int(slots.size)
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))
            return [f"ROOT{i:04d}".encode() for i in range(n)], aids

    class _MockMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, args, kw
            g = len(sb_list)
            worlds = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for r in range(g):
                for k in range(K):
                    worlds[r, k, 0, 0] = (r * 31 + k) % 251
            return {
                "worlds_4x37": worlds,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _ParityPoolBase:
        def __init__(self, n_slots: int) -> None:
            self.slots: list[dict[str, Any]] = [{} for _ in range(n_slots)]
            self.used_slots: set[int] = set()
            self.active_slot_set: set[int] = set()
            self.max_concurrent_slots = 0
            self.step_wave_calls = 0
            self.indexed_pack_calls = 0
            self.fused_zerocopy_hits = 0
            self.fused_compact_hits = 0
            self.auto_forced_seen = 0

        def _do_load(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            src_kw: np.ndarray,
            copy_idx: np.ndarray,
            active_bucket: int,
        ) -> int:
            del sb_w
            self.used_slots.add(sid)
            self.active_slot_set.add(sid)
            self.max_concurrent_slots = max(self.max_concurrent_slots, len(self.active_slot_set))
            k_w = int(w_arr.shape[1])
            n_pairs = int(pair_cand_act_id.size)
            n_lanes = n_pairs * k_w
            lane_world_sig = np.empty((n_lanes,), dtype=np.int32)
            lane_kw = np.empty((n_lanes,), dtype=np.int32)
            lane_root = np.empty((n_lanes,), dtype=np.int32)
            lane_cand = np.empty((n_lanes,), dtype=np.int32)
            for p_i in range(n_pairs):
                rl = int(pair_root_local[p_i])
                ca = int(pair_cand_act_id[p_i])
                sl = slice(p_i * k_w, (p_i + 1) * k_w)
                lane_world_sig[sl] = w_arr[rl, :, 0, 0].astype(np.int32)
                lane_kw[sl] = src_kw[rl]
                lane_root[sl] = copy_idx[rl]
                lane_cand[sl] = ca
            # Staggered latch plies across lanes: 1, 2, 3, or 4 plies so buckets shrink 512->384->128.
            latch_at = np.where(
                (lane_kw + lane_cand) % 5 == 0,
                1,
                np.where((lane_kw + lane_root) % 3 == 0, 2, np.where(lane_kw % 2 == 0, 3, 4)),
            ).astype(np.int32)
            self.slots[sid] = {
                "active": np.ones((n_lanes,), dtype=np.uint8),
                "latched": np.zeros((n_lanes,), dtype=np.uint8),
                "leaf_util": np.zeros((n_lanes,), dtype=np.float32),
                "acc_score": np.zeros((n_lanes,), dtype=np.float64),
                "world_sig": lane_world_sig,
                "lane_kw": lane_kw,
                "lane_root": lane_root,
                "lane_cand": lane_cand,
                "latch_at": latch_at,
                "init_bucket": int(active_bucket),
                "ply": 0,
            }
            return n_lanes

        def _encode_lanes(
            self, st: dict[str, Any], lane_ids: np.ndarray, bucket: int
        ) -> np.ndarray:
            buf = np.zeros((2 * bucket,), dtype=np.uint32)
            n = int(lane_ids.size)
            # Pack deterministic per-lane token into tail_u32 so rollout JIT depends on exact lane!
            tok = (
                st["lane_kw"][lane_ids] * 17
                + st["lane_root"][lane_ids] * 7
                + st["lane_cand"][lane_ids] * 3
                + st["ply"]
            ).astype(np.uint32)
            buf[bucket : bucket + n] = tok
            return buf

        def _do_step(self, sid: int, acts: np.ndarray) -> int:
            st = self.slots[sid]
            act_m = st["active"] > 0
            st["ply"] += 1
            ply = int(st["ply"])
            # Update accumulated score from returned action + world/cand signal (checks scatter!).
            cand_bonus = np.where(
                st["lane_cand"] == 2, 0.35, np.where(st["lane_cand"] == 1, 0.15, 0.0)
            )
            step_val = (
                cand_bonus
                + 0.001 * st["world_sig"].astype(np.float64)
                + 0.01 * acts.astype(np.float64)
            )
            st["acc_score"] = np.where(act_m, st["acc_score"] + step_val, st["acc_score"])
            now_latch = act_m & (st["latch_at"] <= ply)
            st["active"][now_latch] = 0
            st["latched"][now_latch] = 1
            st["leaf_util"][now_latch] = st["acc_score"][now_latch].astype(np.float32)
            n_act = int(np.sum(st["active"] > 0))
            if n_act == 0:
                self.active_slot_set.discard(sid)
            return n_act

        def pack_slot_flat_pub_u32(self, sid: int, bucket: int) -> np.ndarray:
            st = self.slots[sid]
            return self._encode_lanes(st, np.arange(st["active"].size, dtype=np.int32), bucket)

        def pack_slot_flat_pub_indexed_u32(
            self, sid: int, lane_ids: np.ndarray, bucket: int
        ) -> np.ndarray:
            self.indexed_pack_calls += 1
            return self._encode_lanes(self.slots[sid], lane_ids, bucket)

        def eval_open_leaves_vgrp(self, sid: int, payoff: Any = None) -> int:
            del payoff
            st = self.slots[sid]
            open_m = st["active"] > 0
            st["leaf_util"][open_m] = st["acc_score"][open_m].astype(np.float32)
            self.active_slot_set.discard(sid)
            return int(np.sum(open_m))

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    class _Fused3SlotPool(_ParityPoolBase):
        def __init__(self) -> None:
            super().__init__(3)
            self.num_slots = 3

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            *,
            world_valid: Any = None,
            pair_max_ply: Any = None,
            src_kw: np.ndarray,
            copy_idx: np.ndarray,
            wave_seed: int = 1,
            payoff: Any = None,
            active_bucket: int = 0,
            auto_step_forced: bool = False,
        ) -> int:
            del world_valid, pair_max_ply, wave_seed, payoff
            if auto_step_forced:
                self.auto_forced_seen += 1
            return self._do_load(
                sid, sb_w, w_arr, pair_root_local, pair_cand_act_id, src_kw, copy_idx, active_bucket
            )

        def step_wave(self, sid: int, acts: np.ndarray, **kw: Any) -> int:
            del kw
            self.step_wave_calls += 1
            return self._do_step(sid, acts)

        def step_wave_and_pack_pub(
            self,
            sid: int,
            acts: np.ndarray,
            *,
            actions_are_cand_idx: bool = True,
            buckets: tuple[int, ...] = (),
            payoff: Any = None,
            auto_step_forced: bool = False,
        ) -> tuple[int, int, np.ndarray | None, np.ndarray | None]:
            del actions_are_cand_idx, payoff
            assert auto_step_forced is True
            n_act = self._do_step(sid, acts)
            if n_act == 0:
                return (0, 0, None, None)
            st = self.slots[sid]
            b_s = pick_bucket(n_act, tuple(buckets))
            if b_s == st["init_bucket"]:
                self.fused_zerocopy_hits += 1
                return (n_act, b_s, None, self.pack_slot_flat_pub_u32(sid, b_s))
            self.fused_compact_hits += 1
            act_ids = np.flatnonzero(st["active"] > 0).astype(np.int32)
            return (n_act, b_s, act_ids, self._encode_lanes(st, act_ids, b_s))

    class _Legacy2SlotPool(_ParityPoolBase):
        """Strict legacy 2-slot pool: NO num_slots, NO step_wave_and_pack_pub, NO auto_step_forced."""

        def __init__(self) -> None:
            super().__init__(2)

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            *,
            world_valid: Any = None,
            pair_max_ply: Any = None,
            src_kw: np.ndarray,
            copy_idx: np.ndarray,
            wave_seed: int = 1,
            payoff: Any = None,
            active_bucket: int = 0,
        ) -> int:
            del world_valid, pair_max_ply, wave_seed, payoff
            return self._do_load(
                sid, sb_w, w_arr, pair_root_local, pair_cand_act_id, src_kw, copy_idx, active_bucket
            )

        def step_wave(self, sid: int, acts: np.ndarray, **kw: Any) -> int:
            del kw
            self.step_wave_calls += 1
            return self._do_step(sid, acts)

    def _make_model_jit(model_id: int) -> dict[int, Any]:
        def _fn(inf_p: Any, flat_u32: np.ndarray) -> np.ndarray:
            del inf_p
            b_h = int(flat_u32.size) // 2
            tail_u32 = flat_u32[b_h:]
            return ((tail_u32.astype(np.int32) + model_id * 5) % 13).astype(np.int32)

        return dict.fromkeys(buckets, _fn)

    # Test with SeqHalving ON (M=4, K=32, P=3 -> Stage 1 [0,16) + Stage 2 [16,32)) and 12 roots
    # so initial waves fill ~480 lanes (bucket 512), then shrink 512->384->128 across plies!
    n_roots = 12
    logits = np.full((n_roots, 32), -9.0, dtype=np.float32)
    logits[:, :4] = np.array([1.2, 1.0, 0.9, 0.7], dtype=np.float32)
    prep = {
        "n_hero": n_roots,
        "hero_tok_pad128_u16": np.zeros((n_roots, 39, 128), dtype=np.uint16),
        "hero_events_u32": np.zeros((n_roots, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_roots,), dtype=np.int32),
        "hero_desc_bk": np.zeros((n_roots, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.full((n_roots,), 4, dtype=np.int32),
    }

    def _run_with_pool(pool: _ParityPoolBase) -> tuple[np.ndarray, dict[str, Any], V8SearchEngine]:
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            rollout_ckpts="m0.st,m1.st,m2.st",
            k_worlds=32,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            max_rollout_ply=8,
            seq_halving=True,
        )
        eng = V8SearchEngine(
            cfg=cfg,
            mext=_MockMext(),
            eval_pool=_MockExtPool(),
            sp=pool,
            root_actor_fn=lambda *a: {
                "action_logits": logits,
                "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0", "p1", "p2"),
            portfolio_rollout_jits=(_make_model_jit(0), _make_model_jit(1), _make_model_jit(2)),
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=512,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=-math.log(4.0),
            is_cpu=True,
        )
        out = eng.select_cohort_actions(0, prep)
        return out, eng.telemetry.to_dict(), eng

    pool_fused = _Fused3SlotPool()
    pool_legacy = _Legacy2SlotPool()
    act_fused, td_fused, eng_fused = _run_with_pool(pool_fused)
    act_legacy, td_legacy, eng_legacy = _run_with_pool(pool_legacy)

    assert eng_fused.num_slots == 3
    assert eng_legacy.num_slots == 2
    assert pool_fused.used_slots == {0, 1, 2}
    assert pool_fused.max_concurrent_slots == 3
    assert pool_fused.auto_forced_seen > 0
    assert pool_fused.step_wave_calls == 0
    assert pool_fused.indexed_pack_calls == 0
    assert pool_fused.fused_zerocopy_hits > 0
    assert pool_fused.fused_compact_hits > 0
    assert pool_legacy.step_wave_calls > 0
    assert pool_legacy.indexed_pack_calls > 0

    # Exact bit-for-bit parity between 3-slot fused and 2-slot non-fused legacy engines!
    np.testing.assert_array_equal(act_fused, act_legacy)
    assert act_fused.tolist() == [2] * n_roots  # Cand 2 had +0.35 bonus on all roots!
    for key in ("search_overrides", "latched_lanes", "total_lanes", "open_leaf_vgrp_evals"):
        assert td_fused[key] == td_legacy[key], (
            f"Mismatch on {key}: {td_fused[key]} vs {td_legacy[key]}"
        )
    for key in ("crn_se", "jensen_gap", "ess_ratio", "latch_frac"):
        assert math.isclose(td_fused[key], td_legacy[key], abs_tol=1.0e-12), (
            f"Mismatch on {key}: {td_fused[key]} vs {td_legacy[key]}"
        )
