from __future__ import annotations

from ._common import (
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    DESC_COL_PRIMARY_RED,
    KIND_DISCARD,
    KIND_RON,
    KIND_TSUMO,
    TOK_HERO_SEAT_ROW,
    TOK_MATCH_COL_CERT_BOTTOM,
    TOK_MATCH_COL_CERT_TOP,
    TOK_MATCH_COL_IS_HAITEI,
    TOK_MATCH_COL_STILL_4TH_ENDS,
    TOK_MATCH_ROW,
    TOK_SEAT_COL_RIICHI,
    Any,
    Future,
    Path,
    ThreadPoolExecutor,
    V8SearchConfig,
    V8SearchEngine,
    _f32_to_bf16_u16,
    apply_root_agari_and_twin_gate_np,
    build_v8_summary_dict,
    math,
    np,
    pick_bucket,
    types,
)


def test_fix2a_precollect_threaded_no_double_collect_and_parity() -> None:
    """Verify Fix #2A GIL-free pre-collect (B<=1024) with active ThreadPoolExecutor & parity."""
    buckets = (128, 256, 384, 512, 768, 1024, 1536, 2048)
    pub_splits = {b: (b, 2 * b) for b in buckets}

    class _MockExtPool:
        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            del cohort
            n = int(slots.size)
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))
            return [f"PRE{i:04d}".encode() for i in range(n)], aids

    class _MockMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, args, kw
            g = len(sb_list)
            worlds = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for r in range(g):
                for k in range(K):
                    worlds[r, k, 0, 0] = (r * 19 + k * 7) % 251
            return {
                "worlds_4x37": worlds,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _Fused3SlotPool:
        def __init__(self) -> None:
            self.num_slots = 3
            self.slots: list[dict[str, Any]] = [{}, {}, {}]
            self.events: list[tuple[str, int, int]] = []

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
            del sb_w, world_valid, pair_max_ply, wave_seed, payoff, auto_step_forced
            k_w = int(w_arr.shape[1])
            n_pairs = int(pair_cand_act_id.size)
            n_lanes = n_pairs * k_w
            lane_world_sig = np.empty((n_lanes,), dtype=np.int32)
            lane_kw = np.empty((n_lanes,), dtype=np.int32)
            lane_root = np.empty((n_lanes,), dtype=np.int32)
            lane_cand = np.empty((n_lanes,), dtype=np.int32)
            for p_i in range(n_pairs):
                rl = int(pair_root_local[p_i])
                sl = slice(p_i * k_w, (p_i + 1) * k_w)
                lane_world_sig[sl] = w_arr[rl, :, 0, 0].astype(np.int32)
                lane_kw[sl] = src_kw[rl]
                lane_root[sl] = (copy_idx[rl] >> 18) & 0xFFF
                lane_cand[sl] = int(pair_cand_act_id[p_i])
            # Waves start >1024 lanes (bucket 1536), then decay smoothly through <=1024 buckets!
            mod = (lane_kw + lane_root + lane_cand) % 6
            latch_at = np.where(
                mod == 0, 1, np.where(mod <= 2, 2, np.where(mod <= 4, 3, 4))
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
            tok = (
                st["lane_kw"][lane_ids] * 13
                + st["lane_root"][lane_ids] * 5
                + st["lane_cand"][lane_ids] * 3
                + st["ply"]
            ).astype(np.uint32)
            buf[bucket : bucket + n] = tok
            return buf

        def pack_slot_flat_pub_u32(self, sid: int, bucket: int) -> np.ndarray:
            st = self.slots[sid]
            return self._encode_lanes(st, np.arange(st["active"].size, dtype=np.int32), bucket)

        def pack_slot_flat_pub_indexed_u32(
            self, sid: int, lane_ids: np.ndarray, bucket: int
        ) -> np.ndarray:
            return self._encode_lanes(self.slots[sid], lane_ids, bucket)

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
            del actions_are_cand_idx, payoff, auto_step_forced
            st = self.slots[sid]
            act_m = st["active"] > 0
            st["ply"] += 1
            ply = int(st["ply"])
            cand_bonus = np.where(
                st["lane_cand"] == 1, 0.30, np.where(st["lane_cand"] == 2, 0.12, 0.0)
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
                self.events.append(("step_done", sid, 0))
                return (0, 0, None, None)
            b_s = pick_bucket(n_act, tuple(buckets))
            self.events.append(("step_pack", sid, b_s))
            if b_s == st["init_bucket"]:
                return (n_act, b_s, None, self.pack_slot_flat_pub_u32(sid, b_s))
            act_ids = np.flatnonzero(st["active"] > 0).astype(np.int32)
            return (n_act, b_s, act_ids, self._encode_lanes(st, act_ids, b_s))

        def eval_open_leaves_vgrp(self, sid: int, payoff: Any = None) -> int:
            del payoff
            st = self.slots[sid]
            open_m = st["active"] > 0
            st["leaf_util"][open_m] = st["acc_score"][open_m].astype(np.float32)
            return int(np.sum(open_m))

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    class _TrackedV8Engine(V8SearchEngine):
        def __post_init__(self) -> None:
            super().__post_init__()
            self.submitted_futs: set[Future[Any]] = set()
            self.collected_futs: set[Future[Any]] = set()
            self.precollect_hits: int = 0
            self.direct_above_1024: int = 0
            self.direct_le_1024: int = 0

        def _submit_flat(self, flat_np: np.ndarray, bucket: int, m_idx: int) -> Any:
            ev = self.sp.events
            if len(ev) >= 2 and ev[-2][0] == "step_pack" and ev[-1][0] == "collect":
                self.precollect_hits += 1
            elif ev and ev[-1][0] == "step_pack":
                if int(bucket) > 1024:
                    self.direct_above_1024 += 1
                else:
                    self.direct_le_1024 += 1
            ev.append(("submit", m_idx, int(bucket)))
            fut = super()._submit_flat(flat_np, bucket, m_idx)
            if isinstance(fut, Future):
                assert fut not in self.submitted_futs
                self.submitted_futs.add(fut)
            return fut

        def _collect_ply_actions(
            self,
            job: tuple[np.ndarray | None, Any] | None,
            n_lanes: int,
            acts_buf: np.ndarray,
        ) -> np.ndarray:
            assert job is not None, "Double-collect detected: job was already consumed!"
            job_f = job[1]
            if isinstance(job_f, Future):
                assert job_f not in self.collected_futs, "Double-collect on the same Future!"
                self.collected_futs.add(job_f)
            self.sp.events.append(("collect", n_lanes, 0))
            return super()._collect_ply_actions(job, n_lanes, acts_buf)

    def _make_jit(model_id: int) -> dict[int, Any]:
        def _fn(inf_p: Any, flat_u32: np.ndarray) -> np.ndarray:
            del inf_p
            b_h = int(flat_u32.size) // 2
            tail_u32 = flat_u32[b_h:]
            return ((tail_u32.astype(np.int32) + model_id * 3) % 11).astype(np.int32)

        return dict.fromkeys(buckets, _fn)

    # 30 roots x 4 cands x ~11 worlds/model = ~1320 lanes/wave -> starts at B=1536 (>1024),
    # then shrinks into B<=1024 across plies so both >1024 and <=1024 paths fire!
    n_roots = 30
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

    def _run(use_exec: bool) -> tuple[np.ndarray, dict[str, Any], _TrackedV8Engine]:
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            rollout_ckpts="m0.st,m1.st,m2.st",
            k_worlds=64,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            max_rollout_ply=8,
            seq_halving=True,
        )
        eng = _TrackedV8Engine(
            cfg=cfg,
            mext=_MockMext(),
            eval_pool=_MockExtPool(),
            sp=_Fused3SlotPool(),
            root_actor_fn=lambda *a: {
                "action_logits": logits,
                "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0", "p1", "p2"),
            portfolio_rollout_jits=(_make_jit(0), _make_jit(1), _make_jit(2)),
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=2048,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=-math.log(4.0),
            is_cpu=True,
        )
        if use_exec:
            eng._h2d_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-h2d")
        try:
            out = eng.select_cohort_actions(0, prep)
            return out, eng.telemetry.to_dict(), eng
        finally:
            eng.close()

    act_pre, td_pre, eng_pre = _run(use_exec=True)
    act_ref, td_ref, eng_ref = _run(use_exec=False)

    # Wave-141B True Enqueue-Before-Wait Ring: NEVER block collecting in_flight[0] before
    # submitting the just-stepped slot (on BOTH >1024 and <=1024 buckets).
    assert eng_pre.precollect_hits == 0
    assert eng_pre.direct_above_1024 > 0
    assert eng_pre.direct_le_1024 > 0
    assert eng_ref.precollect_hits == 0
    assert eng_pre.submitted_futs
    assert eng_pre.collected_futs == eng_pre.submitted_futs

    np.testing.assert_array_equal(act_pre, act_ref)
    assert act_pre.tolist() == [1] * n_roots
    for key in ("search_overrides", "latched_lanes", "total_lanes", "open_leaf_vgrp_evals"):
        assert td_pre[key] == td_ref[key]
    for key in ("crn_se", "jensen_gap", "ess_ratio", "latch_frac"):
        assert math.isclose(td_pre[key], td_ref[key], abs_tol=1.0e-12)


def test_agari_certified_root_gate_and_summary_json() -> None:
    """Verify AgariOrder.CERTIFIED cert_bottom masking, cert_top short-circuit, and JSON flag."""
    bf1 = _f32_to_bf16_u16(1.0)
    # 4 roots:
    # 0: Oorasu cert_bottom Tsumo (col 114=1) with non-bottom Discard alt -> suppress Tsumo!
    # 1: Oorasu cert_top Ron (col 115=1) -> immediately pick Ron & skip search!
    # 2: Oorasu col 116=1 non-Riichi non-Haitei Ron -> suppress Ron!
    # 3: Oorasu col 116=1 Riichi Ron (hero_riichi=1) -> DO NOT suppress (ura-dora can flip 4th)!
    b_sz = 4
    tok = np.zeros((b_sz, 39, 128), dtype=np.uint16)
    desc = np.full((b_sz, 32, 16), -1, dtype=np.int8)
    lc = np.array([2, 2, 2, 2], dtype=np.int32)
    logits = np.full((b_sz, 32), -9.0, dtype=np.float32)

    # Row 0: slot 0 = TSUMO (logit 5.0), slot 1 = DISCARD(face=1) (logit 0.5)
    tok[0, TOK_MATCH_ROW, TOK_MATCH_COL_CERT_BOTTOM] = bf1
    desc[0, 0, DESC_COL_KIND] = KIND_TSUMO
    desc[0, 1, DESC_COL_KIND] = KIND_DISCARD
    desc[0, 1, DESC_COL_PRIMARY_FACE] = 1
    desc[0, 1, DESC_COL_PRIMARY_RED] = 0
    logits[0, :2] = [5.0, 0.5]

    # Row 1: slot 0 = PASS (logit 1.2), slot 1 = RON (logit 1.0, close margin < 2.0!)
    tok[1, TOK_MATCH_ROW, TOK_MATCH_COL_CERT_TOP] = bf1
    desc[1, 0, DESC_COL_KIND] = 0
    desc[1, 1, DESC_COL_KIND] = KIND_RON
    logits[1, :2] = [1.2, 1.0]

    # Row 2: slot 0 = RON (logit 4.0), slot 1 = PASS (logit 0.1) with col 116=1, non-Riichi
    tok[2, TOK_MATCH_ROW, TOK_MATCH_COL_STILL_4TH_ENDS] = bf1
    desc[2, 0, DESC_COL_KIND] = KIND_RON
    desc[2, 1, DESC_COL_KIND] = 0
    logits[2, :2] = [4.0, 0.1]

    # Row 3: same as row 2, but Hero IS in Riichi -> Ron must stay legal (ura can save 4th)
    tok[3, TOK_MATCH_ROW, TOK_MATCH_COL_STILL_4TH_ENDS] = bf1
    tok[3, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RIICHI] = bf1
    desc[3, 0, DESC_COL_KIND] = KIND_RON
    desc[3, 1, DESC_COL_KIND] = 0
    logits[3, :2] = [4.0, 0.1]

    eff_lg, chosen, has_ct, eff_cnt = apply_root_agari_and_twin_gate_np(
        logits, desc, lc, tok, agari_certified=True
    )
    assert chosen.tolist() == [1, 1, 1, 0]
    assert has_ct.tolist() == [False, True, False, False]
    assert eff_cnt.tolist() == [1, 2, 1, 2]
    assert eff_lg[0, 0] <= -1.0e20 and eff_lg[2, 0] <= -1.0e20 and eff_lg[3, 0] == 4.0

    # Haitei Ron (col 17=1) must NEVER be suppressed by col 116 alone!
    tok_h = tok[2:3].copy()
    tok_h[0, TOK_MATCH_ROW, TOK_MATCH_COL_IS_HAITEI] = bf1
    _, ch_h, _, _ = apply_root_agari_and_twin_gate_np(
        logits[2:3], desc[2:3], lc[2:3], tok_h, agari_certified=True
    )
    assert ch_h.tolist() == [0]

    # Disabled mode leaves raw logits untouched (no cert_bottom mask, no cert_top short-circuit).
    _, ch_off, ct_off, _ = apply_root_agari_and_twin_gate_np(
        logits, desc, lc, tok, agari_certified=False
    )
    assert ch_off.tolist() == [0, 0, 0, 0]
    assert ct_off.tolist() == [False, False, False, False]

    # Verify V8SearchEngine skips ALL search rollouts on cert_top and cert_bottom-collapsed turns!
    class _FailIfSearchedPool:
        def get_hero_state_bytes_and_actions(self, *args: Any, **kw: Any) -> Any:
            raise AssertionError("Search should have been skipped on cert_top / 1-alt cert_bottom")

    cfg = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", agari_certified=True, margin_thr=2.0)
    eng = V8SearchEngine(
        cfg=cfg,
        mext=None,
        eval_pool=_FailIfSearchedPool(),
        sp=types.SimpleNamespace(num_slots=2),
        root_actor_fn=lambda *a: {"action_logits": logits[:3]},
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
    prep = {
        "n_hero": 3,
        "hero_tok_pad128_u16": tok[:3],
        "hero_events_u32": np.zeros((3, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((3,), dtype=np.int32),
        "hero_desc_bk": desc[:3],
        "hero_legal_counts": lc[:3],
    }
    out = eng.select_cohort_actions(0, prep)
    assert out.tolist() == [1, 1, 1]
    assert eng.telemetry.hard_turns == 0
    assert eng.telemetry.rollout_waves == 0

    # Summary JSON must report agari_certified matching cfg (overriding raw_eval's False).
    summ = build_v8_summary_dict(
        {"agari_certified": False, "arena_pl_raw": 0.1},
        eng.telemetry.to_dict(),
        cfg,
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("a.st",),
        infonce_use_physics=False,
        b2_bias=-math.log(4.0),
    )
    assert summ["agari_certified"] is True
