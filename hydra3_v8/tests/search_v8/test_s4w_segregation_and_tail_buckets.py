from __future__ import annotations

from ._common import (
    ROLLOUT_BUCKETS,
    TOK_MATCH_COL_IS_SOUTH4_PLUS,
    TOK_MATCH_ROW,
    Any,
    Future,
    V8SearchConfig,
    V8SearchEngine,
    _f32_to_bf16_u16,
    detect_s4w_roots_np,
    math,
    np,
    patch,
    pick_bucket,
    plan_model_grouped_crn_waves,
    sys,
    types,
)


def test_wave24_rank2_s4w_segregation_and_cross_stage_overlap_parity() -> None:
    """Verify S4W wave segregation + cross-stage overlap is bit-exact and overlaps E1-S3 S1 || S4W S0."""
    bf1 = _f32_to_bf16_u16(1.0)
    buckets = (24, 48, 96, 128, 256, 384, 512)
    pub_splits = {b: (b, 2 * b) for b in buckets}

    # 1) Direct plan_model_grouped_crn_waves segregation invariants.
    n_roots = 12
    is_s4w = np.array([i in (2, 7, 10) for i in range(n_roots)], dtype=bool)
    cpos = [np.arange(4, dtype=np.int32) for _ in range(n_roots)]
    cact = [np.arange(4, dtype=np.int32) + 10 for _ in range(n_roots)]
    w_seg = plan_model_grouped_crn_waves(
        cpos, cact, 0, 32, num_models=3, wave_cap=512, buckets=buckets, is_s4w_hard=is_s4w
    )
    assert w_seg and any(not w.is_s4w for w in w_seg) and any(w.is_s4w for w in w_seg)
    seen_s4 = False
    for w in w_seg:
        if w.is_s4w:
            seen_s4 = True
            assert all(bool(is_s4w[int(r)]) for r in w.root_ids.tolist())
        else:
            assert not seen_s4, "e1_s3 waves must precede s4_west waves"
            assert all(not bool(is_s4w[int(r)]) for r in w.root_ids.tolist())

    # 2) End-to-end 4-slot engine parity + overlap proof across mixed, 0% S4W, 100% S4W,
    #    2-stage M=4, 3-stage M=5, ply-0 latch, seq_halving=False, and adaptive_k=True.
    class _MockExtPool:
        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            del cohort
            n = int(slots.size)
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (n, 1))
            return [f"S4W{i:04d}".encode() for i in range(n)], aids

    class _MockMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, K: int, **kw: Any
        ) -> dict[str, Any]:
            del sp, args, kw
            g = len(sb_list)
            worlds = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for r in range(g):
                for k in range(K):
                    worlds[r, k, 0, 0] = (r * 29 + k * 11 + 3) % 251
            return {
                "worlds_4x37": worlds,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _S4WPool:
        def __init__(self, s4w_flags: np.ndarray, *, ply0_e1: bool = False) -> None:
            self.num_slots = 4
            self.slots: list[dict[str, Any]] = [{} for _ in range(4)]
            self.s4w_flags = np.asarray(s4w_flags, dtype=bool)
            self.ply0_e1 = bool(ply0_e1)
            self.events: list[tuple[str, bool, int]] = []  # (ev, is_s4w_wave, min_world_col)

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
            lane_sig = np.empty((n_lanes,), dtype=np.int32)
            lane_kw = np.empty((n_lanes,), dtype=np.int32)
            lane_root = np.empty((n_lanes,), dtype=np.int32)
            lane_cand = np.empty((n_lanes,), dtype=np.int32)
            for p_i in range(n_pairs):
                rl = int(pair_root_local[p_i])
                sl = slice(p_i * k_w, (p_i + 1) * k_w)
                lane_sig[sl] = w_arr[rl, :, 0, 0].astype(np.int32)
                lane_kw[sl] = src_kw[rl]
                lane_root[sl] = (copy_idx[rl] >> 18) & 0xFFF
                lane_cand[sl] = int(pair_cand_act_id[p_i])
            lane_is_s4w = self.s4w_flags[lane_root]
            # E1-S3 roots finish in 2 plies (or 0 in ply0 test); S4W roots drain 10 plies.
            latch_at = np.where(lane_is_s4w, 10, 0 if self.ply0_e1 else 2).astype(np.int32)
            win_cand = (lane_root % 3) + 1  # varies per root across cands 1, 2, 3
            base_u = (
                np.where(lane_cand == win_cand, 0.45, 0.05 * lane_cand.astype(np.float64))
                + 0.002 * lane_sig.astype(np.float64)
                + 0.0007 * lane_kw.astype(np.float64)
            )
            active = (latch_at > 0).astype(np.uint8)
            latched = (latch_at == 0).astype(np.uint8)
            leaf_util = np.where(latched > 0, base_u, 0.0).astype(np.float32)
            wave_is_s4w = bool(np.all(lane_is_s4w))
            min_kw = int(np.min(lane_kw))
            self.events.append(("load", wave_is_s4w, min_kw))
            self.slots[sid] = {
                "active": active,
                "latched": latched,
                "leaf_util": leaf_util,
                "base_u": base_u,
                "acc": np.zeros((n_lanes,), dtype=np.float64),
                "lane_kw": lane_kw,
                "lane_root": lane_root,
                "lane_cand": lane_cand,
                "latch_at": latch_at,
                "init_bucket": int(active_bucket),
                "wave_is_s4w": wave_is_s4w,
                "min_kw": min_kw,
                "ply": 0,
            }
            n_act = int(np.sum(active > 0))
            if n_act == 0:
                self.events.append(("done", wave_is_s4w, min_kw))
            return n_act

        def _enc(self, st: dict[str, Any], ids: np.ndarray, bucket: int) -> np.ndarray:
            buf = np.zeros((2 * bucket,), dtype=np.uint32)
            tok = (
                st["lane_kw"][ids] * 17
                + st["lane_root"][ids] * 7
                + st["lane_cand"][ids] * 3
                + st["ply"]
            ).astype(np.uint32)
            buf[bucket : bucket + int(ids.size)] = tok
            return buf

        def pack_slot_flat_pub_u32(self, sid: int, bucket: int) -> np.ndarray:
            st = self.slots[sid]
            return self._enc(st, np.arange(st["active"].size, dtype=np.int32), bucket)

        def pack_slot_flat_pub_indexed_u32(
            self, sid: int, lane_ids: np.ndarray, bucket: int
        ) -> np.ndarray:
            return self._enc(self.slots[sid], lane_ids, bucket)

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
            st["acc"] = np.where(act_m, st["acc"] + 0.005 * acts.astype(np.float64), st["acc"])
            now_l = act_m & (st["latch_at"] <= ply)
            st["active"][now_l] = 0
            st["latched"][now_l] = 1
            st["leaf_util"][now_l] = (st["base_u"][now_l] + st["acc"][now_l]).astype(np.float32)
            n_act = int(np.sum(st["active"] > 0))
            if n_act == 0:
                self.events.append(("done", bool(st["wave_is_s4w"]), int(st["min_kw"])))
                return (0, 0, None, None)
            b_s = pick_bucket(n_act, tuple(buckets))
            if b_s == st["init_bucket"]:
                return (n_act, b_s, None, self.pack_slot_flat_pub_u32(sid, b_s))
            act_ids = np.flatnonzero(st["active"] > 0).astype(np.int32)
            return (n_act, b_s, act_ids, self._enc(st, act_ids, b_s))

        def eval_open_leaves_vgrp(self, sid: int, payoff: Any = None) -> int:
            del payoff
            st = self.slots[sid]
            op = st["active"] > 0
            st["leaf_util"][op] = (st["base_u"][op] + st["acc"][op]).astype(np.float32)
            return int(np.sum(op))

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    def _make_jit(m_id: int) -> dict[int, Any]:
        def _fn(inf_p: Any, flat_u32: np.ndarray) -> np.ndarray:
            del inf_p
            b_h = int(flat_u32.size) // 2
            tail_u32 = flat_u32[b_h:]
            return ((tail_u32.astype(np.int32) + m_id * 5) % 9).astype(np.int32)

        return dict.fromkeys(buckets, _fn)

    def _run_case(
        s4w_flags: np.ndarray,
        *,
        shortlist_m: int = 4,
        seq_halving: bool = True,
        adaptive_k: bool = False,
        disable_seg: bool = False,
        ply0_e1: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any], _S4WPool]:
        n_r = int(s4w_flags.size)
        tok = np.zeros((n_r, 39, 128), dtype=np.uint16)
        if not disable_seg:
            for i in np.flatnonzero(s4w_flags).tolist():
                tok[i, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
        assert detect_s4w_roots_np(tok).tolist() == (
            [False] * n_r if disable_seg else s4w_flags.tolist()
        )
        logits = np.full((n_r, 32), -9.0, dtype=np.float32)
        logits[:, :shortlist_m] = np.linspace(1.2, 0.8, shortlist_m, dtype=np.float32)
        prep = {
            "n_hero": n_r,
            "hero_tok_pad128_u16": tok,
            "hero_events_u32": np.zeros((n_r, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((n_r,), dtype=np.int32),
            "hero_desc_bk": np.zeros((n_r, 32, 16), dtype=np.int8),
            "hero_legal_counts": np.full((n_r,), shortlist_m, dtype=np.int32),
        }
        pool = _S4WPool(s4w_flags, ply0_e1=ply0_e1)
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            rollout_ckpts="m0.st,m1.st,m2.st",
            k_worlds=32,
            shortlist_m=shortlist_m,
            tau=0.025,
            margin_thr=2.0,
            max_rollout_ply=16,
            seq_halving=seq_halving,
            adaptive_k=adaptive_k,
            adaptive_k_min=16,
        )
        eng = V8SearchEngine(
            cfg=cfg,
            mext=_MockMext(),
            eval_pool=_MockExtPool(),
            sp=pool,
            root_actor_fn=lambda *a: {
                "action_logits": logits,
                "b1_probs": np.full((n_r, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_r, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0", "p1", "p2"),
            portfolio_rollout_jits=(_make_jit(0), _make_jit(1), _make_jit(2)),
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=512,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=-math.log(4.0),
            is_cpu=True,
        )
        chosen = eng.select_cohort_actions(0, prep)
        return chosen, eng.telemetry.to_dict(), pool

    # Mixed E1-S3 + S4W with 2-stage SeqHalving (M=4): proves overlap AND bit-exact parity!
    act_ov, td_ov, pool_ov = _run_case(is_s4w, shortlist_m=4, seq_halving=True, disable_seg=False)
    act_ref, td_ref, _ = _run_case(is_s4w, shortlist_m=4, seq_halving=True, disable_seg=True)
    np.testing.assert_array_equal(act_ov, act_ref)
    for k in ("search_overrides", "latched_lanes", "total_lanes", "open_leaf_vgrp_evals"):
        assert td_ov[k] == td_ref[k], f"Mismatch {k}: {td_ov[k]} vs {td_ref[k]}"
    for k in ("crn_se", "jensen_gap", "ess_ratio", "latch_frac"):
        assert math.isclose(td_ov[k], td_ref[k], abs_tol=1.0e-12)
    # Cross-stage overlap proof: first E1-S3 Stage-1 wave (min_kw >= 16) loads BEFORE last S4W Stage-0 wave completes!
    e1_s1_loads = [
        i for i, (ev, s4, kw) in enumerate(pool_ov.events) if ev == "load" and not s4 and kw >= 16
    ]
    s4_s0_dones = [
        i for i, (ev, s4, kw) in enumerate(pool_ov.events) if ev == "done" and s4 and kw < 16
    ]
    assert e1_s1_loads and s4_s0_dones
    assert min(e1_s1_loads) < max(s4_s0_dones), (
        f"Expected E1-S3 S1 || S4W S0 overlap: {pool_ov.events}"
    )

    # 3-stage SeqHalving (M=5), ply-0 immediate latch, 0% S4W, 100% S4W, flat, and adaptive_k!
    for flags_c, m_c, sh_c, ak_c, p0_c in (
        (is_s4w, 5, True, False, False),
        (is_s4w, 4, True, False, True),
        (np.zeros((n_roots,), dtype=bool), 4, True, False, False),
        (np.ones((n_roots,), dtype=bool), 4, True, False, False),
        (is_s4w, 4, False, False, False),
        (is_s4w, 4, False, True, False),
    ):
        a1, t1, _ = _run_case(
            flags_c,
            shortlist_m=m_c,
            seq_halving=sh_c,
            adaptive_k=ak_c,
            disable_seg=False,
            ply0_e1=p0_c,
        )
        a2, t2, _ = _run_case(
            flags_c,
            shortlist_m=m_c,
            seq_halving=sh_c,
            adaptive_k=ak_c,
            disable_seg=True,
            ply0_e1=p0_c,
        )
        np.testing.assert_array_equal(a1, a2)
        assert t1["latched_lanes"] == t2["latched_lanes"] and t1["total_lanes"] == t2["total_lanes"]
        assert math.isclose(t1["crn_se"], t2["crn_se"], abs_tol=1.0e-12)


def test_wave24_rank3_tail_buckets_alignment_and_async_h2d_policy() -> None:
    """Verify (24, 48, 96) kernel-alignment invariants and live-slot async H2D gating."""
    import threading

    for b in (24, 48, 96):
        assert b in ROLLOUT_BUCKETS
        assert pick_bucket(b, ROLLOUT_BUCKETS) == b
        n_sb_raw = (b + 2) // 3
        assert b == n_sb_raw * 3, f"bucket {b} must pack 3-game SBs with zero waste"
        assert (n_sb_raw % 8) == 0, f"bucket {b} n_sb={n_sb_raw} must unlock Dual-512 (n_sb%8==0)"
        assert (b % 12) == 0, f"bucket {b} must divide stem_pack_3g bg=12 with zero tail tiles"
        assert ((b * 32) % 128) == 0, f"bucket {b} EditScorer n_cand={b * 32} must align to 128"
        assert ((b * 39 * 16) % 2) == 0 and ((b * 32 * 16) % 2) == 0

    # Verify _submit_flat runs tail bucket B=48 inline when _live_slots<=1 and async when >=2.
    main_tid = threading.get_ident()
    seen_tids: list[int] = []

    def _tail_jit(inf_p: Any, flat_u32: np.ndarray) -> np.ndarray:
        del inf_p
        seen_tids.append(threading.get_ident())
        return np.zeros((int(flat_u32.size) // 2,), dtype=np.int32)

    fake_jnp = types.ModuleType("jax.numpy")
    fake_jnp.bfloat16 = np.uint16  # type: ignore[attr-defined]
    fake_jax = types.ModuleType("jax")
    fake_jax.numpy = fake_jnp  # type: ignore[attr-defined]
    fake_jax.device_put = lambda x, sh: x  # type: ignore[attr-defined]

    cfg = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st")
    with patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_jnp}):
        eng = V8SearchEngine(
            cfg=cfg,
            mext=None,
            eval_pool=None,
            sp=types.SimpleNamespace(num_slots=4),
            root_actor_fn=lambda *a: {},
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({48: _tail_jit},),
            pub_splits={48: (48, 96)},
            rollout_buckets=(48,),
            wave_cap=48,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding="fake_tpu_sharding",
            b2_logit_bias=-math.log(4.0),
            is_cpu=False,
        )
        try:
            eng._live_slots = 1
            r1 = eng._submit_flat(np.zeros((96,), dtype=np.uint32), 48, 0)
            assert not isinstance(r1, Future)
            assert seen_tids[-1] == main_tid

            eng._live_slots = 2
            r2 = eng._submit_flat(np.zeros((96,), dtype=np.uint32), 48, 0)
            assert isinstance(r2, Future)
            assert int(r2.result(timeout=5.0).size) == 48
            assert seen_tids[-1] != main_tid
        finally:
            eng.close()
