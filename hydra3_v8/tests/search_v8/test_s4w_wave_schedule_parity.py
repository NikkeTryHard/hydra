from __future__ import annotations

from ._common import (
    TOK_MATCH_COL_IS_SOUTH4_PLUS,
    TOK_MATCH_ROW,
    Any,
    V8SearchConfig,
    V8SearchEngine,
    _resolve_progress_log_every,
    math,
    np,
    patch,
    pick_bucket,
    resolve_sb_buckets,
    score_safebayes_riichi_batched,
    sys,
    types,
    warmup_v8_tpu_buckets,
)


def test_wave46a_s4w_first_6slot_wave_schedule_bit_exact_parity() -> None:
    """Verify Wave-46A Fix #2 (S4W-first + 6-slot parity) & Fix #3 (SB 2048 bucket + log_every)."""
    bf1 = np.uint16(0x3F80)
    buckets = (24, 48, 96, 128, 256, 512)
    pub_splits = {b: (b, 2 * b) for b in buckets}
    n_roots = 12
    is_s4w = np.array([i in (2, 7, 10) for i in range(n_roots)], dtype=bool)

    class _MockExtPool:
        def get_hero_state_bytes_and_actions(
            self, _cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [f"W46_{i:04d}".encode() for i in range(n)], np.tile(
                np.arange(32, dtype=np.int32)[None, :], (n, 1)
            )

    class _MockMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            worlds = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for r in range(g):
                for k in range(K):
                    worlds[r, k, 0, 0] = (r * 31 + k * 13 + 7) % 251
            return {
                "worlds_4x37": worlds,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _SlotOrderPool:
        def __init__(self, n_slots: int) -> None:
            self.num_slots = n_slots
            self.slots: list[dict[str, Any]] = [{} for _ in range(n_slots)]
            self.load_log: list[tuple[int, bool, int]] = []  # (sid, is_s4w, min_kw)
            self.step_ticks: int = 0

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            copy_idx = np.asarray(kw["copy_idx"], dtype=np.int32)
            k_w = int(w_arr.shape[1])
            n_p = int(pair_cand_act_id.size)
            n_l = n_p * k_w
            lane_sig = np.empty((n_l,), dtype=np.int32)
            lane_kw = np.empty((n_l,), dtype=np.int32)
            lane_root = np.empty((n_l,), dtype=np.int32)
            lane_cand = np.empty((n_l,), dtype=np.int32)
            for p_i in range(n_p):
                rl = int(pair_root_local[p_i])
                sl = slice(p_i * k_w, (p_i + 1) * k_w)
                lane_sig[sl] = w_arr[rl, :, 0, 0].astype(np.int32)
                lane_kw[sl] = src_kw[rl]
                lane_root[sl] = (copy_idx[rl] >> 18) & 0xFFF
                lane_cand[sl] = int(pair_cand_act_id[p_i])
            lane_s4w = is_s4w[lane_root]
            latch_at = np.where(lane_s4w, 12, 3).astype(np.int32)
            win_cand = (lane_root % 3) + 1
            base_u = (
                np.where(lane_cand == win_cand, 0.42, 0.04 * lane_cand.astype(np.float64))
                + 0.002 * lane_sig.astype(np.float64)
                + 0.0005 * lane_kw.astype(np.float64)
            )
            wave_s4w = bool(np.all(lane_s4w))
            self.load_log.append((sid, wave_s4w, int(np.min(lane_kw))))
            self.slots[sid] = {
                "active": np.ones((n_l,), dtype=np.uint8),
                "latched": np.zeros((n_l,), dtype=np.uint8),
                "leaf_util": np.zeros((n_l,), dtype=np.float32),
                "base_u": base_u,
                "acc": np.zeros((n_l,), dtype=np.float64),
                "lane_kw": lane_kw,
                "lane_root": lane_root,
                "lane_cand": lane_cand,
                "latch_at": latch_at,
                "init_bucket": int(kw["active_bucket"]),
                "ply": 0,
            }
            return n_l

        def _enc(self, st: dict[str, Any], ids: np.ndarray, bucket: int) -> np.ndarray:
            buf = np.zeros((2 * bucket,), dtype=np.uint32)
            buf[bucket : bucket + int(ids.size)] = (
                st["lane_kw"][ids] * 17
                + st["lane_root"][ids] * 7
                + st["lane_cand"][ids] * 3
                + st["ply"]
            ).astype(np.uint32)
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
            self.step_ticks += 1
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
                return (0, 0, None, None)
            b_s = pick_bucket(n_act, tuple(buckets))
            if b_s == st["init_bucket"]:
                return (n_act, b_s, None, self.pack_slot_flat_pub_u32(sid, b_s))
            act_ids = np.flatnonzero(st["active"] > 0).astype(np.int32)
            return (n_act, b_s, act_ids, self._enc(st, act_ids, b_s))

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    def _make_jit(m_id: int) -> dict[int, Any]:
        def _fn(_p: Any, flat_u32: np.ndarray) -> np.ndarray:
            b_h = int(flat_u32.size) // 2
            tail_u32 = flat_u32[b_h:]
            return ((tail_u32.astype(np.int32) + m_id * 5) % 9).astype(np.int32)

        return dict.fromkeys(buckets, _fn)

    def _run_sched(
        *, n_slots: int, shortlist_m: int, disable_seg: bool = False
    ) -> tuple[np.ndarray, dict[str, Any], _SlotOrderPool]:
        tok = np.zeros((n_roots, 39, 128), dtype=np.uint16)
        if not disable_seg:
            for i in np.flatnonzero(is_s4w).tolist():
                tok[i, TOK_MATCH_ROW, TOK_MATCH_COL_IS_SOUTH4_PLUS] = bf1
        lg = np.full((n_roots, 32), -9.0, dtype=np.float32)
        lg[:, :shortlist_m] = np.linspace(1.2, 0.8, shortlist_m, dtype=np.float32)
        prep = {
            "n_hero": n_roots,
            "hero_tok_pad128_u16": tok,
            "hero_events_u32": np.zeros((n_roots, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((n_roots,), dtype=np.int32),
            "hero_desc_bk": np.zeros((n_roots, 32, 16), dtype=np.int8),
            "hero_legal_counts": np.full((n_roots,), shortlist_m, dtype=np.int32),
        }
        pool = _SlotOrderPool(n_slots)
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            rollout_ckpts="m0.st,m1.st,m2.st",
            k_worlds=32,
            shortlist_m=shortlist_m,
            tau=0.025,
            margin_thr=2.0,
            max_rollout_ply=16,
            seq_halving=True,
        )
        eng = V8SearchEngine(
            cfg=cfg,
            mext=_MockMext(),
            eval_pool=_MockExtPool(),
            sp=pool,
            root_actor_fn=lambda *_a: {
                "action_logits": lg,
                "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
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
        assert eng.num_slots == min(6, n_slots)
        return eng.select_cohort_actions(0, prep), eng.telemetry.to_dict(), pool

    for m_c in (4, 5):
        a6, td6, pool6 = _run_sched(n_slots=6, shortlist_m=m_c, disable_seg=False)
        a4, td4, _ = _run_sched(n_slots=4, shortlist_m=m_c, disable_seg=False)
        aref, tdref, _ = _run_sched(n_slots=4, shortlist_m=m_c, disable_seg=True)
        np.testing.assert_array_equal(a6, a4)
        np.testing.assert_array_equal(a6, aref)
        for k in ("search_overrides", "latched_lanes", "total_lanes"):
            assert td6[k] == td4[k] == tdref[k]
        for k in ("crn_se", "jensen_gap", "ess_ratio"):
            assert math.isclose(td6[k], td4[k], abs_tol=1.0e-12)
            assert math.isclose(td6[k], tdref[k], abs_tol=1.0e-12)
        # First 3 Stage-0 loads in 6-slot pool MUST be the 3 S4W waves, followed by 3 E1-S3 waves!
        first6 = pool6.load_log[:6]
        assert [s4 for _, s4, _ in first6] == [True, True, True, False, False, False]
        assert [sid for sid, _, _ in first6] == [0, 1, 2, 3, 4, 5]
        assert [kw for _, _, kw in first6] == [0, 1, 2, 0, 1, 2]

    # Fix #3a: resolve_sb_buckets adds 2048 for production hero_buckets (>=512), preserves small
    # unit-test buckets, cuts 7850 items from 8 -> 4 launches bit-identically, and warms sb_actor!
    assert resolve_sb_buckets((32, 64, 128, 256, 384, 512, 640, 1024)) == (
        32,
        64,
        128,
        256,
        384,
        512,
        640,
        1024,
        2048,
    )
    assert resolve_sb_buckets((128, 256, 512)) == (128, 256, 512, 1024, 2048)
    assert resolve_sb_buckets((16, 32)) == (16, 32)

    n_sb = 7850
    rng_sb = np.random.default_rng(46003)
    sb_g = rng_sb.integers(0, 40, size=(n_sb,), dtype=np.int32)
    sb_k = rng_sb.integers(0, 64, size=(n_sb,), dtype=np.int32)
    sb_tok = rng_sb.integers(100, 9000, size=(n_sb, 39, 128), dtype=np.uint16)

    class _Sb7850Mext:
        def encode_safebayes_riichi_batch(self, *_a: Any) -> dict[str, Any]:
            return {
                "n_items": n_sb,
                "tok_pad128_u16": sb_tok,
                "events_u32": np.zeros((n_sb, 72), dtype=np.uint32),
                "event_lens": np.zeros((n_sb,), dtype=np.int32),
                "desc_bk": np.zeros((n_sb, 32, 16), dtype=np.int8),
                "legal_counts": np.full((n_sb,), 2, dtype=np.int32),
                "item_g": sb_g,
                "item_k": sb_k,
                "target_c_idx": np.zeros((n_sb,), dtype=np.int32),
                "has_riichi_mask": np.ones((40,), dtype=np.uint8),
                "post_tR_furiten_pen": np.zeros((40, 64), dtype=np.float32),
            }

    seen_sb_b: list[int] = []

    def _sb_7850_actor(tok: np.ndarray, *_a: Any) -> dict[str, Any]:
        b = int(tok.shape[0])
        seen_sb_b.append(b)
        lg = np.full((b, 32), -9.0, dtype=np.float32)
        lg[:, 0] = (tok[:, 0, 0].astype(np.float32) - 4500.0) / 3000.0
        lg[:, 1] = 0.0
        return {"action_logits": lg}

    ll_2048, _, _, _ = score_safebayes_riichi_batched(
        mext=_Sb7850Mext(),
        sp=None,
        sb_list=[b"S"] * 40,
        snaps_bytes=np.zeros((40, 4, 8), dtype=np.uint8),
        worlds_4x37=np.zeros((40, 64, 4, 37), dtype=np.uint8),
        world_valid=np.ones((40, 64), dtype=np.uint8),
        seed=1,
        root_actor_fn=_sb_7850_actor,
        hero_buckets=(32, 64, 128, 256, 512, 1024),
        sharding=None,
        eps=1.0e-4,
    )
    assert seen_sb_b == [2048, 2048, 2048, 2048]
    # Bit-exact parity vs 1024-bucket execution!
    seen_sb_b.clear()
    ll_small, _, _, _ = score_safebayes_riichi_batched(
        mext=_Sb7850Mext(),
        sp=None,
        sb_list=[b"S"] * 40,
        snaps_bytes=np.zeros((40, 4, 8), dtype=np.uint8),
        worlds_4x37=np.zeros((40, 64, 4, 37), dtype=np.uint8),
        world_valid=np.ones((40, 64), dtype=np.uint8),
        seed=1,
        root_actor_fn=_sb_7850_actor,
        hero_buckets=(256,),
        sharding=None,
        eps=1.0e-4,
    )
    np.testing.assert_allclose(ll_2048, ll_small, rtol=0.0, atol=1.0e-12)

    # Warmup warms sb_actor_jit at 2048 while keeping root_jit at hero_buckets only!
    import ml_dtypes

    wu_root_b: list[int] = []
    wu_sb_b: list[int] = []
    fake_jnp_w = types.ModuleType("jax.numpy")
    fake_jnp_w.bfloat16 = ml_dtypes.bfloat16  # type: ignore[attr-defined]
    fake_jax_w = types.ModuleType("jax")
    fake_jax_w.numpy = fake_jnp_w  # type: ignore[attr-defined]
    fake_jax_w.device_put = lambda x, _sh: x  # type: ignore[attr-defined]
    fake_jax_w.block_until_ready = lambda x: x  # type: ignore[attr-defined]
    fake_cfg_w = types.ModuleType("hydra3_tpu.config")
    fake_cfg_w.CAND_FEAT_COLS_V73 = 16  # type: ignore[attr-defined]
    fake_cfg_w.TOK_EXT_COLS_V73 = 32  # type: ignore[attr-defined]
    fake_pkg_w = types.ModuleType("hydra3_tpu")
    fake_pkg_w.config = fake_cfg_w  # type: ignore[attr-defined]
    with patch.dict(
        sys.modules,
        {
            "jax": fake_jax_w,
            "jax.numpy": fake_jnp_w,
            "hydra3_tpu": fake_pkg_w,
            "hydra3_tpu.config": fake_cfg_w,
        },
    ):
        warmup_v8_tpu_buckets(
            root_jit=lambda _p, tok, *_r: wu_root_b.append(int(tok.shape[0])),
            hero_fwd_p={},
            hero_buckets=(256, 1024),
            wire_v=6,
            jits_by_cfg={},
            portfolio_cfgs=(),
            portfolio_infs=(),
            rollout_buckets=(),
            pub_splits={},
            infonce_jit=None,
            infonce_params=None,
            infonce_use_physics=False,
            hero_width=64,
            k_prop=16,
            sh=None,
            sb_actor_jit=lambda _p, tok, *_r: wu_sb_b.append(int(tok.shape[0])),
        )
    assert wu_root_b == [256, 1024]
    assert wu_sb_b == [256, 1024, 2048]

    # Fix #3b: adaptive log_every at cohort_batch >= 1024.
    assert _resolve_progress_log_every(1024) == 25
    assert _resolve_progress_log_every(2048) == 25
    assert _resolve_progress_log_every(512) == 50
    assert _resolve_progress_log_every(1024, 10) == 10
