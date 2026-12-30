from __future__ import annotations

try:
    from _search_opd_tpu_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        MAX_ACTIONS_BK,
        MAX_EVENTS,
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        Any,
        eval_search_tpu,
        jax,
        jnp,
        np,
    )
except ModuleNotFoundError:
    from tests._search_opd_tpu_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        MAX_ACTIONS_BK,
        MAX_EVENTS,
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        Any,
        eval_search_tpu,
        jax,
        jnp,
        np,
    )


def test_sol_fix1_infonce_bucket_pad_and_zero_eager_pad() -> None:
    """Verify Fix #1: InfoNCE pads w_ids to _INFONCE_G_BUCKETS before gather_enc_jit & skips eager pad."""
    valid_buckets = set(eval_search_tpu._INFONCE_G_BUCKETS)
    assert valid_buckets == {16, 32, 64, 128}
    assert eval_search_tpu._pick_infonce_g_bucket(1) == 16
    assert eval_search_tpu._pick_infonce_g_bucket(16) == 16
    assert eval_search_tpu._pick_infonce_g_bucket(17) == 32
    assert eval_search_tpu._pick_infonce_g_bucket(65) == 128

    seen_gather_shapes: list[int] = []
    orig_get_jits = eval_search_tpu._get_search_jits
    real_gather, real_gather_b2w, real_s1_post, real_s2_post = orig_get_jits()

    def _wrapped_gather(enc_all: jax.Array, w_ids: jax.Array) -> jax.Array:
        seen_gather_shapes.append(int(w_ids.shape[0]))
        return real_gather(enc_all, w_ids)

    def _mock_get_jits() -> tuple[Any, Any, Any, Any]:
        return _wrapped_gather, real_gather_b2w, real_s1_post, real_s2_post

    class _InfoNceMockPool:
        def __init__(self) -> None:
            self.bnet_sample_fn = None
            self.infonce_score_fn = lambda _p, enc, w: (
                jnp.sum(enc[:, 0, :1], axis=-1)
                + jnp.zeros((enc.shape[0], w.shape[1]), dtype=jnp.float32)
            )
            self.seen_enc_shapes: list[tuple[int, int]] = []

        def sample_worlds(
            self, game_indices: np.ndarray, k_worlds: int, **kw: Any
        ) -> dict[str, np.ndarray]:
            gn = int(game_indices.shape[0])
            enc = kw["encoded"]
            self.seen_enc_shapes.append((int(enc.shape[0]), int(kw["n_real"])))
            return {
                "priv_extra": np.zeros((gn, k_worlds, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16),
                "world_valid": np.ones((gn, k_worlds), dtype=np.uint8),
                "log_lik_delta": np.zeros((gn, k_worlds), dtype=np.float32),
            }

        def rollout_shortlist(
            self,
            game_indices: np.ndarray,
            shortlist_mask: np.ndarray,
            k_worlds: int,
            _: int,
            **__: Any,
        ) -> dict[str, np.ndarray]:
            del shortlist_mask
            gn = int(game_indices.shape[0])
            u = np.zeros((gn, k_worlds, MAX_ACTIONS_BK), dtype=np.float32)
            u[:, :, 0] = 0.2
            return {"u_leaf": u}

    # Part A: skip_s1=True across dynamic n_hard counts (1, 3, 14, 17, 33, 65) + skip_s1=False.
    eval_search_tpu._get_search_jits = _mock_get_jits  # type: ignore[assignment]
    try:
        sp_ic = _InfoNceMockPool()
        cfg_sk = eval_search_tpu.SearchEvalConfig(
            search_mode="design_c_2stage",
            cand_ckpt="__syn__",
            privq_ckpt="",
            open_leaf_mode="vpub_actor",
            skip_stage1_privq=True,
            beta_mag=0.0,
            tau=0.0,
            k1_worlds=4,
            k_worlds=4,
            wave_size=8,
            guard_mode="sparta_ev",
        )
        coord_sk = eval_search_tpu.DesignCSearchCoordinator(
            cfg_sk,
            actor_forward_fn=lambda tok_in, *_: {
                "action_logits": np.tile(
                    np.array([[0.3, 0.2, -0.5] + [-20.0] * 29], dtype=np.float32),
                    (tok_in.shape[0], 1),
                ),
                "encoded": jnp.ones((int(tok_in.shape[0]), SEQ_LEN, 8), dtype=jnp.float32),
            },
            search_pool=sp_ic,
        )
        for n_h in (1, 3, 14, 17, 33, 65):
            tok_h = np.zeros((n_h, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
            desc_h = np.zeros((n_h, MAX_ACTIONS_BK, 16), dtype=np.int8)
            desc_h[:, :, DESC_COL_KIND] = KIND_DISCARD
            for si in range(3):
                desc_h[:, si, DESC_COL_PRIMARY_FACE] = si * 4
            coord_sk.select_actions(
                tok_h,
                np.zeros((n_h, MAX_EVENTS), dtype=np.uint32),
                np.zeros((n_h,), dtype=np.int32),
                desc_h,
                np.full((n_h,), 3, dtype=np.int32),
            )
        assert seen_gather_shapes == [16, 16, 16, 32, 64, 128], (
            f"Expected exact _INFONCE_G_BUCKETS shapes, got {seen_gather_shapes}"
        )
        assert all(s in valid_buckets for s in seen_gather_shapes)

        # Also check non-skip-s1 branch (_prep_cpu_wave) when g_wave=3 is NOT in _INFONCE_G_BUCKETS.
        seen_gather_shapes.clear()
        cfg_s1 = eval_search_tpu.SearchEvalConfig(
            search_mode="design_c_2stage",
            cand_ckpt="__syn__",
            privq_ckpt="__syn__",
            open_leaf_mode="vpub_actor",
            skip_stage1_privq=False,
            beta_mag=0.0,
            k1_worlds=4,
            k_worlds=4,
            wave_size=12,
        )
        coord_s1 = eval_search_tpu.DesignCSearchCoordinator(
            cfg_s1,
            actor_forward_fn=lambda tok_in, *_: {
                "action_logits": np.tile(
                    np.array([[0.3, 0.2, -0.5] + [-20.0] * 29], dtype=np.float32),
                    (tok_in.shape[0], 1),
                ),
                "encoded": jnp.ones((int(tok_in.shape[0]), SEQ_LEN, 8), dtype=jnp.float32),
            },
            stage1_privq_fn=lambda _p, tok_w, *_: jnp.zeros(
                (int(tok_w.shape[0]), 4, MAX_ACTIONS_BK), dtype=jnp.float32
            ),
            privq_params={},
            search_pool=sp_ic,
        )
        tok_3 = np.zeros((3, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
        desc_3 = np.zeros((3, MAX_ACTIONS_BK, 16), dtype=np.int8)
        desc_3[:, :, DESC_COL_KIND] = KIND_DISCARD
        coord_s1.select_actions(
            tok_3,
            np.zeros((3, MAX_EVENTS), dtype=np.uint32),
            np.zeros((3,), dtype=np.int32),
            desc_3,
            np.full((3,), 3, dtype=np.int32),
        )
        assert seen_gather_shapes == [16], f"Non-skip-s1 must pad to 16, got {seen_gather_shapes}"
    finally:
        eval_search_tpu._get_search_jits = orig_get_jits  # type: ignore[assignment]

    # Part B: _score_worlds_infonce passes pre-padded enc_dev directly (zero eager slice/repeat/concat).
    received_encs: list[Any] = []

    def _ic_score(_params: Any, e_in: jax.Array, w_in: jax.Array) -> jax.Array:
        received_encs.append(e_in)
        w_sum = jnp.sum(w_in.astype(jnp.float32), axis=(-2, -1)) * np.float32(1.0e-3)
        e_mean = jnp.mean(e_in, axis=(-2, -1))[:, None]
        return e_mean + w_sum

    ad_ic = eval_search_tpu.NativeBeliefSearchAdapter(
        mext=None,
        eval_pool=None,
        search_pool_cpp=object(),
        stage2_actor_fn=lambda *_: jnp.zeros((1,), dtype=jnp.int32),
        actor_params={},
        payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
        sharding=None,
        infonce_score_fn=_ic_score,
        infonce_params={},
        k_prop=8,
    )
    rng = np.random.default_rng(101)
    enc_real = rng.normal(size=(5, SEQ_LEN, 8)).astype(np.float32)
    enc_padded_np = np.concatenate([enc_real, np.repeat(enc_real[-1:], 11, axis=0)], axis=0)
    enc_padded_d = jax.device_put(enc_padded_np)
    enc_unpadded_d = jax.device_put(enc_real)
    w_prop = rng.integers(0, 4, size=(5, 8, 4, 37), dtype=np.uint8)

    sc_fast = ad_ic._score_worlds_infonce(enc_padded_d, w_prop, n_real=5)
    assert len(received_encs) == 1 and received_encs[0] is enc_padded_d, (
        "Pre-padded enc_dev must be passed directly with zero eager slice/repeat/concat"
    )
    sc_fallback = ad_ic._score_worlds_infonce(enc_unpadded_d, w_prop, n_real=5)
    assert len(received_encs) == 2 and received_encs[1] is not enc_unpadded_d
    assert np.allclose(sc_fast, sc_fallback, atol=1.0e-6)


def test_sol_fix2_ragged_stage2_wave_packing_and_paused_lanes() -> None:
    """Verify Fix #2: ragged packing <= 2 waves, bit-exact parity vs rect, and paused lanes skipped."""
    # Part A: _plan_s2_ragged_waves balancing checks.
    bks = eval_search_tpu._resolve_s2_buckets(2048)
    # 50 pairs, single style, k=32 (1600 lanes <= 2048) -> splits cleanly into 2x1024 ping-pong!
    w_lone = eval_search_tpu._plan_s2_ragged_waves(
        np.arange(50, dtype=np.int32) // 2,
        np.arange(50, dtype=np.int32) % 2,
        np.full((50,), 24, dtype=np.int32),
        np.zeros((50,), dtype=np.int32),
        32,
        2048,
        bks,
    )
    assert len(w_lone) == 2 and [w[3] for w in w_lone] == [1024, 1024]
    # 104 pairs across 2 styles (52 + 52) -> exact 2 balanced waves [2048, 2048]!
    w_two_st = eval_search_tpu._plan_s2_ragged_waves(
        np.arange(104, dtype=np.int32) // 2,
        np.arange(104, dtype=np.int32) % 2,
        np.where((np.arange(104) % 13) == 0, 32, 24).astype(np.int32),
        (np.arange(104, dtype=np.int32) % 2),
        32,
        2048,
        bks,
    )
    assert len(w_two_st) == 2 and [w[3] for w in w_two_st] == [2048, 2048]

    # Part B: End-to-end ragged vs rectangular rollout parity + paused-lane exclusion.
    class _DualMockSp:
        def __init__(self, cap: int, *, enable_ragged: bool) -> None:
            self.batch_size = cap
            self.n_loads = 0
            self.seen_indexed_checks: list[tuple[int, int]] = []
            self._slots = [self._make_slot(cap) for _ in range(2)]
            if not enable_ragged:
                # Hide ragged hooks on rectangular baseline instance.
                self._hide_ragged = True
            else:
                self._hide_ragged = False

        @staticmethod
        def _make_slot(cap: int) -> dict[str, Any]:
            return {
                "tok_pub_u16": np.zeros((cap, 39, 128), dtype=np.uint16),
                "events_u32": np.zeros((cap, 72), dtype=np.uint32),
                "event_lens": np.zeros((cap,), dtype=np.int32),
                "desc_bk": np.zeros((cap, 32, 16), dtype=np.int8),
                "legal_counts": np.full((cap,), 4, dtype=np.int32),
                "root_seat": np.zeros((cap,), dtype=np.int32),
                "actor_seat": np.zeros((cap,), dtype=np.int32),
                "active": np.zeros((cap,), dtype=np.uint8),
                "latched": np.zeros((cap,), dtype=np.uint8),
                "leaf_util": np.zeros((cap,), dtype=np.float32),
                "max_ply": np.zeros((cap,), dtype=np.int32),
                "ply_done": np.zeros((cap,), dtype=np.int32),
                "n_lanes": 0,
                "lane_sig": np.zeros((cap,), dtype=np.float32),
            }

        def __getattribute__(self, name: str) -> Any:
            if name in (
                "load_stage2_wave_ragged",
                "count_steppable_active",
            ) and object.__getattribute__(self, "_hide_ragged"):
                raise AttributeError(name)
            return object.__getattribute__(self, name)

        def _init_lane(
            self, sv: dict[str, Any], lane: int, root_id: int, cand_act: int, world_k: int, mp: int
        ) -> None:
            sv["active"][lane] = 1
            sv["latched"][lane] = 0
            sv["root_seat"][lane] = root_id & 3
            sv["actor_seat"][lane] = (root_id + 1) & 3
            sv["max_ply"][lane] = mp
            sv["ply_done"][lane] = 0
            sig = np.float32(root_id * 100.0 + cand_act * 1.0 + world_k * 0.1)
            sv["lane_sig"][lane] = sig
            sv["tok_pub_u16"][lane, 0, 0] = np.uint16(
                (root_id * 37 + cand_act * 7 + world_k) & 0xFFFF
            )
            sv["leaf_util"][lane] = sig

        def load_stage2_wave(
            self,
            slot: int,
            sb_list: list[bytes],
            worlds: np.ndarray,
            cands: np.ndarray,
            **_: Any,
        ) -> int:
            self.n_loads += 1
            sv = self._slots[slot]
            sv["active"][:] = 0
            sv["latched"][:] = 0
            sv["max_ply"][:] = 0
            sv["ply_done"][:] = 0
            g_n, m_n = int(cands.shape[0]), int(cands.shape[1])
            k_n = int(worlds.shape[1])
            sv["n_lanes"] = g_n * m_n * k_n
            act_cnt = 0
            for gi in range(g_n):
                rid = int(sb_list[gi].decode("ascii"))
                for ai in range(m_n):
                    ca = int(cands[gi, ai])
                    for ki in range(k_n):
                        lane = (gi * m_n + ai) * k_n + ki
                        if ca >= 0:
                            self._init_lane(sv, lane, rid, ca, ki, 0)
                            act_cnt += 1
            return act_cnt

        def load_stage2_wave_ragged(
            self,
            slot: int,
            sb_list: list[bytes],
            worlds: np.ndarray,
            pair_root_idx: np.ndarray,
            pair_cand_actions: np.ndarray,
            *,
            world_valid: np.ndarray | None = None,
            pair_max_ply: np.ndarray | None = None,
            wave_seed: int = 1,
            payoff: Any = None,
            active_bucket: int = 0,
        ) -> int:
            del world_valid, wave_seed, payoff, active_bucket
            self.n_loads += 1
            sv = self._slots[slot]
            sv["active"][:] = 0
            sv["latched"][:] = 0
            sv["max_ply"][:] = 0
            sv["ply_done"][:] = 0
            n_p = int(pair_root_idx.size)
            k_n = int(worlds.shape[1])
            sv["n_lanes"] = n_p * k_n
            act_cnt = 0
            for p_i in range(n_p):
                rid = int(sb_list[int(pair_root_idx[p_i])].decode("ascii"))
                ca = int(pair_cand_actions[p_i])
                mp = 0 if pair_max_ply is None else int(pair_max_ply[p_i])
                for ki in range(k_n):
                    lane = p_i * k_n + ki
                    self._init_lane(sv, lane, rid, ca, ki, mp)
                    act_cnt += 1
            return act_cnt

        def count_steppable_active(self, slot: int) -> int:
            sv = self._slots[slot]
            n_l = int(sv["n_lanes"])
            act = sv["active"][:n_l] > 0
            mp = sv["max_ply"][:n_l]
            pd = sv["ply_done"][:n_l]
            return int(np.sum(act & ((mp <= 0) | (pd < mp))))

        def pack_slot_flat_pub_u32(self, slot: int, bucket: int) -> np.ndarray:
            sv = self._slots[slot]
            out = np.zeros((bucket,), dtype=np.uint32)
            out[:bucket] = sv["tok_pub_u16"][:bucket, 0, 0].astype(np.uint32)
            return out

        def pack_slot_flat_pub_indexed_u32(
            self, slot: int, lane_idx: np.ndarray, bucket: int
        ) -> np.ndarray:
            sv = self._slots[slot]
            mp = sv["max_ply"][lane_idx]
            pd = sv["ply_done"][lane_idx]
            # During active rollout (count_steppable_active > 0), NO paused lane may be packed!
            if (not self._hide_ragged) and self.count_steppable_active(slot) > 0:
                paused_passed = int(np.sum((mp > 0) & (pd >= mp)))
                self.seen_indexed_checks.append((int(lane_idx.size), paused_passed))
            out = np.zeros((bucket,), dtype=np.uint32)
            n_s = int(lane_idx.size)
            out[:n_s] = sv["tok_pub_u16"][lane_idx, 0, 0].astype(np.uint32)
            return out

        def step_wave(
            self, slot: int, acts: np.ndarray, *, skip_hero_turn: bool = False, **__: Any
        ) -> int:
            sv = self._slots[slot]
            n_l = int(sv["n_lanes"])
            act_cnt = 0
            for lane in range(n_l):
                if sv["active"][lane] == 0:
                    continue
                if skip_hero_turn:
                    if sv["actor_seat"][lane] == sv["root_seat"][lane]:
                        act_cnt += 1
                        continue
                    sv["actor_seat"][lane] = (int(sv["actor_seat"][lane]) + 1) & 3
                    sv["leaf_util"][lane] += np.float32(0.01)
                    act_cnt += 1
                    continue
                mp = int(sv["max_ply"][lane])
                if mp > 0 and int(sv["ply_done"][lane]) >= mp:
                    # Paused lane stays active=1 for final V_pub evaluation!
                    act_cnt += 1
                    continue
                sv["ply_done"][lane] += 1
                sv["actor_seat"][lane] = (int(sv["actor_seat"][lane]) + 1) & 3
                sv["leaf_util"][lane] += np.float32(0.25 + 0.05 * int(acts[lane]))
                # Latch lane 0-world of even roots at ply 2 to exercise mixed latch + open!
                if sv["ply_done"][lane] == 2 and (int(sv["tok_pub_u16"][lane, 0, 0]) % 7 == 0):
                    sv["active"][lane] = 0
                    sv["latched"][lane] = 1
                else:
                    act_cnt += 1
            return act_cnt

        def get_slot_views(self, slot: int) -> dict[str, Any]:
            return self._slots[slot]

    # 12 roots with mixed m in {1, 2, 3} and mixed is_deep (rollout_depth=3, oo_depth=5), k=4.
    g_n, k_n = 12, 4
    sl_mix = np.zeros((g_n, 32), dtype=np.bool_)
    deep_m = np.zeros((g_n,), dtype=np.bool_)
    for gi in range(g_n):
        m_g = (gi % 3) + 1  # 1, 2, 3 mixed!
        sl_mix[gi, :m_g] = True
        deep_m[gi] = gi in (0, 1, 5, 10)  # mixed normal (d=3) & Oorasu deep (d=5) across m=1,2,3!

    bks_test = (64, 128, 256, 512)
    flat_actor_jits = {
        b: (lambda _p, flat_u32, _ban: (flat_u32 & jnp.uint32(3)).astype(jnp.int32))
        for b in bks_test
    }
    vpub_fn = lambda _p, tok, *_: jnp.broadcast_to(
        (tok[:, 0, 0].astype(jnp.float32) * np.float32(1.0e-4))[:, None]
        + jnp.array([[0.11, 0.22, 0.33, 0.44]], dtype=jnp.float32),
        (tok.shape[0], 4),
    )

    for use_styles in (False, True):
        sp_rag = _DualMockSp(512, enable_ragged=True)
        sp_rec = _DualMockSp(512, enable_ragged=False)
        style_ps = [{"s": 1}] if use_styles else []
        ad_rag = eval_search_tpu.NativeBeliefSearchAdapter(
            mext=None,
            eval_pool=None,
            search_pool_cpp=sp_rag,
            stage2_actor_fn=lambda _p, tok, *_: (tok[:, 0, 0] & 3).astype(jnp.int32),
            stage2_actor_flat_jits=flat_actor_jits,
            stage2_vpub_fn=vpub_fn,
            actor_params={"s": 0},
            style_actor_params=style_ps,
            rollout_style_mode="root",
            vpub_params={},
            payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
            sharding=None,
            s2_cap=512,
            s2_buckets=bks_test,
            open_leaf_mode="vpub_actor",
        )
        ad_rec = eval_search_tpu.NativeBeliefSearchAdapter(
            mext=None,
            eval_pool=None,
            search_pool_cpp=sp_rec,
            stage2_actor_fn=lambda _p, tok, *_: (tok[:, 0, 0] & 3).astype(jnp.int32),
            stage2_actor_flat_jits=flat_actor_jits,
            stage2_vpub_fn=vpub_fn,
            actor_params={"s": 0},
            style_actor_params=style_ps,
            rollout_style_mode="root",
            vpub_params={},
            payoff=np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32),
            sharding=None,
            s2_cap=512,
            s2_buckets=bks_test,
            open_leaf_mode="vpub_actor",
        )
        for gi in range(g_n):
            rec = (
                str(gi).encode("ascii"),
                np.zeros((k_n, 4, 37), dtype=np.uint8),
                np.ones((k_n,), dtype=np.uint8),
                np.arange(32, dtype=np.int32) + 10 * gi,
            )
            ad_rag._last_worlds[gi] = rec
            ad_rec._last_worlds[gi] = rec

        # Disable V_pub leaf override difference by using latched leaf_util via boot_fn == sv["leaf_util"]
        out_rag = ad_rag.rollout_shortlist(
            np.arange(g_n, dtype=np.int32),
            sl_mix,
            k_n,
            3,
            oorasu_rollout_depth=5,
            deep_root_mask=deep_m,
        )
        out_rec = ad_rec.rollout_shortlist(
            np.arange(g_n, dtype=np.int32),
            sl_mix,
            k_n,
            3,
            oorasu_rollout_depth=5,
            deep_root_mask=deep_m,
        )
        assert sp_rag.n_loads <= 2, f"Expected <= 2 ragged subwaves, got {sp_rag.n_loads}"
        assert sp_rec.n_loads >= 6, f"Expected >= 6 rect subwaves, got {sp_rec.n_loads}"
        assert np.array_equal(out_rag["u_leaf"], out_rec["u_leaf"]), (
            f"Ragged vs rect u_leaf mismatch (use_styles={use_styles})"
        )
        assert np.array_equal(out_rag["leaf_latched"], out_rec["leaf_latched"]), (
            f"Ragged vs rect leaf_latched mismatch (use_styles={use_styles})"
        )
        # Confirm indexed actor calls occurred during ply >= 3 and passed ZERO paused lanes!
        assert sp_rag.seen_indexed_checks, "Expected compacted/filtered indexed actor calls"
        assert all(paused == 0 for _, paused in sp_rag.seen_indexed_checks), (
            f"Paused lanes were redundantly passed to actor: {sp_rag.seen_indexed_checks}"
        )
