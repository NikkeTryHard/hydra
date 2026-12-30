from __future__ import annotations

from ._common import (
    Any,
    V8SearchConfig,
    V8SearchEngine,
    _assert_raises,
    _mock_soa_flat_part_slices,
    np,
    pack_coalesced_flat_pub_u32,
    pick_bucket,
    resolve_flat_pub_layout,
)


def test_wave120a_win1b_multislot_tail_coalescing_bit_exact_parity() -> None:
    """Verify Win #1b SoA multi-slot tail coalescing cuts launches with 0-ULP bit-exact parity."""
    rng = np.random.default_rng(120120)

    # 1) Direct SoA pack_coalesced_flat_pub_u32 exact byte parity across wire_version 6, 7, 8.
    class _SlicesMext:
        @staticmethod
        def flat_part_slices(
            b: int, b_min: int = 0, wire_version: int = 6
        ) -> dict[str, tuple[int, int]]:
            return _mock_soa_flat_part_slices(b, b_min, wire_version)

    for wv in (6, 7, 8):
        l_a = resolve_flat_pub_layout(_SlicesMext(), 24, wv)
        l_b = resolve_flat_pub_layout(_SlicesMext(), 48, wv)
        l_d = resolve_flat_pub_layout(_SlicesMext(), 96, wv)
        assert l_a is not None and l_b is not None and l_d is not None
        fa = rng.integers(1, 1 << 30, size=(l_a.tot_w,), dtype=np.uint32)
        fb = rng.integers(1, 1 << 30, size=(l_b.tot_w,), dtype=np.uint32)
        na, nb = 17, 35
        packed = pack_coalesced_flat_pub_u32([(fa, l_a, na), (fb, l_b, nb)], l_d)
        assert packed.shape == (l_d.tot_w,) and packed.dtype == np.uint32
        np.testing.assert_array_equal(
            packed[l_d.s_tok : l_d.s_tok + na * 2496], fa[l_a.s_tok : l_a.s_tok + na * 2496]
        )
        np.testing.assert_array_equal(
            packed[l_d.s_tok + na * 2496 : l_d.s_tok + (na + nb) * 2496],
            fb[l_b.s_tok : l_b.s_tok + nb * 2496],
        )
        if l_d.s_ext >= 0:
            np.testing.assert_array_equal(
                packed[l_d.s_ext : l_d.s_ext + na * 312], fa[l_a.s_ext : l_a.s_ext + na * 312]
            )
            np.testing.assert_array_equal(
                packed[l_d.s_ext + na * 312 : l_d.s_ext + (na + nb) * 312],
                fb[l_b.s_ext : l_b.s_ext + nb * 312],
            )
        if l_d.s_cf >= 0:
            np.testing.assert_array_equal(
                packed[l_d.s_cf : l_d.s_cf + na * 256], fa[l_a.s_cf : l_a.s_cf + na * 256]
            )
            np.testing.assert_array_equal(
                packed[l_d.s_cf + na * 256 : l_d.s_cf + (na + nb) * 256],
                fb[l_b.s_cf : l_b.s_cf + nb * 256],
            )
        w_ev = l_d.w_ev
        np.testing.assert_array_equal(
            packed[l_d.s_ev : l_d.s_ev + na * w_ev], fa[l_a.s_ev : l_a.s_ev + na * w_ev]
        )
        np.testing.assert_array_equal(
            packed[l_d.s_ev + na * w_ev : l_d.s_ev + (na + nb) * w_ev],
            fb[l_b.s_ev : l_b.s_ev + nb * w_ev],
        )
        np.testing.assert_array_equal(
            packed[l_d.s_db : l_d.s_db + na * 128], fa[l_a.s_db : l_a.s_db + na * 128]
        )
        np.testing.assert_array_equal(
            packed[l_d.s_db + na * 128 : l_d.s_db + (na + nb) * 128],
            fb[l_b.s_db : l_b.s_db + nb * 128],
        )
        np.testing.assert_array_equal(
            packed[l_d.s_meta : l_d.s_meta + na], fa[l_a.s_meta : l_a.s_meta + na]
        )
        np.testing.assert_array_equal(
            packed[l_d.s_meta + na : l_d.s_meta + na + nb], fb[l_b.s_meta : l_b.s_meta + nb]
        )
        np.testing.assert_array_equal(
            packed[l_d.s_meta + 96 : l_d.s_meta + 96 + na],
            fa[l_a.s_meta + 24 : l_a.s_meta + 24 + na],
        )
        np.testing.assert_array_equal(
            packed[l_d.s_meta + 96 + na : l_d.s_meta + 96 + na + nb],
            fb[l_b.s_meta + 48 : l_b.s_meta + 48 + nb],
        )
        # Unused padding lanes must have zero features and legal_count == 1.
        assert bool(np.all(packed[l_d.s_meta + 96 + na + nb : l_d.s_meta + 192] == 1))
        assert bool(np.all(packed[l_d.s_tok + (na + nb) * 2496 : l_d.s_tok + 96 * 2496] == 0))
        # Defensive bounds & layout-compatibility checks (Wave-121G P2-3).
        _assert_raises(
            ValueError, "exceed source bucket", pack_coalesced_flat_pub_u32, [(fa, l_a, 25)], l_d
        )
        _assert_raises(
            ValueError,
            "exceed destination bucket",
            pack_coalesced_flat_pub_u32,
            [(fb, l_b, 48), (fb, l_b, 48), (fa, l_a, 1)],
            l_d,
        )
        other_wv = 7 if wv != 7 else 6
        l_bad = resolve_flat_pub_layout(_SlicesMext(), 24, other_wv)
        assert l_bad is not None
        _assert_raises(
            ValueError,
            "Incompatible FlatPubLayout",
            pack_coalesced_flat_pub_u32,
            [(fa, l_bad, 4)],
            l_d,
        )

    # 2) End-to-end V8SearchEngine parity: coalesced vs uncoalesced across fused compact-mode
    #    (C++-faithful act_ids=None with stale holes inside n_compacted) AND non-fused pools!
    buckets = (24, 48, 96, 128, 256, 512)
    wv_e2e = 8
    layouts = {b: resolve_flat_pub_layout(_SlicesMext(), b, wv_e2e) for b in buckets}
    pub_splits = {b: (layouts[b].s_ev, layouts[b].tot_w) for b in buckets if layouts[b] is not None}

    class _ExtPool:
        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [f"TC{i:03d}".encode() for i in range(n)], np.tile(
                np.arange(32, dtype=np.int32)[None, :], (n, 1)
            )

    class _Mext(_SlicesMext):
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            worlds = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for r in range(g):
                for k in range(K):
                    worlds[r, k, 0, 0] = (r * 37 + k * 11 + 3) % 251
            return {
                "worlds_4x37": worlds,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _SoaCompactPool:
        """Faithful C++ compact-mode BeliefSearchPool simulator using exact SoA flat_u32."""

        def __init__(self, *, fused: bool) -> None:
            self.num_slots = 6
            self.slots: list[dict[str, Any]] = [{} for _ in range(6)]
            self._fused = fused

        def _pack_rows(self, st: dict[str, Any], orig_ids: np.ndarray, b: int) -> np.ndarray:
            lay = layouts[b]
            assert lay is not None
            buf = np.zeros((lay.tot_w,), dtype=np.uint32)
            n = int(orig_ids.size)
            for i in range(n):
                o = int(orig_ids[i])
                sig = (
                    int(st["lane_kw"][o]) * 29
                    + int(st["lane_root"][o]) * 13
                    + int(st["lane_cand"][o]) * 5
                    + int(st["ply"]) * 7
                    + 1
                )
                buf[lay.s_tok + i * 2496] = np.uint32(sig & 0xFFFF)
                if lay.s_ext >= 0:
                    buf[lay.s_ext + i * 312] = np.uint32((sig * 3) & 0xFFFF)
                buf[lay.s_ev + i * lay.w_ev] = np.uint32(sig)
                buf[lay.s_db + i * 128] = np.uint32((sig ^ 0xA5A5) & 0xFFFFFFFF)
                buf[lay.s_meta + i] = np.uint32((sig % 17) + 1)
                buf[lay.s_meta + b + i] = np.uint32((sig % 5) + 2)
            if n < b:
                buf[lay.s_meta + b + n : lay.s_meta + 2 * b] = np.uint32(1)
            return buf

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb: list[bytes],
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
            # Decay smoothly from >64 -> <=64 -> <=24 -> 0 (plus a few open leaves at max_ply=10!).
            m = (lane_kw * 3 + lane_root + lane_cand) % 12
            latch_at = np.where(
                m < 5,
                1,
                np.where(m < 8, 2, np.where(m < 10, 5, np.where(m == 10, 8, 12))),
            ).astype(np.int32)
            init_b = int(kw["active_bucket"])
            self.slots[sid] = {
                "active": np.ones((n_l,), dtype=np.uint8),
                "latched": np.zeros((n_l,), dtype=np.uint8),
                "leaf_util": np.zeros((n_l,), dtype=np.float32),
                "acc": np.zeros((n_l,), dtype=np.float64),
                "lane_sig": lane_sig,
                "lane_kw": lane_kw,
                "lane_root": lane_root,
                "lane_cand": lane_cand,
                "latch_at": latch_at,
                "cur_bucket": init_b,
                "orig_map": np.arange(n_l, dtype=np.int32),
                "n_comp": n_l,
                "ply": 0,
            }
            return n_l

        def pack_slot_flat_pub_u32(self, sid: int, bucket: int) -> np.ndarray:
            st = self.slots[sid]
            return self._pack_rows(st, st["orig_map"][: int(st["n_comp"])], bucket)

        def pack_slot_flat_pub_indexed_u32(
            self, sid: int, lane_ids: np.ndarray, bucket: int
        ) -> np.ndarray:
            return self._pack_rows(self.slots[sid], lane_ids, bucket)

        def _step_core(self, sid: int, acts: np.ndarray) -> int:
            st = self.slots[sid]
            n_comp = int(st["n_comp"])
            assert int(acts.shape[0]) >= n_comp
            st["ply"] += 1
            ply = int(st["ply"])
            for pub_i in range(n_comp):
                o = int(st["orig_map"][pub_i])
                if st["active"][o] == 0:
                    continue
                c_bonus = (
                    0.40 if st["lane_cand"][o] == 2 else (0.18 if st["lane_cand"][o] == 1 else 0.0)
                )
                st["acc"][o] += (
                    c_bonus + 0.001 * float(st["lane_sig"][o]) + 0.01 * float(acts[pub_i])
                )
                if int(st["latch_at"][o]) <= ply:
                    st["active"][o] = 0
                    st["latched"][o] = 1
                    st["leaf_util"][o] = np.float32(st["acc"][o])
            return int(np.sum(st["active"] > 0))

        def step_wave(self, sid: int, acts: np.ndarray, **_kw: Any) -> int:
            return self._step_core(sid, acts)

        def eval_open_leaves_vgrp(self, sid: int, payoff: Any = None) -> int:
            del payoff
            st = self.slots[sid]
            op = st["active"] > 0
            st["leaf_util"][op] = st["acc"][op].astype(np.float32)
            return int(np.sum(op))

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    class _SoaFusedPool(_SoaCompactPool):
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
            n_act = self._step_core(sid, acts)
            if n_act <= 0:
                return (0, 0, None, None)
            st = self.slots[sid]
            b_s = pick_bucket(n_act, tuple(buckets))
            if b_s != int(st["cur_bucket"]):
                # Mirror exact C++ compaction: shrink orig_map/n_comp ONLY on bucket transition!
                surv_orig = np.array(
                    [
                        int(st["orig_map"][i])
                        for i in range(int(st["n_comp"]))
                        if st["active"][int(st["orig_map"][i])] > 0
                    ],
                    dtype=np.int32,
                )
                st["orig_map"] = surv_orig
                st["n_comp"] = int(surv_orig.size)
                st["cur_bucket"] = b_s
            flat = self._pack_rows(st, st["orig_map"][: int(st["n_comp"])], b_s)
            return (n_act, b_s, None, flat)

    def _make_soa_jit(m_id: int, call_cnt: list[int]) -> dict[int, Any]:
        jmap: dict[int, Any] = {}
        for b in buckets:
            lay = layouts[b]
            assert lay is not None

            def _fn(_p: Any, flat_u32: np.ndarray, _lay: Any = lay, _b: int = b) -> np.ndarray:
                call_cnt[0] += 1
                tok0 = flat_u32[_lay.s_tok : _lay.s_tok + _b * 2496 : 2496].astype(np.int64)
                ext0 = (
                    flat_u32[_lay.s_ext : _lay.s_ext + _b * 312 : 312].astype(np.int64)
                    if _lay.s_ext >= 0
                    else np.zeros((_b,), dtype=np.int64)
                )
                ev0 = flat_u32[_lay.s_ev : _lay.s_ev + _b * _lay.w_ev : _lay.w_ev].astype(np.int64)
                db0 = flat_u32[_lay.s_db : _lay.s_db + _b * 128 : 128].astype(np.int64)
                el = flat_u32[_lay.s_meta : _lay.s_meta + _b].astype(np.int64)
                lc = flat_u32[_lay.s_meta + _b : _lay.s_meta + 2 * _b].astype(np.int64)
                h = (
                    tok0 * 3 + ext0 * 5 + ev0 * 7 + (db0 & 0xFF) + el * 11 + m_id * 13
                ) % np.maximum(lc, 1)
                return h.astype(np.int32)

            jmap[b] = _fn
        return jmap

    n_roots = 12
    lg = np.full((n_roots, 32), -9.0, dtype=np.float32)
    lg[:, :4] = np.array([1.2, 1.0, 0.9, 0.7], dtype=np.float32)
    prep = {
        "n_hero": n_roots,
        "hero_tok_pad128_u16": np.zeros((n_roots, 39, 128), dtype=np.uint16),
        "hero_events_u32": np.zeros((n_roots, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_roots,), dtype=np.int32),
        "hero_desc_bk": np.zeros((n_roots, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.full((n_roots,), 4, dtype=np.int32),
    }

    def _run_case(
        enable_coal: bool, *, fused_mode: bool, r_ckpts: str, n_mod: int
    ) -> tuple[np.ndarray, list[np.ndarray], dict[str, Any], int, int, int]:
        calls = [0]
        captured_q: list[np.ndarray] = []
        cfg = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            rollout_ckpts=r_ckpts,
            wire_version=wv_e2e,
            k_worlds=32,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            max_rollout_ply=10,
            seq_halving=True,
        )
        pool: Any = _SoaFusedPool(fused=True) if fused_mode else _SoaCompactPool(fused=False)
        eng = V8SearchEngine(
            cfg=cfg,
            mext=_Mext(),
            eval_pool=_ExtPool(),
            sp=pool,
            root_actor_fn=lambda *_a: {
                "action_logits": lg,
                "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=tuple(f"p{i}" for i in range(n_mod)),
            portfolio_rollout_jits=tuple(_make_soa_jit(i, calls) for i in range(n_mod)),
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=160,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
        )
        eng._enable_tail_coalesce = enable_coal
        orig_sched = eng._run_wave_scheduler

        def _spy_sched(*a: Any, **kw: Any) -> None:
            orig_sched(*a, **kw)
            q_arg = a[6] if len(a) > 6 else kw["q_acc"]
            captured_q.clear()
            captured_q.extend(arr.copy() for arr in q_arg)

        eng._run_wave_scheduler = _spy_sched  # type: ignore[method-assign]
        act = eng.select_cohort_actions(0, prep)
        return (
            act,
            captured_q,
            eng.telemetry.to_dict(),
            calls[0],
            eng._tail_coalesced_launches,
            eng._tail_coalesced_slots_saved,
        )

    for fused_mode, r_ckpts, n_mod in (
        (True, "", 1),
        (True, "m0.st,m1.st", 2),
        (False, "", 1),
    ):
        act_on, q_on, td_on, calls_on, c_launches, c_saved = _run_case(
            True, fused_mode=fused_mode, r_ckpts=r_ckpts, n_mod=n_mod
        )
        act_off, q_off, td_off, calls_off, _, _ = _run_case(
            False, fused_mode=fused_mode, r_ckpts=r_ckpts, n_mod=n_mod
        )
        assert c_launches > 0 and c_saved > 0
        assert calls_on == calls_off - c_saved and calls_on < calls_off
        np.testing.assert_array_equal(act_on, act_off)
        assert td_on["search_overrides"] > 0
        assert len(q_on) == len(q_off) == n_roots
        for qa, qb in zip(q_on, q_off):
            np.testing.assert_array_equal(qa, qb)
        for k_int in ("search_overrides", "latched_lanes", "total_lanes", "open_leaf_vgrp_evals"):
            assert td_on[k_int] == td_off[k_int], f"{k_int}: {td_on[k_int]} != {td_off[k_int]}"
        for k_f in ("crn_se", "jensen_gap", "ess_ratio", "latch_frac"):
            assert td_on[k_f] == td_off[k_f], f"{k_f}: {td_on[k_f]} != {td_off[k_f]}"
