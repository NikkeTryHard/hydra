from __future__ import annotations

from ._common import (
    Any,
    V8SearchConfig,
    V8SearchEngine,
    _mock_soa_flat_part_slices,
    np,
    pack_coalesced_flat_pub_u32,
    patch,
    pick_bucket,
    resolve_flat_pub_layout,
)
from ._helpers_wave148e_fused import _wave148e_fused_sections3_5


def test_wave148e_fused_group_step_cpp_coalesce_and_dead_work_parity() -> None:
    """Verify Wave-148E-Py: fused-group C++ step, C++ tail coalesce, ply-0 min_bucket, & dead-work kills."""
    buckets = (24, 48, 96, 128, 256)
    wv = 8

    class _SlicesMext:
        @staticmethod
        def flat_part_slices(
            b: int, b_min: int = 0, wire_version: int = 6
        ) -> dict[str, tuple[int, int]]:
            return _mock_soa_flat_part_slices(b, b_min, wire_version)

        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            worlds = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for r in range(g):
                for k in range(K):
                    worlds[r, k, 0, 0] = (r * 37 + k * 19 + 5) % 251
            return {
                "worlds_4x37": worlds,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    layouts = {b: resolve_flat_pub_layout(_SlicesMext(), b, wv) for b in buckets}
    pub_splits = {b: (layouts[b].s_ev, layouts[b].tot_w) for b in buckets if layouts[b] is not None}

    class _ExtPool:
        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [f"W148E_{i:03d}".encode() for i in range(n)], np.tile(
                np.arange(32, dtype=np.int32)[None, :], (n, 1)
            )

    class _BaseCompactPool:
        """Faithful 9-slot compact-mode BeliefSearchPool simulator (legacy path)."""

        def __init__(self) -> None:
            self.num_slots = 9
            self.slots: list[dict[str, Any]] = [{} for _ in range(9)]
            self._flat_pub: list[dict[int, np.ndarray]] = [{} for _ in range(9)]
            self._bucket_cache: list[dict[int, np.ndarray]] = [{} for _ in range(9)]
            self._cfg_buckets: tuple[int, ...] = ()

        def configure_step_defaults(self, bkts: Any, payoff: Any = None) -> None:
            del payoff
            self._cfg_buckets = tuple(int(b) for b in bkts)

        def _get_buf(self, sid: int, b: int, *, compact: bool) -> np.ndarray:
            lay = layouts[b]
            assert lay is not None
            store = self._bucket_cache[sid] if compact else self._flat_pub[sid]
            buf = store.get(b)
            if buf is None:
                buf = np.zeros((lay.tot_w,), dtype=np.uint32)
                store[b] = buf
            return buf

        def _write_rows(self, sid: int, st: dict[str, Any], b: int, *, compact: bool) -> np.ndarray:
            lay = layouts[b]
            assert lay is not None
            buf = self._get_buf(sid, b, compact=compact)
            buf.fill(0)
            n = int(st["n_comp"])
            orig_ids = st["orig_map"][:n]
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
            st["cur_buf"] = buf
            st["cur_b"] = b
            return buf

        def _load_impl(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            *,
            min_bucket: int = 0,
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
            lane_rl = np.empty((n_l,), dtype=np.int32)
            for p_i in range(n_p):
                rl = int(pair_root_local[p_i])
                sl = slice(p_i * k_w, (p_i + 1) * k_w)
                lane_sig[sl] = w_arr[rl, :, 0, 0].astype(np.int32)
                lane_kw[sl] = src_kw[rl]
                lane_root[sl] = (copy_idx[rl] >> 18) & 0xFFF
                lane_cand[sl] = int(pair_cand_act_id[p_i])
                lane_rl[sl] = rl
            # Deliberately stagger latch depths across models so buckets diverge without locking!
            m_tag = int(lane_kw[0] % 3) if n_l > 0 else 0
            tgt_ply = np.where(
                m_tag == 0,
                1 + ((lane_kw + lane_root) % 3),
                np.where(m_tag == 1, 2 + ((lane_kw + lane_cand) % 3), 3 + (lane_root % 3)),
            ).astype(np.int32)
            eff_b = max(int(kw.get("active_bucket", pick_bucket(n_l, buckets))), int(min_bucket))
            st: dict[str, Any] = {
                "active": np.ones((n_l,), dtype=np.uint8),
                "latched": np.zeros((n_l,), dtype=np.uint8),
                "leaf_util": np.zeros((n_l,), dtype=np.float32),
                "n_lanes": n_l,
                "n_comp": n_l,
                "orig_map": np.arange(n_l, dtype=np.int32),
                "lane_sig": lane_sig,
                "lane_kw": lane_kw,
                "lane_root": lane_root,
                "lane_cand": lane_cand,
                "lane_rl": lane_rl,
                "n_roots": len(sb_w),
                "done_roots_emitted": set(),
                "newly_done": [],
                "tgt_ply": tgt_ply,
                "act_acc": np.zeros((n_l,), dtype=np.int64),
                "ply": 0,
                "cur_b": eff_b,
            }
            self.slots[sid] = st
            self._write_rows(sid, st, eff_b, compact=False)
            return n_l

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            return self._load_impl(sid, sb_w, w_arr, pair_root_local, pair_cand_act_id, **kw)

        def pack_slot_flat_pub_u32(self, sid: int, bucket: int) -> np.ndarray:
            st = self.slots[sid]
            if int(bucket) == int(st["cur_b"]):
                return st["cur_buf"]
            return self._write_rows(sid, st, int(bucket), compact=True)

        def pop_finished_roots(self, sid: int) -> np.ndarray:
            st = self.slots[sid]
            out = np.asarray(st["newly_done"], dtype=np.int32)
            st["newly_done"] = []
            return out

        def _advance_slot_only(self, sid: int, acts: np.ndarray) -> tuple[int, int]:
            st = self.slots[sid]
            n_comp = int(st["n_comp"])
            st["ply"] += 1
            ply = int(st["ply"])
            for i in range(n_comp):
                o = int(st["orig_map"][i])
                if st["active"][o] == 0:
                    continue
                st["act_acc"][o] += int(acts[i]) * (ply + 1)
                if ply >= int(st["tgt_ply"][o]):
                    st["active"][o] = 0
                    st["latched"][o] = 1
                    st["leaf_util"][o] = np.float32(
                        0.05 * int(st["lane_cand"][o])
                        + 0.001 * float(st["act_acc"][o] % 97)
                        + 0.002 * float(st["lane_sig"][o] % 31)
                    )
            n_act = int(np.sum(st["active"] > 0))
            n_new_done = 0
            for rl in range(int(st["n_roots"])):
                if rl in st["done_roots_emitted"]:
                    continue
                if not bool(np.any(st["active"][st["lane_rl"] == rl] > 0)):
                    st["done_roots_emitted"].add(rl)
                    st["newly_done"].append(rl)
                    n_new_done += 1
            return n_act, n_new_done

        def _pack_slot_after_advance(self, sid: int, n_act: int, target_b: int) -> int:
            st = self.slots[sid]
            if n_act <= 0:
                return 0
            prev_b = int(st["cur_b"])
            if target_b != prev_b:
                act_orig = np.flatnonzero(st["active"] > 0).astype(np.int32)
                st["orig_map"] = act_orig
                st["n_comp"] = int(act_orig.size)
                self._write_rows(sid, st, target_b, compact=True)
            else:
                self._write_rows(
                    sid, st, prev_b, compact=(st["cur_buf"] is self._bucket_cache[sid].get(prev_b))
                )
            return target_b

        def step_wave_and_pack_pub_fast(
            self,
            sid: int,
            acts: np.ndarray,
            compact_mode: bool = True,
            actions_are_cand_idx: bool = True,
            auto_step_forced: bool = True,
            return_done_roots: bool = False,
        ) -> tuple[int, ...]:
            del compact_mode, actions_are_cand_idx, auto_step_forced
            n_act, n_done = self._advance_slot_only(sid, acts)
            b_next = pick_bucket(n_act, self._cfg_buckets) if n_act > 0 else 0
            b_out = self._pack_slot_after_advance(sid, n_act, b_next)
            return (n_act, b_out, n_done) if return_done_roots else (n_act, b_out)

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    class _Hit1Pool(_BaseCompactPool):
        """Extended mock implementing Wave-145D Hit #1 methods."""

        def __init__(self) -> None:
            super().__init__()
            self.min_bucket_seen: list[int] = []
            self.fused_group_calls = 0
            self.coalesce_calls = 0
            self._coal_cache: dict[int, np.ndarray] = {}

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            *,
            min_bucket: int = 0,
            **kw: Any,
        ) -> int:
            self.min_bucket_seen.append(int(min_bucket))
            return self._load_impl(
                sid, sb_w, w_arr, pair_root_local, pair_cand_act_id, min_bucket=min_bucket, **kw
            )

        def step_fused_group_and_pack_pub_fast(
            self,
            slot_ids: Any,
            actions_2d: np.ndarray,
            actions_are_cand_idx: bool = True,
            auto_step_forced: bool = True,
            lock_unified_bucket: bool = True,
        ) -> dict[str, Any]:
            del actions_are_cand_idx, auto_step_forced
            self.fused_group_calls += 1
            sids = [int(s) for s in slot_ids]
            assert 1 <= len(sids) <= 3
            assert (
                actions_2d.ndim == 2
                and actions_2d.dtype == np.int32
                and actions_2d.flags.c_contiguous
            )
            n_acts: list[int] = []
            n_dones: list[int] = []
            raw_bs: list[int] = []
            for k, sid in enumerate(sids):
                na, nd = self._advance_slot_only(sid, actions_2d[k])
                n_acts.append(na)
                n_dones.append(nd)
                raw_bs.append(pick_bucket(na, self._cfg_buckets) if na > 0 else 0)
            fused_b = max(raw_bs) if any(na > 0 for na in n_acts) else 0
            fused_ok = bool(lock_unified_bucket and fused_b > 0 and all(na > 0 for na in n_acts))
            slot_bs: list[int] = []
            for sid, na, rb in zip(sids, n_acts, raw_bs):
                tgt_b = fused_b if (fused_ok and na > 0) else rb
                slot_bs.append(self._pack_slot_after_advance(sid, na, tgt_b))
            return {
                "n_active": n_acts,
                "slot_bucket": slot_bs,
                "n_newly_done_roots": n_dones,
                "fused_bucket": fused_b,
                "fused_ok": fused_ok,
            }

        def coalesce_slots_flat_pub_u32(self, slot_ids: Any, dst_bucket: int) -> np.ndarray:
            self.coalesce_calls += 1
            dst_lay = layouts[int(dst_bucket)]
            assert dst_lay is not None
            items = []
            for sid in slot_ids:
                st = self.slots[int(sid)]
                src_lay = layouts[int(st["cur_b"])]
                assert src_lay is not None
                items.append((st["cur_buf"], src_lay, int(st["n_comp"])))
            packed = pack_coalesced_flat_pub_u32(items, dst_lay)
            buf = self._coal_cache.get(int(dst_bucket))
            if buf is None or buf.size != packed.size:
                buf = np.empty_like(packed)
                self._coal_cache[int(dst_bucket)] = buf
            buf[:] = packed
            return buf

    def _eval_flat_det(flat_u32: np.ndarray, b_i: int, m_tag: int) -> np.ndarray:
        lay = layouts[b_i]
        assert lay is not None
        tok0 = flat_u32[lay.s_tok : lay.s_tok + b_i * 2496 : 2496].astype(np.int64)
        ev0 = flat_u32[lay.s_ev : lay.s_ev + b_i * lay.w_ev : lay.w_ev].astype(np.int64)
        lc = flat_u32[lay.s_meta + b_i : lay.s_meta + 2 * b_i].astype(np.int64)
        return ((tok0 + ev0 + m_tag * 7) % np.maximum(lc, 1)).astype(np.int32)

    def _mk_single_jits(m_tag: int) -> dict[int, Any]:
        return {b: (lambda _p, fl, _b=b, _m=m_tag: _eval_flat_det(fl, _b, _m)) for b in buckets}

    def _mk_bound_jits(m_tag: int) -> dict[int, Any]:
        return {b: (lambda fl, _b=b, _m=m_tag: _eval_flat_det(fl, _b, _m)) for b in buckets}

    fused_jits_mock = {
        b: (
            lambda f0, f1, f2, _b=b: np.stack(
                [_eval_flat_det(f0, _b, 0), _eval_flat_det(f1, _b, 1), _eval_flat_det(f2, _b, 2)],
                axis=0,
            )
        )
        for b in buckets
    }

    # 1) Fused P=3 group step + ply-0 min_bucket: 0 lifts & bit-exact parity vs legacy _step_slot!
    n_roots = 3
    prep_p3 = {
        "n_hero": n_roots,
        "hero_tok_pad128_u16": np.zeros((n_roots, 39, 128), dtype=np.uint16),
        "hero_events_u32": np.zeros((n_roots, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_roots,), dtype=np.int32),
        "hero_desc_bk": np.zeros((n_roots, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.full((n_roots,), 4, dtype=np.int32),
    }

    def _run_p3_case(sp_obj: Any) -> tuple[np.ndarray, V8SearchEngine]:
        cfg_c = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            rollout_ckpts="m0.st,m1.st,m2.st",
            wire_version=wv,
            k_worlds=32,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            seq_halving=True,
            max_rollout_ply=8,
            fuse_portfolio_waves=True,
        )
        eng = V8SearchEngine(
            cfg=cfg_c,
            mext=_SlicesMext(),
            eval_pool=_ExtPool(),
            sp=sp_obj,
            root_actor_fn=lambda *_a: {
                "action_logits": np.tile(
                    np.array([[1.1, 1.0, 0.9, 0.8] + [-9.0] * 28], dtype=np.float32),
                    (n_roots, 1),
                ),
                "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0", "p1", "p2"),
            portfolio_rollout_jits=(_mk_single_jits(0), _mk_single_jits(1), _mk_single_jits(2)),
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=256,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            num_slots=9,
            portfolio_bound_jits=(_mk_bound_jits(0), _mk_bound_jits(1), _mk_bound_jits(2)),
            fused_portfolio_jits=fused_jits_mock,
            fuse_portfolio_waves=True,
        )
        try:
            chosen = eng.select_cohort_actions(0, prep_p3)
        finally:
            eng.close()
        return chosen, eng

    sp_hit1 = _Hit1Pool()
    sp_legacy = _BaseCompactPool()
    ch_hit1, eng_hit1 = _run_p3_case(sp_hit1)
    ch_leg, eng_leg = _run_p3_case(sp_legacy)
    np.testing.assert_array_equal(ch_hit1, ch_leg)
    assert eng_hit1._fused_group_step_calls > 0
    assert eng_hit1._fused_group_step_calls == sp_hit1.fused_group_calls
    assert eng_hit1._lift_flat_calls == 0
    assert any(mb > 0 for mb in sp_hit1.min_bucket_seen)
    assert eng_hit1.telemetry.to_dict() == eng_leg.telemetry.to_dict()

    # 2) Tail coalescing uses zero-malloc C++ `coalesce_slots_flat_pub_u32` (0 Python pack calls!).
    def _run_p1_coalesce(sp_obj: Any, *, forbid_py_pack: bool) -> tuple[np.ndarray, V8SearchEngine]:
        cfg_1 = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            wire_version=wv,
            k_worlds=16,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            seq_halving=False,
            max_rollout_ply=8,
            fuse_portfolio_waves=False,
        )
        eng = V8SearchEngine(
            cfg=cfg_1,
            mext=_SlicesMext(),
            eval_pool=_ExtPool(),
            sp=sp_obj,
            root_actor_fn=lambda *_a: {
                "action_logits": np.tile(
                    np.array([[1.1, 1.0, 0.9, 0.8] + [-9.0] * 28], dtype=np.float32),
                    (n_roots, 1),
                ),
                "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=(_mk_single_jits(0),),
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=96,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            num_slots=6,
            portfolio_bound_jits=(_mk_bound_jits(0),),
            fuse_portfolio_waves=False,
        )
        try:
            if forbid_py_pack:
                with patch(
                    "hydra3_v8.search_v8_tpu.pack_coalesced_flat_pub_u32",
                    side_effect=AssertionError("Python pack_coalesced_flat_pub_u32 must not run"),
                ):
                    chosen = eng.select_cohort_actions(0, prep_p3)
            else:
                chosen = eng.select_cohort_actions(0, prep_p3)
        finally:
            eng.close()
        return chosen, eng

    sp_c1 = _Hit1Pool()
    sp_c0 = _BaseCompactPool()
    ch_c1, eng_c1 = _run_p1_coalesce(sp_c1, forbid_py_pack=True)
    ch_c0, eng_c0 = _run_p1_coalesce(sp_c0, forbid_py_pack=False)
    np.testing.assert_array_equal(ch_c1, ch_c0)
    assert eng_c1._cpp_coalesce_calls > 0 and eng_c1._cpp_coalesce_calls == sp_c1.coalesce_calls
    assert eng_c1._tail_coalesced_launches == eng_c0._tail_coalesced_launches > 0

    _wave148e_fused_sections3_5(
        _BaseCompactPool,
        _ExtPool,
        _SlicesMext,
    )
