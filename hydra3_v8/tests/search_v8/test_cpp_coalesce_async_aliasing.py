from __future__ import annotations

from ._common import (
    Any,
    V8SearchConfig,
    V8SearchEngine,
    _mock_soa_flat_part_slices,
    np,
    pack_coalesced_flat_pub_u32,
    pick_bucket,
    resolve_flat_pub_layout,
)
from ._helpers_wave148e_cpp import _wave148e_cpp_sections3


def test_wave148e_cpp_coalesce_async_aliasing_and_live_jax_parity() -> None:
    """Verify coal_busy prevents async C++ coalesce aliasing, finally awaits JAX, and live parity."""
    buckets = (32, 64, 128, 256)
    wv = 6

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
            w = np.zeros((g, K, 4, 37), dtype=np.uint8)
            for i in range(g):
                for j in range(K):
                    w[i, j, 0, j % 34] = np.uint8(1)
            return {
                "worlds_4x37": w,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    mext_s = _SlicesMext()
    layouts = {b: resolve_flat_pub_layout(mext_s, b, wv) for b in buckets}
    pub_splits = {b: (layouts[b].s_ev, layouts[b].tot_w) for b in buckets if layouts[b] is not None}

    class _ExtPool:
        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots_arr: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            del cohort
            n = int(slots_arr.size)
            sb = [bytes([(int(s) + 3) & 0xFF] * 8) for s in slots_arr.tolist()]
            aids = np.tile(np.arange(32, dtype=np.int32), (n, 1))
            return sb, aids

        def get_hero_riichi_snaps(self, cohort: int, slots_arr: np.ndarray) -> None:
            del cohort, slots_arr

    class _AliasDetectPool:
        """6-slot compact pool whose `coalesce_slots_flat_pub_u32` fails if live buffer aliases."""

        def __init__(self, *, enable_cpp_coalesce: bool, live_ids: set[int]) -> None:
            self.num_slots = 6
            self.wire_version = wv
            self.packed_tok_pub = False
            self.slots: list[dict[str, Any]] = [{} for _ in range(6)]
            self._buckets: tuple[int, ...] = buckets
            self._coal_cache: dict[int, np.ndarray] = {}
            self._enable_cpp_coalesce = bool(enable_cpp_coalesce)
            self._live_ids = live_ids
            self.coalesce_calls = 0

        def configure_step_defaults(self, bkts: Any, payoff: Any = None) -> None:
            del payoff
            self._buckets = tuple(int(x) for x in bkts)

        def _write_pub_row(
            self, buf: np.ndarray, lay: Any, b_i: int, row: int, sig: int, ply: int, lc: int
        ) -> None:
            buf[lay.s_tok + row * 2496] = np.uint32((sig * 17 + ply * 13 + 3) & 0xFFFF)
            buf[lay.s_ev + row * lay.w_ev] = np.uint32((sig * 31 + ply * 7 + 5) & 0xFFFF)
            buf[lay.s_meta + row] = np.uint32(ply + 1)
            buf[lay.s_meta + b_i + row] = np.uint32(max(lc, 1))

        def _alloc_zero_buf(self, b_i: int) -> np.ndarray:
            lay = layouts[b_i]
            assert lay is not None
            buf = np.zeros((lay.tot_w,), dtype=np.uint32)
            buf[lay.s_meta + b_i : lay.s_meta + 2 * b_i] = np.uint32(1)
            return buf

        def load_stage2_wave_ragged(
            self,
            sid: int,
            sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            k_w = int(w_arr.shape[1])
            n_p = int(pair_cand_act_id.size)
            n_l = n_p * k_w
            ab = int(kw.get("active_bucket", 0))
            b_init = ab if ab in layouts else pick_bucket(n_l, self._buckets)
            lay = layouts[b_init]
            assert lay is not None
            sigs = np.empty((n_l,), dtype=np.int32)
            for p_i in range(n_p):
                rl = int(pair_root_local[p_i])
                ca = int(pair_cand_act_id[p_i])
                sb_tag = int(sb_w[rl][0])
                for k_i in range(k_w):
                    sigs[p_i * k_w + k_i] = (
                        (sb_tag * 37 + ca * 13 + k_i * 5 + int(w_arr[rl, k_i, 0, 0])) & 0x7FFF
                    ) + 1
            buf = self._alloc_zero_buf(b_init)
            for i in range(n_l):
                self._write_pub_row(buf, lay, b_init, i, int(sigs[i]), 0, 4)
            self.slots[sid] = {
                "n_l": n_l,
                "active": np.ones((n_l,), dtype=np.uint8),
                "latched": np.zeros((n_l,), dtype=np.uint8),
                "leaf_util": np.zeros((n_l,), dtype=np.float32),
                "sigs": sigs,
                "orig_idx": np.arange(n_l, dtype=np.int32),
                "n_comp": n_l,
                "ply": 0,
                "cur_b": b_init,
                "cur_buf": buf,
                "bkt_bufs": {},
            }
            return n_l

        def pack_slot_flat_pub_u32(self, sid: int, b: int) -> np.ndarray:
            st = self.slots[sid]
            assert int(st["cur_b"]) == int(b)
            return st["cur_buf"]

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            st = self.slots[sid]
            return {
                "active": st["active"],
                "latched": st["latched"],
                "leaf_util": st["leaf_util"],
            }

        def eval_open_leaves_vgrp(self, sid: int, payoff: Any = None) -> int:
            del payoff
            st = self.slots[sid]
            act_m = st["active"] > 0
            st["leaf_util"][act_m] = np.float32(0.05) * (st["sigs"][act_m] % 11)
            return int(np.sum(act_m))

        def step_wave_and_pack_pub_fast(
            self,
            sid: int,
            acts: np.ndarray,
            compact_mode: bool = True,
            actions_are_cand_idx: bool = True,
            auto_step_forced: bool = True,
            return_done_roots: bool = False,
        ) -> tuple[int, int, int] | tuple[int, int]:
            del compact_mode, actions_are_cand_idx, auto_step_forced
            st = self.slots[sid]
            n_comp = int(st["n_comp"])
            st["ply"] += 1
            ply = int(st["ply"])
            lay_cur = layouts[int(st["cur_b"])]
            assert lay_cur is not None
            na = 0
            for i in range(n_comp):
                orig = int(st["orig_idx"][i])
                if st["active"][orig] == 0:
                    continue
                act_i = int(acts[i])
                st["sigs"][orig] = ((int(st["sigs"][orig]) * 29 + act_i * 19 + ply) & 0x7FFF) + 1
                # Drop enough lanes on ply 1 so every slot shrinks into tail-coalescing range.
                if ply >= 5 or (ply == 1 and (orig % 3 == 0)):
                    st["active"][orig] = 0
                    st["latched"][orig] = 1
                    st["leaf_util"][orig] = np.float32(
                        ((int(st["sigs"][orig]) % 97) - 48) * 0.01 + 0.03 * act_i
                    )
                else:
                    na += 1
                    self._write_pub_row(
                        st["cur_buf"], lay_cur, int(st["cur_b"]), i, int(st["sigs"][orig]), ply, 4
                    )
            if na <= 0:
                st["n_comp"] = 0
                return (0, 0, 0) if return_done_roots else (0, 0)
            b_next = pick_bucket(na, self._buckets)
            if b_next != int(st["cur_b"]):
                buf_d = st["bkt_bufs"].get(b_next)
                if buf_d is None:
                    buf_d = self._alloc_zero_buf(b_next)
                    st["bkt_bufs"][b_next] = buf_d
                else:
                    buf_d.fill(0)
                    buf_d[layouts[b_next].s_meta + b_next : layouts[b_next].s_meta + 2 * b_next] = (
                        np.uint32(1)
                    )
                lay_d = layouts[b_next]
                assert lay_d is not None
                new_orig: list[int] = []
                w_i = 0
                for i in range(n_comp):
                    orig = int(st["orig_idx"][i])
                    if st["active"][orig] != 0:
                        new_orig.append(orig)
                        self._write_pub_row(
                            buf_d, lay_d, b_next, w_i, int(st["sigs"][orig]), ply, 4
                        )
                        w_i += 1
                st["orig_idx"][:w_i] = np.asarray(new_orig, dtype=np.int32)
                st["n_comp"] = w_i
                st["cur_b"] = b_next
                st["cur_buf"] = buf_d
            return (na, b_next, 0) if return_done_roots else (na, b_next)

        def __getattr__(self, name: str) -> Any:
            if name == "coalesce_slots_flat_pub_u32" and self._enable_cpp_coalesce:
                return self._coalesce_impl
            raise AttributeError(name)

        def _coalesce_impl(self, slot_ids: Any, dst_bucket: int) -> np.ndarray:
            self.coalesce_calls += 1
            b_d = int(dst_bucket)
            buf = self._coal_cache.get(b_d)
            if buf is not None:
                assert id(buf) not in self._live_ids, (
                    f"Async aliasing bug: coalesce_slots_flat_pub_u32 overwrote live "
                    f"in-flight buffer for dst_bucket={b_d}"
                )
            dst_lay = layouts[b_d]
            assert dst_lay is not None
            items = []
            for sid in slot_ids:
                st = self.slots[int(sid)]
                src_lay = layouts[int(st["cur_b"])]
                assert src_lay is not None
                items.append((st["cur_buf"], src_lay, int(st["n_comp"])))
            packed = pack_coalesced_flat_pub_u32(items, dst_lay)
            if buf is None or buf.size != packed.size:
                buf = np.empty_like(packed)
                self._coal_cache[b_d] = buf
            buf[:] = packed
            return buf

    def _eval_flat_det(flat_u32: np.ndarray, b_i: int, m_tag: int) -> np.ndarray:
        lay = layouts[b_i]
        assert lay is not None
        tok0 = flat_u32[lay.s_tok : lay.s_tok + b_i * 2496 : 2496].astype(np.int64)
        ev0 = flat_u32[lay.s_ev : lay.s_ev + b_i * lay.w_ev : lay.w_ev].astype(np.int64)
        lc = flat_u32[lay.s_meta + b_i : lay.s_meta + 2 * b_i].astype(np.int64)
        return ((tok0 + ev0 + m_tag * 7) % np.maximum(lc, 1)).astype(np.int32)

    class _DeferredFlatArray:
        """Holds a live zero-copy ref to `flat_u32` until dequeued (`np.asarray`), mirroring async PJRT."""

        def __init__(
            self,
            flat_ref: np.ndarray,
            b_i: int,
            m_tag: int,
            live_ids: set[int],
            *,
            ready_log: list[int] | None = None,
        ) -> None:
            self._ref = flat_ref
            self._b = b_i
            self._m = m_tag
            self._live_ids = live_ids
            self._buf_id = id(flat_ref)
            self._live_ids.add(self._buf_id)
            self._ready_log = ready_log
            self._done = False

        def block_until_ready(self) -> Any:
            if self._ready_log is not None:
                self._ready_log.append(self._buf_id)
            self._live_ids.discard(self._buf_id)
            self._done = True
            return self

        def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
            del copy
            out = _eval_flat_det(self._ref, self._b, self._m)
            self._live_ids.discard(self._buf_id)
            self._done = True
            return out.astype(dtype, copy=False) if dtype is not None else out

    # 1) Deterministic mock async-aliasing test: P=2 models (fuse_portfolio_waves=False) coalesce
    #    back-to-back into the SAME `b_coal=64` while the first zero-copy unit is still in flight.
    n_roots_m = 6
    prep_m = {
        "n_hero": n_roots_m,
        "hero_tok_pad128_u16": np.zeros((n_roots_m, 39, 128), dtype=np.uint16),
        "hero_events_u32": np.zeros((n_roots_m, 72), dtype=np.uint32),
        "hero_event_lens": np.zeros((n_roots_m,), dtype=np.int32),
        "hero_desc_bk": np.zeros((n_roots_m, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.full((n_roots_m,), 4, dtype=np.int32),
    }

    def _run_alias_mock(enable_cpp_coalesce: bool) -> tuple[np.ndarray, V8SearchEngine]:
        live_ids: set[int] = set()
        sp_m = _AliasDetectPool(enable_cpp_coalesce=enable_cpp_coalesce, live_ids=live_ids)
        bound_jits = tuple(
            {
                b: (lambda fl, _b=b, _m=m_t, _li=live_ids: _DeferredFlatArray(fl, _b, _m, _li))
                for b in buckets
            }
            for m_t in range(2)
        )
        single_jits = tuple(
            {
                b: (lambda _p, fl, _b=b, _m=m_t, _li=live_ids: _DeferredFlatArray(fl, _b, _m, _li))
                for b in buckets
            }
            for m_t in range(2)
        )
        cfg_m = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            rollout_ckpts="m0.st,m1.st",
            wire_version=wv,
            k_worlds=16,
            shortlist_m=4,
            tau=0.025,
            margin_thr=2.0,
            seq_halving=False,
            max_rollout_ply=6,
            fuse_portfolio_waves=False,
        )
        eng = V8SearchEngine(
            cfg=cfg_m,
            mext=_SlicesMext(),
            eval_pool=_ExtPool(),
            sp=sp_m,
            root_actor_fn=lambda *_a: {
                "action_logits": np.tile(
                    np.array([[1.1, 1.0, 0.9, 0.8] + [-9.0] * 28], dtype=np.float32),
                    (n_roots_m, 1),
                ),
                "b1_probs": np.full((n_roots_m, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((n_roots_m, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=("p0", "p1"),
            portfolio_rollout_jits=single_jits,
            pub_splits=pub_splits,
            rollout_buckets=buckets,
            wave_cap=64,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            num_slots=6,
            portfolio_bound_jits=bound_jits,
            fuse_portfolio_waves=False,
        )
        try:
            ch = eng.select_cohort_actions(0, prep_m)
        finally:
            eng.close()
        assert not live_ids, f"deferred futures leaked without collection: {live_ids}"
        return ch, eng

    ch_cpp, eng_cpp = _run_alias_mock(True)
    ch_py, eng_py = _run_alias_mock(False)
    np.testing.assert_array_equal(ch_cpp, ch_py)
    assert eng_cpp.telemetry.to_dict() == eng_py.telemetry.to_dict()
    assert eng_cpp._cpp_coalesce_calls > 0
    assert eng_cpp._cpp_coalesce_busy_fallbacks > 0
    assert eng_cpp._tail_coalesced_launches == eng_py._tail_coalesced_launches > 0

    # 2) Exception teardown test: `_run_wave_scheduler` `finally:` calls `block_until_ready()` on
    #    remaining in-flight JAX arrays when a mid-loop error aborts stepping.
    ready_log: list[int] = []
    live_abort: set[int] = set()
    sp_abort = _AliasDetectPool(enable_cpp_coalesce=True, live_ids=live_abort)
    orig_step_fast = sp_abort.step_wave_and_pack_pub_fast
    step_cnt = [0]

    def _boom_step(*a: Any, **kw: Any) -> Any:
        step_cnt[0] += 1
        if step_cnt[0] == 2:
            raise RuntimeError("simulated mid-scheduler failure")
        return orig_step_fast(*a, **kw)

    sp_abort.step_wave_and_pack_pub_fast = _boom_step  # type: ignore[method-assign]
    bound_abort = tuple(
        {
            b: (
                lambda fl, _b=b, _m=m_t: _DeferredFlatArray(
                    fl, _b, _m, live_abort, ready_log=ready_log
                )
            )
            for b in buckets
        }
        for m_t in range(2)
    )
    single_abort = tuple(
        {
            b: (
                lambda _p, fl, _b=b, _m=m_t: _DeferredFlatArray(
                    fl, _b, _m, live_abort, ready_log=ready_log
                )
            )
            for b in buckets
        }
        for m_t in range(2)
    )
    cfg_ab = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        rollout_ckpts="m0.st,m1.st",
        wire_version=wv,
        k_worlds=16,
        shortlist_m=4,
        tau=0.025,
        margin_thr=2.0,
        seq_halving=False,
        max_rollout_ply=6,
        fuse_portfolio_waves=False,
    )
    eng_ab = V8SearchEngine(
        cfg=cfg_ab,
        mext=_SlicesMext(),
        eval_pool=_ExtPool(),
        sp=sp_abort,
        root_actor_fn=lambda *_a: {
            "action_logits": np.tile(
                np.array([[1.1, 1.0, 0.9, 0.8] + [-9.0] * 28], dtype=np.float32),
                (n_roots_m, 1),
            ),
            "b1_probs": np.full((n_roots_m, 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((n_roots_m, 3, 34), 0.1, dtype=np.float32),
        },
        portfolio_infer_params=("p0", "p1"),
        portfolio_rollout_jits=single_abort,
        pub_splits=pub_splits,
        rollout_buckets=buckets,
        wave_cap=64,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
        num_slots=6,
        portfolio_bound_jits=bound_abort,
        fuse_portfolio_waves=False,
    )
    try:
        try:
            eng_ab.select_cohort_actions(0, prep_m)
            raise AssertionError("expected RuntimeError from simulated mid-scheduler failure")
        except RuntimeError as exc:
            assert "simulated mid-scheduler failure" in str(exc)
    finally:
        eng_ab.close()
    assert len(ready_log) >= 1, "finally: must call block_until_ready() on remaining in-flight ops"
    assert not live_abort

    _wave148e_cpp_sections3()
