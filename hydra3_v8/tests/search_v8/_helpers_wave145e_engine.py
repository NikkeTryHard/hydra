from __future__ import annotations

from ._common import (
    Any,
    V8SearchConfig,
    V8SearchEngine,
    _assert_raises,
    _mock_soa_flat_part_slices,
    build_bound_rollout_bucket_jits,
    build_fused_portfolio_rollout_jits,
    build_rollout_bucket_jits,
    np,
    pick_bucket,
    resolve_flat_pub_layout,
)


def _wave145e_sections8_9(
    _DualMext: Any,
    _make_synthetic_packed_and_unpacked_twins: Any,
    _mock_flat_part_slices_packed_end: Any,
    _mock_flat_pub_slices_packed: Any,
    cfg_v6: Any,
    cfg_v8: Any,
    init_model_params: Any,
    jax: Any,
    pack_eval_infer_params: Any,
    rng: Any,
    sh: Any,
) -> None:
    # 8) End-to-end V8SearchEngine parity: packed_tok_pub=True + P=3 fused super-wave (with
    #    bucket drop & packed _lift_flat_to_bucket) vs packed_tok_pub=False!
    e2e_buckets = (4, 8)
    e2e_cfg_m = (cfg_v8, cfg_v6, cfg_v8)
    e2e_infs = tuple(
        pack_eval_infer_params(jax.device_put(init_model_params(c, seed=1459 + idx), sh), c, None)
        for idx, c in enumerate(e2e_cfg_m)
    )
    e2e_twins_by_key: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
    for m_k in range(3):
        for ply_k in range(2):
            for b_k in e2e_buckets:
                tp, tu, *_ = _make_synthetic_packed_and_unpacked_twins(rng, b_k, 8)
                e2e_twins_by_key[(m_k, ply_k, b_k)] = (tp, tu)

    class _E2EExtPool:
        def get_hero_state_bytes_and_actions(
            self, _c: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            n = int(slots.size)
            return [b"PK_E2E_STATE_000" for _ in range(n)], np.tile(
                np.arange(32, dtype=np.int32)[None, :], (n, 1)
            )

    class _E2EMext(_DualMext):
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _E2ESearchPool:
        def __init__(self, *, packed: bool) -> None:
            self.num_slots = 6
            self.packed = packed
            self.slots: list[dict[str, Any]] = [{} for _ in range(6)]
            self._buckets: tuple[int, ...] = ()

        def flat_pub_slices(self, bucket: int) -> dict[str, Any]:
            if self.packed:
                return _mock_flat_pub_slices_packed(bucket, 8)
            return _mock_soa_flat_part_slices(bucket, 0, 8)

        def configure_step_defaults(self, buckets: Any, payoff: Any = None) -> None:
            del payoff
            self._buckets = tuple(int(b) for b in buckets)

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            del pair_root_local
            k_w = int(w_arr.shape[1])
            n_l = int(pair_cand_act_id.size) * k_w
            src_kw = np.asarray(kw["src_kw"], dtype=np.int32)
            m_tag = int(src_kw[0, 0] % 3) if src_kw.size > 0 else 0
            self.slots[sid] = {
                "active": np.ones((n_l,), dtype=np.uint8),
                "latched": np.zeros((n_l,), dtype=np.uint8),
                "leaf_util": np.zeros((n_l,), dtype=np.float32),
                "act_ids": np.repeat(pair_cand_act_id, k_w),
                "m_tag": m_tag,
                "ply": 0,
                "n_lanes": n_l,
                "sum_acts": np.zeros((n_l,), dtype=np.int32),
            }
            return n_l

        def pack_slot_flat_pub_u32(self, sid: int, bucket: int) -> np.ndarray:
            st = self.slots[sid]
            tp, tu = e2e_twins_by_key[(int(st["m_tag"]), int(st["ply"]), int(bucket))]
            return tp if self.packed else tu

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
            st = self.slots[sid]
            n_l = int(st["n_lanes"])
            active_idx = np.flatnonzero(st["active"] > 0)
            st["sum_acts"][active_idx] += np.asarray(acts[: int(active_idx.size)], dtype=np.int32)
            st["ply"] += 1
            if st["ply"] == 1:
                # Stagger model 0 to drop from bucket 8 -> bucket 4 while models 1,2 stay at 8
                # so P=3 fused super-wave exercises packed `_lift_flat_to_bucket`!
                if int(st["m_tag"]) == 0 and n_l > 4:
                    st["active"][4:] = 0
                    st["latched"][4:] = 1
                    st["leaf_util"][4:] = 0.1 * st["act_ids"][4:].astype(np.float32) + 0.01 * st[
                        "sum_acts"
                    ][4:].astype(np.float32)
                n_act = int(np.sum(st["active"] > 0))
                b_next = pick_bucket(n_act, self._buckets)
                return (n_act, b_next, 0) if return_done_roots else (n_act, b_next)
            rem = st["active"] > 0
            st["active"][rem] = 0
            st["latched"][rem] = 1
            st["leaf_util"][rem] = 0.25 * st["act_ids"][rem].astype(np.float32) + 0.01 * st[
                "sum_acts"
            ][rem].astype(np.float32)
            return (0, 0, 1) if return_done_roots else (0, 0)

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    def _run_e2e_p3(packed_flag: bool) -> tuple[np.ndarray, int]:
        sp_e2e = _E2ESearchPool(packed=packed_flag)
        jits_e2e = tuple(
            build_rollout_bucket_jits(
                _E2EMext(), c, {}, e2e_buckets, 8, packed_tok_pub=packed_flag, sp=sp_e2e
            )
            for c in e2e_cfg_m
        )
        splits_e2e = jits_e2e[0][1]
        bnd_e2e = tuple(
            build_bound_rollout_bucket_jits(
                _E2EMext(), c, {}, inf, e2e_buckets, 8, packed_tok_pub=packed_flag, sp=sp_e2e
            )[0]
            for c, inf in zip(e2e_cfg_m, e2e_infs)
        )
        fused_e2e = build_fused_portfolio_rollout_jits(
            _E2EMext(),
            e2e_cfg_m,
            ({}, {}, {}),
            e2e_infs,
            e2e_buckets,
            8,
            packed_tok_pub=packed_flag,
            sp=sp_e2e,
        )
        cfg_e2e = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            rollout_ckpts="a.st,b.st,c.st",
            wire_version=8,
            k_worlds=12,
            shortlist_m=2,
            tau=0.025,
            margin_thr=2.0,
            max_rollout_ply=4,
            fuse_portfolio_waves=True,
            packed_tok_pub=packed_flag,
        )
        eng = V8SearchEngine(
            cfg=cfg_e2e,
            mext=_E2EMext(),
            eval_pool=_E2EExtPool(),
            sp=sp_e2e,
            root_actor_fn=lambda *_a: {
                "action_logits": np.array([[1.2, 1.0] + [-9.0] * 30], dtype=np.float32),
                "b1_probs": np.full((1, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((1, 3, 34), 0.1, dtype=np.float32),
            },
            portfolio_infer_params=e2e_infs,
            portfolio_rollout_jits=tuple(j for j, _ in jits_e2e),
            pub_splits=splits_e2e,
            rollout_buckets=e2e_buckets,
            wave_cap=8,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
            num_slots=6,
            portfolio_bound_jits=bnd_e2e,
            fused_portfolio_jits=fused_e2e,
            fuse_portfolio_waves=True,
            packed_tok_pub=packed_flag,
        )
        prep_e2e = {
            "n_hero": 1,
            "hero_tok_pad128_u16": np.zeros((1, 39, 128), dtype=np.uint16),
            "hero_events_u32": np.zeros((1, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((1,), dtype=np.int32),
            "hero_desc_bk": np.zeros((1, 32, 16), dtype=np.int8),
            "hero_legal_counts": np.array([2], dtype=np.int32),
        }
        try:
            return eng.select_cohort_actions(0, prep_e2e), eng._fused_portfolio_launches
        finally:
            eng.close()

    ch_packed, fl_packed = _run_e2e_p3(True)
    ch_unpacked, fl_unpacked = _run_e2e_p3(False)
    np.testing.assert_array_equal(ch_packed, ch_unpacked)
    assert fl_packed >= 2 and fl_packed == fl_unpacked

    # 9) Wave-136A fail-closed mismatch guards: sp.packed_tok_pub, sp.wire_version,
    #    unpacked sp.flat_pub_slices, missing tok_ext/cand_feat, and no-wv fallback on wv=8.
    class _MismatchSP:
        def __init__(
            self,
            *,
            packed_attr: bool | None = None,
            wv_attr: int | None = None,
            slices_fn: Any = None,
        ) -> None:
            if packed_attr is not None:
                self.packed_tok_pub = packed_attr
            if wv_attr is not None:
                self.wire_version = wv_attr
            if slices_fn is not None:
                self.flat_pub_slices = slices_fn

    _assert_raises(
        ValueError,
        "packed_tok_pub",
        build_rollout_bucket_jits,
        _DualMext(),
        cfg_v8,
        {},
        (6,),
        8,
        packed_tok_pub=True,
        sp=_MismatchSP(packed_attr=False),
    )
    _assert_raises(
        ValueError,
        "packed_tok_pub",
        build_rollout_bucket_jits,
        _DualMext(),
        cfg_v8,
        {},
        (6,),
        8,
        packed_tok_pub=False,
        sp=_MismatchSP(packed_attr=True),
    )
    _assert_raises(
        ValueError,
        "returned unpacked layout",
        build_rollout_bucket_jits,
        _DualMext(),
        cfg_v8,
        {},
        (6,),
        8,
        packed_tok_pub=True,
        sp=_MismatchSP(slices_fn=lambda b: _mock_soa_flat_part_slices(b, 0, 8)),
    )
    _assert_raises(
        ValueError,
        "wire_version",
        build_rollout_bucket_jits,
        _DualMext(),
        cfg_v8,
        {},
        (6,),
        8,
        packed_tok_pub=True,
        sp=_MismatchSP(packed_attr=True, wv_attr=6),
    )
    _assert_raises(
        ValueError,
        "wire_version",
        resolve_flat_pub_layout,
        _DualMext(),
        6,
        8,
        packed_tok_pub=True,
        sp=_MismatchSP(packed_attr=True, wv_attr=6),
    )
    _assert_raises(
        ValueError,
        "missing tok_ext",
        build_rollout_bucket_jits,
        _DualMext(),
        cfg_v8,
        {},
        (6,),
        8,
        packed_tok_pub=True,
        sp=_MismatchSP(slices_fn=lambda b: _mock_flat_pub_slices_packed(b, 6)),
    )
    assert (
        resolve_flat_pub_layout(
            _DualMext(),
            6,
            8,
            packed_tok_pub=True,
            sp=_MismatchSP(slices_fn=lambda b: _mock_flat_pub_slices_packed(b, 6)),
        )
        is None
    )

    class _V6OnlyPackedMext:
        @staticmethod
        def flat_part_slices(
            b: int, _b_min: int = 0, packed_tok_pub: bool = False
        ) -> dict[str, Any]:
            return (
                _mock_flat_part_slices_packed_end(b, 6)
                if packed_tok_pub
                else _mock_soa_flat_part_slices(b, 0, 6)
            )

    assert resolve_flat_pub_layout(_V6OnlyPackedMext(), 6, 8, packed_tok_pub=True) is None
    assert resolve_flat_pub_layout(_V6OnlyPackedMext(), 6, 6, packed_tok_pub=True) is not None

    for eng_pk, sp_pk in ((True, False), (False, True)):
        _assert_raises(
            ValueError,
            "packed_tok_pub",
            V8SearchEngine,
            cfg=V8SearchConfig(
                cand_ckpt="a.st", opp_ckpt="b.st", wire_version=8, packed_tok_pub=eng_pk
            ),
            mext=_DualMext(),
            eval_pool=_E2EExtPool(),
            sp=_MismatchSP(packed_attr=sp_pk),
            root_actor_fn=lambda *_a: {},
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({},),
            pub_splits={},
            rollout_buckets=(),
            wave_cap=8,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            is_cpu=True,
        )
