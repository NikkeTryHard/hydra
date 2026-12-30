from __future__ import annotations

from ._common import (
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    INFONCE_G_BUCKETS,
    KIND_DISCARD,
    Any,
    V8SearchConfig,
    V8SearchEngine,
    np,
    patch,
    score_worlds_infonce_batched,
    sys,
    types,
    warmup_v8_tpu_buckets,
)


def test_wave46a_infonce_static_indexed_gather_bit_exact_and_zero_eager_recompiles() -> None:
    """Verify Wave-46A Fix #1: static-bucket indexed InfoNCE is bit-exact with zero eager ops."""
    import jax
    import jax.numpy as jnp

    rng = np.random.default_rng(46001)
    b_hero, width, k_prop = 1024, 16, 12
    enc_np = rng.normal(0.0, 0.8, size=(b_hero, 39, width)).astype(np.float32)
    enc_full_dev = jax.device_put(jnp.asarray(enc_np, dtype=jnp.bfloat16))
    params = {
        "w_ctx": jnp.asarray(rng.normal(0.0, 0.25, size=(width,)), dtype=jnp.float32),
        "w_tile": jnp.asarray(rng.normal(0.0, 0.15, size=(4, 37)), dtype=jnp.float32),
        "w_phys": jnp.asarray(rng.normal(0.0, 0.05, size=(3, 4)), dtype=jnp.float32),
    }

    def _score_core(p: Any, e_b: Any, w_b: Any, ph_b: Any | None = None) -> Any:
        ctx = jnp.mean(e_b.astype(jnp.float32), axis=1) @ p["w_ctx"]  # [B]
        w_term = jnp.einsum("gkij,ij->gk", w_b.astype(jnp.float32), p["w_tile"])
        sc = ctx[:, None] + w_term
        if ph_b is not None:
            p_term = jnp.einsum(
                "gkij,ij->gk", (ph_b & jnp.uint32(15)).astype(jnp.float32), p["w_phys"]
            )
            sc = sc + p_term
        return sc.astype(jnp.float32)

    trace_shapes_nophys: list[tuple[int, int]] = []
    trace_shapes_phys: list[tuple[int, int]] = []

    @jax.jit
    def _ref_jit_nophys(p: Any, e_b: Any, w_b: Any) -> Any:
        return _score_core(p, e_b, w_b)

    @jax.jit
    def _ref_jit_phys(p: Any, e_b: Any, w_b: Any, ph_b: Any) -> Any:
        return _score_core(p, e_b, w_b, ph_b)

    @jax.jit
    def _idx_jit_nophys(p: Any, e_full: Any, h_idx: Any, w_b: Any) -> Any:
        trace_shapes_nophys.append((int(e_full.shape[0]), int(h_idx.shape[0])))
        return _score_core(p, e_full[h_idx], w_b)

    @jax.jit
    def _idx_jit_phys(p: Any, e_full: Any, h_idx: Any, w_b: Any, ph_b: Any) -> Any:
        trace_shapes_phys.append((int(e_full.shape[0]), int(h_idx.shape[0])))
        return _score_core(p, e_full[h_idx], w_b, ph_b)

    def _forbid_eager(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Forbidden eager jnp.repeat / jnp.concatenate called on TPU!")

    # 1) Varied (n_hero, n_hard) across all 5 distinct buckets AND repeat shapes in same buckets!
    cases = (
        (64, 5),
        (120, 11),
        (200, 19),
        (300, 25),
        (450, 77),
        (600, 100),
        (750, 180),
        (820, 150),
        (950, 270),
        (1000, 265),
    )
    with (
        patch.object(jnp, "repeat", side_effect=_forbid_eager),
        patch.object(jnp, "concatenate", side_effect=_forbid_eager),
    ):
        for n_hero, n_hard in cases:
            h_slots = np.sort(rng.choice(n_hero, size=n_hard, replace=False)).astype(np.int32)
            worlds = rng.integers(0, 4, size=(n_hard, k_prop, 4, 37), dtype=np.uint8)
            phys = rng.integers(0, 32, size=(n_hard, k_prop, 3, 4), dtype=np.uint32)

            # Reference: exact sliced enc_full[h_slots] computed via _ref_jit on CPU-padded slices.
            ref_np = np.asarray(enc_full_dev, dtype=jnp.bfloat16)[h_slots]
            ref_no = score_worlds_infonce_batched(
                _ref_jit_nophys,
                params,
                ref_np,
                worlds,
                None,
                use_physics=False,
                sharding=None,
            )
            ref_ph = score_worlds_infonce_batched(
                _ref_jit_phys,
                params,
                ref_np,
                worlds,
                phys,
                use_physics=True,
                sharding=None,
            )

            # Indexed static-bucket JIT path (enc_full untouched on device + h_slots index!).
            got_no = score_worlds_infonce_batched(
                _ref_jit_nophys,
                params,
                enc_full_dev,
                worlds,
                None,
                use_physics=False,
                sharding=None,
                enc_indices=h_slots,
                infonce_indexed_fn=_idx_jit_nophys,
            )
            got_ph = score_worlds_infonce_batched(
                _ref_jit_phys,
                params,
                enc_full_dev,
                worlds,
                phys,
                use_physics=True,
                sharding=None,
                enc_indices=h_slots,
                infonce_indexed_fn=_idx_jit_phys,
            )
            np.testing.assert_array_equal(got_no, ref_no)
            np.testing.assert_array_equal(got_ph, ref_ph)

            # Fallback path (infonce_indexed_fn=None with device jax.Array + enc_indices):
            # still bit-exact and NEVER calls jnp.repeat or jnp.concatenate!
            fb_ph = score_worlds_infonce_batched(
                _ref_jit_phys,
                params,
                enc_full_dev,
                worlds,
                phys,
                use_physics=True,
                sharding=None,
                enc_indices=h_slots,
                infonce_indexed_fn=None,
            )
            np.testing.assert_array_equal(fb_ph, ref_ph)

    # Zero recompiles across repeat shapes in the same bucket: only 5 distinct buckets traced!
    expected_buckets = {(b_hero, 16), (b_hero, 32), (b_hero, 128), (b_hero, 192), (b_hero, 256)}
    assert set(trace_shapes_nophys) == expected_buckets
    assert len(trace_shapes_nophys) == len(expected_buckets)
    assert set(trace_shapes_phys) == expected_buckets
    assert len(trace_shapes_phys) == len(expected_buckets)

    # 2) End-to-end V8SearchEngine (single AND merged cohort): guard fwd["encoded"] against ANY
    #    eager slicing/gathering outside the indexed InfoNCE JIT!
    class _NoEagerSliceEnc:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr
            self.shape = arr.shape
            self.dtype = arr.dtype

        def __getitem__(self, _key: Any) -> Any:
            raise AssertionError("Eager slice/gather on fwd['encoded'] is forbidden!")

    seen_idx_calls: list[tuple[int, np.ndarray]] = []

    def _guard_indexed_ic(p: Any, e_full: Any, h_idx: Any, w_b: Any) -> np.ndarray:
        del p
        assert isinstance(e_full, _NoEagerSliceEnc)
        idx_np = np.asarray(h_idx, dtype=np.int32)
        seen_idx_calls.append((int(e_full.shape[0]), idx_np.copy()))
        gathered = e_full.arr[idx_np]  # [b_ic, 39, W]
        w_f = np.asarray(w_b, dtype=np.float32)
        return (np.mean(gathered, axis=(1, 2))[:, None] + 0.05 * w_f[:, :, 0, 0]).astype(np.float32)

    def _ref_direct_ic(p: Any, e_b: Any, w_b: Any) -> np.ndarray:
        del p
        e_np = np.asarray(e_b, dtype=np.float32)
        w_f = np.asarray(w_b, dtype=np.float32)
        return (np.mean(e_np, axis=(1, 2))[:, None] + 0.05 * w_f[:, :, 0, 0]).astype(np.float32)

    class _IcExtPool:
        def get_hero_state_bytes_and_actions(
            self, cohort: int, slots: np.ndarray
        ) -> tuple[list[bytes], np.ndarray]:
            sb = [f"IC{cohort}_{int(s):02d}".encode() for s in slots.tolist()]
            aids = np.tile(np.arange(32, dtype=np.int32)[None, :], (len(sb), 1))
            return sb, aids

    class _IcMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, seed: int, **_kw: Any
        ) -> dict[str, Any]:
            r_loc = np.random.default_rng(int(seed) & ((1 << 64) - 1))
            g = len(sb_list)
            return {
                "worlds_4x37": r_loc.integers(0, 4, size=(g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _IcPool:
        def __init__(self) -> None:
            self.num_slots = 6
            self.slots: list[dict[str, Any]] = [{} for _ in range(6)]

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb_w: list[bytes],
            w_arr: np.ndarray,
            pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **kw: Any,
        ) -> int:
            del kw
            k_st = int(w_arr.shape[1])
            n_p = int(pair_cand_act_id.size)
            lu = np.empty((n_p * k_st,), dtype=np.float32)
            for p_i in range(n_p):
                rl = int(pair_root_local[p_i])
                ca = int(pair_cand_act_id[p_i])
                lu[p_i * k_st : (p_i + 1) * k_st] = 0.2 * ca + 0.1 * w_arr[rl, :, 0, 0]
            self.slots[sid] = {
                "active": np.zeros((n_p * k_st,), dtype=np.uint8),
                "latched": np.ones((n_p * k_st,), dtype=np.uint8),
                "leaf_util": lu,
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    def _mk_prep(n_h: int, b_h: int, tag: int) -> dict[str, Any]:
        tok = np.zeros((b_h, 39, 128), dtype=np.uint16)
        for i in range(n_h):
            tok[i, 0, 0] = np.uint16(tag * 50 + i + 1)
        desc = np.full((b_h, 32, 16), -1, dtype=np.int8)
        for i in range(n_h):
            for c in range(4):
                desc[i, c, DESC_COL_KIND] = KIND_DISCARD
                desc[i, c, DESC_COL_PRIMARY_FACE] = (i * 4 + c) % 34
        lc = np.ones((b_h,), dtype=np.int32)
        lc[:n_h] = 4
        return {
            "n_hero": n_h,
            "hero_tok_pad128_u16": tok,
            "hero_events_u32": np.zeros((b_h, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((b_h,), dtype=np.int32),
            "hero_desc_bk": desc,
            "hero_legal_counts": lc,
        }

    def _run_ic_engine(use_guard: bool, merged: bool) -> list[list[int]]:
        def _r_fn(tok: np.ndarray, *_a: Any) -> dict[str, Any]:
            b = int(tok.shape[0])
            lg = np.full((b, 32), -9.0, dtype=np.float32)
            enc_raw = np.zeros((b, 39, 8), dtype=np.float32)
            for i in range(b):
                t_v = int(tok[i, 0, 0])
                if t_v > 0:
                    # Only even-tagged rows are hard turns so h_slots is non-contiguous!
                    lg[i, :4] = [1.0, 0.9, 0.8, 0.7] if (t_v % 2 == 0) else [5.0, 0.1, 0.0, -1.0]
                    enc_raw[i] = float(t_v) * 0.01
            return {
                "action_logits": lg,
                "b1_probs": np.full((b, 4, 37), 0.25, dtype=np.float32),
                "b2_wait_probs": np.full((b, 3, 34), 0.1, dtype=np.float32),
                "encoded": _NoEagerSliceEnc(enc_raw) if use_guard else enc_raw,
            }

        cfg_ic = V8SearchConfig(
            cand_ckpt="a.st",
            opp_ckpt="b.st",
            k_worlds=8,
            k_prop=16,
            shortlist_m=4,
            infonce_ckpt="ic.st",
        )
        eng = V8SearchEngine(
            cfg=cfg_ic,
            mext=_IcMext(),
            eval_pool=_IcExtPool(),
            sp=_IcPool(),
            root_actor_fn=_r_fn,
            portfolio_infer_params=("p0",),
            portfolio_rollout_jits=({256: lambda *_a: np.zeros((256,), dtype=np.int32)},),
            pub_splits={256: (256, 512)},
            rollout_buckets=(256,),
            wave_cap=256,
            u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
            sharding=None,
            b2_logit_bias=0.0,
            infonce_score_fn=_ref_direct_ic,
            infonce_params={"w": 1},
            infonce_use_physics=False,
            is_cpu=True,
            hero_buckets=(16, 32),
            infonce_indexed_fn=_guard_indexed_ic if use_guard else None,
        )
        p0, p1 = _mk_prep(7, 16, 1), _mk_prep(5, 16, 2)
        if merged:
            return [a.tolist() for a in eng.select_merged_cohort_actions([(0, p0), (1, p1)])]
        return [
            eng.select_cohort_actions(0, p0).tolist(),
            eng.select_cohort_actions(1, p1).tolist(),
        ]

    fake_jax = types.SimpleNamespace(device_put=lambda x, _sh: x, device_get=lambda x: x)
    with patch.dict(sys.modules, {"jax": fake_jax}):
        a_sep_ref = _run_ic_engine(use_guard=False, merged=False)
        a_sep_idx = _run_ic_engine(use_guard=True, merged=False)
        a_mrg_ref = _run_ic_engine(use_guard=False, merged=True)
        a_mrg_idx = _run_ic_engine(use_guard=True, merged=True)
    assert a_sep_idx == a_sep_ref == a_mrg_ref == a_mrg_idx
    # In merged call, cohort 1 (offset 7) indexed rows >= 7 inside static B_hero=16 enc_full!
    assert seen_idx_calls[-1][0] == 16 and int(np.min(seen_idx_calls[-1][1])) >= 7

    # 3) Verify warmup_v8_tpu_buckets warms ONLY feasible (B_hero, g_b) pairs in bfloat16/int32!
    import ml_dtypes

    bf16_type = ml_dtypes.bfloat16
    seen_wu: list[tuple[int, int, np.dtype[Any], np.dtype[Any]]] = []
    fake_jnp_wu = types.ModuleType("jax.numpy")
    fake_jnp_wu.bfloat16 = bf16_type  # type: ignore[attr-defined]
    fake_jax_wu = types.ModuleType("jax")
    fake_jax_wu.numpy = fake_jnp_wu  # type: ignore[attr-defined]
    fake_jax_wu.device_put = lambda x, _sh: x  # type: ignore[attr-defined]
    fake_jax_wu.block_until_ready = lambda x: x  # type: ignore[attr-defined]
    fake_cfg_wu = types.ModuleType("hydra3_tpu.config")
    fake_cfg_wu.CAND_FEAT_COLS_V73 = 16  # type: ignore[attr-defined]
    fake_cfg_wu.TOK_EXT_COLS_V73 = 32  # type: ignore[attr-defined]
    fake_pkg_wu = types.ModuleType("hydra3_tpu")
    fake_pkg_wu.config = fake_cfg_wu  # type: ignore[attr-defined]

    def _spy_idx_wu(
        _p: Any, ed: np.ndarray, h_idx: np.ndarray, wd: np.ndarray, pd: np.ndarray
    ) -> Any:
        assert wd.dtype == np.uint8 and pd.dtype == np.uint32
        seen_wu.append((int(ed.shape[0]), int(h_idx.shape[0]), ed.dtype, h_idx.dtype))
        return np.zeros((int(h_idx.shape[0]), int(wd.shape[1])), dtype=np.float32)

    with patch.dict(
        sys.modules,
        {
            "jax": fake_jax_wu,
            "jax.numpy": fake_jnp_wu,
            "hydra3_tpu": fake_pkg_wu,
            "hydra3_tpu.config": fake_cfg_wu,
        },
    ):
        warmup_v8_tpu_buckets(
            root_jit=lambda *a: a,
            hero_fwd_p={},
            hero_buckets=(32, 128, 1024),
            wire_v=6,
            jits_by_cfg={},
            portfolio_cfgs=(),
            portfolio_infs=(),
            rollout_buckets=(),
            pub_splits={},
            infonce_jit=lambda *_a: (_ for _ in ()).throw(AssertionError("unused")),
            infonce_params={"w": 1},
            infonce_use_physics=True,
            hero_width=64,
            k_prop=16,
            sh=None,
            infonce_indexed_jit=_spy_idx_wu,
        )
    exp_wu_pairs = (
        {(32, 16), (32, 32)}
        | {(128, 16), (128, 32), (128, 64), (128, 128)}
        | {(1024, b) for b in INFONCE_G_BUCKETS}
    )
    assert {(b_e, g_e) for b_e, g_e, _, _ in seen_wu} == exp_wu_pairs
    assert all(
        dt_e == np.dtype(bf16_type) and dt_i == np.dtype(np.int32) for _, _, dt_e, dt_i in seen_wu
    )
