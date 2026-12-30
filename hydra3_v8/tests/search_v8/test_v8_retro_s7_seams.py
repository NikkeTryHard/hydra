from __future__ import annotations

from ._common import (
    Any,
    V8SearchConfig,
    V8SearchEngine,
    _assert_raises,
    build_arg_parser,
    build_rollout_bucket_jits,
    ensure_tpu_import_path,
    json,
    load_ckpt_cfg,
    np,
    patch,
    sys,
    types,
    warmup_v8_tpu_buckets,
)


def test_wave69a_wire_v8_retro_s7_seams() -> None:
    """Verify wire_version=8 (v6_ext16: tok_ext [39,16], no cand_feat, max_ev=72) across v8."""
    import os

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import jax
    import jax.numpy as jnp

    ensure_tpu_import_path()
    from hydra3_tpu.config import TOK_EXT_COLS_V73, V72ModelConfig

    from hydra3_v8 import _runtime as rt_mod
    from hydra3_v8 import blind_fork_eval as bfe_mod
    from hydra3_v8 import probe_joint_dfa_lpl as lpl_mod
    from hydra3_v8 import train_belief_probe_v8 as bp_mod

    # 1) CLI parsers & validate_v8_config accept --wire-version 8 across all 4 entrypoints.
    ns_s8 = build_arg_parser().parse_args(
        ["--cand-ckpt", "a.st", "--opp-ckpt", "b.st", "--wire-version", "8"]
    )
    assert int(ns_s8.wire_version) == 8
    V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", wire_version=8).validate()
    _assert_raises(
        ValueError,
        "6, 7, or 8",
        V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", wire_version=9).validate,
    )
    bfe_ap = bfe_mod.build_arg_parser()
    for sub_argv in (
        ["collect", "--cand-ckpt", "a.st", "--opp-ckpt", "b.st", "--out", "o.npz"],
        ["compare", "--cand-ckpt", "a.st", "--bank", "b.npz"],
        ["calibrate-sb", "--cand-ckpt", "a.st", "--bank", "b.npz", "--infonce-ckpt", "i.st"],
        ["diagnose-gap", "--cand-ckpt", "a.st", "--bank", "b.npz"],
    ):
        assert int(bfe_ap.parse_args([*sub_argv, "--wire-version", "8"]).wire_version) == 8
    assert (
        int(
            bp_mod.build_arg_parser()
            .parse_args(["--actor-ckpt", "a.st", "--out-dir", "o", "--wire-version", "8"])
            .wire_version
        )
        == 8
    )
    assert int(lpl_mod.build_arg_parser().parse_args(["--wire-version", "8"]).wire_version) == 8

    # 2) load_ckpt_cfg preserves backward compatibility (6->None, 7->7) and adds 8->8 & None->None.
    seen_wv: list[int | None] = []

    class _FakeSlice:
        def get_shape(self) -> tuple[int, ...]:
            return (1,)

    class _FakeSafeOpen:
        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def keys(self) -> list[str]:
            return ["a"]

        def get_slice(self, _k: str) -> Any:
            return _FakeSlice()

        def metadata(self) -> dict[str, str]:
            return {}

    fake_cfg_mod = types.ModuleType("hydra3_tpu.config")

    def _fake_infer(*_a: Any, wire_version: int | None = None, **_kw: Any) -> str:
        seen_wv.append(wire_version)
        return "ok"

    fake_cfg_mod.infer_model_cfg_from_ckpt = _fake_infer  # type: ignore[attr-defined]
    fake_st = types.ModuleType("safetensors")
    fake_st.safe_open = lambda *_a, **_kw: _FakeSafeOpen()  # type: ignore[attr-defined]
    with patch.dict(sys.modules, {"hydra3_tpu.config": fake_cfg_mod, "safetensors": fake_st}):
        assert load_ckpt_cfg("dummy.st", 6) == "ok"
        assert load_ckpt_cfg("dummy.st", 7) == "ok"
        assert load_ckpt_cfg("dummy.st", 8) == "ok"
        assert load_ckpt_cfg("dummy.st", None) == "ok"
    assert seen_wv == [None, 7, 8, None]

    # 3) _RootActorWrapper forwards all 3 arities without silently dropping tok_ext on wire_v=8!
    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    seen_arities: list[tuple[int, tuple[int, ...] | None]] = []

    def _spy_root_jit(_hp: Any, *arrs: Any) -> dict[str, Any]:
        te_sh = tuple(arrs[5].shape) if len(arrs) >= 6 else None
        seen_arities.append((len(arrs), te_sh))
        return {"action_logits": jnp.zeros((int(arrs[0].shape[0]), 32), dtype=jnp.float32)}

    fake_mod = types.SimpleNamespace(
        root_jit=_spy_root_jit,
        hero_fwd_p={},
        hero_meta={},
        sharding=sh,
        b2_is_nwm=False,
    )
    wrap = rt_mod._RootActorWrapper(fake_mod)  # type: ignore[arg-type]
    tok2 = np.zeros((2, 39, 128), dtype=np.uint16)
    ev2 = np.zeros((2, 72), dtype=np.uint32)
    el2 = np.zeros((2,), dtype=np.int32)
    db2 = np.full((2, 32, 16), -1, dtype=np.int8)
    lc2 = np.ones((2,), dtype=np.int32)
    te2 = np.full((2, 39, 16), 0x3F80, dtype=np.uint16)
    cf2 = np.full((2, 32, 16), 0x3F80, dtype=np.uint16)
    wrap(tok2, ev2, el2, db2, lc2, None, None)
    wrap(tok2, ev2, el2, db2, lc2, te2, None)
    wrap(tok2, ev2, el2, db2, lc2, te2, cf2)
    assert seen_arities == [(5, None), (6, (2, 39, 16)), (7, (2, 39, 16))]

    # 4) select_merged_cohort_actions preserves hero_tok_ext_u16 when hero_cand_feat_u16 is absent!
    merged_calls: list[tuple[np.ndarray | None, np.ndarray | None]] = []

    def _spy_merged_root(
        tok: np.ndarray,
        _ev: np.ndarray,
        _el: np.ndarray,
        _db: np.ndarray,
        _lc: np.ndarray,
        te: np.ndarray | None,
        cf: np.ndarray | None,
    ) -> dict[str, Any]:
        merged_calls.append((None if te is None else te.copy(), cf))
        lg = np.full((int(tok.shape[0]), 32), -20.0, dtype=np.float32)
        lg[:, 0] = 5.0
        return {"action_logits": lg}

    eng_m = V8SearchEngine(
        cfg=V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", wire_version=8, k_worlds=4),
        mext=None,
        eval_pool=None,
        sp=None,
        root_actor_fn=_spy_merged_root,
        portfolio_infer_params=(),
        portfolio_rollout_jits=(),
        pub_splits={},
        rollout_buckets=(4,),
        wave_cap=16,
        u4_payoff=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
        hero_buckets=(4,),
    )

    def _mk_v8_prep(marker: int) -> dict[str, Any]:
        return {
            "n_hero": 1,
            "hero_tok_pad128_u16": np.zeros((1, 39, 128), dtype=np.uint16),
            "hero_events_u32": np.zeros((1, 72), dtype=np.uint32),
            "hero_event_lens": np.zeros((1,), dtype=np.int32),
            "hero_desc_bk": np.full((1, 32, 16), -1, dtype=np.int8),
            "hero_legal_counts": np.ones((1,), dtype=np.int32),
            "hero_tok_ext_u16": np.full((1, 39, 16), marker, dtype=np.uint16),
        }

    eng_m.select_merged_cohort_actions([(0, _mk_v8_prep(111)), (1, _mk_v8_prep(222))])
    assert len(merged_calls) == 1
    got_te, got_cf = merged_calls[0]
    assert got_te is not None and got_cf is None
    assert got_te.shape == (4, 39, 16)
    assert int(got_te[0, 0, 0]) == 111 and int(got_te[1, 0, 0]) == 222

    # 5) build_rollout_bucket_jits + warmup_v8_tpu_buckets on wire_version=8 + mixed v8/v6 portfolio.
    class _MockV8SlicesMext:
        def flat_part_slices(
            self, b: int, _n_ev_pad: int, wire_version: int = 8
        ) -> dict[str, tuple[int, int]]:
            off = 0
            out: dict[str, tuple[int, int]] = {}

            def _add(k: str, n_u32: int) -> None:
                nonlocal off
                out[k] = (off, off + n_u32)
                off += n_u32

            _add("maj_tok_u16", (b * 39 * 128) // 2)
            if wire_version in (7, 8):
                _add("maj_tok_ext_u16", (b * 39 * TOK_EXT_COLS_V73) // 2)
            if wire_version == 7:
                _add("maj_cand_feat_u16", (b * 32 * 16) // 2)
            _add("maj_ev_u32", b * (96 if wire_version == 7 else 72))
            _add("maj_desc_bk_i8", b * 128)
            _add("meta_i32", 2 * b)
            out["total_words"] = (0, off)
            return out

    cfg_v8 = V72ModelConfig(width=256, depth=6, heads=4, ff_dim=768, wire_version=8)
    cfg_v6 = V72ModelConfig(width=256, depth=6, heads=4, ff_dim=768, wire_version=6)
    _assert_raises(
        ValueError,
        "--wire-version 8",
        build_rollout_bucket_jits,
        _MockV8SlicesMext(),
        cfg_v8,
        {},
        (4,),
        6,
    )

    fwd_seen: list[tuple[int, bool, bool, tuple[int, ...]]] = []

    def _spy_forward_model(
        _p: Any,
        m_cfg: Any,
        tok_bf: Any,
        *,
        tokens_ext_bf16: Any = None,
        events_u32: Any = None,
        cand_feat_bf16: Any = None,
        **_kw: Any,
    ) -> Any:
        fwd_seen.append(
            (
                int(m_cfg.wire_version),
                tokens_ext_bf16 is not None,
                cand_feat_bf16 is not None,
                tuple(int(d) for d in events_u32.shape),
            )
        )
        return types.SimpleNamespace(
            action_logits=jnp.zeros((int(tok_bf.shape[0]), 32), dtype=jnp.float32),
            b1_logits=None,
            b2_wait_logits=None,
            b2_danger_logits=None,
            encoded=jnp.zeros((int(tok_bf.shape[0]), 39, int(m_cfg.width)), dtype=jnp.bfloat16),
        )

    with (
        patch("hydra3_tpu.model.forward_model", side_effect=_spy_forward_model),
        patch("hydra3_tpu.eval_tpu.eval_infer_params_to_dict", side_effect=lambda p: p),
    ):
        jits_v8, splits_v8 = build_rollout_bucket_jits(_MockV8SlicesMext(), cfg_v8, {}, (4,), 8)
        jits_v6, splits_v6 = build_rollout_bucket_jits(_MockV8SlicesMext(), cfg_v6, {}, (4,), 8)
        assert splits_v8 == splits_v6
        st_w, tot_w = splits_v8[4]
        assert tot_w - st_w == 4 * 72 + 4 * 128 + 2 * 4
        wu_root_calls: list[tuple[int, tuple[int, ...], tuple[int, ...] | None]] = []

        def _wu_root(_hp: Any, *arrs: Any) -> jax.Array:
            wu_root_calls.append(
                (
                    len(arrs),
                    tuple(int(d) for d in arrs[1].shape),
                    tuple(int(d) for d in arrs[5].shape) if len(arrs) >= 6 else None,
                )
            )
            return jnp.zeros((1,), dtype=jnp.float32)

        warmup_v8_tpu_buckets(
            root_jit=_wu_root,
            hero_fwd_p={},
            hero_buckets=(2,),
            wire_v=8,
            jits_by_cfg={cfg_v8: jits_v8, cfg_v6: jits_v6},
            portfolio_cfgs=(cfg_v8, cfg_v6),
            portfolio_infs=({}, {}),
            rollout_buckets=(4,),
            pub_splits=splits_v8,
            infonce_jit=None,
            infonce_params=None,
            infonce_use_physics=False,
            hero_width=256,
            k_prop=8,
            sh=sh,
        )
        assert wu_root_calls == [(6, (2, 72), (2, 39, 16))]
        assert fwd_seen == [(8, True, False, (4, 72)), (6, False, False, (4, 72))]

        # 6) blind_fork_eval._run_root_actor_batched & _validate_bank_wire_compat on wire_v=8.
        fwd_seen.clear()
        bfe_mod_v8 = types.SimpleNamespace(
            hero_cfg=cfg_v8,
            hero_ops={},
            hero_fwd_p={},
            hero_meta={},
            infonce_meta=None,
            sharding=sh,
        )
        bank_v8 = {
            "tok_pub": tok2,
            "events_u32": ev2,
            "event_lens": el2,
            "desc_bk": db2,
            "legal_counts": lc2,
            "tok_ext": te2,
            "meta_json": np.asarray(json.dumps({"wire_version": 8})),
        }
        out_bfe = bfe_mod._run_root_actor_batched(bfe_mod_v8, bank_v8, None, False)
        assert out_bfe["action_logits"].shape == (2, 32)
        assert fwd_seen == [(8, True, False, (bfe_mod._HERO_BUCKETS[0], 72))]
        bank_no_ext = {k: v for k, v in bank_v8.items() if k != "tok_ext"}
        _assert_raises(
            ValueError,
            "tok_ext",
            bfe_mod._run_root_actor_batched,
            bfe_mod_v8,
            bank_no_ext,
            None,
            False,
        )
        bfe_mod._validate_bank_wire_compat(bank_v8, bfe_mod_v8, label="hero")
        bfe_mod._validate_bank_wire_compat(
            bank_v8, types.SimpleNamespace(hero_cfg=cfg_v6), label="hero_v6"
        )
        _assert_raises(
            ValueError,
            "tok_ext",
            bfe_mod._validate_bank_wire_compat,
            {**bank_no_ext, "meta_json": np.asarray(json.dumps({"wire_version": 8}))},
            bfe_mod_v8,
        )
        _assert_raises(
            ValueError,
            "wire_version=6",
            bfe_mod._validate_bank_wire_compat,
            {**bank_no_ext, "meta_json": np.asarray(json.dumps({"wire_version": 6}))},
            bfe_mod_v8,
        )
        _assert_raises(
            ValueError,
            "wire_version=7",
            bfe_mod._validate_bank_wire_compat,
            {
                **bank_v8,
                "events_u32": np.zeros((2, 96), dtype=np.uint32),
                "meta_json": np.asarray(json.dumps({"wire_version": 7})),
            },
            bfe_mod_v8,
        )

        # 7) train_belief_probe_v8._fwd & _MultiPolicyStream._step_once on wire_version=8 (v8+v6).
        fwd_seen.clear()
        bp_inp = {
            "tok": jnp.asarray(tok2),
            "ev": jnp.asarray(ev2),
            "el": jnp.asarray(el2),
            "db": jnp.asarray(db2),
            "lc": jnp.asarray(lc2),
            "te": jnp.asarray(te2),
            "cf": jnp.asarray(cf2),
        }
        bp_mod._fwd({}, cfg_v8, bp_inp, {}, act=True)
        bp_mod._fwd({}, cfg_v6, bp_inp, {}, act=True)
        assert fwd_seen == [(8, True, False, (2, 72)), (6, False, False, (2, 72))]

        class _FakeV8Pool:
            def __init__(self, *_a: Any, **kw: Any) -> None:
                assert int(kw["wire_version"]) == 8
                self.bs = int(kw["batch_per_cohort"])

            def reset_cohort(self, *_a: Any, **_kw: Any) -> None:
                return None

            def views(self, _cid: int) -> dict[str, np.ndarray]:
                b = self.bs
                return {
                    "tok_pub_pad128_u16": np.zeros((b, 39, 128), dtype=np.uint16),
                    "tok_ext_u16": np.full((b, 39, 16), 7, dtype=np.uint16),
                    "events_u32": np.zeros((b, 72), dtype=np.uint32),
                    "event_lens": np.zeros((b,), dtype=np.int32),
                    "desc_bk": np.full((b, 32, 16), -1, dtype=np.int8),
                    "legal_counts": np.ones((b,), dtype=np.int32),
                    "b1_cd1_u8": np.zeros((b, 4, 37), dtype=np.uint8),
                    "b2_wait_u64": np.zeros((b, 3), dtype=np.uint64),
                    "b2_danger_u64": np.zeros((b, 3), dtype=np.uint64),
                    "actor_seat": np.arange(b, dtype=np.int32) & 3,
                    "is_terminated": np.zeros((b,), dtype=np.uint8),
                    "cand_action_id_bk": np.zeros((b, 32), dtype=np.int32),
                }

            def step_and_encode(self, *_a: Any, **_kw: Any) -> None:
                return None

        stream = bp_mod._MultiPolicyStream(
            types.SimpleNamespace(MahCuTpuPool=_FakeV8Pool),
            types.SimpleNamespace(batch_size=8, wire_version=8, num_threads=1, tables_dir="t"),
            704101,
            {"sh": sh, "p_infs": [{}, {}], "p_cfgs": [cfg_v8, cfg_v6], "ops_d": {False: {}}},
            0.0,
            burn_in_steps=1,
        )
        batch_v8 = stream.next_batch()
        assert batch_v8["tok_ext"].shape == (8, 39, 16)
        assert batch_v8["events_u32"].shape == (8, 72)
