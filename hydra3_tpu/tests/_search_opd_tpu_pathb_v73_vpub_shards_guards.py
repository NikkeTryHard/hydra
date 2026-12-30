from __future__ import annotations

try:
    from _search_opd_tpu_common import (
        _REPO_ROOT,
        MAX_ACTIONS_BK,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        Any,
        Path,
        V72ModelConfig,
        eval_search_tpu,
        init_model_params,
        jax,
        np,
        os,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._search_opd_tpu_common import (
        _REPO_ROOT,
        MAX_ACTIONS_BK,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        Any,
        Path,
        V72ModelConfig,
        eval_search_tpu,
        init_model_params,
        jax,
        np,
        os,
        tempfile,
    )


def test_pathb_v73_vpub_infonce_opd_shards_and_guards(tmp_path: Path | None = None) -> None:
    """Verify Hydra 7.3 (wire_version=7) Path-B CLI normalization, E2E eval, OPD shards, & guards."""
    from dataclasses import replace

    from hydra3_tpu.config import (
        CAND_FEAT_COLS_V73,
        MAX_EVENTS_V73,
        TOK_EXT_COLS_V73,
    )
    from hydra3_tpu.infonce_rescorer import (
        InfoNCERescorerConfig,
        init_infonce_rescorer_params,
        save_infonce_rescorer,
    )
    from hydra3_tpu.safetensors_io import save_safetensors_params

    def _expect_value_error(match: str, fn: Any) -> None:
        try:
            fn()
        except ValueError as exc:
            if match not in str(exc):
                raise AssertionError(
                    f"Expected ValueError containing {match!r}, got {str(exc)!r}"
                ) from exc
            return
        raise AssertionError(f"Expected ValueError containing {match!r}, but none was raised")

    def _run(root: Path) -> None:
        tables_cand = [
            Path(os.environ["MAHCU_TABLES_DIR"]) if os.environ.get("MAHCU_TABLES_DIR") else None,
            _REPO_ROOT / "mahcu" / "assets",
            Path("/home/cachybtw/dev/hydra3/mahcu/assets"),
        ]
        tables_dir = next(
            (p for p in tables_cand if p is not None and (p / "hand_cache.bin").exists()), None
        )
        assert tables_dir is not None, "hand_cache.bin not found (set MAHCU_TABLES_DIR)"

        tiny_v7 = V72ModelConfig(
            preset="tiny",
            width=64,
            depth=1,
            heads=1,
            ff_dim=128,
            is_priv_qcritic=False,
            wire_version=7,
        )
        tiny_v6 = V72ModelConfig(
            preset="tiny",
            width=64,
            depth=1,
            heads=1,
            ff_dim=128,
            is_priv_qcritic=False,
            wire_version=6,
        )

        actor_v7_path = root / "actor_tiny_v7.safetensors"
        vpub_v7_path = root / "vpub_tiny_v7.safetensors"
        vpub_v6_path = root / "vpub_tiny_v6.safetensors"
        ic_v7_path = root / "infonce_tiny_v7.safetensors"
        ic_v6_path = root / "infonce_tiny_v6.safetensors"
        ic_bad_w_path = root / "infonce_bad_width_v7.safetensors"
        opd_dir = root / "opd_shards_v7"

        actor_p7 = init_model_params(tiny_v7, seed=101, zero_init_v73=False)
        vpub_p7 = init_model_params(tiny_v7, seed=102, zero_init_v73=False)
        vpub_p6 = init_model_params(tiny_v6, seed=103)
        save_safetensors_params(actor_v7_path, actor_p7, cfg=tiny_v7)
        save_safetensors_params(vpub_v7_path, vpub_p7, metadata={"wire_version": "7"}, cfg=tiny_v7)
        save_safetensors_params(vpub_v6_path, vpub_p6, metadata={"wire_version": "6"}, cfg=tiny_v6)

        ic_cfg = InfoNCERescorerConfig(
            actor_width=64, width=32, depth=1, heads=2, ff_dim=64, dropout=0.0
        )
        ic_p = init_infonce_rescorer_params(ic_cfg, jax.random.PRNGKey(104))
        save_infonce_rescorer(ic_v7_path, ic_p, ic_cfg, wire_version=7)
        save_infonce_rescorer(ic_v6_path, ic_p, ic_cfg, wire_version=6)

        ic_bad_w_cfg = InfoNCERescorerConfig(
            actor_width=128, width=32, depth=1, heads=2, ff_dim=64, dropout=0.0
        )
        ic_bad_w_p = init_infonce_rescorer_params(ic_bad_w_cfg, jax.random.PRNGKey(105))
        save_infonce_rescorer(ic_bad_w_path, ic_bad_w_p, ic_bad_w_cfg, wire_version=7)

        parsed = eval_search_tpu.build_arg_parser().parse_args(
            [
                "--search-mode",
                "path_b",
                "--wire-version",
                "7",
                "--opp-wire-version",
                "7",
                "--cand-ckpt",
                str(actor_v7_path),
                "--cand-arch",
                "tiny",
                "--vpub-ckpt",
                str(vpub_v7_path),
                "--infonce-rescorer-ckpt",
                str(ic_v7_path),
                "--opp-type",
                "v72",
                "--opp-ckpt",
                str(actor_v7_path),
                "--opp-arch",
                "tiny",
                "--tables",
                str(tables_dir),
                "--games",
                "4",
                "--cohort-batch",
                "4",
                "--no-bidirectional",
                "--no-use-aivat",
                "--seed",
                "12345",
                "--k-prop",
                "8",
                "--k1-worlds",
                "4",
                "--k-worlds",
                "4",
                "--wave-size",
                "8",
                "--shortlist-m",
                "2",
                "--rollout-depth",
                "1",
                "--oorasu-rollout-depth",
                "1",
                "--beta-mag",
                "0.0",
                "--guard-mode",
                "sparta_ev",
                "--tactical-only",
                "--infonce-unique-pps",
                "--infonce-min-ess-frac",
                "0.35",
                "--kernel-backend",
                "xla",
                "--num-threads",
                "2",
                "--opd-dump-dir",
                str(opd_dir),
                "--opd-shard-size",
                "64",
            ]
        )
        cfg_v7 = eval_search_tpu.SearchEvalConfig.from_namespace(parsed)
        cfg_v7.validate()
        assert cfg_v7.search_mode == "design_c_2stage"
        assert cfg_v7.skip_stage1_privq is True
        assert cfg_v7.open_leaf_mode == "vpub_actor"
        assert cfg_v7.dump_opd_shards_out == str(opd_dir)
        assert cfg_v7.wire_version == 7
        assert cfg_v7.infonce_unique_pps is True
        assert abs(cfg_v7.infonce_min_ess_frac - 0.35) < 1.0e-7

        orig_from_preset_desc = V72ModelConfig.__dict__["from_preset"]
        orig_from_preset_bound = V72ModelConfig.from_preset
        orig_adapter_cls = eval_search_tpu.NativeBeliefSearchAdapter
        call_counts = {"vpub": 0, "infonce": 0}

        def _tiny_from_preset(
            cls: type[V72ModelConfig],
            name: str,
            *,
            is_priv_qcritic: bool = False,
            enable_qboost_4seat: bool = False,
            enable_graph_bias: bool = True,
            wire_version: int = 6,
        ) -> V72ModelConfig:
            if name == "tiny":
                return cls(
                    preset="tiny",
                    width=64,
                    depth=1,
                    heads=1,
                    ff_dim=128,
                    is_priv_qcritic=is_priv_qcritic,
                    enable_qboost_4seat=enable_qboost_4seat,
                    enable_graph_bias=enable_graph_bias,
                    wire_version=int(wire_version),
                )
            return orig_from_preset_bound(
                name,
                is_priv_qcritic=is_priv_qcritic,
                enable_qboost_4seat=enable_qboost_4seat,
                enable_graph_bias=enable_graph_bias,
                wire_version=wire_version,
            )

        class _CountingAdapter(eval_search_tpu.NativeBeliefSearchAdapter):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                if kwargs.get("stage2_vpub_fn") is not None:
                    raw_vp = kwargs["stage2_vpub_fn"]

                    def _wrapped_vp(*a: Any, **kw: Any) -> Any:
                        call_counts["vpub"] += 1
                        return raw_vp(*a, **kw)

                    kwargs["stage2_vpub_fn"] = _wrapped_vp
                if kwargs.get("stage2_vpub_flat_jits"):
                    wrapped_flat: dict[int, Any] = {}
                    for bk, raw_fn in dict(kwargs["stage2_vpub_flat_jits"]).items():

                        def _make_w(fn: Any) -> Any:
                            def _w(*a: Any, **kw: Any) -> Any:
                                call_counts["vpub"] += 1
                                return fn(*a, **kw)

                            return _w

                        wrapped_flat[bk] = _make_w(raw_fn)
                    kwargs["stage2_vpub_flat_jits"] = wrapped_flat
                if kwargs.get("infonce_score_fn") is not None:
                    raw_ic = kwargs["infonce_score_fn"]

                    def _wrapped_ic(*a: Any, **kw: Any) -> Any:
                        call_counts["infonce"] += 1
                        return raw_ic(*a, **kw)

                    kwargs["infonce_score_fn"] = _wrapped_ic
                super().__init__(*args, **kwargs)

        V72ModelConfig.from_preset = classmethod(_tiny_from_preset)  # type: ignore[method-assign]
        eval_search_tpu.NativeBeliefSearchAdapter = _CountingAdapter  # type: ignore[misc]
        try:
            summary = eval_search_tpu.evaluate_search_tpu(cfg_v7)
            assert int(summary["search_wire_version"]) == 7
            assert summary["search_open_leaf_mode"] == "vpub_actor"
            assert summary["search_skip_stage1_privq"] is True
            assert int(summary["games_completed"]) >= 4
            assert int(summary["search_stage2_turns"]) > 0
            assert call_counts["vpub"] > 0, f"Expected positive V_pub calls, got {call_counts}"
            assert call_counts["infonce"] > 0, f"Expected positive InfoNCE calls, got {call_counts}"
            assert 0.0 < float(summary["infonce_ess_frac"]) <= 1.0
            assert int(summary["opd_roots_dumped"]) > 0
            assert int(summary["opd_shards_written"]) >= 1

            shards = sorted(opd_dir.glob("shard_*.npz"))
            assert shards, f"Expected >= 1 OPD shard in {opd_dir}"
            expected_keys = set(
                eval_search_tpu.OpdShardWriter.SHARD_KEYS
                + eval_search_tpu.OpdShardWriter.V73_EXTRA_KEYS
            )
            total_rows = 0
            for sp in shards:
                with np.load(sp) as data:
                    assert set(data.files) == expected_keys
                    n_rows = int(data["legal_counts"].shape[0])
                    assert n_rows > 0
                    total_rows += n_rows
                    assert data["events_u32"].shape == (n_rows, MAX_EVENTS_V73)
                    assert data["events_u32"].dtype == np.uint32
                    assert data["tok_ext_u16"].shape == (n_rows, SEQ_LEN, TOK_EXT_COLS_V73)
                    assert data["tok_ext_u16"].dtype == np.uint16
                    assert data["cand_feat_u16"].shape == (
                        n_rows,
                        MAX_ACTIONS_BK,
                        CAND_FEAT_COLS_V73,
                    )
                    assert data["cand_feat_u16"].dtype == np.uint16
                    assert bool(np.all(np.isfinite(data["sigma_star"])))
                    assert bool(np.all(np.isfinite(data["q_completed"])))
            assert total_rows == int(summary["opd_roots_dumped"])

            # Fail-closed guard (a): v6 vpub_ckpt rejected under wire_version=7.
            _expect_value_error(
                "vpub_ckpt wire_version mismatch",
                lambda: eval_search_tpu.evaluate_search_tpu(
                    replace(cfg_v7, vpub_ckpt=str(vpub_v6_path), dump_opd_shards_out="")
                ),
            )
            # Fail-closed guard (b): v6 infonce_rescorer_ckpt rejected under wire_version=7.
            _expect_value_error(
                "infonce_rescorer_ckpt wire_version mismatch",
                lambda: eval_search_tpu.evaluate_search_tpu(
                    replace(cfg_v7, infonce_rescorer_ckpt=str(ic_v6_path), dump_opd_shards_out="")
                ),
            )
            # Fail-closed guard (c): infonce_rescorer_ckpt with k_prop <= k_worlds rejected.
            _expect_value_error(
                "--k-prop > --k-worlds",
                lambda: eval_search_tpu.evaluate_search_tpu(
                    replace(cfg_v7, k_prop=4, k_worlds=4, dump_opd_shards_out="")
                ),
            )
            # Fail-closed guard (d): mismatched actor_width in infonce_rescorer_ckpt rejected.
            _expect_value_error(
                "actor_width mismatch",
                lambda: eval_search_tpu.evaluate_search_tpu(
                    replace(
                        cfg_v7,
                        infonce_rescorer_ckpt=str(ic_bad_w_path),
                        dump_opd_shards_out="",
                    )
                ),
            )
            # Fail-closed guard (e): select_actions with wire_version=7 and tok_ext_u16=None.
            coord_guard = eval_search_tpu.DesignCSearchCoordinator(
                replace(cfg_v7, dump_opd_shards_out=""),
                actor_forward_fn=lambda *_: {
                    "action_logits": np.zeros((1, MAX_ACTIONS_BK), dtype=np.float32)
                },
            )
            try:
                _expect_value_error(
                    "tok_ext_u16",
                    lambda: coord_guard.select_actions(
                        np.zeros((1, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16),
                        np.zeros((1, MAX_EVENTS_V73), dtype=np.uint32),
                        np.ones((1,), dtype=np.int32),
                        np.zeros((1, MAX_ACTIONS_BK, 16), dtype=np.int8),
                        np.ones((1,), dtype=np.int32),
                        tok_ext_u16=None,
                        cand_feat_u16=np.zeros(
                            (1, MAX_ACTIONS_BK, CAND_FEAT_COLS_V73), dtype=np.uint16
                        ),
                    ),
                )
            finally:
                coord_guard.close()
        finally:
            V72ModelConfig.from_preset = orig_from_preset_desc  # type: ignore[method-assign]
            eval_search_tpu.NativeBeliefSearchAdapter = orig_adapter_cls  # type: ignore[misc]

    if tmp_path is not None:
        _run(tmp_path)
    else:
        with tempfile.TemporaryDirectory() as td:
            _run(Path(td))
