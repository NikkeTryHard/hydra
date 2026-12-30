"""Unit tests for Hydra 7.4 `5m_rec` Looped Mini preset & Path-B Search SOL host overlap."""

from __future__ import annotations

try:
    from _v74_looped_and_search_sol_common import (
        _REPO_ROOT,
        HEAD_DIM,
        Any,
        ThreadPoolExecutor,
        V72ModelConfig,
        _cpp_estimate_param_count,
        _FakeSearchPool,
        _make_tiny_batch,
        eval_search_tpu,
        expected_param_specs,
        forward_model,
        infer_model_cfg_from_ckpt,
        infer_preset_from_ckpt,
        init_model_params,
        jax,
        jnp,
        np,
        re,
        supports_vertical_vmem_backbone,
        threading,
        time,
    )
except ModuleNotFoundError:
    from tests._v74_looped_and_search_sol_common import (
        _REPO_ROOT,
        HEAD_DIM,
        Any,
        ThreadPoolExecutor,
        V72ModelConfig,
        _cpp_estimate_param_count,
        _FakeSearchPool,
        _make_tiny_batch,
        eval_search_tpu,
        expected_param_specs,
        forward_model,
        infer_model_cfg_from_ckpt,
        infer_preset_from_ckpt,
        init_model_params,
        jax,
        jnp,
        np,
        re,
        supports_vertical_vmem_backbone,
        threading,
        time,
    )


def test_5m_rec_config_param_budget_and_ckpt_inference() -> None:
    """Verify `5m_rec` actor & privq specs, eff_depth==6, param count < 5m, and ckpt inference."""
    for wire_v in (6, 7):
        actor_5m = V72ModelConfig.from_preset("5m", is_priv_qcritic=False, wire_version=wire_v)
        privq_5m = V72ModelConfig.from_preset("5m", is_priv_qcritic=True, wire_version=wire_v)
        actor_rec = V72ModelConfig.from_preset("5m_rec", is_priv_qcritic=False, wire_version=wire_v)
        privq_rec = V72ModelConfig.from_preset("5m_rec", is_priv_qcritic=True, wire_version=wire_v)

        for cfg in (actor_rec, privq_rec):
            assert cfg.preset == "5m_rec"
            assert cfg.width == 256
            assert cfg.heads == 4
            assert cfg.head_dim == HEAD_DIM == 64
            assert cfg.ff_dim == 512
            assert cfg.depth == 4
            assert cfg.rec_core_start == 1
            assert cfg.rec_core_len == 2
            assert cfg.rec_loops == 2
            assert cfg.eff_depth == 6
            assert cfg.enable_attn_res is True
            assert cfg.enable_event_gru is True
            assert cfg.num_attnres_queries == 13
            assert supports_vertical_vmem_backbone(cfg) is True
            assert [cfg.phys_layer_for_exec(i) for i in range(cfg.eff_depth)] == [0, 1, 2, 1, 2, 3]
            assert [cfg.loop_pass_for_exec(i) for i in range(cfg.eff_depth)] == [0, 0, 0, 1, 1, 0]
            assert [cfg.is_loop_pass_entry(i) for i in range(cfg.eff_depth)] == [
                False,
                False,
                False,
                True,
                False,
                False,
            ]
            # Even rec_core_len=2 preserves exact AttnRes block parity across loop passes.
            assert (2 * 1) % 4 == (2 * 3) % 4
            assert (2 * 2) % 4 == (2 * 4) % 4

        n_actor_5m = sum(int(np.prod(sh)) for sh in expected_param_specs(actor_5m).values())
        n_privq_5m = sum(int(np.prod(sh)) for sh in expected_param_specs(privq_5m).values())
        n_actor_rec = sum(int(np.prod(sh)) for sh in expected_param_specs(actor_rec).values())
        n_privq_rec = sum(int(np.prod(sh)) for sh in expected_param_specs(privq_rec).values())

        assert n_actor_rec == _cpp_estimate_param_count(actor_rec)
        assert n_privq_rec == _cpp_estimate_param_count(privq_rec)
        assert n_actor_rec < n_actor_5m
        assert n_privq_rec < n_privq_5m
        assert 3_800_000 <= n_privq_rec < n_actor_rec <= 4_200_000

        # Checkpoint preset & full config roundtrip for both actor and privq.
        for cfg in (actor_rec, privq_rec):
            specs = expected_param_specs(cfg)
            assert "rec.loop_emb.1" in specs
            assert infer_preset_from_ckpt(specs.keys(), specs) == "5m_rec"
            rebuilt = infer_model_cfg_from_ckpt(
                specs.keys(), specs, preset="auto", is_priv_qcritic=cfg.is_priv_qcritic
            )
            assert rebuilt == cfg

    # Regression guard: existing presets remain untouched.
    for existing in ("5m", "5m_clean", "4m", "14m", "14m_rec"):
        cfg_e = V72ModelConfig.from_preset(existing, wire_version=7)
        specs_e = expected_param_specs(cfg_e)
        assert infer_preset_from_ckpt(specs_e.keys(), specs_e) == existing


def test_5m_rec_forward_cpu_actor_and_privq() -> None:
    """Run fast B=2 CPU forward passes on `5m_rec` actor & privq and verify shapes/finiteness."""
    batch = _make_tiny_batch(batch_size=2, wire_version=7, seed=101)

    actor_cfg = V72ModelConfig.from_preset("5m_rec", is_priv_qcritic=False, wire_version=7)
    actor_params = init_model_params(actor_cfg, seed=11, zero_init_v73=False)
    out_a = forward_model(
        actor_params,
        actor_cfg,
        batch["tok_pub"],
        tokens_ext_bf16=batch["tok_ext"],
        events_u32=batch["events"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        cand_feat_bf16=batch["cand_feat"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
    )
    assert out_a.action_logits is not None and out_a.action_logits.shape == (2, 32)
    assert out_a.rank4_logits is not None and out_a.rank4_logits.shape == (2, 4, 4)
    assert out_a.hlgauss_logits is not None and out_a.hlgauss_logits.shape == (2, 21)
    assert out_a.b1_logits is not None and out_a.b1_logits.shape == (2, 4, 37)
    assert out_a.b2_wait_logits is not None and out_a.b2_wait_logits.shape == (2, 3, 34)
    assert out_a.b2_danger_logits is not None and out_a.b2_danger_logits.shape == (2, 3, 34)
    for arr in (
        out_a.action_logits,
        out_a.rank4_logits,
        out_a.hlgauss_logits,
        out_a.b1_logits,
        out_a.b2_wait_logits,
        out_a.b2_danger_logits,
    ):
        assert bool(jnp.all(jnp.isfinite(arr)))

    # Perturbing rec.loop_emb.1 must change actor output (proving recurrent pass 2 executes).
    actor_params_p = dict(actor_params)
    actor_params_p["rec.loop_emb.1"] = jnp.full((actor_cfg.width,), 0.25, dtype=jnp.float32)
    out_a2 = forward_model(
        actor_params_p,
        actor_cfg,
        batch["tok_pub"],
        tokens_ext_bf16=batch["tok_ext"],
        events_u32=batch["events"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        cand_feat_bf16=batch["cand_feat"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
    )
    assert out_a2.rank4_logits is not None
    assert float(jnp.max(jnp.abs(out_a2.rank4_logits - out_a.rank4_logits))) > 1.0e-4

    privq_cfg = V72ModelConfig.from_preset("5m_rec", is_priv_qcritic=True, wire_version=7)
    privq_params = init_model_params(privq_cfg, seed=23, zero_init_v73=False)
    out_q = forward_model(
        privq_params,
        privq_cfg,
        batch["tok_pub"],
        tokens_priv_extra_bf16=batch["tok_priv_ex"],
        tokens_ext_bf16=batch["tok_ext"],
        events_u32=batch["events"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        cand_feat_bf16=batch["cand_feat"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
    )
    assert out_q.action_logits is not None and out_q.action_logits.shape == (2, 32)
    assert out_q.q_rank4_logits is not None and out_q.q_rank4_logits.shape == (2, 32, 4)
    assert out_q.rank4_logits is not None and out_q.rank4_logits.shape == (2, 4, 4)
    for arr in (out_q.action_logits, out_q.q_rank4_logits, out_q.rank4_logits):
        assert bool(jnp.all(jnp.isfinite(arr)))


def test_cpp_v72_config_hpp_declares_5m_rec() -> None:
    """Verify C++ `v72_config.hpp` mirrors `5m_rec` across actor, privq, and name parsers."""
    hpp_text = (
        _REPO_ROOT / "hydra3_cpp" / "include" / "hydra3" / "v72" / "v72_config.hpp"
    ).read_text(encoding="utf-8")
    assert "v72_actor_5m_rec_config()" in hpp_text
    assert "v72_priv_qcritic_5m_rec_config()" in hpp_text
    assert re.search(r'arch\s*==\s*"5m_rec"', hpp_text) is not None
    assert re.search(r'actor_arch\s*==\s*"5m_rec"', hpp_text) is not None
    m_fn = re.search(r"v72_actor_5m_rec_config\(\).*?\}", hpp_text, flags=re.DOTALL)
    assert m_fn is not None
    body = m_fn.group(0)
    for token in (
        "c.depth = 4;",
        "c.rec_core_start = 1;",
        "c.rec_core_len = 2;",
        "c.rec_loops = 2;",
    ):
        assert token in body


def test_path_b_cli_defaults_and_thread_cap() -> None:
    """Verify Path-B CLI normalization and Zen-4 16t thread cap with explicit override."""
    ap = eval_search_tpu.build_arg_parser()
    ns = ap.parse_args(
        [
            "--cand-ckpt",
            "/tmp/cand.safetensors",
            "--opp-type",
            "mortal0308",
            "--search-mode",
            "path_b",
        ]
    )
    cfg = eval_search_tpu.SearchEvalConfig.from_namespace(ns)
    assert cfg.search_mode == "design_c_2stage"
    assert cfg.skip_stage1_privq is True
    assert cfg.open_leaf_mode == "vpub_actor"
    assert cfg.num_threads == 0

    # Zen-4 Colab TPU v6e-1 (44 vCPUs / 22 physical cores): cap at 16t instead of 24t.
    assert eval_search_tpu._resolve_belief_search_threads(0, cpu_count=44) == 16
    assert eval_search_tpu._resolve_belief_search_threads(0, cpu_count=32) == 16
    assert eval_search_tpu._resolve_belief_search_threads(0, cpu_count=24) == 16
    assert eval_search_tpu._resolve_belief_search_threads(0, cpu_count=16) == 8
    assert eval_search_tpu._resolve_belief_search_threads(0, cpu_count=8) == 4
    # Explicit CLI --num-threads always wins.
    assert eval_search_tpu._resolve_belief_search_threads(22, cpu_count=44) == 22
    assert eval_search_tpu._resolve_belief_search_threads(6, cpu_count=44) == 6
    ns_exp = ap.parse_args(
        [
            "--cand-ckpt",
            "/tmp/cand.safetensors",
            "--opp-type",
            "mortal0308",
            "--search-mode",
            "path_b",
            "--num-threads",
            "12",
        ]
    )
    assert eval_search_tpu.SearchEvalConfig.from_namespace(ns_exp).num_threads == 12


def test_async_h2d_pipeline_overlap_and_bit_exactness() -> None:
    """Verify `_AsyncStage2H2DPipeline` overlaps chunk i+1 staging behind chunk i drain bit-exactly."""
    items = list(range(6))
    sync_out: list[int] = []
    eval_search_tpu._AsyncStage2H2DPipeline(None).run_pipelined(
        items,
        lambda x: lambda v=x: v * v + 3,
        lambda _item, res: sync_out.append(int(res)),
    )

    events: list[tuple[str, int]] = []
    stage_lock = threading.Lock()
    async_out: list[int] = []
    with ThreadPoolExecutor(max_workers=1) as ex:
        pipe = eval_search_tpu._AsyncStage2H2DPipeline(ex)

        def _make_runner(x: int) -> Any:
            def _run() -> int:
                with stage_lock:
                    events.append(("stage", x))
                return x * x + 3

            return _run

        def _drain(x: int, res: int) -> None:
            time.sleep(0.002)
            with stage_lock:
                events.append(("drain", x))
            async_out.append(int(res))

        pipe.run_pipelined(items, _make_runner, _drain)

    assert async_out == sync_out
    # Because chunk i+1 is submitted before draining chunk i, chunk 1 stages before chunk 0 drains.
    idx_stage_1 = events.index(("stage", 1))
    idx_drain_0 = events.index(("drain", 0))
    assert idx_stage_1 < idx_drain_0, f"Expected overlap of stage(1) before drain(0), got {events}"


def test_path_b_async_h2d_and_host_prefetch_bit_exact_parity() -> None:
    """Verify async H2D + subwave host prefetch matches sync bit-for-bit across vpub/boot/styles/infonce."""
    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    payoff = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)

    def _actor_fn(
        params: Any, tok_u16: Any, _ev: Any, _el: Any, _db: Any, lc: Any, _ban: Any
    ) -> Any:
        bias = int(params)
        return ((tok_u16[:, 0, 0].astype(jnp.int32) + bias) % jnp.maximum(lc, 1)).astype(jnp.int32)

    def _vpub_fn(_params: Any, tok_u16: Any, _ev: Any, _el: Any) -> Any:
        base = (tok_u16[:, 0, 0].astype(jnp.float32) % 31.0) * np.float32(0.01)
        offsets = jnp.array([0.1, 0.2, 0.3, 0.4], dtype=jnp.float32)
        return base[:, None] + offsets[None, :]

    def _boot_fn(_params: Any, tok_u16: Any, priv_u16: Any, _ev: Any, _el: Any, rel_h: Any) -> Any:
        return (
            (tok_u16[:, 0, 0].astype(jnp.float32) % 29.0) * np.float32(0.01)
            + (priv_u16[:, 0, 0].astype(jnp.float32) % 13.0) * np.float32(0.005)
            + rel_h.astype(jnp.float32) * np.float32(0.02)
        )

    def _ic_score_fn(_params: Any, enc_in: Any, w_in: Any) -> Any:
        return (
            jnp.mean(w_in.astype(jnp.float32), axis=(-2, -1))
            + jnp.mean(enc_in.astype(jnp.float32), axis=(-2, -1))[:, None]
        )

    n_roots = 10
    k_w = 2
    sl_m = np.zeros((n_roots, 32), dtype=np.bool_)
    for g in range(n_roots):
        sl_m[g, 0] = True
        sl_m[g, 1] = True
        if g % 2 == 0:
            sl_m[g, 2] = True
    deep_mask = np.array([(g % 3 == 0) for g in range(n_roots)], dtype=np.bool_)
    rng = np.random.default_rng(2026)
    worlds_map: dict[int, tuple[bytes, np.ndarray, np.ndarray, np.ndarray]] = {}
    for g in range(n_roots):
        w_u8 = rng.integers(0, 3, size=(k_w, 4, 37), dtype=np.uint8)
        wv_u8 = np.ones((k_w,), dtype=np.uint8)
        aids = np.arange(32, dtype=np.int32) + g * 40
        worlds_map[g] = (f"state_{g}".encode(), w_u8, wv_u8, aids)

    for open_leaf_mode, style_mode, style_params in (
        ("vpub_actor", "root", []),
        ("vpub_actor", "world", [3, 5]),
        ("privq", "root", [2]),
    ):
        results: list[dict[str, np.ndarray]] = []
        seeds_seen: list[list[int]] = []
        for use_async in (False, True):
            sp = _FakeSearchPool(batch_size=16)
            ad = eval_search_tpu.NativeBeliefSearchAdapter(
                mext=None,
                eval_pool=None,
                search_pool_cpp=sp,
                stage2_actor_fn=_actor_fn,
                stage2_boot_fn=_boot_fn,
                stage2_vpub_fn=_vpub_fn,
                actor_params=1,
                style_actor_params=style_params,
                rollout_style_mode=style_mode,
                privq_boot_params=0,
                vpub_params=0,
                payoff=payoff,
                sharding=sh,
                s2_cap=16,
                s2_buckets=(4, 8, 16),
                seed=777,
                open_leaf_mode=open_leaf_mode,
                is_cpu_platform=True,
                async_h2d=use_async,
            )
            ad._last_worlds = dict(worlds_map)
            try:
                out = ad.rollout_shortlist(
                    np.arange(n_roots, dtype=np.int32),
                    sl_m,
                    k_w,
                    rollout_depth=2,
                    oorasu_rollout_depth=3,
                    deep_root_mask=deep_mask,
                    open_leaf_mode=open_leaf_mode,
                )
                results.append(out)
                seeds_seen.append(list(sp.seen_seeds))
            finally:
                ad.close()
        assert seeds_seen[0] == seeds_seen[1], (
            f"Wave seeds diverged for {open_leaf_mode}/{style_mode}"
        )
        assert np.array_equal(results[0]["u_leaf"], results[1]["u_leaf"])
        assert np.array_equal(results[0]["leaf_latched"], results[1]["leaf_latched"])
        assert float(np.max(np.abs(results[0]["u_leaf"]))) > 0.0

    # Pipelined InfoNCE rescoring (n_real=150 > 128 triggers 2 chunks) bit-exact sync vs async.
    n_ic = 150
    enc_h = rng.normal(0.0, 0.5, size=(n_ic, 39, 16)).astype(np.float32)
    w_prop = rng.integers(0, 4, size=(n_ic, 4, 4, 37), dtype=np.uint8)
    ic_scores: list[np.ndarray] = []
    for use_async in (False, True):
        sp = _FakeSearchPool(batch_size=16)
        ad_ic = eval_search_tpu.NativeBeliefSearchAdapter(
            mext=None,
            eval_pool=None,
            search_pool_cpp=sp,
            stage2_actor_fn=_actor_fn,
            actor_params=1,
            payoff=payoff,
            sharding=sh,
            s2_cap=16,
            infonce_score_fn=_ic_score_fn,
            infonce_params=0,
            k_prop=4,
            is_cpu_platform=True,
            async_h2d=use_async,
        )
        try:
            ic_scores.append(ad_ic._score_worlds_infonce(enc_h, w_prop, n_ic))
        finally:
            ad_ic.close()
    assert np.array_equal(ic_scores[0], ic_scores[1])


def main() -> int:
    tests = (
        test_5m_rec_config_param_budget_and_ckpt_inference,
        test_5m_rec_forward_cpu_actor_and_privq,
        test_cpp_v72_config_hpp_declares_5m_rec,
        test_path_b_cli_defaults_and_thread_cap,
        test_async_h2d_pipeline_overlap_and_bit_exactness,
        test_path_b_async_h2d_and_host_prefetch_bit_exact_parity,
    )
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
