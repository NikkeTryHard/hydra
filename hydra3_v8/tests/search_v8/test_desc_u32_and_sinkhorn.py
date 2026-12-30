from __future__ import annotations

from ._common import (
    _REPO_ROOT,
    Path,
    b1_sinkhorn_probs_from_logits,
    build_rollout_bucket_jits,
    np,
    sys,
    types,
)


def test_wave9_direct_desc_u32_parity_qb4_and_zero_i8_stablehlo() -> None:
    """Verify bit-exact `desc_u32` parity (`edit_scorer` + `per_tile`), P2-5 qb4 routing, and zero-`i8` TPU StableHLO."""
    import importlib.util
    import os
    import re

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

    tpu_pkg = str(Path(_REPO_ROOT) / "hydra3_tpu")
    if tpu_pkg not in sys.path:
        sys.path.insert(0, tpu_pkg)
    if importlib.util.find_spec("safetensors") is None and "safetensors" not in sys.modules:
        st_mod = types.ModuleType("safetensors")
        st_mod.safe_open = None  # type: ignore[attr-defined]
        st_np = types.ModuleType("safetensors.numpy")
        st_np.load_file = None  # type: ignore[attr-defined]
        st_np.save_file = None  # type: ignore[attr-defined]
        st_mod.numpy = st_np  # type: ignore[attr-defined]
        sys.modules["safetensors"] = st_mod
        sys.modules["safetensors.numpy"] = st_np

    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import CAND_FEAT_COLS_V73, TOK_EXT_COLS_V73, V72ModelConfig
    from hydra3_tpu.eval_tpu import pack_eval_infer_params
    from hydra3_tpu.kernels.dispatch import make_kernel_ops
    from hydra3_tpu.kernels.edit_scorer_vmem import (
        _pack_desc_all_k_auto,
        _pack_desc_all_k_sb_auto,
        edit_scorer_all_k_vmem,
    )
    from hydra3_tpu.model import desc_bk_to_readout_idx, forward_model
    from hydra3_tpu.safetensors_io import init_model_params
    from jax import export

    rng = np.random.default_rng(9001)
    B = 4
    desc_i8 = np.full((B, 32, 16), -1, dtype=np.int8)
    # Rich Mahjong action rows: black/red discards, Ankan (primary_face==-1), Kakan (kind==8, red),
    # red-5 tsumogiri/riichi-tsumogiri, Chi-M with red-5, Pon red, Tsumo, Pass, and -1 illegal slots.
    desc_i8[:, 0, :] = np.array([7, 1, 4, 7, 0, 0, 0, 7, -1, -1, -1, 0, 0, 0, 0, 0], dtype=np.int8)
    desc_i8[:, 1, :] = np.array(
        [35, 1, 4, 13, 1, 0, 0, 13, -1, -1, -1, 1, 0, 0, 0, 0], dtype=np.int8
    )
    desc_i8[:, 2, :] = np.array(
        [59, 7, 4, -1, 0, 0, 0, 22, 22, 22, 22, 1, 0, 0, 0, 0], dtype=np.int8
    )
    desc_i8[:, 3, :] = np.array([41, 8, 4, 4, 1, 0, 0, 4, -1, -1, -1, 1, 0, 0, 0, 0], dtype=np.int8)
    desc_i8[:, 4, :] = np.array([71, 2, 4, 4, 1, 1, 0, 4, -1, -1, -1, 1, 0, 0, 0, 0], dtype=np.int8)
    desc_i8[:, 5, :] = np.array(
        [124, 3, 4, 22, 1, 1, 1, 22, -1, -1, -1, 1, 0, 0, 0, 0], dtype=np.int8
    )
    desc_i8[:, 6, :] = np.array(
        [80, 4, 3, 12, 0, 0, 0, 11, 13, -1, -1, 0, 1, 0, 0, 1], dtype=np.int8
    )
    desc_i8[:, 7, :] = np.array([76, 5, 1, 4, 0, 0, 0, 4, 4, -1, -1, 1, 0, 0, 0, 1], dtype=np.int8)
    desc_i8[:, 8, :] = np.array(
        [73, 10, 4, 31, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0], dtype=np.int8
    )
    desc_i8[:, 9, :] = np.array(
        [84, 0, 4, -1, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0], dtype=np.int8
    )
    # Random full-range signed int8 values in slot 10 to prove exact sign-extension for all [-128, 127].
    desc_i8[:, 10, :] = rng.integers(-128, 128, size=(B, 16), dtype=np.int8)
    desc_u32 = np.ascontiguousarray(desc_i8).view(np.uint32).reshape(B, 32, 4)

    for k_tile in (16, 20):
        idx_i8 = np.asarray(desc_bk_to_readout_idx(jnp.asarray(desc_i8), k_tile))
        idx_u32 = np.asarray(desc_bk_to_readout_idx(jnp.asarray(desc_u32), k_tile))
        np.testing.assert_array_equal(idx_i8, idx_u32)

    valid_bk = jnp.asarray(np.arange(32)[None, :] < np.array([10, 8, 6, 10])[:, None])
    np.testing.assert_array_equal(
        np.asarray(_pack_desc_all_k_auto(jnp.asarray(desc_i8), valid_bk, 1, n_sb=4)),
        np.asarray(_pack_desc_all_k_auto(jnp.asarray(desc_u32), valid_bk, 1, n_sb=4)),
    )
    np.testing.assert_array_equal(
        np.asarray(_pack_desc_all_k_sb_auto(jnp.asarray(desc_i8), valid_bk, 1, n_sub=1)),
        np.asarray(_pack_desc_all_k_sb_auto(jnp.asarray(desc_u32), valid_bk, 1, n_sub=1)),
    )

    tok = jnp.asarray(rng.standard_normal((B, 39, 128)).astype(np.float32), dtype=jnp.bfloat16)
    tok_ext = jnp.asarray(
        rng.standard_normal((B, 39, TOK_EXT_COLS_V73)).astype(np.float32), dtype=jnp.bfloat16
    )
    cf = jnp.asarray(
        rng.standard_normal((B, 32, CAND_FEAT_COLS_V73)).astype(np.float32), dtype=jnp.bfloat16
    )
    ev = jnp.zeros((B, 96), dtype=jnp.uint32)
    el = jnp.zeros((B,), dtype=jnp.int32)
    lc = jnp.array([10, 8, 6, 10], dtype=jnp.int32)

    for mode, cand_dir, k_tile in (
        ("edit_scorer", False, 20),
        ("edit_scorer", True, 20),
        ("per_tile", False, 20),
        ("per_tile", False, 16),
    ):
        cfg = V72ModelConfig(
            width=128,
            depth=2,
            heads=2,
            ff_dim=256,
            wire_version=7,
            enable_event_gru=False,
            enable_cand_direct=cand_dir,
            readout_mode=mode,
            readout_tile_slots=k_tile,
        )
        params = init_model_params(cfg, seed=13)
        o_i8 = forward_model(
            params,
            cfg,
            tok,
            tokens_ext_bf16=tok_ext,
            events_u32=ev,
            event_lens=el,
            desc_bk=jnp.asarray(desc_i8),
            cand_feat_bf16=cf,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
        )
        o_u32 = forward_model(
            params,
            cfg,
            tok,
            tokens_ext_bf16=tok_ext,
            events_u32=ev,
            event_lens=el,
            desc_bk=None,
            desc_u32=jnp.asarray(desc_u32),
            cand_feat_bf16=cf,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
        )
        assert o_i8.action_logits is not None and o_u32.action_logits is not None
        max_diff = float(
            np.max(np.abs(np.asarray(o_i8.action_logits) - np.asarray(o_u32.action_logits)))
        )
        assert max_diff == 0.0, f"mode={mode} cand_dir={cand_dir} k={k_tile} diff={max_diff}"

    def _strip_backend_cfg(mlir_text: str) -> str:
        return re.sub(
            r'backend_config = "(?:\\.|[^"\\])*"', 'backend_config = "<omitted>"', mlir_text
        )

    i8_re = re.compile(r"x[su]?i8\b|tensor<[^>]*\b[su]?i8>")

    # P2-5: 24-ch qb4 (`use_q_opp_rank4=True`) accepts both `desc_u32=` and `uint32 desc_bk=` with zero i8/bitcast.
    cfg_qb4 = V72ModelConfig(
        width=128,
        depth=2,
        heads=2,
        ff_dim=256,
        wire_version=7,
        is_priv_qcritic=True,
        enable_dist_q_rank4=True,
        enable_qboost_4seat=True,
    )
    params_qb4 = init_model_params(cfg_qb4, seed=5)
    p_av = jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), params_qb4)
    enc_av = jax.ShapeDtypeStruct((6, 39, 128), jnp.bfloat16)
    enc_sb_av = jax.ShapeDtypeStruct((2, 128, 128), jnp.bfloat16)
    du_av = jax.ShapeDtypeStruct((6, 32, 4), jnp.uint32)
    lc_av = jax.ShapeDtypeStruct((6,), jnp.int32)
    cf_av = jax.ShapeDtypeStruct((6, 32, 16), jnp.bfloat16)
    for fn_qb4, args_qb4 in (
        (
            lambda p, e, d, l_c, c_f: edit_scorer_all_k_vmem(
                p,
                cfg_qb4,
                e,
                desc_u32=d,
                cand_feat_bf16=c_f,
                legal_counts=l_c,
                return_dense_bk=True,
                return_q_opp_rank4=True,
            ),
            (p_av, enc_av, du_av, lc_av, cf_av),
        ),
        (
            lambda p, e, d, l_c, c_f: edit_scorer_all_k_vmem(
                p,
                cfg_qb4,
                e,
                desc_bk=d,
                cand_feat_bf16=c_f,
                legal_counts=l_c,
                return_dense_bk=True,
                return_q_opp_rank4=True,
            ),
            (p_av, enc_av, du_av, lc_av, cf_av),
        ),
        (
            lambda p, esb, d, l_c, c_f: edit_scorer_all_k_vmem(
                p,
                cfg_qb4,
                None,
                desc_u32=d,
                cand_feat_bf16=c_f,
                legal_counts=l_c,
                return_dense_bk=True,
                return_q_opp_rank4=True,
                enc_sb=esb,
                orig_B=6,
            ),
            (p_av, enc_sb_av, du_av, lc_av, cf_av),
        ),
        (
            lambda p, esb, d, l_c, c_f: edit_scorer_all_k_vmem(
                p,
                cfg_qb4,
                None,
                desc_bk=d,
                cand_feat_bf16=c_f,
                legal_counts=l_c,
                return_dense_bk=True,
                return_q_opp_rank4=True,
                enc_sb=esb,
                orig_B=6,
            ),
            (p_av, enc_sb_av, du_av, lc_av, cf_av),
        ),
    ):
        mlir_qb4 = _strip_backend_cfg(
            export.export(jax.jit(fn_qb4), platforms=("tpu",))(*args_qb4).mlir_module()
        )
        assert not i8_re.search(mlir_qb4), "Unexpected i8 tensor type in P2-5 qb4 TPU StableHLO"
        assert "stablehlo.bitcast_convert" not in mlir_qb4

    # Offline TPU StableHLO verification of `build_rollout_bucket_jits` `_step`: ZERO i8 / bitcast on desc_u32!
    class _MockSlicesMext:
        def flat_part_slices(
            self, b: int, n_ev_pad: int, wire_version: int = 7
        ) -> dict[str, tuple[int, int]]:
            del n_ev_pad
            off = 0
            out: dict[str, tuple[int, int]] = {}

            def _add(k: str, n_u32: int) -> None:
                nonlocal off
                out[k] = (off, n_u32)
                off += n_u32

            _add("maj_tok_u16", (b * 39 * 128) // 2)
            if wire_version >= 7:
                _add("maj_tok_ext_u16", (b * 39 * TOK_EXT_COLS_V73) // 2)
                _add("maj_cand_feat_u16", (b * 32 * CAND_FEAT_COLS_V73) // 2)
            _add("maj_ev_u32", b * (96 if wire_version >= 7 else 72))
            _add("maj_desc_bk_i8", b * 128)
            _add("meta_i32", 2 * b)
            out["total_words"] = (0, off)
            return out

    for cfg_tpu in (
        V72ModelConfig(
            width=256,
            depth=6,
            heads=4,
            ff_dim=768,
            wire_version=7,
            enable_cand_direct=True,
            readout_mode="edit_scorer",
        ),
        V72ModelConfig(
            width=256,
            depth=6,
            heads=4,
            ff_dim=768,
            wire_version=7,
            readout_mode="per_tile",
            readout_tile_slots=20,
        ),
    ):
        p_tpu = init_model_params(cfg_tpu, seed=0)
        _, ops_tpu = make_kernel_ops(
            "tier2", interpret=False, directed_graph_bias=cfg_tpu.directed_graph_bias
        )
        sw_tpu = ops_tpu["rollout_mega_6l"].pack_weights(p_tpu, cfg_tpu)
        inf_tpu = pack_eval_infer_params(p_tpu, cfg_tpu, sw_tpu)
        jits_tpu, splits_tpu = build_rollout_bucket_jits(
            _MockSlicesMext(), cfg_tpu, ops_tpu, (128,), 7
        )
        _, tot_w = splits_tpu[128]
        flat_av = jax.ShapeDtypeStruct((tot_w,), jnp.uint32)
        inf_av = jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), inf_tpu)
        mlir_step = _strip_backend_cfg(
            export.export(jits_tpu[128], platforms=("tpu",))(inf_av, flat_av).mlir_module()
        )
        assert not i8_re.search(mlir_step), (
            f"i8 leaked into TPU StableHLO for {cfg_tpu.readout_mode}"
        )
        bc_lines = [ln for ln in mlir_step.splitlines() if "stablehlo.bitcast_convert" in ln]
        for ln in bc_lines:
            assert "128x32x4" not in ln and "16384" not in ln and "i8" not in ln, (
                f"Unexpected desc_u32/i8 bitcast_convert in TPU StableHLO: {ln}"
            )


def test_wave14_b1_sinkhorn_gauge_invariance_and_edge_cases() -> None:
    """Verify exact Sinkhorn row+col shift invariance, marginal conservation, and dummy rows."""
    import os

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    tpu_pkg = str(Path(_REPO_ROOT) / "hydra3_tpu")
    if tpu_pkg not in sys.path:
        sys.path.insert(0, tpu_pkg)
    import jax.numpy as jnp

    rng = np.random.default_rng(14001)
    tok = np.zeros((3, 39, 128), dtype=np.float32)
    # Row 0: realistic mid-kyoku unseen counts, red5 states (own_red, pub_red, unseen), melds [0,1,2].
    unseen_r0 = np.full((34,), 2.0, dtype=np.float32)
    unseen_r0[0] = 0.0  # fully seen tile -> uniform 0.25
    unseen_r0[4] = 3.0  # 5m: own_red=1 -> blk=3, red=0
    unseen_r0[13] = 2.0  # 5p: pub_red=1 -> blk=2, red=0
    unseen_r0[22] = 3.0  # 5s: neither seen -> blk=2, red=1
    tok[0, :34, 5] = unseen_r0 * 0.25
    tok[0, 4, 1] = 1.0  # own_red 5m
    tok[0, 13, 6] = 1.0  # pub_red 5p
    tok[0, 35, 32] = 0.0  # opp 0: 0 melds -> 13 tiles
    tok[0, 36, 32] = 0.25  # opp 1: 1 meld -> 10 tiles
    tok[0, 37, 32] = 0.50  # opp 2: 2 melds -> 7 tiles
    # Row 1: synthetic test where sum(opp_sz) = 39 > tot_u = 16 -> scales opp_sz cleanly.
    tok[1, :4, 5] = 1.0  # 4 tiles * 4 = 16 unseen
    tok[1, 35:38, 32] = 0.0
    # Row 2: padded all-zero dummy row -> exact uniform 0.25, zero NaNs.

    logits = rng.normal(0.0, 1.5, size=(3, 4, 37)).astype(np.float32)
    a_z = rng.normal(0.0, 6.0, size=(3, 4, 1)).astype(np.float32)
    b_t = rng.normal(0.0, 6.0, size=(3, 1, 37)).astype(np.float32)
    tok_bf = jnp.asarray(tok, dtype=jnp.bfloat16)

    p_base = np.asarray(b1_sinkhorn_probs_from_logits(jnp.asarray(logits), tok_bf), np.float32)
    p_shift = np.asarray(
        b1_sinkhorn_probs_from_logits(jnp.asarray(logits + a_z + b_t), tok_bf), np.float32
    )
    assert bool(np.all(np.isfinite(p_base))) and bool(np.all(np.isfinite(p_shift)))
    assert float(np.max(np.abs(p_shift - p_base))) < 1.0e-5
    np.testing.assert_allclose(np.sum(p_base, axis=1), 1.0, atol=1.0e-5)
    assert float(np.min(p_base)) >= 0.0 and float(np.max(p_base)) <= 1.0 + 1.0e-6
    # Fully seen tile (face 0), seen red5s (34, 35), and padded row 2 return exact uniform 0.25.
    np.testing.assert_allclose(p_base[0, :, 0], 0.25, atol=1.0e-6)
    np.testing.assert_allclose(p_base[0, :, 34], 0.25, atol=1.0e-6)
    np.testing.assert_allclose(p_base[0, :, 35], 0.25, atol=1.0e-6)
    np.testing.assert_allclose(p_base[2], 0.25, atol=1.0e-6)
    # Verify exact row-sum conservation on Row 0 (opp_sz=[13, 10, 7], wall=tot_u - 30).
    col0 = np.concatenate([unseen_r0, np.array([0.0, 0.0, 1.0], dtype=np.float32)])
    col0[22] = 2.0
    exp_rows0 = np.array([13.0, 10.0, 7.0, float(np.sum(col0)) - 30.0], dtype=np.float32)
    np.testing.assert_allclose(p_base[0] @ col0, exp_rows0, atol=1.0e-4)
