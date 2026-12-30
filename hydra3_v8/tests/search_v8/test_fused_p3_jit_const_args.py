from __future__ import annotations

from ._common import (
    _TAIL_COALESCE_MAX_ACT,
    _TAIL_COALESCE_MAX_PUB,
    _TAIL_COALESCE_MAX_SUM,
    Any,
    V8SearchConfig,
    _mock_soa_flat_part_slices,
    _simplified_const_hoisting_enabled,
    build_bound_rollout_bucket_jits,
    build_fused_portfolio_rollout_jits,
    build_rollout_bucket_jits,
    ensure_tpu_import_path,
    np,
    patch,
    warmup_v8_tpu_buckets,
)
from ._helpers_wave141b import _wave141b_sections3_4


def test_wave141b_fused_p3_single_jit_and_const_args_parity() -> None:
    """Verify Wave-141B closure-bound const_args, P=3 single-JIT super-wave, and fast step parity."""
    import os

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    ensure_tpu_import_path()
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import CAND_FEAT_COLS_V73, TOK_EXT_COLS_V73, V72ModelConfig
    from hydra3_tpu.eval_tpu import pack_eval_infer_params
    from hydra3_tpu.safetensors_io import init_model_params

    # 1) Verify raised tail coalescing thresholds and env-var toggle for fuse_portfolio_waves.
    assert (_TAIL_COALESCE_MAX_ACT, _TAIL_COALESCE_MAX_PUB, _TAIL_COALESCE_MAX_SUM) == (
        256,
        256,
        1024,
    )
    with patch.dict(os.environ, {"HYDRA3_V8_FUSE_PORTFOLIO_WAVES": "0"}):
        assert V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st").fuse_portfolio_waves is False
        assert (
            V8SearchConfig(
                cand_ckpt="a.st", opp_ckpt="b.st", fuse_portfolio_waves=True
            ).fuse_portfolio_waves
            is True
        )
    with patch.dict(os.environ, {"HYDRA3_V8_FUSE_PORTFOLIO_WAVES": "1"}):
        assert V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st").fuse_portfolio_waves is True

    class _SlicesMext:
        @staticmethod
        def flat_part_slices(
            b: int, b_min: int = 0, wire_version: int = 6
        ) -> dict[str, tuple[int, int]]:
            return _mock_soa_flat_part_slices(b, b_min, wire_version)

    def _make_flat_buf(rng_l: np.random.Generator, b_sz: int, wv: int) -> np.ndarray:
        bf16_dt = np.dtype(jnp.bfloat16)
        sl = _mock_soa_flat_part_slices(b_sz, 0, wv)
        tot_w = sl["total_words"][1]
        buf = np.zeros((tot_w,), dtype=np.uint32)
        s_mt = sl["maj_tok_u16"][0]
        tok_f = rng_l.normal(0.0, 0.5, size=(b_sz, 39, 128)).astype(bf16_dt)
        buf[s_mt : s_mt + (b_sz * 39 * 128) // 2] = tok_f.reshape(-1).view(np.uint32)
        if wv in (7, 8):
            s_ext = sl["maj_tok_ext_u16"][0]
            ext_f = rng_l.normal(0.0, 0.5, size=(b_sz, 39, TOK_EXT_COLS_V73)).astype(bf16_dt)
            buf[s_ext : s_ext + (b_sz * 39 * TOK_EXT_COLS_V73) // 2] = ext_f.reshape(-1).view(
                np.uint32
            )
        if wv == 7:
            s_cf = sl["maj_cand_feat_u16"][0]
            cf_f = rng_l.normal(0.0, 0.5, size=(b_sz, 32, CAND_FEAT_COLS_V73)).astype(bf16_dt)
            buf[s_cf : s_cf + (b_sz * 32 * CAND_FEAT_COLS_V73) // 2] = cf_f.reshape(-1).view(
                np.uint32
            )
        max_ev = 96 if wv == 7 else 72
        s_ev = sl["maj_ev_u32"][0]
        buf[s_ev : s_ev + b_sz * max_ev] = rng_l.integers(
            0, 64, size=(b_sz * max_ev,), dtype=np.uint32
        )
        s_db = sl["maj_desc_bk_i8"][0]
        db_i8 = rng_l.integers(0, 34, size=(b_sz, 32, 16), dtype=np.int8)
        buf[s_db : s_db + b_sz * 128] = db_i8.reshape(-1).view(np.uint32)
        s_meta = sl["meta_i32"][0]
        buf[s_meta : s_meta + b_sz] = rng_l.integers(1, 8, size=(b_sz,), dtype=np.uint32)
        buf[s_meta + b_sz : s_meta + 2 * b_sz] = rng_l.integers(
            2, 12, size=(b_sz,), dtype=np.uint32
        )
        return buf

    # 2) Real JAX bit-exact parity: closure-bound const_args JIT + P=3 single-JIT super-wave
    #    (homogeneous AND heterogeneous v8/v6 portfolio) invoked directly with raw np.ndarray!
    rng = np.random.default_rng(1410141)
    b_sz = 4
    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)

    for wv in (6, 7, 8):
        cfg_m = V72ModelConfig(
            width=256,
            depth=2,
            heads=4,
            ff_dim=512,
            wire_version=wv,
            enable_cand_direct=(wv == 7),
        )
        params = jax.device_put(init_model_params(cfg_m, seed=141 + wv), sh)
        inf_p = pack_eval_infer_params(params, cfg_m, None)
        leg_jits, splits_leg = build_rollout_bucket_jits(_SlicesMext(), cfg_m, {}, (b_sz,), wv)
        bnd_jits, splits_bnd = build_bound_rollout_bucket_jits(
            _SlicesMext(), cfg_m, {}, inf_p, (b_sz,), wv
        )
        assert splits_bnd == splits_leg
        flat_np = _make_flat_buf(rng, b_sz, wv)
        act_leg = np.asarray(leg_jits[b_sz](inf_p, jnp.asarray(flat_np)), dtype=np.int32)
        # Direct raw np.ndarray into closure-bound const_args JIT (no jax.device_put wrapper!).
        if _simplified_const_hoisting_enabled():
            act_bnd = np.asarray(bnd_jits[b_sz](flat_np), dtype=np.int32)
            np.testing.assert_array_equal(act_bnd, act_leg)
            # Verify simplified-constants hoisting keeps weights in const_args (0 HLO literal bloat).
            bnd_lower = bnd_jits[b_sz].lower(flat_np)
            const_args_bnd = getattr(getattr(bnd_lower, "_lowering", None), "const_args", None)
            assert const_args_bnd is not None and len(const_args_bnd) > 0, (
                f"wv={wv}: expected hoisted const_args > 0"
            )
            assert len(bnd_lower.as_text()) < 500_000, "unexpected HLO literal bloat in bound JIT"
        else:
            assert bnd_jits == {}

    # Verify fallback when _simplified_const_hoisting_enabled() is False: ZERO HLO literal bloat!
    cfg_fb = V72ModelConfig(width=256, depth=2, heads=4, ff_dim=512, wire_version=8)
    p_fb = tuple(
        pack_eval_infer_params(
            jax.device_put(init_model_params(cfg_fb, seed=500 + idx), sh), cfg_fb, None
        )
        for idx in range(3)
    )
    flat_fb = tuple(_make_flat_buf(rng, b_sz, 8) for _ in range(3))
    with patch("hydra3_v8._runtime._simplified_const_hoisting_enabled", return_value=False):
        bnd_off, _ = build_bound_rollout_bucket_jits(_SlicesMext(), cfg_fb, {}, p_fb[0], (b_sz,), 8)
        assert bnd_off == {}, "bound JITs must be skipped when const hoisting is off"
        fused_off = build_fused_portfolio_rollout_jits(
            _SlicesMext(), (cfg_fb, cfg_fb, cfg_fb), ({}, {}, {}), p_fb, (b_sz,), 8
        )
        hlo_off = fused_off[b_sz].lower(*flat_fb).as_text()
        # Explicit-param fused JIT passes weights as runtime %arg params (no multi-MB hex literals!).
        assert len(hlo_off) < 1_000_000, f"HLO literal bloat when hoisting off: {len(hlo_off)} B"
        out_off = np.asarray(fused_off[b_sz](*flat_fb), dtype=np.int32)
        assert out_off.shape == (3, b_sz)
        sep_fb = build_rollout_bucket_jits(_SlicesMext(), cfg_fb, {}, (b_sz,), 8)[0][b_sz]
        for m_i in range(3):
            np.testing.assert_array_equal(
                out_off[m_i], np.asarray(sep_fb(p_fb[m_i], flat_fb[m_i]), dtype=np.int32)
            )

    # Homogeneous P=3 and heterogeneous (v8, v6, v8) P=3 single-JIT super-wave parity.
    cfg_v8 = V72ModelConfig(width=256, depth=2, heads=4, ff_dim=512, wire_version=8)
    cfg_v6 = V72ModelConfig(width=256, depth=2, heads=4, ff_dim=512, wire_version=6)
    for label, p_cfgs in (
        ("homo_v8", (cfg_v8, cfg_v8, cfg_v8)),
        ("hetero_v8_v6_v8", (cfg_v8, cfg_v6, cfg_v8)),
    ):
        p_infs = tuple(
            pack_eval_infer_params(
                jax.device_put(init_model_params(c, seed=241 + idx), sh), c, None
            )
            for idx, c in enumerate(p_cfgs)
        )
        p_ops = ({}, {}, {})
        sep_jits = [
            build_rollout_bucket_jits(_SlicesMext(), c, {}, (b_sz,), 8)[0][b_sz] for c in p_cfgs
        ]
        fused_jits = build_fused_portfolio_rollout_jits(
            _SlicesMext(), p_cfgs, p_ops, p_infs, (b_sz,), 8
        )
        flats_3 = tuple(_make_flat_buf(rng, b_sz, 8) for _ in range(3))
        out_fused = np.asarray(fused_jits[b_sz](*flats_3), dtype=np.int32)
        assert out_fused.shape == (3, b_sz), f"{label}: unexpected shape {out_fused.shape}"
        if _simplified_const_hoisting_enabled():
            fused_lower = fused_jits[b_sz].lower(*flats_3)
            const_args_f = getattr(getattr(fused_lower, "_lowering", None), "const_args", None)
            assert const_args_f is not None and len(const_args_f) > 0, (
                f"{label}: expected hoisted fused const_args > 0"
            )
            assert len(fused_lower.as_text()) < 1_000_000, (
                f"{label}: unexpected HLO literal bloat in fused JIT"
            )
        for m_i in range(3):
            out_sep = np.asarray(sep_jits[m_i](p_infs[m_i], flats_3[m_i]), dtype=np.int32)
            np.testing.assert_array_equal(
                out_fused[m_i], out_sep, err_msg=f"{label} model {m_i} diverged"
            )

    # Verify warmup_v8_tpu_buckets warms bound + fused JITs with raw np.ndarray on single-device
    # and skips redundant unbound jits_by_cfg compiles.
    wu_bound_types: list[tuple[int, type[Any]]] = []
    wu_fused_types: list[tuple[int, tuple[type[Any], ...]]] = []
    wu_unbound_hits = [0]

    def _mk_wu_bnd(m_i: int) -> dict[int, Any]:
        return {
            4: lambda arr: (
                wu_bound_types.append((m_i, type(arr))),
                jnp.zeros((4,), dtype=jnp.int32),
            )[1]
        }

    warmup_v8_tpu_buckets(
        root_jit=lambda *_a: jnp.zeros((1,), dtype=jnp.float32),
        hero_fwd_p={},
        hero_buckets=(2,),
        wire_v=8,
        jits_by_cfg={
            cfg_v8: {
                4: lambda *_a: (
                    wu_unbound_hits.__setitem__(0, wu_unbound_hits[0] + 1),
                    jnp.zeros((4,)),
                )[1]
            }
        },
        portfolio_cfgs=(cfg_v8, cfg_v8, cfg_v8),
        portfolio_infs=({}, {}, {}),
        rollout_buckets=(4,),
        pub_splits={4: (8, 16)},
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        hero_width=256,
        k_prop=8,
        sh=sh,
        portfolio_bound_jits=(_mk_wu_bnd(0), _mk_wu_bnd(1), _mk_wu_bnd(2)),
        fused_portfolio_jits={
            4: lambda *arrs: (
                wu_fused_types.append((len(arrs), tuple(type(a) for a in arrs))),
                jnp.zeros((3, 4), dtype=jnp.int32),
            )[1]
        },
    )
    assert wu_unbound_hits[0] == 0
    assert wu_bound_types == [(0, np.ndarray), (1, np.ndarray), (2, np.ndarray)]
    assert wu_fused_types == [(3, (np.ndarray, np.ndarray, np.ndarray))]

    _wave141b_sections3_4(
        _SlicesMext,
        sh,
    )
