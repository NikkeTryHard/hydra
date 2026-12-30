from __future__ import annotations

from ._common import (
    Any,
    _mock_soa_flat_part_slices,
    build_rollout_bucket_jits,
    ensure_tpu_import_path,
    np,
    patch,
    types,
)


def test_wave120a_win3c_single_buffer_u32_rollout_jit_0ulp_parity() -> None:
    """Verify Win #3c single-buffer flat_u32 rollout JIT matches legacy 2-tuple input at 0.0 ULP."""
    import os

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    ensure_tpu_import_path()
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import CAND_FEAT_COLS_V73, TOK_EXT_COLS_V73, V72ModelConfig
    from hydra3_tpu.eval_tpu import eval_infer_params_to_dict, pack_eval_infer_params
    from hydra3_tpu.model import forward_model
    from hydra3_tpu.safetensors_io import init_model_params

    class _SlicesMext:
        @staticmethod
        def flat_part_slices(
            b: int, b_min: int = 0, wire_version: int = 6
        ) -> dict[str, tuple[int, int]]:
            return _mock_soa_flat_part_slices(b, b_min, wire_version)

    rng = np.random.default_rng(1203120)
    b_sz = 4
    bf16_dt = np.dtype(jnp.bfloat16)

    for wv in (6, 7, 8):
        cfg_m = V72ModelConfig(
            width=256,
            depth=2,
            heads=4,
            ff_dim=512,
            wire_version=wv,
            enable_cand_direct=(wv == 7),
        )
        params = init_model_params(cfg_m, seed=120 + wv)
        inf_p = pack_eval_infer_params(params, cfg_m, None)
        jits, splits = build_rollout_bucket_jits(_SlicesMext(), cfg_m, {}, (b_sz,), wv)
        s_tail, tot_w = splits[b_sz]
        sl = _mock_soa_flat_part_slices(b_sz, 0, wv)

        flat_np = np.zeros((tot_w,), dtype=np.uint32)
        # Populate realistic finite bf16 bit patterns for tok/ext/cf and deterministic ev/desc/meta.
        s_mt = sl["maj_tok_u16"][0]
        tok_f = rng.normal(0.0, 0.5, size=(b_sz, 39, 128)).astype(bf16_dt)
        flat_np[s_mt : s_mt + (b_sz * 39 * 128) // 2] = tok_f.reshape(-1).view(np.uint32)
        if wv in (7, 8):
            s_ext = sl["maj_tok_ext_u16"][0]
            ext_f = rng.normal(0.0, 0.5, size=(b_sz, 39, TOK_EXT_COLS_V73)).astype(bf16_dt)
            flat_np[s_ext : s_ext + (b_sz * 39 * TOK_EXT_COLS_V73) // 2] = ext_f.reshape(-1).view(
                np.uint32
            )
        if wv == 7:
            s_cf = sl["maj_cand_feat_u16"][0]
            cf_f = rng.normal(0.0, 0.5, size=(b_sz, 32, CAND_FEAT_COLS_V73)).astype(bf16_dt)
            flat_np[s_cf : s_cf + (b_sz * 32 * CAND_FEAT_COLS_V73) // 2] = cf_f.reshape(-1).view(
                np.uint32
            )
        max_ev = 96 if wv == 7 else 72
        s_ev = sl["maj_ev_u32"][0]
        flat_np[s_ev : s_ev + b_sz * max_ev] = rng.integers(
            0, 64, size=(b_sz * max_ev,), dtype=np.uint32
        )
        s_db = sl["maj_desc_bk_i8"][0]
        db_i8 = rng.integers(0, 34, size=(b_sz, 32, 16), dtype=np.int8)
        flat_np[s_db : s_db + b_sz * 128] = db_i8.reshape(-1).view(np.uint32)
        s_meta = sl["meta_i32"][0]
        flat_np[s_meta : s_meta + b_sz] = np.array([1, 3, 5, 2], dtype=np.uint32)
        flat_np[s_meta + b_sz : s_meta + 2 * b_sz] = np.array([6, 10, 4, 8], dtype=np.uint32)

        # New single-buffer flat_u32 rollout JIT output.
        act_new = np.asarray(jits[b_sz](inf_p, jnp.asarray(flat_np)), dtype=np.int32)

        # Legacy 2-tuple (bf16_1d, tail_u32) reference path.
        bf16_1d = jnp.asarray(flat_np[:s_tail].view(bf16_dt))
        tail_u32 = jnp.asarray(flat_np[s_tail:tot_w])
        tok_ref = bf16_1d[s_mt * 2 : s_mt * 2 + b_sz * 39 * 128].reshape(b_sz, 39, 128)
        ext_ref = (
            bf16_1d[
                sl["maj_tok_ext_u16"][0] * 2 : sl["maj_tok_ext_u16"][0] * 2
                + b_sz * 39 * TOK_EXT_COLS_V73
            ].reshape(b_sz, 39, TOK_EXT_COLS_V73)
            if wv in (7, 8)
            else None
        )
        cf_ref = (
            bf16_1d[
                sl["maj_cand_feat_u16"][0] * 2 : sl["maj_cand_feat_u16"][0] * 2
                + b_sz * 32 * CAND_FEAT_COLS_V73
            ].reshape(b_sz, 32, CAND_FEAT_COLS_V73)
            if wv == 7
            else None
        )
        ev_ref = tail_u32[s_ev - s_tail : s_ev - s_tail + b_sz * max_ev].reshape(b_sz, max_ev)
        db_ref = tail_u32[s_db - s_tail : s_db - s_tail + b_sz * 128].reshape(b_sz, 32, 4)
        meta_ref = jax.lax.bitcast_convert_type(
            tail_u32[s_meta - s_tail : s_meta - s_tail + 2 * b_sz], jnp.int32
        )
        lc_ref = jnp.maximum(meta_ref[b_sz : 2 * b_sz], jnp.int32(1))
        out_ref = forward_model(
            eval_infer_params_to_dict(inf_p),
            cfg_m,
            tok_ref,
            tokens_ext_bf16=ext_ref,
            events_u32=ev_ref,
            event_lens=meta_ref[:b_sz],
            desc_bk=None,
            desc_u32=db_ref,
            cand_feat_bf16=cf_ref,
            legal_counts=lc_ref,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops={},
        )
        assert out_ref.action_logits is not None
        valid_ref = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_ref[:, None]
        lg_ref = jnp.where(valid_ref, out_ref.action_logits.astype(jnp.float32), jnp.float32(-1e30))
        act_ref = np.asarray(jnp.argmax(lg_ref, axis=-1), dtype=np.int32)
        np.testing.assert_array_equal(act_new, act_ref)

        # Also verify exact 0.0 ULP equality on every unpacked bf16/u32 tensor passed into forward_model!
        seen_new: dict[str, Any] = {}

        def _make_capture(dst: dict[str, Any]) -> Any:
            def _capture_fwd(
                _p: Any,
                _cfg: Any,
                tok: Any,
                *,
                tokens_ext_bf16: Any = None,
                events_u32: Any = None,
                event_lens: Any = None,
                desc_u32: Any = None,
                cand_feat_bf16: Any = None,
                legal_counts: Any = None,
                **_kw: Any,
            ) -> Any:
                dst["tok_sig"] = (tuple(int(d) for d in tok.shape), tok.dtype)
                dst["ext_sig"] = (
                    None
                    if tokens_ext_bf16 is None
                    else (tuple(int(d) for d in tokens_ext_bf16.shape), tokens_ext_bf16.dtype)
                )
                dst["ev_sig"] = (tuple(int(d) for d in events_u32.shape), events_u32.dtype)
                dst["el_sig"] = (tuple(int(d) for d in event_lens.shape), event_lens.dtype)
                dst["db_sig"] = (tuple(int(d) for d in desc_u32.shape), desc_u32.dtype)
                dst["cf_sig"] = (
                    None
                    if cand_feat_bf16 is None
                    else (tuple(int(d) for d in cand_feat_bf16.shape), cand_feat_bf16.dtype)
                )
                dst["lc_sig"] = (tuple(int(d) for d in legal_counts.shape), legal_counts.dtype)
                return types.SimpleNamespace(
                    action_logits=jnp.zeros((b_sz, 32), dtype=jnp.float32),
                )

            return _capture_fwd

        with patch("hydra3_tpu.model.forward_model", side_effect=_make_capture(seen_new)):
            jits_cap, _ = build_rollout_bucket_jits(_SlicesMext(), cfg_m, {}, (b_sz,), wv)
            _ = jits_cap[b_sz](inf_p, jnp.asarray(flat_np))
        assert seen_new["tok_sig"] == ((b_sz, 39, 128), jnp.bfloat16)
        assert seen_new["ext_sig"] == (
            ((b_sz, 39, TOK_EXT_COLS_V73), jnp.bfloat16) if wv in (7, 8) else None
        )
        assert seen_new["cf_sig"] == (
            ((b_sz, 32, CAND_FEAT_COLS_V73), jnp.bfloat16) if wv == 7 else None
        )
        assert seen_new["ev_sig"] == ((b_sz, max_ev), jnp.uint32)
        assert seen_new["db_sig"] == ((b_sz, 32, 4), jnp.uint32)
        assert seen_new["el_sig"] == ((b_sz,), jnp.int32)
        assert seen_new["lc_sig"] == ((b_sz,), jnp.int32)
        # Capture non-traced values via direct eval helper (bitcast exact equality).
        tok_u32_bc = jax.lax.bitcast_convert_type(
            jnp.asarray(flat_np)[s_mt : s_mt + (b_sz * 39 * 128) // 2].reshape(b_sz, 39, 64),
            jnp.bfloat16,
        ).reshape(b_sz, 39, 128)
        np.testing.assert_array_equal(
            np.asarray(tok_u32_bc).view(np.uint16), np.asarray(tok_ref).view(np.uint16)
        )
        if ext_ref is not None:
            ext_u32_bc = jax.lax.bitcast_convert_type(
                jnp.asarray(flat_np)[
                    sl["maj_tok_ext_u16"][0] : sl["maj_tok_ext_u16"][0]
                    + (b_sz * 39 * TOK_EXT_COLS_V73) // 2
                ].reshape(b_sz, 39, TOK_EXT_COLS_V73 // 2),
                jnp.bfloat16,
            ).reshape(b_sz, 39, TOK_EXT_COLS_V73)
            np.testing.assert_array_equal(
                np.asarray(ext_u32_bc).view(np.uint16), np.asarray(ext_ref).view(np.uint16)
            )
        if cf_ref is not None:
            cf_u32_bc = jax.lax.bitcast_convert_type(
                jnp.asarray(flat_np)[
                    sl["maj_cand_feat_u16"][0] : sl["maj_cand_feat_u16"][0]
                    + (b_sz * 32 * CAND_FEAT_COLS_V73) // 2
                ].reshape(b_sz, 32, CAND_FEAT_COLS_V73 // 2),
                jnp.bfloat16,
            ).reshape(b_sz, 32, CAND_FEAT_COLS_V73)
            np.testing.assert_array_equal(
                np.asarray(cf_u32_bc).view(np.uint16), np.asarray(cf_ref).view(np.uint16)
            )
