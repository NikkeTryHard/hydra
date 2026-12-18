"""Fast pure-CPU unit tests for Stage-2B 128-wide Actor / 144-wide PrivQ wire expansion.

Run strictly on CPU so the local RTX 5070 GPU is never touched:
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" PYTHONPATH=hydra3_tpu \\
        python3 -u hydra3_tpu/tests/test_stage2b_wire128_expansion.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    LEGACY_PRIV_WIRE_WIDTH,
    LEGACY_PUBLIC_WIRE_WIDTH,
    LEGACY_V5_PRIV_WIRE_WIDTH,
    LEGACY_V5_PUBLIC_WIRE_WIDTH,
    PRIV_EXTRA_COLS,
    PRIV_WIRE_WIDTH,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    V72ModelConfig,
)
from hydra3_tpu.kernels.stem_pack_3g_vmem import stem_pack_3g_vmem
from hydra3_tpu.model import forward_model
from hydra3_tpu.optim import init_opt_state
from hydra3_tpu.safetensors_io import (
    _expand_legacy_stem_w,
    init_model_params,
    init_privq_from_actor,
    load_opt_state_safetensors,
    load_safetensors_params,
    opt_state_to_numpy,
    params_to_numpy_f32,
    save_opt_state_numpy,
    save_safetensors_numpy,
)

_TINY_ACTOR_CFG = V72ModelConfig(
    preset="tiny_s2b",
    width=64,
    depth=2,
    heads=1,
    ff_dim=128,
    is_priv_qcritic=False,
)
_TINY_PRIVQ_CFG = V72ModelConfig(
    preset="tiny_s2b",
    width=64,
    depth=2,
    heads=1,
    ff_dim=128,
    is_priv_qcritic=True,
)


def test_expand_legacy_stem_w_bit_exact() -> None:
    """Verify v5 (112->128, 128->144) and v4 (96->128, 104->144) stem.w layouts bit-exact."""
    W = 64
    assert PUBLIC_WIRE_WIDTH == 128
    assert PRIV_EXTRA_COLS == 16
    assert PRIV_WIRE_WIDTH == 144
    assert LEGACY_V5_PUBLIC_WIRE_WIDTH == 112
    assert LEGACY_V5_PRIV_WIRE_WIDTH == 128
    assert LEGACY_PUBLIC_WIRE_WIDTH == 96
    assert LEGACY_PRIV_WIRE_WIDTH == 104

    # v5 Actor: 112 -> 128
    a5 = (np.arange(W * 112, dtype=np.float32).reshape(W, 112) + 1.5) * 0.01
    a5_exp = _expand_legacy_stem_w(a5, (W, 128), is_priv_qcritic=False)
    assert a5_exp is not None and a5_exp.shape == (W, 128) and a5_exp.dtype == np.float32
    assert np.array_equal(a5_exp[:, :112], a5)
    assert float(np.max(np.abs(a5_exp[:, 112:]))) == 0.0

    # v5 PrivQ: 128 -> 144 (0..111 preserved, 112..127 zeroed, 112..127 -> 128..143 shifted!)
    q5 = (np.arange(W * 128, dtype=np.float32).reshape(W, 128) + 2.5) * 0.01
    q5_exp = _expand_legacy_stem_w(q5, (W, 144), is_priv_qcritic=True)
    assert q5_exp is not None and q5_exp.shape == (W, 144) and q5_exp.dtype == np.float32
    assert np.array_equal(q5_exp[:, :112], q5[:, :112])
    assert float(np.max(np.abs(q5_exp[:, 112:128]))) == 0.0
    assert np.array_equal(q5_exp[:, 128:144], q5[:, 112:128])

    # v4 Actor: 96 -> 128
    a4 = (np.arange(W * 96, dtype=np.float32).reshape(W, 96) + 3.5) * 0.01
    a4_exp = _expand_legacy_stem_w(a4, (W, 128), is_priv_qcritic=False)
    assert a4_exp is not None and a4_exp.shape == (W, 128)
    assert np.array_equal(a4_exp[:, :96], a4)
    assert float(np.max(np.abs(a4_exp[:, 96:]))) == 0.0

    # v4 PrivQ: 104 -> 144 (0..95 preserved, 96..127 zeroed, 96..103 -> 128..135, 136..143 zeroed)
    q4 = (np.arange(W * 104, dtype=np.float32).reshape(W, 104) + 4.5) * 0.01
    q4_exp = _expand_legacy_stem_w(q4, (W, 144), is_priv_qcritic=True)
    assert q4_exp is not None and q4_exp.shape == (W, 144)
    assert np.array_equal(q4_exp[:, :96], q4[:, :96])
    assert float(np.max(np.abs(q4_exp[:, 96:128]))) == 0.0
    assert np.array_equal(q4_exp[:, 128:136], q4[:, 96:104])
    assert float(np.max(np.abs(q4_exp[:, 136:144]))) == 0.0

    # Invalid widths or mismatched W MUST return None
    assert (
        _expand_legacy_stem_w(np.zeros((W, 80), np.float32), (W, 128), is_priv_qcritic=False)
        is None
    )
    assert (
        _expand_legacy_stem_w(np.zeros((W, 120), np.float32), (W, 144), is_priv_qcritic=True)
        is None
    )
    assert (
        _expand_legacy_stem_w(np.zeros((W + 8, 112), np.float32), (W, 128), is_priv_qcritic=False)
        is None
    )


def test_v5_checkpoint_and_opt_state_zero_perturbation() -> None:
    """Verify v5 (112/128) weights & opt_state expand bit-exact with exact 0.0 max|dL| & max|dQ|."""
    a_cfg = _TINY_ACTOR_CFG
    q_cfg = _TINY_PRIVQ_CFG
    W = a_cfg.width
    ap_v6 = init_model_params(a_cfg, seed=201)
    qp_v6 = init_model_params(q_cfg, seed=202)

    ap_v5_np = params_to_numpy_f32(ap_v6)
    ap_v5_np["stem.w"] = np.ascontiguousarray(ap_v5_np["stem.w"][:, :112], dtype=np.float32)
    qp_v5_np = params_to_numpy_f32(qp_v6)
    qp_v5_np["stem.w"] = np.ascontiguousarray(
        np.concatenate([qp_v5_np["stem.w"][:, :112], qp_v5_np["stem.w"][:, 128:144]], axis=1),
        dtype=np.float32,
    )
    ap_v5_jax = {k: jnp.asarray(v) for k, v in ap_v5_np.items()}
    qp_v5_jax = {k: jnp.asarray(v) for k, v in qp_v5_np.items()}

    rng = np.random.default_rng(20261218)
    B = 4
    tok112 = jnp.asarray(
        rng.normal(0.0, 0.5, (B, SEQ_LEN, 112)).astype(np.float32), dtype=jnp.bfloat16
    )
    priv16 = jnp.asarray(
        rng.normal(0.0, 0.5, (B, SEQ_LEN, 16)).astype(np.float32), dtype=jnp.bfloat16
    )
    zeros16 = jnp.zeros((B, SEQ_LEN, 16), dtype=jnp.bfloat16)
    wild16 = jnp.asarray(
        rng.normal(0.0, 30.0, (B, SEQ_LEN, 16)).astype(np.float32), dtype=jnp.bfloat16
    )

    tok128_zero = jnp.concatenate([tok112, zeros16], axis=-1)
    tok128_wild = jnp.concatenate([tok112, wild16], axis=-1)
    tok128_v5_cat = jnp.concatenate([tok112, priv16], axis=-1)
    tok144_zero_cat = jnp.concatenate([tok128_zero, priv16], axis=-1)
    tok144_wild_cat = jnp.concatenate([tok128_wild, priv16], axis=-1)

    ev = jnp.asarray(rng.integers(0, 1 << 20, size=(B, 72), dtype=np.uint32))
    el = jnp.asarray([0, 5, 19, 44], dtype=jnp.int32)
    desc_bk = np.full((B, 32, 16), -1, dtype=np.int8)
    for b in range(B):
        for k in range(6):
            desc_bk[b, k, 0] = k
            desc_bk[b, k, 1] = 1
            desc_bk[b, k, 3] = (b * 5 + k) % 34
    desc_bk_j = jnp.asarray(desc_bk)
    lcs_j = jnp.full((B,), 6, dtype=jnp.int32)

    with tempfile.TemporaryDirectory(prefix="hydra3_s2b_") as td:
        td_p = Path(td)
        p_a = td_p / "actor_v5.safetensors"
        p_q = td_p / "privq_v5.safetensors"
        save_safetensors_numpy(p_a, ap_v5_np)
        save_safetensors_numpy(p_q, qp_v5_np)

        ap_exp = load_safetensors_params(p_a, a_cfg, strict=True)
        qp_exp = load_safetensors_params(p_q, q_cfg, strict=True)

        # Forward Actor: exact 0.0 max|dL| vs original 112-wide weights
        out_a_ref = forward_model(
            ap_v5_jax,
            a_cfg,
            tok112,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        for label, tok_in in (("zero", tok128_zero), ("wild", tok128_wild)):
            out_a = forward_model(
                ap_exp,
                a_cfg,
                tok_in,
                events_u32=ev,
                event_lens=el,
                desc_bk=desc_bk_j,
                legal_counts=lcs_j,
                return_dense_bk=True,
            )
            assert out_a_ref.action_logits is not None and out_a.action_logits is not None
            max_dl = float(
                jnp.max(
                    jnp.abs(
                        out_a_ref.action_logits.astype(jnp.float32)
                        - out_a.action_logits.astype(jnp.float32)
                    )
                )
            )
            assert max_dl == 0.0, f"Actor 112->128 ({label}) max|dL|={max_dl}"

        # Forward PrivQ (concat 144 AND split 128+16): exact 0.0 max|dQ| vs original 128-wide weights
        out_q_ref_cat = forward_model(
            qp_v5_jax,
            q_cfg,
            tok128_v5_cat,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        out_q_ref_spl = forward_model(
            qp_v5_jax,
            q_cfg,
            tok112,
            tokens_priv_extra_bf16=priv16,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        for label, tok_cat, tok_pub in (
            ("zero", tok144_zero_cat, tok128_zero),
            ("wild", tok144_wild_cat, tok128_wild),
        ):
            out_q_cat = forward_model(
                qp_exp,
                q_cfg,
                tok_cat,
                events_u32=ev,
                event_lens=el,
                desc_bk=desc_bk_j,
                legal_counts=lcs_j,
                return_dense_bk=True,
            )
            out_q_spl = forward_model(
                qp_exp,
                q_cfg,
                tok_pub,
                tokens_priv_extra_bf16=priv16,
                events_u32=ev,
                event_lens=el,
                desc_bk=desc_bk_j,
                legal_counts=lcs_j,
                return_dense_bk=True,
            )
            for field in ("action_logits", "q_rank4_logits", "rank4_logits", "hlgauss_logits"):
                dq_cat = float(
                    jnp.max(
                        jnp.abs(
                            getattr(out_q_ref_cat, field).astype(jnp.float32)
                            - getattr(out_q_cat, field).astype(jnp.float32)
                        )
                    )
                )
                dq_spl = float(
                    jnp.max(
                        jnp.abs(
                            getattr(out_q_ref_spl, field).astype(jnp.float32)
                            - getattr(out_q_spl, field).astype(jnp.float32)
                        )
                    )
                )
                assert dq_cat == 0.0 and dq_spl == 0.0, (
                    f"PrivQ 128->144 ({label}, {field}): dq_cat={dq_cat}, dq_spl={dq_spl}"
                )

        # Optimizer state expansion for BOTH Actor (112->128) and PrivQ (128->144)
        for use_muon in (True, False):
            opt_a_np = opt_state_to_numpy(init_opt_state(ap_v6, a_cfg, use_muon=use_muon))
            m_a = (np.arange(W * 112, dtype=np.float32).reshape(W, 112) + 1.0) * 1e-3
            v_a = (np.arange(W * 112, dtype=np.float32).reshape(W, 112) + 2.0) * 1e-4
            opt_a_np["adam_m.stem.w"] = m_a
            opt_a_np["adam_v.stem.w"] = v_a
            p_oa = td_p / f"actor_opt_v5_{use_muon}.safetensors"
            save_opt_state_numpy(p_oa, opt_a_np)
            opt_a = load_opt_state_safetensors(p_oa, ap_exp, a_cfg, use_muon=use_muon)
            assert opt_a.adam_m["stem.w"].shape == (W, 128)
            assert np.array_equal(np.asarray(opt_a.adam_m["stem.w"][:, :112]), m_a)
            assert float(jnp.max(jnp.abs(opt_a.adam_m["stem.w"][:, 112:]))) == 0.0
            assert np.array_equal(np.asarray(opt_a.adam_v["stem.w"][:, :112]), v_a)
            assert float(jnp.max(jnp.abs(opt_a.adam_v["stem.w"][:, 112:]))) == 0.0

            opt_q_np = opt_state_to_numpy(init_opt_state(qp_v6, q_cfg, use_muon=use_muon))
            m_q = (np.arange(W * 128, dtype=np.float32).reshape(W, 128) + 3.0) * 1e-3
            v_q = (np.arange(W * 128, dtype=np.float32).reshape(W, 128) + 4.0) * 1e-4
            opt_q_np["adam_m.stem.w"] = m_q
            opt_q_np["adam_v.stem.w"] = v_q
            p_oq = td_p / f"privq_opt_v5_{use_muon}.safetensors"
            save_opt_state_numpy(p_oq, opt_q_np)
            opt_q = load_opt_state_safetensors(p_oq, qp_exp, q_cfg, use_muon=use_muon)
            assert opt_q.adam_m["stem.w"].shape == (W, 144)
            assert np.array_equal(np.asarray(opt_q.adam_m["stem.w"][:, :112]), m_q[:, :112])
            assert float(jnp.max(jnp.abs(opt_q.adam_m["stem.w"][:, 112:128]))) == 0.0
            assert np.array_equal(np.asarray(opt_q.adam_m["stem.w"][:, 128:144]), m_q[:, 112:128])
            assert np.array_equal(np.asarray(opt_q.adam_v["stem.w"][:, :112]), v_q[:, :112])
            assert float(jnp.max(jnp.abs(opt_q.adam_v["stem.w"][:, 112:128]))) == 0.0
            assert np.array_equal(np.asarray(opt_q.adam_v["stem.w"][:, 128:144]), v_q[:, 112:128])

    # init_privq_from_actor (128 -> 144)
    qp_fa = init_privq_from_actor(ap_v6, q_cfg, seed=99)
    assert qp_fa["stem.w"].shape == (W, 144)
    assert np.array_equal(np.asarray(qp_fa["stem.w"][:, :128]), np.asarray(ap_v6["stem.w"]))
    assert float(jnp.max(jnp.abs(qp_fa["stem.w"][:, 128:]))) == 0.0


def test_train_ckpt_metadata_and_stem_pack_tpu_lowering() -> None:
    """Verify wire_version=6 metadata stamp & zero-pad TPU Mosaic lowering for 128 / 128+16."""
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import train_tpu_v72 as tmod  # type: ignore[import-not-found]

    meta = tmod._build_ckpt_metadata(
        git_sha="deadbeef1234",
        preset="14m",
        backend="tier2",
        is_ema=True,
        ema_kind="ema",
        gen=320,
        total_decisions=20971520,
        opt_mode="pion",
        use_muon=True,
        privq_factorization_a=True,
    )
    assert meta["wire_version"] == "6"
    assert meta["wire_features_v2"] == "true"

    for is_priv in (False, True):
        cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=is_priv)
        p = init_model_params(cfg, seed=11)
        p_s = {k: jax.ShapeDtypeStruct(v.shape, v.dtype) for k, v in p.items()}
        tok_s = jax.ShapeDtypeStruct((2048, SEQ_LEN, PUBLIC_WIRE_WIDTH), jnp.bfloat16)
        eg_s = jax.ShapeDtypeStruct((2048, 40, cfg.width), jnp.bfloat16)
        dy_s = jax.ShapeDtypeStruct((688, 128, cfg.width), jnp.bfloat16)
        if is_priv:
            priv_s = jax.ShapeDtypeStruct((2048, SEQ_LEN, PRIV_EXTRA_COLS), jnp.bfloat16)
            fn = jax.jit(
                lambda pp, t, pr, e, dy, _c=cfg: jax.grad(
                    lambda pp_, e_: jnp.sum(
                        stem_pack_3g_vmem(pp_, _c, t, e_, tokens_priv_extra_bf16=pr)[0].astype(
                            jnp.float32
                        )
                        * dy.astype(jnp.float32)
                    ),
                    argnums=(0, 1),
                )(pp, e)
            )
            hlo = (
                fn.trace(p_s, tok_s, priv_s, eg_s, dy_s)
                .lower(lowering_platforms=("tpu",))
                .as_text()
            )
        else:
            fn = jax.jit(
                lambda pp, t, e, dy, _c=cfg: jax.grad(
                    lambda pp_, e_: jnp.sum(
                        stem_pack_3g_vmem(pp_, _c, t, e_)[0].astype(jnp.float32)
                        * dy.astype(jnp.float32)
                    ),
                    argnums=(0, 1),
                )(pp, e)
            )
            hlo = fn.trace(p_s, tok_s, eg_s, dy_s).lower(lowering_platforms=("tpu",)).as_text()
        assert hlo.count("stablehlo.pad") == 0
        assert hlo.count("scf.for") == 0
        assert hlo.count("transpose_lhs_hint = true") == 0


if __name__ == "__main__":
    test_expand_legacy_stem_w_bit_exact()
    test_v5_checkpoint_and_opt_state_zero_perturbation()
    test_train_ckpt_metadata_and_stem_pack_tpu_lowering()
    print("[PASS] Stage-2B 128-wide Actor / 144-wide PrivQ expansion & zero-perturbation tests!")
