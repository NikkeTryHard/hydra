"""Fast CPU-only unit tests for Wave-4 ABC-1b (Q_pub_rank4) and VR-3 DrawCV-37 on TPU.

Covers:
1. ABC-1b parameter specs, zero-init, Region-B AdamW placement, and PrivQ isolation.
2. ABC-1b exact 0.0 action_logits diff at zero-init, skip_q_pub_head=True no-op, and
   multi-utility per-sample u4 safety (never overwrites Actor logits).
3. ABC-1b exact forward + jax.grad parity between pure-JAX `edit_scorer_forward`,
   `_pack_w_head_8`, and `edit_scorer_all_k_vmem` (with zero-double-softcap CandDirect proof!).
4. Safetensors save/load (roundtrip, zero-init/fan-in upgrade, eval drop) and `eval_tpu`
   train-only auxiliary drop compatibility for both ABC-1b and DrawCV-37.
5. DrawCV-37 exact 0.0 zero-init output, non-zero step-0 w_out gradient, exact 0.0
   stop_gradient w.r.t. enc_priv and chosen_sc_mid_act, unpacked vs packed enc_sb parity,
   and exact S3-C 6-suit permutation equivariance across all 34 faces + 3 red-5s (34..36).
"""

from __future__ import annotations

# ruff: noqa: E402  # Pin CPU platform and persistent XLA cache before importing jax
import os
import sys
import tempfile
import time
from functools import partial
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "2")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import SEQ_LEN, V72ModelConfig
from hydra3_tpu.eval_tpu import (
    eval_infer_params_to_dict,
    pack_eval_infer_params,
    strip_train_only_aux_params,
)
from hydra3_tpu.kernels import edit_scorer_vmem as es_vmem
from hydra3_tpu.model import (
    _edit_scorer_chosen_mid_act,
    _edit_scorer_mid_act,
    draw_cv37_forward,
    edit_scorer_forward,
    extract_chosen_sc_mid_act,
    forward_model,
)
from hydra3_tpu.optim import param_allows_wd
from hydra3_tpu.s3_symmetry import S3_TILE37_GATHER, S3_TOKEN39_GATHER
from hydra3_tpu.safetensors_io import (
    ACTOR_Q_PUB_RANK4_KEYS,
    DRAW_CV37_KEYS,
    expected_param_specs,
    init_model_params,
    load_safetensors_params,
    muon_slice_map,
    save_safetensors_params,
)


def _make_synth_batch(
    cfg: V72ModelConfig,
    *,
    batch_size: int = 2,
    seed: int = 123,
) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    B = int(batch_size)
    tok = jnp.asarray(
        rng.normal(0.0, 0.35, (B, SEQ_LEN, cfg.wire_width)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    tok_ext = jnp.asarray(
        rng.normal(0.0, 0.35, (B, SEQ_LEN, cfg.tok_ext_cols)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    cand_feat = jnp.asarray(
        rng.normal(0.0, 0.75, (B, 32, cfg.cand_feat_cols)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    desc_bk = np.full((B, 32, 16), -1, dtype=np.int8)
    lcs_np = np.array([min(6 + b * 2, 14) for b in range(B)], dtype=np.int32)
    desc_rows: list[np.ndarray] = []
    game_ids: list[int] = []
    offsets = np.zeros((B,), dtype=np.int32)
    cur = 0
    for b in range(B):
        offsets[b] = cur
        for k in range(int(lcs_np[b])):
            row = np.full((16,), -1, dtype=np.int8)
            row[0] = np.int8(k)
            row[1] = np.int8((k % 5) + 1)
            row[2] = np.int8(0 if k % 3 == 0 else -1)
            row[3] = np.int8((b * 7 + k * 3) % 34)
            row[4] = np.int8(1 if k % 2 == 0 else 0)
            row[5] = np.int8(k % 3)
            row[6] = np.int8(1 if k % 4 == 0 else 0)
            row[7] = np.int8((b * 5 + k) % 34)
            row[8] = np.int8((b * 5 + k + 1) % 34) if (k % 3 == 1) else np.int8(-1)
            row[11] = np.int8(1 if k % 5 == 0 else 0)
            desc_bk[b, k] = row
            desc_rows.append(row)
            game_ids.append(b)
        cur += int(lcs_np[b])

    tc = len(desc_rows)
    desc_i8 = jnp.asarray(np.stack(desc_rows, axis=0), dtype=jnp.int8)
    cand_game_id = jnp.asarray(np.asarray(game_ids, dtype=np.int32), dtype=jnp.int32)
    cand_feat_tc = jnp.asarray(
        np.concatenate([np.asarray(cand_feat[b, : int(lcs_np[b])]) for b in range(B)], axis=0),
        dtype=jnp.bfloat16,
    )
    assert desc_i8.shape == (tc, 16)
    return {
        "tok": tok,
        "tok_ext": tok_ext,
        "desc_bk": jnp.asarray(desc_bk, dtype=jnp.int8),
        "desc_i8": desc_i8,
        "cand_game_id": cand_game_id,
        "cand_offsets": jnp.asarray(offsets, dtype=jnp.int32),
        "legal_counts": jnp.asarray(lcs_np, dtype=jnp.int32),
        "cand_feat_bk": cand_feat,
        "cand_feat_tc": cand_feat_tc,
        "chosen_desc_i8": jnp.asarray(desc_bk[:, 0, :], dtype=jnp.int8),
        "chosen_cand_feat": cand_feat[:, 0, :],
    }


def _actor_cfg(
    *,
    enable_actor_q_pub_rank4: bool = False,
    enable_cand_direct: bool = True,
) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_abc",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        enable_event_gru=False,
        enable_attn_res=False,
        wire_version=7,
        enable_cand_direct=enable_cand_direct,
        enable_actor_q_pub_rank4=enable_actor_q_pub_rank4,
    )


def _privq_cfg(*, enable_draw_cv37_head: bool = False) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_dcv37",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=True,
        enable_event_gru=False,
        enable_attn_res=False,
        wire_version=7,
        enable_draw_cv37_head=enable_draw_cv37_head,
    )


def test_abc1b_param_specs_init_and_region_b() -> None:
    cfg_on = V72ModelConfig.from_preset(
        "5m_clean",
        is_priv_qcritic=False,
        wire_version=7,
        enable_cand_direct=True,
        enable_actor_q_pub_rank4=True,
    )
    cfg_off = V72ModelConfig.from_preset(
        "5m_clean",
        is_priv_qcritic=False,
        wire_version=7,
        enable_cand_direct=True,
        enable_actor_q_pub_rank4=False,
    )
    cfg_q = V72ModelConfig.from_preset(
        "5m_clean",
        is_priv_qcritic=True,
        wire_version=7,
        enable_actor_q_pub_rank4=True,
    )

    specs_on = expected_param_specs(cfg_on)
    specs_off = expected_param_specs(cfg_off)
    specs_q = expected_param_specs(cfg_q)

    assert specs_on["scorer.w_q_pub_rank4"] == (4, cfg_on.width)
    assert specs_on["scorer.b_q_pub_rank4"] == (4,)
    for k in ACTOR_Q_PUB_RANK4_KEYS:
        assert k not in specs_off
        assert k not in specs_q

    slices = muon_slice_map(cfg_on)
    for k in ACTOR_Q_PUB_RANK4_KEYS:
        assert k not in slices
    assert param_allows_wd("scorer.w_q_pub_rank4") is True
    assert param_allows_wd("scorer.b_q_pub_rank4") is False

    p_on = init_model_params(cfg_on, seed=7)
    p_off = init_model_params(cfg_off, seed=7)
    assert float(jnp.max(jnp.abs(p_on["scorer.w_q_pub_rank4"]))) == 0.0
    assert float(jnp.max(jnp.abs(p_on["scorer.b_q_pub_rank4"]))) == 0.0
    for k, v_off in p_off.items():
        assert float(jnp.max(jnp.abs(p_on[k] - v_off))) == 0.0


def test_abc1b_zero_init_identity_and_skip_q_pub_head() -> None:
    cfg_off = _actor_cfg(enable_actor_q_pub_rank4=False, enable_cand_direct=True)
    cfg_on = _actor_cfg(enable_actor_q_pub_rank4=True, enable_cand_direct=True)
    p_off = init_model_params(cfg_off, seed=11)
    p_on = init_model_params(cfg_on, seed=11)
    rng = np.random.default_rng(19)
    w_cd = jnp.asarray(rng.normal(0.0, 0.4, p_off["scorer.w_cand_direct"].shape), dtype=jnp.float32)
    p_off["scorer.w_cand_direct"] = w_cd
    p_on["scorer.w_cand_direct"] = w_cd

    batch = _make_synth_batch(cfg_on, batch_size=2, seed=21)
    u4_per_sample = jnp.asarray([[1.0, 0.6, 0.0, -1.2], [1.4, 0.1, -0.3, -0.8]], dtype=jnp.float32)

    out_off = forward_model(
        p_off,
        cfg_off,
        batch["tok"],
        tokens_ext_bf16=batch["tok_ext"],
        desc_bk=batch["desc_bk"],
        cand_feat_bf16=batch["cand_feat_bk"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
        u4=u4_per_sample,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    out_on = forward_model(
        p_on,
        cfg_on,
        batch["tok"],
        tokens_ext_bf16=batch["tok_ext"],
        desc_bk=batch["desc_bk"],
        cand_feat_bf16=batch["cand_feat_bk"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
        u4=u4_per_sample,
        skip_value_head=True,
        skip_belief_heads=True,
    )

    assert out_off.action_logits is not None and out_on.action_logits is not None
    assert float(jnp.max(jnp.abs(out_off.action_logits - out_on.action_logits))) == 0.0
    assert out_off.actor_q_pub_rank4_logits is None
    assert out_on.q_rank4_logits is None
    assert out_on.actor_q_pub_rank4_logits is not None
    assert out_on.actor_q_pub_rank4_logits.shape == (2, 32, 4)
    assert float(jnp.max(jnp.abs(out_on.actor_q_pub_rank4_logits))) == 0.0

    # Non-zero Q_pub weights still leave action_logits bit-exact and skip_q_pub_head=True is no-op
    p_nz = dict(p_on)
    p_nz["scorer.w_q_pub_rank4"] = jnp.asarray(
        rng.normal(0.0, 0.25, (4, cfg_on.width)), dtype=jnp.float32
    )
    p_nz["scorer.b_q_pub_rank4"] = jnp.asarray([0.3, -0.1, 0.2, -0.4], dtype=jnp.float32)

    out_nz = forward_model(
        p_nz,
        cfg_on,
        batch["tok"],
        tokens_ext_bf16=batch["tok_ext"],
        desc_bk=batch["desc_bk"],
        cand_feat_bf16=batch["cand_feat_bk"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
        u4=u4_per_sample,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    out_skip = forward_model(
        p_nz,
        cfg_on,
        batch["tok"],
        tokens_ext_bf16=batch["tok_ext"],
        desc_bk=batch["desc_bk"],
        cand_feat_bf16=batch["cand_feat_bk"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
        u4=u4_per_sample,
        skip_value_head=True,
        skip_belief_heads=True,
        skip_q_pub_head=True,
    )
    assert out_nz.action_logits is not None and out_skip.action_logits is not None
    assert float(jnp.max(jnp.abs(out_nz.action_logits - out_off.action_logits))) == 0.0
    assert float(jnp.max(jnp.abs(out_skip.action_logits - out_off.action_logits))) == 0.0
    assert out_skip.actor_q_pub_rank4_logits is None
    assert out_nz.actor_q_pub_rank4_logits is not None
    assert float(jnp.max(jnp.abs(out_nz.actor_q_pub_rank4_logits))) > 0.05

    # Verify illegal slots strictly masked to 0.0 in dense output
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
    illegal = slot_k >= batch["legal_counts"][:, None]
    assert (
        float(jnp.max(jnp.abs(jnp.where(illegal[..., None], out_nz.actor_q_pub_rank4_logits, 0.0))))
        == 0.0
    )

    # Verify ragged [TC, 4] output shape and parity with dense [B, 32, 4]
    out_rag = forward_model(
        p_nz,
        cfg_on,
        batch["tok"],
        tokens_ext_bf16=batch["tok_ext"],
        desc_i8=batch["desc_i8"],
        cand_game_id=batch["cand_game_id"],
        cand_feat_bf16=batch["cand_feat_tc"],
        cand_offsets=batch["cand_offsets"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=False,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    assert out_rag.actor_q_pub_rank4_logits is not None
    assert out_rag.actor_q_pub_rank4_logits.shape == (batch["desc_i8"].shape[0], 4)
    lc0 = int(batch["legal_counts"][0])
    assert (
        float(
            jnp.max(
                jnp.abs(
                    out_rag.actor_q_pub_rank4_logits[:lc0]
                    - out_nz.actor_q_pub_rank4_logits[0, :lc0]
                )
            )
        )
        < 1.0e-5
    )


def test_abc1b_pack_w_head_8_and_cand_direct_zero_double_softcap() -> None:
    cfg = _actor_cfg(enable_actor_q_pub_rank4=True, enable_cand_direct=True)
    p = init_model_params(cfg, seed=31)
    rng = np.random.default_rng(37)
    # Intentionally large scorer.w_out and scorer.w_cand_direct so raw logits exceed softcap=18
    # (any double-softcap bug would show up as >1.0 error!).
    p["scorer.w_out"] = jnp.asarray(rng.normal(0.0, 2.5, (cfg.width,)), dtype=jnp.float32)
    p["scorer.b_out"] = jnp.asarray([1.5], dtype=jnp.float32)
    p["scorer.w_cand_direct"] = jnp.asarray(
        rng.normal(0.0, 3.0, p["scorer.w_cand_direct"].shape), dtype=jnp.float32
    )
    p["scorer.w_q_pub_rank4"] = jnp.asarray(
        rng.normal(0.0, 0.35, (4, cfg.width)), dtype=jnp.float32
    )
    p["scorer.b_q_pub_rank4"] = jnp.asarray([0.4, -0.2, 0.1, -0.3], dtype=jnp.float32)

    # 1. Verify _pack_w_head_8 packing layout directly
    wh_on = es_vmem._pack_w_head_8(p, use_q_rank4=False, use_actor_q_pub=True, fp32_matmul=True)
    wh_off = es_vmem._pack_w_head_8(p, use_q_rank4=False, use_actor_q_pub=False, fp32_matmul=True)
    assert wh_on.shape == (8, cfg.width)
    assert float(jnp.max(jnp.abs(wh_on[0] - p["scorer.w_out"]))) == 0.0
    assert float(jnp.max(jnp.abs(wh_on[1:5] - p["scorer.w_q_pub_rank4"]))) == 0.0
    assert float(jnp.max(jnp.abs(wh_on[5:8]))) == 0.0
    assert float(jnp.max(jnp.abs(wh_off[0] - p["scorer.w_out"]))) == 0.0
    assert float(jnp.max(jnp.abs(wh_off[1:8]))) == 0.0

    # 2. Pure-JAX substitute for the inner Pallas VMEM core so we exercise 100% of the real
    #    edit_scorer_all_k_vmem wrapper (including _pack_w_head_8, use_actor_q_pub, cap=0.0
    #    CandDirect handling, and autograd) in <0.5s on CPU without slow Pallas interpret!
    def _fake_all_k_core_op(
        *, fp32_matmul: bool = False, interpret: bool = False, n_sb: int = 4, has_v73: bool = False
    ) -> Any:
        del fp32_matmul, interpret, n_sb

        def _core_v73(
            encoded: jax.Array,
            desc_bk: jax.Array,
            valid_bk: jax.Array,
            cand_feat_bk: jax.Array,
            w_tp: jax.Array,
            w_te: jax.Array,
            w_seat: jax.Array,
            w_glob: jax.Array,
            w_hero: jax.Array,
            w_cand_feat: jax.Array,
            w_mid: jax.Array,
            b_mid: jax.Array,
            shared_40: jax.Array,
            w_head_8: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            B_sz, _, W_dim = encoded.shape
            local_p: dict[str, jax.Array] = {
                "scorer.w_tile_prim": w_tp,
                "scorer.w_tile_edit": w_te,
                "scorer.w_seat": w_seat,
                "scorer.w_glob": w_glob,
                "scorer.w_hero_seat": w_hero,
                "scorer.w_cand_feat": w_cand_feat,
                "scorer.w_mid": w_mid,
                "scorer.b_mid": b_mid,
                "scorer.b": shared_40[0],
                "scorer.null_prim": shared_40[1],
                "scorer.null_seat": shared_40[2],
                "scorer.kind_emb": shared_40[3:16],
                "scorer.scal_emb": shared_40[16:30],
                "scorer.edit_cnt_emb": shared_40[30:34],
                "scorer.edit_red_emb": shared_40[34],
                "scorer.chi_geom_emb": shared_40[35:38],
            }
            # Compute exact sc_mid_act [B, 32, W] via the exact same formula as model.py
            from hydra3_tpu.model import (
                _apply_chi_geom_emb,
                _decode_chi_geom_onehot,
                _decode_edit_desc,
                _gemm_bf16,
                _gemm_bf16_to_f32,
                _pack_shared_scorer_table,
            )

            tiles = encoded[:, 0:34, :]
            seats = encoded[:, 34:38, :]
            glob = encoded[:, 38, :]
            w_tile_pe = jnp.concatenate([w_tp, w_te], axis=0)
            tile_pe = _gemm_bf16(tiles, w_tile_pe)
            tile_prim = tile_pe[:, :, :W_dim]
            tile_edit = tile_pe[:, :, W_dim:]
            seat_proj = _gemm_bf16(seats, w_seat)
            glob_proj = _gemm_bf16(glob, w_glob)
            hero_proj = _gemm_bf16(encoded[:, 34, :], w_hero)
            r_bk = desc_bk.astype(jnp.int32)
            w_shared, pri_safe, pri_ok, src_safe, src_ok, rem_f_safe, is_first, _ = (
                _decode_edit_desc(r_bk)
            )
            shared_tbl = _pack_shared_scorer_table(local_p)
            vf_bf = valid_bk[..., None].astype(jnp.bfloat16)
            vf_f32 = valid_bk.astype(jnp.float32)
            m_pri = jax.nn.one_hot(pri_safe, 34, dtype=jnp.bfloat16) * (valid_bk & pri_ok)[
                ..., None
            ].astype(jnp.bfloat16)
            m_ed = jnp.sum(
                jax.nn.one_hot(rem_f_safe[:, :, :2], 34, dtype=jnp.bfloat16)
                * (valid_bk[:, :, None] & is_first[:, :, :2])[..., None].astype(jnp.bfloat16),
                axis=2,
            )
            m_src = jax.nn.one_hot(src_safe, 4, dtype=jnp.bfloat16) * (valid_bk & src_ok)[
                ..., None
            ].astype(jnp.bfloat16)
            state_73 = jnp.concatenate(
                [tile_prim, tile_edit, seat_proj, glob_proj[:, None, :]], axis=1
            )
            m_all = jnp.concatenate([m_pri, m_ed, m_src, vf_bf], axis=-1)
            s_state = jax.lax.dot_general(
                m_all, state_73, (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32
            )
            s_shared = jax.lax.dot_general(
                w_shared.astype(jnp.bfloat16) * vf_bf,
                shared_tbl,
                (((2,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            a_bk = (
                s_state + s_shared + hero_proj.astype(jnp.float32)[:, None, :] * vf_f32[..., None]
            )
            chi_oh_bk = _decode_chi_geom_onehot(r_bk) * vf_f32[..., None]
            a_bk = a_bk + _apply_chi_geom_emb(chi_oh_bk, local_p["scorer.chi_geom_emb"])
            a_bk = a_bk + _gemm_bf16_to_f32(cand_feat_bk.astype(jnp.bfloat16) * vf_bf, w_cand_feat)
            sc_mid_act = _edit_scorer_mid_act(local_p, a_bk)  # [B, 32, W] bf16
            out_8 = _gemm_bf16_to_f32(sc_mid_act, w_head_8)  # [B, 32, 8] f32
            assert out_8.shape == (B_sz, 32, 8)
            return out_8[:, :, 0], out_8[:, :, 1:5]

        assert has_v73
        return _core_v73

    orig_get_core = es_vmem._get_all_k_core_op
    es_vmem._get_all_k_core_op = _fake_all_k_core_op
    try:
        batch = _make_synth_batch(cfg, batch_size=2, seed=41)
        enc = jnp.asarray(
            rng.normal(0.0, 0.8, (2, SEQ_LEN, cfg.width)).astype(np.float32), dtype=jnp.bfloat16
        )

        # Compare pure-JAX edit_scorer_forward vs forward_model(..., kernel_ops={"edit_scorer_all_k": edit_scorer_all_k_vmem})
        # via the exact CandDirect post-VMEM path!
        def _loss_xla(params_in: dict[str, jax.Array]) -> jax.Array:
            out = forward_model(
                params_in,
                cfg,
                batch["tok"],
                tokens_ext_bf16=batch["tok_ext"],
                desc_bk=batch["desc_bk"],
                cand_feat_bf16=batch["cand_feat_bk"],
                legal_counts=batch["legal_counts"],
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops={},
            )
            assert out.action_logits is not None and out.actor_q_pub_rank4_logits is not None
            return jnp.sum(out.action_logits * 0.37) + jnp.sum(out.actor_q_pub_rank4_logits * 0.53)

        def _loss_vmem(params_in: dict[str, jax.Array]) -> jax.Array:
            out = forward_model(
                params_in,
                cfg,
                batch["tok"],
                tokens_ext_bf16=batch["tok_ext"],
                desc_bk=batch["desc_bk"],
                cand_feat_bf16=batch["cand_feat_bk"],
                legal_counts=batch["legal_counts"],
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops={"edit_scorer_all_k": es_vmem.edit_scorer_all_k_vmem},
            )
            assert out.action_logits is not None and out.actor_q_pub_rank4_logits is not None
            return jnp.sum(out.action_logits * 0.37) + jnp.sum(out.actor_q_pub_rank4_logits * 0.53)

        out_xla = forward_model(
            p,
            cfg,
            batch["tok"],
            tokens_ext_bf16=batch["tok_ext"],
            desc_bk=batch["desc_bk"],
            cand_feat_bf16=batch["cand_feat_bk"],
            legal_counts=batch["legal_counts"],
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops={},
        )
        out_vmem = forward_model(
            p,
            cfg,
            batch["tok"],
            tokens_ext_bf16=batch["tok_ext"],
            desc_bk=batch["desc_bk"],
            cand_feat_bf16=batch["cand_feat_bk"],
            legal_counts=batch["legal_counts"],
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops={"edit_scorer_all_k": es_vmem.edit_scorer_all_k_vmem},
        )
        assert out_xla.action_logits is not None and out_vmem.action_logits is not None
        assert (
            out_xla.actor_q_pub_rank4_logits is not None
            and out_vmem.actor_q_pub_rank4_logits is not None
        )

        # Confirm logits are large enough that double-softcap would diverge dramatically
        cap = float(cfg.logit_softcap)
        assert float(jnp.max(jnp.abs(out_xla.action_logits))) > 0.6 * cap
        # Exact forward parity (proves zero double-softcap with CandDirect!)
        assert float(jnp.max(jnp.abs(out_xla.action_logits - out_vmem.action_logits))) < 1.0e-5
        assert (
            float(
                jnp.max(
                    jnp.abs(out_xla.actor_q_pub_rank4_logits - out_vmem.actor_q_pub_rank4_logits)
                )
            )
            < 1.0e-5
        )

        # Exact jax.grad parity across scorer.w_out, scorer.b_out, scorer.w_q_pub_rank4,
        # scorer.b_q_pub_rank4, scorer.w_cand_direct, scorer.w_mid (both BF16 and FP32 pack!)
        def _loss_vmem_f32(params_in: dict[str, jax.Array]) -> jax.Array:
            out = forward_model(
                params_in,
                cfg,
                batch["tok"],
                tokens_ext_bf16=batch["tok_ext"],
                desc_bk=batch["desc_bk"],
                cand_feat_bf16=batch["cand_feat_bk"],
                legal_counts=batch["legal_counts"],
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops={
                    "edit_scorer_all_k": partial(es_vmem.edit_scorer_all_k_vmem, fp32_matmul=True)
                },
            )
            assert out.action_logits is not None and out.actor_q_pub_rank4_logits is not None
            return jnp.sum(out.action_logits * 0.37) + jnp.sum(out.actor_q_pub_rank4_logits * 0.53)

        g_xla = jax.grad(_loss_xla)(p)
        g_vmem = jax.grad(_loss_vmem)(p)
        g_vmem_f32 = jax.grad(_loss_vmem_f32)(p)
        for key in ("scorer.w_out", "scorer.b_out", "scorer.b_q_pub_rank4", "scorer.w_cand_direct"):
            assert float(jnp.max(jnp.abs(g_xla[key]))) > 1.0e-4, f"Zero grad on {key}"
            assert float(jnp.max(jnp.abs(g_xla[key] - g_vmem[key]))) < 1.0e-5, (
                f"Grad mismatch on {key}"
            )
        # _pack_w_head_8(fp32_matmul=False) packs w_q_pub_rank4 in BF16 (exact BF16 ULP match);
        # with fp32_matmul=True it matches XLA FP32 grad to < 1e-5!
        assert float(jnp.max(jnp.abs(g_xla["scorer.w_q_pub_rank4"]))) > 1.0e-4
        assert (
            float(
                jnp.max(
                    jnp.abs(
                        g_xla["scorer.w_q_pub_rank4"].astype(jnp.bfloat16).astype(jnp.float32)
                        - g_vmem["scorer.w_q_pub_rank4"]
                    )
                )
            )
            < 1.0e-5
        )
        assert (
            float(
                jnp.max(jnp.abs(g_xla["scorer.w_q_pub_rank4"] - g_vmem_f32["scorer.w_q_pub_rank4"]))
            )
            < 1.0e-5
        )
        # Shared trunk grad (scorer.w_mid): fused 8-row VJP vs 2-call XLA VJP matches within 1 BF16 ULP
        mid_scale = float(jnp.max(jnp.abs(g_xla["scorer.w_mid"])))
        assert mid_scale > 1.0e-3
        assert (
            float(jnp.max(jnp.abs(g_xla["scorer.w_mid"] - g_vmem["scorer.w_mid"]))) / mid_scale
            < 5.0e-3
        )

        # Direct check of edit_scorer_all_k_vmem with logit_softcap=0.0 vs edit_scorer_forward
        # (strip scorer.w_cand_direct because CandDirect is applied post-VMEM in forward_model)
        p_nocd = {k: v for k, v in p.items() if k != "scorer.w_cand_direct"}
        cfg_nocap = V72ModelConfig(
            preset="tiny_abc",
            width=64,
            depth=1,
            heads=1,
            ff_dim=128,
            is_priv_qcritic=False,
            enable_event_gru=False,
            enable_attn_res=False,
            wire_version=7,
            logit_softcap=0.0,
            enable_cand_direct=False,
            enable_actor_q_pub_rank4=True,
        )
        l_ref, q_ref, _ = edit_scorer_forward(
            p_nocd,
            cfg_nocap,
            enc,
            desc_bk=batch["desc_bk"],
            cand_feat_bf16=batch["cand_feat_bk"],
            legal_counts=batch["legal_counts"],
            return_dense_bk=True,
        )
        l_vm, q_vm, _ = es_vmem.edit_scorer_all_k_vmem(
            p_nocd,
            cfg_nocap,
            enc,
            desc_bk=batch["desc_bk"],
            cand_feat_bf16=batch["cand_feat_bk"],
            legal_counts=batch["legal_counts"],
            return_dense_bk=True,
        )
        assert q_ref is not None and q_vm is not None
        # Verify raw output genuinely exceeds 18.0 (unclipped when logit_softcap=0.0!)
        assert float(jnp.max(jnp.abs(l_vm))) > 18.0
        assert float(jnp.max(jnp.abs(l_ref - l_vm))) < 1.0e-5
        assert float(jnp.max(jnp.abs(q_ref - q_vm))) < 1.0e-5

        # Verify skip_q_pub_head=True on edit_scorer_all_k_vmem returns q_rk4=None & identical logits
        l_vm_skip, q_vm_skip, _ = es_vmem.edit_scorer_all_k_vmem(
            p_nocd,
            cfg_nocap,
            enc,
            desc_bk=batch["desc_bk"],
            cand_feat_bf16=batch["cand_feat_bk"],
            legal_counts=batch["legal_counts"],
            return_dense_bk=True,
            skip_q_pub_head=True,
        )
        assert q_vm_skip is None
        assert float(jnp.max(jnp.abs(l_vm_skip - l_vm))) == 0.0

        # Verify PrivQ use_q_rank4 path is 100% isolated and bit-unchanged
        cfg_q = _privq_cfg(enable_draw_cv37_head=False)
        p_q = init_model_params(cfg_q, seed=43)
        p_q["scorer.w_q_rank4"] = jnp.asarray(
            rng.normal(0.0, 0.3, (4, cfg_q.width)), dtype=jnp.float32
        )
        p_q["scorer.b_q_rank4"] = jnp.asarray([0.2, 0.1, -0.1, -0.2], dtype=jnp.float32)
        l_q_ref, q4_q_ref, _ = edit_scorer_forward(
            p_q,
            cfg_q,
            enc,
            desc_bk=batch["desc_bk"],
            cand_feat_bf16=batch["cand_feat_bk"],
            legal_counts=batch["legal_counts"],
            return_dense_bk=True,
        )
        l_q_vm, q4_q_vm, _ = es_vmem.edit_scorer_all_k_vmem(
            p_q,
            cfg_q,
            enc,
            desc_bk=batch["desc_bk"],
            cand_feat_bf16=batch["cand_feat_bk"],
            legal_counts=batch["legal_counts"],
            return_dense_bk=True,
        )
        assert q4_q_ref is not None and q4_q_vm is not None
        assert float(jnp.max(jnp.abs(l_q_ref - l_q_vm))) < 1.0e-5
        assert float(jnp.max(jnp.abs(q4_q_ref - q4_q_vm))) < 1.0e-5
    finally:
        es_vmem._get_all_k_core_op = orig_get_core


def test_abc1b_and_draw_cv37_safetensors_io_and_eval_tpu_drop() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        cfg_a_on = _actor_cfg(enable_actor_q_pub_rank4=True)
        cfg_a_off = _actor_cfg(enable_actor_q_pub_rank4=False)
        p_a_on = init_model_params(cfg_a_on, seed=51)
        rng = np.random.default_rng(53)
        p_a_on["scorer.w_q_pub_rank4"] = jnp.asarray(
            rng.normal(0.0, 0.2, (4, cfg_a_on.width)), dtype=jnp.float32
        )
        p_a_on["scorer.b_q_pub_rank4"] = jnp.asarray([0.1, 0.2, -0.1, -0.2], dtype=jnp.float32)

        a_on_path = tmp_path / "actor_qpub.safetensors"
        save_safetensors_params(a_on_path, p_a_on, cfg=cfg_a_on)

        # Exact roundtrip when enabled
        loaded_a_on = load_safetensors_params(a_on_path, cfg_a_on, strict=True)
        for k in ACTOR_Q_PUB_RANK4_KEYS:
            assert k in loaded_a_on
            assert float(jnp.max(jnp.abs(loaded_a_on[k] - p_a_on[k]))) == 0.0

        # Clean eval drop when disabled (even with strict=True!)
        loaded_a_eval = load_safetensors_params(a_on_path, cfg_a_off, strict=True)
        for k in ACTOR_Q_PUB_RANK4_KEYS:
            assert k not in loaded_a_eval

        # Clean upgrade from legacy Actor ckpt (missing Q_pub keys -> zero-init)
        p_a_base = init_model_params(cfg_a_off, seed=55)
        a_base_path = tmp_path / "actor_base.safetensors"
        save_safetensors_params(a_base_path, p_a_base, cfg=cfg_a_off)
        upgraded_a = load_safetensors_params(a_base_path, cfg_a_on, strict=True)
        for k in ACTOR_Q_PUB_RANK4_KEYS:
            assert k in upgraded_a
            assert float(jnp.max(jnp.abs(upgraded_a[k]))) == 0.0

        # PrivQ DrawCV-37 save/load roundtrip, eval drop, and upgrade
        cfg_q_on = _privq_cfg(enable_draw_cv37_head=True)
        cfg_q_off = _privq_cfg(enable_draw_cv37_head=False)
        p_q_on = init_model_params(cfg_q_on, seed=61)
        p_q_on["draw_cv37.w_out"] = jnp.asarray(rng.normal(0.0, 0.1, (4, 128)), dtype=jnp.float32)
        p_q_on["draw_cv37.b_out"] = jnp.asarray([0.05, -0.05, 0.02, -0.02], dtype=jnp.float32)

        q_on_path = tmp_path / "privq_dcv37.safetensors"
        save_safetensors_params(q_on_path, p_q_on, cfg=cfg_q_on)

        loaded_q_on = load_safetensors_params(q_on_path, cfg_q_on, strict=True)
        for k in DRAW_CV37_KEYS:
            assert k in loaded_q_on
            assert float(jnp.max(jnp.abs(loaded_q_on[k] - p_q_on[k]))) == 0.0

        loaded_q_eval = load_safetensors_params(q_on_path, cfg_q_off, strict=True)
        for k in DRAW_CV37_KEYS:
            assert k not in loaded_q_eval

        p_q_base = init_model_params(cfg_q_off, seed=65)
        q_base_path = tmp_path / "privq_base.safetensors"
        save_safetensors_params(q_base_path, p_q_base, cfg=cfg_q_off)
        upgraded_q = load_safetensors_params(q_base_path, cfg_q_on, strict=True)
        for k in DRAW_CV37_KEYS:
            assert k in upgraded_q
        assert float(jnp.max(jnp.abs(upgraded_q["draw_cv37.w_out"]))) == 0.0
        assert float(jnp.max(jnp.abs(upgraded_q["draw_cv37.b_out"]))) == 0.0
        assert float(jnp.max(jnp.abs(upgraded_q["draw_cv37.w_ctx"]))) > 1.0e-3
        assert float(jnp.max(jnp.abs(upgraded_q["draw_cv37.w_tile"]))) > 1.0e-3
        assert float(jnp.max(jnp.abs(upgraded_q["draw_cv37.w_red5"]))) > 1.0e-3

        # eval_tpu.py drop compatibility: strip_train_only_aux_params AND EvalInferParams
        stripped_a = strip_train_only_aux_params(p_a_on)
        for k in ACTOR_Q_PUB_RANK4_KEYS:
            assert k not in stripped_a
        stripped_q = strip_train_only_aux_params(p_q_on)
        for k in DRAW_CV37_KEYS:
            assert k not in stripped_q

        inf_a = eval_infer_params_to_dict(pack_eval_infer_params(p_a_on, cfg_a_on))
        for k in ACTOR_Q_PUB_RANK4_KEYS:
            assert k not in inf_a
        inf_q = eval_infer_params_to_dict(pack_eval_infer_params(p_q_on, cfg_q_on))
        for k in DRAW_CV37_KEYS:
            assert k not in inf_q


def test_draw_cv37_zero_init_stop_gradient_and_extract_mid_act() -> None:
    cfg_q = _privq_cfg(enable_draw_cv37_head=True)
    cfg_a = _actor_cfg(enable_actor_q_pub_rank4=False)
    specs_q = expected_param_specs(cfg_q)
    specs_a = expected_param_specs(cfg_a)

    W = cfg_q.width
    assert specs_q["draw_cv37.w_ctx"] == (128, 2 * W)
    assert specs_q["draw_cv37.b_ctx"] == (128,)
    assert specs_q["draw_cv37.w_tile"] == (128, W)
    assert specs_q["draw_cv37.w_red5"] == (128, 128)
    assert specs_q["draw_cv37.w_out"] == (4, 128)
    assert specs_q["draw_cv37.b_out"] == (4,)
    for k in DRAW_CV37_KEYS:
        assert k not in specs_a
        assert k not in muon_slice_map(cfg_q)
    for wk in ("draw_cv37.w_ctx", "draw_cv37.w_tile", "draw_cv37.w_red5", "draw_cv37.w_out"):
        assert param_allows_wd(wk) is True
    for bk in ("draw_cv37.b_ctx", "draw_cv37.b_out"):
        assert param_allows_wd(bk) is False

    p_q = init_model_params(cfg_q, seed=71)
    rng = np.random.default_rng(73)
    B = 4
    enc_priv = jnp.asarray(
        rng.normal(0.0, 0.5, (B, SEQ_LEN, W)).astype(np.float32), dtype=jnp.bfloat16
    )
    batch = _make_synth_batch(cfg_q, batch_size=B, seed=79)

    # Verify extract_chosen_sc_mid_act on BOTH unpacked [B, 39, W] and packed [n_sb, 128, W]
    sc_mid_unpacked = extract_chosen_sc_mid_act(
        p_q, cfg_q, enc_priv, batch["chosen_desc_i8"], batch["chosen_cand_feat"]
    )
    sc_mid_ref = _edit_scorer_chosen_mid_act(
        p_q,
        cfg_q,
        enc_priv,
        batch["chosen_desc_i8"],
        chosen_cand_feat_bf16=batch["chosen_cand_feat"],
    )
    assert sc_mid_unpacked.shape == (B, W)
    assert float(jnp.max(jnp.abs(sc_mid_unpacked - sc_mid_ref))) == 0.0

    # Pack B=4 games into n_sb=2 superblocks [2, 128, W] (3 games per SB -> 117 tokens + 11 pad)
    enc_pad6 = jnp.concatenate([enc_priv, jnp.zeros((2, SEQ_LEN, W), dtype=jnp.bfloat16)], axis=0)
    enc_sb = jnp.pad(enc_pad6.reshape(2, 3 * SEQ_LEN, W), ((0, 0), (0, 128 - 3 * SEQ_LEN), (0, 0)))
    sc_mid_packed = extract_chosen_sc_mid_act(
        p_q, cfg_q, enc_sb, batch["chosen_desc_i8"], batch["chosen_cand_feat"]
    )
    assert float(jnp.max(jnp.abs(sc_mid_packed - sc_mid_unpacked))) == 0.0

    # Zero-init output MUST be exact 0.0 AND draw_cv37.w_out MUST get non-zero grad on step 0
    d_hat_zero = draw_cv37_forward(p_q, enc_priv, sc_mid_unpacked)
    assert d_hat_zero.shape == (B, 37, 4)
    assert d_hat_zero.dtype == jnp.float32
    assert float(jnp.max(jnp.abs(d_hat_zero))) == 0.0

    target = jnp.asarray(rng.normal(0.0, 1.0, (B, 37, 4)), dtype=jnp.float32)

    def _mse(params_in: dict[str, jax.Array], enc_in: jax.Array, sc_in: jax.Array) -> jax.Array:
        pred = draw_cv37_forward(params_in, enc_in, sc_in)
        return jnp.mean((pred - target) ** 2)

    g_p0, g_enc0, g_sc0 = jax.grad(_mse, argnums=(0, 1, 2))(p_q, enc_priv, sc_mid_unpacked)
    assert float(jnp.max(jnp.abs(g_p0["draw_cv37.w_out"]))) > 1.0e-4
    assert float(jnp.max(jnp.abs(g_enc0))) == 0.0
    assert float(jnp.max(jnp.abs(g_sc0))) == 0.0

    # Non-zero w_out/b_out: MUST still have exact 0.0 gradient w.r.t. enc_priv & chosen_sc_mid_act!
    p_nz = dict(p_q)
    p_nz["draw_cv37.w_out"] = jnp.asarray(rng.normal(0.0, 0.2, (4, 128)), dtype=jnp.float32)
    p_nz["draw_cv37.b_out"] = jnp.asarray([0.1, -0.2, 0.3, -0.1], dtype=jnp.float32)
    g_p, g_enc, g_sc = jax.grad(_mse, argnums=(0, 1, 2))(p_nz, enc_priv, sc_mid_unpacked)
    assert float(jnp.max(jnp.abs(g_enc))) == 0.0
    assert float(jnp.max(jnp.abs(g_sc))) == 0.0
    for k in DRAW_CV37_KEYS:
        assert bool(jnp.all(jnp.isfinite(g_p[k]))), f"Non-finite grad on {k}"
        assert float(jnp.max(jnp.abs(g_p[k]))) > 1.0e-5, f"Vanished grad on {k}"

    # Verify draw_cv37_forward accepts packed enc_sb identically to unpacked enc_priv
    d_unpacked = draw_cv37_forward(p_nz, enc_priv, sc_mid_unpacked)
    d_packed = draw_cv37_forward(p_nz, enc_sb, sc_mid_unpacked)
    assert float(jnp.max(jnp.abs(d_unpacked - d_packed))) == 0.0


def test_draw_cv37_s3c_equivariance_all_6_perms() -> None:
    cfg_q = _privq_cfg(enable_draw_cv37_head=True)
    p_q = init_model_params(cfg_q, seed=83)
    rng = np.random.default_rng(89)
    p_q["draw_cv37.w_out"] = jnp.asarray(rng.normal(0.0, 0.3, (4, 128)), dtype=jnp.float32)
    p_q["draw_cv37.b_out"] = jnp.asarray([0.2, -0.1, 0.05, -0.15], dtype=jnp.float32)

    B = 4
    W = cfg_q.width
    enc_priv = jnp.asarray(
        rng.normal(0.0, 0.7, (B, SEQ_LEN, W)).astype(np.float32), dtype=jnp.bfloat16
    )
    sc_mid = jnp.asarray(rng.normal(0.0, 0.7, (B, W)).astype(np.float32), dtype=jnp.bfloat16)

    base_out = draw_cv37_forward(p_q, enc_priv, sc_mid)  # [B, 37, 4]
    assert base_out.shape == (B, 37, 4)

    # Confirm red-5 slots 34, 35, 36 are genuinely distinct so permutation test is non-trivial
    assert float(jnp.max(jnp.abs(base_out[:, 34, :] - base_out[:, 35, :]))) > 1.0e-3
    assert float(jnp.max(jnp.abs(base_out[:, 35, :] - base_out[:, 36, :]))) > 1.0e-3

    for perm_id in range(6):
        tok_gather = jnp.asarray(S3_TOKEN39_GATHER[perm_id], dtype=jnp.int32)
        tile37_gather = jnp.asarray(S3_TILE37_GATHER[perm_id], dtype=jnp.int32)
        enc_perm = enc_priv[:, tok_gather, :]
        out_perm = draw_cv37_forward(p_q, enc_perm, sc_mid)
        expected_perm = base_out[:, tile37_gather, :]

        diff_all = float(jnp.max(jnp.abs(out_perm - expected_perm)))
        diff_34 = float(jnp.max(jnp.abs(out_perm[:, :34, :] - expected_perm[:, :34, :])))
        diff_red5 = float(jnp.max(jnp.abs(out_perm[:, 34:37, :] - expected_perm[:, 34:37, :])))
        assert diff_all < 1.0e-5, f"perm_id={perm_id} max_diff={diff_all}"
        assert diff_34 < 1.0e-5, f"perm_id={perm_id} faces34 max_diff={diff_34}"
        assert diff_red5 < 1.0e-5, f"perm_id={perm_id} red5 max_diff={diff_red5}"


def main() -> None:
    tests = [
        test_abc1b_param_specs_init_and_region_b,
        test_abc1b_zero_init_identity_and_skip_q_pub_head,
        test_abc1b_pack_w_head_8_and_cand_direct_zero_double_softcap,
        test_abc1b_and_draw_cv37_safetensors_io_and_eval_tpu_drop,
        test_draw_cv37_zero_init_stop_gradient_and_extract_mid_act,
        test_draw_cv37_s3c_equivariance_all_6_perms,
    ]
    t0 = time.perf_counter()
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"[PASS] {fn.__name__} ({time.perf_counter() - ts:.2f}s)")
    print(
        f"ALL {len(tests)}/{len(tests)} ABC-1b + DrawCV-37 CPU tests PASSED "
        f"in {time.perf_counter() - t0:.2f}s"
    )


if __name__ == "__main__":
    main()
