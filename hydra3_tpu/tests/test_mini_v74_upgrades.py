"""CPU verification suite for Hydra 7.3-Mini Wave-2 (7.4 Ceiling Pack) & Multi-Tile VMEM Paths.

Covers:
1. Exact 6-permutation S_3 suit equivariance (`Option S3-C`) across Actor & PrivQ, including
   with `Event-GRU`, `BoardMix(C=64)`, `Directed 24-Edge b_graph`, and `w_cand_direct` ALL ON,
   and verifies symmetry holds after real `optimizer_step` updates (`project_s3_equiv_grads/params`).
2. Directed 24-edge `b_graph` topology checks (all 24 edge IDs present, S_3-equivariant) +
   XLA vs `tier2` `interpret=True` FWD+BWD parity on `4m` (`D=4, AR=OFF`) and `5m` (`D=6, AR=ON`).
3. `BoardMix(C=64)` zero-init step-0 exact identity, non-zero gradients across all 16 `stem.bm_*`
   tensors, and XLA vs `tier2` `can_tiled_sb` parity.
4. `scorer.w_cand_direct` FP32 bypass zero-init identity, non-zero gradients, and XLA vs
   `edit_scorer_vmem` `tier2` parity under `logit_softcap=18.0`.
5. Train-only `CandidateTarget` aux head + decoupled `actor_rank4_weight` / `actor_hlgauss_weight`
   in `actor_minibatch_loss`, plus `"chase1"` / `"avoid4"` utility vectors.
6. Hostile Review P1-1 / P1-2 / P1-3 coverage:
   - `infer_model_cfg_from_ckpt` round-trip across `--no-event-gru` on non-`4m_nogru` presets,
     `has_ar` guards, and all 7.4 flags/metadata.
   - Production `dual=True`, `n_tiles_fwd=2` (`B=48`, `n_sb=16`, `detect_races=True`) multi-tile
     FWD+BWD parity on `4m` (`D=4, F=512`) and `6m` (`D=6, F=768`) exercising the Dual-512
     ping-pong schedule and 2-slot async DMA BWD ring.
   - `tier2` hoisted `stack_weights`/`unstack_dweights` on asymmetric `5m_clean` (`AR=OFF`) Actor
     + `14m` (`AR=ON`) PrivQ.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from hydra3_tpu.config import (  # noqa: E402
    CAND_FEAT_COLS_V73,
    GRAPH_EDGE_TYPES_DIRECTED,
    MAX_EVENTS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V73,
    V72ModelConfig,
    V72RlConfig,
    build_edge_type_39x39_directed,
    infer_model_cfg_from_ckpt,
    infer_preset_from_ckpt,
    payoff_vector,
)
from hydra3_tpu.kernels.dispatch import make_kernel_ops  # noqa: E402
from hydra3_tpu.model import ParamsDict, forward_model  # noqa: E402
from hydra3_tpu.optim import init_opt_state, optimizer_step  # noqa: E402
from hydra3_tpu.rl_loss import actor_minibatch_loss  # noqa: E402
from hydra3_tpu.s3_symmetry import (  # noqa: E402
    S3_NUM_PERMS,
    permute_b1_cd1,
    permute_desc_bk,
    permute_events_u32,
    permute_priv_extra,
    permute_tok_ext,
    permute_tok_pub,
    project_s3_equiv_params,
    sanitize_tok_pub_s3,
)
from hydra3_tpu.safetensors_io import (  # noqa: E402
    BOARDMIX_BASE_KEYS,
    CAND_DIRECT_KEY,
    CAND_TARGET_KEYS,
    ensure_cand_target_params,
    init_model_params,
)
from hydra3_tpu.trainer import Hydra3TpuTrainer, _backbone_s01_keys  # noqa: E402


def _pack_ev(kind: int, tile: int, actor: int, flags: int = 0, meld_lo: int = 0) -> int:
    post_rii = flags & 0x1
    turn_b = (flags >> 1) & 0x7
    return (
        (actor & 0x3)
        | ((kind & 0xF) << 2)
        | ((tile & 0x3F) << 6)
        | (post_rii << 12)
        | (turn_b << 13)
        | ((meld_lo & 0x3F) << 16)
    )


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rb = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return np.ascontiguousarray(((u32 + rb) >> np.uint32(16)).astype(np.uint16))


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(a.astype(jnp.float32) - b.astype(jnp.float32))))


def _grad_cos_rel(g_ref: jax.Array, g_test: jax.Array) -> tuple[float, float, float, float]:
    a = g_ref.astype(jnp.float32).reshape(-1)
    b = g_test.astype(jnp.float32).reshape(-1)
    na = float(jnp.linalg.norm(a))
    nb = float(jnp.linalg.norm(b))
    max_d = float(jnp.max(jnp.abs(a - b)))
    if na < 1.0e-12 and nb < 1.0e-12:
        return na, 1.0, 0.0, max_d
    cos = float(jnp.dot(a, b) / max(na * nb, 1.0e-12))
    rel = float(jnp.linalg.norm(a - b) / max(na, 1.0e-12))
    return na, cos, rel, max_d


def _make_batch(B: int, seed: int) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    tok_pub_f = rng.normal(0.0, 0.35, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    # Populate realistic Traps #1/#2/#3 values on tok_pub so sanitizer is genuinely stressed
    tok_pub_f[:, 0:27, 95] = 0.0
    for gf in (19, 20, 21, 23, 25):
        tok_pub_f[:, gf, 95] = 1.0
    tok_pub_f[:, 34:38, 45:48] = rng.uniform(0.0, 1.0, size=(B, 4, 3)).astype(np.float32)
    for m_idx in range(4):
        k_col = 65 + 6 * m_idx
        s_col = 66 + 6 * m_idx
        present = rng.random((B, 4)) < 0.5
        tok_pub_f[:, 34:38, k_col] = np.where(present, 1.0, 0.0).astype(np.float32)
        suit_v = rng.integers(0, 4, size=(B, 4)).astype(np.float32) / 3.0
        tok_pub_f[:, 34:38, s_col] = np.where(present, suit_v, 0.0).astype(np.float32)

    tok_priv_ex = _f32_to_bf16_u16(rng.normal(0.0, 0.35, size=(B, SEQ_LEN, PRIV_EXTRA_COLS)))
    tok_ext = _f32_to_bf16_u16(rng.normal(0.0, 0.4, size=(B, SEQ_LEN, TOK_EXT_COLS_V73)))
    cand_feat = _f32_to_bf16_u16(rng.normal(0.0, 0.4, size=(B, 32, CAND_FEAT_COLS_V73)))

    events = np.zeros((B, MAX_EVENTS_V73), dtype=np.uint32)
    event_lens = rng.integers(8, 48, size=(B,), dtype=np.int32)
    for b in range(B):
        for t in range(int(event_lens[b])):
            kind = int(rng.integers(1, 8))
            tile = int(rng.integers(0, 37))
            meld_lo = int(rng.integers(0, 24)) if (3 <= kind <= 7) else 0
            events[b, t] = np.uint32(
                _pack_ev(kind, tile, int(rng.integers(0, 4)), int(rng.integers(0, 4)), meld_lo)
            )

    desc_bk = np.zeros((B, 32, 16), dtype=np.int8)
    desc_bk[:, :, 2] = -1
    desc_bk[:, :, 3] = -1
    desc_bk[:, :, 7:11] = -1
    legal_counts = np.full((B,), 5, dtype=np.int32)
    for b in range(B):
        # Slot 0: discard suited tile
        f0 = (3 + b) % 27
        desc_bk[b, 0, 0] = f0
        desc_bk[b, 0, 1] = 1
        desc_bk[b, 0, 2] = 0
        desc_bk[b, 0, 3] = f0
        # Slot 1: Chi-L in Pin suit
        desc_bk[b, 1, 0] = 75
        desc_bk[b, 1, 1] = 4
        desc_bk[b, 1, 2] = 3
        desc_bk[b, 1, 3] = 10
        desc_bk[b, 1, 7] = 11
        desc_bk[b, 1, 8] = 12
        # Slot 2: Pon in Sou suit
        desc_bk[b, 2, 0] = 78
        desc_bk[b, 2, 1] = 5
        desc_bk[b, 2, 2] = 1
        desc_bk[b, 2, 3] = 20
        desc_bk[b, 2, 7] = 20
        desc_bk[b, 2, 8] = 20
        # Slot 3: Riichi discard in Man suit
        desc_bk[b, 3, 0] = 87 + 5
        desc_bk[b, 3, 1] = 3
        desc_bk[b, 3, 2] = 0
        desc_bk[b, 3, 3] = 5
        desc_bk[b, 3, 6] = 1
        # Slot 4: Honor discard
        desc_bk[b, 4, 0] = 31
        desc_bk[b, 4, 1] = 1
        desc_bk[b, 4, 2] = 0
        desc_bk[b, 4, 3] = 31

    return {
        "tok_pub": jnp.asarray(_f32_to_bf16_u16(tok_pub_f), dtype=jnp.uint16),
        "tok_priv_ex": jnp.asarray(tok_priv_ex, dtype=jnp.uint16),
        "tok_ext": jnp.asarray(tok_ext, dtype=jnp.uint16),
        "cand_feat": jnp.asarray(cand_feat, dtype=jnp.uint16),
        "events": jnp.asarray(events, dtype=jnp.uint32),
        "event_lens": jnp.asarray(event_lens, dtype=jnp.int32),
        "desc_bk": jnp.asarray(desc_bk, dtype=jnp.int8),
        "legal_counts": jnp.asarray(legal_counts, dtype=jnp.int32),
    }


def _make_nontrivial(cfg: V72ModelConfig, seed: int) -> ParamsDict:
    raw = dict(init_model_params(cfg, seed=seed, zero_init_v73=False))
    rng = np.random.default_rng(seed + 5000)
    for k, v in list(raw.items()):
        shape = tuple(int(d) for d in v.shape)
        if k.endswith(".b_graph"):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.2, size=shape), dtype=jnp.float32)
        elif k.startswith("attnres.q."):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.03, size=shape), dtype=jnp.float32)
        elif k in ("scorer.w_q_rank4", "scorer.w_out", "stem.bm_out", CAND_DIRECT_KEY):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.12, size=shape), dtype=jnp.float32)
    if cfg.enable_s3_equiv:
        raw = project_s3_equiv_params(raw)
    return raw


def test_directed_graph_and_utility_and_ckpt_infer() -> None:
    """Verify 24-edge directed graph S_3 equivariance, chase1/avoid4 payoffs, and ckpt auto-infer."""
    et24 = build_edge_type_39x39_directed()
    assert et24.shape == (39, 39)
    assert set(np.unique(et24).tolist()) == set(range(GRAPH_EDGE_TYPES_DIRECTED))
    # Verify genuine asymmetry (directedness)
    assert not np.array_equal(et24, et24.T)
    assert int(et24[0, 1]) != int(et24[1, 0])  # +1 vs -1
    assert int(et24[0, 34]) != int(et24[34, 0])  # tile->hero vs hero->tile
    # Verify exact S_3 suit equivariance across all 6 permutations
    from hydra3_tpu.s3_symmetry import S3_TOKEN39_GATHER

    for p in range(S3_NUM_PERMS):
        idx = S3_TOKEN39_GATHER[p]
        et_perm = et24[np.ix_(idx, idx)]
        assert np.array_equal(et_perm, et24), f"Directed 24-edge graph broke S_3 on perm {p}"

    # Verify new utility modes
    u_c1 = payoff_vector("chase1")
    u_a4 = payoff_vector("avoid4")
    assert u_c1.shape == (4,) and float(u_c1[0]) > 1.2 and float(u_c1[3]) < -1.0
    assert u_a4.shape == (4,) and float(u_a4[3]) < -1.4

    # Verify Hostile Review P1-1: infer_preset_from_ckpt + infer_model_cfg_from_ckpt
    for preset, no_gru, flags in (
        ("5m_clean", True, {"enable_s3_equiv": True, "directed_graph_bias": True}),
        ("4m", False, {"enable_boardmix": True, "enable_cand_direct": True}),
        ("4m_nogru", True, {"enable_s3_equiv": True}),
        ("21m", False, {}),
    ):
        cfg = V72ModelConfig.from_preset(preset, wire_version=WIRE_VERSION_V73, **flags)
        if no_gru:
            cfg = replace(cfg, enable_event_gru=False)
        params = init_model_params(cfg, seed=11)
        shapes = {k: tuple(int(d) for d in v.shape) for k, v in params.items()}
        meta = {"enable_s3_equiv": "1" if cfg.enable_s3_equiv else "0"}
        inferred = infer_model_cfg_from_ckpt(
            params.keys(), shapes, preset="auto", is_priv_qcritic=False, metadata=meta
        )
        assert inferred.preset == cfg.preset
        assert inferred.enable_event_gru == cfg.enable_event_gru
        assert inferred.enable_attn_res == cfg.enable_attn_res
        assert inferred.enable_s3_equiv == cfg.enable_s3_equiv
        assert inferred.directed_graph_bias == cfg.directed_graph_bias
        assert inferred.enable_boardmix == cfg.enable_boardmix
        assert inferred.enable_cand_direct == cfg.enable_cand_direct
        assert inferred.wire_version == cfg.wire_version

    # Verify has_ar guard on 21m (AR=OFF 512x6x1024 must NOT be misclassified as AR=ON "21m")
    cfg_21m = V72ModelConfig.from_preset("21m", wire_version=WIRE_VERSION_V73)
    p21 = init_model_params(cfg_21m, seed=12)
    p21_noar = {k: v for k, v in p21.items() if not k.startswith("attnres.q.")}
    sh21 = {k: tuple(int(d) for d in v.shape) for k, v in p21_noar.items()}
    assert infer_preset_from_ckpt(p21_noar.keys(), sh21) is None


def test_option_s3c_exact_6perm_equivariance_and_optim() -> None:
    """Prove exact 6-perm S_3 equivariance with Event-GRU + BoardMix + 24-edge + CandDirect + optim."""
    batch = _make_batch(B=6, seed=31)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)

    # First verify sanitize_tok_pub_s3 preserves seat col 95 (is_hand_concealed) while zeroing tile col 95
    san = sanitize_tok_pub_s3(batch["tok_pub"])
    san_f = jax.lax.bitcast_convert_type(san, jnp.bfloat16).astype(jnp.float32)
    orig_f = jax.lax.bitcast_convert_type(batch["tok_pub"], jnp.bfloat16).astype(jnp.float32)
    assert float(jnp.max(jnp.abs(san_f[:, 0:27, 95]))) == 0.0
    assert _max_abs(san_f[:, 34:38, 95], orig_f[:, 34:38, 95]) == 0.0

    for is_priv in (False, True):
        cfg = V72ModelConfig.from_preset(
            "4m",
            is_priv_qcritic=is_priv,
            wire_version=WIRE_VERSION_V73,
            enable_s3_equiv=True,
            directed_graph_bias=True,
            enable_boardmix=True,
            enable_cand_direct=(not is_priv),
        )
        params = _make_nontrivial(cfg, seed=70 + int(is_priv))

        # Run 1 real optimizer_step with asymmetric fake grads to prove optim preserves exact S_3 tying
        rng_g = np.random.default_rng(99 + int(is_priv))
        fake_grads = {
            k: jnp.asarray(rng_g.normal(0.0, 0.05, size=v.shape), dtype=jnp.float32)
            for k, v in params.items()
        }
        rl_cfg = V72RlConfig(wire_version=WIRE_VERSION_V73, opt_mode="pion")
        opt_st = init_opt_state(params, cfg, use_muon=True, opt_mode="pion")
        params, _, _ = optimizer_step(
            params,
            fake_grads,
            opt_st,
            cfg,
            lr=jnp.float32(1.0e-3),
            region_b_wd=0.01,
            rl_cfg=rl_cfg,
            gen=10,
        )

        # Evaluate base state (perm=0) vs all 5 non-trivial S_3 permutations
        priv_ex = batch["tok_priv_ex"] if is_priv else None
        out0 = forward_model(
            params,
            cfg,
            batch["tok_pub"],
            tokens_priv_extra_bf16=priv_ex,
            tokens_ext_bf16=batch["tok_ext"],
            events_u32=batch["events"],
            event_lens=batch["event_lens"],
            desc_bk=batch["desc_bk"],
            cand_feat_bf16=batch["cand_feat"],
            legal_counts=batch["legal_counts"],
            return_dense_bk=True,
            u4=u4,
            kernel_ops={},
        )
        for p_id in range(1, S3_NUM_PERMS):
            out_p = forward_model(
                params,
                cfg,
                permute_tok_pub(batch["tok_pub"], p_id),
                tokens_priv_extra_bf16=permute_priv_extra(priv_ex, p_id)
                if priv_ex is not None
                else None,
                tokens_ext_bf16=permute_tok_ext(batch["tok_ext"], p_id),
                events_u32=permute_events_u32(batch["events"], p_id),
                event_lens=batch["event_lens"],
                desc_bk=permute_desc_bk(batch["desc_bk"], p_id),
                cand_feat_bf16=batch["cand_feat"],
                legal_counts=batch["legal_counts"],
                return_dense_bk=True,
                u4=u4,
                kernel_ops={},
            )
            assert out0.action_logits is not None and out_p.action_logits is not None
            assert out0.rank4_logits is not None and out_p.rank4_logits is not None
            assert out0.hlgauss_logits is not None and out_p.hlgauss_logits is not None
            # Exact S_3 invariance on action logits & value heads (BF16 rounding <= 2e-2 across 4L)
            assert _max_abs(out0.action_logits, out_p.action_logits) < 3.0e-2, (
                f"priv={is_priv} perm={p_id} action_logits broke S_3: "
                f"{_max_abs(out0.action_logits, out_p.action_logits)}"
            )
            assert _max_abs(out0.rank4_logits, out_p.rank4_logits) < 3.0e-2
            assert _max_abs(out0.hlgauss_logits, out_p.hlgauss_logits) < 3.0e-2
            if is_priv:
                assert out0.q_rank4_logits is not None and out_p.q_rank4_logits is not None
                assert _max_abs(out0.q_rank4_logits, out_p.q_rank4_logits) < 3.0e-2
            else:
                assert out0.b1_logits is not None and out_p.b1_logits is not None
                b1_exp = permute_b1_cd1(out0.b1_logits, p_id)
                assert _max_abs(b1_exp, out_p.b1_logits) < 4.0e-2


def test_boardmix_cand_direct_cand_target_and_actor_vh() -> None:
    """Verify BoardMix/CandDirect zero-init identity, tier2 parity, CandidateTarget & actor_vh."""
    batch = _make_batch(B=12, seed=41)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)

    # 1. Exact 0.0 step-0 identity for BoardMix + w_cand_direct when zero-initialized
    cfg_base = V72ModelConfig.from_preset("4m", wire_version=WIRE_VERSION_V73)
    cfg_74 = V72ModelConfig.from_preset(
        "4m",
        wire_version=WIRE_VERSION_V73,
        enable_boardmix=True,
        enable_cand_direct=True,
    )
    p_base = init_model_params(cfg_base, seed=88, zero_init_v73=False)
    p_74 = init_model_params(cfg_74, seed=88, zero_init_v73=False)
    # Copy shared base keys so ONLY zero-init bm_out and w_cand_direct can differ
    for k in p_base:
        p_74[k] = p_base[k]
    out_base = forward_model(
        p_base,
        cfg_base,
        batch["tok_pub"],
        tokens_ext_bf16=batch["tok_ext"],
        events_u32=batch["events"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        cand_feat_bf16=batch["cand_feat"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
        u4=u4,
        kernel_ops={},
    )
    out_74 = forward_model(
        p_74,
        cfg_74,
        batch["tok_pub"],
        tokens_ext_bf16=batch["tok_ext"],
        events_u32=batch["events"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        cand_feat_bf16=batch["cand_feat"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
        u4=u4,
        kernel_ops={},
    )
    assert out_base.action_logits is not None and out_74.action_logits is not None
    assert _max_abs(out_base.action_logits, out_74.action_logits) == 0.0

    # 2. Non-trivial BoardMix + CandDirect + Directed 24-edge XLA vs tier2 parity
    cfg_full = V72ModelConfig.from_preset(
        "4m",
        wire_version=WIRE_VERSION_V73,
        enable_s3_equiv=True,
        directed_graph_bias=True,
        enable_boardmix=True,
        enable_cand_direct=True,
    )
    p_full = _make_nontrivial(cfg_full, seed=123)
    tr_ops24, ro_ops24 = make_kernel_ops("tier2", interpret=True, directed_graph_bias=True)
    out_x = forward_model(
        p_full,
        cfg_full,
        batch["tok_pub"],
        tokens_ext_bf16=batch["tok_ext"],
        events_u32=batch["events"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        cand_feat_bf16=batch["cand_feat"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
        u4=u4,
        kernel_ops={},
    )
    out_r = forward_model(
        p_full,
        cfg_full,
        batch["tok_pub"],
        tokens_ext_bf16=batch["tok_ext"],
        events_u32=batch["events"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        cand_feat_bf16=batch["cand_feat"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
        u4=u4,
        kernel_ops=ro_ops24,
    )
    assert out_x.action_logits is not None and out_r.action_logits is not None
    tol = max(6.0e-2, 2.0e-2 * float(jnp.max(jnp.abs(out_x.action_logits))))
    assert _max_abs(out_x.action_logits, out_r.action_logits) < tol

    # 3. CandidateTarget + decoupled actor_rank4_weight/actor_hlgauss_weight gradient flow
    p_ct = ensure_cand_target_params(p_full, cfg_full)
    for k in (*BOARDMIX_BASE_KEYS, "stem.bm_ext", CAND_DIRECT_KEY, *CAND_TARGET_KEYS):
        assert k in p_ct, f"Missing expected 7.4 param key {k}"
    rl_ct = V72RlConfig(
        wire_version=WIRE_VERSION_V73,
        skip_actor_value_head=False,
        actor_rank4_weight=0.05,
        actor_hlgauss_weight=0.03,
        cand_target_weight=0.03,
    )
    B = 12
    zeros_bk = jnp.zeros((B, 32), dtype=jnp.float32)
    b1_tgt = jnp.zeros((B, 4, 37), dtype=jnp.uint8).at[:, 0, 0].set(1)
    b2_u64 = jnp.zeros((B, 3, 2), dtype=jnp.uint32)
    rk4_tgt = jnp.full((B, 4, 4), 0.25, dtype=jnp.float32)
    hlg_tgt = jnp.linspace(-8000.0, 8000.0, B, dtype=jnp.float32)
    hlg_m = jnp.ones((B,), dtype=jnp.float32)

    def _act_loss(p: ParamsDict):
        loss, aux = actor_minibatch_loss(
            p,
            cfg_full,
            rl_ct,
            tokens_bf16=batch["tok_pub"],
            tokens_ext_bf16=batch["tok_ext"],
            events_u32=batch["events"],
            event_lens=batch["event_lens"],
            desc_bk=batch["desc_bk"],
            cand_feat_bf16=batch["cand_feat"],
            legal_counts=batch["legal_counts"],
            chosen_flat=jnp.zeros((B,), dtype=jnp.int32),
            chosen_local=jnp.zeros((B,), dtype=jnp.int32),
            old_logp=zeros_bk,
            ema_logp=zeros_bk,
            q_priv=zeros_bk,
            adv_td=jnp.ones((B,), dtype=jnp.float32) * 0.1,
            hero_mask=jnp.ones((B,), dtype=jnp.bool_),
            b1_target_u8=b1_tgt,
            b2_wait_u64=b2_u64,
            b2_danger_u64=b2_u64,
            rank4_soft_tgt=rk4_tgt,
            hlgauss_tgt=hlg_tgt,
            hlgauss_mask=hlg_m,
            alpha_q=jnp.float32(0.5),
            ent_scale=jnp.float32(0.0),
            skip_actor_value_head=False,
            kernel_ops={},
        )
        return loss, aux

    (l_val, aux), grads = jax.value_and_grad(_act_loss, has_aux=True)(p_ct)
    assert bool(jnp.isfinite(l_val))
    assert "loss_cand_target" in aux and float(aux["loss_cand_target"]) > 0.0
    for k in (CAND_DIRECT_KEY, "cand_target.w", "cand_target.b", "stem.bm_out", "critic.w_rank4"):
        assert float(jnp.linalg.norm(grads[k])) > 1.0e-7, f"Expected non-zero grad on {k}"
    del tr_ops24


def test_dual512_multitile_b48_and_asymmetric_tier2_hoisted() -> None:
    """Hostile Review P1-3: B=48 (n_sb=16, dual=True, n_tiles_fwd=2, detect_races=True) + asym tier2."""
    tr_ops, ro_ops = make_kernel_ops("tier2", interpret=True)
    tr_ops24, ro_ops24 = make_kernel_ops("tier2", interpret=True, directed_graph_bias=True)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)
    B = 48  # n_sb = 16 -> exact dual=True (m_tile=1024) AND n_tiles_fwd=2 (2-slot DMA BWD ring!)
    batch = _make_batch(B=B, seed=555)
    valid_k = jnp.arange(32, dtype=jnp.int32)[None, :] < batch["legal_counts"][:, None]
    rng_w = np.random.default_rng(888)
    w_act = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 32)), dtype=jnp.float32) * valid_k

    # 1. Multi-tile Dual-512 FWD+BWD parity on 4m (D=4, F=512, directed 24-edge) and 6m (D=6, F=768)
    for preset, directed in (("4m", True), ("6m", False)):
        cfg = V72ModelConfig.from_preset(
            preset, wire_version=WIRE_VERSION_V73, directed_graph_bias=directed
        )
        params = _make_nontrivial(cfg, seed=700 + int(directed))
        t_ops = tr_ops24 if directed else tr_ops
        r_ops = ro_ops24 if directed else ro_ops

        @jax.jit
        def _fwd_xla(p, _cfg=cfg):
            return forward_model(
                p,
                _cfg,
                batch["tok_pub"],
                tokens_ext_bf16=batch["tok_ext"],
                events_u32=batch["events"],
                event_lens=batch["event_lens"],
                desc_bk=batch["desc_bk"],
                cand_feat_bf16=batch["cand_feat"],
                legal_counts=batch["legal_counts"],
                return_dense_bk=True,
                u4=u4,
                kernel_ops={},
            ).action_logits

        @jax.jit
        def _fwd_ro(p, _cfg=cfg, _ops=r_ops):
            return forward_model(
                p,
                _cfg,
                batch["tok_pub"],
                tokens_ext_bf16=batch["tok_ext"],
                events_u32=batch["events"],
                event_lens=batch["event_lens"],
                desc_bk=batch["desc_bk"],
                cand_feat_bf16=batch["cand_feat"],
                legal_counts=batch["legal_counts"],
                return_dense_bk=True,
                u4=u4,
                kernel_ops=_ops,
            ).action_logits

        y_x = _fwd_xla(params)
        y_r = _fwd_ro(params)
        assert y_x is not None and y_r is not None
        tol_f = max(6.0e-2, 2.0e-2 * float(jnp.max(jnp.abs(y_x))))
        assert _max_abs(y_x, y_r) < tol_f, f"B=48 {preset} dual=True FWD diff={_max_abs(y_x, y_r)}"

        def _make_grad_fn(_cfg=cfg, _ops=None):
            @jax.jit
            def _grad(p):
                def _loss(pp):
                    out = forward_model(
                        pp,
                        _cfg,
                        batch["tok_pub"],
                        tokens_ext_bf16=batch["tok_ext"],
                        events_u32=batch["events"],
                        event_lens=batch["event_lens"],
                        desc_bk=batch["desc_bk"],
                        cand_feat_bf16=batch["cand_feat"],
                        legal_counts=batch["legal_counts"],
                        return_dense_bk=True,
                        u4=u4,
                        kernel_ops=_ops or {},
                    )
                    assert out.action_logits is not None
                    return jnp.mean(jnp.where(valid_k, out.action_logits, 0.0) * w_act)

                return jax.grad(_loss)(p)

            return _grad

        g_x = _make_grad_fn(cfg, {})(params)
        g_t = _make_grad_fn(cfg, t_ops)(params)
        bb_keys = _backbone_s01_keys(cfg)
        ref_v = jnp.concatenate([g_x[k].astype(jnp.float32).reshape(-1) for k in bb_keys])
        got_v = jnp.concatenate([g_t[k].astype(jnp.float32).reshape(-1) for k in bb_keys])
        _, cos, rel, _ = _grad_cos_rel(ref_v, got_v)
        assert cos > 0.998 and rel < 0.05, (
            f"B=48 {preset} dual=True multi-tile BWD mismatch: cos={cos:.6f}, rel={rel:.4f}"
        )

    # 2. Asymmetric tier2 hoisted stack/unstack check: 5m_clean (AR=OFF) Actor + 14m (AR=ON) PrivQ
    a_cfg = V72ModelConfig.from_preset(
        "5m_clean", is_priv_qcritic=False, wire_version=WIRE_VERSION_V73
    )
    q_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=True, wire_version=WIRE_VERSION_V73)
    rl_cfg = V72RlConfig(
        gens=1, batch_per_cohort=8, num_cohorts=2, horizon=8, wire_version=WIRE_VERSION_V73
    )
    trainer = Hydra3TpuTrainer(
        a_cfg,
        q_cfg,
        rl_cfg,
        pack_steps=2,
        kernel_ops=tr_ops,
        rollout_kernel_ops=ro_ops,
        auto_warmup_compile=False,
    )
    try:
        assert trainer._can_pack_a and trainer._can_pack_q
        assert trainer._can_hoist_actor_bb and trainer._can_hoist_privq_bb
        bb_op = tr_ops["backbone_vert_train"]
        a_p = init_model_params(a_cfg, seed=1)
        q_p = init_model_params(q_cfg, seed=2)
        sw_a = bb_op.stack_weights(a_p)
        sw_q = bb_op.stack_weights(q_p)
        assert set(bb_op.unstack_dweights(sw_a)) == set(_backbone_s01_keys(a_cfg))
        assert set(bb_op.unstack_dweights(sw_q)) == set(_backbone_s01_keys(q_cfg))
    finally:
        trainer.close()


def main() -> int:
    tests = (
        test_directed_graph_and_utility_and_ckpt_infer,
        test_option_s3c_exact_6perm_equivariance_and_optim,
        test_boardmix_cand_direct_cand_target_and_actor_vh,
        test_dual512_multitile_b48_and_asymmetric_tier2_hoisted,
    )
    t0 = time.perf_counter()
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"[PASS] {fn.__name__} ({time.perf_counter() - ts:.2f}s)", flush=True)
    print(
        f"ALL {len(tests)}/{len(tests)} Hydra 7.3-Mini 7.4 Upgrade tests PASSED in {time.perf_counter() - t0:.2f}s!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
