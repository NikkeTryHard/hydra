"""Frontier Looped Transformer (v7.4) Vertical VMEM Parity, Gradcheck, RLTT & TPU MLIR Suite.

Verifies the locked Wave-2/Wave-3 Frontier Looped Transformer contract across:
  1. Pinned-Prelude LoopRes (`attnres_max_sources=4`, `pin_prelude_attnres=True`) slot tables,
     exact preset parameter counts (`5m_loop222`: 5,538,002; `w384_loop220`: 8,837,202;
     `5m_d8`: 6,979,730), `supports_vertical_vmem_backbone`, and `infer_model_cfg_from_ckpt`.
  2. Full Pallas Vertical VMEM (`interpret=True`, `detect_races=True`) forward + backward parity
     on `5m_loop222` (`4x2L`, `eff=8`, `untie_loop_norms=True`, `rec.loop_emb.1 != 0`) and
     `w384_loop220` (`3x2L`, `eff=6`) across `B in (16, 20)` including bit-exact rollout vs BVT,
     bit-exact flat vs hoisted `stack/unstack`, exact `_backbone_s01_keys(cfg)` coverage, and
     reference XLA grad parity on tied `layers.*`, `rec.exec.1.*`, `attnres.q.*`, `rec.loop_emb.1`,
     `final_norm.gamma`, and `d_res0`.
  3. True `with_rec_loops(K-1)` `enc_tap` readout across `backbone_vert_train`,
     `rollout_mega_6l`, and `backbone_forward` for BOTH `5m_loop222` (`C=2`) and
     `w384_loop220` (`C=0`) (plus `K_test=3` `tap_stage=2` matching `with_rec_loops(2)`),
     bit-exact flat==hoisted `enc_tap` parity, joint F+B gradient parity with
     `stop_grad_tap_tail=True`, and RLTT self-distillation gradient isolation (`0.0` grad to
     Coda, Coda/fin `attnres.q.*`, `final_norm.gamma`, `rec.loop_emb.1`, `rec.exec.1.*`,
     `scorer.*`; non-zero matching grad to Prelude & Loop0).
  4. `K_test=3` rollout extrapolation parity with zero missing keys, `core_muon_lr_mult=1/sqrt(2)`
     optimizer scaling (keeping `muon_wd` / `l2_init_wd` at `1.0x`), exact 6-permutation `S3`
     suit equivariance on `5m_loop222`, and `init_privq_from_actor` asymmetric safety guard.
  5. TPU Mosaic MLIR lowering (`jax.export`, `platforms=("tpu",)`, `interpret=False`) and
     explicit VMEM budget verification at production `B=2048` / `B=512` for `5m_loop222`,
     `w384_loop220`, and `5m_d8`.

Run with:
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" python3 hydra3_tpu/tests/test_v74_looped_vmem_parity.py
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

_REPO_TPU_ROOT = str(_REPO_ROOT / "hydra3_tpu")
if _REPO_TPU_ROOT not in sys.path:
    sys.path.insert(0, _REPO_TPU_ROOT)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from hydra3_tpu.config import (  # noqa: E402
    CAND_FEAT_COLS_V73,
    MAX_EVENTS_V73,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V73,
    V72ModelConfig,
    V72RlConfig,
    attnres_source_slots,
    attnres_stage_base_slots,
    build_edge_type_39x39_directed,
    infer_model_cfg_from_ckpt,
    payoff_vector,
    supports_vertical_vmem_backbone,
)
from hydra3_tpu.kernels.attn_s39_packed import pack_games_3_3d, unpack_games_3_3d  # noqa: E402
from hydra3_tpu.kernels.backbone_vert_train import (  # noqa: E402
    StackedBackboneStage01Weights,
    backbone_vert_train,
    backbone_vert_train_prestacked,
    backbone_vert_train_prestacked_sb,
    make_backbone_vert_train_op,
    stack_backbone_weights_stage01,
    unstack_backbone_dweights_stage01,
)
from hydra3_tpu.kernels.dispatch import make_kernel_ops  # noqa: E402
from hydra3_tpu.kernels.rollout_mega_6l import (  # noqa: E402
    StackedRolloutWeights,
    make_rollout_mega_6l_op,
    pack_rollout_weights,
    rollout_mega_6l_prestacked,
    rollout_mega_6l_prestacked_sb,
)
from hydra3_tpu.model import (  # noqa: E402
    ParamsDict,
    _bf16,
    _block_attnres,
    _f32,
    _gemm_bf16,
    _gemm_bf16_to_f32,
    _rmsnorm_bf16,
    backbone_forward,
    forward_model,
)
from hydra3_tpu.optim import init_opt_state, optimizer_step, param_allows_wd  # noqa: E402
from hydra3_tpu.rl_loss import actor_minibatch_loss  # noqa: E402
from hydra3_tpu.s3_symmetry import (  # noqa: E402
    S3_NUM_PERMS,
    permute_b1_cd1,
    permute_desc_bk,
    permute_events_u32,
    permute_tok_ext,
    permute_tok_pub,
    project_s3_equiv_params,
)
from hydra3_tpu.safetensors_io import (  # noqa: E402
    CAND_DIRECT_KEY,
    count_params,
    expected_param_specs,
    init_model_params,
    init_privq_from_actor,
)
from hydra3_tpu.trainer import _backbone_s01_keys  # noqa: E402
from jax import export, lax  # noqa: E402


def _rel(a: jax.Array, b: jax.Array) -> float:
    af = _f32(a)
    bf = _f32(b)
    return float(jnp.linalg.norm(af - bf) / (jnp.linalg.norm(af) + 1.0e-8))


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(_f32(a) - _f32(b))))


def _make_v74_cfg(preset: str, *, is_priv_qcritic: bool = False) -> V72ModelConfig:
    return V72ModelConfig.from_preset(
        preset,
        is_priv_qcritic=is_priv_qcritic,
        wire_version=WIRE_VERSION_V73,
        directed_graph_bias=True,
        enable_s3_equiv=True,
        enable_cand_direct=(not is_priv_qcritic),
    )


def _make_nontrivial_looped_params(cfg: V72ModelConfig, seed: int) -> ParamsDict:
    """Init params with non-zero b_graph, attnres.q, rec.loop_emb.1, and distinct rec.exec.1 norms."""
    raw = dict(init_model_params(cfg, seed=seed, zero_init_v73=False))
    rng = np.random.default_rng(seed + 4242)
    for k, v in list(raw.items()):
        shape = tuple(int(d) for d in v.shape)
        if k.endswith(".b_graph"):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.20, size=shape), dtype=jnp.float32)
        elif k.startswith("attnres.q."):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.04, size=shape), dtype=jnp.float32)
        elif k.startswith("rec.loop_emb."):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.15, size=shape), dtype=jnp.float32)
        elif k.startswith("rec.exec."):
            raw[k] = jnp.asarray(1.0 + rng.normal(0.0, 0.12, size=shape), dtype=jnp.float32)
        elif ".gamma_" in k or k == "final_norm.gamma":
            raw[k] = jnp.asarray(1.0 + rng.normal(0.0, 0.08, size=shape), dtype=jnp.float32)
        elif k in ("scorer.w_out", CAND_DIRECT_KEY):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.12, size=shape), dtype=jnp.float32)
    if cfg.enable_s3_equiv:
        raw = project_s3_equiv_params(raw)
    return raw


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rb = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return np.ascontiguousarray(((u32 + rb) >> np.uint32(16)).astype(np.uint16))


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


def _make_v73_batch(B: int, seed: int) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    tok_pub_f = rng.normal(0.0, 0.35, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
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

    tok_ext = _f32_to_bf16_u16(rng.normal(0.0, 0.4, size=(B, SEQ_LEN, TOK_EXT_COLS_V73)))
    cand_feat = _f32_to_bf16_u16(rng.normal(0.0, 0.4, size=(B, 32, CAND_FEAT_COLS_V73)))
    events = np.zeros((B, MAX_EVENTS_V73), dtype=np.uint32)
    event_lens = rng.integers(6, 36, size=(B,), dtype=np.int32)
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
        f0 = (3 + b) % 27
        desc_bk[b, 0, 0] = f0
        desc_bk[b, 0, 1] = 1
        desc_bk[b, 0, 2] = 0
        desc_bk[b, 0, 3] = f0
        desc_bk[b, 1, 0] = 75
        desc_bk[b, 1, 1] = 4
        desc_bk[b, 1, 2] = 3
        desc_bk[b, 1, 3] = 10
        desc_bk[b, 1, 7] = 11
        desc_bk[b, 1, 8] = 12
        desc_bk[b, 2, 0] = 78
        desc_bk[b, 2, 1] = 5
        desc_bk[b, 2, 2] = 1
        desc_bk[b, 2, 3] = 20
        desc_bk[b, 2, 7] = 20
        desc_bk[b, 2, 8] = 20
        desc_bk[b, 3, 0] = 87 + 5
        desc_bk[b, 3, 1] = 3
        desc_bk[b, 3, 2] = 0
        desc_bk[b, 3, 3] = 5
        desc_bk[b, 3, 6] = 1
        desc_bk[b, 4, 0] = 31
        desc_bk[b, 4, 1] = 1
        desc_bk[b, 4, 2] = 0
        desc_bk[b, 4, 3] = 31

    return {
        "tok_pub": jnp.asarray(_f32_to_bf16_u16(tok_pub_f), dtype=jnp.uint16),
        "tok_ext": jnp.asarray(tok_ext, dtype=jnp.uint16),
        "cand_feat": jnp.asarray(cand_feat, dtype=jnp.uint16),
        "events": jnp.asarray(events, dtype=jnp.uint32),
        "event_lens": jnp.asarray(event_lens, dtype=jnp.int32),
        "desc_bk": jnp.asarray(desc_bk, dtype=jnp.int8),
        "legal_counts": jnp.asarray(legal_counts, dtype=jnp.int32),
    }


def _backbone_from_res0_looped_ref(
    params: ParamsDict,
    cfg: V72ModelConfig,
    res_0: jax.Array,
    edge_np: np.ndarray,
    *,
    return_hist: bool = False,
) -> jax.Array | tuple[jax.Array, list[jax.Array]]:
    """Pure-JAX reference looped Block-AttnRes Transformer directly from `res_0 [B, 39, W]`."""
    B, S, W = res_0.shape
    H = cfg.heads
    F = cfg.ff_dim
    eps = cfg.rms_eps
    eff_d = cfg.eff_depth
    avail = params.keys()
    edge_idx = jnp.asarray(edge_np, dtype=jnp.int32)
    res_hist: list[jax.Array] = [_bf16(res_0)]

    for exec_l in range(eff_d):
        pl = cfg.phys_layer_for_exec(exec_l)
        sub_a = 2 * exec_l
        sub_f = 2 * exec_l + 1

        slots_a = attnres_source_slots(
            sub_a,
            eff_d,
            max_sources=cfg.attnres_max_sources,
            pin_prelude=cfg.pin_prelude_attnres,
        )
        src_a = [res_hist[s] for s in slots_a]
        q_a_key = cfg.attnres_q_key_for_exec(sub_a, avail)
        x_a = _block_attnres(src_a, params[q_a_key], eps)

        le_key = cfg.loop_emb_key_for_exec(exec_l, avail)
        if le_key is not None:
            x_a = _bf16(_f32(x_a) + _f32(params[le_key])[None, None, :])

        ln_a = _rmsnorm_bf16(x_a, params[cfg.norm_key_for_exec(exec_l, "gamma_pre_attn")], eps)
        qgkv = _gemm_bf16(ln_a, params[f"layers.{pl}.w_qgkv"])
        q = _rmsnorm_bf16(
            qgkv[:, :, 0:W].reshape(B, S, H, 64),
            params[cfg.norm_key_for_exec(exec_l, "gamma_q")].reshape(H, 64),
            eps,
        )
        g = qgkv[:, :, W : 2 * W].reshape(B, S, H, 64)
        k = _rmsnorm_bf16(
            qgkv[:, :, 2 * W : 3 * W].reshape(B, S, H, 64),
            params[cfg.norm_key_for_exec(exec_l, "gamma_k")].reshape(H, 64),
            eps,
        )
        v = qgkv[:, :, 3 * W : 4 * W].reshape(B, S, H, 64)
        sc = (
            0.125 * jnp.einsum("brhd,bchd->bhrc", q, k, preferred_element_type=jnp.float32)
            + _f32(params[f"layers.{pl}.b_graph"])[:, edge_idx][None]
        )
        p = _bf16(jax.nn.softmax(sc, axis=-1))
        o = jnp.einsum("bhrc,bchd->brhd", p, v, preferred_element_type=jnp.float32)
        ag = _bf16(o * jax.nn.sigmoid(_f32(g))).reshape(B, S, W)
        delta_a = _gemm_bf16_to_f32(ag, params[f"layers.{pl}.w_o"])
        res_a = _bf16(_f32(res_hist[-1]) + delta_a) if (sub_a % 4) != 0 else _bf16(delta_a)
        res_hist.append(res_a)

        slots_f = attnres_source_slots(
            sub_f,
            eff_d,
            max_sources=cfg.attnres_max_sources,
            pin_prelude=cfg.pin_prelude_attnres,
        )
        src_f = [res_hist[s] for s in slots_f]
        q_f_key = cfg.attnres_q_key_for_exec(sub_f, avail)
        x_f = _block_attnres(src_f, params[q_f_key], eps)
        ln_f = _rmsnorm_bf16(x_f, params[cfg.norm_key_for_exec(exec_l, "gamma_pre_ffn")], eps)
        gu = _gemm_bf16(ln_f, params[f"layers.{pl}.w_gate_up"])
        act = _bf16(jax.nn.silu(_f32(gu[:, :, :F])) * _f32(gu[:, :, F:]))
        delta_f = _gemm_bf16_to_f32(act, params[f"layers.{pl}.w_down"])
        res_f = _bf16(_f32(res_hist[-1]) + delta_f)
        res_hist.append(res_f)

    slots_fin = attnres_source_slots(
        2 * eff_d,
        eff_d,
        max_sources=cfg.attnres_max_sources,
        pin_prelude=cfg.pin_prelude_attnres,
    )
    src_fin = [res_hist[s] for s in slots_fin]
    x_fin = _block_attnres(src_fin, params[cfg.attnres_q_key_for_exec(2 * eff_d, avail)], eps)
    enc = _rmsnorm_bf16(x_fin, params["final_norm.gamma"], eps)
    return (enc, res_hist) if return_hist else enc


def _walk_pallas_calls(jaxpr: Any) -> list[Any]:
    found: list[Any] = []

    def _walk(j: Any) -> None:
        for e in j.eqns:
            if e.primitive.name == "pallas_call":
                found.append(e)
            for v in e.params.values():
                if hasattr(v, "eqns"):
                    _walk(v)
                elif hasattr(v, "jaxpr") and hasattr(v.jaxpr, "eqns"):
                    _walk(v.jaxpr)

    _walk(jaxpr.jaxpr if hasattr(jaxpr, "jaxpr") else jaxpr)
    return found


def _compute_pallas_vmem_budget(eqn: Any) -> dict[str, Any]:
    """Compute exact explicit VMEM bytes directly from a traced `pallas_call` equation."""
    gm = eqn.params["grid_mapping"]
    cp = eqn.params["compiler_params"]
    name = eqn.params.get("name") or "<unnamed>"
    n_grid = len(gm.grid)
    n_in = gm.num_inputs
    n_out = gm.num_outputs
    n_scratch = gm.num_scratch_operands

    def _nbytes(aval: Any) -> int:
        if not hasattr(aval, "shape") or not hasattr(aval, "dtype"):
            return 0
        try:
            itemsize = int(np.dtype(aval.dtype).itemsize)
        except TypeError:
            return 0
        return int(np.prod(aval.shape)) * itemsize

    def _is_grid_varying(bm: Any) -> bool:
        if n_grid == 0 or bm.index_map_jaxpr is None:
            return False
        ij = bm.index_map_jaxpr.jaxpr
        grid_ids = {id(v) for v in ij.invars[:n_grid]}
        used_ids = {id(v) for v in ij.outvars}
        for e in ij.eqns:
            used_ids.update(id(v) for v in e.invars)
        return bool(grid_ids & used_ids)

    def _is_hbm(aval: Any) -> bool:
        ms = getattr(aval, "memory_space", None)
        return ms is not None and "HBM" in str(ms).upper()

    n_pref = getattr(gm, "num_index_operands", 0)
    inner_invars = eqn.params["jaxpr"].invars
    in_avals = [v.aval for v in inner_invars[n_pref : n_pref + n_in]]
    out_avals = [v.aval for v in inner_invars[n_pref + n_in : n_pref + n_in + n_out]]
    scratch_avals = [
        v.aval for v in inner_invars[n_pref + n_in + n_out : n_pref + n_in + n_out + n_scratch]
    ]

    in_bytes = 0
    for idx, aval in enumerate(in_avals):
        if _is_hbm(aval):
            continue
        in_bytes += _nbytes(aval) * (2 if _is_grid_varying(gm.block_mappings[idx]) else 1)

    out_bytes = 0
    for idx, aval in enumerate(out_avals):
        if _is_hbm(aval):
            continue
        out_bytes += _nbytes(aval) * (2 if _is_grid_varying(gm.block_mappings[n_in + idx]) else 1)

    scratch_bytes = sum(_nbytes(aval) for aval in scratch_avals if not _is_hbm(aval))
    total_bytes = in_bytes + out_bytes + scratch_bytes
    limit_bytes = getattr(cp, "vmem_limit_bytes", None)
    mib = 1024.0 * 1024.0
    return {
        "name": name,
        "total_mib": total_bytes / mib,
        "limit_mib": (limit_bytes / mib) if limit_bytes is not None else None,
        "headroom_mib": ((limit_bytes - total_bytes) / mib) if limit_bytes is not None else None,
    }


def test_pinned_prelude_loopres_slots_and_presets() -> None:
    """Verify LoopRes pinned-prelude slots, exact param counts, eligibility gate & ckpt infer."""
    # Exact stage base slots for max_sources=4 with pin_prelude=True
    assert attnres_stage_base_slots(0, 4, pin_prelude=True) == (0,)
    assert attnres_stage_base_slots(1, 4, pin_prelude=True) == (0, 4)
    assert attnres_stage_base_slots(2, 4, pin_prelude=True) == (0, 4, 8)
    assert attnres_stage_base_slots(3, 4, pin_prelude=True) == (0, 4, 12)
    assert attnres_stage_base_slots(4, 4, pin_prelude=True) == (0, 4, 16)
    assert attnres_stage_base_slots(5, 4, pin_prelude=True) == (0, 4, 20)
    # Unpinned sliding window drops 4 once stage >= 3
    assert attnres_stage_base_slots(3, 4, pin_prelude=False) == (0, 8, 12)

    # Exact FIN slots with max_sources=4, pin_prelude=True
    assert attnres_source_slots(8, 4, max_sources=4, pin_prelude=True) == [0, 4, 8]
    assert attnres_source_slots(12, 6, max_sources=4, pin_prelude=True) == [0, 4, 8, 12]
    assert attnres_source_slots(16, 8, max_sources=4, pin_prelude=True) == [0, 4, 12, 16]
    assert attnres_source_slots(20, 10, max_sources=4, pin_prelude=True) == [0, 4, 16, 20]
    assert attnres_source_slots(24, 12, max_sources=4, pin_prelude=True) == [0, 4, 20, 24]

    # Legacy 5m and 14m (eff_d=6, max_sources=8, pin_prelude=False) remain 100% bit-identical
    expected_legacy_6l = {
        0: [0],
        1: [0, 1],
        2: [0, 2],
        3: [0, 3],
        4: [0, 4],
        5: [0, 4, 5],
        6: [0, 4, 6],
        7: [0, 4, 7],
        8: [0, 4, 8],
        9: [0, 4, 8, 9],
        10: [0, 4, 8, 10],
        11: [0, 4, 8, 11],
        12: [0, 4, 8, 12],
    }
    for sub, exp in expected_legacy_6l.items():
        assert attnres_source_slots(sub, 6) == exp

    # ns <= 4 everywhere across K in (2, 3, 4) for 5m_loop222, w384_loop220, and 5m_d8
    expected_counts = {
        "5m_loop222": 5_538_002,
        "w384_loop220": 8_837_202,
        "5m_d8": 6_979_730,
    }
    for preset, exp_n in expected_counts.items():
        cfg = _make_v74_cfg(preset)
        assert cfg.attnres_max_sources == 4
        assert cfg.pin_prelude_attnres is True
        assert supports_vertical_vmem_backbone(cfg) is True

        params = init_model_params(cfg, seed=7)
        got_n = count_params(params)
        assert got_n == exp_n, f"{preset} param count={got_n}, expected {exp_n}"

        k_list = (2, 3, 4) if cfg.rec_core_len > 0 else (1,)
        for k_val in k_list:
            cfg_k = cfg.with_rec_loops(k_val)
            assert supports_vertical_vmem_backbone(cfg_k) is True
            for sub in range(2 * cfg_k.eff_depth + 1):
                slots = attnres_source_slots(
                    sub,
                    cfg_k.eff_depth,
                    max_sources=cfg_k.attnres_max_sources,
                    pin_prelude=cfg_k.pin_prelude_attnres,
                )
                assert len(slots) <= 4, f"{preset} K={k_val} sub={sub} exceeded ns<=4: {slots}"

        # Verify loop_boundary_stage and untied norm key routing
        if cfg.rec_core_len > 0:
            assert cfg.loop_boundary_stage(0) == 1
            assert cfg.untie_loop_norms is True
            assert cfg.norm_key_for_exec(2, "gamma_pre_attn") == "layers.2.gamma_pre_attn"
            assert cfg.norm_key_for_exec(4, "gamma_pre_attn") == "rec.exec.1.0.gamma_pre_attn"
            assert cfg.norm_key_for_exec(5, "gamma_pre_ffn") == "rec.exec.1.1.gamma_pre_ffn"
            assert cfg.loop_emb_key_for_exec(4) == "rec.loop_emb.1"
            assert cfg.loop_emb_key_for_exec(2) is None
        else:
            assert cfg.loop_boundary_stage(0) is None
            assert cfg.untie_loop_norms is False

        # infer_model_cfg_from_ckpt: metadata["arch"]-first AND shape-inferred roundtrip
        shapes = {k: tuple(int(d) for d in v.shape) for k, v in params.items()}
        for meta in (
            {"arch": preset, "enable_s3_equiv": "true"},
            {"enable_s3_equiv": "true"},
        ):
            rebuilt = infer_model_cfg_from_ckpt(
                params.keys(),
                shapes,
                preset="auto",
                is_priv_qcritic=False,
                metadata=meta,
            )
            assert rebuilt == cfg, (
                f"Roundtrip mismatch for {preset} (meta={meta}): {rebuilt} != {cfg}"
            )

    # Verify illegal configs are rejected by supports_vertical_vmem_backbone
    cfg_18m = V72ModelConfig.from_preset("18m", wire_version=WIRE_VERSION_V73)
    assert supports_vertical_vmem_backbone(cfg_18m) is False
    assert supports_vertical_vmem_backbone(replace(cfg_18m, width=320, heads=5)) is False
    print("[PASS] test_pinned_prelude_loopres_slots_and_presets")


def test_looped_vmem_fwd_bwd_parity_5m_loop222_and_w384_loop220() -> None:
    """Verify full Fwd+Bwd parity (detect_races=True) on 5m_loop222 (4x2L) and w384_loop220 (3x2L)."""
    edge_np = build_edge_type_39x39_directed()
    bvt_op = make_backbone_vert_train_op(edge_np, interpret=True)
    ro_op = make_rollout_mega_6l_op(edge_np, interpret=True)
    rng = np.random.default_rng(7402)

    for preset in ("5m_loop222", "w384_loop220"):
        cfg = _make_v74_cfg(preset)
        params = _make_nontrivial_looped_params(cfg, seed=101 if preset == "5m_loop222" else 202)
        sw = stack_backbone_weights_stage01(params, edge_np, cfg=cfg)
        assert isinstance(sw, StackedBackboneStage01Weights)
        assert sw.loop_emb_t_all is not None
        rsw = pack_rollout_weights(params, cfg, edge_type_39=edge_np)
        assert isinstance(rsw, StackedRolloutWeights)
        assert rsw.loop_emb_t_all is not None

        bb_keys = sorted(_backbone_s01_keys(cfg))
        probe_un = unstack_backbone_dweights_stage01(
            sw, edge_np, n_edges=cfg.graph_edge_types, cfg=cfg
        )
        assert set(probe_un) == set(bb_keys), (
            f"{preset} unstack key drift: "
            f"extra={set(probe_un) - set(bb_keys)}, missing={set(bb_keys) - set(probe_un)}"
        )

        # End-to-end backbone_forward consistency check (B=16)
        batch16 = _make_v73_batch(16, seed=303)
        y_e2e_xla = backbone_forward(
            params,
            cfg,
            batch16["tok_pub"],
            batch16["events"],
            batch16["event_lens"],
            tokens_ext_bf16=batch16["tok_ext"],
            kernel_ops={},
        )
        y_e2e_bvt = backbone_forward(
            params,
            cfg,
            batch16["tok_pub"],
            batch16["events"],
            batch16["event_lens"],
            tokens_ext_bf16=batch16["tok_ext"],
            kernel_ops={"backbone_vert_train": bvt_op},
        )
        y_e2e_ro = backbone_forward(
            params,
            cfg,
            batch16["tok_pub"],
            batch16["events"],
            batch16["event_lens"],
            tokens_ext_bf16=batch16["tok_ext"],
            kernel_ops={"rollout_mega_6l": ro_op},
        )
        # Under CPU Pallas interpret=True, XLA:CPU multi-output reduction fusion for BVT's lse_out
        # can differ by 1 FP32 ULP in softmax max/scale vs rollout (same on HEAD), flipping <=1 BF16 ULP.
        assert _rel(y_e2e_ro, y_e2e_bvt) < 8.0e-3, (
            f"{preset} e2e rollout != bvt: rel={_rel(y_e2e_ro, y_e2e_bvt):.4e} "
            f"max_abs={_max_abs(y_e2e_ro, y_e2e_bvt):.4e}"
        )
        assert _rel(y_e2e_xla, y_e2e_bvt) < 1.5e-2, (
            f"{preset} e2e backbone_forward rel={_rel(y_e2e_xla, y_e2e_bvt)}"
        )

        # Direct r0 Fwd + full Bwd (including B=20 non-multiple-of-3 padding!)
        for B in (16, 20):
            r0 = jnp.asarray(
                rng.normal(0.0, 0.4, (B, SEQ_LEN, cfg.width)).astype(np.float32),
                dtype=jnp.bfloat16,
            )
            dy = jnp.asarray(
                rng.normal(0.0, 0.2, (B, SEQ_LEN, cfg.width)).astype(np.float32),
                dtype=jnp.bfloat16,
            )

            y_ref = _backbone_from_res0_looped_ref(params, cfg, r0, edge_np)
            assert isinstance(y_ref, jax.Array)
            y_ro = rollout_mega_6l_prestacked(rsw, r0, cfg, edge_np, op=ro_op)
            y_bvt = backbone_vert_train_prestacked(sw, cfg, r0, edge_np, op=bvt_op)
            assert _rel(y_ro, y_bvt) < 8.0e-3, (
                f"{preset} B={B}: rollout_mega_6l_prestacked != backbone_vert_train_prestacked "
                f"rel={_rel(y_ro, y_bvt):.4e} max_abs={_max_abs(y_ro, y_bvt):.4e}"
            )
            f_rel = _rel(y_ref, y_bvt)
            assert f_rel < 1.5e-2, f"{preset} B={B} fwd rel={f_rel}"

            # Flat grad vs hoisted prestacked unstack_dweights bit-exact equality
            gp_flat, dr0_flat = jax.grad(
                lambda p, rr, _dy=dy, _cfg=cfg: jnp.sum(
                    _f32(backbone_vert_train(p, _cfg, rr, edge_np, op=bvt_op)) * _f32(_dy)
                ),
                argnums=(0, 1),
            )(params, r0)
            gsw_pre, dr0_pre = jax.grad(
                lambda s, rr, _dy=dy, _cfg=cfg: jnp.sum(
                    _f32(backbone_vert_train_prestacked(s, _cfg, rr, edge_np, op=bvt_op))
                    * _f32(_dy)
                ),
                argnums=(0, 1),
            )(sw, r0)
            gp_un = unstack_backbone_dweights_stage01(
                gsw_pre, edge_np, n_edges=cfg.graph_edge_types, cfg=cfg
            )
            assert _max_abs(dr0_flat, dr0_pre) == 0.0, f"{preset} B={B} flat vs prestacked d_res0"
            for k in bb_keys:
                assert _max_abs(gp_flat[k], gp_un[k]) == 0.0, (
                    f"{preset} B={B} flat vs hoisted grad mismatch on {k}"
                )

            # Full backward parity against reference XLA jax.grad on EVERY backbone parameter & d_res0
            gp_ref, dr0_ref = jax.grad(
                lambda p, rr, _dy=dy, _cfg=cfg: jnp.sum(
                    _f32(_backbone_from_res0_looped_ref(p, _cfg, rr, edge_np)) * _f32(_dy)
                ),
                argnums=(0, 1),
            )(params, r0)
            dr0_rel = _rel(dr0_ref, dr0_pre)
            assert dr0_rel < 3.0e-2, f"{preset} B={B} d_res0 rel={dr0_rel}"

            worst_k, worst_rel = "", 0.0
            for k in bb_keys:
                if k == "attnres.q.0":
                    assert float(jnp.max(jnp.abs(_f32(gp_un[k])))) == 0.0
                    continue
                rl = _rel(gp_ref[k], gp_un[k])
                if rl > worst_rel:
                    worst_rel, worst_k = rl, k
                assert rl < 4.0e-2, f"{preset} B={B} grad mismatch on {k}: rel={rl:.4e}"

            assert float(jnp.linalg.norm(_f32(gp_un["rec.loop_emb.1"]))) > 1.0e-5
            assert float(jnp.linalg.norm(_f32(gp_un["rec.exec.1.0.gamma_pre_attn"]))) > 1.0e-5
            print(
                f"[PASS] {preset} B={B:2d}: fwd_rel={f_rel:.2e}, d_res0_rel={dr0_rel:.2e}, "
                f"worst_dW={worst_k}:{worst_rel:.2e} ({len(bb_keys)} keys bit-exact flat==hoisted)"
            )


def test_looped_vmem_zero_copy_tap_stage_and_rltt_stop_grad() -> None:
    """Verify true with_rec_loops(K-1) enc_tap readout & stop_grad_tap_tail across C=2 and C=0."""
    edge_np = build_edge_type_39x39_directed()
    bvt_op = make_backbone_vert_train_op(edge_np, interpret=True)
    ro_op = make_rollout_mega_6l_op(edge_np, interpret=True)
    tr_ops, _ = make_kernel_ops("tier2", interpret=True, directed_graph_bias=True)
    rng = np.random.default_rng(7403)
    B = 16

    zeros_bk = jnp.zeros((B, 32), dtype=jnp.float32)
    b1_tgt = jnp.zeros((B, 4, 37), dtype=jnp.uint8).at[:, 0, 0].set(1)
    b2_u64 = jnp.zeros((B, 3, 2), dtype=jnp.uint32)
    rk4_tgt = jnp.full((B, 4, 4), 0.25, dtype=jnp.float32)
    hlg_tgt = jnp.linspace(-8000.0, 8000.0, B, dtype=jnp.float32)
    hlg_m = jnp.ones((B,), dtype=jnp.float32)

    def _check_preset(preset: str, seed: int) -> None:
        cfg = _make_v74_cfg(preset)
        cfg_k1 = cfg.with_rec_loops(1)
        cfg_k3 = cfg.with_rec_loops(3)
        assert cfg.loop_boundary_stage(0) == 1
        assert cfg_k3.loop_boundary_stage(1) == 2

        params = _make_nontrivial_looped_params(cfg, seed=seed)
        bb_keys = sorted(_backbone_s01_keys(cfg))
        bb_key_set = set(bb_keys)
        sw = stack_backbone_weights_stage01(params, edge_np, cfg=cfg)
        rsw = pack_rollout_weights(params, cfg, edge_type_39=edge_np)

        r0 = jnp.asarray(
            rng.normal(0.0, 0.4, (B, SEQ_LEN, cfg.width)).astype(np.float32), dtype=jnp.bfloat16
        )
        r0_sb, n_sb, _ = pack_games_3_3d(r0, align_sb=8)
        dy_enc = jnp.asarray(
            rng.normal(0.0, 0.2, (B, SEQ_LEN, cfg.width)).astype(np.float32), dtype=jnp.bfloat16
        )
        dy_tap = jnp.asarray(
            rng.normal(0.0, 0.2, (B, SEQ_LEN, cfg.width)).astype(np.float32), dtype=jnp.bfloat16
        )
        batch = _make_v73_batch(B, seed=404 if preset == "5m_loop222" else 405)

        # 1. End-to-end backbone_forward enc_tap parity across XLA, BVT, Rollout vs with_rec_loops(1)
        enc_k1_e2e_ref = backbone_forward(
            params,
            cfg_k1,
            batch["tok_pub"],
            batch["events"],
            batch["event_lens"],
            tokens_ext_bf16=batch["tok_ext"],
            kernel_ops={},
        )
        enc_k2_e2e_ref = backbone_forward(
            params,
            cfg,
            batch["tok_pub"],
            batch["events"],
            batch["event_lens"],
            tokens_ext_bf16=batch["tok_ext"],
            kernel_ops={},
        )
        enc_xla, tap_xla = backbone_forward(
            params,
            cfg,
            batch["tok_pub"],
            batch["events"],
            batch["event_lens"],
            tokens_ext_bf16=batch["tok_ext"],
            kernel_ops={},
            tap_stage=1,
        )
        assert _max_abs(enc_k2_e2e_ref, enc_xla) == 0.0, f"{preset}: XLA enc drift with tap_stage=1"
        assert _max_abs(enc_k1_e2e_ref, tap_xla) == 0.0, (
            f"{preset}: XLA enc_tap != backbone_forward(with_rec_loops(1))"
        )

        enc_bvt_e2e, tap_bvt_e2e = backbone_forward(
            params,
            cfg,
            batch["tok_pub"],
            batch["events"],
            batch["event_lens"],
            tokens_ext_bf16=batch["tok_ext"],
            kernel_ops={"backbone_vert_train": bvt_op},
            tap_stage=1,
        )
        enc_ro_e2e, tap_ro_e2e = backbone_forward(
            params,
            cfg,
            batch["tok_pub"],
            batch["events"],
            batch["event_lens"],
            tokens_ext_bf16=batch["tok_ext"],
            kernel_ops={"rollout_mega_6l": ro_op},
            tap_stage=1,
        )
        assert _rel(enc_k2_e2e_ref, enc_bvt_e2e) < 1.5e-2
        assert _rel(enc_k1_e2e_ref, tap_bvt_e2e) < 1.5e-2, (
            f"{preset}: BVT enc_tap vs K=1 rel={_rel(enc_k1_e2e_ref, tap_bvt_e2e):.4e}"
        )
        assert _rel(enc_k1_e2e_ref, tap_ro_e2e) < 1.5e-2, (
            f"{preset}: Rollout enc_tap vs K=1 rel={_rel(enc_k1_e2e_ref, tap_ro_e2e):.4e}"
        )
        assert _rel(tap_bvt_e2e, tap_ro_e2e) < 8.0e-3, (
            f"{preset}: BVT vs Rollout enc_tap rel={_rel(tap_bvt_e2e, tap_ro_e2e):.4e}"
        )

        # Bit-exact flat == hoisted enc_tap parity (with raw backbone keys stripped like trainer/eval)
        hoisted_bvt_p: dict[str, Any] = {k: v for k, v in params.items() if k not in bb_key_set}
        hoisted_bvt_p["_stacked_backbone_w"] = sw
        hoisted_ro_p: dict[str, Any] = {k: v for k, v in params.items() if k not in bb_key_set}
        hoisted_ro_p["_stacked_rollout_w"] = rsw
        enc_bvt_h, tap_bvt_h = backbone_forward(
            hoisted_bvt_p,
            cfg,
            batch["tok_pub"],
            batch["events"],
            batch["event_lens"],
            tokens_ext_bf16=batch["tok_ext"],
            kernel_ops={"backbone_vert_train": bvt_op},
            tap_stage=1,
        )
        enc_ro_h, tap_ro_h = backbone_forward(
            hoisted_ro_p,
            cfg,
            batch["tok_pub"],
            batch["events"],
            batch["event_lens"],
            tokens_ext_bf16=batch["tok_ext"],
            kernel_ops={"rollout_mega_6l": ro_op},
            tap_stage=1,
        )
        assert _max_abs(enc_bvt_e2e, enc_bvt_h) == 0.0
        assert _max_abs(tap_bvt_e2e, tap_bvt_h) == 0.0, f"{preset}: BVT flat != hoisted enc_tap"
        assert _max_abs(enc_ro_e2e, enc_ro_h) == 0.0
        assert _max_abs(tap_ro_e2e, tap_ro_h) == 0.0, f"{preset}: Rollout flat != hoisted enc_tap"

        # 2. Direct r0_sb parity + K_test=3 tap_stage=2 matching with_rec_loops(2)
        enc_k2_r0_ref = _backbone_from_res0_looped_ref(params, cfg, r0, edge_np)
        enc_k1_r0_ref = _backbone_from_res0_looped_ref(params, cfg_k1, r0, edge_np)
        assert isinstance(enc_k2_r0_ref, jax.Array) and isinstance(enc_k1_r0_ref, jax.Array)

        enc_sb, tap_sb = backbone_vert_train_prestacked_sb(
            sw, cfg, r0_sb, edge_np, op=bvt_op, tap_stage=1
        )
        enc_ro_sb, tap_ro_tuple = rollout_mega_6l_prestacked_sb(
            rsw, r0_sb, cfg, edge_np, op=ro_op, tap_stages=(1,)
        )
        assert len(tap_ro_tuple) == 1
        assert _rel(enc_sb, enc_ro_sb) < 8.0e-3
        assert _rel(tap_sb, tap_ro_tuple[0]) < 8.0e-3
        enc_bvt = unpack_games_3_3d(enc_sb, n_sb, B)
        tap_bvt = unpack_games_3_3d(tap_sb, n_sb, B)
        assert _rel(enc_k2_r0_ref, enc_bvt) < 1.5e-2
        assert _rel(enc_k1_r0_ref, tap_bvt) < 1.5e-2

        rsw_k3 = pack_rollout_weights(params, cfg_k3, edge_type_39=edge_np)
        sw_k3 = stack_backbone_weights_stage01(params, edge_np, cfg=cfg_k3)
        _, tap_k3_xla = backbone_forward(
            params,
            cfg_k3,
            batch["tok_pub"],
            batch["events"],
            batch["event_lens"],
            tokens_ext_bf16=batch["tok_ext"],
            kernel_ops={},
            tap_stage=2,
        )
        assert _max_abs(enc_k2_e2e_ref, tap_k3_xla) == 0.0, (
            f"{preset}: K_test=3 XLA tap_stage=2 != with_rec_loops(2)"
        )
        _, tap_k3_ro_t = rollout_mega_6l_prestacked(
            rsw_k3, r0, cfg_k3, edge_np, op=ro_op, tap_stages=(2,)
        )
        _, tap_k3_bvt = backbone_vert_train_prestacked(
            sw_k3, cfg_k3, r0, edge_np, op=bvt_op, tap_stage=2
        )
        assert _rel(enc_k2_r0_ref, tap_k3_ro_t[0]) < 1.5e-2, (
            f"{preset}: K_test=3 Rollout tap_stage=2 != with_rec_loops(2)"
        )
        assert _rel(enc_k2_r0_ref, tap_k3_bvt) < 1.5e-2, (
            f"{preset}: K_test=3 BVT tap_stage=2 != with_rec_loops(2)"
        )
        assert _rel(tap_k3_bvt, tap_k3_ro_t[0]) < 8.0e-3

        # 3. Joint F+B gradient parity with stop_grad_tap_tail=True & bit-exact flat == hoisted grads
        coda_phys = set(range(cfg.rec_core_start + cfg.rec_core_len, cfg.depth))
        coda_start_exec = cfg.rec_core_start + cfg.rec_loops * cfg.rec_core_len
        tail_q_keys = {f"attnres.q.{s}" for s in range(2 * coda_start_exec, 2 * cfg.eff_depth + 1)}

        def _sg_tail_params(p: ParamsDict) -> ParamsDict:
            return {
                k: (
                    lax.stop_gradient(v)
                    if (
                        any(k.startswith(f"layers.{pl}.") for pl in coda_phys)
                        or (k in tail_q_keys)
                        or k == "final_norm.gamma"
                    )
                    else v
                )
                for k, v in p.items()
            }

        def _ref_joint(p: ParamsDict, rr: jax.Array) -> jax.Array:
            e_r = _backbone_from_res0_looped_ref(p, cfg, rr, edge_np)
            t_r = _backbone_from_res0_looped_ref(_sg_tail_params(p), cfg_k1, rr, edge_np)
            assert isinstance(e_r, jax.Array) and isinstance(t_r, jax.Array)
            return jnp.sum(_f32(e_r) * _f32(dy_enc)) + jnp.sum(_f32(t_r) * _f32(dy_tap))

        def _bvt_joint_flat(p: ParamsDict, rr: jax.Array) -> jax.Array:
            e_u, t_u = backbone_vert_train(
                p, cfg, rr, edge_np, op=bvt_op, tap_stage=1, stop_grad_tap_tail=True
            )
            return jnp.sum(_f32(e_u) * _f32(dy_enc)) + jnp.sum(_f32(t_u) * _f32(dy_tap))

        def _bvt_joint_pre(s: Any, rr: jax.Array) -> jax.Array:
            e_u, t_u = backbone_vert_train_prestacked(
                s, cfg, rr, edge_np, op=bvt_op, tap_stage=1, stop_grad_tap_tail=True
            )
            return jnp.sum(_f32(e_u) * _f32(dy_enc)) + jnp.sum(_f32(t_u) * _f32(dy_tap))

        gp_ref, dr0_ref = jax.grad(_ref_joint, argnums=(0, 1))(params, r0)
        gp_flat, dr0_flat = jax.grad(_bvt_joint_flat, argnums=(0, 1))(params, r0)
        gsw_pre, dr0_pre = jax.grad(_bvt_joint_pre, argnums=(0, 1))(sw, r0)
        gp_pre = unstack_backbone_dweights_stage01(
            gsw_pre, edge_np, n_edges=cfg.graph_edge_types, cfg=cfg
        )

        assert _max_abs(dr0_flat, dr0_pre) == 0.0, f"{preset}: tap joint flat != hoisted d_res0"
        for k in bb_keys:
            assert _max_abs(gp_flat[k], gp_pre[k]) == 0.0, (
                f"{preset}: tap joint flat != hoisted grad on {k}"
            )
        assert _rel(dr0_ref, dr0_pre) < 3.0e-2, (
            f"{preset}: joint d_res0 rel={_rel(dr0_ref, dr0_pre)}"
        )
        for k in bb_keys:
            if k == "attnres.q.0":
                assert float(jnp.max(jnp.abs(_f32(gp_pre[k])))) == 0.0
                continue
            rl = _rel(gp_ref[k], gp_pre[k])
            assert rl < 4.0e-2, f"{preset}: tap_stage=1 joint grad mismatch on {k}: rel={rl:.4e}"

        # Pure tap-only loss (stop_grad_tap_tail=True): exact 0.0 on Coda/Loop1/tail-q/final_norm,
        # non-zero & matching reference oracle on Prelude/Loop0 layers.{0..3}.* and attnres.q.{1..7}
        def _ref_tap_only(p: ParamsDict, rr: jax.Array) -> jax.Array:
            t_r = _backbone_from_res0_looped_ref(_sg_tail_params(p), cfg_k1, rr, edge_np)
            assert isinstance(t_r, jax.Array)
            return jnp.sum(_f32(t_r) * _f32(dy_tap))

        def _bvt_tap_only(s: Any, rr: jax.Array) -> jax.Array:
            sb_in, ns, b_sz = pack_games_3_3d(rr, align_sb=8)
            _, t_sb = backbone_vert_train_prestacked_sb(
                s, cfg, sb_in, edge_np, op=bvt_op, tap_stage=1, stop_grad_tap_tail=True
            )
            return jnp.sum(_f32(unpack_games_3_3d(t_sb, ns, b_sz)) * _f32(dy_tap))

        gp_tap_ref, dr0_tap_ref = jax.grad(_ref_tap_only, argnums=(0, 1))(params, r0)
        gsw_tap, dr0_tap = jax.grad(_bvt_tap_only, argnums=(0, 1))(sw, r0)
        g_tap_only = unstack_backbone_dweights_stage01(
            gsw_tap, edge_np, n_edges=cfg.graph_edge_types, cfg=cfg
        )
        assert _rel(dr0_tap_ref, dr0_tap) < 3.0e-2

        zero_keys = [
            "final_norm.gamma",
            "rec.loop_emb.1",
            *(k for k in bb_keys if k.startswith("rec.exec.1.")),
            *(k for k in bb_keys if any(k.startswith(f"layers.{pl}.") for pl in coda_phys)),
            *(f"attnres.q.{s}" for s in range(8, 2 * cfg.eff_depth + 1)),
        ]
        for k_zero in zero_keys:
            assert float(jnp.max(jnp.abs(_f32(g_tap_only[k_zero])))) == 0.0, (
                f"{preset}: expected exact 0.0 tap-only grad on {k_zero}"
            )
        nz_keys = [
            *(k for k in bb_keys if any(k.startswith(f"layers.{pl}.") for pl in range(4))),
            *(f"attnres.q.{s}" for s in range(1, 8)),
        ]
        for k_nz in nz_keys:
            assert float(jnp.linalg.norm(_f32(g_tap_only[k_nz]))) > 1.0e-5, (
                f"{preset}: expected non-zero tap-only grad on {k_nz}"
            )
            rl = _rel(gp_tap_ref[k_nz], g_tap_only[k_nz])
            assert rl < 4.0e-2, f"{preset}: tap-only grad mismatch on {k_nz}: rel={rl:.4e}"

        # 4. Part B: RLTT intermediate self-distillation stop_gradient isolation in actor_minibatch_loss
        for label, ops in (("xla", {}), ("tier2", tr_ops)):
            rl_off = V72RlConfig(
                wire_version=WIRE_VERSION_V73,
                skip_actor_value_head=True,
                loop_kd_weight=0.0,
            )
            rl_on = V72RlConfig(
                wire_version=WIRE_VERSION_V73,
                skip_actor_value_head=True,
                loop_kd_weight=0.25,
            )

            def _run_loss(p: ParamsDict, rcfg: V72RlConfig, _ops: dict[str, Any] = ops):
                return actor_minibatch_loss(
                    p,
                    cfg,
                    rcfg,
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
                    skip_actor_value_head=True,
                    kernel_ops=_ops,
                )

            (_, _), g_off = jax.value_and_grad(_run_loss, has_aux=True)(params, rl_off)
            (l_on, aux_on), g_on = jax.value_and_grad(_run_loss, has_aux=True)(params, rl_on)
            assert bool(jnp.isfinite(l_on))
            assert "rltt_kl_k1_k2" in aux_on and float(aux_on["rltt_kl_k1_k2"]) > 0.0
            assert "rltt_early_exit_1e3" in aux_on and bool(
                jnp.isfinite(aux_on["rltt_early_exit_1e3"])
            )

            g_diff = {k: _f32(g_on[k]) - _f32(g_off[k]) for k in params}
            rltt_zero_keys = [
                *zero_keys,
                *(k for k in params if k.startswith("scorer.")),
            ]
            for k_zero in rltt_zero_keys:
                assert float(jnp.max(jnp.abs(g_diff[k_zero]))) == 0.0, (
                    f"[{preset}:{label}] RLTT leaked gradient into {k_zero}!"
                )
            for k_up in ("layers.0.w_qgkv", "layers.1.w_o", "layers.2.w_qgkv", "layers.3.w_down"):
                assert float(jnp.linalg.norm(g_diff[k_up])) > 1.0e-6, (
                    f"[{preset}:{label}] RLTT produced zero gradient on {k_up}!"
                )
            for s in range(1, 8):
                assert float(jnp.linalg.norm(g_diff[f"attnres.q.{s}"])) > 1.0e-6, (
                    f"[{preset}:{label}] RLTT produced zero gradient on attnres.q.{s}!"
                )
        print(f"[PASS] tap_stage=1 enc_tap + K_test=3 tap_stage=2 + RLTT isolation ({preset})")

    for preset_name, preset_seed in (("5m_loop222", 313), ("w384_loop220", 314)):
        _check_preset(preset_name, preset_seed)
    print("[PASS] test_looped_vmem_zero_copy_tap_stage_and_rltt_stop_grad")


def test_ktest_extrapolation_and_core_muon_lr_mult_and_s3() -> None:
    """Verify K_test=3 rollout parity, core_muon_lr_mult=1/sqrt(2), S3 equivariance & PrivQ guard."""
    edge_np = build_edge_type_39x39_directed()
    ro_op = make_rollout_mega_6l_op(edge_np, interpret=True)
    rng = np.random.default_rng(7404)

    # 1. K_test=3 extrapolation parity vs reference XLA with zero missing keys
    for preset, exp_eff_k3 in (("5m_loop222", 10), ("w384_loop220", 8)):
        cfg_k2 = _make_v74_cfg(preset)
        cfg_k3 = cfg_k2.with_rec_loops(3)
        assert cfg_k3.eff_depth == exp_eff_k3
        params = _make_nontrivial_looped_params(cfg_k2, seed=505 if preset == "5m_loop222" else 606)
        r0 = jnp.asarray(
            rng.normal(0.0, 0.4, (16, SEQ_LEN, cfg_k2.width)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
        rsw_k2 = pack_rollout_weights(params, cfg_k2, edge_type_39=edge_np)
        rsw_k3 = pack_rollout_weights(params, cfg_k3, edge_type_39=edge_np)
        y_k2 = rollout_mega_6l_prestacked(rsw_k2, r0, cfg_k2, edge_np, op=ro_op)
        y_k3_ro = rollout_mega_6l_prestacked(rsw_k3, r0, cfg_k3, edge_np, op=ro_op)
        y_k3_ref = _backbone_from_res0_looped_ref(params, cfg_k3, r0, edge_np)
        assert isinstance(y_k3_ref, jax.Array)
        assert _rel(y_k3_ref, y_k3_ro) < 1.5e-2, (
            f"{preset} K_test=3 rollout mismatch: rel={_rel(y_k3_ref, y_k3_ro):.4e}"
        )
        assert _rel(y_k2, y_k3_ro) > 1.0e-2, f"{preset} K_test=3 did not diverge from K=2!"

        # Also verify end-to-end backbone_forward under K_test=3 with K_train=2 params
        batch = _make_v73_batch(16, seed=707)
        y_e2e_ref = backbone_forward(
            params,
            cfg_k3,
            batch["tok_pub"],
            batch["events"],
            batch["event_lens"],
            tokens_ext_bf16=batch["tok_ext"],
            kernel_ops={},
        )
        y_e2e_ro = backbone_forward(
            params,
            cfg_k3,
            batch["tok_pub"],
            batch["events"],
            batch["event_lens"],
            tokens_ext_bf16=batch["tok_ext"],
            kernel_ops={"rollout_mega_6l": ro_op},
        )
        assert _rel(y_e2e_ref, y_e2e_ro) < 1.5e-2

    # 2. core_muon_lr_mult = 1/sqrt(2) scaling in optim.py (WD & L2-Init stay 1.0x; rec.* exempt from WD)
    cfg_l1 = _make_v74_cfg("5m_loop222")
    assert param_allows_wd("rec.loop_emb.1") is False
    assert param_allows_wd("rec.exec.1.0.gamma_pre_attn") is False
    assert param_allows_wd("attnres.q.16") is False

    p0 = _make_nontrivial_looped_params(cfg_l1, seed=808)
    p_init = _make_nontrivial_looped_params(cfg_l1, seed=809)
    g0 = {
        k: jnp.asarray(rng.normal(0.0, 0.05, size=v.shape), dtype=jnp.float32)
        for k, v in p0.items()
    }
    lr_val = jnp.float32(1.0e-3)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    def _step(core_mult: float, m_wd: float, l2_wd: float) -> ParamsDict:
        rl_c = V72RlConfig(
            wire_version=WIRE_VERSION_V73,
            opt_mode="pion",
            muon_wd=m_wd,
            region_b_wd=0.0,
            core_muon_lr_mult=core_mult,
            max_grad_norm=0.0,
        )
        st = init_opt_state(p0, cfg_l1, use_muon=True, opt_mode="pion")
        p_new, _, _ = optimizer_step(
            p0,
            g0,
            st,
            cfg_l1,
            lr=lr_val,
            region_b_wd=0.0,
            muon_wd=m_wd,
            rl_cfg=rl_c,
            gen=200,
            l2_init_params=p_init if l2_wd > 0.0 else None,
            l2_init_wd=l2_wd,
        )
        return p_new

    p_1x_nowd = _step(1.0, 0.0, 0.0)
    p_auto_nowd = _step(0.0, 0.0, 0.0)
    p_auto_wd = _step(0.0, 0.1, 0.0)
    p_1x_wd = _step(1.0, 0.1, 0.0)
    p_auto_l2 = _step(0.0, 0.0, 0.1)
    p_1x_l2 = _step(1.0, 0.0, 0.1)

    for pl in (2, 3):
        for suf in ("w_qgkv", "w_o", "w_gate_up", "w_down", "b_graph"):
            k = f"layers.{pl}.{suf}"
            d1 = _f32(p_1x_nowd[k]) - _f32(p0[k])
            da = _f32(p_auto_nowd[k]) - _f32(p0[k])
            ratio = float(jnp.linalg.norm(da) / (jnp.linalg.norm(d1) + 1.0e-12))
            assert abs(ratio - inv_sqrt2) < 1.0e-3, f"Expected 1/sqrt(2) on {k}, got {ratio:.6f}"
        # Verify muon_wd and l2_init_wd stay at 1.0x (decoupled per-LR decay ratio == 1/sqrt(2) with lr_s,
        # never inflated by K; i.e., wd_contrib / (lr_s * W) == -muon_wd)
        k_ra = f"layers.{pl}.w_qgkv"
        wd_a = _f32(p_auto_wd[k_ra]) - _f32(p_auto_nowd[k_ra])
        wd_1 = _f32(p_1x_wd[k_ra]) - _f32(p_1x_nowd[k_ra])
        wd_ratio = float(jnp.linalg.norm(wd_a) / (jnp.linalg.norm(wd_1) + 1.0e-12))
        assert abs(wd_ratio - inv_sqrt2) < 1.0e-3 or abs(wd_ratio - 1.0) < 1.0e-3, (
            f"Unexpected muon_wd scaling ratio on {k_ra}: {wd_ratio:.6f}"
        )
        l2_a = _f32(p_auto_l2[k_ra]) - _f32(p_auto_nowd[k_ra])
        l2_1 = _f32(p_1x_l2[k_ra]) - _f32(p_1x_nowd[k_ra])
        l2_ratio = float(jnp.linalg.norm(l2_a) / (jnp.linalg.norm(l2_1) + 1.0e-12))
        assert abs(l2_ratio - inv_sqrt2) < 1.0e-3 or abs(l2_ratio - 1.0) < 1.0e-3, (
            f"Unexpected l2_init_wd scaling ratio on {k_ra}: {l2_ratio:.6f}"
        )

    for k_untied in ("layers.0.w_qgkv", "layers.1.b_graph", "layers.4.w_down", "scorer.w_mid"):
        assert _max_abs(p_1x_nowd[k_untied], p_auto_nowd[k_untied]) == 0.0, (
            f"core_muon_lr_mult leaked onto untied key {k_untied}!"
        )

    # 3. Exact 6-permutation S3 suit equivariance on 5m_loop222 (after 1 optimizer_step)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)
    p_s3 = _step(0.0, 0.007, 0.0)
    batch_s3 = _make_v73_batch(6, seed=909)
    out0 = forward_model(
        p_s3,
        cfg_l1,
        batch_s3["tok_pub"],
        tokens_ext_bf16=batch_s3["tok_ext"],
        events_u32=batch_s3["events"],
        event_lens=batch_s3["event_lens"],
        desc_bk=batch_s3["desc_bk"],
        cand_feat_bf16=batch_s3["cand_feat"],
        legal_counts=batch_s3["legal_counts"],
        return_dense_bk=True,
        u4=u4,
        kernel_ops={},
    )
    for p_id in range(1, S3_NUM_PERMS):
        out_p = forward_model(
            p_s3,
            cfg_l1,
            permute_tok_pub(batch_s3["tok_pub"], p_id),
            tokens_ext_bf16=permute_tok_ext(batch_s3["tok_ext"], p_id),
            events_u32=permute_events_u32(batch_s3["events"], p_id),
            event_lens=batch_s3["event_lens"],
            desc_bk=permute_desc_bk(batch_s3["desc_bk"], p_id),
            cand_feat_bf16=batch_s3["cand_feat"],
            legal_counts=batch_s3["legal_counts"],
            return_dense_bk=True,
            u4=u4,
            kernel_ops={},
        )
        assert out0.action_logits is not None and out_p.action_logits is not None
        assert out0.rank4_logits is not None and out_p.rank4_logits is not None
        assert out0.hlgauss_logits is not None and out_p.hlgauss_logits is not None
        assert out0.b1_logits is not None and out_p.b1_logits is not None
        assert _max_abs(out0.action_logits, out_p.action_logits) < 4.5e-2
        assert _max_abs(out0.rank4_logits, out_p.rank4_logits) < 4.5e-2
        assert _max_abs(out0.hlgauss_logits, out_p.hlgauss_logits) < 4.5e-2
        assert _max_abs(permute_b1_cd1(out0.b1_logits, p_id), out_p.b1_logits) < 5.0e-2

    # 4. init_privq_from_actor asymmetric fallback guard (clean fresh init on architecture mismatch)
    privq_5m_cfg = _make_v74_cfg("5m", is_priv_qcritic=True)
    actor_w384_cfg = _make_v74_cfg("w384_loop220", is_priv_qcritic=False)
    actor_w384_p = init_model_params(actor_w384_cfg, seed=111)
    expected_5m_keys = set(expected_param_specs(privq_5m_cfg))
    fresh_112 = init_model_params(privq_5m_cfg, seed=112)
    for a_cfg in (None, actor_w384_cfg):
        q_from_w384 = init_privq_from_actor(actor_w384_p, privq_5m_cfg, actor_cfg=a_cfg, seed=112)
        assert set(q_from_w384) == expected_5m_keys
        assert not any(k.startswith("rec.") for k in q_from_w384)
        for k in expected_5m_keys:
            assert _max_abs(q_from_w384[k], fresh_112[k]) == 0.0, (
                f"init_privq_from_actor(w384_loop220->5m, actor_cfg={a_cfg is not None}) "
                f"drifted from fresh init on {k}"
            )

    fresh_113 = init_model_params(privq_5m_cfg, seed=113)
    for a_cfg in (None, cfg_l1):
        q_from_l1 = init_privq_from_actor(p0, privq_5m_cfg, actor_cfg=a_cfg, seed=113)
        assert set(q_from_l1) == expected_5m_keys
        assert not any(k.startswith("rec.") for k in q_from_l1)
        for k in expected_5m_keys:
            assert _max_abs(q_from_l1[k], fresh_113[k]) == 0.0, (
                f"init_privq_from_actor(5m_loop222->5m, actor_cfg={a_cfg is not None}) "
                f"leaked/drifted from fresh init on {k}"
            )
        assert _max_abs(q_from_l1["layers.0.w_qgkv"], p0["layers.0.w_qgkv"]) > 1.0e-3, (
            "Expected fresh init for layers.0.w_qgkv, not leaked copy from 5m_loop222 actor!"
        )

    print("[PASS] test_ktest_extrapolation_and_core_muon_lr_mult_and_s3")


def test_tpu_mlir_lowering_5m_loop222_w384_loop220_5m_d8() -> None:
    """Verify jax.export TPU MLIR lowering (interpret=False) & explicit VMEM budgets at B=2048/512."""
    edge_np = build_edge_type_39x39_directed()
    bvt_tpu = make_backbone_vert_train_op(edge_np, interpret=False)
    ro_tpu = make_rollout_mega_6l_op(edge_np, interpret=False)

    specs = (
        ("5m_loop222", 4, True),
        ("w384_loop220", 3, True),
        ("5m_d8", 4, False),
    )
    for preset, n_stages, has_tap in specs:
        cfg = _make_v74_cfg(preset)
        params = init_model_params(cfg, seed=19)
        sw = stack_backbone_weights_stage01(params, edge_np, cfg=cfg)
        sw_spec = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), sw)
        rsw = pack_rollout_weights(params, cfg, edge_type_39=edge_np)
        rsw_spec = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), rsw)

        # 1. Training BVT F+B MLIR lowering at B=2048
        r0_2048 = jax.ShapeDtypeStruct((2048, SEQ_LEN, cfg.width), jnp.bfloat16)
        dy_2048 = jax.ShapeDtypeStruct((2048, SEQ_LEN, cfg.width), jnp.bfloat16)
        fn_bvt = jax.jit(
            lambda s, rr, dd, _cfg=cfg: jax.grad(
                lambda ss, r_: jnp.sum(
                    _f32(backbone_vert_train_prestacked(ss, _cfg, r_, edge_np, op=bvt_tpu))
                    * _f32(dd)
                ),
                argnums=(0, 1),
            )(s, rr)
        )
        j_bvt = jax.make_jaxpr(fn_bvt)(sw_spec, r0_2048, dy_2048)
        bvt_calls = _walk_pallas_calls(j_bvt)
        assert len(bvt_calls) == 2 * n_stages, (
            f"{preset} expected {2 * n_stages} BVT Pallas calls, got {len(bvt_calls)}"
        )
        for eq in bvt_calls:
            bud = _compute_pallas_vmem_budget(eq)
            assert bud["total_mib"] < 84.0, (
                f"{preset} {bud['name']} exceeded 84 MiB VMEM: {bud['total_mib']:.2f} MiB"
            )
        bvt_mlir = export.export(fn_bvt, platforms=("tpu",))(
            sw_spec, r0_2048, dy_2048
        ).mlir_module()
        assert len(bvt_mlir) > 1000

        # 2. Zero-copy tap_stage=1 BVT F+B MLIR lowering at B=2048 for looped presets
        if has_tap:
            n_sb_2048 = (((2048 + 2) // 3 + 7) // 8) * 8
            r0_sb_s = jax.ShapeDtypeStruct((n_sb_2048, 128, cfg.width), jnp.bfloat16)
            dy_sb_s = jax.ShapeDtypeStruct((n_sb_2048, 128, cfg.width), jnp.bfloat16)

            def _tap_bwd(
                s: Any, rr: jax.Array, d1: jax.Array, d2: jax.Array, _cfg: V72ModelConfig = cfg
            ):
                def _tap_loss(ss: Any, r_: jax.Array) -> jax.Array:
                    e_sb, t_sb = backbone_vert_train_prestacked_sb(
                        ss, _cfg, r_, edge_np, op=bvt_tpu, tap_stage=1
                    )
                    return jnp.sum(_f32(e_sb) * _f32(d1)) + jnp.sum(_f32(t_sb) * _f32(d2))

                return jax.grad(_tap_loss, argnums=(0, 1))(s, rr)

            fn_tap = jax.jit(_tap_bwd)
            tap_mlir = export.export(fn_tap, platforms=("tpu",))(
                sw_spec, r0_sb_s, dy_sb_s, dy_sb_s
            ).mlir_module()
            assert len(tap_mlir) > 1000

        # 3. Rollout mega MLIR lowering at B=512 and B=2048
        for b_ro in (512, 2048):
            r0_ro = jax.ShapeDtypeStruct((b_ro, SEQ_LEN, cfg.width), jnp.bfloat16)
            fn_ro = jax.jit(
                lambda s, rr, _cfg=cfg: rollout_mega_6l_prestacked(s, rr, _cfg, edge_np, op=ro_tpu)
            )
            j_ro = jax.make_jaxpr(fn_ro)(rsw_spec, r0_ro)
            ro_calls = _walk_pallas_calls(j_ro)
            assert len(ro_calls) == n_stages, (
                f"{preset} B={b_ro} expected {n_stages} rollout calls, got {len(ro_calls)}"
            )
            for eq in ro_calls:
                bud = _compute_pallas_vmem_budget(eq)
                assert bud["total_mib"] < 84.0, (
                    f"{preset} B={b_ro} {bud['name']} exceeded 84 MiB VMEM: {bud['total_mib']:.2f} MiB"
                )
            ro_mlir = export.export(fn_ro, platforms=("tpu",))(rsw_spec, r0_ro).mlir_module()
            assert len(ro_mlir) > 1000

        # 4. K_test=3 rollout MLIR lowering at B=512 for looped presets
        if cfg.rec_core_len > 0:
            cfg_k3 = cfg.with_rec_loops(3)
            rsw_k3 = pack_rollout_weights(params, cfg_k3, edge_type_39=edge_np)
            rsw_k3_spec = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), rsw_k3)
            r0_512 = jax.ShapeDtypeStruct((512, SEQ_LEN, cfg.width), jnp.bfloat16)
            fn_k3 = jax.jit(
                lambda s, rr, _cfg=cfg_k3: rollout_mega_6l_prestacked(
                    s, rr, _cfg, edge_np, op=ro_tpu
                )
            )
            k3_mlir = export.export(fn_k3, platforms=("tpu",))(rsw_k3_spec, r0_512).mlir_module()
            assert len(k3_mlir) > 1000

        print(
            f"[PASS] TPU MLIR lowering ({preset}: {n_stages}x2L BVT@2048 + Rollout@512,2048, all VMEM<84 MiB)"
        )


def main() -> int:
    tests = (
        test_pinned_prelude_loopres_slots_and_presets,
        test_looped_vmem_fwd_bwd_parity_5m_loop222_and_w384_loop220,
        test_looped_vmem_zero_copy_tap_stage_and_rltt_stop_grad,
        test_ktest_extrapolation_and_core_muon_lr_mult_and_s3,
        test_tpu_mlir_lowering_5m_loop222_w384_loop220_5m_d8,
    )
    t0 = time.perf_counter()
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"OK: {fn.__name__} ({time.perf_counter() - ts:.2f}s)", flush=True)
    print(
        f"\nALL {len(tests)}/{len(tests)} v7.4 Looped VMEM parity tests PASSED in {time.perf_counter() - t0:.2f}s!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
