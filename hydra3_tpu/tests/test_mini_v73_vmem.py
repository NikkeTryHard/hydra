"""Standalone CPU verification suite for Hydra 7.3-Mini vertical VMEM backbone gates.

Verifies all Hydra 7.3-Mini presets (`5m`, `5m_clean`, `6m`, `4m`, `4m_nogru`) alongside
canonical presets (`21m`, `14m`, `fast12m`) across:
1. Exact parameter counts, `infer_preset_from_ckpt` round-trip, `supports_vertical_vmem_backbone`,
   dynamic `_backbone_s01_keys(cfg)`, and `EvalInferParams`/`RolloutInferParams`/`BootValInferParams`
   packing with `enable_attn_res=False` and `enable_event_gru=False`.
2. Forward parity (`XLA` vs `tier2` Pallas `interpret=True`, both direct `rollout_mega_6l` and
   full `can_tiled_sb` `forward_model`) across `action_logits`, `q_rank4_logits`, `b1_logits`,
   `b2_wait_logits`, `b2_danger_logits`, `rank4_logits`, and `hlgauss_logits` for all 5 mini
   presets (`wire_version=7`, Actor & PrivQ), plus backward gradient parity (`XLA` vs
   `backbone_vert_train` Pallas `interpret=True`) across `5m`, `5m_clean`, `4m`, `4m_nogru`
   (including hoisted stack/unstack and `privq_fork_pair_loss` `can_tiled_sb`).
3. Asymmetric 2-generation `Hydra3TpuTrainer` smoke (`5m_clean` Actor + `4m` PrivQ, `wire_version=7`,
   `batch_per_cohort=8`, `horizon=8`) verifying zero NaNs, finite loss, and non-zero parameter
   updates on both asymmetric networks, plus `tier2` gate activation checks.
"""

from __future__ import annotations

import os
import sys
import time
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

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from hydra3_tpu.config import (  # noqa: E402
    CAND_FEAT_COLS_V73,
    MAX_EVENTS_V72,
    MAX_EVENTS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    READOUT_MODE_PER_TILE,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    V72ModelConfig,
    V72RlConfig,
    infer_preset_from_ckpt,
    payoff_vector,
    supports_vertical_vmem_backbone,
)
from hydra3_tpu.eval_tpu import eval_infer_params_to_dict, pack_eval_infer_params  # noqa: E402
from hydra3_tpu.kernels.dispatch import make_kernel_ops  # noqa: E402
from hydra3_tpu.model import ParamsDict, forward_model  # noqa: E402
from hydra3_tpu.rl_loss import privq_fork_pair_loss  # noqa: E402
from hydra3_tpu.safetensors_io import (  # noqa: E402
    count_params,
    expected_param_specs,
    init_model_params,
)
from hydra3_tpu.trainer import (  # noqa: E402
    _BACKBONE_S01_KEYS,
    Hydra3TpuTrainer,
    _backbone_s01_keys,
    boot_val_infer_params_to_dict,
    make_initial_train_state,
    pack_boot_val_infer_params,
    pack_rollout_infer_params,
    rollout_infer_params_to_dict,
)
from jax import export  # noqa: E402
from jax._src import mesh as jax_mesh  # noqa: E402

_MINI_PRESETS: tuple[str, ...] = ("5m", "5m_clean", "6m", "4m", "4m_nogru")
_ALL_VMEM_PRESETS: tuple[str, ...] = ("21m", "14m", "fast12m", *_MINI_PRESETS)

# Exact analytical wire_version=7 Actor parameter counts for every supported vertical-VMEM preset
_EXPECTED_ACTOR_V7_PARAMS: dict[str, int] = {
    "21m": 21_182_914,
    "14m": 13_850_114,
    "fast12m": 13_845_122,
    "5m": 5_534_274,
    "5m_clean": 5_530_946,
    "6m": 6_710_594,
    "4m": 4_086_978,
    "4m_nogru": 3_912_386,
}


def _pack_ev(
    kind: int,
    tile: int,
    actor: int,
    flags: int = 0,
    meld_lo: int = 0,
) -> int:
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


def _make_nontrivial_params(cfg: V72ModelConfig, seed: int) -> ParamsDict:
    """Initialize v7.3 params with non-zero graph biases, AttnRes queries, and output heads."""
    raw = dict(init_model_params(cfg, seed=seed, zero_init_v73=False))
    rng = np.random.default_rng(seed + 10_000)
    for k, v in list(raw.items()):
        shape = tuple(int(d) for d in v.shape)
        if k.endswith(".b_graph"):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.25, size=shape), dtype=jnp.float32)
        elif k.startswith("attnres.q."):
            # Real trained attnres.q.* stays <= 0.006 std across 3,840 gens (unscaled dot has
            # std * sqrt(W) logit spread); 0.03 tests 5x real non-zero weights without chaotic
            # BF16 softmax flips between XLA's BF16-rounded _block_attnres and Pallas's FP32 xin_t.
            raw[k] = jnp.asarray(rng.normal(0.0, 0.03, size=shape), dtype=jnp.float32)
        elif k in ("scorer.w_q_rank4", "scorer.w_out"):
            raw[k] = jnp.asarray(rng.normal(0.0, 0.15, size=shape), dtype=jnp.float32)
        elif k.endswith(".gamma") or ".gamma_" in k:
            raw[k] = jnp.asarray(1.0 + rng.normal(0.0, 0.08, size=shape), dtype=jnp.float32)
    return raw


def _make_synthetic_v7_batch(B: int, seed: int) -> dict[str, jax.Array]:
    """Create realistic wire_version=7 inputs (96 events, tok_ext, cand_feat, mixed action kinds)."""
    rng = np.random.default_rng(seed)
    tok_pub = _f32_to_bf16_u16(rng.normal(0.0, 0.4, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH)))
    tok_priv_ex = _f32_to_bf16_u16(rng.normal(0.0, 0.4, size=(B, SEQ_LEN, PRIV_EXTRA_COLS)))
    tok_ext = _f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(B, SEQ_LEN, TOK_EXT_COLS_V73)))
    cand_feat = _f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(B, 32, CAND_FEAT_COLS_V73)))

    events = np.zeros((B, MAX_EVENTS_V73), dtype=np.uint32)
    event_lens = rng.integers(12, 88, size=(B,), dtype=np.int32)
    for b in range(B):
        n_ev = int(event_lens[b])
        for t in range(n_ev):
            events[b, t] = np.uint32(
                _pack_ev(
                    int(rng.integers(1, 8)),
                    int(rng.integers(0, 34)),
                    int(rng.integers(0, 4)),
                    int(rng.integers(0, 4)),
                )
            )

    desc_bk = np.zeros((B, 32, 16), dtype=np.int8)
    desc_bk[:, :, 2] = -1
    desc_bk[:, :, 3] = -1
    desc_bk[:, :, 7:11] = -1
    legal_counts = np.full((B,), 6, dtype=np.int32)
    for b in range(B):
        # Slot 0: discard
        desc_bk[b, 0, 0] = 1
        desc_bk[b, 0, 1] = 1
        desc_bk[b, 0, 2] = 0
        desc_bk[b, 0, 3] = (5 + b) % 34
        # Slot 1: Chi-L
        desc_bk[b, 1, 0] = 1
        desc_bk[b, 1, 1] = 4
        desc_bk[b, 1, 2] = 3
        desc_bk[b, 1, 3] = 10
        desc_bk[b, 1, 7] = 11
        desc_bk[b, 1, 8] = 12
        # Slot 2: Chi-M
        desc_bk[b, 2, 0] = 1
        desc_bk[b, 2, 1] = 4
        desc_bk[b, 2, 2] = 3
        desc_bk[b, 2, 3] = 10
        desc_bk[b, 2, 7] = 9
        desc_bk[b, 2, 8] = 11
        # Slot 3: Chi-R
        desc_bk[b, 3, 0] = 1
        desc_bk[b, 3, 1] = 4
        desc_bk[b, 3, 2] = 3
        desc_bk[b, 3, 3] = 10
        desc_bk[b, 3, 7] = 8
        desc_bk[b, 3, 8] = 9
        # Slot 4: Pon
        desc_bk[b, 4, 0] = 1
        desc_bk[b, 4, 1] = 5
        desc_bk[b, 4, 2] = 1
        desc_bk[b, 4, 3] = 20
        desc_bk[b, 4, 7] = 20
        desc_bk[b, 4, 8] = 20
        # Slot 5: Riichi discard
        desc_bk[b, 5, 0] = 1
        desc_bk[b, 5, 1] = 3
        desc_bk[b, 5, 2] = 0
        desc_bk[b, 5, 3] = 14
        desc_bk[b, 5, 6] = 1

    return {
        "tok_pub": jnp.asarray(tok_pub, dtype=jnp.uint16),
        "tok_priv_ex": jnp.asarray(tok_priv_ex, dtype=jnp.uint16),
        "tok_ext": jnp.asarray(tok_ext, dtype=jnp.uint16),
        "cand_feat": jnp.asarray(cand_feat, dtype=jnp.uint16),
        "events": jnp.asarray(events, dtype=jnp.uint32),
        "event_lens": jnp.asarray(event_lens, dtype=jnp.int32),
        "desc_bk": jnp.asarray(desc_bk, dtype=jnp.int8),
        "legal_counts": jnp.asarray(legal_counts, dtype=jnp.int32),
    }


def _make_synthetic_v6_batch(B: int, seed: int) -> dict[str, jax.Array]:
    """Create realistic wire_version=6 inputs (72 events, 128-col tok_pub, mixed action kinds)."""
    rng = np.random.default_rng(seed)
    tok_pub = _f32_to_bf16_u16(rng.normal(0.0, 0.4, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH)))
    events = np.zeros((B, MAX_EVENTS_V72), dtype=np.uint32)
    event_lens = rng.integers(12, MAX_EVENTS_V72 + 1, size=(B,), dtype=np.int32)
    event_lens[0] = MAX_EVENTS_V72
    for b in range(B):
        n_ev = int(event_lens[b])
        for t in range(n_ev):
            events[b, t] = np.uint32(
                _pack_ev(
                    int(rng.integers(1, 8)),
                    int(rng.integers(0, 34)),
                    int(rng.integers(0, 4)),
                    int(rng.integers(0, 4)),
                )
            )

    desc_bk = np.zeros((B, 32, 16), dtype=np.int8)
    desc_bk[:, :, 2] = -1
    desc_bk[:, :, 3] = -1
    desc_bk[:, :, 7:11] = -1
    legal_counts = np.full((B,), 6, dtype=np.int32)
    for b in range(B):
        f0 = (5 + b) % 34
        # Slot 0: discard
        desc_bk[b, 0, 0] = f0
        desc_bk[b, 0, 1] = 1
        desc_bk[b, 0, 2] = 0
        desc_bk[b, 0, 3] = f0
        # Slot 1: Chi-L
        desc_bk[b, 1, 0] = 78
        desc_bk[b, 1, 1] = 4
        desc_bk[b, 1, 2] = 3
        desc_bk[b, 1, 3] = 10
        desc_bk[b, 1, 7] = 11
        desc_bk[b, 1, 8] = 12
        # Slot 2: Chi-M
        desc_bk[b, 2, 0] = 79
        desc_bk[b, 2, 1] = 4
        desc_bk[b, 2, 2] = 3
        desc_bk[b, 2, 3] = 10
        desc_bk[b, 2, 7] = 9
        desc_bk[b, 2, 8] = 11
        # Slot 3: Chi-R
        desc_bk[b, 3, 0] = 80
        desc_bk[b, 3, 1] = 4
        desc_bk[b, 3, 2] = 3
        desc_bk[b, 3, 3] = 10
        desc_bk[b, 3, 7] = 8
        desc_bk[b, 3, 8] = 9
        # Slot 4: Pon
        desc_bk[b, 4, 0] = 75
        desc_bk[b, 4, 1] = 5
        desc_bk[b, 4, 2] = 1
        desc_bk[b, 4, 3] = 20
        desc_bk[b, 4, 7] = 20
        desc_bk[b, 4, 8] = 20
        # Slot 5: Riichi discard
        desc_bk[b, 5, 0] = 87 + 14
        desc_bk[b, 5, 1] = 3
        desc_bk[b, 5, 2] = 0
        desc_bk[b, 5, 3] = 14
        desc_bk[b, 5, 6] = 1

    return {
        "tok_pub": jnp.asarray(tok_pub, dtype=jnp.uint16),
        "events": jnp.asarray(events, dtype=jnp.uint32),
        "event_lens": jnp.asarray(event_lens, dtype=jnp.int32),
        "desc_bk": jnp.asarray(desc_bk, dtype=jnp.int8),
        "legal_counts": jnp.asarray(legal_counts, dtype=jnp.int32),
    }


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(a.astype(jnp.float32) - b.astype(jnp.float32))))


def _grad_cos_rel(g_ref: jax.Array, g_test: jax.Array) -> tuple[float, float, float, float]:
    a = g_ref.astype(jnp.float32).reshape(-1)
    b = g_test.astype(jnp.float32).reshape(-1)
    na = float(jnp.linalg.norm(a))
    nb = float(jnp.linalg.norm(b))
    max_d = float(jnp.max(jnp.abs(a - b)))
    rel = float(jnp.linalg.norm(a - b)) / max(na, 1.0e-8)
    cos = float(jnp.dot(a, b)) / max(na * nb, 1.0e-12)
    return na, cos, rel, max_d


class _SyntheticV7Pool:
    """CPU synthetic pool matching MahCuTpuPool wire_version=7 view contract for trainer smoke."""

    def __init__(self, batch_per_cohort: int, num_cohorts: int, *, seed: int = 42) -> None:
        self.batch_per_cohort = int(batch_per_cohort)
        self.num_cohorts = int(num_cohorts)
        self.wire_version = WIRE_VERSION_V73
        self._rng = np.random.default_rng(seed)
        self._step_i = 0
        self._views: list[dict[str, Any]] = []
        for c in range(self.num_cohorts):
            self._views.append(self._make_views())
            self.reset_cohort(c, True)

    def _make_views(self) -> dict[str, Any]:
        B = self.batch_per_cohort
        M = B * 8
        return {
            "tok_pub_u16": np.zeros((B, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.uint16),
            "tok_pub_pad128_u16": np.zeros((B, SEQ_LEN, 128), dtype=np.uint16),
            "priv_extra_u16": np.zeros((B, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.uint16),
            "tok_ext_u16": np.zeros((B, SEQ_LEN, TOK_EXT_COLS_V73), dtype=np.uint16),
            "cand_feat_u16": np.zeros((B, 32, CAND_FEAT_COLS_V73), dtype=np.uint16),
            "events_u32": np.zeros((B, MAX_EVENTS_V73), dtype=np.uint32),
            "event_lens": np.full((B,), 16, dtype=np.int32),
            "desc_compact": np.zeros((M, 16), dtype=np.int8),
            "desc_bk": np.zeros((B, 32, 16), dtype=np.int8),
            "cand_action_id_bk": np.zeros((B, 32), dtype=np.int32),
            "cand_game_id": np.full((M,), B, dtype=np.int32),
            "cand_action_id": np.zeros((M,), dtype=np.int32),
            "cand_offsets": np.arange(B, dtype=np.int32) * 8,
            "legal_counts": np.full((B,), 4, dtype=np.int32),
            "b1_cd1_u8": np.zeros((B, 4, 37), dtype=np.uint8),
            "b2_wait_u64": np.zeros((B, 3), dtype=np.uint64),
            "b2_danger_u64": np.zeros((B, 3), dtype=np.uint64),
            "actor_seat": np.arange(B, dtype=np.int32) & 3,
            "term_done": np.zeros((B,), dtype=np.uint8),
            "kyoku_done": np.zeros((B,), dtype=np.uint8),
            "term_rank4": np.tile(np.array([0, 1, 2, 3], dtype=np.int8), (B, 1)),
            "ds4_pts": np.zeros((B, 4), dtype=np.float32),
            "scores4": np.full((B, 4), 250.0, dtype=np.float32),
            "step_stats_u32": np.zeros((10,), dtype=np.uint32),
        }

    def _populate_obs(self, c: int) -> None:
        v = self._views[c]
        B = self.batch_per_cohort
        v["tok_pub_u16"][:] = _f32_to_bf16_u16(
            self._rng.normal(0.0, 0.25, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH))
        )
        v["tok_pub_pad128_u16"].fill(0)
        v["tok_pub_pad128_u16"][:, :, :PUBLIC_WIRE_WIDTH] = v["tok_pub_u16"]
        v["priv_extra_u16"][:] = _f32_to_bf16_u16(
            self._rng.normal(0.0, 0.25, size=(B, SEQ_LEN, PRIV_EXTRA_COLS))
        )
        v["tok_ext_u16"][:] = _f32_to_bf16_u16(
            self._rng.normal(0.0, 0.3, size=(B, SEQ_LEN, TOK_EXT_COLS_V73))
        )
        v["cand_feat_u16"][:] = _f32_to_bf16_u16(
            self._rng.normal(0.0, 0.3, size=(B, 32, CAND_FEAT_COLS_V73))
        )
        ev_lens = self._rng.integers(12, 80, size=(B,), dtype=np.int32)
        v["event_lens"][:] = ev_lens
        v["events_u32"].fill(0)
        for b in range(B):
            n_ev = int(ev_lens[b])
            v["events_u32"][b, :n_ev] = self._rng.integers(1, 0x3FFF, size=(n_ev,), dtype=np.uint32)
        v["desc_bk"].fill(-1)
        v["desc_bk"][:, :, 0] = 0
        v["desc_bk"][:, :, 4:7] = 0
        v["desc_bk"][:, :, 11:16] = 0
        for k in range(4):
            v["desc_bk"][:, k, 0] = 1
            v["desc_bk"][:, k, 1] = 1
            v["desc_bk"][:, k, 2] = 0
            v["desc_bk"][:, k, 3] = k
            v["cand_action_id_bk"][:, k] = k
        v["legal_counts"].fill(4)
        v["actor_seat"][:] = (np.arange(B, dtype=np.int32) + self._step_i) & 3
        v["b1_cd1_u8"].fill(0)
        v["b1_cd1_u8"][:, :, :8] = 1

    def reset_cohort(self, cohort: int, encode_priv: bool = True) -> None:
        del encode_priv
        self._populate_obs(cohort)

    def views(self, cohort: int) -> dict[str, Any]:
        return self._views[cohort]

    def step_and_encode(
        self,
        cohort: int,
        actions: np.ndarray,
        encode_priv: bool = True,
        auto_reset: bool = True,
        skip_compact: bool = False,
        stop_at_kyoku: bool = False,
        compute_aivat: bool = False,
    ) -> None:
        del actions, encode_priv, auto_reset, skip_compact, stop_at_kyoku, compute_aivat
        self._step_i += 1
        v = self._views[cohort]
        B = self.batch_per_cohort
        self._populate_obs(cohort)
        kd = np.zeros((B,), dtype=np.uint8)
        td = np.zeros((B,), dtype=np.uint8)
        if (self._step_i % 2) == 0:
            kd[0] = 1
        if (self._step_i % 4) == 0:
            td[B - 1] = 1
            kd[B - 1] = 1
        v["kyoku_done"][:] = kd
        v["term_done"][:] = td
        v["ds4_pts"][:] = self._rng.normal(0.0, 5.0, size=(B, 4)).astype(np.float32)
        st = v["step_stats_u32"]
        st.fill(0)
        st[8] = int(np.sum(kd))
        st[9] = int(np.sum(td))


def test_mini_presets_and_ckpt_inference() -> None:
    """Verify exact param counts, infer_preset_from_ckpt round-trip, and VMEM gate helper."""
    for preset in _ALL_VMEM_PRESETS:
        for wire_v in (WIRE_VERSION_V72, WIRE_VERSION_V73):
            for is_priv in (False, True):
                cfg = V72ModelConfig.from_preset(
                    preset, is_priv_qcritic=is_priv, wire_version=wire_v
                )
                assert supports_vertical_vmem_backbone(cfg), (
                    f"{preset} (priv={is_priv}, v{wire_v}) must support vertical VMEM backbone"
                )
                specs = expected_param_specs(cfg)
                n_specs = int(sum(int(np.prod(s)) for s in specs.values()))
                inferred = infer_preset_from_ckpt(specs.keys(), specs)
                assert inferred == preset, (
                    f"infer_preset_from_ckpt failed for {preset} (priv={is_priv}, v{wire_v}): "
                    f"got {inferred!r}"
                )

                # Verify presence/absence of AttnRes and Event-GRU keys matches config flags
                has_ar_keys = any(k.startswith("attnres.q.") for k in specs)
                has_gru_keys = any(k.startswith("event_gru.") for k in specs)
                assert has_ar_keys == cfg.enable_attn_res
                assert has_gru_keys == cfg.enable_event_gru

                # Verify exact v7 Actor and PrivQ parameter counts
                if wire_v == WIRE_VERSION_V73:
                    expected_a = _EXPECTED_ACTOR_V7_PARAMS[preset]
                    if not is_priv:
                        assert n_specs == expected_a, (
                            f"{preset} Actor v7 param count {n_specs} != {expected_a}"
                        )
                    else:
                        expected_q = expected_a - (626 * cfg.width + 150)
                        assert n_specs == expected_q, (
                            f"{preset} PrivQ v7 param count {n_specs} != {expected_q}"
                        )
                elif not is_priv:
                    v7_delta = cfg.width * cfg.width + 35 * cfg.width
                    assert n_specs == _EXPECTED_ACTOR_V7_PARAMS[preset] - v7_delta

                # Verify dynamic _backbone_s01_keys(cfg) matches exact backbone parameter subset
                bb_keys = _backbone_s01_keys(cfg)
                expected_bb_len = (
                    cfg.depth * 9 + (2 * cfg.depth + 1 if cfg.enable_attn_res else 0) + 1
                )
                assert len(bb_keys) == expected_bb_len, (
                    f"{preset}: len(_backbone_s01_keys)={len(bb_keys)} != {expected_bb_len}"
                )
                assert set(bb_keys).issubset(specs)
                if cfg.depth == 6 and cfg.enable_attn_res:
                    assert frozenset(bb_keys) == _BACKBONE_S01_KEYS

    # Verify init_model_params + infer_preset_from_ckpt + Rollout/Eval/BootVal packing on mini presets
    for preset in _MINI_PRESETS:
        for is_priv in (False, True):
            cfg = V72ModelConfig.from_preset(
                preset, is_priv_qcritic=is_priv, wire_version=WIRE_VERSION_V73
            )
            params = init_model_params(cfg, seed=17, zero_init_v73=False)
            shapes = {k: tuple(int(d) for d in v.shape) for k, v in params.items()}
            assert count_params(params) == sum(int(np.prod(s)) for s in shapes.values())
            assert infer_preset_from_ckpt(params.keys(), shapes) == preset

            eval_inf = pack_eval_infer_params(params, cfg, None)
            assert (eval_inf.event_gru is not None) == cfg.enable_event_gru
            eval_dict = eval_infer_params_to_dict(eval_inf)
            assert ("event_gru.emb_table" in eval_dict) == cfg.enable_event_gru
            assert ("attnres.q.0" in eval_dict) == cfg.enable_attn_res

            ro_inf = pack_rollout_infer_params(params, cfg, None)
            assert (ro_inf.event_gru is not None) == cfg.enable_event_gru
            ro_dict = rollout_infer_params_to_dict(ro_inf)
            assert ("event_gru.emb_table" in ro_dict) == cfg.enable_event_gru
            assert ("attnres.q.0" in ro_dict) == cfg.enable_attn_res

            if is_priv:
                boot_inf = pack_boot_val_infer_params(params, cfg, None)
                assert (boot_inf.event_gru is not None) == cfg.enable_event_gru
                boot_dict = boot_val_infer_params_to_dict(boot_inf)
                assert ("event_gru.emb_table" in boot_dict) == cfg.enable_event_gru
                assert ("attnres.q.0" in boot_dict) == cfg.enable_attn_res

    # Verify unsupported presets & shapes return False from supports_vertical_vmem_backbone
    for bad_preset in ("14m_rec", "18m", "27m", "54m"):
        bad_cfg = V72ModelConfig.from_preset(bad_preset, wire_version=WIRE_VERSION_V73)
        assert not supports_vertical_vmem_backbone(bad_cfg), (
            f"{bad_preset} must NOT pass supports_vertical_vmem_backbone"
        )
    assert not supports_vertical_vmem_backbone(
        V72ModelConfig(preset="tiny", width=64, depth=4, heads=1, ff_dim=128)
    )
    assert not supports_vertical_vmem_backbone(
        V72ModelConfig(preset="bad_d", width=256, depth=2, heads=4, ff_dim=512)
    )
    assert not supports_vertical_vmem_backbone(
        V72ModelConfig(preset="bad_f", width=256, depth=4, heads=4, ff_dim=128)
    )
    assert infer_preset_from_ckpt([], {}) is None
    assert infer_preset_from_ckpt(["stem.w"], {"stem.w": (256, 128)}) is None


def test_rollout_mega_and_bvt_parity_all_mini_presets() -> None:
    """Verify forward (rollout_mega + can_tiled_sb) and backward (BVT) parity vs XLA on all mini presets."""
    tr_ops, ro_ops = make_kernel_ops("tier2", interpret=True)
    ro_ops_untiled = {**ro_ops, "use_tiled_enc_sb": False}
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)

    B = 12  # n_sb = 4 (exact single m_tile=512 tile on CPU interpret=True)
    batch = _make_synthetic_v7_batch(B=B, seed=2026)
    valid_k = jnp.arange(32, dtype=jnp.int32)[None, :] < batch["legal_counts"][:, None]

    # 1. Forward parity across ALL 5 mini presets x (Actor, PrivQ)
    for p_idx, preset in enumerate(_MINI_PRESETS):
        for is_priv in (False, True):
            cfg = V72ModelConfig.from_preset(
                preset, is_priv_qcritic=is_priv, wire_version=WIRE_VERSION_V73
            )
            params = _make_nontrivial_params(cfg, seed=100 + p_idx * 10 + int(is_priv))
            priv_ex = batch["tok_priv_ex"] if is_priv else None
            ev_arg = batch["events"] if cfg.enable_event_gru else None
            el_arg = batch["event_lens"] if cfg.enable_event_gru else None

            common_kw: dict[str, Any] = {
                "tokens_priv_extra_bf16": priv_ex,
                "tokens_ext_bf16": batch["tok_ext"],
                "events_u32": ev_arg,
                "event_lens": el_arg,
                "desc_bk": batch["desc_bk"],
                "cand_feat_bf16": batch["cand_feat"],
                "legal_counts": batch["legal_counts"],
                "return_dense_bk": True,
                "u4": u4,
            }
            out_xla = forward_model(params, cfg, batch["tok_pub"], kernel_ops={}, **common_kw)
            out_mega = forward_model(
                params, cfg, batch["tok_pub"], kernel_ops=ro_ops_untiled, **common_kw
            )
            out_ro_sb = forward_model(params, cfg, batch["tok_pub"], kernel_ops=ro_ops, **common_kw)
            out_tr_sb = forward_model(params, cfg, batch["tok_pub"], kernel_ops=tr_ops, **common_kw)

            for tag, out_k in (
                ("rollout_mega_direct", out_mega),
                ("rollout_can_tiled_sb", out_ro_sb),
                ("bvt_can_tiled_sb", out_tr_sb),
            ):
                assert out_xla.action_logits is not None and out_k.action_logits is not None
                act_ref = jnp.where(valid_k, out_xla.action_logits, 0.0)
                act_got = jnp.where(valid_k, out_k.action_logits, 0.0)
                assert bool(jnp.all(jnp.isfinite(act_got))), (
                    f"{preset} priv={is_priv} {tag} NaN act"
                )
                d_act = _max_abs(act_ref, act_got)
                tol_act = max(5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(act_ref))))
                assert d_act < tol_act, (
                    f"{preset} priv={is_priv} {tag} action_logits diff={d_act} >= {tol_act:.4f}"
                )

                assert out_xla.rank4_logits is not None and out_k.rank4_logits is not None
                d_rk4 = _max_abs(out_xla.rank4_logits, out_k.rank4_logits)
                tol_rk4 = max(5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(out_xla.rank4_logits))))
                assert d_rk4 < tol_rk4, (
                    f"{preset} priv={is_priv} {tag} rank4_logits diff={d_rk4} >= {tol_rk4:.4f}"
                )

                assert out_xla.hlgauss_logits is not None and out_k.hlgauss_logits is not None
                d_hlg = _max_abs(out_xla.hlgauss_logits, out_k.hlgauss_logits)
                tol_hlg = max(5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(out_xla.hlgauss_logits))))
                assert d_hlg < tol_hlg, (
                    f"{preset} priv={is_priv} {tag} hlgauss_logits diff={d_hlg} >= {tol_hlg:.4f}"
                )

                if is_priv:
                    assert out_xla.q_rank4_logits is not None and out_k.q_rank4_logits is not None
                    q4_ref = jnp.where(valid_k[:, :, None], out_xla.q_rank4_logits, 0.0)
                    q4_got = jnp.where(valid_k[:, :, None], out_k.q_rank4_logits, 0.0)
                    d_q4 = _max_abs(q4_ref, q4_got)
                    tol_q4 = max(5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(q4_ref))))
                    assert d_q4 < tol_q4, (
                        f"{preset} priv={is_priv} {tag} q_rank4_logits diff={d_q4} >= {tol_q4:.4f}"
                    )
                else:
                    assert out_xla.b1_logits is not None and out_k.b1_logits is not None
                    d_b1 = _max_abs(out_xla.b1_logits, out_k.b1_logits)
                    tol_b1 = max(8.0e-2, 2.0e-2 * float(jnp.max(jnp.abs(out_xla.b1_logits))))
                    assert d_b1 < tol_b1, (
                        f"{preset} priv={is_priv} {tag} b1_logits diff={d_b1} >= {tol_b1:.4f}"
                    )

                    assert out_xla.b2_wait_logits is not None and out_k.b2_wait_logits is not None
                    d_b2w = _max_abs(out_xla.b2_wait_logits, out_k.b2_wait_logits)
                    tol_b2w = max(5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(out_xla.b2_wait_logits))))
                    assert d_b2w < tol_b2w, (
                        f"{preset} priv={is_priv} {tag} b2_wait_logits diff={d_b2w} >= {tol_b2w:.4f}"
                    )

                    assert (
                        out_xla.b2_danger_logits is not None and out_k.b2_danger_logits is not None
                    )
                    d_b2d = _max_abs(out_xla.b2_danger_logits, out_k.b2_danger_logits)
                    tol_b2d = max(
                        5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(out_xla.b2_danger_logits)))
                    )
                    assert d_b2d < tol_b2d, (
                        f"{preset} priv={is_priv} {tag} b2_danger_logits diff={d_b2d} >= {tol_b2d:.4f}"
                    )

            # Verify rollout_can_tiled_sb and bvt_can_tiled_sb match tightly (ep0_init_kl -> ~0)
            assert out_ro_sb.action_logits is not None and out_tr_sb.action_logits is not None
            ro_act = jnp.where(valid_k, out_ro_sb.action_logits, 0.0)
            tr_act = jnp.where(valid_k, out_tr_sb.action_logits, 0.0)
            d_ro_tr = _max_abs(ro_act, tr_act)
            tol_ro_tr = max(2.0e-2, 1.0e-2 * float(jnp.max(jnp.abs(ro_act))))
            assert d_ro_tr < tol_ro_tr, (
                f"{preset} priv={is_priv} rollout vs bvt action_logits diff={d_ro_tr} >= {tol_ro_tr:.4f}"
            )

            # Verify pre-packed EvalInferParams matches rollout_can_tiled_sb bit-for-bit
            if not is_priv:
                mega = ro_ops["rollout_mega_6l"]
                sw = mega.pack_weights(params, cfg)
                eval_inf = pack_eval_infer_params(params, cfg, sw)
                out_inf = forward_model(
                    eval_infer_params_to_dict(eval_inf),
                    cfg,
                    batch["tok_pub"],
                    tokens_ext_bf16=batch["tok_ext"],
                    events_u32=ev_arg,
                    event_lens=el_arg,
                    desc_bk=batch["desc_bk"],
                    cand_feat_bf16=batch["cand_feat"],
                    legal_counts=batch["legal_counts"],
                    return_dense_bk=True,
                    skip_value_head=True,
                    skip_belief_heads=True,
                    kernel_ops=ro_ops,
                )
                assert out_ro_sb.action_logits is not None and out_inf.action_logits is not None
                d_inf = _max_abs(
                    jnp.where(valid_k, out_ro_sb.action_logits, 0.0),
                    jnp.where(valid_k, out_inf.action_logits, 0.0),
                )
                assert d_inf == 0.0, f"{preset} EvalInferParams packed mismatch: {d_inf}"

    # 2. Backward gradient parity across 5m, 5m_clean, 4m, 4m_nogru (Actor + PrivQ on 4m/5m_clean)
    bwd_cases: tuple[tuple[str, bool], ...] = (
        ("5m", False),
        ("5m_clean", False),
        ("4m", False),
        ("4m_nogru", False),
        ("5m_clean", True),
        ("4m", True),
    )
    rng_w = np.random.default_rng(7777)
    w_act = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 32)), dtype=jnp.float32) * valid_k
    w_rk4 = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 4, 4)), dtype=jnp.float32)
    w_hlg = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 21)), dtype=jnp.float32)
    w_b1 = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 4, 37)), dtype=jnp.float32)
    w_b2 = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 3, 34)), dtype=jnp.float32)
    w_q4 = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 32, 4)), dtype=jnp.float32)
    w_q4 = w_q4 * valid_k[:, :, None]

    bb_vert_op = tr_ops["backbone_vert_train"]

    def _make_loss(
        cfg_m: V72ModelConfig,
        is_priv_m: bool,
        priv_ex_m: jax.Array | None,
        ev_m: jax.Array | None,
        el_m: jax.Array | None,
        kops_in: dict[str, Any],
    ):
        def _loss(p: ParamsDict) -> jax.Array:
            out = forward_model(
                p,
                cfg_m,
                batch["tok_pub"],
                tokens_priv_extra_bf16=priv_ex_m,
                tokens_ext_bf16=batch["tok_ext"],
                events_u32=ev_m,
                event_lens=el_m,
                desc_bk=batch["desc_bk"],
                cand_feat_bf16=batch["cand_feat"],
                legal_counts=batch["legal_counts"],
                return_dense_bk=True,
                u4=u4,
                kernel_ops=kops_in,
            )
            assert (
                out.action_logits is not None
                and out.rank4_logits is not None
                and out.hlgauss_logits is not None
            )
            tot = (
                jnp.mean(jnp.where(valid_k, out.action_logits, 0.0) * w_act)
                + jnp.mean(out.rank4_logits * w_rk4)
                + jnp.mean(out.hlgauss_logits * w_hlg)
            )
            if is_priv_m:
                assert out.q_rank4_logits is not None
                tot = tot + jnp.mean(jnp.where(valid_k[:, :, None], out.q_rank4_logits, 0.0) * w_q4)
            else:
                assert (
                    out.b1_logits is not None
                    and out.b2_wait_logits is not None
                    and out.b2_danger_logits is not None
                )
                tot = (
                    tot
                    + 0.25 * jnp.mean(out.b1_logits * w_b1)
                    + 0.25 * jnp.mean(out.b2_wait_logits * w_b2)
                    + 0.25 * jnp.mean(out.b2_danger_logits * w_b2)
                )
            return tot

        return _loss

    for c_idx, (preset, is_priv) in enumerate(bwd_cases):
        cfg = V72ModelConfig.from_preset(
            preset, is_priv_qcritic=is_priv, wire_version=WIRE_VERSION_V73
        )
        params = _make_nontrivial_params(cfg, seed=500 + c_idx * 17)
        priv_ex = batch["tok_priv_ex"] if is_priv else None
        ev_arg = batch["events"] if cfg.enable_event_gru else None
        el_arg = batch["event_lens"] if cfg.enable_event_gru else None

        loss_xla_fn = _make_loss(cfg, is_priv, priv_ex, ev_arg, el_arg, {})
        loss_t2_fn = _make_loss(cfg, is_priv, priv_ex, ev_arg, el_arg, tr_ops)
        g_xla = jax.grad(loss_xla_fn)(params)
        g_t2 = jax.grad(loss_t2_fn)(params)

        assert set(g_xla) == set(g_t2) == set(params)
        bb_keys = frozenset(_backbone_s01_keys(cfg))

        # Check hoisted stack_weights / unstack_dweights round-trip matches g_t2
        sw_h = bb_vert_op.stack_weights(params)
        nbb_h = {k: v for k, v in params.items() if k not in bb_keys}
        g_sw_h, g_nbb_h = jax.grad(
            lambda sw_a, nbb_a, _fn=loss_t2_fn: _fn({**nbb_a, "_stacked_backbone_w": sw_a}),
            argnums=(0, 1),
        )(sw_h, nbb_h)
        g_bb_h = bb_vert_op.unstack_dweights(g_sw_h)
        if len(g_bb_h) != len(bb_keys):
            g_bb_h = {k: g_bb_h[k] for k in bb_keys}
        g_hoisted = {**g_nbb_h, **g_bb_h}

        ref_bb_flat: list[jax.Array] = []
        got_bb_flat: list[jax.Array] = []
        for k in sorted(params):
            gr = g_xla[k]
            gt = g_t2[k]
            gh = g_hoisted[k]
            assert gr.shape == gt.shape == gh.shape
            assert bool(jnp.all(jnp.isfinite(gt))), f"{preset} priv={is_priv} {k} non-finite grad"
            assert _max_abs(gt, gh) < 1.0e-5, (
                f"{preset} priv={is_priv} hoisted grad mismatch on {k}: {_max_abs(gt, gh)}"
            )
            na, cos, rel, max_d = _grad_cos_rel(gr, gt)
            if k in bb_keys:
                ref_bb_flat.append(gr.astype(jnp.float32).reshape(-1))
                got_bb_flat.append(gt.astype(jnp.float32).reshape(-1))
            # Key parameters must receive genuinely non-zero gradients
            if k in (
                "stem.w",
                "stem.w_ext",
                "stem.pos_emb",
                "stem.gamma",
                "final_norm.gamma",
                "scorer.w_hero_seat",
                "scorer.chi_geom_emb",
                "scorer.w_cand_feat",
            ) or k.endswith((".w_qgkv", ".w_o", ".w_gate_up", ".w_down", ".b_graph")):
                assert na > 1.0e-6, f"{preset} priv={is_priv} expected non-zero grad on {k}"
            if na > 1.0e-3:
                assert (cos > 0.985 and rel < 0.12) or max_d < 3.0e-2, (
                    f"{preset} priv={is_priv} grad mismatch on {k}: "
                    f"norm={na:.3e}, cos={cos:.5f}, rel={rel:.4f}, max_abs={max_d:.4e}"
                )
            else:
                assert max_d < 3.0e-2, (
                    f"{preset} priv={is_priv} small-grad mismatch on {k}: max_abs={max_d:.4e}"
                )

        _, bb_cos, bb_rel, _ = _grad_cos_rel(
            jnp.concatenate(ref_bb_flat), jnp.concatenate(got_bb_flat)
        )
        assert bb_cos > 0.998 and bb_rel < 0.05, (
            f"{preset} priv={is_priv} aggregate backbone grad mismatch: "
            f"cos={bb_cos:.6f}, rel={bb_rel:.4f}"
        )

    # 3. Verify rl_loss.privq_fork_pair_loss can_tiled_sb parity on 4m PrivQ (depth=4, AR=False)
    q4_cfg = V72ModelConfig.from_preset("4m", is_priv_qcritic=True, wire_version=WIRE_VERSION_V73)
    q4_params = _make_nontrivial_params(q4_cfg, seed=909)
    rl_fork = V72RlConfig(wire_version=WIRE_VERSION_V73, fork_pair_weight=1.0)
    ch_desc = batch["desc_bk"][:, 0, :]
    alt_desc = batch["desc_bk"][:, 1, :]
    ch_cf = batch["cand_feat"][:, 0, :]
    alt_cf = batch["cand_feat"][:, 1, :]
    dg_tgt = jnp.asarray(rng_w.normal(0.0, 0.4, size=(B,)), dtype=jnp.float32)
    valid_p = jnp.ones((B,), dtype=jnp.bool_)
    unif_p = jnp.ones((B,), dtype=jnp.bool_)

    def _fork_loss(p: ParamsDict, kops_in: dict[str, Any]) -> jax.Array:
        loss_val, _ = privq_fork_pair_loss(
            p,
            q4_cfg,
            rl_fork,
            tokens_priv_bf16=batch["tok_pub"],
            tokens_priv_extra_bf16=batch["tok_priv_ex"],
            events_u32=batch["events"],
            event_lens=batch["event_lens"],
            desc_ch_i8=ch_desc,
            desc_alt_i8=alt_desc,
            dg_target=dg_tgt,
            valid_pair=valid_p,
            unif_mask=unif_p,
            u4=u4,
            use_tiled_enc_sb=True,
            tokens_ext_bf16=batch["tok_ext"],
            cand_feat_ch_bf16=ch_cf,
            cand_feat_alt_bf16=alt_cf,
            kernel_ops=kops_in,
        )
        return loss_val

    l_f_xla, g_f_xla = jax.value_and_grad(lambda p: _fork_loss(p, {}))(q4_params)
    l_f_t2, g_f_t2 = jax.value_and_grad(lambda p: _fork_loss(p, tr_ops))(q4_params)
    assert bool(jnp.isfinite(l_f_t2))
    assert abs(float(l_f_xla) - float(l_f_t2)) < 5.0e-2
    for k in ("layers.0.w_qgkv", "layers.3.w_down", "layers.3.b_graph", "final_norm.gamma"):
        _, f_cos, f_rel, f_max = _grad_cos_rel(g_f_xla[k], g_f_t2[k])
        assert (f_cos > 0.985 and f_rel < 0.12) or f_max < 3.0e-2, (
            f"4m fork_pair_loss grad mismatch on {k}: cos={f_cos:.5f}, rel={f_rel:.4f}"
        )


def test_asymmetric_mini_trainer_2gen_smoke() -> None:
    """2-gen asymmetric Hydra3TpuTrainer smoke: 5m_clean Actor + 4m PrivQ (wire_version=7)."""
    actor_cfg = V72ModelConfig.from_preset(
        "5m_clean", is_priv_qcritic=False, wire_version=WIRE_VERSION_V73
    )
    privq_cfg = V72ModelConfig.from_preset(
        "4m", is_priv_qcritic=True, wire_version=WIRE_VERSION_V73
    )
    rl_cfg = V72RlConfig(
        gens=2,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=8,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        critic_replay_gens=0,
        critic_replay_passes=0,
        frozen_league_frac=0.0,
        tv_critic_slots=0,
        fork_max_count=0,
        wire_version=WIRE_VERSION_V73,
    )

    # First verify tier2 trainer unlocks vertical VMEM packing & hoisting on asymmetric mini pair
    # AND with enable_event_gru=False (4m_nogru PrivQ).
    tr_ops, ro_ops = make_kernel_ops("tier2", interpret=True)
    nogru_q_cfg = V72ModelConfig.from_preset(
        "4m_nogru", is_priv_qcritic=True, wire_version=WIRE_VERSION_V73
    )
    t_tier2 = Hydra3TpuTrainer(
        actor_cfg,
        nogru_q_cfg,
        rl_cfg,
        pack_steps=2,
        kernel_ops=tr_ops,
        rollout_kernel_ops=ro_ops,
        auto_warmup_compile=False,
    )
    try:
        assert t_tier2._can_pack_a and t_tier2._can_pack_q
        assert t_tier2._can_hoist_actor_bb and t_tier2._can_hoist_privq_bb
    finally:
        t_tier2.close()

    # Now run a full 2-generation asymmetric smoke on XLA CPU (5m_clean Actor + 4m PrivQ)
    dev = jax.devices()[0]
    a_init = init_model_params(actor_cfg, seed=101, zero_init_v73=False)
    q_init = init_model_params(privq_cfg, seed=202, zero_init_v73=False)
    a_before = {k: np.asarray(v, dtype=np.float32).copy() for k, v in a_init.items()}
    q_before = {k: np.asarray(v, dtype=np.float32).copy() for k, v in q_init.items()}

    state = make_initial_train_state(a_init, q_init, actor_cfg, privq_cfg, seed=303, device=dev)
    trainer = Hydra3TpuTrainer(
        actor_cfg,
        privq_cfg,
        rl_cfg,
        pack_steps=2,
        device=dev,
        seed=303,
        auto_warmup_compile=False,
    )
    pool = _SyntheticV7Pool(rl_cfg.batch_per_cohort, rl_cfg.num_cohorts, seed=404)
    try:
        for gen in (1, 2):
            state, metrics = trainer.run_generation(state, pool, gen=gen)
            assert metrics["nonfinite"] == 0.0, f"gen {gen} hit nonfinite={metrics['nonfinite']}"
            assert np.isfinite(metrics["actor/loss_total"]), f"gen {gen} actor loss non-finite"
            assert np.isfinite(metrics["critic/loss_critic"]), f"gen {gen} critic loss non-finite"
            assert "ev_trunc_rate" in metrics and 0.0 <= metrics["ev_trunc_rate"] <= 1.0, (
                f"gen {gen} invalid ev_trunc_rate={metrics.get('ev_trunc_rate')!r}"
            )
            for k, v in state.actor.items():
                assert bool(jnp.all(jnp.isfinite(v))), f"gen {gen} actor.{k} non-finite"
            for k, v in state.privq.items():
                assert bool(jnp.all(jnp.isfinite(v))), f"gen {gen} privq.{k} non-finite"
    finally:
        trainer.close()

    # Verify non-zero parameter updates across both asymmetric networks (6L Actor + 4L PrivQ)
    a_delta = max(
        float(np.max(np.abs(np.asarray(state.actor[k], dtype=np.float32) - a_before[k])))
        for k in ("layers.0.w_qgkv", "layers.5.w_down", "stem.w", "scorer.w_mid")
    )
    q_delta = max(
        float(np.max(np.abs(np.asarray(state.privq[k], dtype=np.float32) - q_before[k])))
        for k in ("layers.0.w_qgkv", "layers.3.w_down", "stem.w", "scorer.w_q_rank4")
    )
    assert a_delta > 0.0, f"Expected non-zero 5m_clean Actor update, got {a_delta}"
    assert q_delta > 0.0, f"Expected non-zero 4m PrivQ update, got {q_delta}"
    assert "layers.5.w_down" in state.actor and "layers.5.w_down" not in state.privq
    assert "attnres.q.0" not in state.actor and "attnres.q.0" not in state.privq


def test_fast12m_v6_clean_scaling_arm_parity_and_mlir() -> None:
    """Verify fast12m (6Lx384x1024, H=6, hd=64, AR=False, wire_v6) params, TPU v6e MLIR & parity."""
    # 1. Exact analytical parameter counts & vertical-VMEM contract (edit_scorer + per_tile)
    cfg_edit = V72ModelConfig.from_preset("fast12m", wire_version=WIRE_VERSION_V72)
    assert (
        cfg_edit.width == 384
        and cfg_edit.depth == 6
        and cfg_edit.heads == 6
        and cfg_edit.head_dim == 64
        and cfg_edit.ff_dim == 1024
        and (not cfg_edit.enable_attn_res)
        and cfg_edit.enable_event_gru
        and cfg_edit.wire_version == WIRE_VERSION_V72
        and cfg_edit.max_events == MAX_EVENTS_V72
    )
    assert supports_vertical_vmem_backbone(cfg_edit), (
        "fast12m (v6 edit_scorer) must support vertical VMEM backbone"
    )
    specs_edit = expected_param_specs(cfg_edit)
    n_edit = int(sum(int(np.prod(s)) for s in specs_edit.values()))
    assert n_edit == 13_684_226, f"fast12m v6 edit_scorer param count {n_edit} != 13684226"
    assert infer_preset_from_ckpt(specs_edit.keys(), specs_edit) == "fast12m"
    assert not any(k.startswith("attnres.q.") for k in specs_edit)
    bb_keys_edit = _backbone_s01_keys(cfg_edit)
    assert len(bb_keys_edit) == cfg_edit.depth * 9 + 1 and set(bb_keys_edit).issubset(specs_edit)

    cfg_pt = V72ModelConfig.from_preset(
        "fast12m", wire_version=WIRE_VERSION_V72, readout_mode=READOUT_MODE_PER_TILE
    )
    assert cfg_pt.uses_per_tile_readout
    assert supports_vertical_vmem_backbone(cfg_pt), (
        "fast12m (v6 per_tile) must support vertical VMEM backbone"
    )
    specs_pt = expected_param_specs(cfg_pt)
    n_pt = int(sum(int(np.prod(s)) for s in specs_pt.values()))
    assert n_pt == 12_941_977, f"fast12m v6 per_tile param count {n_pt} != 12941977"
    assert infer_preset_from_ckpt(specs_pt.keys(), specs_pt) == "fast12m"

    cfg_privq = V72ModelConfig.from_preset(
        "fast12m", is_priv_qcritic=True, wire_version=WIRE_VERSION_V72
    )
    assert supports_vertical_vmem_backbone(cfg_privq)
    specs_privq = expected_param_specs(cfg_privq)
    assert infer_preset_from_ckpt(specs_privq.keys(), specs_privq) == "fast12m"

    params_edit = _make_nontrivial_params(cfg_edit, seed=1206)
    assert count_params(params_edit) == 13_684_226
    params_pt = init_model_params(cfg_pt, seed=1207, zero_init_v73=False)
    assert count_params(params_pt) == 12_941_977
    for cfg_arm, p_arm in ((cfg_edit, params_edit), (cfg_pt, params_pt)):
        ev_inf = pack_eval_infer_params(p_arm, cfg_arm, None)
        assert ev_inf.event_gru is not None
        assert "attnres.q.0" not in eval_infer_params_to_dict(ev_inf)
        ro_inf = pack_rollout_infer_params(p_arm, cfg_arm, None)
        assert ro_inf.event_gru is not None
        assert "attnres.q.0" not in rollout_infer_params_to_dict(ro_inf)

    # 2. Tier-2 TPU v6e (TPU v6 lite) MLIR lowering export at B=2048 train F+B AND B=512 rollout
    dev_tpu = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev_tpu
    )
    tr_ops_tpu, ro_ops_tpu = make_kernel_ops("tier2", interpret=False)
    mega_tpu = ro_ops_tpu["rollout_mega_6l"]

    def _s(shape: tuple[int, ...], dt: Any) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(shape, dt)

    def _tsds(tree: Any) -> Any:
        return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), tree)

    tok_2048 = _s((2048, SEQ_LEN, PUBLIC_WIRE_WIDTH), jnp.uint16)
    ev_2048 = _s((2048, MAX_EVENTS_V72), jnp.uint32)
    el_2048 = _s((2048,), jnp.int32)
    dbk_2048 = _s((2048, 32, 16), jnp.int8)
    lc_2048 = _s((2048,), jnp.int32)
    u4_s = _s((4,), jnp.float32)

    tok_512 = _s((512, SEQ_LEN, PUBLIC_WIRE_WIDTH), jnp.uint16)
    ev_512 = _s((512, MAX_EVENTS_V72), jnp.uint32)
    el_512 = _s((512,), jnp.int32)
    dbk_512 = _s((512, 32, 16), jnp.int8)
    lc_512 = _s((512,), jnp.int32)

    for arm_tag, cfg_arm, specs_arm in (
        ("edit_scorer", cfg_edit, specs_edit),
        ("per_tile", cfg_pt, specs_pt),
    ):
        p_arm_s = {k: _s(sh, jnp.float32) for k, sh in specs_arm.items()}
        sw_ro_arm = jax.eval_shape(
            lambda p, _c=cfg_arm: mega_tpu.pack_weights(p, _c),
            p_arm_s,
        )
        p_ro_s = {**p_arm_s, "_stacked_rollout_w": _tsds(sw_ro_arm)}

        def _train_fb_2048(
            p: ParamsDict,
            tok: jax.Array,
            ev: jax.Array,
            el: jax.Array,
            dbk: jax.Array,
            lc: jax.Array,
            u4_a: jax.Array,
            _cfg: V72ModelConfig = cfg_arm,
        ) -> ParamsDict:
            def _loss(pp: ParamsDict) -> jax.Array:
                out = forward_model(
                    pp,
                    _cfg,
                    tok,
                    events_u32=ev,
                    event_lens=el,
                    desc_bk=dbk,
                    legal_counts=lc,
                    return_dense_bk=True,
                    u4=u4_a,
                    kernel_ops=tr_ops_tpu,
                )
                assert (
                    out.action_logits is not None
                    and out.rank4_logits is not None
                    and out.hlgauss_logits is not None
                    and out.b1_logits is not None
                    and out.b2_wait_logits is not None
                    and out.b2_danger_logits is not None
                )
                return (
                    jnp.mean(out.action_logits)
                    + jnp.mean(out.rank4_logits)
                    + jnp.mean(out.hlgauss_logits)
                    + 0.25 * jnp.mean(out.b1_logits)
                    + 0.25 * jnp.mean(out.b2_wait_logits)
                    + 0.25 * jnp.mean(out.b2_danger_logits)
                )

            return jax.grad(_loss)(p)

        def _rollout_512(
            p: ParamsDict,
            tok: jax.Array,
            ev: jax.Array,
            el: jax.Array,
            dbk: jax.Array,
            lc: jax.Array,
            _cfg: V72ModelConfig = cfg_arm,
        ) -> jax.Array:
            out = forward_model(
                p,
                _cfg,
                tok,
                events_u32=ev,
                event_lens=el,
                desc_bk=dbk,
                legal_counts=lc,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=ro_ops_tpu,
            )
            assert out.action_logits is not None
            return out.action_logits

        with jax.sharding.use_abstract_mesh(mesh):
            mlir_tr = export.export(jax.jit(_train_fb_2048), platforms=("tpu",))(
                p_arm_s, tok_2048, ev_2048, el_2048, dbk_2048, lc_2048, u4_s
            ).mlir_module()
            mlir_ro = export.export(jax.jit(_rollout_512), platforms=("tpu",))(
                p_ro_s, tok_512, ev_512, el_512, dbk_512, lc_512
            ).mlir_module()

        assert len(mlir_tr) > 1000, f"fast12m {arm_tag} B=2048 MLIR too short"
        assert "stablehlo.custom_call @tpu_custom_call" in mlir_tr
        for stg in range(3):
            assert f"hydra_bvt_noar_d6_s{stg}_fwd" in mlir_tr, (
                f"fast12m {arm_tag} missing hydra_bvt_noar_d6_s{stg}_fwd in B=2048 MLIR"
            )
            assert f"hydra_bvt_noar_d6_s{stg}_bwd" in mlir_tr, (
                f"fast12m {arm_tag} missing hydra_bvt_noar_d6_s{stg}_bwd in B=2048 MLIR"
            )

        assert len(mlir_ro) > 1000, f"fast12m {arm_tag} B=512 rollout MLIR too short"
        assert "stablehlo.custom_call @tpu_custom_call" in mlir_ro
        for stg in range(3):
            assert f"hydra_rollout_noar_d6_s{stg}_2l" in mlir_ro, (
                f"fast12m {arm_tag} missing hydra_rollout_noar_d6_s{stg}_2l in B=512 MLIR"
            )

    # 3. CPU interpret=True Fwd + Bwd parity against XLA reference (B=12, matching _MINI_PRESETS)
    tr_ops, ro_ops = make_kernel_ops("tier2", interpret=True)
    ro_ops_untiled = {**ro_ops, "use_tiled_enc_sb": False}
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)

    B = 12  # n_sb = 4 (exact single m_tile=512 tile on CPU interpret=True)
    batch = _make_synthetic_v6_batch(B=B, seed=12060)
    valid_k = jnp.arange(32, dtype=jnp.int32)[None, :] < batch["legal_counts"][:, None]

    common_kw: dict[str, Any] = {
        "events_u32": batch["events"],
        "event_lens": batch["event_lens"],
        "desc_bk": batch["desc_bk"],
        "legal_counts": batch["legal_counts"],
        "return_dense_bk": True,
        "u4": u4,
    }
    out_xla = forward_model(params_edit, cfg_edit, batch["tok_pub"], kernel_ops={}, **common_kw)
    out_mega = forward_model(
        params_edit, cfg_edit, batch["tok_pub"], kernel_ops=ro_ops_untiled, **common_kw
    )
    out_ro_sb = forward_model(
        params_edit, cfg_edit, batch["tok_pub"], kernel_ops=ro_ops, **common_kw
    )
    out_tr_sb = forward_model(
        params_edit, cfg_edit, batch["tok_pub"], kernel_ops=tr_ops, **common_kw
    )

    for tag, out_k in (
        ("rollout_mega_direct", out_mega),
        ("rollout_can_tiled_sb", out_ro_sb),
        ("bvt_can_tiled_sb", out_tr_sb),
    ):
        assert out_xla.action_logits is not None and out_k.action_logits is not None
        act_ref = jnp.where(valid_k, out_xla.action_logits, 0.0)
        act_got = jnp.where(valid_k, out_k.action_logits, 0.0)
        assert bool(jnp.all(jnp.isfinite(act_got))), f"fast12m v6 {tag} NaN action_logits"
        d_act = _max_abs(act_ref, act_got)
        tol_act = max(5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(act_ref))))
        assert d_act < tol_act, f"fast12m v6 {tag} action_logits diff={d_act} >= {tol_act:.4f}"

        assert out_xla.rank4_logits is not None and out_k.rank4_logits is not None
        d_rk4 = _max_abs(out_xla.rank4_logits, out_k.rank4_logits)
        tol_rk4 = max(5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(out_xla.rank4_logits))))
        assert d_rk4 < tol_rk4, f"fast12m v6 {tag} rank4_logits diff={d_rk4} >= {tol_rk4:.4f}"

        assert out_xla.hlgauss_logits is not None and out_k.hlgauss_logits is not None
        d_hlg = _max_abs(out_xla.hlgauss_logits, out_k.hlgauss_logits)
        tol_hlg = max(5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(out_xla.hlgauss_logits))))
        assert d_hlg < tol_hlg, f"fast12m v6 {tag} hlgauss_logits diff={d_hlg} >= {tol_hlg:.4f}"

        assert out_xla.b1_logits is not None and out_k.b1_logits is not None
        d_b1 = _max_abs(out_xla.b1_logits, out_k.b1_logits)
        tol_b1 = max(8.0e-2, 2.0e-2 * float(jnp.max(jnp.abs(out_xla.b1_logits))))
        assert d_b1 < tol_b1, f"fast12m v6 {tag} b1_logits diff={d_b1} >= {tol_b1:.4f}"

        assert out_xla.b2_wait_logits is not None and out_k.b2_wait_logits is not None
        d_b2w = _max_abs(out_xla.b2_wait_logits, out_k.b2_wait_logits)
        tol_b2w = max(5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(out_xla.b2_wait_logits))))
        assert d_b2w < tol_b2w, f"fast12m v6 {tag} b2_wait_logits diff={d_b2w} >= {tol_b2w:.4f}"

        assert out_xla.b2_danger_logits is not None and out_k.b2_danger_logits is not None
        d_b2d = _max_abs(out_xla.b2_danger_logits, out_k.b2_danger_logits)
        tol_b2d = max(5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(out_xla.b2_danger_logits))))
        assert d_b2d < tol_b2d, f"fast12m v6 {tag} b2_danger_logits diff={d_b2d} >= {tol_b2d:.4f}"

    assert out_ro_sb.action_logits is not None and out_tr_sb.action_logits is not None
    ro_act = jnp.where(valid_k, out_ro_sb.action_logits, 0.0)
    tr_act = jnp.where(valid_k, out_tr_sb.action_logits, 0.0)
    d_ro_tr = _max_abs(ro_act, tr_act)
    tol_ro_tr = max(2.0e-2, 1.0e-2 * float(jnp.max(jnp.abs(ro_act))))
    assert d_ro_tr < tol_ro_tr, (
        f"fast12m v6 rollout vs bvt action_logits diff={d_ro_tr} >= {tol_ro_tr:.4f}"
    )

    mega = ro_ops["rollout_mega_6l"]
    sw_ro = mega.pack_weights(params_edit, cfg_edit)
    eval_inf = pack_eval_infer_params(params_edit, cfg_edit, sw_ro)
    out_inf = forward_model(
        eval_infer_params_to_dict(eval_inf),
        cfg_edit,
        batch["tok_pub"],
        events_u32=batch["events"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops=ro_ops,
    )
    assert out_inf.action_logits is not None
    d_inf = _max_abs(ro_act, jnp.where(valid_k, out_inf.action_logits, 0.0))
    assert d_inf == 0.0, f"fast12m v6 EvalInferParams packed mismatch: {d_inf}"

    # Backward gradient parity (XLA vs tier2 BVT + hoisted stack/unstack round-trip)
    rng_w = np.random.default_rng(12061)
    w_act = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 32)), dtype=jnp.float32) * valid_k
    w_rk4 = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 4, 4)), dtype=jnp.float32)
    w_hlg = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 21)), dtype=jnp.float32)
    w_b1 = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 4, 37)), dtype=jnp.float32)
    w_b2 = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 3, 34)), dtype=jnp.float32)

    def _make_v6_loss(kops_in: dict[str, Any]):
        def _loss(p: ParamsDict) -> jax.Array:
            out = forward_model(
                p,
                cfg_edit,
                batch["tok_pub"],
                events_u32=batch["events"],
                event_lens=batch["event_lens"],
                desc_bk=batch["desc_bk"],
                legal_counts=batch["legal_counts"],
                return_dense_bk=True,
                u4=u4,
                kernel_ops=kops_in,
            )
            assert (
                out.action_logits is not None
                and out.rank4_logits is not None
                and out.hlgauss_logits is not None
                and out.b1_logits is not None
                and out.b2_wait_logits is not None
                and out.b2_danger_logits is not None
            )
            return (
                jnp.mean(jnp.where(valid_k, out.action_logits, 0.0) * w_act)
                + jnp.mean(out.rank4_logits * w_rk4)
                + jnp.mean(out.hlgauss_logits * w_hlg)
                + 0.25 * jnp.mean(out.b1_logits * w_b1)
                + 0.25 * jnp.mean(out.b2_wait_logits * w_b2)
                + 0.25 * jnp.mean(out.b2_danger_logits * w_b2)
            )

        return _loss

    loss_xla_fn = _make_v6_loss({})
    loss_t2_fn = _make_v6_loss(tr_ops)
    g_xla = jax.grad(loss_xla_fn)(params_edit)
    g_t2 = jax.grad(loss_t2_fn)(params_edit)
    assert set(g_xla) == set(g_t2) == set(params_edit)

    bb_keys = frozenset(bb_keys_edit)
    bb_vert_op = tr_ops["backbone_vert_train"]
    sw_h = bb_vert_op.stack_weights(params_edit, cfg=cfg_edit)
    nbb_h = {k: v for k, v in params_edit.items() if k not in bb_keys}
    g_sw_h, g_nbb_h = jax.grad(
        lambda sw_a, nbb_a, _fn=loss_t2_fn: _fn({**nbb_a, "_stacked_backbone_w": sw_a}),
        argnums=(0, 1),
    )(sw_h, nbb_h)
    g_bb_h = bb_vert_op.unstack_dweights(g_sw_h)
    if len(g_bb_h) != len(bb_keys):
        g_bb_h = {k: g_bb_h[k] for k in bb_keys}
    g_hoisted = {**g_nbb_h, **g_bb_h}

    ref_bb_flat: list[jax.Array] = []
    got_bb_flat: list[jax.Array] = []
    for k in sorted(params_edit):
        gr = g_xla[k]
        gt = g_t2[k]
        gh = g_hoisted[k]
        assert gr.shape == gt.shape == gh.shape
        assert bool(jnp.all(jnp.isfinite(gt))), f"fast12m v6 {k} non-finite grad"
        assert _max_abs(gt, gh) < 1.0e-5, (
            f"fast12m v6 hoisted grad mismatch on {k}: {_max_abs(gt, gh)}"
        )
        na, cos, rel, max_d = _grad_cos_rel(gr, gt)
        if k in bb_keys:
            ref_bb_flat.append(gr.astype(jnp.float32).reshape(-1))
            got_bb_flat.append(gt.astype(jnp.float32).reshape(-1))
        if k in (
            "stem.w",
            "stem.pos_emb",
            "stem.gamma",
            "final_norm.gamma",
        ) or k.endswith((".w_qgkv", ".w_o", ".w_gate_up", ".w_down", ".b_graph")):
            assert na > 1.0e-6, f"fast12m v6 expected non-zero grad on {k}"
        if na > 1.0e-3:
            assert (cos > 0.985 and rel < 0.12) or max_d < 3.0e-2, (
                f"fast12m v6 grad mismatch on {k}: "
                f"norm={na:.3e}, cos={cos:.5f}, rel={rel:.4f}, max_abs={max_d:.4e}"
            )
        else:
            assert max_d < 3.0e-2, f"fast12m v6 small-grad mismatch on {k}: max_abs={max_d:.4e}"

    _, bb_cos, bb_rel, _ = _grad_cos_rel(jnp.concatenate(ref_bb_flat), jnp.concatenate(got_bb_flat))
    assert bb_cos > 0.998 and bb_rel < 0.05, (
        f"fast12m v6 aggregate backbone grad mismatch: cos={bb_cos:.6f}, rel={bb_rel:.4f}"
    )


def main() -> int:
    t0 = time.perf_counter()
    only_fast12m = "--only-fast12m" in sys.argv[1:]
    tests = (
        (test_fast12m_v6_clean_scaling_arm_parity_and_mlir,)
        if only_fast12m
        else (
            test_mini_presets_and_ckpt_inference,
            test_rollout_mega_and_bvt_parity_all_mini_presets,
            test_asymmetric_mini_trainer_2gen_smoke,
            test_fast12m_v6_clean_scaling_arm_parity_and_mlir,
        )
    )
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"[PASS] {fn.__name__} ({time.perf_counter() - ts:.2f}s)", flush=True)
    print(
        f"ALL {len(tests)}/{len(tests)} Hydra 7.3-Mini VMEM tests PASSED "
        f"in {time.perf_counter() - t0:.2f}s!",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
