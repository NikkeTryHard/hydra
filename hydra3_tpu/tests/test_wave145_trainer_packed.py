"""Wave-145F CPU unit & 0-ULP parity tests for opt-in `--packed-tok-pub` RL trainer path."""
# ruff: noqa: E402

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    str(Path(__file__).resolve().parents[2] / ".pixi" / "jax-cache-tpu-v1"),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1.0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BUILD_TPU_DIR = _REPO_ROOT / "build" / "hydra3-tpu"
if _BUILD_TPU_DIR.is_dir() and str(_BUILD_TPU_DIR) not in sys.path:
    sys.path.insert(0, str(_BUILD_TPU_DIR))

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    V72ModelConfig,
    V72RlConfig,
    default_max_events_for_wire,
    wire_has_tok_ext,
)
from hydra3_tpu.kernels.stem_pack_3g_packed_vmem import (
    TOK_META_ROWS,
    TOK_TILE_U32_COLS,
    unpack_tok_pub_packed_jax,
)
from hydra3_tpu.model import forward_model
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.single_interv import (
    SingleIntervConfig,
    detect_semantic_gates_dense_bk,
    init_table_exploration_state,
    sample_single_intervention_dense_bk,
)
from hydra3_tpu.tpu_buffers import (
    ContiguousCriticReplayRing,
    CriticReplayGroup,
    TerminalVerifiedRing,
)
from hydra3_tpu.trainer import (
    Hydra3TpuTrainer,
    PackedRolloutGroup,
    _build_otb_phi_state_tb,
    _extract_cert_top_mask,
    _flat_raw_k_split_bounds,
    _flat_slice_span,
    _flat_slice_start,
    _flat_total_words,
    _make_lean_raw1_slices,
    _unpack_flat_raw1_actor_packed_split_bf16,
    build_commitment_gate_q_beh_bk,
    make_initial_train_state,
    pack_rollout_infer_params,
    stamp_delta_u4,
)

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from train_tpu_v72 import create_mahcu_tpu_pool  # type: ignore[import-not-found]


def _align128(n_words: int) -> int:
    return ((int(n_words) + 127) // 128) * 128


def _make_raw_k_slices(
    k_steps: int, bc: int, *, wire_version: int = 6, packed_tok_pub: bool = False
) -> dict[str, Any]:
    """Build exact 128-u32-aligned `flat_raw_k_slices` dict matching Wave-145D C++ contract."""
    m = int(k_steps) * int(bc)
    max_ev = default_max_events_for_wire(wire_version)
    cur = 0

    def _take(raw_words: int) -> tuple[int, int]:
        nonlocal cur
        s = cur
        e = cur + _align128(raw_words)
        cur = e
        return (s, e)

    out: dict[str, Any] = {}
    if packed_tok_pub:
        out["tok_meta_u16"] = _take((m * TOK_META_ROWS * 128) // 2)
    else:
        out["tok_pub_pad128_u16"] = _take((m * 39 * 128) // 2)
    out["priv_extra_u16"] = _take((m * 39 * PRIV_EXTRA_COLS) // 2)
    if wire_has_tok_ext(wire_version):
        out["tok_ext_u16"] = _take((m * 39 * TOK_EXT_COLS_V73) // 2)
    if packed_tok_pub:
        out["tok_tile_u32"] = _take(m * TOK_TILE_U32_COLS)
    out["events_u32"] = _take(m * max_ev)
    out["event_lens"] = _take(m)
    out["desc_bk"] = _take((m * 32 * 16) // 4)
    out["legal_counts"] = _take(m)
    out["b1_cd1_u8"] = _take(m * 37)
    out["b2_wait_u32"] = _take(m * 6)
    out["b2_danger_u32"] = _take(m * 6)
    out["actor_seat"] = _take(m)
    out["total_words"] = (0, cur)
    out["wire_version"] = int(wire_version)
    out["max_events"] = int(max_ev)
    if packed_tok_pub:
        out["packed_tok_pub"] = True
    return out


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.dtype(jnp.bfloat16)).view(np.uint16)


def _make_synthetic_packed_batch(
    batch_size: int, seed: int = 145
) -> tuple[np.ndarray, np.ndarray, jax.Array]:
    """Generate rich random bit-packed `(tok_tile_u32, tok_meta_u16)` + exact unpacked BF16."""
    rng = np.random.default_rng(seed)
    b = int(batch_size)
    tile = np.zeros((b, TOK_TILE_U32_COLS), dtype=np.uint32)

    # Populate w0..w7 across all 34 tiles (rows 0..31 in S0/S1, rows 32..33 in S2[0..15]).
    w_all = rng.integers(0, 1 << 32, size=(b, 8, 34), dtype=np.uint32)
    # Keep col108 in 0..4 and valid_b active on most tiles for realistic density.
    w_all[:, 0, :] |= np.uint32(1)
    for w in range(4):
        tile[:, w * 32 : (w + 1) * 32] = w_all[:, w, :32]
        tile[:, 256 + w * 2 : 256 + w * 2 + 2] = w_all[:, w, 32:34]
    for w in range(4):
        tile[:, 128 + w * 32 : 128 + (w + 1) * 32] = w_all[:, 4 + w, :32]
        tile[:, 256 + (4 + w) * 2 : 256 + (4 + w) * 2 + 2] = w_all[:, 4 + w, 32:34]

    # S2[100] = inv_du_f32 (realistic 1 / unseen_draws)
    inv_du = rng.uniform(0.01, 0.25, size=(b,)).astype(np.float32)
    tile[:, 256 + 100] = inv_du.view(np.uint32)

    # S2[96..99] = dama_row_ids[16] initialized to 0xFF, populate 4 active dama slots + dense col112.
    tile[:, 256 + 96 : 256 + 100] = np.uint32(0xFFFFFFFF)
    c112_vals = np.zeros((b, 34), dtype=np.float32)
    for bi in range(b):
        chosen_rows = rng.choice(34, size=6, replace=False)
        for slot_i, r_idx in enumerate(chosen_rows[:4].tolist()):
            val_112 = float(rng.choice([0.0, 0.25, 0.5, 1.0]))
            c112_vals[bi, r_idx] = val_112
            lo16 = int(_f32_to_bf16_u16(np.float32(val_112)))
            hi16 = int(_f32_to_bf16_u16(np.float32(rng.uniform(0.0, 1.0))))
            tile[bi, 256 + 16 + slot_i] = np.uint32(lo16 | (hi16 << 16))
            id_w = 256 + 96 + (slot_i >> 2)
            sh = (slot_i & 3) * 8
            tile[bi, id_w] = (tile[bi, id_w] & ~np.uint32(0xFF << sh)) | np.uint32(r_idx << sh)
        for r_idx in chosen_rows[4:].tolist():
            c112_vals[bi, r_idx] = 1.0
        for r_idx in range(34):
            u16 = int(_f32_to_bf16_u16(np.float32(c112_vals[bi, r_idx])))
            sh = 16 if (r_idx & 1) else 0
            tile[bi, 256 + 104 + (r_idx >> 1)] |= np.uint32(u16 << sh)

    meta_f32 = rng.uniform(-0.5, 1.2, size=(b, TOK_META_ROWS, 128)).astype(np.float32)
    # Put clean binary/threshold values on key seat & match columns.
    meta_f32[:, 0, 4] = rng.choice([0.0, 1.0], size=(b,)).astype(np.float32)
    meta_f32[:, 1:4, 26] = rng.choice([0.0, 1.0], size=(b, 3)).astype(np.float32)
    meta_f32[:, 1:4, 33] = rng.choice([0.0, 0.25, 0.5, 0.75], size=(b, 3)).astype(np.float32)
    meta_f32[:, 4, 1] = rng.choice([0.0, 1.0], size=(b,)).astype(np.float32)
    meta_f32[:, 4, 2] = rng.choice([0.0, 1.0], size=(b,)).astype(np.float32)
    meta_f32[:, 4, 9] = rng.choice([0.0, 1.0], size=(b,)).astype(np.float32)
    meta_f32[:, 4, 10] = rng.choice([0.0, 1.0], size=(b,)).astype(np.float32)
    meta_f32[:, 4, 89] = rng.uniform(0.0, 1.0, size=(b,)).astype(np.float32)
    meta_f32[:, 4, 114:117] = rng.choice([0.0, 1.0], size=(b, 3)).astype(np.float32)
    # Clean suit-discard & meld-suit columns for S3 permutation tests.
    meta_f32[:, 0:4, 45:48] = rng.uniform(0.0, 1.0, size=(b, 4, 3)).astype(np.float32)
    for k_c, s_c in ((65, 66), (71, 72), (77, 78), (83, 84)):
        present = rng.choice([0.0, 1.0], size=(b, 4)).astype(np.float32)
        meta_f32[:, 0:4, k_c] = present
        suits = rng.integers(0, 4, size=(b, 4)).astype(np.float32) / np.float32(3.0)
        meta_f32[:, 0:4, s_c] = np.where(present > 0.0, suits, np.float32(0.0))

    meta_u16 = _f32_to_bf16_u16(meta_f32)
    tok_unpacked = unpack_tok_pub_packed_jax(jnp.asarray(tile), jnp.asarray(meta_u16))
    return tile, meta_u16, tok_unpacked


def _make_tiny_model_cfgs(wire_version: int = 6) -> tuple[V72ModelConfig, V72ModelConfig]:
    actor_cfg = V72ModelConfig(
        preset="tiny_test",
        width=128,
        depth=2,
        heads=2,
        ff_dim=256,
        is_priv_qcritic=False,
        enable_event_gru=False,
        enable_attn_res=False,
        enable_graph_bias=True,
        wire_version=wire_version,
    )
    privq_cfg = V72ModelConfig(
        preset="tiny_test",
        width=128,
        depth=2,
        heads=2,
        ff_dim=256,
        is_priv_qcritic=True,
        enable_event_gru=False,
        enable_attn_res=False,
        enable_graph_bias=True,
        wire_version=wire_version,
    )
    return actor_cfg, privq_cfg


def _assert_raises(exc_type: type[BaseException], match: str, fn: Any) -> None:
    try:
        fn()
    except exc_type as exc:
        assert match in str(exc), f"Expected {match!r} in {str(exc)!r}"
        return
    raise AssertionError(f"Expected {exc_type.__name__} matching {match!r}")


def test_config_and_pool_validation() -> None:
    """`packed_tok_pub=True` allows wire 6/8, rejects wire 7, guards cold paths, and passes kwarg cleanly."""
    cfg_v6 = V72RlConfig(wire_version=WIRE_VERSION_V72, packed_tok_pub=True)
    cfg_v8 = V72RlConfig(wire_version=WIRE_VERSION_V8, packed_tok_pub=True)
    assert cfg_v6.packed_tok_pub is True
    assert cfg_v8.packed_tok_pub is True

    _assert_raises(
        ValueError,
        "wire_version in",
        lambda: V72RlConfig(wire_version=WIRE_VERSION_V73, packed_tok_pub=True),
    )
    _assert_raises(
        ValueError,
        "frozen league",
        lambda: V72RlConfig(
            wire_version=WIRE_VERSION_V72, packed_tok_pub=True, frozen_league_frac=0.25
        ),
    )
    _assert_raises(
        ValueError,
        "frozen league",
        lambda: V72RlConfig(
            wire_version=WIRE_VERSION_V72,
            packed_tok_pub=True,
            league_table_mix=(0.50, 0.25, 0.15, 0.10),
        ),
    )

    actor_cfg, privq_cfg = _make_tiny_model_cfgs(wire_version=WIRE_VERSION_V72)
    # Bypass V72RlConfig.__post_init__ via object.__setattr__ to verify Hydra3TpuTrainer.__init__ guard too.
    bad_league_cfg = V72RlConfig(batch_per_cohort=4, num_cohorts=1, horizon=4, packed_tok_pub=True)
    object.__setattr__(bad_league_cfg, "frozen_league_frac", 0.25)
    _assert_raises(
        ValueError,
        "frozen league",
        lambda: Hydra3TpuTrainer(
            actor_cfg, privq_cfg, bad_league_cfg, pack_steps=2, auto_warmup_compile=False
        ),
    )
    ok_pk_cfg = V72RlConfig(batch_per_cohort=4, num_cohorts=1, horizon=4, packed_tok_pub=True)
    tr_ok_pk = Hydra3TpuTrainer(
        actor_cfg, privq_cfg, ok_pk_cfg, pack_steps=2, auto_warmup_compile=False
    )
    ap_w = init_model_params(actor_cfg, seed=1)
    qp_w = init_model_params(privq_cfg, seed=2)
    st_w = make_initial_train_state(ap_w, qp_w, actor_cfg, privq_cfg, seed=3)
    _assert_raises(
        ValueError,
        "league",
        lambda: tr_ok_pk.warmup_compile(st_w, league_opp=st_w.actor, force_on_cpu=True),
    )
    _assert_raises(
        ValueError,
        "fork_max_count",
        lambda: Hydra3TpuTrainer(
            actor_cfg,
            privq_cfg,
            V72RlConfig(
                batch_per_cohort=4,
                num_cohorts=1,
                horizon=4,
                packed_tok_pub=True,
                fork_max_count=16,
            ),
            pack_steps=2,
            auto_warmup_compile=False,
        ),
    )
    _assert_raises(
        ValueError,
        "imag_deal_m",
        lambda: Hydra3TpuTrainer(
            actor_cfg,
            privq_cfg,
            V72RlConfig(
                batch_per_cohort=4,
                num_cohorts=1,
                horizon=4,
                packed_tok_pub=True,
                aivat_in_rl=True,
                imag_deal_m=4,
            ),
            pack_steps=2,
            auto_warmup_compile=False,
        ),
    )

    captured: list[dict[str, Any]] = []

    class _FakePool:
        def __init__(
            self,
            *args: Any,
            privq_factorization_a: bool = False,
            crn_group: int = 1,
            fork_per_seat_draw_queues: bool = True,
            enable_aivat_vr2: bool = False,
            wire_version: int = 6,
            packed_tok_pub: bool = False,
        ) -> None:
            del args
            captured.append(
                {
                    "privq_factorization_a": privq_factorization_a,
                    "crn_group": crn_group,
                    "fork_per_seat_draw_queues": fork_per_seat_draw_queues,
                    "enable_aivat_vr2": enable_aivat_vr2,
                    "wire_version": wire_version,
                    "packed_tok_pub": packed_tok_pub,
                }
            )

    create_mahcu_tpu_pool(_FakePool, "/tmp/t", 64, 2, 4, 1, 0, 16, packed_tok_pub=False)
    create_mahcu_tpu_pool(_FakePool, "/tmp/t", 64, 2, 4, 1, 0, 16, packed_tok_pub=True)
    assert captured[0]["packed_tok_pub"] is False
    assert captured[1]["packed_tok_pub"] is True

    class _LegacyPool:
        def __init__(
            self,
            *args: Any,
            privq_factorization_a: bool = False,
            crn_group: int = 1,
            wire_version: int = 6,
        ) -> None:
            del args, privq_factorization_a, crn_group, wire_version

    # Legacy pool works seamlessly when packed_tok_pub=False and raises clearly when True.
    create_mahcu_tpu_pool(_LegacyPool, "/tmp/t", 64, 2, 4, 1, 0, 16, packed_tok_pub=False)
    _assert_raises(
        RuntimeError,
        "packed_tok_pub",
        lambda: create_mahcu_tpu_pool(
            _LegacyPool, "/tmp/t", 64, 2, 4, 1, 0, 16, packed_tok_pub=True
        ),
    )


def _check_raw1_split_bounds_and_lean_slices_packed(wire_version: int) -> None:
    """Verify 7.8x smaller BF16 token prefix + intact lean b1/b2 strip + seat preservation (v6 & v8)."""
    bc = 128
    sl_unpacked = _make_raw_k_slices(1, bc, wire_version=wire_version, packed_tok_pub=False)
    sl_packed = _make_raw_k_slices(1, bc, wire_version=wire_version, packed_tok_pub=True)

    ok_u, _, n_tok_bf_u, _, _, s_tail_u = _flat_raw_k_split_bounds(sl_unpacked, bc)
    ok_p, s_meta_p, n_meta_bf_p, s_priv_p, n_priv_bf_p, s_tail_p = _flat_raw_k_split_bounds(
        sl_packed, bc
    )
    assert ok_u and ok_p
    assert n_tok_bf_u == bc * 39 * 128
    assert n_meta_bf_p == bc * TOK_META_ROWS * 128
    assert abs((n_tok_bf_u / n_meta_bf_p) - 7.8) < 1e-12
    assert s_meta_p == 0
    assert s_priv_p >= _flat_slice_span(sl_packed, "tok_meta_u16")
    assert n_priv_bf_p == bc * 39 * PRIV_EXTRA_COLS
    assert s_tail_p < s_tail_u
    assert _flat_slice_start(sl_packed, "tok_tile_u32") == s_tail_p

    can_lean, lean, lean_end, orig_seat_s, lean_seat_s, seat_span = _make_lean_raw1_slices(
        sl_packed, bc
    )
    assert can_lean is True
    assert lean["packed_tok_pub"] is True
    assert lean_end <= orig_seat_s
    assert lean_seat_s >= s_tail_p
    assert seat_span == bc
    saved_bytes = (_flat_total_words(sl_packed) - lean_end) * 4
    assert saved_bytes == bc * (37 + 6 + 6) * 4  # Exact 196 B/lane stripped!

    # Populate a raw1 slab, relocate actor_seat as host does, and verify unpack parity!
    raw_u32 = np.zeros((_flat_total_words(sl_packed),), dtype=np.uint32)
    tile_np, meta_u16, _ = _make_synthetic_packed_batch(bc, seed=70 + wire_version)
    s_m = _flat_slice_start(lean, "tok_meta_u16")
    raw_u32[s_m : s_m + (bc * TOK_META_ROWS * 128) // 2] = meta_u16.view(np.uint32).reshape(-1)
    s_t = _flat_slice_start(lean, "tok_tile_u32")
    raw_u32[s_t : s_t + bc * TOK_TILE_U32_COLS] = tile_np.reshape(-1)
    seats_np = np.arange(bc, dtype=np.int32) & 3
    raw_u32[orig_seat_s : orig_seat_s + bc] = seats_np.view(np.uint32)
    # Non-overlapping lean seat relocation leaves orig_seat_s intact while populating lean_seat_s.
    np.copyto(raw_u32[lean_seat_s:lean_end], raw_u32[orig_seat_s : orig_seat_s + seat_span])
    assert np.array_equal(raw_u32[orig_seat_s : orig_seat_s + bc].view(np.int32), seats_np)

    bf16_d = jnp.asarray(raw_u32[:s_tail_p].view(np.dtype(jnp.bfloat16)))
    tail_d = jnp.asarray(raw_u32[s_tail_p:lean_end])
    out_tile, out_meta, _, _, _, _ = _unpack_flat_raw1_actor_packed_split_bf16(
        bf16_d, tail_d, bc, lean, wire_version=wire_version
    )
    assert np.array_equal(np.asarray(out_tile), tile_np)
    assert np.array_equal(np.asarray(jax.lax.bitcast_convert_type(out_meta, jnp.uint16)), meta_u16)


def test_raw1_split_bounds_and_lean_slices_packed() -> None:
    """Verify v6 and v8 packed `raw1_slices` split bounds, 7.8x BF16 shrink, and lean b1/b2 strip."""
    for wv in (WIRE_VERSION_V72, WIRE_VERSION_V8):
        _check_raw1_split_bounds_and_lean_slices_packed(wv)


def test_helper_readers_0ulp_parity() -> None:
    """0-ULP exact parity for stamp_delta_u4, OTB, CertTop, q_beh commit gate, and single_interv."""
    b = 24
    tile_np, meta_u16, tok_bf16 = _make_synthetic_packed_batch(b, seed=2026)
    tile_j = jnp.asarray(tile_np, dtype=jnp.uint32)
    meta_bf16 = jax.lax.bitcast_convert_type(jnp.asarray(meta_u16, dtype=jnp.uint16), jnp.bfloat16)

    # 1. stamp_delta_u4 (NumPy u16 in-place + JAX bf16)
    rng = np.random.default_rng(7)
    du4_f32 = rng.uniform(-0.5, 0.5, size=(b, 4)).astype(np.float32)
    du4_u16 = _f32_to_bf16_u16(du4_f32)
    tok_np_u16 = np.asarray(jax.lax.bitcast_convert_type(tok_bf16, jnp.uint16)).copy()
    meta_np_u16 = meta_u16.copy()
    stamp_delta_u4(tok_np_u16, du4_u16)
    stamp_delta_u4(meta_np_u16, du4_u16)
    assert np.array_equal(tok_np_u16[:, 38, 91:95], meta_np_u16[:, 4, 91:95])
    tok_j_stamped = stamp_delta_u4(tok_bf16, jnp.asarray(du4_f32))
    meta_j_stamped = stamp_delta_u4(meta_bf16, jnp.asarray(du4_f32))
    assert np.array_equal(
        np.asarray(jax.lax.bitcast_convert_type(tok_j_stamped[:, 38, 91:95], jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(meta_j_stamped[:, 4, 91:95], jnp.uint16)),
    )

    # Construct rich dense [B, 32, 16] action descriptors covering ALL gate categories:
    # - Win (Ron/Tsumo kind 9/10) + NonWin -> CertBottom suicide-win gate & CertTop mask
    # - Call (Chi/Pon/Daiminkan kind 4..6) + Pass (kind 0) -> Cat 1
    # - Matched Riichi (kind 3, decl=1) + Dama (kind 1/2, decl=0, same face/red/from_draw) -> Cat 0
    # - Discards under opp threat (genbutsu vs non-genbutsu best_shanten) -> Cat 2
    # - Kan (kind 7/8) + Discard -> Cat 3
    desc = np.zeros((b, 32, 16), dtype=np.int8)
    lc = np.full((b,), 8, dtype=np.int32)
    for bi in range(b):
        mode = bi % 5
        if mode == 0:
            # CertBottom / CertTop win + pass
            desc[bi, 0, 1] = 9
            desc[bi, 0, 3] = 5
            desc[bi, 1, 1] = 0
            desc[bi, 2, 1] = 1
            desc[bi, 2, 3] = 10
            lc[bi] = 3
        elif mode == 1:
            # Matched Riichi vs Dama on faces 0..3
            for k in range(4):
                f = (bi + k) % 34
                desc[bi, 2 * k, 1] = 1
                desc[bi, 2 * k, 3] = f
                desc[bi, 2 * k, 4] = 0
                desc[bi, 2 * k, 5] = 0
                desc[bi, 2 * k, 6] = 0
                desc[bi, 2 * k + 1, 1] = 3
                desc[bi, 2 * k + 1, 3] = f
                desc[bi, 2 * k + 1, 4] = 0
                desc[bi, 2 * k + 1, 5] = 0
                desc[bi, 2 * k + 1, 6] = 1
        elif mode == 2:
            # Call vs Pass
            desc[bi, 0, 1] = 0
            desc[bi, 1, 1] = 4
            desc[bi, 1, 3] = 3
            desc[bi, 2, 1] = 5
            desc[bi, 2, 3] = 12
            lc[bi] = 3
        elif mode == 3:
            # Push vs Retreat discards (all 8 legal faces span 0..33 including 32..33!)
            for k in range(8):
                f = (bi * 3 + k * 4) % 34
                desc[bi, k, 1] = 1 if (k % 2 == 0) else 2
                desc[bi, k, 3] = f
                desc[bi, k, 6] = 0
        else:
            # Kan vs Decline
            desc[bi, 0, 1] = 7
            desc[bi, 0, 3] = 32
            desc[bi, 1, 1] = 1
            desc[bi, 1, 3] = 33
            lc[bi] = 2

    desc_j = jnp.asarray(desc)
    lc_j = jnp.asarray(lc)
    logits_j = jnp.asarray(rng.normal(0.0, 1.0, size=(b, 32)).astype(np.float32))
    valid_bk = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_j[:, None]
    old_lp_j = jnp.where(
        valid_bk,
        jax.nn.log_softmax(jnp.where(valid_bk, logits_j, -1.0e30), axis=-1),
        -1.0e30,
    )
    pi0_j = jnp.where(valid_bk, jnp.exp(old_lp_j), 0.0)
    hero_j = jnp.ones((b,), dtype=jnp.bool_)

    # 2. _extract_cert_top_mask (0-ULP exact!)
    ct_unp = _extract_cert_top_mask(None, desc_j, lc_j, tok_bf16)
    ct_pk = _extract_cert_top_mask(None, desc_j, lc_j, meta_bf16)
    assert np.array_equal(np.asarray(ct_unp), np.asarray(ct_pk))

    # 3. _build_otb_phi_state_tb (0-ULP exact!)
    q_priv_tb = jnp.asarray(rng.normal(0.0, 0.5, size=(2, b // 2, 32)).astype(np.float32))
    v_st_tb = jnp.asarray(rng.normal(0.0, 0.5, size=(2, b // 2)).astype(np.float32))
    phi_unp = _build_otb_phi_state_tb(
        tok_bf16.reshape(2, b // 2, 39, 128),
        desc_j.reshape(2, b // 2, 32, 16),
        lc_j.reshape(2, b // 2),
        old_lp_j.reshape(2, b // 2, 32),
        q_priv_tb,
        v_st_tb,
        jnp.ones((4,), dtype=jnp.float32),
    )
    phi_pk = _build_otb_phi_state_tb(
        meta_bf16.reshape(2, b // 2, TOK_META_ROWS, 128),
        desc_j.reshape(2, b // 2, 32, 16),
        lc_j.reshape(2, b // 2),
        old_lp_j.reshape(2, b // 2, 32),
        q_priv_tb,
        v_st_tb,
        jnp.ones((4,), dtype=jnp.float32),
    )
    assert np.array_equal(np.asarray(phi_unp), np.asarray(phi_pk))

    # 4. build_commitment_gate_q_beh_bk (0-ULP exact!)
    q_unp, p_unp = build_commitment_gate_q_beh_bk(
        old_lp_j, lc_j, desc_j, tok_bf16, 0.15, hero_mask=hero_j
    )
    q_pk, p_pk = build_commitment_gate_q_beh_bk(
        old_lp_j, lc_j, desc_j, None, 0.15, hero_mask=hero_j, tokens_packed=(tile_j, meta_bf16)
    )
    assert np.array_equal(np.asarray(q_unp), np.asarray(q_pk))
    assert np.array_equal(np.asarray(p_unp), np.asarray(p_pk))

    # 5. detect_semantic_gates_dense_bk + sample_single_intervention_dense_bk (0-ULP exact!)
    for push_late in (False, True):
        si_cfg = SingleIntervConfig(push_require_south_or_oorasu=push_late)
        g_u, c_u, e_u = detect_semantic_gates_dense_bk(
            pi0_j, valid_bk, desc_j, tok_bf16, si_cfg, logp_bk=old_lp_j
        )
        g_p, c_p, e_p = detect_semantic_gates_dense_bk(
            pi0_j,
            valid_bk,
            desc_j,
            None,
            si_cfg,
            logp_bk=old_lp_j,
            tokens_packed=(tile_j, meta_bf16),
        )
        assert np.array_equal(np.asarray(g_u), np.asarray(g_p))
        assert np.array_equal(np.asarray(c_u), np.asarray(c_p))
        assert np.array_equal(np.asarray(e_u), np.asarray(e_p))

        st0 = init_table_exploration_state(b)
        rk = jax.random.key(99 + int(push_late))
        r_u = sample_single_intervention_dense_bk(
            rk, old_lp_j, valid_bk, desc_j, tok_bf16, st0, si_cfg
        )
        r_p = sample_single_intervention_dense_bk(
            rk,
            old_lp_j,
            valid_bk,
            desc_j,
            None,
            st0,
            si_cfg,
            tokens_packed=(tile_j, meta_bf16),
        )
        assert np.array_equal(np.asarray(r_u.chosen_local), np.asarray(r_p.chosen_local))
        assert np.array_equal(np.asarray(r_u.gate_g01_u8), np.asarray(r_p.gate_g01_u8))
        assert np.array_equal(np.asarray(r_u.log_d_after), np.asarray(r_p.log_d_after))


def test_forward_and_actor_critic_mb_step_parity(tmp_path: Path | None = None) -> None:
    """Verify packed vs unpacked parity across forward_model, raw1 rollout/pipe, actor_mb_step, critic_mb_step, S3 replay, and TV ring."""
    actor_cfg, privq_cfg = _make_tiny_model_cfgs(wire_version=WIRE_VERSION_V72)
    bc = 4
    n_cohorts = 1
    horizon = 4
    pack_steps = 2
    b_micro = pack_steps * bc  # 8
    n_grp = (n_cohorts * horizon) // pack_steps  # 2
    max_ev = default_max_events_for_wire(WIRE_VERSION_V72)

    base_rl_kw: dict[str, Any] = {
        "gens": 4,
        "batch_per_cohort": bc,
        "num_cohorts": n_cohorts,
        "horizon": horizon,
        "ppo_epochs": 1,
        "num_minibatches": 1,
        "use_muon": False,
        "opt_mode": "adamw",
        "use_q_boost": False,
        "alpha_q_start": 0.0,
        "alpha_q_end": 0.0,
        "b1_weight": 0.0,
        "b2_weight": 0.0,
        "kl_ema_beta": 0.01,
        "q_rk4_weight": 0.0,
        "q_mse_weight": 0.0,
        "rank4_weight": 1.0,
        "hlgauss_weight": 0.15,
        "s3_privq_replay": True,
        "critic_replay_gens": 2,
        "tv_critic_slots": 0,
    }
    rl_unp = V72RlConfig(**base_rl_kw, packed_tok_pub=False)
    rl_pk = V72RlConfig(**base_rl_kw, packed_tok_pub=True)

    ap = init_model_params(actor_cfg, seed=11)
    qp = init_model_params(privq_cfg, seed=22)
    state_unp = make_initial_train_state(
        ap, qp, actor_cfg, privq_cfg, seed=33, use_muon=False, opt_mode="adamw"
    )
    state_pk = make_initial_train_state(
        ap, qp, actor_cfg, privq_cfg, seed=33, use_muon=False, opt_mode="adamw"
    )

    tr_unp = Hydra3TpuTrainer(
        actor_cfg, privq_cfg, rl_unp, pack_steps=pack_steps, auto_warmup_compile=False
    )
    tr_pk = Hydra3TpuTrainer(
        actor_cfg, privq_cfg, rl_pk, pack_steps=pack_steps, auto_warmup_compile=False
    )

    n_tot = n_grp * b_micro
    tile_np, meta_u16, tok_bf16 = _make_synthetic_packed_batch(n_tot, seed=555)
    tile_all = jnp.asarray(tile_np, dtype=jnp.uint32).reshape(n_grp, b_micro, TOK_TILE_U32_COLS)
    meta_all = jax.lax.bitcast_convert_type(
        jnp.asarray(meta_u16, dtype=jnp.uint16), jnp.bfloat16
    ).reshape(n_grp, b_micro, TOK_META_ROWS, 128)
    tok_all = tok_bf16.reshape(n_grp, b_micro, 39, PUBLIC_WIRE_WIDTH)

    rng = np.random.default_rng(77)
    priv_all = jnp.asarray(
        rng.normal(0.0, 0.3, size=(n_grp, b_micro, 39, PRIV_EXTRA_COLS)), dtype=jnp.bfloat16
    )
    ev_all = jnp.zeros((n_grp, b_micro, max_ev), dtype=jnp.uint32)
    el_all = jnp.zeros((n_grp, b_micro), dtype=jnp.int32)
    desc_np = np.zeros((n_grp, b_micro, 32, 16), dtype=np.int8)
    for g in range(n_grp):
        for i in range(b_micro):
            for k in range(6):
                desc_np[g, i, k, 0] = k
                desc_np[g, i, k, 1] = 1
                desc_np[g, i, k, 3] = (i + k) % 34
    desc_all = jnp.asarray(desc_np, dtype=jnp.int8)
    lc_all = jnp.full((n_grp, b_micro), 6, dtype=jnp.int32)
    seat_all = jnp.asarray(rng.integers(0, 4, size=(n_grp, b_micro), dtype=np.int32))
    dummy_b1 = jnp.zeros((n_grp, 1, 1, 1), dtype=jnp.uint8)
    dummy_b2 = jnp.zeros((n_grp, 1, 1, 1), dtype=jnp.uint32)

    # 1. forward_model 0-ULP parity
    fwd_u = forward_model(
        state_unp.actor,
        actor_cfg,
        tok_all[0],
        events_u32=ev_all[0],
        event_lens=el_all[0],
        desc_bk=desc_all[0],
        legal_counts=lc_all[0],
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    fwd_p = forward_model(
        state_pk.actor,
        actor_cfg,
        None,
        tokens_packed=(tile_all[0], meta_all[0]),
        events_u32=ev_all[0],
        event_lens=el_all[0],
        desc_bk=desc_all[0],
        legal_counts=lc_all[0],
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    assert fwd_u.action_logits is not None and fwd_p.action_logits is not None
    assert float(jnp.max(jnp.abs(fwd_u.action_logits - fwd_p.action_logits))) == 0.0

    # 2. raw1_selfplay rollout + stack_and_pack + pipe_privq + pipe_actor parity
    sl_u = _make_raw_k_slices(1, bc, wire_version=WIRE_VERSION_V72, packed_tok_pub=False)
    sl_p = _make_raw_k_slices(1, bc, wire_version=WIRE_VERSION_V72, packed_tok_pub=True)
    _, sl_u_lean, _, _, _, _ = _make_lean_raw1_slices(sl_u, bc)
    _, sl_p_lean, _, _, _, _ = _make_lean_raw1_slices(sl_p, bc)
    _, s_tok_u, _, s_priv_u, _, s_tail_u = _flat_raw_k_split_bounds(sl_u_lean, bc)
    _, s_meta_p, _, s_priv_p, _, s_tail_p = _flat_raw_k_split_bounds(sl_p_lean, bc)

    def _fill_step_bufs(step_idx: int) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        g_i, off_i = divmod(step_idx * bc, b_micro)
        u_arr = np.zeros((_flat_total_words(sl_u_lean),), dtype=np.uint32)
        p_arr = np.zeros((_flat_total_words(sl_p_lean),), dtype=np.uint32)
        tok_s = np.asarray(
            jax.lax.bitcast_convert_type(tok_all[g_i, off_i : off_i + bc], jnp.uint16)
        )
        tile_s = np.asarray(tile_all[g_i, off_i : off_i + bc], dtype=np.uint32)
        meta_s = np.asarray(
            jax.lax.bitcast_convert_type(meta_all[g_i, off_i : off_i + bc], jnp.uint16)
        )
        priv_s = np.asarray(
            jax.lax.bitcast_convert_type(priv_all[g_i, off_i : off_i + bc], jnp.uint16)
        )
        desc_s = np.asarray(desc_all[g_i, off_i : off_i + bc], dtype=np.int8)
        lc_s = np.asarray(lc_all[g_i, off_i : off_i + bc], dtype=np.int32)
        seat_s = np.asarray(seat_all[g_i, off_i : off_i + bc], dtype=np.int32)

        u_arr[s_tok_u : s_tok_u + (bc * 39 * 128) // 2] = tok_s.view(np.uint32).reshape(-1)
        u_arr[s_priv_u : s_priv_u + (bc * 39 * PRIV_EXTRA_COLS) // 2] = priv_s.view(
            np.uint32
        ).reshape(-1)
        p_arr[s_meta_p : s_meta_p + (bc * TOK_META_ROWS * 128) // 2] = meta_s.view(
            np.uint32
        ).reshape(-1)
        p_arr[s_priv_p : s_priv_p + (bc * 39 * PRIV_EXTRA_COLS) // 2] = priv_s.view(
            np.uint32
        ).reshape(-1)
        s_t_p = _flat_slice_start(sl_p_lean, "tok_tile_u32")
        p_arr[s_t_p : s_t_p + bc * TOK_TILE_U32_COLS] = tile_s.reshape(-1)

        for arr, sl in ((u_arr, sl_u_lean), (p_arr, sl_p_lean)):
            s_d = _flat_slice_start(sl, "desc_bk")
            arr[s_d : s_d + (bc * 32 * 16) // 4] = desc_s.view(np.uint32).reshape(-1)
            s_l = _flat_slice_start(sl, "legal_counts")
            arr[s_l : s_l + bc] = lc_s.view(np.uint32)
            s_a = _flat_slice_start(sl, "actor_seat")
            arr[s_a : s_a + bc] = seat_s.view(np.uint32)

        bf_dt = np.dtype(jnp.bfloat16)
        return (
            jnp.asarray(u_arr[:s_tail_u].view(bf_dt)),
            jnp.asarray(u_arr[s_tail_u:]),
            jnp.asarray(p_arr[:s_tail_p].view(bf_dt)),
            jnp.asarray(p_arr[s_tail_p:]),
        )

    steps = [_fill_step_bufs(s) for s in range(n_cohorts * horizon)]
    a_inf = pack_rollout_infer_params(state_unp.actor, actor_cfg)
    ro_u = tr_unp._get_rollout_step_selfplay_raw1_fn(sl_u_lean)
    ro_p = tr_pk._get_rollout_step_selfplay_raw1_fn(sl_p_lean)
    rk_raw = jax.random.key_data(jax.random.key(99))
    _, ch_u0, lp_u0 = ro_u(a_inf, steps[0][0], steps[0][1], rk_raw, jnp.float32(1.0))
    _, ch_p0, lp_p0 = ro_p(a_inf, steps[0][2], steps[0][3], rk_raw, jnp.float32(1.0))
    assert np.array_equal(np.asarray(ch_u0), np.asarray(ch_p0))
    assert float(jnp.max(jnp.abs(lp_u0 - lp_p0))) == 0.0

    pq_pipe_u = tr_unp._get_pipe_privq_group_fn(
        "raw1_selfplay", slices=sl_u_lean, k_pipe=pack_steps
    )
    pq_pipe_p = tr_pk._get_pipe_privq_group_fn("raw1_selfplay", slices=sl_p_lean, k_pipe=pack_steps)
    v_u = pq_pipe_u(
        state_unp.privq_ema,
        tuple(s[0] for s in steps[:pack_steps]),
        tuple(s[1] for s in steps[:pack_steps]),
        None,
    )
    v_p = pq_pipe_p(
        state_pk.privq_ema,
        tuple(s[2] for s in steps[:pack_steps]),
        tuple(s[3] for s in steps[:pack_steps]),
        None,
    )
    assert float(jnp.max(jnp.abs(v_u - v_p))) == 0.0

    ae_pipe_u = tr_unp._get_pipe_actor_ema_group_fn(
        "raw1_selfplay", slices=sl_u_lean, k_pipe=pack_steps
    )
    ae_pipe_p = tr_pk._get_pipe_actor_ema_group_fn(
        "raw1_selfplay", slices=sl_p_lean, k_pipe=pack_steps
    )
    ones_bm = jnp.ones((b_micro,), dtype=jnp.bool_)
    ema_u = ae_pipe_u(
        state_unp.actor_ema,
        tuple(s[0] for s in steps[:pack_steps]),
        tuple(s[1] for s in steps[:pack_steps]),
        ones_bm,
    )
    ema_p = ae_pipe_p(
        state_pk.actor_ema,
        tuple(s[2] for s in steps[:pack_steps]),
        tuple(s[3] for s in steps[:pack_steps]),
        ones_bm,
    )
    assert float(jnp.max(jnp.abs(ema_u - ema_p))) == 0.0

    pack_p = tr_pk._get_stack_and_pack_raw1_selfplay_fn(sl_p_lean)
    pkts_packed, _, _, _ = pack_p(
        tuple(s[2] for s in steps),
        tuple(s[3] for s in steps),
        tuple(jnp.zeros((bc,), dtype=jnp.int32) for _ in steps),
        tuple(jnp.zeros((bc, 32), dtype=jnp.float32) for _ in steps),
    )
    assert pkts_packed.tok_pub_bf16 is None
    assert pkts_packed.tok_tile_u32 is not None and pkts_packed.tok_meta_bf16 is not None
    assert pkts_packed.tok_tile_u32.shape == (n_grp, b_micro, TOK_TILE_U32_COLS)
    assert pkts_packed.tok_meta_bf16.shape == (n_grp, b_micro, TOK_META_ROWS, 128)

    # 3. actor_mb_step gradient & loss/kl_ema parity
    pkts_unp = PackedRolloutGroup(
        tok_pub_bf16=tok_all,
        priv_extra_bf16=priv_all,
        events_u32=ev_all,
        event_lens=el_all,
        desc_bk=desc_all,
        legal_counts=lc_all,
        b1_cd1_u8=dummy_b1,
        b2_wait_u32=dummy_b2,
        b2_danger_u32=dummy_b2,
        actor_seat=seat_all,
    )
    pkts_pk = PackedRolloutGroup(
        tok_pub_bf16=None,
        priv_extra_bf16=priv_all,
        events_u32=ev_all,
        event_lens=el_all,
        desc_bk=desc_all,
        legal_counts=lc_all,
        b1_cd1_u8=dummy_b1,
        b2_wait_u32=dummy_b2,
        b2_danger_u32=dummy_b2,
        actor_seat=seat_all,
        tok_tile_u32=tile_all,
        tok_meta_bf16=meta_all,
    )

    ch_all = jnp.asarray(rng.integers(0, 6, size=(n_grp, b_micro), dtype=np.int32))
    old_logits = jnp.asarray(rng.normal(0.0, 0.5, size=(n_grp, b_micro, 32)).astype(np.float32))
    v_bk_all = jnp.arange(32, dtype=jnp.int32)[None, None, :] < lc_all[:, :, None]
    old_lp_all = jnp.where(
        v_bk_all,
        jax.nn.log_softmax(jnp.where(v_bk_all, old_logits, -1.0e30), axis=-1),
        -1.0e30,
    )
    ema_logits = jnp.asarray(rng.normal(0.0, 0.5, size=(n_grp, b_micro, 32)).astype(np.float32))
    ema_lp_all = jnp.where(
        v_bk_all,
        jax.nn.log_softmax(jnp.where(v_bk_all, ema_logits, -1.0e30), axis=-1),
        -1.0e30,
    )
    q_all = jnp.zeros((n_grp, b_micro, 32), dtype=jnp.float32)
    hero_all = jnp.ones((n_grp, b_micro), dtype=jnp.bool_)
    adv_all = jnp.asarray(rng.normal(0.0, 1.0, size=(n_grp, b_micro)).astype(np.float32))
    rk4_all = jax.nn.softmax(
        jnp.asarray(rng.normal(0.0, 0.5, size=(n_grp, b_micro, 4, 4)).astype(np.float32)),
        axis=-1,
    )
    hlg_all = jnp.asarray(rng.normal(0.0, 5000.0, size=(n_grp, b_micro)).astype(np.float32))
    hlgm_all = jnp.ones((n_grp, b_micro), dtype=jnp.float32)
    mb_idx = jnp.arange(n_grp, dtype=jnp.int32)

    a_new_u, _, aux_u, gn_u, _, _, nf_u = tr_unp._actor_mb_step(
        jax.tree.map(jnp.copy, state_unp.actor),
        jax.tree.map(jnp.copy, state_unp.actor_opt),
        pkts_unp,
        ch_all,
        old_lp_all,
        ema_lp_all,
        q_all,
        hero_all,
        adv_all,
        rk4_all,
        hlg_all,
        hlgm_all,
        mb_idx,
        jnp.float32(0.0),
        jnp.float32(1.0),
        jnp.float32(0.0),
        jnp.float32(1.0e-3),
    )
    a_new_p, _, aux_p, gn_p, _, _, nf_p = tr_pk._actor_mb_step(
        jax.tree.map(jnp.copy, state_pk.actor),
        jax.tree.map(jnp.copy, state_pk.actor_opt),
        pkts_pk,
        ch_all,
        old_lp_all,
        ema_lp_all,
        q_all,
        hero_all,
        adv_all,
        rk4_all,
        hlg_all,
        hlgm_all,
        mb_idx,
        jnp.float32(0.0),
        jnp.float32(1.0),
        jnp.float32(0.0),
        jnp.float32(1.0e-3),
    )
    assert not bool(nf_u) and not bool(nf_p)
    assert abs(float(aux_u["loss_total"]) - float(aux_p["loss_total"])) < 1.0e-5
    assert abs(float(aux_u["loss_pg"]) - float(aux_p["loss_pg"])) < 1.0e-5
    assert abs(float(aux_u["kl_ema"]) - float(aux_p["kl_ema"])) < 1.0e-5
    assert abs(float(gn_u) - float(gn_p)) < 1.0e-5
    max_a_diff = max(float(jnp.max(jnp.abs(a_new_u[k] - a_new_p[k]))) for k in state_unp.actor)
    assert max_a_diff < 1.0e-5, f"actor_mb_step param diff {max_a_diff}"

    # 4. critic_mb_step + ContiguousCriticReplayRing + s3_privq_replay=True parity
    ch_desc_all = desc_all[:, :, 0, :]
    ret_all = jnp.asarray(rng.normal(0.0, 0.5, size=(n_grp, b_micro)).astype(np.float32))
    slab_u = CriticReplayGroup(
        tok_pub_bf16=tok_all,
        priv_extra_bf16=priv_all,
        events_u32=ev_all,
        event_lens=el_all,
        chosen_desc_i8=ch_desc_all,
        returns=ret_all,
        rank4_soft_tgt=rk4_all,
        hlgauss_tgt=hlg_all,
        hlgauss_mask=hlgm_all,
    )
    slab_p = CriticReplayGroup(
        tok_pub_bf16=None,
        priv_extra_bf16=priv_all,
        events_u32=ev_all,
        event_lens=el_all,
        chosen_desc_i8=ch_desc_all,
        returns=ret_all,
        rank4_soft_tgt=rk4_all,
        hlgauss_tgt=hlg_all,
        hlgauss_mask=hlgm_all,
        tok_tile_u32=tile_all,
        tok_meta_bf16=meta_all,
    )
    dev = jax.devices()[0]
    ring_u = ContiguousCriticReplayRing(2, n_grp)
    ring_p = ContiguousCriticReplayRing(2, n_grp)
    ring_u.push_generation_slab(slab_u, dev)
    ring_p.push_generation_slab(slab_p, dev)
    assert ring_p.slab is not None and ring_p.slab.tok_pub_bf16 is None
    assert ring_p.allocated_bytes < ring_u.allocated_bytes

    tv_k = jax.random.key(42)
    q_new_u, _, c_aux_u, _, cgn_u, _, _, cnf_u = tr_unp._critic_mb_step(
        jax.tree.map(jnp.copy, state_unp.privq),
        jax.tree.map(jnp.copy, state_unp.privq_opt),
        ring_u.slab,
        mb_idx,
        jnp.float32(1.0e-3),
        None,
        jnp.int32(1),
        jnp.bool_(False),
        tv_k,
        jnp.int32(0),
        jnp.float32(0.0),
        None,
        jnp.bool_(False),
    )
    q_new_p, _, c_aux_p, _, cgn_p, _, _, cnf_p = tr_pk._critic_mb_step(
        jax.tree.map(jnp.copy, state_pk.privq),
        jax.tree.map(jnp.copy, state_pk.privq_opt),
        ring_p.slab,
        mb_idx,
        jnp.float32(1.0e-3),
        None,
        jnp.int32(1),
        jnp.bool_(False),
        tv_k,
        jnp.int32(0),
        jnp.float32(0.0),
        None,
        jnp.bool_(False),
    )
    assert not bool(cnf_u) and not bool(cnf_p)
    assert abs(float(c_aux_u["loss_critic"]) - float(c_aux_p["loss_critic"])) < 1.0e-5
    assert abs(float(cgn_u) - float(cgn_p)) < 1.0e-5
    max_q_diff = max(float(jnp.max(jnp.abs(q_new_u[k] - q_new_p[k]))) for k in state_unp.privq)
    assert max_q_diff < 1.0e-5, f"critic_mb_step s3_privq_replay param diff {max_q_diff}"

    # 5. TerminalVerifiedRing packed capture, commit, save/load, sync, and tv_unif_eval parity
    u4_np = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)
    tv_u = TerminalVerifiedRing(
        1, 8, u4_np, capacity=256, unif_eval_cap=256, seed=5, use_cpp_bridge=False
    )
    tv_p = TerminalVerifiedRing(
        1,
        8,
        u4_np,
        capacity=256,
        unif_eval_cap=256,
        seed=5,
        use_cpp_bridge=False,
        packed_tok_pub=True,
    )
    idx_cap = np.arange(8, dtype=np.int32)
    priv_8 = np.asarray(jax.lax.bitcast_convert_type(priv_all[0], jnp.uint16))
    ev_8 = np.asarray(ev_all[0])
    el_8 = np.asarray(el_all[0])
    cd_8 = np.asarray(ch_desc_all[0])
    st_8 = np.asarray(seat_all[0], dtype=np.int8)
    tok_8 = np.asarray(jax.lax.bitcast_convert_type(tok_all[0], jnp.uint16))
    tv_u.store_captured_rows(0, idx_cap, tok_8, priv_8, ev_8, el_8, cd_8, st_8)
    tv_p.store_captured_rows(
        0, idx_cap, (tile_np[:8], meta_u16[:8]), priv_8, ev_8, el_8, cd_8, st_8
    )
    td = np.ones((8,), dtype=np.bool_)
    rk4_term = np.tile(np.array([[0, 1, 2, 3]], dtype=np.int32), (8, 1))
    assert tv_u.commit_terminals(0, td, rk4_term) == 8
    assert tv_p.commit_terminals(0, td, rk4_term) == 8
    assert tv_p.v_fill == tv_u.v_fill and tv_p.u_fill == tv_u.u_fill

    with tempfile.TemporaryDirectory() as td_str:
        npz_path = (tmp_path if tmp_path is not None else Path(td_str)) / "tv_packed.npz"
        tv_p.save_state_npz(npz_path)
        tv_p2 = TerminalVerifiedRing(
            1,
            8,
            u4_np,
            capacity=256,
            unif_eval_cap=256,
            seed=5,
            use_cpp_bridge=False,
            packed_tok_pub=True,
        )
        assert tv_p2.load_state_npz(npz_path) is True

        # API guards: capture_uniform_cpp_into (non-packed pool), capture_step, and empty cross-mode load_state_npz.
        _assert_raises(
            ValueError,
            "packed pool",
            lambda: tv_p.capture_uniform_cpp_into(None, 0, np.zeros((8,), dtype=np.int32)),
        )
        _assert_raises(
            ValueError,
            "capture_step",
            lambda: tv_p.capture_step(
                0,
                tok_8,
                priv_8,
                ev_8,
                el_8,
                cd_8,
                st_8,
                np.full((8,), 4, dtype=np.int32),
                np.zeros((8,), dtype=np.uint8),
                np.zeros((8,), dtype=np.uint8),
            ),
        )
        tv_cap_step = TerminalVerifiedRing(
            1,
            8,
            u4_np,
            capacity=256,
            unif_eval_cap=256,
            seed=9,
            c_tv=1.0,
            p_calib=1.0,
            use_cpp_bridge=False,
            packed_tok_pub=True,
        )
        tv_cap_step.capture_step(
            0,
            (tile_np[:8], meta_u16[:8]),
            priv_8,
            ev_8,
            el_8,
            cd_8,
            st_8,
            np.full((8,), 4, dtype=np.int32),
            np.zeros((8,), dtype=np.uint8),
            np.zeros((8,), dtype=np.uint8),
        )
        assert tv_cap_step.pending_count() == 8

        # Empty cross-mode load_state_npz must return False in BOTH directions.
        empty_pk = TerminalVerifiedRing(
            1,
            8,
            u4_np,
            capacity=256,
            unif_eval_cap=256,
            seed=1,
            use_cpp_bridge=False,
            packed_tok_pub=True,
        )
        empty_unp = TerminalVerifiedRing(
            1,
            8,
            u4_np,
            capacity=256,
            unif_eval_cap=256,
            seed=1,
            use_cpp_bridge=False,
            packed_tok_pub=False,
        )
        empty_pk_npz = (tmp_path if tmp_path is not None else Path(td_str)) / "empty_pk.npz"
        empty_unp_npz = (tmp_path if tmp_path is not None else Path(td_str)) / "empty_unp.npz"
        empty_pk.save_state_npz(empty_pk_npz)
        empty_unp.save_state_npz(empty_unp_npz)
        assert empty_unp.load_state_npz(empty_pk_npz) is False
        assert empty_pk.load_state_npz(empty_unp_npz) is False
        assert empty_pk.load_state_npz(empty_pk_npz) is True
        assert empty_unp.load_state_npz(empty_unp_npz) is True
    assert tv_p2.v_fill == tv_p.v_fill and tv_p2.u_fill == tv_p.u_fill
    ring_dev = tv_p2.sync_verified_to_device(dev)
    assert ring_dev[0].shape == (256, TOK_TILE_U32_COLS) and ring_dev[0].dtype == jnp.uint32
    assert ring_dev[1].shape == (256, TOK_META_ROWS, 128) and ring_dev[1].dtype == jnp.bfloat16

    ub_u = tv_u.sample_uniform_eval_batch_split(4, dev)
    ub_p = tv_p.sample_uniform_eval_batch_split(4, dev)
    ev_aux_u = tr_unp._tv_unif_eval(state_unp.privq_ema, *ub_u)
    ev_aux_p = tr_pk._tv_unif_eval(state_pk.privq_ema, (ub_p[0], ub_p[1]), *ub_p[2:])
    assert abs(float(ev_aux_u["tv_v_rk4_ce"]) - float(ev_aux_p["tv_v_rk4_ce"])) < 1.0e-5


def test_live_mahcu_tpu_pool_cross_track_parity() -> None:
    """Live `_mahcu_tpu_ext.MahCuTpuPool` Pure-V E2E packed vs unpacked 0-ULP parity + mismatch guards."""
    repo_root = Path(__file__).resolve().parents[2]
    build_tpu = repo_root / "build" / "hydra3-tpu"
    if build_tpu.is_dir() and str(build_tpu) not in sys.path:
        sys.path.insert(0, str(build_tpu))
    try:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
    except ImportError:
        print("[SKIP] _mahcu_tpu_ext not available in this Python environment")
        return

    tables_dir = repo_root / "mahcu" / "assets"
    if not tables_dir.is_dir():
        print(f"[SKIP] tables_dir missing: {tables_dir}")
        return

    bc = 64
    n_cohorts = 1
    horizon = 4
    pack_steps = 2
    b_micro = pack_steps * bc  # 128
    actor_cfg, privq_cfg = _make_tiny_model_cfgs(wire_version=WIRE_VERSION_V72)

    base_kw: dict[str, Any] = {
        "gens": 4,
        "batch_per_cohort": bc,
        "num_cohorts": n_cohorts,
        "horizon": horizon,
        "ppo_epochs": 1,
        "num_minibatches": 1,
        "use_muon": False,
        "opt_mode": "adamw",
        "use_q_boost": False,
        "alpha_q_start": 0.0,
        "alpha_q_end": 0.0,
        "b1_weight": 0.0,
        "b2_weight": 0.0,
        "kl_ema_beta": 0.01,
        "q_rk4_weight": 0.0,
        "q_mse_weight": 0.0,
        "rank4_weight": 1.0,
        "hlgauss_weight": 0.15,
        "tv_critic_slots": 4,
        "tv_critic_cap": 256,
        "tv_batch_size": b_micro,
        "tv_min_fill": b_micro,
        "tv_critic_weight": 0.25,
        "tv_critic_passes": 1,
        "tv_c_train": 1.0,
        "tv_p_calib": 1.0,
        "tv_uniform_train": False,
        "critic_rollout_weight": 1.0,
    }
    rl_unp = V72RlConfig(**base_kw, packed_tok_pub=False)
    rl_pk = V72RlConfig(**base_kw, packed_tok_pub=True)

    pool_unp = create_mahcu_tpu_pool(
        mext.MahCuTpuPool, str(tables_dir), bc, n_cohorts, 2, 14501, 0, 16, packed_tok_pub=False
    )
    pool_pk = create_mahcu_tpu_pool(
        mext.MahCuTpuPool, str(tables_dir), bc, n_cohorts, 2, 14501, 0, 16, packed_tok_pub=True
    )
    pool_unp.reset_cohort(0, True)
    pool_pk.reset_cohort(0, True)

    ap = init_model_params(actor_cfg, seed=101)
    qp = init_model_params(privq_cfg, seed=202)
    st_unp = make_initial_train_state(
        ap, qp, actor_cfg, privq_cfg, seed=303, use_muon=False, opt_mode="adamw"
    )
    st_pk = make_initial_train_state(
        ap, qp, actor_cfg, privq_cfg, seed=303, use_muon=False, opt_mode="adamw"
    )

    tr_unp = Hydra3TpuTrainer(
        actor_cfg, privq_cfg, rl_unp, pack_steps=pack_steps, auto_warmup_compile=False
    )
    tr_pk = Hydra3TpuTrainer(
        actor_cfg, privq_cfg, rl_pk, pack_steps=pack_steps, auto_warmup_compile=False
    )
    try:
        # Match CPU bridge state so identical select_capture_indices RNG yields identical TV rings.
        assert tr_unp._tv_ring is not None and tr_pk._tv_ring is not None
        tr_unp._tv_ring.unbind()

        # Both mismatch directions MUST raise ValueError immediately before touching buffers!
        _assert_raises(
            ValueError,
            "packed_tok_pub mismatch",
            lambda: tr_pk.run_generation(st_pk, pool_unp, gen=1),
        )
        _assert_raises(
            ValueError,
            "packed_tok_pub mismatch",
            lambda: tr_unp.run_generation(st_unp, pool_pk, gen=1),
        )

        # Gen 1: live Pure-V pipelined + lean raw1_selfplay rollout & actor/critic update parity.
        st_unp, _ = tr_unp.run_generation(st_unp, pool_unp, gen=1)
        st_pk, _ = tr_pk.run_generation(st_pk, pool_pk, gen=1)
        assert tr_pk._last_gen_used_pipelined_sweep is True
        assert tr_pk._last_gen_used_lean_raw1 is True

        max_a1 = max(
            float(jnp.max(jnp.abs(st_unp.actor[k] - st_pk.actor[k]))) for k in st_unp.actor
        )
        max_q1 = max(
            float(jnp.max(jnp.abs(st_unp.privq[k] - st_pk.privq[k]))) for k in st_unp.privq
        )
        assert max_a1 == 0.0, f"Gen 1 actor mismatch: {max_a1}"
        assert max_q1 == 0.0, f"Gen 1 privq mismatch: {max_q1}"

        # Deterministically commit captured TV snapshots on both rings to trigger live TV delta sync,
        # unified TV critic_mb_step, and tv_unif_eval on Gen 2!
        td_all = np.ones((bc,), dtype=np.bool_)
        rk4_all = np.tile(np.array([[0, 1, 2, 3]], dtype=np.int32), (bc, 1))
        n_c_u = tr_unp._tv_ring.commit_terminals(0, td_all, rk4_all)
        n_c_p = tr_pk._tv_ring.commit_terminals(0, td_all, rk4_all)
        assert n_c_u == n_c_p and tr_pk._tv_ring.v_fill >= b_micro

        vf = tr_pk._tv_ring.v_fill
        assert tr_pk._tv_ring.v_tok_tile is not None and tr_pk._tv_ring.v_tok_meta is not None
        v_unp_bf16 = jax.lax.bitcast_convert_type(
            jnp.asarray(tr_unp._tv_ring.v_tok_pub[:vf]), jnp.bfloat16
        )
        v_pk_bf16 = unpack_tok_pub_packed_jax(
            jnp.asarray(tr_pk._tv_ring.v_tok_tile[:vf]),
            jnp.asarray(tr_pk._tv_ring.v_tok_meta[:vf]),
        )
        v_ring_diff = float(
            jnp.max(jnp.abs(v_unp_bf16.astype(jnp.float32) - v_pk_bf16.astype(jnp.float32)))
        )
        assert v_ring_diff == 0.0, f"TV v_ring unpack diff: {v_ring_diff}"

        # Gen 2: exercises TV sync_verified_to_device + unified TV inside critic_mb_step!
        st_unp, _ = tr_unp.run_generation(st_unp, pool_unp, gen=2)
        st_pk, _ = tr_pk.run_generation(st_pk, pool_pk, gen=2)
        max_a2 = max(
            float(jnp.max(jnp.abs(st_unp.actor[k] - st_pk.actor[k]))) for k in st_unp.actor
        )
        max_q2 = max(
            float(jnp.max(jnp.abs(st_unp.privq[k] - st_pk.privq[k]))) for k in st_unp.privq
        )
        assert max_a2 == 0.0, f"Gen 2 (with TV) actor mismatch: {max_a2}"
        assert max_q2 == 0.0, f"Gen 2 (with TV) privq mismatch: {max_q2}"

        # Verify delta sync + tv_unif_eval exact parity on live committed held-out TV entries.
        tr_unp._tv_ring.commit_terminals(0, td_all, rk4_all)
        tr_pk._tv_ring.commit_terminals(0, td_all, rk4_all)
        assert tr_pk._tv_ring.u_fill > 0 and tr_pk._tv_ring.u_fill == tr_unp._tv_ring.u_fill
        dev = jax.devices()[0]
        tr_pk._tv_ring.sync_verified_to_device(dev)
        assert tr_pk._tv_ring._sync_delta_chunks >= 1
        ub_u = tr_unp._tv_ring.sample_uniform_eval_batch_split(8, dev)
        ub_p = tr_pk._tv_ring.sample_uniform_eval_batch_split(8, dev)
        ev_u = tr_unp._tv_unif_eval(st_unp.privq_ema, *ub_u)
        ev_p = tr_pk._tv_unif_eval(st_pk.privq_ema, (ub_p[0], ub_p[1]), *ub_p[2:])
        assert float(jnp.abs(ev_u["tv_v_rk4_ce"] - ev_p["tv_v_rk4_ce"])) == 0.0
    finally:
        tr_unp.close()
        tr_pk.close()


def test_packed_cpp_tv_host_ring_bridge_parity() -> None:
    """Wave-146F-Py: packed C++ TvHostRingBridge parity (wv=6/8, mu=F/T, grow+rebind, wrap, delta sync, E2E, guards)."""
    try:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
    except ImportError:
        print("[SKIP] _mahcu_tpu_ext not available in this Python environment")
        return
    if not (
        hasattr(mext, "TvHostRingBridge") and hasattr(mext.TvHostRingBridge, "is_packed_tok_pub")
    ):
        print("[SKIP] _mahcu_tpu_ext TvHostRingBridge lacks Wave-146 packed_tok_pub support")
        return

    tables_dir = _REPO_ROOT / "mahcu" / "assets"
    if not tables_dir.is_dir():
        print(f"[SKIP] tables_dir missing: {tables_dir}")
        return

    bc = 64
    c_num = 1
    cap = 256
    dev = jax.devices()[0]
    u4_np = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)
    mu_u4_tbl = np.array(
        [
            [1.0, 0.6, 0.0, -1.2],
            [1.432023, 0.1, -0.344008, -0.788015],
            [0.579565, 0.579565, 0.579565, -1.338695],
        ],
        dtype=np.float32,
    )
    td_all = np.ones((bc,), dtype=np.bool_)
    rk4_all = np.tile(np.array([[0, 1, 2, 3]], dtype=np.int32), (bc, 1))
    bc_ar = np.arange(bc, dtype=np.int32)

    # 1. Direct bridge (use_cpp_bridge=True) vs fallback (use_cpp_bridge=False) vs unpacked (packed_tok_pub=False)
    #    0-bit parity across wv in (6, 8) and multi_utility in (False, True), forcing -1 grow+rebind retry,
    #    verified ring wrap-around (>256 commits), and sync_verified_to_device delta sync.
    for wv in (WIRE_VERSION_V72, WIRE_VERSION_V8):
        for use_mu in (False, True):
            pool_pk = create_mahcu_tpu_pool(
                mext.MahCuTpuPool,
                str(tables_dir),
                bc,
                c_num,
                2,
                14600 + wv * 10 + int(use_mu),
                0,
                16,
                wire_version=wv,
                packed_tok_pub=True,
            )
            pool_unp = create_mahcu_tpu_pool(
                mext.MahCuTpuPool,
                str(tables_dir),
                bc,
                c_num,
                2,
                14600 + wv * 10 + int(use_mu),
                0,
                16,
                wire_version=wv,
                packed_tok_pub=False,
            )
            pool_pk.reset_cohort(0, True)
            pool_unp.reset_cohort(0, True)

            tv_br = TerminalVerifiedRing(
                c_num,
                bc,
                u4_np,
                capacity=cap,
                unif_eval_cap=cap,
                seed=777,
                c_tv=1.0,
                p_calib=1.0,
                wire_version=wv,
                multi_utility=use_mu,
                uniform_train=True,
                use_cpp_bridge=True,
                packed_tok_pub=True,
            )
            tv_fb = TerminalVerifiedRing(
                c_num,
                bc,
                u4_np,
                capacity=cap,
                unif_eval_cap=cap,
                seed=777,
                c_tv=1.0,
                p_calib=1.0,
                wire_version=wv,
                multi_utility=use_mu,
                uniform_train=True,
                use_cpp_bridge=False,
                packed_tok_pub=True,
            )
            tv_unp = TerminalVerifiedRing(
                c_num,
                bc,
                u4_np,
                capacity=cap,
                unif_eval_cap=cap,
                seed=777,
                c_tv=1.0,
                p_calib=1.0,
                wire_version=wv,
                multi_utility=use_mu,
                uniform_train=True,
                use_cpp_bridge=True,
                packed_tok_pub=False,
            )
            try:
                assert tv_br._cpp_bridge is not None
                assert tv_br._cpp_bridge.is_packed_tok_pub is True
                assert tv_fb._cpp_bridge is None
                assert tv_unp._cpp_bridge is not None
                assert tv_unp._cpp_bridge.is_packed_tok_pub is False

                # Force -1 free-slot exhaustion -> _grow_pool -> _bind_cpp_bridge_pool retry on tick 0.
                old_cap = tv_br._pool_cap
                tv_br._free_top = 2
                tv_fb._free_top = 2
                tv_unp._free_top = 2

                rng_mu = np.random.default_rng(146 + wv + int(use_mu))
                for t_i in range(6):
                    v_pk = pool_pk.views(0)
                    lcs = np.asarray(v_pk["legal_counts"], dtype=np.int32)
                    ch_local = np.zeros((bc,), dtype=np.int32)
                    prof_c = (
                        rng_mu.integers(0, mu_u4_tbl.shape[0], size=(bc, 4), dtype=np.int32)
                        if use_mu
                        else None
                    )
                    mu_arg = mu_u4_tbl if use_mu else None
                    s_seed = 2000 + t_i
                    n_br = tv_br.capture_uniform_cpp_into(
                        pool_pk,
                        0,
                        ch_local,
                        step_seed=s_seed,
                        u4_seat_prof_c=prof_c,
                        mu_u4_table=mu_arg,
                    )
                    n_fb = tv_fb.capture_uniform_cpp_into(
                        pool_pk,
                        0,
                        ch_local,
                        step_seed=s_seed,
                        u4_seat_prof_c=prof_c,
                        mu_u4_table=mu_arg,
                    )
                    n_unp = tv_unp.capture_uniform_cpp_into(
                        pool_unp,
                        0,
                        ch_local,
                        step_seed=s_seed,
                        u4_seat_prof_c=prof_c,
                        mu_u4_table=mu_arg,
                    )
                    assert n_br == n_fb == n_unp and n_br > 2
                    if t_i == 0:
                        assert tv_br._pool_cap > old_cap

                    c_br = tv_br.commit_terminals(0, td_all, rk4_all)
                    c_fb = tv_fb.commit_terminals(0, td_all, rk4_all)
                    c_unp = tv_unp.commit_terminals(0, td_all, rk4_all)
                    assert c_br == c_fb == c_unp == n_br

                    if t_i in (1, 3, 5):
                        tv_br.sync_verified_to_device(dev)

                    aid_bk = np.asarray(v_pk["cand_action_id_bk"], dtype=np.int32)
                    act_ids = np.where(lcs > 0, aid_bk[bc_ar, ch_local], np.int32(0))
                    pool_pk.step_and_encode(0, act_ids, True)
                    pool_unp.step_and_encode(0, act_ids, True)

                assert tv_br.v_committed_total > cap, "Expected v_* ring wrap-around"
                assert tv_br.v_fill == tv_fb.v_fill == tv_unp.v_fill == cap
                assert tv_br.v_ptr == tv_fb.v_ptr == tv_unp.v_ptr
                assert tv_br.u_fill == tv_fb.u_fill == tv_unp.u_fill > 0
                assert tv_br._sync_delta_chunks >= 2

                assert tv_br.v_tok_tile is not None and tv_br.v_tok_meta is not None
                assert tv_fb.v_tok_tile is not None and tv_fb.v_tok_meta is not None
                assert tv_br.u_tok_tile is not None and tv_br.u_tok_meta is not None
                assert tv_fb.u_tok_tile is not None and tv_fb.u_tok_meta is not None

                # 0-bit parity: direct packed bridge vs fallback packed select_tv_uniform_into.
                assert np.array_equal(tv_br.v_tok_tile, tv_fb.v_tok_tile)
                assert np.array_equal(tv_br.v_tok_meta, tv_fb.v_tok_meta)
                assert np.array_equal(tv_br.v_priv_ex, tv_fb.v_priv_ex)
                assert np.array_equal(tv_br.v_events, tv_fb.v_events)
                assert np.array_equal(tv_br.v_ev_lens, tv_fb.v_ev_lens)
                assert np.array_equal(tv_br.v_ch_desc, tv_fb.v_ch_desc)
                assert np.array_equal(tv_br.v_ret, tv_fb.v_ret)
                assert np.array_equal(tv_br.v_rk4, tv_fb.v_rk4)
                uf = tv_br.u_fill
                assert np.array_equal(tv_br.u_tok_tile[:uf], tv_fb.u_tok_tile[:uf])
                assert np.array_equal(tv_br.u_tok_meta[:uf], tv_fb.u_tok_meta[:uf])
                assert np.array_equal(tv_br.u_ret[:uf], tv_fb.u_ret[:uf])

                # 0-bit parity: packed bridge unpacked vs unpacked bridge.
                v_pk_u16 = np.asarray(
                    jax.lax.bitcast_convert_type(
                        unpack_tok_pub_packed_jax(
                            jnp.asarray(tv_br.v_tok_tile), jnp.asarray(tv_br.v_tok_meta)
                        ),
                        jnp.uint16,
                    )
                )
                assert np.array_equal(v_pk_u16, tv_unp.v_tok_pub)
                u_pk_u16 = np.asarray(
                    jax.lax.bitcast_convert_type(
                        unpack_tok_pub_packed_jax(
                            jnp.asarray(tv_br.u_tok_tile[:uf]), jnp.asarray(tv_br.u_tok_meta[:uf])
                        ),
                        jnp.uint16,
                    )
                )
                assert np.array_equal(u_pk_u16, tv_unp.u_tok_pub[:uf])
                assert np.array_equal(tv_br.v_priv_ex, tv_unp.v_priv_ex)
                assert np.array_equal(tv_br.v_events, tv_unp.v_events)
                assert np.array_equal(tv_br.v_ev_lens, tv_unp.v_ev_lens)
                assert np.array_equal(tv_br.v_ch_desc, tv_unp.v_ch_desc)
                assert np.array_equal(tv_br.v_ret, tv_unp.v_ret)
                assert np.array_equal(tv_br.v_rk4, tv_unp.v_rk4)
                if wv == WIRE_VERSION_V8:
                    assert tv_br.v_tok_ext is not None and tv_fb.v_tok_ext is not None
                    assert tv_unp.v_tok_ext is not None
                    assert np.array_equal(tv_br.v_tok_ext, tv_fb.v_tok_ext)
                    assert np.array_equal(tv_br.v_tok_ext, tv_unp.v_tok_ext)
                if use_mu:
                    assert tv_br.v_u4_act is not None and tv_fb.v_u4_act is not None
                    assert tv_unp.v_u4_act is not None
                    assert np.array_equal(tv_br.v_u4_act, tv_fb.v_u4_act)
                    assert np.array_equal(tv_br.v_u4_act, tv_unp.v_u4_act)

                # Device delta-synced ring matches host ring bit-for-bit after wrap-around.
                dev_ring = tv_br.sync_verified_to_device(dev)
                assert np.array_equal(np.asarray(dev_ring[0]), tv_br.v_tok_tile)
                assert np.array_equal(
                    np.asarray(jax.lax.bitcast_convert_type(dev_ring[1], jnp.uint16)),
                    tv_br.v_tok_meta,
                )
                assert np.array_equal(np.asarray(dev_ring[6]), tv_br.v_ret)
            finally:
                tv_br.close()
                tv_fb.close()
                tv_unp.close()

    # 2. Live E2E Hydra3TpuTrainer.run_generation with tv_uniform_train=True, wire_version=8,
    #    and async _tv_worker capture + commit using native packed TvHostRingBridge!
    horizon = 4
    pack_steps = 2
    b_micro = pack_steps * bc  # 128
    actor_cfg_v8, privq_cfg_v8 = _make_tiny_model_cfgs(wire_version=WIRE_VERSION_V8)
    e2e_kw: dict[str, Any] = {
        "gens": 4,
        "batch_per_cohort": bc,
        "num_cohorts": c_num,
        "horizon": horizon,
        "ppo_epochs": 1,
        "num_minibatches": 1,
        "use_muon": False,
        "opt_mode": "adamw",
        "use_q_boost": False,
        "alpha_q_start": 0.0,
        "alpha_q_end": 0.0,
        "b1_weight": 0.0,
        "b2_weight": 0.0,
        "kl_ema_beta": 0.01,
        "q_rk4_weight": 0.0,
        "q_mse_weight": 0.0,
        "rank4_weight": 1.0,
        "hlgauss_weight": 0.15,
        "tv_critic_slots": 4,
        "tv_critic_cap": cap,
        "tv_batch_size": b_micro,
        "tv_min_fill": b_micro,
        "tv_critic_weight": 0.25,
        "tv_critic_passes": 1,
        "tv_c_train": 1.0,
        "tv_p_calib": 1.0,
        "tv_uniform_train": True,
        "critic_rollout_weight": 1.0,
        "wire_version": WIRE_VERSION_V8,
    }
    rl_u8 = V72RlConfig(**e2e_kw, packed_tok_pub=False)
    rl_p8 = V72RlConfig(**e2e_kw, packed_tok_pub=True)
    pool_u8 = create_mahcu_tpu_pool(
        mext.MahCuTpuPool,
        str(tables_dir),
        bc,
        c_num,
        2,
        14688,
        0,
        16,
        wire_version=WIRE_VERSION_V8,
        packed_tok_pub=False,
    )
    pool_p8 = create_mahcu_tpu_pool(
        mext.MahCuTpuPool,
        str(tables_dir),
        bc,
        c_num,
        2,
        14688,
        0,
        16,
        wire_version=WIRE_VERSION_V8,
        packed_tok_pub=True,
    )
    pool_u8.reset_cohort(0, True)
    pool_p8.reset_cohort(0, True)

    ap8 = init_model_params(actor_cfg_v8, seed=801)
    qp8 = init_model_params(privq_cfg_v8, seed=802)
    st_u8 = make_initial_train_state(
        ap8, qp8, actor_cfg_v8, privq_cfg_v8, seed=803, use_muon=False, opt_mode="adamw"
    )
    st_p8 = make_initial_train_state(
        ap8, qp8, actor_cfg_v8, privq_cfg_v8, seed=803, use_muon=False, opt_mode="adamw"
    )
    tr_u8 = Hydra3TpuTrainer(
        actor_cfg_v8, privq_cfg_v8, rl_u8, pack_steps=pack_steps, auto_warmup_compile=False
    )
    tr_p8 = Hydra3TpuTrainer(
        actor_cfg_v8, privq_cfg_v8, rl_p8, pack_steps=pack_steps, auto_warmup_compile=False
    )
    try:
        assert tr_p8._tv_ring is not None and tr_u8._tv_ring is not None
        assert tr_p8._tv_worker is not None and tr_u8._tv_worker is not None
        assert tr_p8._tv_ring._cpp_bridge is not None
        assert tr_p8._tv_ring._cpp_bridge.is_packed_tok_pub is True

        st_u8, _ = tr_u8.run_generation(st_u8, pool_u8, gen=1)
        st_p8, _ = tr_p8.run_generation(st_p8, pool_p8, gen=1)
        assert tr_p8._last_gen_used_cpp_tv_uniform_into is True
        assert tr_u8._last_gen_used_cpp_tv_uniform_into is True
        assert tr_p8._last_gen_used_pipelined_sweep is True
        assert tr_p8._last_gen_used_donated_raw1_ring is True
        assert tr_u8._last_gen_used_donated_raw1_ring is True
        assert tr_p8._use_contig_tv is True
        assert tr_p8._last_gen_used_lean_raw1 is True

        max_a1 = max(float(jnp.max(jnp.abs(st_u8.actor[k] - st_p8.actor[k]))) for k in st_u8.actor)
        max_q1 = max(float(jnp.max(jnp.abs(st_u8.privq[k] - st_p8.privq[k]))) for k in st_u8.privq)
        assert max_a1 == 0.0 and max_q1 == 0.0

        # Commit terminals on both rings via C++ commit_slots_direct and check 0.000e+00 parity.
        n_cu = tr_u8._tv_ring.commit_terminals(0, td_all, rk4_all)
        n_cp = tr_p8._tv_ring.commit_terminals(0, td_all, rk4_all)
        assert n_cu == n_cp and tr_p8._tv_ring.v_fill >= b_micro
        vf8 = tr_p8._tv_ring.v_fill
        uf8 = tr_p8._tv_ring.u_fill
        assert tr_p8._tv_ring.v_tok_tile is not None and tr_p8._tv_ring.v_tok_meta is not None
        assert tr_p8._tv_ring.u_tok_tile is not None and tr_p8._tv_ring.u_tok_meta is not None
        v_diff8 = float(
            jnp.max(
                jnp.abs(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(tr_u8._tv_ring.v_tok_pub[:vf8]), jnp.bfloat16
                    ).astype(jnp.float32)
                    - unpack_tok_pub_packed_jax(
                        jnp.asarray(tr_p8._tv_ring.v_tok_tile[:vf8]),
                        jnp.asarray(tr_p8._tv_ring.v_tok_meta[:vf8]),
                    ).astype(jnp.float32)
                )
            )
        )
        u_diff8 = float(
            jnp.max(
                jnp.abs(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(tr_u8._tv_ring.u_tok_pub[:uf8]), jnp.bfloat16
                    ).astype(jnp.float32)
                    - unpack_tok_pub_packed_jax(
                        jnp.asarray(tr_p8._tv_ring.u_tok_tile[:uf8]),
                        jnp.asarray(tr_p8._tv_ring.u_tok_meta[:uf8]),
                    ).astype(jnp.float32)
                )
            )
        )
        assert v_diff8 == 0.0 and u_diff8 == 0.0

        # Gen 2 exercises packed TV sync + unified TV critic_mb_step + async _tv_worker capture.
        st_u8, _ = tr_u8.run_generation(st_u8, pool_u8, gen=2)
        st_p8, _ = tr_p8.run_generation(st_p8, pool_p8, gen=2)
        max_a2 = max(float(jnp.max(jnp.abs(st_u8.actor[k] - st_p8.actor[k]))) for k in st_u8.actor)
        max_q2 = max(float(jnp.max(jnp.abs(st_u8.privq[k] - st_p8.privq[k]))) for k in st_u8.privq)
        assert max_a2 == 0.0 and max_q2 == 0.0

        ub_u8 = tr_u8._tv_ring.sample_uniform_eval_batch_split(8, dev)
        ub_p8 = tr_p8._tv_ring.sample_uniform_eval_batch_split(8, dev)
        ev_u8 = tr_u8._tv_unif_eval(st_u8.privq_ema, *ub_u8)
        ev_p8 = tr_p8._tv_unif_eval(st_p8.privq_ema, (ub_p8[0], ub_p8[1]), *ub_p8[2:])
        assert float(jnp.abs(ev_u8["tv_v_rk4_ce"] - ev_p8["tv_v_rk4_ce"])) == 0.0

        # 3. Negative nanobind & Python guards.
        ch_z = np.zeros((bc,), dtype=np.int32)
        _assert_raises(
            ValueError,
            "packed pool",
            lambda: tr_p8._tv_ring.capture_uniform_cpp_into(pool_u8, 0, ch_z),  # type: ignore[union-attr]
        )
        _assert_raises(
            ValueError,
            "packed pool",
            lambda: tr_u8._tv_ring.capture_uniform_cpp_into(pool_p8, 0, ch_z),  # type: ignore[union-attr]
        )

        br_neg = mext.TvHostRingBridge(u4_np)
        p_tok = np.zeros((16, 39, 128), dtype=np.uint16)
        p_tile = np.zeros((16, TOK_TILE_U32_COLS), dtype=np.uint32)
        p_meta = np.zeros((16, TOK_META_ROWS, 128), dtype=np.uint16)
        p_priv = np.zeros((16, 39, PRIV_EXTRA_COLS), dtype=np.uint16)
        p_ev = np.zeros((16, 72), dtype=np.uint32)
        p_el = np.zeros((16,), dtype=np.int32)
        p_desc = np.zeros((16, 16), dtype=np.int8)
        p_seat = np.zeros((16,), dtype=np.int8)
        p_ret = np.zeros((16,), dtype=np.float32)
        p_rk4 = np.zeros((16, 4, 4), dtype=np.float32)

        def _assert_cpp_err(fn: Any) -> None:
            try:
                fn()
            except (ValueError, RuntimeError):
                return
            raise AssertionError("Expected ValueError or RuntimeError from C++ guard")

        # bind_pending_pool XOR violations
        _assert_cpp_err(
            lambda: br_neg.bind_pending_pool(
                p_tok,
                p_priv,
                p_ev,
                p_el,
                p_desc,
                p_seat,
                pool_tok_tile=p_tile,
                pool_tok_meta=p_meta,
            )
        )
        _assert_cpp_err(
            lambda: br_neg.bind_pending_pool(
                None, p_priv, p_ev, p_el, p_desc, p_seat, pool_tok_tile=p_tile, pool_tok_meta=None
            )
        )
        _assert_cpp_err(lambda: br_neg.bind_pending_pool(None, p_priv, p_ev, p_el, p_desc, p_seat))

        # bind_verified_rings mixed unpacked/packed violations
        _assert_cpp_err(
            lambda: br_neg.bind_verified_rings(
                p_tok,
                p_priv,
                p_ev,
                p_el,
                p_desc,
                None,
                p_priv,
                p_ev,
                p_el,
                p_desc,
                v_ret=p_ret,
                v_rk4=p_rk4,
                u_ret=p_ret,
                u_rk4=p_rk4,
                u_tok_tile=p_tile,
                u_tok_meta=p_meta,
            )
        )
        _assert_cpp_err(
            lambda: br_neg.bind_verified_rings(
                None,
                p_priv,
                p_ev,
                p_el,
                p_desc,
                None,
                p_priv,
                p_ev,
                p_el,
                p_desc,
                v_ret=p_ret,
                v_rk4=p_rk4,
                u_ret=p_ret,
                u_rk4=p_rk4,
                v_tok_tile=p_tile,
                v_tok_meta=p_meta,
                u_tok_tile=p_tile,
                u_tok_meta=None,
            )
        )
        br_neg.unbind()

        # select_tv_uniform_into mismatched unpacked/packed pool guards
        gid_s = np.empty((bc,), dtype=np.int32)
        tok_s = np.empty((bc, 39, 128), dtype=np.uint16)
        tile_s = np.empty((bc, TOK_TILE_U32_COLS), dtype=np.uint32)
        meta_s = np.empty((bc, TOK_META_ROWS, 128), dtype=np.uint16)
        priv_s = np.empty((bc, 39, PRIV_EXTRA_COLS), dtype=np.uint16)
        ev_s = np.empty((bc, 72), dtype=np.uint32)
        el_s = np.empty((bc,), dtype=np.int32)
        desc_s = np.empty((bc, 16), dtype=np.int8)
        seat_s = np.empty((bc,), dtype=np.int8)
        w_s = np.ones((bc,), dtype=np.float32)
        ext_s = np.empty((bc, 39, TOK_EXT_COLS_V73), dtype=np.uint16)
        _assert_cpp_err(
            lambda: pool_u8.select_tv_uniform_into(
                0,
                1.0,
                1.0,
                1,
                bc,
                1234,
                gid_s,
                ch_local=ch_z,
                out_tok_pub=None,
                out_priv_extra=priv_s,
                out_events=ev_s,
                out_event_lens=el_s,
                out_ch_desc=desc_s,
                out_seat=seat_s,
                out_weight=w_s,
                out_tok_ext=ext_s,
                out_tok_tile_u32=tile_s,
                out_tok_meta_u16=meta_s,
            )
        )
        # Packed pool intentionally supports unpacking into out_tok_pub (TEST 43 contract):
        # verify exact 0-bit parity vs unpacked pool, and verify out_tok_meta_u16-only on unpacked
        # pool also raises.
        tok_u = np.zeros_like(tok_s)
        n_p = int(
            pool_p8.select_tv_uniform_into(
                0,
                1.0,
                1.0,
                1,
                bc,
                1234,
                gid_s,
                ch_local=ch_z,
                out_tok_pub=tok_s,
                out_priv_extra=priv_s,
                out_events=ev_s,
                out_event_lens=el_s,
                out_ch_desc=desc_s,
                out_seat=seat_s,
                out_weight=w_s,
                out_tok_ext=ext_s,
            )
        )
        n_u = int(
            pool_u8.select_tv_uniform_into(
                0,
                1.0,
                1.0,
                1,
                bc,
                1234,
                gid_s,
                ch_local=ch_z,
                out_tok_pub=tok_u,
                out_priv_extra=priv_s,
                out_events=ev_s,
                out_event_lens=el_s,
                out_ch_desc=desc_s,
                out_seat=seat_s,
                out_weight=w_s,
                out_tok_ext=ext_s,
            )
        )
        assert n_p == n_u and n_p > 0
        assert np.array_equal(tok_s[:n_p], tok_u[:n_u])
        _assert_cpp_err(
            lambda: pool_u8.select_tv_uniform_into(
                0,
                1.0,
                1.0,
                1,
                bc,
                1234,
                gid_s,
                ch_local=ch_z,
                out_tok_pub=None,
                out_tok_meta_u16=meta_s,
            )
        )
    finally:
        tr_u8.close()
        tr_p8.close()


def main() -> None:
    t0 = time.perf_counter()
    test_config_and_pool_validation()
    print("[PASS] test_config_and_pool_validation")
    test_raw1_split_bounds_and_lean_slices_packed()
    print("[PASS] test_raw1_split_bounds_and_lean_slices_packed (v6 & v8)")
    test_helper_readers_0ulp_parity()
    print(
        "[PASS] test_helper_readers_0ulp_parity (stamp_delta_u4, OTB, CertTop, q_beh, single_interv)"
    )
    test_forward_and_actor_critic_mb_step_parity()
    print(
        "[PASS] test_forward_and_actor_critic_mb_step_parity (forward, raw1, actor/critic mb_step, S3, TV)"
    )
    test_live_mahcu_tpu_pool_cross_track_parity()
    print(
        "[PASS] test_live_mahcu_tpu_pool_cross_track_parity (live _mahcu_tpu_ext, pipe+lean+TV 0.000e+00)"
    )
    test_packed_cpp_tv_host_ring_bridge_parity()
    print(
        "[PASS] test_packed_cpp_tv_host_ring_bridge_parity (C++ packed TvHostRingBridge wv=6/8 + E2E + guards)"
    )
    print(f"[ALL PASS] test_wave145_trainer_packed completed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
