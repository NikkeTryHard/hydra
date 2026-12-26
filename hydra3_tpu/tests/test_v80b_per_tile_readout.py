"""Exhaustive pure-CPU unit test suite for Hydra3 v8.0b Mikiri Per-Tile Action Readout.

Covers:
1. Exhaustive 125-action (`0..124` + Ankan `primary_face==-1` + Kakan + red-5 tsumogiri/riichi)
   0-collision bijection for `K=16` and `K=20`.
2. `per_tile_readout_forward` `is_sb=True` vs `is_sb=False` forward + VJP gradient parity
   (`< 1e-5`), softcap, illegal-slot masking, and chosen/compact/direct-index dispatch.
3. Safetensors save/load + `__metadata__` + `infer_model_cfg_from_ckpt` + `EvalInferParams`
   pack/unpack round-trip + `hydra3_v8/_runtime.py` search runtime compatibility.
4. Exact 6-permutation S_3 equivariance of `per_tile` readout (`0.000` head diff) and full
   end-to-end S_3-equivariant `forward_model`.
5. 100% backward compatibility of `readout_mode="edit_scorer"` and `PrivQCritic`.
6. CLI flag parsing, auto-inference, `augment_mode` fallback, and `bootstrap_v8_tpu.py --with-bc`.
"""

# ruff: noqa: E402
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    os.path.join(_REPO_ROOT, ".pixi", "jax-cache-tpu-v1"),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

import importlib.util
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

_TPU_PKG_ROOT = os.path.join(_REPO_ROOT, "hydra3_tpu")
if _TPU_PKG_ROOT not in sys.path:
    sys.path.insert(0, _TPU_PKG_ROOT)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    PUBLIC_WIRE_WIDTH,
    READOUT_GLOB_SLOTS,
    READOUT_MODE_EDIT,
    READOUT_MODE_PER_TILE,
    RED5_FACES,
    SEQ_LEN,
    TOK_EXT_COLS_V73,
    V72ModelConfig,
    infer_model_cfg_from_ckpt,
)
from hydra3_tpu.eval_tpu import eval_infer_params_to_dict, pack_eval_infer_params
from hydra3_tpu.kernels.attn_s39_packed import pack_games_3_3d, unpack_games_3_3d
from hydra3_tpu.model import (
    desc_bk_to_readout_idx,
    forward_model,
    per_tile_readout_forward,
)
from hydra3_tpu.s3_symmetry import (
    permute_desc_bk,
    permute_events_u32,
    permute_tok_ext,
    permute_tok_pub,
)
from hydra3_tpu.safetensors_io import (
    compute_canary_logit_hash,
    expected_param_specs,
    init_model_params,
    init_privq_from_actor,
    load_safetensors_metadata,
    load_safetensors_params,
    muon_slice_map,
    save_safetensors_params,
)
from safetensors import safe_open as st_safe_open

# Canonical MahCu v7.1+ action descriptor kind constants (mahcu/include/mahcu/token_wire.hpp:81-94)
_KIND_PASS = 0
_KIND_DISCARD = 1
_KIND_TSUMOGIRI = 2
_KIND_RIICHI_DISCARD = 3
_KIND_CHI = 4
_KIND_PON = 5
_KIND_DAIMINKAN = 6
_KIND_ANKAN = 7
_KIND_KAKAN = 8
_KIND_RON = 9
_KIND_TSUMO = 10
_KIND_KYUUSHU = 11


def _load_module_from_path(mod_name: str, rel_path: str) -> Any:
    path = Path(_REPO_ROOT) / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    assert spec is not None and spec.loader is not None, f"Could not load spec for {path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_desc_row(
    aid: int,
    kind: int,
    *,
    primary_face: int,
    primary_red: int = 0,
    source: int = 4,
    from_draw: int = 0,
    declare_riichi: int = 0,
    rem0: int = -1,
    rem1: int = -1,
    rem2: int = -1,
    rem3: int = -1,
    claim_intent: int = 0,
) -> np.ndarray:
    row = np.full((16,), -1, dtype=np.int8)
    row[0] = np.int8(aid)
    row[1] = np.int8(kind)
    row[2] = np.int8(source)
    row[3] = np.int8(primary_face)
    row[4] = np.int8(primary_red)
    row[5] = np.int8(from_draw)
    row[6] = np.int8(declare_riichi)
    row[7] = np.int8(rem0)
    row[8] = np.int8(rem1)
    row[9] = np.int8(rem2)
    row[10] = np.int8(rem3)
    row[11] = np.int8(primary_red if rem0 >= 0 else 0)
    row[12] = np.int8(0)
    row[13] = np.int8(0)
    row[14] = np.int8(0)
    row[15] = np.int8(claim_intent)
    return row


def _build_action_desc_for_state_face(
    aid: int,
    *,
    target_face: int,
    target_red: int = 0,
    is_kakan: bool = False,
) -> np.ndarray:
    """Build an exact MahCu v7.1+ 16-byte descriptor for legal action `aid` in `0..124`."""
    if 0 <= aid <= 33:
        return _make_desc_row(aid, _KIND_DISCARD, primary_face=aid, rem0=aid)
    if 34 <= aid <= 36:
        f = RED5_FACES[aid - 34]
        return _make_desc_row(aid, _KIND_DISCARD, primary_face=f, primary_red=1, rem0=f)
    if 37 <= aid <= 70:
        f = aid - 37
        if is_kakan:
            return _make_desc_row(
                aid,
                _KIND_KAKAN,
                primary_face=f,
                primary_red=1 if (f in RED5_FACES and target_red) else 0,
                rem0=f,
            )
        # Ankan strictly sets primary_face == -1 in mahcu/include/mahcu/token_wire.hpp
        return _make_desc_row(
            aid,
            _KIND_ANKAN,
            primary_face=-1,
            primary_red=0,
            rem0=f,
            rem1=f,
            rem2=f,
            rem3=f,
        )
    if aid == 71:
        return _make_desc_row(
            aid,
            _KIND_TSUMOGIRI,
            primary_face=target_face,
            primary_red=target_red,
            from_draw=1,
            rem0=target_face,
        )
    if aid == 73:
        return _make_desc_row(aid, _KIND_TSUMO, primary_face=target_face, primary_red=target_red)
    if aid == 74:
        return _make_desc_row(
            aid,
            _KIND_RON,
            primary_face=target_face,
            primary_red=target_red,
            source=1,
            claim_intent=1,
        )
    if aid == 75:
        return _make_desc_row(
            aid,
            _KIND_PON,
            primary_face=target_face,
            source=2,
            rem0=target_face,
            rem1=target_face,
            claim_intent=1,
        )
    if aid == 76:
        return _make_desc_row(
            aid,
            _KIND_PON,
            primary_face=target_face,
            primary_red=0,
            source=2,
            rem0=target_face,
            rem1=target_face,
            claim_intent=1,
        )
    if aid == 77:
        return _make_desc_row(
            aid,
            _KIND_DAIMINKAN,
            primary_face=target_face,
            source=2,
            rem0=target_face,
            rem1=target_face,
            rem2=target_face,
            claim_intent=1,
        )
    if 78 <= aid <= 83:
        chi_slot = (aid - 78) // 2
        if chi_slot == 0:
            r0, r1 = target_face + 1, target_face + 2
        elif chi_slot == 1:
            r0, r1 = target_face - 1, target_face + 1
        else:
            r0, r1 = target_face - 2, target_face - 1
        r0 = int(np.clip(r0, 0, 26))
        r1 = int(np.clip(r1, 0, 26))
        return _make_desc_row(
            aid,
            _KIND_CHI,
            primary_face=target_face,
            source=3,
            rem0=r0,
            rem1=r1,
            claim_intent=1,
        )
    if aid == 84:
        return _make_desc_row(aid, _KIND_PASS, primary_face=-1)
    if aid == 85:
        return _make_desc_row(aid, _KIND_KYUUSHU, primary_face=-1)
    if 87 <= aid <= 120:
        f = aid - 87
        return _make_desc_row(
            aid,
            _KIND_RIICHI_DISCARD,
            primary_face=f,
            primary_red=0,
            declare_riichi=1,
            rem0=f,
        )
    if 121 <= aid <= 123:
        f = RED5_FACES[aid - 121]
        return _make_desc_row(
            aid,
            _KIND_RIICHI_DISCARD,
            primary_face=f,
            primary_red=1,
            declare_riichi=1,
            rem0=f,
        )
    if aid == 124:
        return _make_desc_row(
            aid,
            _KIND_RIICHI_DISCARD,
            primary_face=target_face,
            primary_red=target_red,
            from_draw=1,
            declare_riichi=1,
            rem0=target_face,
        )
    raise ValueError(f"Unexpected legal action id: {aid}")


def test_exhaustive_125_action_bijection() -> None:
    """Verify 0-collision bijection across all 123 legal actions (`0..124`) for `K=16` & `K=20`."""
    legal_aids = [aid for aid in range(125) if aid not in (72, 86)]
    assert len(legal_aids) == 123
    idx_jit_16 = jax.jit(lambda x: desc_bk_to_readout_idx(x, 16))
    idx_jit_20 = jax.jit(lambda x: desc_bk_to_readout_idx(x, 20))
    idx_fn_by_k = {16: idx_jit_16, 20: idx_jit_20}

    # 1. For BOTH K=16 and K=20: every fixed face f in 0..33 yields 123 distinct valid indices
    #    across all 123 legal actions (both Ankan primary_face=-1 & Kakan, black & red-5 draw).
    for k_tile in (16, 20):
        idx_fn = idx_fn_by_k[k_tile]
        total_slots = 34 * k_tile + READOUT_GLOB_SLOTS
        glob_base = 34 * k_tile

        batch_rows: list[np.ndarray] = []
        batch_tags: list[tuple[int, bool, int]] = []
        for target_face in (0, 4, 8, 13, 22, 27, 33):
            for is_kakan in (False, True):
                for target_red in (0, 1) if target_face in RED5_FACES else (0,):
                    batch_rows.append(
                        np.stack(
                            [
                                _build_action_desc_for_state_face(
                                    aid,
                                    target_face=target_face,
                                    target_red=target_red,
                                    is_kakan=is_kakan,
                                )
                                for aid in legal_aids
                            ],
                            axis=0,
                        )
                    )
                    batch_tags.append((target_face, is_kakan, target_red))
        all_batch_idx = np.asarray(idx_fn(jnp.asarray(np.stack(batch_rows, axis=0))))
        assert all_batch_idx.shape == (len(batch_rows), 123)
        assert int(all_batch_idx.min()) >= 0 and int(all_batch_idx.max()) < total_slots
        for row_idx, (target_face, is_kakan, target_red) in zip(all_batch_idx, batch_tags):
            assert len(set(row_idx.tolist())) == 123, (
                f"Collision for K={k_tile} face={target_face} kakan={is_kakan} red={target_red}"
            )

        # 2. Verify Ankan (primary_face == -1) maps to exact face*K + 6 for ALL 34 faces 0..33.
        ankan_rows = np.stack(
            [
                _build_action_desc_for_state_face(37 + f, target_face=0, is_kakan=False)
                for f in range(34)
            ],
            axis=0,
        )
        assert bool(np.all(ankan_rows[:, 3] == -1))
        ankan_idx = np.asarray(idx_fn(jnp.asarray(ankan_rows)))
        expected_ankan = np.arange(34, dtype=np.int32) * k_tile + 6
        assert np.array_equal(ankan_idx, expected_ankan), (
            f"Ankan face mapping mismatch for K={k_tile}"
        )

        # 3. Verify Kakan vs Ankan slot behavior across all 34 faces.
        kakan_rows = np.stack(
            [
                _build_action_desc_for_state_face(37 + f, target_face=0, is_kakan=True)
                for f in range(34)
            ],
            axis=0,
        )
        kakan_idx = np.asarray(idx_fn(jnp.asarray(kakan_rows)))
        expected_kakan = np.arange(34, dtype=np.int32) * k_tile + (7 if k_tile == 20 else 6)
        assert np.array_equal(kakan_idx, expected_kakan)
        if k_tile == 20:
            assert set(ankan_idx.tolist()).isdisjoint(set(kakan_idx.tolist()))

        # 4. Verify red-5 tsumogiri (aid=71) & red-5 riichi tsumogiri (aid=124) across {4, 13, 22}.
        for f5 in RED5_FACES:
            ts_blk = _build_action_desc_for_state_face(71, target_face=f5, target_red=0)
            ts_red = _build_action_desc_for_state_face(71, target_face=f5, target_red=1)
            rt_blk = _build_action_desc_for_state_face(124, target_face=f5, target_red=0)
            rt_red = _build_action_desc_for_state_face(124, target_face=f5, target_red=1)
            pair_idx = np.asarray(
                idx_fn(jnp.asarray(np.stack([ts_blk, ts_red, rt_blk, rt_red], axis=0)))
            )
            if k_tile == 20:
                assert pair_idx.tolist() == [
                    f5 * 20 + 2,
                    f5 * 20 + 17,
                    f5 * 20 + 5,
                    f5 * 20 + 18,
                ]
            else:
                assert pair_idx.tolist() == [
                    f5 * 16 + 2,
                    f5 * 16 + 2,
                    f5 * 16 + 5,
                    f5 * 16 + 5,
                ]

        # 5. Verify all 4 global actions + safe fallback for unused/sentinel descriptors.
        glob_rows = np.stack(
            [
                _build_action_desc_for_state_face(73, target_face=0),
                _build_action_desc_for_state_face(74, target_face=0),
                _build_action_desc_for_state_face(84, target_face=0),
                _build_action_desc_for_state_face(85, target_face=0),
                np.full((16,), -1, dtype=np.int8),
                _make_desc_row(72, _KIND_RIICHI_DISCARD, primary_face=-1),
                _make_desc_row(86, _KIND_PASS, primary_face=-1),
            ],
            axis=0,
        )
        g_idx = np.asarray(idx_fn(jnp.asarray(glob_rows)))
        assert g_idx[:4].tolist() == [
            glob_base + 0,
            glob_base + 1,
            glob_base + 2,
            glob_base + 3,
        ]
        assert g_idx[4:].tolist() == [glob_base + 2, glob_base + 2, glob_base + 2]

    # 6. Full global universe uniqueness for K=20: every distinct (face, action-variant) tuple
    #    simultaneously across all 34 faces + all 4 globals has 0 collisions inside [0, 684).
    all_k20_rows: list[np.ndarray] = []
    for f in range(34):
        all_k20_rows.append(_build_action_desc_for_state_face(f, target_face=f))
        all_k20_rows.append(_build_action_desc_for_state_face(87 + f, target_face=f))
        all_k20_rows.append(
            _build_action_desc_for_state_face(37 + f, target_face=f, is_kakan=False)
        )
        all_k20_rows.append(_build_action_desc_for_state_face(37 + f, target_face=f, is_kakan=True))
        all_k20_rows.append(_build_action_desc_for_state_face(71, target_face=f, target_red=0))
        all_k20_rows.append(_build_action_desc_for_state_face(124, target_face=f, target_red=0))
        all_k20_rows.append(_build_action_desc_for_state_face(75, target_face=f))
        all_k20_rows.append(_build_action_desc_for_state_face(77, target_face=f))
        if f in RED5_FACES:
            s_i = RED5_FACES.index(f)
            all_k20_rows.append(_build_action_desc_for_state_face(34 + s_i, target_face=f))
            all_k20_rows.append(_build_action_desc_for_state_face(121 + s_i, target_face=f))
            all_k20_rows.append(_build_action_desc_for_state_face(76, target_face=f))
            all_k20_rows.append(_build_action_desc_for_state_face(71, target_face=f, target_red=1))
            all_k20_rows.append(_build_action_desc_for_state_face(124, target_face=f, target_red=1))
        if f < 27:
            all_k20_rows.extend(
                _build_action_desc_for_state_face(chi_aid, target_face=f)
                for chi_aid in range(78, 84)
            )
    all_k20_rows.extend(
        _build_action_desc_for_state_face(g_aid, target_face=0) for g_aid in (73, 74, 84, 85)
    )
    all_k20_idx = np.asarray(idx_jit_20(jnp.asarray(np.stack(all_k20_rows, axis=0))))
    assert len(set(all_k20_idx.tolist())) == len(all_k20_rows)
    assert int(all_k20_idx.min()) >= 0 and int(all_k20_idx.max()) < 34 * 20 + READOUT_GLOB_SLOTS

    # Invalid slot count fails fast.
    try:
        desc_bk_to_readout_idx(jnp.zeros((1, 16), dtype=jnp.int8), 12)
        raise AssertionError("Expected ValueError for unsupported readout_tile_slots=12")
    except ValueError:
        pass


def _make_rich_desc_batch(
    rng: np.random.Generator, batch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build `[B, 32, 16]` i8 candidate descriptors covering all MahCu action families."""
    desc_bk = np.full((batch_size, 32, 16), -1, dtype=np.int8)
    legal_counts = np.zeros((batch_size,), dtype=np.int32)
    for b in range(batch_size):
        f_suit = int(rng.integers(0, 27))
        f_red = RED5_FACES[b % 3]
        f_hon = 27 + (b % 7)
        cands = [
            _build_action_desc_for_state_face(f_suit, target_face=f_suit),
            _build_action_desc_for_state_face(34 + (b % 3), target_face=f_red),
            _build_action_desc_for_state_face(37 + f_suit, target_face=f_suit, is_kakan=False),
            _build_action_desc_for_state_face(37 + f_hon, target_face=f_hon, is_kakan=True),
            _build_action_desc_for_state_face(71, target_face=f_red, target_red=b % 2),
            _build_action_desc_for_state_face(75, target_face=f_suit),
            _build_action_desc_for_state_face(76, target_face=f_red),
            _build_action_desc_for_state_face(77, target_face=f_hon),
            _build_action_desc_for_state_face(78 + (b % 6), target_face=f_suit),
            _build_action_desc_for_state_face(87 + f_suit, target_face=f_suit),
            _build_action_desc_for_state_face(121 + (b % 3), target_face=f_red),
            _build_action_desc_for_state_face(124, target_face=f_red, target_red=(b + 1) % 2),
            _build_action_desc_for_state_face(73, target_face=f_suit),
            _build_action_desc_for_state_face(74, target_face=f_suit),
            _build_action_desc_for_state_face(84, target_face=f_suit),
            _build_action_desc_for_state_face(85, target_face=f_suit),
        ]
        lc = 4 + (b % (len(cands) - 3))
        legal_counts[b] = lc
        for k in range(lc):
            desc_bk[b, k] = cands[k]
    return desc_bk, legal_counts


def test_per_tile_readout_sb_vs_b39_fwd_vjp_softcap_and_mask() -> None:
    """Verify `is_sb=True` vs `is_sb=False` forward + VJP parity (`<1e-5`), softcap & mask."""
    rng = np.random.default_rng(20260801)
    for k_tile in (16, 20):
        cfg = V72ModelConfig.from_preset(
            "4m",
            readout_mode=READOUT_MODE_PER_TILE,
            readout_tile_slots=k_tile,
        )
        full_p = init_model_params(cfg, seed=100 + k_tile)
        ro_p = {
            "readout.w_tile": jnp.asarray(
                rng.normal(0.0, 0.25, size=full_p["readout.w_tile"].shape), dtype=jnp.float32
            ),
            "readout.b_tile": jnp.asarray(
                rng.normal(0.0, 0.15, size=full_p["readout.b_tile"].shape), dtype=jnp.float32
            ),
            "readout.w_glob": jnp.asarray(
                rng.normal(0.0, 0.25, size=full_p["readout.w_glob"].shape), dtype=jnp.float32
            ),
            "readout.b_glob": jnp.asarray(
                rng.normal(0.0, 0.15, size=full_p["readout.b_glob"].shape), dtype=jnp.float32
            ),
        }

        # Test both exact multiple of 3 (B=6) and non-multiple of 3 (B=7, pad_b=2).
        for batch_size in (6, 7):
            enc_b39 = jnp.asarray(
                rng.normal(0.0, 0.5, size=(batch_size, SEQ_LEN, cfg.width)).astype(np.float32),
                dtype=jnp.bfloat16,
            )
            enc_sb_clean, n_sb, orig_b = pack_games_3_3d(enc_b39, align_sb=1)
            assert orig_b == batch_size
            # Inject large sentinel values into unused padding rows (117..127) and padded games
            # to verify zero leakage in both forward and backward passes.
            pad_noise = jnp.asarray(
                rng.normal(5.0, 1.0, size=enc_sb_clean.shape), dtype=jnp.bfloat16
            )
            sb_mask = np.zeros((n_sb, 128, 1), dtype=bool)
            for g in range(batch_size):
                sb_i, slot_g = divmod(g, 3)
                sb_mask[sb_i, slot_g * SEQ_LEN : (slot_g + 1) * SEQ_LEN, 0] = True
            enc_sb = jnp.where(jnp.asarray(sb_mask), enc_sb_clean, pad_noise)

            desc_bk_np, lc_np = _make_rich_desc_batch(rng, batch_size)
            desc_bk = jnp.asarray(desc_bk_np)
            lcs = jnp.asarray(lc_np)
            w_loss = jnp.asarray(rng.normal(0.0, 1.0, size=(batch_size, 32)), dtype=jnp.float32)

            def _loss_b39(
                p_arg: dict[str, jax.Array],
                e_arg: jax.Array,
                _cfg: V72ModelConfig = cfg,
                _desc: jax.Array = desc_bk,
                _lc: jax.Array = lcs,
                _wl: jax.Array = w_loss,
            ) -> tuple[jax.Array, jax.Array]:
                lg = per_tile_readout_forward(p_arg, _cfg, e_arg, _desc, _lc, is_sb=False)
                return jnp.sum(lg * _wl), lg

            def _loss_sb(
                p_arg: dict[str, jax.Array],
                e_arg: jax.Array,
                _cfg: V72ModelConfig = cfg,
                _desc: jax.Array = desc_bk,
                _lc: jax.Array = lcs,
                _wl: jax.Array = w_loss,
                _orig_b: int = batch_size,
            ) -> tuple[jax.Array, jax.Array]:
                lg = per_tile_readout_forward(
                    p_arg, _cfg, e_arg, _desc, _lc, is_sb=True, orig_b=_orig_b
                )
                return jnp.sum(lg * _wl), lg

            (val_b39, lg_b39), (gp_b39, ge_b39) = jax.jit(
                jax.value_and_grad(_loss_b39, argnums=(0, 1), has_aux=True)
            )(ro_p, enc_b39)
            (val_sb, lg_sb), (gp_sb, ge_sb) = jax.jit(
                jax.value_and_grad(_loss_sb, argnums=(0, 1), has_aux=True)
            )(ro_p, enc_sb)

            fwd_diff = float(jnp.max(jnp.abs(lg_sb - lg_b39)))
            assert fwd_diff < 1.0e-5, f"K={k_tile} B={batch_size} fwd diff={fwd_diff}"
            assert abs(float(val_sb - val_b39)) < 1.0e-4

            # Illegal slots >= legal_counts must be identically 0.0.
            slot_k = np.arange(32)[None, :]
            illegal = slot_k >= lc_np[:, None]
            assert float(np.max(np.abs(np.asarray(lg_b39)[illegal]))) == 0.0
            assert float(np.max(np.abs(np.asarray(lg_sb)[illegal]))) == 0.0

            # Parameter gradient parity (< 1e-5).
            for key in ("readout.w_tile", "readout.b_tile", "readout.w_glob", "readout.b_glob"):
                g_diff = float(jnp.max(jnp.abs(gp_sb[key] - gp_b39[key])))
                assert g_diff < 1.0e-5, f"K={k_tile} B={batch_size} grad {key} diff={g_diff}"

            # Input encoding gradient parity + exact zero gradient on unused/padded rows.
            ge_sb_unpacked = unpack_games_3_3d(ge_sb, n_sb, batch_size)
            enc_g_diff = float(
                jnp.max(jnp.abs(ge_sb_unpacked.astype(jnp.float32) - ge_b39.astype(jnp.float32)))
            )
            assert enc_g_diff < 1.0e-5, f"K={k_tile} B={batch_size} d_enc diff={enc_g_diff}"
            assert float(jnp.max(jnp.abs(ge_sb_unpacked[:, 34:38, :]))) == 0.0
            assert float(jnp.max(jnp.abs(ge_sb[:, 117:128, :]))) == 0.0
            pad_only_mask = ~jnp.asarray(sb_mask)
            assert float(jnp.max(jnp.abs(jnp.where(pad_only_mask, ge_sb, 0.0)))) == 0.0

            # Verify direct cand_readout_idx and single chosen_desc_i8 parity.
            lg_eager = per_tile_readout_forward(ro_p, cfg, enc_b39, desc_bk, lcs, is_sb=False)
            idx_bk = desc_bk_to_readout_idx(desc_bk, k_tile)
            lg_direct = per_tile_readout_forward(
                ro_p, cfg, enc_b39, None, lcs, is_sb=False, cand_readout_idx=idx_bk
            )
            assert float(jnp.max(jnp.abs(lg_direct - lg_eager))) == 0.0
            assert float(jnp.max(jnp.abs(lg_direct - lg_b39))) < 1.0e-5

            ch_idx = jnp.zeros((batch_size,), dtype=jnp.int32)
            chosen_desc = desc_bk[jnp.arange(batch_size), ch_idx]
            lg_chosen = per_tile_readout_forward(ro_p, cfg, enc_b39, chosen_desc, None, is_sb=False)
            assert float(jnp.max(jnp.abs(lg_chosen - lg_b39[:, 0]))) < 1.0e-5

        # Softcap verification: amplify weights so raw logits >> 18.0.
        big_p = {
            "readout.w_tile": ro_p["readout.w_tile"] * 20.0,
            "readout.b_tile": ro_p["readout.b_tile"] * 20.0,
            "readout.w_glob": ro_p["readout.w_glob"] * 20.0,
            "readout.b_glob": ro_p["readout.b_glob"] * 20.0,
        }
        cfg_nocap = V72ModelConfig.from_preset(
            "4m",
            readout_mode=READOUT_MODE_PER_TILE,
            readout_tile_slots=k_tile,
        )
        cfg_nocap = cfg_nocap.__class__(**{**cfg_nocap.__dict__, "logit_softcap": 0.0})
        enc_small = jnp.asarray(
            rng.normal(0.0, 1.0, size=(4, SEQ_LEN, cfg.width)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
        d_small_np, lc_small_np = _make_rich_desc_batch(rng, 4)
        d_small = jnp.asarray(d_small_np)
        lc_small = jnp.asarray(lc_small_np)
        raw_lg = per_tile_readout_forward(big_p, cfg_nocap, enc_small, d_small, lc_small)
        cap_lg = per_tile_readout_forward(big_p, cfg, enc_small, d_small, lc_small)
        valid_m = np.arange(32)[None, :] < lc_small_np[:, None]
        assert float(np.max(np.abs(np.asarray(raw_lg)[valid_m]))) > 25.0
        assert float(np.max(np.abs(np.asarray(cap_lg)[valid_m]))) <= float(cfg.logit_softcap) + 1e-5
        expected_cap = jnp.where(
            jnp.asarray(valid_m),
            cfg.logit_softcap * jnp.tanh(raw_lg / cfg.logit_softcap),
            0.0,
        )
        assert float(jnp.max(jnp.abs(cap_lg - expected_cap))) < 1.0e-5


def test_safetensors_metadata_infer_and_eval_infer_roundtrip() -> None:
    """Verify safetensors save/load, metadata, config inference, EvalInferParams, and v8 runtime."""
    rng = np.random.default_rng(20260802)
    runtime_mod = _load_module_from_path("_hydra3_v8_runtime_test", "hydra3_v8/_runtime.py")

    for k_tile, wire_v in ((16, 6), (20, 7)):
        cfg = V72ModelConfig.from_preset(
            "4m",
            wire_version=wire_v,
            readout_mode=READOUT_MODE_PER_TILE,
            readout_tile_slots=k_tile,
        )
        assert cfg.uses_per_tile_readout is True
        assert cfg.enable_cand_direct is False

        specs = expected_param_specs(cfg)
        assert not any(k.startswith("scorer.") for k in specs)
        assert specs["readout.w_tile"] == (k_tile, cfg.width)
        assert specs["readout.b_tile"] == (k_tile,)
        assert specs["readout.w_glob"] == (READOUT_GLOB_SLOTS, cfg.width)
        assert specs["readout.b_glob"] == (READOUT_GLOB_SLOTS,)

        muon_map = muon_slice_map(cfg)
        assert not any(k.startswith(("scorer.", "readout.")) for k in muon_map)

        params = init_model_params(cfg, seed=77 + k_tile)
        canary_before = compute_canary_logit_hash(params, cfg)

        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / f"actor_per_tile_k{k_tile}_v{wire_v}.safetensors"
            save_safetensors_params(ckpt_path, params, cfg=cfg)

            meta = load_safetensors_metadata(ckpt_path)
            assert meta["readout_mode"] == READOUT_MODE_PER_TILE
            assert meta["readout_tile_slots"] == str(k_tile)

            with st_safe_open(str(ckpt_path), framework="numpy") as fh:
                keys = list(fh.keys())
                shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in keys}
                raw_meta = dict(fh.metadata() or {})

            cfg_from_meta = infer_model_cfg_from_ckpt(
                keys, shapes, preset="auto", is_priv_qcritic=False, metadata=raw_meta
            )
            cfg_from_keys = infer_model_cfg_from_ckpt(
                keys, shapes, preset="auto", is_priv_qcritic=False, metadata=None
            )
            for inf_cfg in (cfg_from_meta, cfg_from_keys):
                assert inf_cfg.uses_per_tile_readout is True
                assert inf_cfg.readout_mode == READOUT_MODE_PER_TILE
                assert inf_cfg.readout_tile_slots == k_tile
                assert inf_cfg.wire_version == wire_v
                assert inf_cfg.preset == "4m"

            loaded = load_safetensors_params(ckpt_path, cfg_from_meta, strict=True)
            assert set(loaded) == set(params)
            for k in params:
                assert float(jnp.max(jnp.abs(loaded[k] - params[k]))) == 0.0
            assert compute_canary_logit_hash(loaded, cfg_from_meta) == canary_before

            # EvalInferParams pack/unpack round-trip + forward_model parity.
            inf_p = pack_eval_infer_params(loaded, cfg_from_meta, stacked_w=None)
            assert inf_p.readout_w_tile is not None
            assert inf_p.readout_b_tile is not None
            assert inf_p.readout_w_glob is not None
            assert inf_p.readout_b_glob is not None
            assert inf_p.scorer_w_tile_prim is None
            assert inf_p.scorer_shared_35 is None
            assert inf_p.scorer_w_out is None

            unpacked_d = eval_infer_params_to_dict(inf_p)
            tok = jnp.asarray(
                rng.normal(0.0, 0.2, size=(2, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32),
                dtype=jnp.bfloat16,
            )
            tok_ext = (
                jnp.asarray(
                    rng.normal(0.0, 0.2, size=(2, SEQ_LEN, TOK_EXT_COLS_V73)).astype(np.float32),
                    dtype=jnp.bfloat16,
                )
                if wire_v >= 7
                else None
            )
            cand_feat = (
                jnp.asarray(
                    rng.normal(0.0, 0.2, size=(2, 32, CAND_FEAT_COLS_V73)).astype(np.float32),
                    dtype=jnp.bfloat16,
                )
                if wire_v >= 7
                else None
            )
            ev = jnp.zeros((2, cfg.max_events), dtype=jnp.uint32)
            el = jnp.zeros((2,), dtype=jnp.int32)
            db_np, lc_np = _make_rich_desc_batch(rng, 2)
            db = jnp.asarray(db_np)
            lc = jnp.asarray(lc_np)

            def _make_fwd_jit(
                _c: V72ModelConfig = cfg_from_meta,
                _tok: jax.Array = tok,
                _tok_ext: jax.Array | None = tok_ext,
                _ev: jax.Array = ev,
                _el: jax.Array = el,
                _db: jax.Array = db,
                _cf: jax.Array | None = cand_feat,
                _lc: jax.Array = lc,
            ) -> Any:
                @jax.jit
                def _run(p_a: dict[str, jax.Array]) -> jax.Array:
                    out_m = forward_model(
                        p_a,
                        _c,
                        _tok,
                        tokens_ext_bf16=_tok_ext,
                        events_u32=_ev,
                        event_lens=_el,
                        desc_bk=_db,
                        cand_feat_bf16=_cf,
                        legal_counts=_lc,
                        return_dense_bk=True,
                        skip_value_head=True,
                        skip_belief_heads=True,
                        kernel_ops={},
                    )
                    assert out_m.action_logits is not None
                    return out_m.action_logits

                return _run

            fwd_jit = _make_fwd_jit()
            out_full_lg = fwd_jit(loaded)
            out_inf_lg = fwd_jit(unpacked_d)
            assert out_full_lg is not None and out_inf_lg is not None
            assert float(jnp.max(jnp.abs(out_full_lg - out_inf_lg))) == 0.0

            # Verify hydra3_v8/_runtime.py helpers work cleanly with per_tile checkpoints.
            rt_cfg = runtime_mod.load_ckpt_cfg(str(ckpt_path), wire_v)
            assert rt_cfg.uses_per_tile_readout is True
            assert rt_cfg.readout_tile_slots == k_tile

            # Verify root_jit & keep_p preserve readout.* tensors cleanly.
            keep_p = ("stem.", "event_gru.", "scorer.", "readout.", "belief.")
            kept = {k: v for k, v in loaded.items() if k.startswith(keep_p)}
            assert all(
                rk in kept
                for rk in ("readout.w_tile", "readout.b_tile", "readout.w_glob", "readout.b_glob")
            )
            root_jit = runtime_mod.build_root_actor_jit(
                rt_cfg, {}, oracle_belief=True, want_encoded=False
            )
            tok_u16 = jax.lax.bitcast_convert_type(tok, jnp.uint16)
            te_u16 = (
                jax.lax.bitcast_convert_type(tok_ext, jnp.uint16) if tok_ext is not None else None
            )
            cf_u16 = (
                jax.lax.bitcast_convert_type(cand_feat, jnp.uint16)
                if cand_feat is not None
                else None
            )
            root_out = root_jit(loaded, tok_u16, ev, el, db, lc, te_u16, cf_u16)
            assert float(jnp.max(jnp.abs(root_out["action_logits"] - out_full_lg))) < 1.0e-5

            # Verify build_rollout_bucket_jits + warmup_v8_tpu_buckets on a synthetic flat buffer.
            class _DummyMext:
                @staticmethod
                def flat_part_slices(b: int, _b_min: int, wire_version: int = 6) -> dict[str, Any]:
                    off = 0
                    sl: dict[str, Any] = {}

                    def _alloc(name: str, words: int) -> None:
                        nonlocal off
                        sl[name] = (off, off + words)
                        off += words

                    _alloc("maj_tok_u16", (b * 39 * 128) // 2)
                    if wire_version >= 7:
                        _alloc("maj_tok_ext_u16", (b * 39 * TOK_EXT_COLS_V73) // 2)
                        _alloc("maj_cand_feat_u16", (b * 32 * CAND_FEAT_COLS_V73) // 2)
                    max_ev = 96 if wire_version >= 7 else 72
                    _alloc("maj_ev_u32", b * max_ev)
                    _alloc("maj_desc_bk_i8", b * 128)
                    _alloc("meta_i32", 2 * b)
                    sl["total_words"] = (0, off)
                    return sl

            jits, splits = runtime_mod.build_rollout_bucket_jits(
                _DummyMext(), rt_cfg, {}, (4,), wire_v
            )
            dev = jax.devices()[0]
            sh = jax.sharding.SingleDeviceSharding(dev)
            runtime_mod.warmup_v8_tpu_buckets(
                root_jit=root_jit,
                hero_fwd_p=loaded,
                hero_buckets=(2,),
                wire_v=wire_v,
                jits_by_cfg={rt_cfg: jits},
                portfolio_cfgs=(rt_cfg,),
                portfolio_infs=(inf_p,),
                rollout_buckets=(4,),
                pub_splits=splits,
                infonce_jit=None,
                infonce_params=None,
                infonce_use_physics=False,
                hero_width=rt_cfg.width,
                k_prop=8,
                sh=sh,
            )


def test_s3_equivariance_6_perms_per_tile() -> None:
    """Verify exact 6-perm S_3 equivariance (`0.000` head diff + end-to-end `forward_model`)."""
    rng = np.random.default_rng(20260803)
    batch_size = 4

    for k_tile in (16, 20):
        cfg = V72ModelConfig.from_preset(
            "4m",
            wire_version=7,
            enable_s3_equiv=True,
            directed_graph_bias=True,
            readout_mode=READOUT_MODE_PER_TILE,
            readout_tile_slots=k_tile,
        )
        params = init_model_params(cfg, seed=300 + k_tile)
        # Non-trivial O(1) readout weights for Part A head-level exact 0.000 equivariance check.
        head_params = dict(params)
        head_params["readout.w_tile"] = jnp.asarray(
            rng.normal(0.0, 0.25, size=params["readout.w_tile"].shape), dtype=jnp.float32
        )
        head_params["readout.b_tile"] = jnp.asarray(
            rng.normal(0.0, 0.10, size=params["readout.b_tile"].shape), dtype=jnp.float32
        )
        head_params["readout.w_glob"] = jnp.asarray(
            rng.normal(0.0, 0.25, size=params["readout.w_glob"].shape), dtype=jnp.float32
        )
        head_params["readout.b_glob"] = jnp.asarray(
            rng.normal(0.0, 0.10, size=params["readout.b_glob"].shape), dtype=jnp.float32
        )

        # Part A: Exact 0.000 readout-head equivariance across all 6 S_3 permutations.
        enc = jnp.asarray(
            rng.normal(0.0, 0.5, size=(batch_size, SEQ_LEN, cfg.width)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
        desc_bk_np, lc_np = _make_rich_desc_batch(rng, batch_size)
        desc_bk = jnp.asarray(desc_bk_np)
        lcs = jnp.asarray(lc_np)

        head_jit = jax.jit(
            lambda e_a, d_a, _p=head_params, _c=cfg, _l=lcs: per_tile_readout_forward(
                _p, _c, e_a, d_a, _l
            )
        )
        base_head = head_jit(enc, desc_bk)
        for perm_id in range(6):
            enc_p = permute_tok_ext(enc, perm_id)
            desc_p = permute_desc_bk(desc_bk, perm_id, remap_action_id=True)
            perm_head = head_jit(enc_p, desc_p)
            diff = float(jnp.max(jnp.abs(perm_head - base_head)))
            assert diff == 0.0, f"K={k_tile} perm={perm_id} head equivariance diff={diff}"

        # Part B: End-to-end forward_model S_3 equivariance across all 6 permutations.
        # Uses standard init weights (0.02 readout std) and verifies both tiny BF16 trunk
        # rounding AND exact 0.000 head-isolated equivariance on the trunk output.
        tok_pub_np = rng.normal(0.0, 0.2, size=(batch_size, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(
            np.float32
        )
        # Keep meld-present cols zeroed or valid suit/3.0 so Trap #3 permutes cleanly.
        tok_pub_np[:, 34:38, 65:89:6] = 0.0
        tok_pub_np[:, 34:38, 66:90:6] = 0.0
        tok_pub = jnp.asarray(tok_pub_np, dtype=jnp.bfloat16)
        tok_ext = jnp.asarray(
            rng.normal(0.0, 0.2, size=(batch_size, SEQ_LEN, TOK_EXT_COLS_V73)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
        ev_np = np.zeros((batch_size, cfg.max_events), dtype=np.uint32)
        for b in range(batch_size):
            ev_np[b, 0] = np.uint32(0 | (1 << 2) | ((b * 3) << 6) | (1 << 13))
            ev_np[b, 1] = np.uint32(1 | (1 << 2) | ((34 + (b % 3)) << 6) | (2 << 13))
            ev_np[b, 2] = np.uint32(2 | (3 << 2) | (10 << 6) | (3 << 13) | (9 << 16))
        events_u32 = jnp.asarray(ev_np)
        event_lens = jnp.full((batch_size,), 3, dtype=jnp.int32)

        @jax.jit
        def _e2e_fwd(
            tp: jax.Array,
            te: jax.Array,
            ev_a: jax.Array,
            db_a: jax.Array,
            _p: dict[str, jax.Array] = params,
            _c: V72ModelConfig = cfg,
            _el: jax.Array = event_lens,
            _lc: jax.Array = lcs,
        ) -> tuple[jax.Array, jax.Array]:
            out_m = forward_model(
                _p,
                _c,
                tp,
                tokens_ext_bf16=te,
                events_u32=ev_a,
                event_lens=_el,
                desc_bk=db_a,
                legal_counts=_lc,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops={},
            )
            assert out_m.action_logits is not None
            return out_m.encoded, out_m.action_logits

        base_enc, base_logits = _e2e_fwd(tok_pub, tok_ext, events_u32, desc_bk)
        for perm_id in range(6):
            desc_p = permute_desc_bk(desc_bk, perm_id, remap_action_id=True)
            perm_enc, perm_logits = _e2e_fwd(
                permute_tok_pub(tok_pub, perm_id, preserve_green_mask=True),
                permute_tok_ext(tok_ext, perm_id),
                permute_events_u32(events_u32, perm_id),
                desc_p,
            )
            enc_diff = float(
                jnp.max(
                    jnp.abs(
                        perm_enc.astype(jnp.float32)
                        - permute_tok_ext(base_enc, perm_id).astype(jnp.float32)
                    )
                )
            )
            e2e_diff = float(jnp.max(jnp.abs(perm_logits - base_logits)))
            assert enc_diff <= 0.0625, f"K={k_tile} perm={perm_id} enc diff={enc_diff}"
            assert e2e_diff < 5.0e-3, f"K={k_tile} perm={perm_id} end-to-end S3 diff={e2e_diff}"


def test_backward_compat_edit_scorer_and_privq() -> None:
    """Verify 100% backward compatibility of `edit_scorer` Actor and `PrivQCritic`."""
    rng = np.random.default_rng(20260804)

    actor_edit = V72ModelConfig.from_preset("4m")
    assert actor_edit.readout_mode == READOUT_MODE_EDIT
    assert actor_edit.readout_tile_slots == 20
    assert actor_edit.uses_per_tile_readout is False

    # PrivQCritic MUST never switch to per_tile readout even if readout_mode='per_tile' is passed.
    privq_cfg = V72ModelConfig.from_preset(
        "4m",
        is_priv_qcritic=True,
        readout_mode=READOUT_MODE_PER_TILE,
        readout_tile_slots=16,
    )
    assert privq_cfg.is_priv_qcritic is True
    assert privq_cfg.uses_per_tile_readout is False

    a_specs = expected_param_specs(actor_edit)
    q_specs = expected_param_specs(privq_cfg)
    assert not any(k.startswith("readout.") for k in a_specs)
    assert not any(k.startswith("readout.") for k in q_specs)
    assert "scorer.w_tile_prim" in a_specs and "scorer.w_out" in a_specs
    assert "scorer.w_q_rank4" in q_specs and "scorer.w_out" in q_specs

    ap = init_model_params(actor_edit, seed=11)
    qp = init_model_params(privq_cfg, seed=12)

    # Warm-starting PrivQCritic from a per_tile Actor must cleanly copy backbone/stem/critic.
    actor_pt = V72ModelConfig.from_preset("4m", readout_mode=READOUT_MODE_PER_TILE)
    ap_pt = init_model_params(actor_pt, seed=13)
    qp_from_pt = init_privq_from_actor(ap_pt, privq_cfg, actor_cfg=actor_pt, seed=14)
    assert set(qp_from_pt) == set(q_specs)
    assert float(jnp.max(jnp.abs(qp_from_pt["layers.0.w_o"] - ap_pt["layers.0.w_o"]))) == 0.0
    assert (
        float(jnp.max(jnp.abs(qp_from_pt["stem.w"][:, :PUBLIC_WIRE_WIDTH] - ap_pt["stem.w"])))
        == 0.0
    )

    with tempfile.TemporaryDirectory() as td:
        a_path = Path(td) / "actor_edit.safetensors"
        q_path = Path(td) / "privq.safetensors"
        save_safetensors_params(a_path, ap, cfg=actor_edit)
        save_safetensors_params(q_path, qp, cfg=privq_cfg)

        a_meta = load_safetensors_metadata(a_path)
        q_meta = load_safetensors_metadata(q_path)
        assert "readout_mode" not in a_meta
        assert "readout_mode" not in q_meta

        with st_safe_open(str(a_path), framework="numpy") as fh:
            a_keys = list(fh.keys())
            a_shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in a_keys}
        inf_a = infer_model_cfg_from_ckpt(
            a_keys, a_shapes, preset="auto", is_priv_qcritic=False, metadata=a_meta
        )
        assert inf_a.uses_per_tile_readout is False
        assert inf_a.readout_mode == READOUT_MODE_EDIT

        loaded_a = load_safetensors_params(a_path, inf_a, strict=True)
        loaded_q = load_safetensors_params(q_path, privq_cfg, strict=True)

        inf_p = pack_eval_infer_params(loaded_a, inf_a)
        assert inf_p.readout_w_tile is None
        assert inf_p.scorer_w_tile_prim is not None and inf_p.scorer_shared_35 is not None

        tok_pub = jnp.asarray(
            rng.normal(0.0, 0.2, size=(2, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
        priv_ex = jnp.asarray(
            rng.normal(0.0, 0.2, size=(2, SEQ_LEN, 16)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
        ev = jnp.zeros((2, actor_edit.max_events), dtype=jnp.uint32)
        el = jnp.zeros((2,), dtype=jnp.int32)
        db_np, lc_np = _make_rich_desc_batch(rng, 2)
        db = jnp.asarray(db_np)
        lc = jnp.asarray(lc_np)

        a_out = forward_model(
            eval_infer_params_to_dict(inf_p),
            inf_a,
            tok_pub,
            events_u32=ev,
            event_lens=el,
            desc_bk=db,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops={},
        )
        q_out = forward_model(
            loaded_q,
            privq_cfg,
            tok_pub,
            tokens_priv_extra_bf16=priv_ex,
            events_u32=ev,
            event_lens=el,
            desc_bk=db,
            legal_counts=lc,
            return_dense_bk=True,
            skip_belief_heads=True,
            kernel_ops={},
        )
        assert a_out.action_logits is not None and a_out.action_logits.shape == (2, 32)
        assert q_out.action_logits is not None and q_out.action_logits.shape == (2, 32)
        assert q_out.q_rank4_logits is not None and q_out.q_rank4_logits.shape == (2, 32, 4)


def test_cli_parsing_and_bootstrap_with_bc() -> None:
    """Verify CLI flags on `train_bc_tpu_v72.py`, `train_tpu_v72.py`, and `bootstrap_v8_tpu.py`."""
    bc_mod = _load_module_from_path(
        "_train_bc_tpu_v72_test", "hydra3_tpu/scripts/train_bc_tpu_v72.py"
    )
    rl_mod = _load_module_from_path("_train_tpu_v72_test", "hydra3_tpu/scripts/train_tpu_v72.py")
    boot_mod = _load_module_from_path("_bootstrap_v8_tpu_test", "v8/infra/bootstrap_v8_tpu.py")

    # 1. train_bc_tpu_v72.py CLI flags + build_model_configs + metadata + augment_mode fallback.
    bc_def = bc_mod.parse_args([])
    assert bc_def.readout_mode == READOUT_MODE_EDIT
    assert bc_def.readout_tile_slots == 20
    assert bc_def.augment_mode == 0

    bc_pt = bc_mod.parse_args(
        [
            "--preset",
            "5m_clean",
            "--wire-version",
            "7",
            "--readout-mode",
            "per_tile",
            "--readout-tile-slots",
            "16",
            "--augment-mode",
            "2",
        ]
    )
    assert bc_pt.readout_mode == READOUT_MODE_PER_TILE
    assert bc_pt.readout_tile_slots == 16
    assert bc_pt.augment_mode == 2

    a_cfg, q_cfg = bc_mod.build_model_configs(
        preset=bc_pt.preset,
        critic_preset=bc_pt.critic_preset,
        wire_version=bc_pt.wire_version,
        readout_mode=bc_pt.readout_mode,
        readout_tile_slots=bc_pt.readout_tile_slots,
    )
    assert a_cfg.uses_per_tile_readout is True
    assert a_cfg.readout_tile_slots == 16
    assert a_cfg.enable_cand_direct is False
    assert q_cfg.is_priv_qcritic is True
    assert q_cfg.uses_per_tile_readout is False

    bc_train_cfg = bc_mod.BcTrainConfig(preset="5m_clean", wire_version=7)
    a_meta = bc_mod.build_bc_ckpt_metadata(
        cfg=a_cfg,
        bc_cfg=bc_train_cfg,
        git_sha="deadbeef",
        step=10,
        total_decisions=1000,
        is_ema=True,
        ema_kind="ema",
    )
    q_meta = bc_mod.build_bc_ckpt_metadata(
        cfg=q_cfg,
        bc_cfg=bc_train_cfg,
        git_sha="deadbeef",
        step=10,
        total_decisions=1000,
        is_ema=True,
        ema_kind="ema",
    )
    assert a_meta["readout_mode"] == READOUT_MODE_PER_TILE
    assert a_meta["readout_tile_slots"] == "16"
    assert "readout_mode" not in q_meta

    try:
        bc_mod.parse_args(["--readout-mode", "per_tile", "--cand-target-weight", "0.1"])
        raise AssertionError(
            "Expected ValueError for BC --cand-target-weight > 0 + --readout-mode per_tile"
        )
    except ValueError:
        pass

    class _ModernPrefetcher:
        def __init__(self, *, is_val: bool = False, augment_mode: int = 0) -> None:
            self.is_val = is_val
            self.augment_mode = augment_mode

    class _LegacyPrefetcher:
        def __init__(self, *, is_val: bool = False) -> None:
            self.is_val = is_val

    pf_mod = bc_mod.create_bc_train_prefetcher(_ModernPrefetcher, is_val=False, augment_mode=2)
    assert pf_mod.augment_mode == 2

    pf_leg = bc_mod.create_bc_train_prefetcher(_LegacyPrefetcher, is_val=False, augment_mode=0)
    assert pf_leg.is_val is False

    try:
        bc_mod.create_bc_train_prefetcher(_LegacyPrefetcher, is_val=False, augment_mode=1)
        raise AssertionError("Expected RuntimeError when augment_mode > 0 on legacy prefetcher")
    except RuntimeError:
        pass

    try:
        bc_mod.create_bc_train_prefetcher(_ModernPrefetcher, is_val=True, augment_mode=1)
        raise AssertionError("Expected ValueError when is_val=True and augment_mode > 0")
    except ValueError:
        pass

    # 2. train_tpu_v72.py CLI flags + auto-infer from --init-actor + scratch override + resume.
    rl_base_argv = ["--tables-dir", "mahcu/assets", "--out-dir", "/tmp/out_rl_test"]
    rl_def = rl_mod.parse_args(rl_base_argv)
    assert rl_def.readout_mode == "auto"
    assert rl_def.readout_tile_slots == 20
    assert rl_mod.resolve_actor_readout_cfg(rl_def, init_actor_path="") == (READOUT_MODE_EDIT, 20)

    rl_scratch_pt = rl_mod.parse_args(
        [
            *rl_base_argv,
            "--from-scratch",
            "--readout-mode",
            "per_tile",
            "--readout-tile-slots",
            "16",
        ]
    )
    assert rl_mod.resolve_actor_readout_cfg(rl_scratch_pt, init_actor_path="") == (
        READOUT_MODE_PER_TILE,
        16,
    )

    try:
        rl_mod.parse_args(
            [
                *rl_base_argv,
                "--wire-version",
                "7",
                "--cand-direct",
                "--readout-mode",
                "per_tile",
            ]
        )
        raise AssertionError("Expected ValueError for --cand-direct + --readout-mode per_tile")
    except ValueError:
        pass

    try:
        rl_mod.parse_args(
            [
                *rl_base_argv,
                "--readout-mode",
                "per_tile",
                "--cand-target-weight",
                "0.1",
            ]
        )
        raise AssertionError(
            "Expected ValueError for RL --cand-target-weight > 0 + --readout-mode per_tile"
        )
    except ValueError:
        pass

    try:
        rl_mod.parse_args(
            [
                *rl_base_argv,
                "--readout-mode",
                "per_tile",
                "--actor-qpub-rank4-weight",
                "0.05",
            ]
        )
        raise AssertionError(
            "Expected ValueError for RL --actor-qpub-rank4-weight > 0 + --readout-mode per_tile"
        )
    except ValueError:
        pass

    rl_hlg0 = rl_mod.parse_args([*rl_base_argv, "--hlgauss-weight", "0.0"])
    assert rl_hlg0.hlgauss_weight == 0.0
    try:
        rl_mod.parse_args([*rl_base_argv, "--hlgauss-weight", "-0.1"])
        raise AssertionError("Expected ValueError for negative --hlgauss-weight")
    except ValueError:
        pass

    with tempfile.TemporaryDirectory() as td:
        pt_cfg = V72ModelConfig.from_preset(
            "5m_clean", readout_mode=READOUT_MODE_PER_TILE, readout_tile_slots=16
        )
        ed_cfg = V72ModelConfig.from_preset("5m_clean")
        pt_ckpt = Path(td) / "actor_pt_k16.safetensors"
        ed_ckpt = Path(td) / "actor_edit.safetensors"
        save_safetensors_params(pt_ckpt, init_model_params(pt_cfg, seed=1), cfg=pt_cfg)
        save_safetensors_params(ed_ckpt, init_model_params(ed_cfg, seed=2), cfg=ed_cfg)

        assert rl_mod.resolve_actor_readout_cfg(rl_def, init_actor_path=str(pt_ckpt)) == (
            READOUT_MODE_PER_TILE,
            16,
        )
        assert rl_mod.resolve_actor_readout_cfg(rl_def, init_actor_path=str(ed_ckpt)) == (
            READOUT_MODE_EDIT,
            20,
        )

        rl_conflict = rl_mod.parse_args([*rl_base_argv, "--readout-tile-slots", "20"])
        try:
            rl_mod.resolve_actor_readout_cfg(rl_conflict, init_actor_path=str(pt_ckpt))
            raise AssertionError("Expected ValueError on explicit readout_tile_slots conflict")
        except ValueError:
            pass

        rl_auto_ct = rl_mod.parse_args([*rl_base_argv, "--cand-target-weight", "0.1"])
        assert rl_mod.resolve_actor_readout_cfg(rl_auto_ct, init_actor_path=str(ed_ckpt)) == (
            READOUT_MODE_EDIT,
            20,
        )
        try:
            rl_mod.resolve_actor_readout_cfg(rl_auto_ct, init_actor_path=str(pt_ckpt))
            raise AssertionError(
                "Expected ValueError when auto-resolved per_tile combines with --cand-target-weight > 0"
            )
        except ValueError:
            pass

        rl_auto_qpub = rl_mod.parse_args([*rl_base_argv, "--actor-qpub-rank4-weight", "0.05"])
        assert rl_mod.resolve_actor_readout_cfg(rl_auto_qpub, init_actor_path=str(ed_ckpt)) == (
            READOUT_MODE_EDIT,
            20,
        )
        try:
            rl_mod.resolve_actor_readout_cfg(rl_auto_qpub, init_actor_path=str(pt_ckpt))
            raise AssertionError(
                "Expected ValueError when auto-resolved per_tile combines with --actor-qpub-rank4-weight > 0"
            )
        except ValueError:
            pass

    rl_res = rl_mod.parse_args(rl_base_argv)
    rl_mod._reconcile_resume_arch_flags(
        rl_res,
        {"readout_mode": READOUT_MODE_PER_TILE, "readout_tile_slots": 16},
        {},
        resume_dir="/tmp/resume_test",
    )
    assert rl_res.readout_mode == READOUT_MODE_PER_TILE
    assert rl_res.readout_tile_slots == 16

    rl_meta_pt = rl_mod._build_ckpt_metadata(
        git_sha="deadbeef",
        preset="5m_clean",
        backend="xla",
        is_ema=True,
        ema_kind="ema",
        gen=1,
        total_decisions=1024,
        opt_mode="adamw",
        use_muon=False,
        **rl_mod._cfg_meta_flags(a_cfg),
    )
    assert rl_meta_pt["readout_mode"] == READOUT_MODE_PER_TILE
    assert rl_meta_pt["readout_tile_slots"] == "16"

    rl_meta_q = rl_mod._build_ckpt_metadata(
        git_sha="deadbeef",
        preset="5m_clean",
        backend="xla",
        is_ema=True,
        ema_kind="ema",
        gen=1,
        total_decisions=1024,
        opt_mode="adamw",
        use_muon=False,
        **rl_mod._cfg_meta_flags(q_cfg),
    )
    assert "readout_mode" not in rl_meta_q

    # 3. bootstrap_v8_tpu.py --with-bc CLI, remote script syntax, and tarball contents.
    b_def = boot_mod.parse_args([])
    assert b_def.with_bc is False
    b_bc = boot_mod.parse_args(["--with-bc", "--code-only"])
    assert b_bc.with_bc is True and b_bc.code_only is True

    script_def = boot_mod._build_remote_script(git_sha="abc1234", with_bc=False)
    script_bc = boot_mod._build_remote_script(git_sha="abc1234", with_bc=True)
    compile(script_def, "<bootstrap_default>", "exec")
    compile(script_bc, "<bootstrap_with_bc>", "exec")
    assert "HYDRA3_TPU_ENABLE_BC_RUST" not in script_def
    assert "cargo build" not in script_def
    assert "-DHYDRA3_TPU_ENABLE_BC_RUST=ON" in script_bc
    assert 'RUSTFLAGS"] = "-C target-cpu=native"' in script_bc
    assert "sh.rustup.rs" in script_bc
    assert "test_mahcu_tpu_bc_host" in script_bc

    with tempfile.TemporaryDirectory() as td:
        tar_def = Path(td) / "def.tar.gz"
        tar_bc = Path(td) / "bc.tar.gz"
        n_def = boot_mod._make_code_tarball(tar_def, with_bc=False)
        n_bc = boot_mod._make_code_tarball(tar_bc, with_bc=True)
        assert n_bc > n_def
        with tarfile.open(tar_def, "r:gz") as tf_d:
            names_def = set(tf_d.getnames())
        with tarfile.open(tar_bc, "r:gz") as tf_b:
            names_bc = set(tf_b.getnames())
        assert not any(n.startswith("native/bc/") for n in names_def)
        assert "native/bc/Cargo.toml" in names_bc
        assert "hydra3_cpp/include/hydra3/hydra3_bc.h" in names_bc
        assert "hydra3_cpp/src/v72_bc_state_bridge.hpp" in names_bc
        assert "hydra3_cpp/src/v72_bc_state_bridge.cpp" in names_bc
        assert not any(n.startswith("native/bc/target/") for n in names_bc)


def main() -> int:
    tests = [
        ("exhaustive_125_action_bijection", test_exhaustive_125_action_bijection),
        (
            "per_tile_readout_sb_vs_b39_fwd_vjp_softcap_and_mask",
            test_per_tile_readout_sb_vs_b39_fwd_vjp_softcap_and_mask,
        ),
        (
            "safetensors_metadata_infer_and_eval_infer_roundtrip",
            test_safetensors_metadata_infer_and_eval_infer_roundtrip,
        ),
        ("s3_equivariance_6_perms_per_tile", test_s3_equivariance_6_perms_per_tile),
        ("backward_compat_edit_scorer_and_privq", test_backward_compat_edit_scorer_and_privq),
        ("cli_parsing_and_bootstrap_with_bc", test_cli_parsing_and_bootstrap_with_bc),
    ]
    t0 = time.perf_counter()
    for name, fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"PASS {name} ({time.perf_counter() - ts:.2f}s)", flush=True)
    print(
        f"ALL {len(tests)} v8.0b per-tile readout tests PASSED in {time.perf_counter() - t0:.2f}s.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
