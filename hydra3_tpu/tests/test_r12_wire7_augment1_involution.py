"""Report #12 pre-launch gate: wire_version=7 augment_mode=1 (m<->p) & cand_overflow gate."""

# ruff: noqa: E402
from __future__ import annotations

import importlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _k, _v in (
    ("JAX_PLATFORMS", "cpu"),
    ("CUDA_VISIBLE_DEVICES", ""),
    ("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1")),
    ("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0"),
    ("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1"),
    ("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all"),
):
    os.environ.setdefault(_k, _v)

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))
for _ext_dir in (_REPO_ROOT / "build" / "hydra3-tpu", _TPU_PKG_ROOT / "cpp" / "build"):
    if _ext_dir.is_dir() and str(_ext_dir) not in sys.path:
        sys.path.append(str(_ext_dir))

import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import MAX_EVENTS_V73, WIRE_VERSION_V73
from hydra3_tpu.s3_symmetry import (
    S3_TOKEN39_GATHER,
    permute_b1_cd1,
    permute_desc_bk,
    permute_events_u32,
    permute_priv_extra,
    permute_tok_ext,
    permute_tok_pub,
)

_TABLES_DIR = str(_REPO_ROOT / "mahcu" / "assets")
# Canonical s3_symmetry perm_id for [1, 0, 2] (Man <-> Pin swap, Sou fixed).
_PY_MP_PERM_ID = 2
_U64_MASK = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E37_79B9_7F4A_7C15
_SPLITMIX_MUL1 = 0xBF58_476D_1CE4_E5B9
_SPLITMIX_MUL2 = 0x94D0_49BB_1331_11EB
_SPLITMIX_SEED_XOR = 0xA076_1D64_78BD_642F

_BATCH_TENSOR_KEYS: tuple[str, ...] = (
    "tok_pub_u16",
    "priv_extra_u16",
    "tok_ext_u16",
    "cand_feat_u16",
    "events_u32",
    "event_lens_i32",
    "cand_desc_i8",
    "cand_mask_u8",
    "chosen_idx_i32",
    "actor_weight_f32",
    "forced_u8",
    "final_rank4_u8",
    "kyoku_dpts_f32",
    "critic_mask_f32",
    "b1_target_u8",
    "b2_wait_u8",
    "b2_danger_u8",
)
_INVARIANT_KEYS: tuple[str, ...] = (
    "event_lens_i32",
    "cand_mask_u8",
    "forced_u8",
    "final_rank4_u8",
    "kyoku_dpts_f32",
    "actor_weight_f32",
    "critic_mask_f32",
)


def _mjai_jsonl(events: list[dict[str, Any]]) -> str:
    return "\n".join(json.dumps(ev, separators=(",", ":")) for ev in events) + "\n"


def _kyoku_ev(hdr: tuple[int, int, list[int], str], hands: tuple[str, ...]) -> dict[str, Any]:
    kyoku, oya, scores, dora = hdr
    return {
        "type": "start_kyoku",
        "bakaze": "E",
        "kyoku": kyoku,
        "honba": 0,
        "kyoutaku": 0,
        "oya": oya,
        "scores": scores,
        "dora_marker": dora,
        "tehais": [h.split() for h in hands],
    }


def _td(actor: int, draw: str, disc: str, tg: bool = True) -> list[dict[str, Any]]:
    return [
        {"type": "tsumo", "actor": actor, "pai": draw},
        {"type": "dahai", "actor": actor, "pai": disc, "tsumogiri": tg},
    ]


def _riichi_td(actor: int, draw: str, disc: str, tg: bool) -> list[dict[str, Any]]:
    return [
        {"type": "tsumo", "actor": actor, "pai": draw},
        {"type": "reach", "actor": actor},
        {"type": "dahai", "actor": actor, "pai": disc, "tsumogiri": tg},
        {"type": "reach_accepted", "actor": actor},
    ]


def _call_ev(
    kind: str, actor: int, target: int, pai: str, consumed: str, disc: str | None = None
) -> list[dict[str, Any]]:
    ev: dict[str, Any] = {
        "type": kind,
        "actor": actor,
        "target": target,
        "pai": pai,
        "consumed": consumed.split(),
    }
    if disc is None:
        return [ev]
    return [ev, {"type": "dahai", "actor": actor, "pai": disc, "tsumogiri": False}]


def _end_ryukyoku(scores: list[int]) -> list[dict[str, Any]]:
    return [
        {"type": "ryukyoku", "reason": "fanpai", "scores": scores},
        {"type": "end_kyoku"},
        {"type": "end_game"},
    ]


_S25 = [25000, 25000, 25000, 25000]
_S33 = [33000, 17000, 25000, 25000]
_S36 = [36000, 25000, 14000, 25000]

# Game 1: Chi (Man), Pon with red 5mr, Daiminkan (Sou), Kakan (Man), multi-dora (Man/Pin/Honor).
_GAME_MELDS_DORA_RED5 = _mjai_jsonl(
    [
        {"type": "start_game", "names": ["p0", "p1", "p2", "p3"]},
        _kyoku_ev(
            (1, 0, _S25, "4m"),
            (
                "2m 3m 4m 5m 6m 7m 2p 3p 4p 5sr 6s 7s E",
                "5mr 5m 1p 2p 3p 7p 8p 9p 1s 7s 8s 9s S",
                "1m 1m 1p 2p 3p 4p 5pr 6p 7p 8p 9p W N",
                "2m 3m 4m 7m 8m 9m 1s 1s 1s 7p 8p 9p C",
            ),
        ),
        *_td(0, "9s", "5m", False),
        *_call_ev("pon", 1, 0, "5m", "5mr 5m", "1s"),
        *_call_ev("kan", 3, 1, "1s", "1s 1s 1s"),
        {"type": "dora", "dora_marker": "9p"},
        *_td(3, "C", "2m", False),
        *_call_ev("chi", 0, 3, "2m", "3m 4m", "9s"),
        {"type": "tsumo", "actor": 1, "pai": "5m"},
        {"type": "kakan", "actor": 1, "pai": "5m", "consumed": ["5mr", "5m", "5m"]},
        {"type": "dora", "dora_marker": "E"},
        *_td(1, "S", "S"),
        *_td(2, "W", "W"),
        *_end_ryukyoku([27000, 23000, 26000, 24000]),
    ]
)

# Game 2: Two kyokus with fused Riichi, red 5mr/5pr, Pon, Ron deltas, Pin dora, forced turns.
_GAME_TWO_KYOKU_RIICHI_RON = _mjai_jsonl(
    [
        {"type": "start_game", "names": ["Alice", "Bob", "Carol", "Dave"]},
        _kyoku_ev(
            (1, 0, _S25, "N"),
            (
                "2m 3m 4m 5mr 6m 7m 2p 3p 4p 5s 6s 7s E",
                "1m 1m P P P P 1s 2s 3s 7s 8s 9s S",
                "8m 9m 1p 2p 3p 4p 5pr 6p 7p 8p 9p W F",
                "2m 3m 4m 7m 8m 9m 1s 2s 3s 7p 8p 9p C",
            ),
        ),
        *_riichi_td(0, "1m", "1m", True),
        *_call_ev("pon", 1, 0, "1m", "1m 1m", "S"),
        *_td(2, "W", "W"),
        *_td(3, "C", "C"),
        *_td(0, "9p", "9p"),
        *_td(1, "E", "E"),
        {"type": "hora", "actor": 0, "target": 1, "pai": "E", "deltas": [8000, -8000, 0, 0]},
        {"type": "end_kyoku"},
        _kyoku_ev(
            (2, 1, _S33, "2p"),
            (
                "1m 2m 3m 4m 5m 6m 1s 2s 3s 7s 8s 9s E",
                "2p 3p 4p 5pr 6p 7p 2s 3s 4s 7m 8m 9m S",
                "1m 2m 3m 7m 8m 9m 1p 2p 3p 7p 8p 9p W",
                "4m 5m 6m 7m 8m 9m 4s 5s 6s 7s 8s 9s N",
            ),
        ),
        *_td(1, "9p", "S", False),
        *_td(2, "W", "W"),
        *_end_ryukyoku(_S33),
    ]
)

# Game 3: Fused Riichi tedashi + Honor Pon + 6-green-tile Ryuuiisou-safe kyoku.
_GAME_TEDASHI_RIICHI_AND_GREEN = _mjai_jsonl(
    [
        {"type": "start_game", "names": ["G0", "G1", "G2", "G3"]},
        _kyoku_ev(
            (1, 0, _S25, "4m"),
            (
                "1m 2m 3m 1p 2p 3p 1s 2s 3s 5mr 5m E S",
                "E E 4m 6m 8m 4p 6p 8p 4s 6s 8s N C",
                "1m 3m 7m 1p 3p 7p 1s 3s 7s S N P F",
                "2m 4m 9m 2p 4p 9p 2s 4s 9s W N P F",
            ),
        ),
        *_td(0, "W", "E", False),
        *_call_ev("pon", 1, 0, "E", "E E", "C"),
        *_td(2, "C", "C"),
        *_td(3, "C", "C"),
        *_riichi_td(0, "S", "W", False),
        *_td(1, "P", "P"),
        *_td(2, "F", "S", False),
        {"type": "hora", "actor": 0, "target": 2, "pai": "S", "scores": _S36},
        {"type": "end_kyoku"},
        _kyoku_ev(
            (2, 1, _S36, "2s"),
            (
                "2s 3s 4s 6s 8s F 1m 2m 3m 4m 5m 6m E",
                "1p 2p 3p 4p 5p 6p 7p 8p 9p 1m 2m 3m S",
                "1m 2m 3m 7m 8m 9m 1p 2p 3p 7p 8p 9p W",
                "4m 5m 6m 7m 8m 9m 1s 5s 7s 9s P P N",
            ),
        ),
        *_td(1, "9m", "9m"),
        *_td(2, "W", "W"),
        *_end_ryukyoku(_S36),
    ]
)

_SYNTHETIC_GAMES: tuple[tuple[str, str], ...] = (
    ("melds_dora_red5", _GAME_MELDS_DORA_RED5),
    ("two_kyoku_riichi_ron", _GAME_TWO_KYOKU_RIICHI_RON),
    ("tedashi_riichi_green", _GAME_TEDASHI_RIICHI_AND_GREEN),
)


def _import_ext() -> Any:
    mext = importlib.import_module("_mahcu_tpu_ext")
    if not getattr(mext, "HAS_BC_RUST", False):
        raise RuntimeError("_mahcu_tpu_ext was built without HAS_BC_RUST=True")
    return mext


def _bit_eq(a: np.ndarray, b: np.ndarray) -> bool:
    if a.dtype == np.float32:
        return bool(np.array_equal(a.view(np.uint32), b.view(np.uint32)))
    return bool(np.array_equal(a, b))


def _swap_mjai_tile_mp(tile: str) -> str:
    if (
        (len(tile) == 2 or (len(tile) == 3 and tile[2] == "r"))
        and tile[0].isdigit()
        and tile[1] in ("m", "p")
    ):
        return tile[0] + ("p" if tile[1] == "m" else "m") + tile[2:]
    return tile


def _swap_mjai_jsonl_mp(text: str) -> str:
    out: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        for key in ("pai", "dora_marker"):
            if isinstance(obj.get(key), str):
                obj[key] = _swap_mjai_tile_mp(obj[key])
        for key in ("consumed", "ura_markers", "uradora_markers"):
            if isinstance(obj.get(key), list):
                obj[key] = [_swap_mjai_tile_mp(x) if isinstance(x, str) else x for x in obj[key]]
        if isinstance(obj.get("tehais"), list):
            obj["tehais"] = [
                [_swap_mjai_tile_mp(t) if isinstance(t, str) else t for t in hand]
                for hand in obj["tehais"]
            ]
        out.append(json.dumps(obj, separators=(",", ":")))
    return "\n".join(out) + "\n"


def _rust_pick_mp_perm_seeded(seed: int, game_idx: int, dec_idx: int) -> int:
    """Exact mirror of Rust `pick_s3_perm_seeded(..., S3GuardMode::MpOnly)`."""
    z = (
        (
            seed
            + ((game_idx * _SPLITMIX_GAMMA) & _U64_MASK)
            + ((dec_idx * _SPLITMIX_MUL1) & _U64_MASK)
        )
        & _U64_MASK
    ) ^ _SPLITMIX_SEED_XOR
    z = ((z ^ (z >> 30)) * _SPLITMIX_MUL1) & _U64_MASK
    z = ((z ^ (z >> 27)) * _SPLITMIX_MUL2) & _U64_MASK
    return int(((z ^ (z >> 31)) & _U64_MASK) & 1)


def _write_game(dir_path: Path, idx: int, body: str) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    (dir_path / f"2024010100gm-00a9-0000-{idx:08d}.jsonl").write_text(body, encoding="utf-8")


def _drain_bc_stream(
    mext: Any,
    train_dirs: list[str],
    *,
    val_dirs: list[str] | None = None,
    augment_mode: int = 0,
    is_val: bool = False,
    seed: int = 20261230,
    max_cands: int = 32,
    privq_batch_size: int = 0,
    critic_subsample_kyoku: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, int], list[dict[str, int]]]:
    """Drain all valid actor rows (and optional PrivQ slots) deterministically."""
    pf = mext.BcTpuPrefetcher(
        tables_dir=_TABLES_DIR,
        train_dirs=train_dirs,
        val_dirs=val_dirs or [],
        batch_size=64,
        wire_version=WIRE_VERSION_V73,
        max_events=MAX_EVENTS_V73,
        max_cands=max_cands,
        reservoir_decisions=0,
        chunk_decisions=256,
        rust_workers=1,
        encode_workers=2,
        seed=seed,
        tenhou_00a9_only=True,
        privq_factorization_a=True,
        critic_subsample_kyoku=critic_subsample_kyoku,
        is_val=is_val,
        epochs=1,
        drop_forced=False,
        privq_batch_size=privq_batch_size,
        augment_mode=augment_mode,
    )
    chunks: dict[str, list[np.ndarray]] = {k: [] for k in _BATCH_TENSOR_KEYS}
    privq_batches: list[dict[str, int]] = []
    stats = {"valid_count": 0, "mismatches": 0, "actor_cand_overflow": 0, "privq_cand_overflow": 0}

    def _drain_privq(wait: bool) -> None:
        while privq_batch_size > 0:
            pq = pf.pop_privq_batch(wait)
            if pq is None:
                break
            assert "cand_overflow_count" in pq and isinstance(pq["cand_overflow_count"], int)
            ovf = int(pq["cand_overflow_count"])
            stats["privq_cand_overflow"] += ovf
            privq_batches.append(
                {"valid_count": int(pq["valid_count"]), "cand_overflow_count": ovf}
            )
            pf.release_privq_slot(int(pq["slot_id"]))

    try:
        while True:
            b = pf.pop_batch()
            if b is None:
                break
            assert "cand_overflow_count" in b and isinstance(b["cand_overflow_count"], int)
            n = int(b["valid_count"])
            stats["valid_count"] += n
            stats["mismatches"] += int(b["mismatches"])
            stats["actor_cand_overflow"] += int(b["cand_overflow_count"])
            for k in _BATCH_TENSOR_KEYS:
                if b[k] is not None:
                    chunks[k].append(np.array(b[k][:n], copy=True))
            pf.release_slot(int(b["slot_id"]))
            _drain_privq(False)
        _drain_privq(True)
        stats["cand_overflow_total"] = int(pf.cand_overflow_total())
    finally:
        pf.close()

    merged = {k: np.concatenate(v, axis=0) for k, v in chunks.items() if v}
    return merged, stats, privq_batches


def _assert_s3_mp_wire7_equivariance(
    orig: dict[str, np.ndarray], swapped: dict[str, np.ndarray], label: str
) -> None:
    """Verify Python s3_symmetry (perm_id=2: m<->p) matches raw-swapped wire-7 replay bit-for-bit."""
    n = int(orig["tok_pub_u16"].shape[0])
    assert int(swapped["tok_pub_u16"].shape[0]) == n
    checks = (
        (
            "tok_pub_u16",
            permute_tok_pub(
                jnp.asarray(orig["tok_pub_u16"]), _PY_MP_PERM_ID, preserve_green_mask=True
            ),
        ),
        ("priv_extra_u16", permute_priv_extra(jnp.asarray(orig["priv_extra_u16"]), _PY_MP_PERM_ID)),
        ("tok_ext_u16", permute_tok_ext(jnp.asarray(orig["tok_ext_u16"]), _PY_MP_PERM_ID)),
        ("events_u32", permute_events_u32(jnp.asarray(orig["events_u32"]), _PY_MP_PERM_ID)),
        ("b1_target_u8", permute_b1_cd1(jnp.asarray(orig["b1_target_u8"]), _PY_MP_PERM_ID)),
    )
    for k, exp_arr in checks:
        assert np.array_equal(swapped[k], np.asarray(exp_arr)), f"{label}: {k} m<->p mismatch"

    gather34 = np.asarray(S3_TOKEN39_GATHER[_PY_MP_PERM_ID, :34], dtype=np.int32)
    assert np.array_equal(swapped["b2_wait_u8"], orig["b2_wait_u8"][:, :, gather34]), (
        f"{label}: b2w"
    )
    assert np.array_equal(swapped["b2_danger_u8"], orig["b2_danger_u8"][:, :, gather34]), (
        f"{label}: b2d"
    )
    for k in _INVARIANT_KEYS:
        assert _bit_eq(swapped[k], orig[k]), f"{label}: invariant {k} mismatch"

    perm_desc = np.asarray(
        permute_desc_bk(jnp.asarray(orig["cand_desc_i8"]), _PY_MP_PERM_ID, remap_action_id=True)
    )
    for r in range(n):
        lc = int(np.sum(orig["cand_mask_u8"][r]))
        assert lc == int(np.sum(swapped["cand_mask_u8"][r]))
        order = np.argsort(perm_desc[r, :lc, 0].astype(np.uint8), kind="stable")
        assert np.array_equal(swapped["cand_desc_i8"][r, :lc], perm_desc[r, order]), f"{label}[{r}]"
        assert np.array_equal(swapped["cand_desc_i8"][r, lc:], orig["cand_desc_i8"][r, lc:])
        assert np.array_equal(swapped["cand_feat_u16"][r, :lc], orig["cand_feat_u16"][r, order]), (
            f"{label}[{r}]: cand_feat_u16"
        )
        assert np.array_equal(swapped["cand_feat_u16"][r, lc:], orig["cand_feat_u16"][r, lc:])
        ch_o = int(orig["chosen_idx_i32"][r])
        ch_s = int(swapped["chosen_idx_i32"][r])
        assert 0 <= ch_o < lc and 0 <= ch_s < lc
        assert np.array_equal(swapped["cand_desc_i8"][r, ch_s], perm_desc[r, ch_o])


def test_r12_wire7_augment1_mp_involution_and_replay_equivalence() -> None:
    """Prove exact wire-7 m<->p involution & replay equivalence across all 17 batch tensors."""
    mext = _import_ext()
    seed = 20261230
    total_perm0, total_perm1 = 0, 0
    saw_fused_riichi, saw_meld_event, saw_nonzero_b2 = False, False, False

    with tempfile.TemporaryDirectory(prefix="hydra3_r12_w7_aug1_") as tmp:
        root = Path(tmp)
        for game_name, mjai_orig in _SYNTHETIC_GAMES:
            mjai_swap = _swap_mjai_jsonl_mp(mjai_orig)
            assert _swap_mjai_jsonl_mp(mjai_swap) == mjai_orig, f"{game_name}: MJAI swap involution"
            d_orig, d_swap = root / f"{game_name}_orig", root / f"{game_name}_swap"
            _write_game(d_orig, 1, mjai_orig)
            _write_game(d_swap, 1, mjai_swap)

            orig_off, st_oo, _ = _drain_bc_stream(mext, [str(d_orig)], augment_mode=0, seed=seed)
            swap_off, st_so, _ = _drain_bc_stream(mext, [str(d_swap)], augment_mode=0, seed=seed)
            orig_aug1, st_oa, _ = _drain_bc_stream(mext, [str(d_orig)], augment_mode=1, seed=seed)
            swap_aug1, st_sa, _ = _drain_bc_stream(mext, [str(d_swap)], augment_mode=1, seed=seed)

            n = st_oo["valid_count"]
            assert n > 0
            for st in (st_oo, st_so, st_oa, st_sa):
                assert st["valid_count"] == n and st["mismatches"] == 0
                assert st["actor_cand_overflow"] == 0 and st["cand_overflow_total"] == 0

            ev_kinds = (orig_off["events_u32"] >> np.uint32(2)) & np.uint32(0xF)
            saw_meld_event = saw_meld_event or bool(np.any((ev_kinds >= 3) & (ev_kinds <= 7)))
            chosen_aids = orig_off["cand_desc_i8"][
                np.arange(n), orig_off["chosen_idx_i32"], 0
            ].astype(np.uint8)
            saw_fused_riichi = saw_fused_riichi or bool(np.any(chosen_aids >= 87))
            saw_nonzero_b2 = saw_nonzero_b2 or bool(
                np.any(orig_off["b2_wait_u8"] != 0) or np.any(orig_off["b2_danger_u8"] != 0)
            )

            _assert_s3_mp_wire7_equivariance(orig_off, swap_off, game_name)
            for r in range(n):
                p = _rust_pick_mp_perm_seeded(seed, 0, r)
                exp_oa, exp_sa = (orig_off, swap_off) if p == 0 else (swap_off, orig_off)
                total_perm0 += int(p == 0)
                total_perm1 += int(p == 1)
                for k in _BATCH_TENSOR_KEYS:
                    assert _bit_eq(orig_aug1[k][r], exp_oa[k][r]), f"{game_name}[{r}] aug1 {k}"
                    assert _bit_eq(swap_aug1[k][r], exp_sa[k][r]), f"{game_name}[{r}] inv {k}"

    assert total_perm0 >= 5 and total_perm1 >= 5
    assert saw_meld_event and saw_fused_riichi and saw_nonzero_b2


def test_r12_wire7_val_stream_disables_augment() -> None:
    """Validation stream (is_val=True) must be bit-identical for augment_mode in {0, 1, 2}."""
    mext = _import_ext()
    with tempfile.TemporaryDirectory(prefix="hydra3_r12_w7_val_") as tmp:
        root = Path(tmp)
        train_dir, val_dir = root / "train", root / "val"
        for idx, (_, body) in enumerate(_SYNTHETIC_GAMES, start=1):
            _write_game(train_dir, idx, body)
            _write_game(val_dir, 100 + idx, body)

        ref, st0, _ = _drain_bc_stream(
            mext, [str(train_dir)], val_dirs=[str(val_dir)], augment_mode=0, is_val=True, seed=9911
        )
        assert st0["valid_count"] > 0 and st0["mismatches"] == 0 and st0["cand_overflow_total"] == 0
        for aug in (1, 2):
            got, st, _ = _drain_bc_stream(
                mext,
                [str(train_dir)],
                val_dirs=[str(val_dir)],
                augment_mode=aug,
                is_val=True,
                seed=9911,
            )
            assert st == st0, f"is_val=True augment_mode={aug} stats differ"
            for k in _BATCH_TENSOR_KEYS:
                assert _bit_eq(got[k], ref[k]), f"is_val=True augment_mode={aug}: {k} differs"


def test_r12_cand_overflow_gate_bc_and_ext_eval() -> None:
    """Verify cand_overflow_count/cand_overflow_total() on BcTpuPrefetcher and ExtEvalPool."""
    mext = _import_ext()
    with tempfile.TemporaryDirectory(prefix="hydra3_r12_w7_ovf_") as tmp:
        train_dir = Path(tmp) / "train"
        for idx, (_, body) in enumerate(_SYNTHETIC_GAMES, start=1):
            _write_game(train_dir, idx, body)

        ref32, st32, _ = _drain_bc_stream(
            mext, [str(train_dir)], augment_mode=1, max_cands=32, seed=4242
        )
        assert st32["valid_count"] > 0 and st32["mismatches"] == 0
        expected_ovf = int(np.sum(np.sum(ref32["cand_mask_u8"], axis=-1) > 2))
        assert expected_ovf > 0

        for mc, exp_actor in ((32, 0), (2, expected_ovf)):
            _, st_in, _ = _drain_bc_stream(
                mext, [str(train_dir)], augment_mode=1, max_cands=mc, seed=4242
            )
            assert st_in["actor_cand_overflow"] == exp_actor
            assert st_in["cand_overflow_total"] == exp_actor

            _, st_pq, pq_rows = _drain_bc_stream(
                mext,
                [str(train_dir)],
                augment_mode=1,
                max_cands=mc,
                seed=4242,
                privq_batch_size=4,
                critic_subsample_kyoku=True,
            )
            assert pq_rows and st_pq["actor_cand_overflow"] == exp_actor
            assert (st_pq["privq_cand_overflow"] > 0) == (exp_actor > 0)
            assert (
                st_pq["cand_overflow_total"]
                == st_pq["actor_cand_overflow"] + st_pq["privq_cand_overflow"]
            )

    pool = mext.ExtEvalPool(
        _TABLES_DIR, 8, 1, 2, "v72", False, False, WIRE_VERSION_V73, WIRE_VERSION_V73
    )
    assert int(pool.cand_overflow_total()) == 0
    pool.reset_ext_eval(91000, 8, False, True, False, "v72")
    prep = pool.prepare_cohort_initial(0, [8], [8])
    for _ in range(16):
        if bool(prep["cohort_done"]):
            break
        n_h, n_o = int(prep["n_hero"]), int(prep["n_opp"])
        h_idx = np.zeros((n_h,), dtype=np.int32) if n_h > 0 else None
        o_idx = np.zeros((n_o,), dtype=np.int32) if n_o > 0 else None
        prep = pool.step_and_prepare_v72(0, h_idx, o_idx, [8], [8], False)
    assert int(pool.cand_overflow_total()) == 0


def main() -> int:
    for fn in (
        test_r12_wire7_augment1_mp_involution_and_replay_equivalence,
        test_r12_wire7_val_stream_disables_augment,
        test_r12_cand_overflow_gate_bc_and_ext_eval,
    ):
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
