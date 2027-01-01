"""Atomic resume_bundle save/verify helpers for v7.2 RL training."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from hydra3_tpu.cli.train_rl.io_utils import (
    _atomic_write_text,
    _fsync_dir,
    _link_or_copy_atomic,
    _sha256_file,
)
from hydra3_tpu.safetensors_io import save_opt_state_numpy, save_safetensors_numpy


def _verify_resume_file_sha256(path: Path, expected_hashes: dict[str, str]) -> None:
    """Verify recorded SHA-256 before loading a resume_bundle file (prevents torn mid-SIGKILL resume)."""
    exp = expected_hashes.get(path.name)
    if not exp:
        return
    got = _sha256_file(path)
    if got != exp:
        raise RuntimeError(
            f"[RESUME] SHA-256 mismatch for {path}: got={got[:16]} expected={exp[:16]} "
            "(bundle was interrupted or corrupted; refusing torn resume!)"
        )


def save_resume_bundle_atomic(
    *,
    out_dir: Path,
    bundle_dir: Path,
    model_blobs: list[tuple[str, dict[str, np.ndarray], dict[str, str]]],
    opt_blobs: list[tuple[str, dict[str, np.ndarray], dict[str, str]]],
    ts_dict: dict[str, Any],
    meta_dict: dict[str, Any],
    stage_dir: Path | None = None,
    tv_ring_staged_path: Path | None = None,
    eval_ref_src: Path | None = None,
    league_dir: Path | None = None,
    active_league_paths: list[str] | None = None,
    bundle_only_model_blobs: list[tuple[str, dict[str, np.ndarray], dict[str, str]]] | None = None,
    pin_dir: Path | None = None,
) -> dict[str, str]:
    """Atomically stage and swap a complete `resume_bundle/` with `resume_bundle.prev/` backup.

    All files (weights, optimizer states, TV ring, immutable `eval_ref.safetensors`, optional
    `league/` snapshots, `trainer_state.json`, and `checkpoint_meta.json` WRITTEN LAST) are
    fsynced inside `resume_bundle.tmp/` before swapping into `resume_bundle/`. Zero in-place
    tearing on SIGKILL or Colab preemption!
    """
    own_stage = stage_dir is None
    st_dir = bundle_dir.parent / f"{bundle_dir.name}.tmp" if stage_dir is None else Path(stage_dir)
    if own_stage and st_dir.exists():
        shutil.rmtree(st_dir)
    st_dir.mkdir(parents=True, exist_ok=True)

    file_hashes: dict[str, str] = {}
    for fname, np_blob, meta in model_blobs:
        p_st = st_dir / fname
        save_safetensors_numpy(p_st, np_blob, metadata=meta)
        file_hashes[fname] = _sha256_file(p_st)
    if bundle_only_model_blobs:
        for fname, np_blob, meta in bundle_only_model_blobs:
            p_st = st_dir / fname
            save_safetensors_numpy(p_st, np_blob, metadata=meta)
            file_hashes[fname] = _sha256_file(p_st)
    for fname, opt_blob, meta in opt_blobs:
        p_st = st_dir / fname
        save_opt_state_numpy(p_st, opt_blob, metadata=meta)
        file_hashes[fname] = _sha256_file(p_st)
    if tv_ring_staged_path is not None and tv_ring_staged_path.exists():
        p_tv_dst = st_dir / "tv_ring_state.npz"
        if tv_ring_staged_path.resolve() != p_tv_dst.resolve():
            _link_or_copy_atomic(tv_ring_staged_path, p_tv_dst)
        file_hashes["tv_ring_state.npz"] = _sha256_file(p_tv_dst)

    ref_cand = eval_ref_src if eval_ref_src is not None else (bundle_dir / "eval_ref.safetensors")
    if ref_cand.exists():
        p_ref_dst = st_dir / "eval_ref.safetensors"
        if ref_cand.resolve() != p_ref_dst.resolve():
            _link_or_copy_atomic(ref_cand, p_ref_dst)
        file_hashes["eval_ref.safetensors"] = _sha256_file(p_ref_dst)

    if league_dir is not None and league_dir.is_dir():
        st_league = st_dir / "league"
        raw_active = (
            active_league_paths
            if active_league_paths is not None
            else ts_dict.get("league_ckpt_paths")
        )
        if isinstance(raw_active, list):
            active_names: set[str] = set()
            for lp_str in raw_active:
                if not lp_str:
                    continue
                lp_p = Path(str(lp_str))
                if not lp_p.is_absolute():
                    if lp_p.parent in (Path("league"), Path(".")):
                        cand = league_dir / lp_p.name
                        if cand.exists():
                            active_names.add(cand.name)
                    elif (out_dir / lp_p).exists():
                        try:
                            if (out_dir / lp_p).resolve().parent == league_dir.resolve():
                                active_names.add((out_dir / lp_p).name)
                        except OSError:
                            pass
                else:
                    try:
                        if lp_p.resolve().parent == league_dir.resolve() and lp_p.exists():
                            active_names.add(lp_p.name)
                    except OSError:
                        pass
            league_files = [
                league_dir / nm for nm in sorted(active_names) if (league_dir / nm).exists()
            ]
        else:
            league_files = sorted(league_dir.glob("*.safetensors"))
        for lp in league_files:
            dst_lp = st_league / lp.name
            _link_or_copy_atomic(lp, dst_lp)
            file_hashes[f"league/{lp.name}"] = _sha256_file(dst_lp)

    cur_gen = int(meta_dict.get("gen", ts_dict.get("gen", 0)))
    ts_full = {**ts_dict, "gen": cur_gen, "file_sha256": file_hashes}
    _atomic_write_text(st_dir / "trainer_state.json", json.dumps(ts_full, indent=2))

    # Write checkpoint_meta.json LAST inside stage_dir before atomic swap!
    m_full = {**meta_dict, "gen": cur_gen, "file_sha256": file_hashes}
    m_txt = json.dumps(m_full, indent=2)
    _atomic_write_text(st_dir / "checkpoint_meta.json", m_txt)
    _atomic_write_text(st_dir / "CURRENT", f"{cur_gen}\n")
    _fsync_dir(st_dir)

    prev_dir = bundle_dir.parent / f"{bundle_dir.name}.prev"
    if prev_dir.exists():
        shutil.rmtree(prev_dir)
    if bundle_dir.exists():
        os.rename(bundle_dir, prev_dir)
    os.rename(st_dir, bundle_dir)
    _fsync_dir(bundle_dir.parent)

    # Publish root convenience model safetensors (zero-copy hardlink) and root checkpoint_meta.json LAST.
    for fname, _, _ in model_blobs:
        _link_or_copy_atomic(bundle_dir / fname, out_dir / fname)
    _atomic_write_text(out_dir / "checkpoint_meta.json", m_txt)
    if pin_dir is not None:
        _pin_resume_bundle_atomic(bundle_dir, Path(pin_dir))
    return file_hashes


_PIN_META_ORDER: tuple[str, ...] = ("trainer_state.json", "CURRENT", "checkpoint_meta.json")


def _pin_resume_bundle_atomic(bundle_dir: Path, pin_dir: Path) -> bool:
    """Atomically snapshot `bundle_dir` into immutable `pin_dir` via hardlinks/copies.

    Uses a dot-prefixed temp directory so sync daemons never observe a partial snapshot,
    writes payload files before metadata (`checkpoint_meta.json` LAST), and refuses to
    overwrite an already-existing `pin_dir`.
    """
    if pin_dir.exists() or pin_dir.is_symlink():
        print(f"[PIN] Preserving existing immutable {pin_dir}", flush=True)
        return False
    pin_tmp = pin_dir.parent / f".{pin_dir.name}.tmp.{os.getpid()}"
    if pin_tmp.is_symlink() or pin_tmp.is_file():
        pin_tmp.unlink()
    elif pin_tmp.exists():
        shutil.rmtree(pin_tmp)
    pin_tmp.mkdir(parents=True, exist_ok=True)
    try:
        created_subdirs: set[Path] = set()
        for src_p in sorted(bundle_dir.rglob("*")):
            if not src_p.is_file():
                continue
            rel = src_p.relative_to(bundle_dir)
            if any(pt.startswith(".") for pt in rel.parts):
                continue
            if len(rel.parts) == 1 and rel.name in _PIN_META_ORDER:
                continue
            dst_p = pin_tmp / rel
            if dst_p.parent != pin_tmp:
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                cur = dst_p.parent
                while cur != pin_tmp:
                    created_subdirs.add(cur)
                    cur = cur.parent
            _link_or_copy_atomic(src_p, dst_p)
        for meta_name in _PIN_META_ORDER:
            src_m = bundle_dir / meta_name
            if src_m.is_file():
                _link_or_copy_atomic(src_m, pin_tmp / meta_name)
        for sub_d in sorted(created_subdirs, key=lambda p: len(p.parts), reverse=True):
            _fsync_dir(sub_d)
        _fsync_dir(pin_tmp)
        os.rename(pin_tmp, pin_dir)
        _fsync_dir(pin_dir.parent)
        print(f"[PIN] Pinned immutable resume bundle -> {pin_dir}", flush=True)
        return True
    except BaseException:
        if pin_tmp.exists() or pin_tmp.is_symlink():
            shutil.rmtree(pin_tmp, ignore_errors=True)
        raise


def load_and_verify_resume_bundle(resume_dir: str | Path) -> dict[str, Any]:
    """Fail-closed resume bundle verifier: checks manifest completeness, gen consistency, and SHA-256."""
    r_root = Path(resume_dir)
    if (r_root / "resume_bundle" / "checkpoint_meta.json").exists():
        r_bundle = r_root / "resume_bundle"
    elif (r_root / "resume_bundle.prev" / "checkpoint_meta.json").exists():
        r_bundle = r_root / "resume_bundle.prev"
    elif (r_root / "checkpoint_meta.json").exists() or (r_root / "trainer_state.json").exists():
        r_bundle = r_root
    else:
        raise FileNotFoundError(
            f"[RESUME] No resume_bundle or checkpoint_meta.json found under {r_root}"
        )

    meta_file = r_bundle / "checkpoint_meta.json"
    if not meta_file.exists():
        meta_file = r_root / "checkpoint_meta.json"
    if not meta_file.exists():
        raise FileNotFoundError(f"[RESUME] Missing checkpoint_meta.json under {r_root}")
    meta_d = json.loads(meta_file.read_text(encoding="utf-8"))
    if "gen" not in meta_d:
        raise RuntimeError(f"[RESUME] checkpoint_meta.json missing 'gen': {meta_file}")
    meta_gen = int(meta_d["gen"])

    ts_d: dict[str, Any] = {}
    tstate_file = r_bundle / "trainer_state.json"
    if tstate_file.exists():
        ts_d = json.loads(tstate_file.read_text(encoding="utf-8"))
        if "gen" not in ts_d or int(ts_d["gen"]) != meta_gen:
            raise RuntimeError(
                f"[RESUME] Generation mismatch between trainer_state.json (gen={ts_d.get('gen')}) "
                f"and checkpoint_meta.json (gen={meta_gen}) in {r_bundle}; refusing torn resume!"
            )

    raw_hashes = meta_d.get("file_sha256")
    if not isinstance(raw_hashes, dict) or not raw_hashes:
        raise RuntimeError(
            f"[RESUME] checkpoint_meta.json missing non-empty 'file_sha256' manifest: {meta_file}"
        )
    expected_hashes = {str(k): str(v) for k, v in raw_hashes.items()}
    if ts_d and isinstance(ts_d.get("file_sha256"), dict):
        ts_hashes = {str(k): str(v) for k, v in ts_d["file_sha256"].items()}
        if ts_hashes != expected_hashes:
            raise RuntimeError(
                f"[RESUME] file_sha256 manifest mismatch between trainer_state.json and "
                f"checkpoint_meta.json in {r_bundle}; refusing torn resume!"
            )

    # Fail-closed verification of EVERY manifest file recorded in checkpoint_meta.json["file_sha256"].
    verified_paths: dict[str, Path] = {}
    for rel_name, exp_sha in expected_hashes.items():
        p_b = r_bundle / rel_name
        p_r = r_root / rel_name
        if p_b.exists():
            p_found = p_b
        elif p_r.exists():
            p_found = p_r
        else:
            raise FileNotFoundError(
                f"[RESUME] Missing required manifest file {rel_name!r} listed in "
                f"checkpoint_meta.json['file_sha256'] under {r_root}"
            )
        got_sha = _sha256_file(p_found)
        if got_sha != exp_sha:
            raise RuntimeError(
                f"[RESUME] SHA-256 mismatch for {p_found}: got={got_sha[:16]} expected={exp_sha[:16]} "
                "(bundle was interrupted or corrupted; refusing torn resume!)"
            )
        verified_paths[rel_name] = p_found

    from_scratch_meta = bool(meta_d.get("from_scratch", ts_d.get("from_scratch", False)))
    return {
        "root": r_root,
        "bundle_dir": r_bundle,
        "meta": meta_d,
        "trainer_state": ts_d,
        "gen": meta_gen,
        "from_scratch": from_scratch_meta,
        "file_sha256": expected_hashes,
        "verified_paths": verified_paths,
    }


_KL_REF_BUNDLE_CANDIDATES: tuple[str, ...] = (
    "actor.kl_ref.safetensors",
    "actor_kl_ref.safetensors",
    "kl_ref.safetensors",
)


def _find_resume_kl_ref(resume_dir: str | Path) -> Path | None:
    """Locate a persisted KL-reference checkpoint inside `resume_dir` (bundle, prev, or root)."""
    r_root = Path(resume_dir)
    for sub in (r_root / "resume_bundle", r_root / "resume_bundle.prev", r_root):
        for fname in _KL_REF_BUNDLE_CANDIDATES:
            cand = sub / fname
            if cand.is_file():
                return cand
    return None
