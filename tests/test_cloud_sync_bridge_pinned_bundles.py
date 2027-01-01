"""Unit tests for pinned bundle sync, VM #2 handoff hardening, and tailer dedup/cert guards."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import shutil
import struct
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BRIDGE_PATH = REPO_ROOT / "v7/v7.2/infra/cloud_sync_bridge.py"
TAILER_PATH = REPO_ROOT / "v7/v7.2/infra/clearml_v72_tailer.py"
WRAPPER_044_PATH = (
    REPO_ROOT
    / "v8/experiments/044_r12_rank1_wire7_bc_mirror_rl/code/run_v8_r12_rank1_wire7_bc_mirror_rl.py"
)


def _load_mod(name: str, path: Path) -> Any:
    if not path.is_file():
        pytest.skip(f"optional module absent: {path}")
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_st(path: Path, payload: bytes, meta: dict[str, str] | None = None) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tm = {"dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]}
    hdr_d: dict[str, Any] = {"w": tm} | ({"__metadata__": meta} if meta is not None else {})
    hdr = json.dumps(hdr_d, separators=(",", ":")).encode("utf-8")
    raw = struct.pack("<Q", len(hdr)) + hdr + payload
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _verify_bundle(bdir: Path) -> dict[str, Any]:
    tpu_root = str(REPO_ROOT / "hydra3_tpu")
    if tpu_root not in sys.path:
        sys.path.insert(0, tpu_root)
    try:
        from hydra3_tpu.cli.train_rl.resume_bundle import load_and_verify_resume_bundle

        return load_and_verify_resume_bundle(bdir)
    except ModuleNotFoundError:
        meta = json.loads((bdir / "checkpoint_meta.json").read_text("utf-8"))
        ts = json.loads((bdir / "trainer_state.json").read_text("utf-8"))
        assert int(meta["gen"]) == int(ts["gen"]) > 0
        fsha = {str(k): str(v) for k, v in meta["file_sha256"].items()}
        assert fsha and ts["file_sha256"] == fsha
        verified = {r: bdir / r for r in fsha}
        assert all(
            p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == fsha[r]
            for r, p in verified.items()
        )
        return {"gen": int(meta["gen"]), "verified_paths": verified}


def _build_bundle(root: Path, gen: int, tag: bytes) -> dict[str, str]:
    items = (
        ("actor.ema.safetensors", b"ema" + tag, {"gen": str(gen)}),
        ("actor.latest.safetensors", b"lat" + tag, None),
        ("privq.ema.safetensors", b"pq" + tag, None),
        ("actor.kl_ref.safetensors", b"kl" + tag, None),
        ("actor_opt.safetensors", b"ao" + tag, None),
        ("privq_opt.safetensors", b"po" + tag, None),
        ("eval_ref.safetensors", b"eval_ref_immutable", None),
        ("league/snap.safetensors", b"snap" + tag, None),
    )
    files = {k: _write_st(root / k, data, meta) for k, data, meta in items}
    (tv_p := root / "tv_ring_state.npz").write_bytes(b"NPZ_" + tag)
    files["tv_ring_state.npz"] = hashlib.sha256(tv_p.read_bytes()).hexdigest()
    (root / "checkpoint_meta.json").write_text(json.dumps({"gen": gen, "file_sha256": files}))
    ts = {"gen": gen, "stage_target_gens": 36864, "file_sha256": files}
    (root / "trainer_state.json").write_text(json.dumps(ts))
    (root / "CURRENT").write_text(f"{gen}\n")
    return files


def _make_dl(
    root: Path, tok: str, dl_log: list[str] | None = None, strip_rb: bool = False, corrupt: str = ""
) -> Callable[..., bool]:
    def _dl(rp: str, lp: Path, *, timeout: int = 180, expected_sha256: str = "") -> bool:
        _ = timeout
        if dl_log is not None:
            dl_log.append(rp)
        rel = rp.split(tok, 1)[1].removeprefix("resume_bundle/" if strip_rb else "")
        src = root / rel
        if not src.is_file() and not corrupt:
            return False
        raw = b"CORRUPTED" if corrupt and rel == corrupt else src.read_bytes()
        if not corrupt and expected_sha256 and hashlib.sha256(raw).hexdigest() != expected_sha256:
            return False
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_bytes(raw)
        return True

    return _dl


def test_pinned_regex_filters_tmp_and_rotating_dirs() -> None:
    rx = _load_mod("_test_cloud_sync_bridge", BRIDGE_PATH).PINNED_RESUME_BUNDLE_RE
    assert rx.match("resume_bundle_gen29440") and rx.match("resume_bundle_gen114441")
    bad = (
        ".resume_bundle_gen29440.tmp.99",
        "resume_bundle",
        "resume_bundle.prev",
        "resume_bundle_gen",
    )
    assert not any(rx.match(x) for x in bad)


def test_sync_pinned_bundle_once_self_contained_idempotent_and_hardlink_reuse(
    tmp_path: Path,
) -> None:
    bridge = _load_mod("_test_cloud_sync_bridge", BRIDGE_PATH)
    rem = tmp_path / "remote/resume_bundle_gen29440"
    _build_bundle(rem, 29440, b"_g29440")

    ldir = tmp_path / "local"
    for sub, txt in (("resume_bundle", "live"), ("resume_bundle.prev", "prev")):
        (ldir / sub).mkdir(parents=True)
        (ldir / sub / "keep.txt").write_text(txt)
    shutil.copy2(rem / "actor.ema.safetensors", ldir / "actor.ema.safetensors")
    shutil.copy2(rem / "eval_ref.safetensors", ldir / "resume_bundle/eval_ref.safetensors")
    ema_ino = (ldir / "actor.ema.safetensors").stat().st_ino
    eref_ino = (ldir / "resume_bundle/eval_ref.safetensors").stat().st_ino

    ls_calls: list[str] = []
    dl_calls: list[str] = []

    def fake_ls(rp: str, *, timeout: int = 25) -> tuple[bool, list[str], list[str], str]:
        _ = timeout
        ls_calls.append(rp)
        return True, ["league"], sorted(p.name for p in rem.iterdir() if p.is_file()), ""

    fake_dl = _make_dl(rem, "/resume_bundle_gen29440/", dl_log=dl_calls)
    res = bridge._sync_colab_pinned_bundle_once(
        "run044", "resume_bundle_gen29440", ldir, ls_fn=fake_ls, download_fn=fake_dl, sha_cache={}
    )
    assert res == (True, 7, 9) and len(ls_calls) == 1
    assert not any(c.endswith(("actor.ema.safetensors", "eval_ref.safetensors")) for c in dl_calls)
    pdir = ldir / "resume_bundle_gen29440"
    assert (pdir / "actor.ema.safetensors").stat().st_ino == ema_ino
    assert (pdir / "eval_ref.safetensors").stat().st_ino == eref_ino
    assert (ldir / "resume_bundle/keep.txt").read_text() == "live"
    assert (ldir / "resume_bundle.prev/keep.txt").read_text() == "prev"

    tmp_new = ldir / ".actor.ema.part"
    _write_st(tmp_new, b"ema_g36864", {"gen": "36864"})
    os.replace(tmp_new, ldir / "actor.ema.safetensors")
    v = _verify_bundle(pdir)
    assert v["gen"] == 29440 and "league/snap.safetensors" in v["verified_paths"]

    ls_calls.clear()
    dl_calls.clear()
    res2 = bridge._sync_colab_pinned_bundle_once(
        "run044", "resume_bundle_gen29440", ldir, ls_fn=fake_ls, download_fn=fake_dl, sha_cache={}
    )
    assert res2 == (True, 0, 0) and not ls_calls and not dl_calls


def test_sync_pinned_bundle_fails_closed_on_sha_mismatch_torn_gen_or_path_traversal(
    tmp_path: Path,
) -> None:
    bridge = _load_mod("_test_cloud_sync_bridge", BRIDGE_PATH)

    def _case(cdir: Path, *, corrupt: str = "", torn: bool = False, bad_key: str = "") -> None:
        rdir, ldir = cdir / "rem", cdir / "loc"
        ldir.mkdir(parents=True)
        files = _build_bundle(rdir, 29440, b"_c")
        if torn:
            ts = json.loads((rdir / "trainer_state.json").read_text()) | {"gen": 29568}
            (rdir / "trainer_state.json").write_text(json.dumps(ts))
        if bad_key:
            meta = json.loads((rdir / "checkpoint_meta.json").read_text())
            meta["file_sha256"][bad_key] = files["actor.ema.safetensors"]
            (rdir / "checkpoint_meta.json").write_text(json.dumps(meta))
            ts = json.loads((rdir / "trainer_state.json").read_text())
            ts["file_sha256"] = meta["file_sha256"]
            (rdir / "trainer_state.json").write_text(json.dumps(ts))

        def ls_fn(_rp: str, *, timeout: int = 25) -> tuple[bool, list[str], list[str], str]:
            _ = timeout
            return True, [], ["checkpoint_meta.json", "trainer_state.json"], ""

        dl_fn = _make_dl(rdir, "/resume_bundle_gen29440/", corrupt=corrupt)
        ok, _, _ = bridge._sync_colab_pinned_bundle_once(
            "run044", "resume_bundle_gen29440", ldir, ls_fn=ls_fn, download_fn=dl_fn
        )
        assert not ok and not (ldir / "resume_bundle_gen29440").exists()
        assert not list(ldir.glob(".resume_bundle_gen29440.staging.*"))
        assert not (cdir / "escape.bin").exists()

    _case(tmp_path / "corrupt", corrupt="actor.kl_ref.safetensors")
    _case(tmp_path / "torn", torn=True)
    _case(tmp_path / "trav_rel", bad_key="../escape.bin")
    _case(tmp_path / "trav_abs", bad_key="/tmp/escape.bin")


def test_staged_rotating_bundle_hardlinks_root_files_for_self_contained_prev(
    tmp_path: Path,
) -> None:
    bridge = _load_mod("_test_cloud_sync_bridge", BRIDGE_PATH)
    ldir = tmp_path / "loc"
    ldir.mkdir()
    last_meta: dict[str, int] = {}
    root_ns = ("actor.ema.safetensors", "actor.latest.safetensors", "privq.ema.safetensors")
    rb_ns = ("checkpoint_meta.json", "trainer_state.json", "actor.kl_ref.safetensors")
    rb_ns += ("actor_opt.safetensors", "privq_opt.safetensors", "eval_ref.safetensors")
    rb_ns += ("tv_ring_state.npz",)
    ck, rb = [(f, -1, 0, "") for f in root_ns], [(f, -1, 0, "") for f in rb_ns]
    for gen, tag in ((100, b"_100"), (200, b"_200")):
        rem = tmp_path / f"rem_{gen}"
        _build_bundle(rem, gen, tag)
        info = {"meta_gen": gen, "has_checkpoint_meta": True, "ckpts": ck}
        info |= {"league": [("snap.safetensors", -1, 0, "")], "resume_bundle": rb}
        dl_fn = _make_dl(rem, "/run044/", strip_rb=True)
        bridge._sync_colab_run_bundle_staged("run044", info, ldir, last_meta, download_fn=dl_fn)
    ino_r = (ldir / "actor.ema.safetensors").stat().st_ino
    assert ino_r == (ldir / "resume_bundle/actor.ema.safetensors").stat().st_ino
    assert _verify_bundle(ldir / "resume_bundle")["gen"] == 200
    assert _verify_bundle(ldir / "resume_bundle.prev")["gen"] == 100


def test_stale_exitcode_reconcile_and_preempted_run_exit_not_final(tmp_path: Path) -> None:
    bridge = _load_mod("_test_cloud_sync_bridge", BRIDGE_PATH)
    ldir = tmp_path / "run"
    ldir.mkdir()
    (ldir / "run_exit.json").write_text(json.dumps({"exit_code": 75, "preempted": True}))
    assert bridge._is_local_run_exited_final(ldir) is False
    (ldir / "train.exitcode").write_text("1\n")
    assert bridge._is_local_run_exited_final(ldir) is False
    assert bridge._reconcile_stale_local_exit_markers(ldir, {"train.exitcode"}) == []
    removed = bridge._reconcile_stale_local_exit_markers(ldir, {"metrics.jsonl"})
    assert set(removed) == {"train.exitcode", "run_exit.json"}
    assert not (ldir / "train.exitcode").exists() and not (ldir / "run_exit.json").exists()
    (ldir / "run_exit.json").write_text(json.dumps({"exit_code": 0, "preempted": False}))
    assert bridge._is_local_run_exited_final(ldir) is True


def test_044_wrapper_milestone_ema_kind_and_resume_eval_ref_and_pin_flag(tmp_path: Path) -> None:
    wrap = _load_mod("_test_044_wrapper", WRAPPER_044_PATH)
    args = wrap._parse_args([])
    assert args.pin_resume_gens == "29440"
    rl = tmp_path / "rl"
    rl.mkdir()
    ema = rl / "actor.ema.gen1280.safetensors"
    _write_st(ema, b"w", {"gen": "1280", "ema_kind": "train_ema"})
    assert wrap._resolve_milestone_ckpt(rl, "eval_ema", "actor.eval_ema.safetensors", 1280) is None
    _write_st(ema, b"r", {"gen": "1280", "ema_kind": "eval_ema"})
    assert wrap._resolve_milestone_ckpt(rl, "eval_ema", "actor.eval_ema.safetensors", 1280) == ema
    edm = rl / "actor.edm2_0075.gen01280.safetensors"
    _write_st(edm, b"b", {"gen": "1280", "ema_kind": "eval_ema"})
    assert wrap._resolve_milestone_ckpt(rl, "edm2_0075", "a.st", 1280) is None
    _write_st(edm, b"o", {"gen": "1280", "ema_kind": "edm2_0075"})
    assert wrap._resolve_milestone_ckpt(rl, "edm2_0075", "a.st", 1280) == edm

    swa, pq, pan = tmp_path / "swa.st", tmp_path / "pq.st", tmp_path / "panel.npz"
    t0 = wrap._build_rl_tail(args, rl, swa, pq, pan, 1280, 36864, has_res=False)
    assert "--eval-ref-ckpt" in t0 and "--pin-resume-gens 29440" in t0
    t1 = wrap._build_rl_tail(args, rl, swa, pq, pan, 2560, 36864, has_res=True)
    assert "--eval-ref-ckpt" not in t1 and "--resume-dir" in t1 and "--r12-dashboard-bc-ckpt" in t1
    mp = wrap._write_stage_manifest(rl, "zero_rl_s2", "wrap_dir", eval_every=640, gens=36864)
    assert json.loads(mp.read_text())["gens"] == 36864


def test_tailer_alert_dedup_wrapper_cert_and_tv_leak_threshold(tmp_path: Path) -> None:
    tailer = _load_mod("_test_clearml_tailer", TAILER_PATH)
    ap = tmp_path / "alerts.jsonl"
    assert tailer._read_max_existing_alert_iter(ap) == -1
    ap.write_text('{"iter": 42}\n{bad_json\n{"iter": 1500}\n{"iter": "bad"}\n')
    assert tailer._read_max_existing_alert_iter(ap) == 1500

    st = tailer.AlertState(stage="zero_rl_s2", run_id="r", publish_bus=False)
    buf = io.StringIO()
    red = dict.fromkeys(tailer.RED_RULES_ALL, 0)
    yel = {**dict.fromkeys(tailer.YELLOW_RULES_ALL, 0), "throughput_drop": 1}
    st.emit_alerts(None, buf, red, yel, ["YELLOW t1"], 500, "train", suppress_persist=True)
    assert buf.getvalue() == "" and st.total_yellow == 1
    st.emit_alerts(None, buf, red, yel, ["YELLOW t2"], 1600, "train", suppress_persist=False)
    assert len(buf.getvalue().splitlines()) == 1

    rdir, wdir = tmp_path / "v8_rl", tmp_path / "v8_wrap"
    (ev_dir := rdir / "evals").mkdir(parents=True)
    wdir.mkdir()
    (rdir / "run_manifest.json").write_text(json.dumps({"parent_wrapper": "v8_wrap"}))
    assert tailer._wrapper_cert_in_progress(rdir, ev_dir, 1280) is True
    for i in range(6):
        (ev_dir / f"cert_8k_gen01280_m{i}.json").write_text("{}")
    assert tailer._wrapper_cert_in_progress(rdir, ev_dir, 1280) is False
    (wlog := wdir / "train.log").write_text("[044-CERT] g1280 vs mortal0308\n")
    assert tailer._train_log_in_eval(wlog) and tailer._wrapper_cert_in_progress(rdir, ev_dir, 1280)

    def _tv_fired(u: float, rng: range) -> bool:
        st_tv = tailer.AlertState(stage="zero_rl_s2", run_id="tv", publish_bus=False)
        rec = {"from_scratch": False, "tv_rk4_ce": 1.0, "tv_unif_rk4_ce": u, "tv_unif_n": 512.0}
        return any(st_tv.evaluate_train_record(rec, i)[1]["tv_heldout_leakage_warn"] for i in rng)

    assert not _tv_fired(0.90, range(100, 122))
    assert not _tv_fired(0.93, range(320, 340))
    assert _tv_fired(0.905, range(320, 340))
