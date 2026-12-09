#!/usr/bin/env python3
"""Unit tests for scripts/cluster/autonomous_pipeline_driver.py."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

CLUSTER_DIR = Path(__file__).resolve().parent
if str(CLUSTER_DIR) not in sys.path:
    sys.path.insert(0, str(CLUSTER_DIR))

import autonomous_pipeline_driver as apd  # noqa: E402
import run_phase5b_exploiters as p5b  # noqa: E402


def _write_fake_safetensors(path: Path, updates: int) -> None:
    hdr = json.dumps({"__metadata__": {"updates": str(updates)}}).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(hdr)) + hdr)


class AutonomousPipelineTests(unittest.TestCase):
    def test_companion_verification_and_copy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src" / "latest.safetensors"
            _write_fake_safetensors(src, 420)
            _write_fake_safetensors(root / "src" / "latest.ema.safetensors", 420)
            _write_fake_safetensors(root / "src" / "latest.priv.safetensors", 420)
            _write_fake_safetensors(root / "src" / "latest.priv_ema.safetensors", 420)
            ok, u, msg = apd.verify_checkpoint_and_companions(src)
            self.assertTrue(ok, msg)
            self.assertEqual(u, 420)

            # Corrupt companion mismatch must be caught.
            _write_fake_safetensors(root / "src" / "latest.ema.safetensors", 415)
            ok2, _, msg2 = apd.verify_checkpoint_and_companions(src)
            self.assertFalse(ok2)
            self.assertIn("mismatch", msg2)

            # Fix and test atomic companion copy.
            _write_fake_safetensors(root / "src" / "latest.ema.safetensors", 420)
            dst = root / "dst" / "copied.safetensors"
            apd.copy_ckpt_with_companions(src, dst)
            self.assertTrue((root / "dst" / "copied.ema.safetensors").exists())
            ok3, u3, _ = apd.verify_checkpoint_and_companions(dst)
            self.assertTrue(ok3)
            self.assertEqual(u3, 420)

    def test_sha_verification_mismatch_fails_fast(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_bin = root / "hydra3"
            fake_bin.write_bytes(b"ELF_FAKE_BINARY")
            good_sha = apd.sha256_file(fake_bin)
            out_bin, _ = apd.stage_nvme_assets(
                fake_bin, good_sha, root / "missing.tar", root / "work", dry_run=True
            )
            self.assertEqual(out_bin, fake_bin)
            with self.assertRaises(RuntimeError):
                apd.stage_nvme_assets(
                    fake_bin, "0" * 64, root / "missing.tar", root / "work", dry_run=True
                )

    def test_active_lock_stale_cleanup_and_handoff_detect(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pr = root / "pipeline"
            s2 = root / "s2"
            pr.mkdir()
            s2.mkdir()
            (pr / ".active_job.lock").write_text(json.dumps({"job_id": "999999"}), encoding="utf-8")
            with mock.patch.object(apd, "slurm_job_is_active", return_value=False):
                lk = apd.ActiveJobLock(pr, s2, "100001")
                lk.acquire()
                self.assertTrue((pr / ".active_job.lock").exists())
                self.assertIsNone(lk.handoff_requested_by_other())
                apd._atomic_write_json(
                    pr / ".handoff_request.json", {"requested_by": "100002", "ts_unix": 1.0}
                )
                with mock.patch.object(apd, "slurm_job_is_active", return_value=True):
                    self.assertEqual(lk.handoff_requested_by_other(), "100002")
                lk.release()
                self.assertFalse((pr / ".active_job.lock").exists())

    def test_red_circuit_breaker_halts_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pr = root / "pipeline"
            fake_bin = root / "bin" / "hydra3"
            fake_bin.parent.mkdir(parents=True)
            fake_bin.write_bytes(b"bin")
            plan = apd.default_plan(root, fake_bin, apd.sha256_file(fake_bin))
            plan["auto_chain_sbatch"] = False
            plan_p = pr / "pipeline_plan.json"
            apd._atomic_write_json(plan_p, plan)

            s2_dir = Path(plan["stage2"]["run_dir"])
            (s2_dir / "ckpts").mkdir(parents=True)
            _write_fake_safetensors(s2_dir / "ckpts" / "bc_anchor.safetensors", 0)
            (s2_dir / "metrics.jsonl").write_text(
                '{"event":"ppo_gen","generation":1}\n', encoding="utf-8"
            )

            with mock.patch.object(apd, "run_audit_check", return_value=("RED", ["NAN_LOSS"], [])):
                drv = apd.AutonomousPipelineDriver(
                    plan_p, pr, root / "work", "200001", dry_run=True
                )
                rc = drv.run()
            self.assertEqual(rc, 2)
            self.assertTrue((pr / "PIPELINE_HALTED_RED.json").exists())

            # Second job must refuse to run while RED sentinel exists.
            drv2 = apd.AutonomousPipelineDriver(plan_p, pr, root / "work", "200002", dry_run=True)
            self.assertEqual(drv2.run(), 2)

    def test_dry_run_full_stage_progression(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pr = root / "pipeline"
            fake_bin = root / "bin" / "hydra3"
            fake_bin.parent.mkdir(parents=True)
            fake_bin.write_bytes(b"bin")
            plan = apd.default_plan(root, fake_bin, apd.sha256_file(fake_bin))
            plan["auto_chain_sbatch"] = False
            plan["phase5b"]["cycles"] = 1
            plan_p = pr / "pipeline_plan.json"
            apd._atomic_write_json(plan_p, plan)

            s2_dir = Path(plan["stage2"]["run_dir"])
            (s2_dir / "ckpts").mkdir(parents=True)
            _write_fake_safetensors(s2_dir / "ckpts" / "bc_anchor.safetensors", 0)

            with (
                mock.patch.object(apd, "run_audit_check", return_value=("HEALTHY", [], [])),
                mock.patch.object(
                    apd.subprocess,
                    "run",
                    return_value=mock.Mock(returncode=0, stdout="", stderr=""),
                ),
            ):
                drv = apd.AutonomousPipelineDriver(
                    plan_p, pr, root / "work", "300001", dry_run=True
                )
                rc = drv.run()
            self.assertEqual(rc, 0)
            st = json.loads((pr / "pipeline_state.json").read_text(encoding="utf-8"))
            self.assertEqual(st["stage"], "completed")
            self.assertTrue((pr / "FINAL_CHAMPION_REPORT.json").exists())

    def test_h2h_pt10_neutral_baseline_promotion(self) -> None:
        # 50/50 equal strength has delta_pt_10d = -11.25 (NOT 0.0).
        self.assertAlmostEqual(apd.h2h_pt10_edge({"delta_pt_10d": -11.25}), 0.0, places=6)
        self.assertFalse(apd.h2h_promotes({"delta_pt_10d": -11.25, "mean_rank": 2.50}))
        # Genuine +2.0 pt gain over equal-strength champion must promote!
        self.assertTrue(apd.h2h_promotes({"delta_pt_10d": -9.25, "mean_rank": 2.475}))
        # Rank regression (>2.505) must not promote even on noisy pt10d.
        self.assertFalse(apd.h2h_promotes({"delta_pt_10d": -10.50, "mean_rank": 2.52}))
        # Regression below -11.25 must be rejected.
        self.assertFalse(apd.h2h_promotes({"delta_pt_10d": -12.50, "mean_rank": 2.515}))

    def test_phase5b_exploiter_promotes_uses_true_neutral_baseline(self) -> None:
        # Equal-strength exploiter vs 1500-gen champion scores raw -11.25 (edge 0.0 -> MUST promote!)
        ok, em, ea = p5b.exploiter_promotes(
            {"delta_pt_10d": -11.25}, {"delta_pt_10d": -3.0}
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(em, 0.0, places=6)
        self.assertAlmostEqual(ea, 8.25, places=6)
        # Exploiter within -1.0 pt of champion (-12.25 raw) also promotes; -2.0 pt (-13.25 raw) does not.
        ok2, em2, _ = p5b.exploiter_promotes({"delta_pt_10d": -12.25}, {"delta_pt_10d": -5.0})
        self.assertTrue(ok2)
        self.assertAlmostEqual(em2, -1.0, places=6)
        ok3, _, _ = p5b.exploiter_promotes({"delta_pt_10d": -13.25}, {"delta_pt_10d": -5.0})
        self.assertFalse(ok3)
        # Garbage exploiter that loses heavily to BC anchor (-13.0 raw = -1.75 edge) is rejected.
        ok4, _, _ = p5b.exploiter_promotes({"delta_pt_10d": -10.0}, {"delta_pt_10d": -13.0})
        self.assertFalse(ok4)

    def test_seed_league_dir_fast_hardlinks_ckpts_and_copies_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src_league"
            dst = root / "dst_league"
            src.mkdir()
            ckpt = src / "ms_gen_00500.safetensors"
            stats = src / "league_stats.json"
            _write_fake_safetensors(ckpt, 500)
            stats.write_text('{"a": 1}\n', encoding="utf-8")
            apd.seed_league_dir_fast(src, dst)
            dst_ckpt = dst / "ms_gen_00500.safetensors"
            dst_stats = dst / "league_stats.json"
            self.assertTrue(dst_ckpt.exists() and dst_stats.exists())
            # Immutable checkpoint shares inode (0-copy hardlink); mutable stats JSON is independent.
            self.assertEqual(ckpt.stat().st_ino, dst_ckpt.stat().st_ino)
            self.assertNotEqual(stats.stat().st_ino, dst_stats.stat().st_ino)
            dst_stats.write_text('{"a": 2}\n', encoding="utf-8")
            self.assertEqual(stats.read_text(encoding="utf-8"), '{"a": 1}\n')
            self.assertTrue((dst / ".seeded").exists())

    def test_link_or_copy_same_inode_rerun_leaves_no_tmp_orphans(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src.safetensors"
            dst = root / "dst.safetensors"
            _write_fake_safetensors(src, 10)
            for mod in (apd, p5b):
                mod._link_or_copy(src, dst)
                mod._link_or_copy(src, dst)
                self.assertEqual(src.stat().st_ino, dst.stat().st_ino)
                tmps = list(root.glob("*.tmp"))
                self.assertEqual(tmps, [])

    def test_per_stage_eval_precision_propagates_to_run_eval(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pr = root / "pipeline"
            fake_bin = root / "bin" / "hydra3"
            fake_bin.parent.mkdir(parents=True)
            fake_bin.write_bytes(b"bin")
            plan = apd.default_plan(root, fake_bin, apd.sha256_file(fake_bin))
            plan["eval_precision"] = "fp32"
            plan["stage2"]["eval_precision"] = "tf32"
            plan["phase5c"]["eval_precision"] = "bf16_sr"
            plan_p = pr / "pipeline_plan.json"
            apd._atomic_write_json(plan_p, plan)
            seen_precs: list[str | None] = []
            drv = apd.AutonomousPipelineDriver(plan_p, pr, root / "work", "400001", dry_run=True)

            def _fake_eval(*args, **kwargs):
                seen_precs.append(kwargs.get("eval_precision"))
                return {"delta_pt_10d": -9.0, "mean_rank": 2.45}

            drv._run_eval_v71 = _fake_eval  # type: ignore[method-assign]
            drv.state["champion_ckpt"] = str(root / "dummy.safetensors")
            drv._run_phase5c_oorasu_ab(fake_bin)
            self.assertEqual(seen_precs, ["bf16_sr", "bf16_sr"])


if __name__ == "__main__":
    unittest.main()
