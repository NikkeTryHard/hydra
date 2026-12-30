"""AutonomousPipelineDriver orchestrating Stage-2 RL and Phases 5A/5B/5C."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .gates import h2h_promotes, run_audit_check
from .state import (
    REPO_ROOT,
    ActiveJobLock,
    TelemetrySampler,
    _atomic_write_json,
    _facade_attr,
    _log,
    copy_ckpt_with_companions,
    read_ckpt_updates,
    read_safetensors_meta,
    seed_league_dir_fast,
    slurm_has_pending_successor,
    stage_nvme_assets,
)


class AutonomousPipelineDriver:
    def __init__(
        self,
        plan_path: Path,
        pipeline_root: Path,
        work_dir: Path,
        job_id: str,
        *,
        dry_run: bool = False,
        auto_takeover_legacy: bool = True,
    ) -> None:
        self.plan_path = plan_path
        self.pipeline_root = pipeline_root
        self.work_dir = work_dir
        self.job_id = job_id
        self.dry_run = dry_run
        self.auto_takeover_legacy = auto_takeover_legacy
        self.state_path = pipeline_root / "pipeline_state.json"
        self.red_halt_path = pipeline_root / "PIPELINE_HALTED_RED.json"
        self.crash_halt_path = pipeline_root / "PIPELINE_HALTED_CRASHLOOP.json"
        self.plan: dict[str, Any] = json.loads(plan_path.read_text(encoding="utf-8"))
        self.state: dict[str, Any] = self._load_state()
        self.stop_requested = False
        self.stop_reason = ""
        self._active_proc: subprocess.Popen[Any] | None = None
        self.lock = ActiveJobLock(pipeline_root, Path(self.plan["stage2"]["run_dir"]), job_id)

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {
            "stage": "stage2_rl",
            "consecutive_no_progress_restarts": 0,
            "stage2_best_ckpt": "",
            "phase5_base_ckpt": "",
            "phase5a_best_ckpt": "",
            "phase5b_cycles_done": 0,
            "phase5b_best_ckpt": "",
            "champion_ckpt": "",
            "history": [],
        }

    def _save_state(self) -> None:
        self.state["updated_ts"] = round(time.time(), 2)
        self.state["last_job_id"] = self.job_id
        _atomic_write_json(self.state_path, self.state)

    def _handle_signal(self, signum: int, _frame: Any) -> None:
        self.stop_requested = True
        self.stop_reason = f"signal:{signum}"
        _log(f"Received signal {signum}; initiating graceful shutdown...")
        proc = self._active_proc
        if proc is not None and proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.send_signal(signal.SIGTERM)

    def _halt_red(self, stage: str, metrics_path: Path, red: list[str], yellow: list[str]) -> None:
        payload = {
            "halted": True,
            "reason": "audit_v71_RED",
            "stage": stage,
            "job_id": self.job_id,
            "ts_unix": round(time.time(), 2),
            "metrics_path": str(metrics_path),
            "red_alerts": red,
            "yellow_alerts": yellow,
        }
        _atomic_write_json(self.red_halt_path, payload)
        _log(f"HALTING PIPELINE ON RED ({stage}): {red}")

    def _halt_crashloop(self, stage: str, detail: str) -> None:
        payload = {
            "halted": True,
            "reason": "crash_loop",
            "stage": stage,
            "job_id": self.job_id,
            "ts_unix": round(time.time(), 2),
            "consecutive_no_progress_restarts": self.state["consecutive_no_progress_restarts"],
            "detail": detail,
        }
        _atomic_write_json(self.crash_halt_path, payload)
        _log(f"HALTING PIPELINE ON CRASH-LOOP ({stage}): {detail}")

    def _run_eval_v71(
        self,
        local_bin: Path,
        cand: Path,
        ref: Path,
        blocks: int,
        seed: int,
        extra_args: list[str] | None = None,
        eval_precision: str | None = None,
    ) -> dict[str, Any]:
        prec = eval_precision or str(self.plan.get("eval_precision", "fp32"))
        cmd = [
            str(local_bin),
            "eval",
            "--v71",
            "--candidate",
            str(cand),
            "--reference",
            str(ref),
            "--tables",
            str(self.plan["tables_dir"]),
            "--precision",
            prec,
            "--gpus",
            str(self.plan["ngpus"]),
            "--blocks",
            str(blocks),
            "--cohort",
            "64",
            "--seed",
            str(seed),
        ]
        if extra_args:
            cmd.extend(extra_args)
        _log("EVAL CMD: " + " ".join(cmd))
        if self.dry_run:
            return {"event": "eval_v71", "mean_rank": 2.40, "delta_pt_10d": 10.0, "dry_run": True}
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"eval_v71 failed (rc={proc.returncode}): {proc.stderr[-600:]}")
        for ln in reversed(proc.stdout.splitlines()):
            ln = ln.strip()
            if ln.startswith("{") and '"eval_v71"' in ln:
                return json.loads(ln)
        raise RuntimeError(f"eval_v71 JSON missing from stdout: {proc.stdout[-600:]}")

    def _run_ppo_monitored(
        self,
        stage: str,
        cmd: list[str],
        run_dir: Path,
        latest_ckpt: Path,
        audit_interval_s: float = 300.0,
    ) -> tuple[int, bool, bool]:
        """Run hydra3 ppo with live telemetry, handoff watch, and in-cluster RED breaker.

        Returns (returncode, progressed, halted_red).
        """
        audit_fn = _facade_attr("run_audit_check", run_audit_check)
        metrics_p = run_dir / "metrics.jsonl"
        pid_p = run_dir / "train.pid"
        start_u = read_ckpt_updates(latest_ckpt) if latest_ckpt.exists() else 0

        # Pre-flight RED audit check before launching.
        verdict, red, yellow = audit_fn(metrics_p)
        if verdict == "RED":
            self._halt_red(stage, metrics_p, red, yellow)
            return 2, False, True

        _log(f"[{stage}] Launching PPO (start_updates={start_u}): {' '.join(cmd)}")
        if self.dry_run:
            return 0, True, False

        # Write job_meta.json for ClearML bridge continuity.
        _atomic_write_json(
            run_dir / "job_meta.json",
            {
                "stage": stage,
                "slurm_job_id": self.job_id,
                "hostname": os.uname().nodename,
                "ngpus": int(self.plan["ngpus"]),
                "start_ts": int(time.time()),
                "driver": "autonomous_pipeline_driver.py",
            },
        )

        telem = TelemetrySampler(
            run_dir / "cluster_telemetry.jsonl", pid_p, self.work_dir, self.job_id
        )
        telem.start()
        last_audit = time.time()
        halted_red = False
        try:
            with metrics_p.open("a", encoding="utf-8") as mf:
                proc = subprocess.Popen(cmd, stdout=mf, stderr=sys.stderr)
                self._active_proc = proc
                pid_p.write_text(f"{proc.pid}\n", encoding="utf-8")
                while proc.poll() is None:
                    if not self.stop_requested:
                        req_by = self.lock.handoff_requested_by_other()
                        if req_by:
                            _log(f"[{stage}] Handoff requested by job {req_by}; sending SIGTERM.")
                            self.stop_requested = True
                            self.stop_reason = f"handoff:{req_by}"
                            proc.send_signal(signal.SIGTERM)
                    if not self.stop_requested and (time.time() - last_audit >= audit_interval_s):
                        last_audit = time.time()
                        v, r_al, y_al = audit_fn(metrics_p)
                        if v == "RED":
                            self._halt_red(stage, metrics_p, r_al, y_al)
                            halted_red = True
                            proc.send_signal(signal.SIGTERM)
                    time.sleep(5.0)
                rc = proc.wait()
                self._active_proc = None
        finally:
            telem.stop()

        end_u = read_ckpt_updates(latest_ckpt) if latest_ckpt.exists() else 0
        if not halted_red:
            v, r_al, y_al = audit_fn(metrics_p)
            if v == "RED":
                self._halt_red(stage, metrics_p, r_al, y_al)
                halted_red = True
        return rc, (end_u > start_u), halted_red

    def _run_stage2(self, local_bin: Path, data_dir: Path) -> bool:
        cfg = self.plan["stage2"]
        run_dir = Path(cfg["run_dir"])
        ckpt_dir = run_dir / "ckpts"
        league_dir = run_dir / "league"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        league_dir.mkdir(parents=True, exist_ok=True)
        latest = ckpt_dir / "latest.safetensors"
        anchor = ckpt_dir / "bc_anchor.safetensors"
        best = ckpt_dir / "best.safetensors"
        total_gens = int(cfg["total_gens"])
        done = read_ckpt_updates(latest)
        if done >= total_gens:
            _log(f"[stage2_rl] Already reached updates={done} >= {total_gens}.")
            self.state["stage"] = "stage2_post_eval"
            self.state["consecutive_no_progress_restarts"] = 0
            self._save_state()
            return True

        rem = total_gens - done
        in_ckpt = latest if latest.exists() else anchor
        cmd = [
            str(local_bin),
            "ppo",
            "--v71",
            str(in_ckpt),
            str(latest),
            "--gpus",
            str(self.plan["ngpus"]),
            "--anchor-ckpt",
            str(anchor),
            "--best-out",
            str(best),
            "--league-dir",
            str(league_dir),
            "--tables",
            str(self.plan["tables_dir"]),
            "--grp",
            str(self.plan["grp_path"]),
            "--val-bc-dir",
            str(data_dir),
            "--val-bc-dirs",
            "tenhou-houou-2026",
            "--val-bc-manifest",
            str(self.work_dir / "manifest_val2026_stage2.tsv"),
            "--val-bc-every",
            "25",
            "--precision",
            str(cfg["precision"]),
            "--eval-precision",
            str(cfg.get("eval_precision", self.plan.get("eval_precision", "fp32"))),
            "--optimizer",
            "cautious_adamw",
            "--games",
            str(cfg["games"]),
            "--generations",
            str(rem),
            "--total-generations",
            str(total_gens),
            "--phase-a-gens",
            str(cfg["phase_a_gens"]),
            "--phase-b-gens",
            str(cfg["phase_b_gens"]),
            "--lambda-p1",
            str(cfg["lambda_p1"]),
            "--lambda-p2",
            str(cfg["lambda_p2"]),
            "--lambda-p3",
            str(cfg["lambda_p3"]),
            "--lambda-lg-p3",
            str(cfg["lambda_lg_p3"]),
            "--no-adaptive-entropy",
            "--ent-disc",
            "0.0004",
            "--ent-call",
            "0.0004",
            "--ent-riichi",
            "0.0006",
            "--ent-kan",
            "0.0002",
            "--epochs",
            "1",
            "--minibatch",
            str(cfg["minibatch"]),
            "--grad-accum",
            str(cfg["grad_accum"]),
            "--warmup-steps",
            "100",
            "--critic-warmup",
            "2",
            "--critic-lr",
            str(cfg["critic_lr"]),
            "--critic-min-lr",
            str(cfg["critic_min_lr"]),
            "--critic-wd",
            str(cfg["critic_wd"]),
            "--w-hl21",
            str(cfg["w_hl21"]),
            "--critic-replay-gens",
            str(cfg["critic_replay_gens"]),
            "--critic-steps",
            str(cfg["critic_steps"]),
            "--crn-group",
            "4",
            "--league-frac",
            "0.75",
            "--league-sub-cohorts",
            "4",
            "--grp-refresh-every",
            "0",
            "--snapshot-every",
            "10",
            "--save-every",
            "5",
            "--eval-every",
            "10",
            "--eval-tier1-blocks",
            "256",
            "--eval-tier2-blocks",
            "1024",
            "--eval-tier2-every",
            "50",
            "--eval-cohort-blocks",
            "64",
            "--league-rescan-every",
            "10",
            "--seed",
            str(cfg["seed"]),
            "--telemetry",
        ]
        if cfg.get("lr") is not None:
            cmd.extend(["--lr", str(cfg["lr"])])
        if cfg.get("min_lr") is not None:
            cmd.extend(["--min-lr", str(cfg["min_lr"])])
        if cfg.get("kl_bc") is not None:
            cmd.extend(["--kl-bc", str(cfg["kl_bc"])])
        if not latest.exists():
            cmd.extend(["--reset-opt", "--eval-at-start"])

        rc, progressed, halted_red = self._run_ppo_monitored(
            "stage2_rl",
            cmd,
            run_dir,
            latest,
            audit_interval_s=float(cfg.get("audit_check_interval_s", 300)),
        )
        if halted_red:
            return False
        if self.dry_run or read_ckpt_updates(latest) >= total_gens:
            self.state["stage"] = "stage2_post_eval"
            self.state["consecutive_no_progress_restarts"] = 0
            self._save_state()
            return True
        if progressed or self.stop_requested:
            self.state["consecutive_no_progress_restarts"] = 0
            self._save_state()
            return False
        self.state["consecutive_no_progress_restarts"] += 1
        self._save_state()
        if self.state["consecutive_no_progress_restarts"] >= 2:
            self._halt_crashloop("stage2_rl", f"rc={rc} without checkpoint progress")
        return False

    def _run_stage2_post_eval(self, local_bin: Path) -> bool:
        cfg = self.plan["stage2"]
        run_dir = Path(cfg["run_dir"])
        ckpt_dir = run_dir / "ckpts"
        league_dir = run_dir / "league"
        art_dir = self.pipeline_root / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        anchor = ckpt_dir / "bc_anchor.safetensors"
        latest = ckpt_dir / "latest.safetensors"
        best = ckpt_dir / "best.safetensors"

        stage2_final = art_dir / "stage2_final.safetensors"
        if not self.dry_run and latest.exists():
            copy_ckpt_with_companions(latest, stage2_final)
        cand_best = best if best.exists() else stage2_final

        # Build 3-checkpoint SWA soup from latest 3 milestones if available.
        soup_p = art_dir / "stage2_swa3.safetensors"
        ms_files = sorted(league_dir.glob("ms_gen_*.safetensors"))[-3:]
        has_soup = False
        if len(ms_files) >= 3 and not self.dry_run:
            soup_cmd = [
                sys.executable,
                str(REPO_ROOT / "legacy" / "scripts" / "make_soup_v71.py"),
                "--inputs",
                *[str(p) for p in ms_files],
                "--out",
                str(soup_p),
                "--no-verify-lineage",
            ]
            proc = subprocess.run(soup_cmd, capture_output=True, text=True, check=False)
            has_soup = proc.returncode == 0 and soup_p.exists()

        blocks = int(cfg.get("eval_blocks_final", 1024))
        ev_prec = cfg.get("eval_precision")
        # Use a single paired seed (92001) across all anchor evals for zero deal-variance,
        # and decide promotion via direct head-to-head so weak-anchor non-transitivity
        # (ADR-030) cannot select an earlier looser checkpoint over a stronger late model.
        ev_best = self._run_eval_v71(
            local_bin, cand_best, anchor, blocks, 92001, eval_precision=ev_prec
        )
        winner = cand_best
        eval_report: dict[str, Any] = {"stage2_best_vs_anchor": ev_best}

        if stage2_final.exists() and stage2_final != cand_best:
            ev_fin = self._run_eval_v71(
                local_bin, stage2_final, anchor, blocks, 92001, eval_precision=ev_prec
            )
            eval_report["stage2_final_vs_anchor"] = ev_fin
            ev_h2h_fin = self._run_eval_v71(
                local_bin, stage2_final, cand_best, blocks, 92101, eval_precision=ev_prec
            )
            eval_report["stage2_final_vs_best_h2h"] = ev_h2h_fin
            if h2h_promotes(ev_h2h_fin, min_edge=0.0):
                winner = stage2_final

        if has_soup:
            ev_soup = self._run_eval_v71(
                local_bin, soup_p, anchor, blocks, 92001, eval_precision=ev_prec
            )
            eval_report["stage2_swa3_vs_anchor"] = ev_soup
            ev_h2h_soup = self._run_eval_v71(
                local_bin, soup_p, winner, blocks, 92102, eval_precision=ev_prec
            )
            eval_report["stage2_swa3_vs_winner_h2h"] = ev_h2h_soup
            if h2h_promotes(ev_h2h_soup, min_edge=0.25):
                winner = soup_p

        base_copy = art_dir / "phase5_base.safetensors"
        if not self.dry_run and winner.exists():
            copy_ckpt_with_companions(winner, base_copy)
        _atomic_write_json(art_dir / "stage2_post_eval.json", eval_report)
        self.state["stage2_best_ckpt"] = str(winner)
        self.state["phase5_base_ckpt"] = str(base_copy if base_copy.exists() else winner)
        self.state["champion_ckpt"] = self.state["phase5_base_ckpt"]
        self.state["stage"] = (
            "phase5a_vrpo" if self.plan["phase5a"]["enabled"] else "phase5b_hbr_psro"
        )
        self._save_state()
        return True

    def _run_phase5a_vrpo(self, local_bin: Path, data_dir: Path) -> bool:
        cfg = self.plan["phase5a"]
        if not cfg.get("enabled", True):
            self.state["stage"] = "phase5b_hbr_psro"
            self._save_state()
            return True
        s2_cfg = self.plan["stage2"]
        s2_dir = Path(s2_cfg["run_dir"])
        anchor = s2_dir / "ckpts" / "bc_anchor.safetensors"
        base_ckpt = Path(self.state["phase5_base_ckpt"])
        run_dir = Path(cfg["run_dir"])
        ckpt_dir = run_dir / "ckpts"
        league_dir = run_dir / "league"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if (
            not (league_dir / ".seeded").exists()
            and (s2_dir / "league").exists()
            and not self.dry_run
        ):
            seed_league_dir_fast(s2_dir / "league", league_dir)
        latest = ckpt_dir / "latest.safetensors"
        best = ckpt_dir / "best.safetensors"
        base_has_opt = (
            base_ckpt.exists()
            and read_safetensors_meta(base_ckpt).get("has_optimizer", "").lower() == "true"
        )
        reset_opt_on_start = (not latest.exists()) and (not base_has_opt)
        if "phase5a_target_updates" not in self.state:
            base_u = read_ckpt_updates(base_ckpt) if (base_ckpt.exists() and base_has_opt) else 0
            self.state["phase5a_target_updates"] = base_u + int(cfg["gens"])
            self._save_state()
        target_u = int(self.state["phase5a_target_updates"])
        done = (
            read_ckpt_updates(latest)
            if latest.exists()
            else (read_ckpt_updates(base_ckpt) if (base_ckpt.exists() and base_has_opt) else 0)
        )
        if done < target_u:
            rem = target_u - done
            in_ckpt = latest if latest.exists() else base_ckpt
            lam = float(s2_cfg["lambda_p3"])
            lam_lg = float(s2_cfg["lambda_lg_p3"])
            cmd = [
                str(local_bin),
                "ppo",
                "--v71",
                str(in_ckpt),
                str(latest),
                "--gpus",
                str(self.plan["ngpus"]),
                "--anchor-ckpt",
                str(anchor),
                "--eval-ref",
                str(base_ckpt),
                "--best-out",
                str(best),
                "--league-dir",
                str(league_dir),
                "--tables",
                str(self.plan["tables_dir"]),
                "--grp",
                str(self.plan["grp_path"]),
                "--val-bc-dir",
                str(data_dir),
                "--val-bc-dirs",
                "tenhou-houou-2026",
                "--val-bc-manifest",
                str(self.work_dir / "manifest_val2026_phase5a.tsv"),
                "--val-bc-every",
                "25",
                "--precision",
                str(cfg.get("precision", s2_cfg["precision"])),
                "--eval-precision",
                str(cfg.get("eval_precision", self.plan.get("eval_precision", "fp32"))),
                "--optimizer",
                "cautious_adamw",
                "--games",
                str(cfg["games"]),
                "--generations",
                str(rem),
                "--total-generations",
                str(target_u),
                "--phase-a-gens",
                "1",
                "--phase-b-gens",
                "1",
                "--lambda-p1",
                str(lam),
                "--lambda-p2",
                str(lam),
                "--lambda-p3",
                str(lam),
                "--lambda-lg-p3",
                str(lam_lg),
                "--no-adaptive-entropy",
                "--ent-disc",
                "0.0004",
                "--ent-call",
                "0.0004",
                "--ent-riichi",
                "0.0006",
                "--ent-kan",
                "0.0002",
                "--epochs",
                "1",
                "--minibatch",
                str(cfg["minibatch"]),
                "--grad-accum",
                str(cfg["grad_accum"]),
                "--critic-warmup",
                "2",
                "--critic-lr",
                str(s2_cfg["critic_lr"]),
                "--critic-min-lr",
                str(s2_cfg["critic_min_lr"]),
                "--critic-wd",
                str(s2_cfg["critic_wd"]),
                "--w-hl21",
                str(s2_cfg["w_hl21"]),
                "--critic-replay-gens",
                str(s2_cfg["critic_replay_gens"]),
                "--critic-steps",
                str(s2_cfg["critic_steps"]),
                "--vrpo",
                "--vrpo-rank",
                str(cfg["vrpo_rank"]),
                "--vrpo-warmup-gens",
                str(cfg["vrpo_warmup_gens"]),
                "--vrpo-blend",
                str(cfg["vrpo_blend_max"]),
                "--vrpo-lr",
                str(cfg["vrpo_lr"]),
                "--vrpo-steps",
                str(cfg["vrpo_steps"]),
                "--crn-group",
                "4",
                "--league-frac",
                "0.75",
                "--league-sub-cohorts",
                "4",
                "--grp-refresh-every",
                "0",
                "--snapshot-every",
                "10",
                "--save-every",
                "5",
                "--eval-every",
                "10",
                "--eval-tier1-blocks",
                "256",
                "--eval-tier2-every",
                "50",
                "--eval-tier2-blocks",
                "1024",
                "--eval-cohort-blocks",
                "64",
                "--league-rescan-every",
                "10",
                "--seed",
                str(cfg["seed"]),
                "--run-id",
                "phase5a_vrpo_v711",
                "--telemetry",
            ]
            p5a_lr = cfg.get("lr", "8.0e-6")
            # Non-SWA resumes enter cosine_decay_scalar at prog ~0.88..0.95; keep an active
            # fine-tuning floor (4.0e-6) unless explicitly overridden in plan.
            p5a_min_lr = cfg.get(
                "min_lr",
                "4.0e-6" if base_has_opt else s2_cfg.get("min_lr", "2.0e-6"),
            )
            p5a_kl_bc = cfg.get("kl_bc", s2_cfg.get("kl_bc"))
            if p5a_lr is not None:
                cmd.extend(["--lr", str(p5a_lr)])
            if p5a_min_lr is not None:
                cmd.extend(["--min-lr", str(p5a_min_lr)])
            if p5a_kl_bc is not None:
                cmd.extend(["--kl-bc", str(p5a_kl_bc)])
            if reset_opt_on_start:
                cmd.append("--reset-opt")
            rc, progressed, halted_red = self._run_ppo_monitored(
                "phase5a_vrpo", cmd, run_dir, latest
            )
            if halted_red:
                return False
            if not self.dry_run and read_ckpt_updates(latest) < target_u:
                if progressed or self.stop_requested:
                    self.state["consecutive_no_progress_restarts"] = 0
                    self._save_state()
                    return False
                self.state["consecutive_no_progress_restarts"] += 1
                self._save_state()
                if self.state["consecutive_no_progress_restarts"] >= 2:
                    self._halt_crashloop("phase5a_vrpo", f"rc={rc} no progress")
                return False

        cand = best if best.exists() else latest
        ev_base = self._run_eval_v71(
            local_bin,
            cand,
            base_ckpt,
            int(cfg.get("eval_blocks", 1024)),
            93001,
            eval_precision=cfg.get("eval_precision"),
        )
        _atomic_write_json(self.pipeline_root / "artifacts" / "phase5a_eval.json", ev_base)
        if h2h_promotes(ev_base, min_edge=0.5):
            self.state["phase5a_best_ckpt"] = str(cand)
            self.state["champion_ckpt"] = str(cand)
        else:
            self.state["phase5a_best_ckpt"] = str(base_ckpt)
        self.state["stage"] = "phase5b_hbr_psro"
        self.state["consecutive_no_progress_restarts"] = 0
        self._save_state()
        return True

    def _run_phase5b_hbr_psro(self, local_bin: Path, data_dir: Path) -> bool:
        cfg = self.plan["phase5b"]
        if not cfg.get("enabled", True):
            self.state["stage"] = "phase5c_oorasu_ab"
            self._save_state()
            return True
        s2_cfg = self.plan["stage2"]
        s2_dir = Path(s2_cfg["run_dir"])
        anchor = s2_dir / "ckpts" / "bc_anchor.safetensors"
        work_dir = Path(cfg["work_dir"])
        main_dir = work_dir / "main_hardened"
        main_ckpts = main_dir / "ckpts"
        main_league = main_dir / "league"
        main_ckpts.mkdir(parents=True, exist_ok=True)
        if (
            not (main_league / ".seeded").exists()
            and (s2_dir / "league").exists()
            and not self.dry_run
        ):
            seed_league_dir_fast(s2_dir / "league", main_league)

        champ = Path(self.state["champion_ckpt"])
        cycles = int(cfg.get("cycles", 2))
        done_cycles = int(self.state.get("phase5b_cycles_done", 0))
        while done_cycles < cycles:
            if self.stop_requested:
                return False
            exp_cmd = [
                sys.executable,
                str(REPO_ROOT / "legacy" / "cluster" / "run_phase5b_exploiters.py"),
                "--hydra-bin",
                str(local_bin),
                "--tables",
                str(self.plan["tables_dir"]),
                "--grp",
                str(self.plan["grp_path"]),
                "--bc-anchor",
                str(anchor),
                "--main-best",
                str(champ),
                "--main-league-dir",
                str(main_league),
                "--work-dir",
                str(work_dir / "exploiters"),
                "--gpus",
                str(self.plan["ngpus"]),
                "--precision",
                str(cfg.get("exploiter_precision", cfg.get("precision", s2_cfg["precision"]))),
                "--eval-precision",
                str(cfg.get("eval_precision", self.plan.get("eval_precision", "fp32"))),
                "--gens-per-role",
                str(cfg.get("gens_per_role", 25)),
                "--eval-blocks",
                str(cfg.get("eval_blocks_role", 256)),
                "--cycle",
                str(done_cycles),
                "--seed",
                str(int(cfg.get("seed", 55001)) + done_cycles * 1000),
            ]
            if self.dry_run:
                exp_cmd.append("--dry-run")
            exp_state_p = work_dir / "exploiters" / "phase5b_state.json"
            exp_done = False
            if exp_state_p.exists() and not self.dry_run:
                try:
                    es = json.loads(exp_state_p.read_text(encoding="utf-8"))
                    exp_done = any(
                        int(c.get("cycle", -1)) == done_cycles for c in es.get("cycles", [])
                    )
                except (OSError, ValueError, TypeError):
                    exp_done = False
            if exp_done:
                _log(
                    f"[phase5b_hbr_psro] Exploiter cycle {done_cycles}/{cycles} already completed; "
                    "resuming directly into hardening."
                )
            else:
                _log(f"[phase5b_hbr_psro] Running exploiter cycle {done_cycles}/{cycles}...")
                proc = subprocess.run(exp_cmd, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Phase 5B cycle {done_cycles} failed (rc={proc.returncode})"
                    )

            # Hardening phase against newly promoted exploiters.
            h_gens = int(cfg.get("hardening_gens", 80))
            h_latest = main_ckpts / "latest.safetensors"
            h_best = main_ckpts / "best.safetensors"
            target_key = f"phase5b_harden_target_c{done_cycles}"
            start_key = f"phase5b_harden_start_c{done_cycles}"
            written_key = f"phase5b_harden_ckpt_written_c{done_cycles}"
            active_cycle_key = "phase5b_harden_active_cycle"

            # Gate h_latest resume strictly to mid-cycle restarts of this exact cycle;
            # every new cycle must start from the promoted `champ` checkpoint.
            if self.state.get(active_cycle_key) != done_cycles:
                champ_has_opt = (
                    champ.exists()
                    and read_safetensors_meta(champ).get("has_optimizer", "").lower() == "true"
                )
                start_u = read_ckpt_updates(champ) if (champ.exists() and champ_has_opt) else 0
                if not self.dry_run and h_latest.exists():
                    same_as_champ = False
                    if champ.exists():
                        with contextlib.suppress(OSError):
                            same_as_champ = os.path.samefile(h_latest, champ)
                    if not same_as_champ:
                        arch = main_ckpts / f"prev_c{done_cycles}_latest.safetensors"
                        with contextlib.suppress(OSError):
                            os.replace(h_latest, arch)
                self.state[start_key] = start_u
                self.state[target_key] = start_u + h_gens
                self.state[active_cycle_key] = done_cycles
                self.state[written_key] = False
                self._save_state()
                resuming_cycle = False
            else:
                start_u = int(self.state.get(start_key, 0))
                if target_key not in self.state:
                    self.state[target_key] = start_u + h_gens
                    self._save_state()
                resuming_cycle = (
                    bool(self.state.get(written_key, False))
                    and h_latest.exists()
                    and read_ckpt_updates(h_latest) > start_u
                )

            in_c = h_latest if resuming_cycle else champ
            in_has_opt = (
                in_c.exists()
                and read_safetensors_meta(in_c).get("has_optimizer", "").lower() == "true"
            )
            h_reset_opt = (not resuming_cycle) and (not in_has_opt)
            target_u = int(self.state[target_key])
            cur_u = read_ckpt_updates(in_c) if (in_c.exists() and in_has_opt) else 0
            rem_h = max(1, target_u - cur_u)
            lam = float(s2_cfg["lambda_p3"])
            h_cmd = [
                str(local_bin),
                "ppo",
                "--v71",
                str(in_c),
                str(h_latest),
                "--gpus",
                str(self.plan["ngpus"]),
                "--anchor-ckpt",
                str(anchor),
                "--eval-ref",
                str(champ),
                "--best-out",
                str(h_best),
                "--league-dir",
                str(main_league),
                "--tables",
                str(self.plan["tables_dir"]),
                "--grp",
                str(self.plan["grp_path"]),
                "--val-bc-dir",
                str(data_dir),
                "--val-bc-dirs",
                "tenhou-houou-2026",
                "--val-bc-manifest",
                str(self.work_dir / f"manifest_val2026_phase5b_c{done_cycles}.tsv"),
                "--val-bc-every",
                "25",
                "--precision",
                str(cfg.get("precision", s2_cfg["precision"])),
                "--eval-precision",
                str(cfg.get("eval_precision", self.plan.get("eval_precision", "fp32"))),
                "--optimizer",
                "cautious_adamw",
                "--games",
                str(s2_cfg["games"]),
                "--generations",
                str(rem_h),
                "--total-generations",
                str(target_u),
                "--phase-a-gens",
                "1",
                "--phase-b-gens",
                "1",
                "--lambda-p1",
                str(lam),
                "--lambda-p2",
                str(lam),
                "--lambda-p3",
                str(lam),
                "--lambda-lg-p3",
                str(s2_cfg["lambda_lg_p3"]),
                "--no-adaptive-entropy",
                "--ent-disc",
                "0.0004",
                "--ent-call",
                "0.0004",
                "--ent-riichi",
                "0.0006",
                "--ent-kan",
                "0.0002",
                "--epochs",
                "1",
                "--minibatch",
                str(s2_cfg["minibatch"]),
                "--grad-accum",
                str(s2_cfg["grad_accum"]),
                "--critic-warmup",
                "2",
                "--critic-lr",
                str(s2_cfg["critic_lr"]),
                "--critic-min-lr",
                str(s2_cfg["critic_min_lr"]),
                "--critic-wd",
                str(s2_cfg["critic_wd"]),
                "--w-hl21",
                str(s2_cfg["w_hl21"]),
                "--critic-replay-gens",
                str(s2_cfg["critic_replay_gens"]),
                "--critic-steps",
                str(s2_cfg["critic_steps"]),
                "--crn-group",
                "4",
                "--league-frac",
                "0.75",
                "--league-sub-cohorts",
                "4",
                "--grp-refresh-every",
                "0",
                "--save-every",
                "5",
                "--snapshot-every",
                "10",
                "--eval-every",
                "10",
                "--eval-tier1-blocks",
                "256",
                "--eval-tier2-every",
                "50",
                "--eval-tier2-blocks",
                "1024",
                "--eval-cohort-blocks",
                "64",
                "--league-rescan-every",
                "5",
                "--seed",
                str(int(cfg.get("seed", 55001)) + 500 + done_cycles),
                "--run-id",
                f"phase5b_harden_c{done_cycles}",
                "--telemetry",
            ]
            h_lr = cfg.get("lr", "8.0e-6")
            h_min_lr = cfg.get(
                "min_lr",
                "4.0e-6" if in_has_opt else s2_cfg.get("min_lr", "2.0e-6"),
            )
            h_kl_bc = cfg.get("kl_bc", s2_cfg.get("kl_bc"))
            if h_lr is not None:
                h_cmd.extend(["--lr", str(h_lr)])
            if h_min_lr is not None:
                h_cmd.extend(["--min-lr", str(h_min_lr)])
            if h_kl_bc is not None:
                h_cmd.extend(["--kl-bc", str(h_kl_bc)])
            if h_reset_opt:
                h_cmd.append("--reset-opt")
            p5a_cfg = self.plan.get("phase5a", {})
            if p5a_cfg.get("enabled") and self.state.get("phase5a_best_ckpt") == str(champ):
                h_cmd.extend(
                    [
                        "--vrpo",
                        "--vrpo-rank",
                        str(p5a_cfg["vrpo_rank"]),
                        "--vrpo-warmup-gens",
                        "5",
                        "--vrpo-blend",
                        str(p5a_cfg["vrpo_blend_max"]),
                        "--vrpo-lr",
                        str(p5a_cfg["vrpo_lr"]),
                        "--vrpo-steps",
                        str(p5a_cfg["vrpo_steps"]),
                    ]
                )
            rc, progressed, halted_red = self._run_ppo_monitored(
                f"phase5b_harden_c{done_cycles}", h_cmd, main_dir, h_latest
            )
            if progressed and not self.dry_run:
                self.state[written_key] = True
                self._save_state()
            if halted_red:
                return False
            if self.stop_requested and not self.dry_run:
                self.state["consecutive_no_progress_restarts"] = 0
                self._save_state()
                return False
            if not self.dry_run:
                cur_h_u = read_ckpt_updates(h_latest)
                if rc != 0:
                    raise RuntimeError(
                        f"Phase 5B hardening failed rc={rc} (updates={cur_h_u}/{target_u})"
                    )
                if cur_h_u < target_u:
                    if progressed:
                        self.state["consecutive_no_progress_restarts"] = 0
                        self._save_state()
                        return False
                    self.state["consecutive_no_progress_restarts"] += 1
                    self._save_state()
                    if self.state["consecutive_no_progress_restarts"] >= 2:
                        self._halt_crashloop(
                            f"phase5b_harden_c{done_cycles}",
                            f"rc={rc} updates={cur_h_u}/{target_u}",
                        )
                    return False
            cand = h_best if h_best.exists() else h_latest
            ev = self._run_eval_v71(
                local_bin,
                cand,
                champ,
                int(cfg.get("eval_blocks_final", 1024)),
                94001 + done_cycles,
                eval_precision=cfg.get("eval_precision"),
            )
            _atomic_write_json(
                self.pipeline_root / "artifacts" / f"phase5b_c{done_cycles}_eval.json", ev
            )
            if h2h_promotes(ev, min_edge=0.5):
                promoted = cand
                if not self.dry_run and cand.exists():
                    champ_copy = (
                        self.pipeline_root
                        / "artifacts"
                        / f"phase5b_c{done_cycles}_champ.safetensors"
                    )
                    copy_ckpt_with_companions(cand, champ_copy)
                    promoted = champ_copy
                champ = promoted
                self.state["phase5b_best_ckpt"] = str(promoted)
                self.state["champion_ckpt"] = str(promoted)
            done_cycles += 1
            self.state["phase5b_cycles_done"] = done_cycles
            self.state["consecutive_no_progress_restarts"] = 0
            self._save_state()

        self.state["stage"] = "phase5c_oorasu_ab"
        self._save_state()
        return True

    def _run_phase5c_oorasu_ab(self, local_bin: Path) -> bool:
        cfg = self.plan["phase5c"]
        if not cfg.get("enabled", True):
            self.state["stage"] = "completed"
            self._save_state()
            return True
        s2_cfg = self.plan["stage2"]
        anchor = Path(s2_cfg["run_dir"]) / "ckpts" / "bc_anchor.safetensors"
        champ = Path(self.state["champion_ckpt"])
        blocks = int(cfg.get("eval_blocks", 1024))
        lam = float(s2_cfg["lambda_p3"])
        tau = float(cfg.get("oorasu_tau", 0.05))
        seed = int(cfg.get("seed", 59001))

        # Direct paired head-to-head: Champion+Oorasu pMCPA vs Champion (pure neural).
        ev_prec_5c = cfg.get("eval_precision")
        ev_ab = self._run_eval_v71(
            local_bin,
            champ,
            champ,
            blocks,
            seed,
            eval_precision=ev_prec_5c,
            extra_args=[
                "--oorasu-pmcpa",
                "--oorasu-grp",
                str(self.plan["grp_path"]),
                "--oorasu-lambda",
                str(lam),
                "--oorasu-tau",
                str(tau),
            ],
        )
        ev_vs_anc = self._run_eval_v71(
            local_bin,
            champ,
            anchor,
            blocks,
            seed + 1,
            eval_precision=ev_prec_5c,
            extra_args=[
                "--oorasu-pmcpa",
                "--oorasu-grp",
                str(self.plan["grp_path"]),
                "--oorasu-lambda",
                str(lam),
                "--oorasu-tau",
                str(tau),
            ],
        )
        report = {
            "completed_ts": round(time.time(), 2),
            "job_id": self.job_id,
            "champion_ckpt": str(champ),
            "stage2_best_ckpt": self.state.get("stage2_best_ckpt", ""),
            "phase5_base_ckpt": self.state.get("phase5_base_ckpt", ""),
            "phase5a_best_ckpt": self.state.get("phase5a_best_ckpt", ""),
            "phase5b_best_ckpt": self.state.get("phase5b_best_ckpt", ""),
            "oorasu_ab_vs_self": ev_ab,
            "champion_oorasu_vs_anchor": ev_vs_anc,
        }
        _atomic_write_json(self.pipeline_root / "FINAL_CHAMPION_REPORT.json", report)
        self.state["stage"] = "completed"
        self._save_state()
        _log(
            f"AUTONOMOUS PIPELINE COMPLETED! Report -> {self.pipeline_root / 'FINAL_CHAMPION_REPORT.json'}"
        )
        return True

    def _maybe_chain_next_job(self) -> None:
        if self.dry_run or not self.plan.get("auto_chain_sbatch", False):
            return
        if self.state.get("stage") == "completed":
            return
        if self.red_halt_path.exists() or self.crash_halt_path.exists():
            return
        jname = str(self.plan.get("slurm_job_name", "h3_auto_4g"))
        if slurm_has_pending_successor(jname, self.job_id):
            _log(f"Pending successor Slurm job ({jname}) already queued; skipping self-submit.")
            return
        slurm_script = Path(str(self.plan.get("slurm_script", "")))
        if not slurm_script.exists():
            return
        cmd = ["sbatch"]
        if self.job_id.isdigit():
            cmd.append(f"--dependency=afterany:{self.job_id}")
        cmd.append(str(slurm_script))
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        _log(f"Self-chained successor job: rc={proc.returncode} out={proc.stdout.strip()}")

    def run(self) -> int:
        if self.red_halt_path.exists():
            _log(f"RED halt sentinel exists ({self.red_halt_path}); refusing to run.")
            return 2
        if self.crash_halt_path.exists():
            _log(f"Crash-loop halt sentinel exists ({self.crash_halt_path}); refusing to run.")
            return 3

        signal.signal(signal.SIGTERM, self._handle_signal)
        signal.signal(signal.SIGINT, self._handle_signal)

        self.lock.acquire(auto_takeover_legacy=self.auto_takeover_legacy)
        try:
            local_bin, data_dir = stage_nvme_assets(
                Path(self.plan["hydra_bin"]),
                str(self.plan.get("binary_sha256", "")),
                Path(self.plan["val2026_tar"]),
                self.work_dir,
                dry_run=self.dry_run,
            )
            while not self.stop_requested and self.state["stage"] != "completed":
                st = self.state["stage"]
                _log(f"=== Entering stage: {st} (job={self.job_id}) ===")
                if st == "stage2_rl":
                    cont = self._run_stage2(local_bin, data_dir)
                elif st == "stage2_post_eval":
                    cont = self._run_stage2_post_eval(local_bin)
                elif st == "phase5a_vrpo":
                    cont = self._run_phase5a_vrpo(local_bin, data_dir)
                elif st == "phase5b_hbr_psro":
                    cont = self._run_phase5b_hbr_psro(local_bin, data_dir)
                elif st == "phase5c_oorasu_ab":
                    cont = self._run_phase5c_oorasu_ab(local_bin)
                else:
                    raise ValueError(f"Unknown pipeline stage: {st}")
                if not cont:
                    break
            if self.red_halt_path.exists():
                return 2
            if self.crash_halt_path.exists():
                return 3
            if self.state["stage"] != "completed":
                self._maybe_chain_next_job()
            return 0
        finally:
            self.lock.release()
