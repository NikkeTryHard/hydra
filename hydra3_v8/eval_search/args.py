"""CLI arguments and configuration for the Design-C TPU search evaluator."""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

from hydra3_v8.eval_search.constants import _OPP_TYPE_TO_EXT, SearchMode


@dataclass(frozen=True)
class SearchEvalConfig:
    """Configuration for Design-C 2-stage mega-batched TPU search evaluation."""

    search_mode: SearchMode = "design_c_2stage"
    cand_ckpt: str = ""
    cand_arch: str = "auto"
    cand_rec_loops: int = 0
    s2_rollout_rec_loops: int = 0
    loop_kl_exit_thr: float = 0.0
    privq_ckpt: str = ""
    privq_arch: str = "auto"
    eq_ckpt: str = ""
    eq_arch: str = ""
    allow_self_eq: bool = False
    allow_stage1_override: bool = False
    rollout_style_ckpts: str = ""
    rollout_style_arch: str = ""
    rollout_style_mode: str = "root"
    rollout_style_all_seats: bool = False
    bnet_ckpt: str = ""
    vgrp_ckpt: str = ""
    vpub_ckpt: str = ""
    infonce_rescorer_ckpt: str = ""
    k_prop: int = 0
    infonce_temp: float = 1.0
    infonce_unique_pps: bool = False
    infonce_min_ess_frac: float = 0.0
    opp_type: str = "mortal0308"
    opp_ckpt: str = ""
    opp_arch: str = "auto"
    opp_prec: str = "auto"
    opp_fp32: bool = False
    wire_version: int = 6
    opp_wire_version: int = 6
    tables_dir: str = "mahcu/assets"
    games: int = 8192
    cohort_batch: int = 1024
    seed: int = 91000
    bidirectional: bool = True
    indep_dir_seeds: bool = True
    use_aivat: bool = True
    utility_mode: str = "arena"
    uma_lambda: float = 8.5
    k1_worlds: int = 32
    k_worlds: int = 32
    shortlist_m: int = 4
    dynamic_shortlist_m: bool = True
    shortlist_slot3_min_pi: float = 0.08
    rollout_depth: int = 8
    oorasu_rollout_depth: int = 12
    wave_size: int = 2048
    c_q: float = 0.90
    tau: float = 0.035
    oorasu_tau: float = -1.0  # < 0 => equals tau (Round-2 calibrated default: 0.035)
    beta_mag: float = 0.010
    b2_logit_bias: float | None = None
    margin_thr: float = 1.15
    margin_delta: float = 0.013
    dedup_margin_gate: float = 0.65
    s1_disagree_z_min: float = 0.45
    stage2_rollout_blend: float = 1.00
    sigma_epi_s1: float = 0.008
    sigma_epi_s2: float = 0.006
    welch_z0: float = 0.85
    guard_z_min: float = 1.50
    guard_min_pi: float = 0.08
    guard_kan_min_pi: float = 0.30
    guard_kan_z_min: float = 2.00
    guard_blueprint_veto_pi: float = 0.85
    guard_blueprint_veto_z: float = 2.20
    di_guard_delta: float = 0.015
    di_guard_z_min: float = 2.00
    guard_mode: str = "welch_z"
    sparta_dq_min: float = 0.015
    sparta_dq_min_tactical: float = 0.010
    sparta_z_min: float = 0.0
    sparta_risky_di_dq_min: float = 0.0
    sparta_risky_di_z_min: float = 0.0
    tactical_only: bool = False
    tactical_contest_gate: bool = False
    skip_stage1_privq: bool = False
    open_leaf_mode: str = "privq"
    oracle_belief: bool = False
    rao_blackwell_ply0_dealin: bool = False
    compact_active_lanes: bool = True
    host_stage2_post: bool = True
    lw_exact_max: int = 0
    skip_safe_early_s2: bool = True
    enable_safety_guard: bool = True
    use_split_half_guard: bool = True
    enable_sashikomi_shortlist: bool = True
    enable_live_wall_le3_solver: bool = True
    target_ess_ratio: float = 0.45
    opd_defensive_anchor_frac: float = 0.15
    apply_cert_bottom_0ply: bool = True
    obscuro_topk: int = 0
    obscuro_min_prob: float = 0.05
    kernel_backend: str = "tier2"
    num_threads: int = 0
    max_ticks: int = 0
    json_out: str = ""
    dump_replays_out: str = ""
    dump_replays_games: int = 0
    dump_opd_shards_out: str = ""
    opd_shard_size: int = 8192
    profile_xprof_dir: str = ""

    def __post_init__(self) -> None:
        if str(self.search_mode) == "path_b":
            object.__setattr__(self, "search_mode", "design_c_2stage")
            object.__setattr__(self, "skip_stage1_privq", True)
            if str(self.open_leaf_mode) == "privq":
                object.__setattr__(self, "open_leaf_mode", "vpub_actor")

    @classmethod
    def from_namespace(cls, args: argparse.Namespace) -> SearchEvalConfig:
        return cls(**{f.name: getattr(args, f.name) for f in fields(cls) if hasattr(args, f.name)})

    def ext_opp_type(self) -> str:
        key = str(self.opp_type).strip().lower()
        if key not in _OPP_TYPE_TO_EXT:
            raise ValueError(f"Unsupported opp_type={self.opp_type!r}")
        return _OPP_TYPE_TO_EXT[key]

    def resolved_privq_arch(self) -> str:
        raw = str(self.privq_arch).strip()
        if raw:
            return raw
        return "tiny" if str(self.cand_arch).strip().lower() == "tiny" else "auto"

    def resolved_eq_arch(self) -> str:
        raw = str(self.eq_arch).strip()
        if raw:
            return raw
        return "tiny" if str(self.cand_arch).strip().lower() == "tiny" else "auto"

    def resolved_style_arch(self) -> str:
        raw = str(self.rollout_style_arch).strip()
        if raw:
            return raw
        return "tiny" if str(self.cand_arch).strip().lower() == "tiny" else "auto"

    def resolved_oorasu_tau(self) -> float:
        return float(self.tau) if float(self.oorasu_tau) < 0.0 else float(self.oorasu_tau)

    def resolved_k1_worlds(self) -> int:
        k1 = int(self.k1_worlds)
        return int(self.k_worlds) if k1 <= 0 else k1

    def resolved_dedup_margin_gate(self) -> float | None:
        v = float(self.dedup_margin_gate)
        return v if v > 0.0 else None

    def resolved_oorasu_rollout_depth(self) -> int:
        d_oo = int(self.oorasu_rollout_depth)
        return d_oo if d_oo > 0 else int(self.rollout_depth)

    def resolved_b2_logit_bias(
        self,
        *,
        hero_meta: Mapping[str, Any] | None = None,
        ic_meta: Mapping[str, Any] | None = None,
    ) -> float:
        if ic_meta is not None and "b2_logit_bias" in ic_meta:
            ic_bias = float(ic_meta["b2_logit_bias"])
            if not math.isfinite(ic_bias):
                raise ValueError(
                    f"Non-finite b2_logit_bias={ic_meta['b2_logit_bias']!r} in InfoNCE metadata"
                )
            if self.b2_logit_bias is not None:
                cli_bias = float(self.b2_logit_bias)
                if abs(cli_bias - ic_bias) > 1.0e-4:
                    raise ValueError(
                        f"Explicit --b2-logit-bias={cli_bias:.6f} conflicts with InfoNCE "
                        f"checkpoint metadata b2_logit_bias={ic_bias:.6f} "
                        f"(|diff|={abs(cli_bias - ic_bias):.6f} > 1e-4)"
                    )
                return cli_bias
            return ic_bias
        if self.b2_logit_bias is not None:
            return float(self.b2_logit_bias)
        if hero_meta is not None and "b2_pos_weight" in hero_meta:
            try:
                pw = float(hero_meta["b2_pos_weight"])
            except (TypeError, ValueError):
                pw = 0.0
            if math.isfinite(pw) and pw > 0.0:
                return -math.log(pw)
        return -math.log(4.0)

    def parsed_style_ckpts(self) -> list[str]:
        raw = str(self.rollout_style_ckpts or "").strip()
        if not raw:
            return []
        return [p.strip() for p in raw.split(",") if p.strip()]

    def validate(self) -> None:
        if self.search_mode not in ("0ply", "stage1_privq", "design_c_2stage"):
            raise ValueError(f"Unsupported search_mode={self.search_mode!r}")
        if self.search_mode == "stage1_privq" and not self.allow_stage1_override:
            raise ValueError(
                "search_mode='stage1_privq' raw standalone overrides are banned by default "
                "(lost -2.57..-5.44 PL120 across all taus). Pass --allow-stage1-override "
                "explicitly for ablation only."
            )
        needs_privq = self.search_mode != "0ply" and not (
            self.search_mode == "design_c_2stage"
            and bool(self.skip_stage1_privq)
            and self.open_leaf_mode in ("vpub_actor", "vgrp_only")
        )
        if not self.cand_ckpt or (needs_privq and not self.privq_ckpt):
            raise ValueError("--cand-ckpt (and --privq-ckpt when searching) required")
        self.ext_opp_type()
        if int(self.games) <= 0 or int(self.k_worlds) <= 0:
            raise ValueError("games and k_worlds must be positive")
        k1 = self.resolved_k1_worlds()
        if k1 < int(self.k_worlds):
            raise ValueError(f"k1_worlds={k1} must be >= k_worlds={self.k_worlds}")
        if int(self.wave_size) < k1 or (int(self.wave_size) % k1):
            raise ValueError(f"wave_size={self.wave_size} must be divisible by k1_worlds={k1}")
        if not (1 <= int(self.shortlist_m) <= 32) or int(self.rollout_depth) < 0:
            raise ValueError("shortlist_m must be in 1..32 and rollout_depth >= 0")
        if not (0.0 <= float(self.shortlist_slot3_min_pi) <= 1.0):
            raise ValueError("shortlist_slot3_min_pi must be in [0.0, 1.0]")
        if int(self.oorasu_rollout_depth) < 0:
            raise ValueError("oorasu_rollout_depth must be >= 0")
        if self.b2_logit_bias is not None and not math.isfinite(float(self.b2_logit_bias)):
            raise ValueError("b2_logit_bias must be finite")
        if float(self.c_q) <= 0.0:
            raise ValueError("c_q must be positive")
        if float(self.tau) < 0.0 or float(self.beta_mag) < 0.0:
            raise ValueError("tau and beta_mag must be non-negative")
        if int(self.wire_version) not in (6, 7):
            raise ValueError(f"wire_version must be 6 or 7, got {self.wire_version}")
        if int(self.opp_wire_version) not in (6, 7):
            raise ValueError(f"opp_wire_version must be 6 or 7, got {self.opp_wire_version}")
        if not (0.0 < float(self.stage2_rollout_blend) <= 1.0):
            raise ValueError("stage2_rollout_blend must be in (0.0, 1.0]")
        if not (0.0 <= float(self.opd_defensive_anchor_frac) < 1.0):
            raise ValueError("opd_defensive_anchor_frac must be in [0.0, 1.0)")
        if int(self.obscuro_topk) < 0 or not (0.0 <= float(self.obscuro_min_prob) <= 1.0):
            raise ValueError("obscuro_topk must be >= 0 and obscuro_min_prob in [0.0, 1.0]")
        if float(self.s1_disagree_z_min) < 0.0:
            raise ValueError("s1_disagree_z_min must be >= 0.0")
        if int(self.lw_exact_max) < -1 or int(self.lw_exact_max) > 3:
            raise ValueError("lw_exact_max must be in [-1, 3]")
        if (
            float(self.guard_z_min) < 0.0
            or not (0.0 <= float(self.guard_min_pi) <= 1.0)
            or not (0.0 <= float(self.guard_kan_min_pi) <= 1.0)
            or float(self.guard_kan_z_min) < 0.0
            or not (0.0 <= float(self.guard_blueprint_veto_pi) <= 1.0)
            or float(self.guard_blueprint_veto_z) < 0.0
            or float(self.di_guard_delta) < 0.0
            or float(self.di_guard_z_min) < 0.0
            or float(self.sparta_dq_min) < 0.0
            or float(self.sparta_dq_min_tactical) < 0.0
            or float(self.sparta_z_min) < 0.0
            or float(self.sparta_risky_di_dq_min) < 0.0
            or float(self.sparta_risky_di_z_min) < 0.0
        ):
            raise ValueError("Invalid guard_* threshold parameters")
        if self.guard_mode not in ("welch_z", "sparta_ev"):
            raise ValueError(f"Unsupported guard_mode={self.guard_mode!r}")
        if self.open_leaf_mode not in ("privq", "privq_boot", "vgrp_only", "vpub_actor"):
            raise ValueError(f"Unsupported open_leaf_mode={self.open_leaf_mode!r}")
        if self.rollout_style_mode not in ("root", "world"):
            raise ValueError(f"Unsupported rollout_style_mode={self.rollout_style_mode!r}")
        if int(self.k_prop) < 0 or float(self.infonce_temp) <= 0.0:
            raise ValueError("k_prop must be >= 0 and infonce_temp > 0.0")
        if not (0.0 <= float(self.infonce_min_ess_frac) < 1.0):
            raise ValueError(
                f"infonce_min_ess_frac must be in [0.0, 1.0), got {self.infonce_min_ess_frac}"
            )
        if int(self.opd_shard_size) < 1:
            raise ValueError("opd_shard_size must be >= 1")
        if int(self.dump_replays_games) < 0:
            raise ValueError("dump_replays_games must be >= 0 (0=disabled)")
        if int(self.cand_rec_loops) < 0 or int(self.s2_rollout_rec_loops) < 0:
            raise ValueError("cand_rec_loops and s2_rollout_rec_loops must be >= 0")
        if (not math.isfinite(float(self.loop_kl_exit_thr))) or float(self.loop_kl_exit_thr) < 0.0:
            raise ValueError("loop_kl_exit_thr must be finite and >= 0.0")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Phase 4C Design-C mega-batched TPU search evaluation."""
    ap = argparse.ArgumentParser(description="Design-C 2-stage mega-batched TPU search evaluator.")
    ap.add_argument("--tables", "--assets-dir", dest="tables_dir", default="mahcu/assets")
    choices_map: dict[str, tuple[str, ...]] = {
        "search_mode": ("0ply", "stage1_privq", "design_c_2stage", "path_b"),
        "opp_type": ("mortal0308", "epsilon760", "hydra711", "v72"),
        "opp_prec": ("auto", "fp32", "tf32", "bf16"),
        "utility_mode": ("arena", "tenhou", "mean_rank", "chase1", "avoid4"),
        "kernel_backend": ("xla", "tier15", "tier2"),
        "guard_mode": ("welch_z", "sparta_ev"),
        "open_leaf_mode": ("privq", "privq_boot", "vgrp_only", "vpub_actor"),
        "rollout_style_mode": ("root", "world"),
    }
    for f in fields(SearchEvalConfig):
        if f.name == "tables_dir":
            continue
        flag, choices = f"--{f.name.replace('_', '-')}", choices_map.get(f.name)
        if f.name == "opd_defensive_anchor_frac":
            ap.add_argument(
                flag,
                "--defensive-anchor-frac",
                dest="opd_defensive_anchor_frac",
                type=float,
                default=f.default,
            )
        elif f.name == "dump_opd_shards_out":
            ap.add_argument(
                flag,
                "--opd-dump-dir",
                dest="dump_opd_shards_out",
                type=str,
                default=f.default,
            )
        elif f.name in ("cand_ckpt", "opp_type"):
            ap.add_argument(flag, required=True, **({"choices": choices} if choices else {}))
        elif f.name == "b2_logit_bias":
            ap.add_argument(
                flag,
                type=float,
                default=None,
                help=(
                    "Explicit B2 wait logit bias override (default: None => adopt InfoNCE "
                    "ic_meta['b2_logit_bias'], else -ln(hero_meta['b2_pos_weight']), else -ln(4.0))."
                ),
            )
        elif f.name == "opp_fp32":
            ap.add_argument(flag, action="store_true")
        elif isinstance(f.default, bool):
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        elif choices is not None:
            ap.add_argument(flag, default=f.default, choices=choices)
        else:
            ap.add_argument(flag, type=type(f.default), default=f.default)
    ap.add_argument("--scoped-vmem-kib", type=int, default=98304)
    ap.add_argument("--clearml-log", action="store_true")
    ap.add_argument("--clearml-project", default="Hydra3/v7.2")
    ap.add_argument("--clearml-name", default="")
    ap.add_argument("--clearml-iter", type=int, default=0)
    ap.add_argument("--clearml-tags", default="v7.2,tpu,search,design_c,plackett_luce,aivat")
    return ap
