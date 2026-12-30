"""Job specification records and bucket constants for the Multi-Eval Continuous Refill Queue."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

from hydra3_v8.search_v8_tpu import V8SearchConfig

UNIFIED_HERO_BUCKETS: tuple[int, ...] = (32, 64, 128, 256, 384, 512, 640, 1024)
UNIFIED_OPP_BUCKETS: tuple[int, ...] = (32, 64, 128, 256, 384, 512, 640, 1024, 1152)
EPS_SEARCH_OPP_BUCKETS: tuple[int, ...] = (64, 256, 512)
DEFAULT_P2_BUCKETS: tuple[int, ...] = (32, 128)
MAX_MERGED_OPP_BATCH: int = 1152
VC_STRIDE: int = 8
_VALID_QUEUE_OPPS: frozenset[str] = frozenset(
    {"mortal0308", "epsilon760", "hydra711", "v71", "v72"}
)
_V8_CFG_FIELDS: frozenset[str] = frozenset(f.name for f in fields(V8SearchConfig))
_SHARED_MODEL_KEYS: tuple[str, ...] = (
    "cand_ckpt",
    "rollout_ckpts",
    "vgrp_ckpt",
    "infonce_ckpt",
    "wire_version",
    "packed_tok_pub",
    "hard_root_accum_min",
    "hard_root_accum_max_ticks",
    "fuse_portfolio_waves",
)


def _norm_ext_opp(raw: str) -> str:
    ot = str(raw).strip().lower()
    return "v71" if ot == "hydra711" else ot


def _norm_v8_opp(raw: str) -> str:
    ot = str(raw).strip().lower()
    return "hydra711" if ot == "v71" else ot


@dataclass(frozen=True)
class EvalJobSpec:
    """One queued evaluation job (Mode A opponent change and/or Mode B search override)."""

    name: str
    opp_type: str
    opp_ckpt: str
    opp_fp32: bool = False
    games: int = 2048
    seed: int = 91000
    json_out: str = ""
    search_cfg: V8SearchConfig | None = None
    cohort_batch: int = 512
    num_cohorts: int | None = None
    bidirectional: bool = True
    indep_dir_seeds: bool = True
    use_aivat: bool = True

    def ext_opp_type(self) -> str:
        return _norm_ext_opp(self.opp_type)

    def opp_key(self) -> tuple[str, str, bool]:
        return (self.ext_opp_type(), str(self.opp_ckpt).strip(), bool(self.opp_fp32))

    def resolved_num_cohorts(self) -> int:
        if self.num_cohorts is not None:
            return int(self.num_cohorts)
        g, cb = int(self.games), int(self.cohort_batch)
        return 4 if (g >= 2048 and cb == 512) else min(4, max(1, g // max(1, cb)))

    def expected_games(self) -> int:
        g = int(self.games)
        dir_games = max(4, (g + 1) // 2) if self.bidirectional else max(1, g)
        return max(1, (dir_games + 3) // 4) * (2 if self.bidirectional else 1) * 4

    def validate(self) -> None:
        if not str(self.name).strip():
            raise ValueError("EvalJobSpec.name must be non-empty")
        if str(self.opp_type).strip().lower() not in _VALID_QUEUE_OPPS:
            raise ValueError(
                f"Unsupported opp_type={self.opp_type!r}; valid={sorted(_VALID_QUEUE_OPPS)}"
            )
        if not str(self.opp_ckpt).strip():
            raise ValueError(f"Job {self.name!r}: opp_ckpt must be non-empty")
        cb, g = int(self.cohort_batch), int(self.games)
        if cb <= 0 or (cb % 4) != 0:
            raise ValueError(f"Job {self.name!r}: cohort_batch ({cb}) must be > 0 and % 4 == 0")
        g_mod = 8 if self.bidirectional else 4
        if g <= 0 or (g % g_mod) != 0:
            raise ValueError(f"Job {self.name!r}: games ({g}) must be > 0 and % {g_mod} == 0")
        nc = self.resolved_num_cohorts()
        if not (1 <= nc <= VC_STRIDE):
            raise ValueError(f"Job {self.name!r}: num_cohorts ({nc}) must be in [1, {VC_STRIDE}]")
        if self.search_cfg is not None:
            self.search_cfg.validate()

    def resolve_search_cfg(self, base_cfg: V8SearchConfig) -> V8SearchConfig:
        src = self.search_cfg if self.search_cfg is not None else base_cfg
        cfg = replace(
            src,
            opp_type=_norm_v8_opp(self.opp_type),
            opp_ckpt=str(self.opp_ckpt),
            opp_fp32=bool(self.opp_fp32),
            games=int(self.games),
            cohort_batch=int(self.cohort_batch),
            seed=int(self.seed),
            json_out=str(self.json_out),
        )
        cfg.validate()
        return cfg

    @classmethod
    def from_dict(
        cls, raw: Mapping[str, Any], *, base_cfg: V8SearchConfig | None = None
    ) -> EvalJobSpec:
        search_ov = raw.get("search_overrides") or {}
        if not isinstance(search_ov, Mapping):
            raise TypeError(f"Job {raw.get('name')!r}: search_overrides must be a dict")
        scfg: V8SearchConfig | None = None
        if search_ov:
            if base_cfg is None:
                raise ValueError("base_cfg is required when job specifies search_overrides")
            unknown = sorted(set(search_ov) - _V8_CFG_FIELDS)
            if unknown:
                raise ValueError(f"Unknown search_overrides keys: {unknown}")
            scfg = replace(base_cfg, **dict(search_ov))
        return cls(
            name=str(raw["name"]),
            opp_type=str(raw["opp_type"]),
            opp_ckpt=str(raw["opp_ckpt"]),
            opp_fp32=bool(raw.get("opp_fp32", False)),
            games=int(raw.get("games", 2048)),
            seed=int(raw.get("seed", base_cfg.seed if base_cfg is not None else 91000)),
            json_out=str(raw.get("json_out", "")),
            search_cfg=scfg,
            cohort_batch=int(raw.get("cohort_batch", 512)),
            num_cohorts=None if raw.get("num_cohorts") is None else int(raw["num_cohorts"]),
            bidirectional=bool(raw.get("bidirectional", True)),
            indep_dir_seeds=bool(raw.get("indep_dir_seeds", True)),
            use_aivat=bool(raw.get("use_aivat", True)),
        )


def load_jobs_json(path: str | Path, base_cfg: V8SearchConfig) -> list[EvalJobSpec]:
    """Load and validate a list of `EvalJobSpec` records from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_jobs = data["jobs"] if isinstance(data, Mapping) and "jobs" in data else data
    if not isinstance(raw_jobs, list) or not raw_jobs:
        raise ValueError(f"{path}: expected a non-empty JSON list of job objects")
    jobs = [EvalJobSpec.from_dict(item, base_cfg=base_cfg) for item in raw_jobs]
    for j in jobs:
        j.validate()
    return jobs
