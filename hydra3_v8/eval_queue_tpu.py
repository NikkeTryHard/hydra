"""Multi-Eval Continuous Refill Queue (Option A2) for Hydra3 v8 TPU v6e-1 Search.

Runs heterogeneous multi-bot gauntlets (Mode A: Mortal -> Epsilon -> H711), multi-variant
search sweeps (Mode B: V2_ref / arm2 / arm3), or mixed A+B schedules inside ONE resident
`V8SearchEngine` + `BeliefSearchPool` with zero C++ changes and zero extra XLA compiles.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import sys
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hydra3_v8._runtime import (
    build_ext_eval_config,
    build_v8_summary_dict,
    create_belief_search_pool,
    ensure_tpu_import_path,
    load_ckpt_cfg,
    load_tpu_search_models,
    make_root_actor_wrapper,
    make_sb_actor_wrapper,
    print_v8_summary,
    resolve_b2_logit_bias,
    resolve_rollout_wave_cap,
    resolve_vgrp_ckpt_path,
    warmup_v8_tpu_buckets,
)
from hydra3_v8.joint_dfa_proposal import resolve_proposal_mode
from hydra3_v8.search_v8_tpu import (
    V8SearchConfig,
    V8SearchEngine,
    V8SearchTelemetry,
    _normalize_negative_csv_argv,
    build_arg_parser,
)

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


class _MultiPoolRouter:
    """Routes virtual cohort IDs `vc_id = job_id * 8 + local_c` to `(pools[job_id], local_c)`."""

    def __init__(self) -> None:
        self._pools: dict[int, Any] = {}

    def register_pool(self, job_id: int, pool: Any) -> None:
        self._pools[int(job_id)] = pool

    def unregister_pool(self, job_id: int) -> None:
        self._pools.pop(int(job_id), None)

    def has_pool(self, job_id: int) -> bool:
        return int(job_id) in self._pools

    def _resolve(self, vc_id: int) -> tuple[Any, int]:
        job_id, local_c = divmod(int(vc_id), VC_STRIDE)
        pool = self._pools.get(job_id)
        if pool is None:
            raise KeyError(f"_MultiPoolRouter: no active pool for job_id={job_id} (vc_id={vc_id})")
        return pool, local_c

    def get_hero_state_bytes_and_actions(
        self, vc_id: int, slots: np.ndarray
    ) -> tuple[list[bytes], np.ndarray]:
        pool, lc = self._resolve(vc_id)
        return pool.get_hero_state_bytes_and_actions(lc, slots)

    def get_hero_riichi_snaps(self, vc_id: int, slots: np.ndarray) -> Any:
        pool, lc = self._resolve(vc_id)
        fn = getattr(pool, "get_hero_riichi_snaps", None)
        return fn(lc, slots) if callable(fn) else None

    def get_hero_root_uids(self, vc_id: int, slots: np.ndarray) -> np.ndarray | None:
        pool, lc = self._resolve(vc_id)
        fn = getattr(pool, "get_hero_root_uids", None)
        return fn(lc, slots) if callable(fn) else None

    def unpause_lanes_with_actions(
        self, vc_id: int, lanes: np.ndarray, mahcu_actions: np.ndarray
    ) -> None:
        pool, lc = self._resolve(vc_id)
        pool.unpause_lanes_with_actions(lc, lanes, mahcu_actions)


def _pick_bucket_ge(n: int, buckets: Sequence[int]) -> int:
    for b in buckets:
        if int(n) <= int(b):
            return int(b)
    return int(buckets[-1])


def _concat_pad_many_axis0(
    arrays: Sequence[np.ndarray], counts: Sequence[int], b_pad: int, pad_val: float = 0
) -> np.ndarray:
    first = np.asarray(arrays[0])
    out = np.empty((int(b_pad), *first.shape[1:]), dtype=first.dtype)
    off = 0
    for arr, cnt in zip(arrays, counts):
        if cnt > 0:
            out[off : off + cnt] = np.asarray(arr)[:cnt]
            off += cnt
    if off < int(b_pad):
        out[off:] = pad_val
    return out


def _chunk_indexed_dicts(
    items: Sequence[tuple[int, dict[str, Any]]],
    count_key: str,
    cap: int,
    packed_key: str | None = None,
) -> list[list[tuple[int, dict[str, Any], int]]]:
    chunks: list[list[tuple[int, dict[str, Any], int]]] = []
    cur: list[tuple[int, dict[str, Any], int]] = []
    cur_n, cur_pk = 0, None
    for s_i, d in items:
        cnt = int(d.get(count_key, 0))
        if cnt <= 0:
            continue
        is_pk = (packed_key in d) if packed_key is not None else None
        if cur and (cur_n + cnt > cap or (packed_key is not None and is_pk != cur_pk)):
            chunks.append(cur)
            cur, cur_n, cur_pk = [], 0, None
        cur.append((s_i, d, cnt))
        cur_n += cnt
        cur_pk = is_pk
    if cur:
        chunks.append(cur)
    return chunks


def _merge_dict_fields(
    ds: Sequence[dict[str, Any]],
    counts: Sequence[int],
    b_pad: int,
    specs: Sequence[tuple[str, float]],
    opt_specs: Sequence[tuple[str, float]] = (),
) -> dict[str, Any]:
    out = {k: _concat_pad_many_axis0([d[k] for d in ds], counts, b_pad, pv) for k, pv in specs}
    for k, pv in opt_specs:
        if all(k in d for d in ds):
            out[k] = _concat_pad_many_axis0([d[k] for d in ds], counts, b_pad, pv)
    return out


def _merge_opp_preps_many(
    indexed_preps: Sequence[tuple[int, dict[str, Any]]],
    opp_type: str,
    buckets: Sequence[int],
    *,
    max_batch: int = MAX_MERGED_OPP_BATCH,
) -> list[tuple[dict[str, Any], list[tuple[int, int, int]]]]:
    """Merge active cohort preps sharing one non-Epsilon `opp_key` into `<= max_batch` chunks."""
    cap = min(int(max_batch), int(buckets[-1]))
    pk_key = "opp_obs_bin" if opp_type == "mortal0308" else None
    merged_out: list[tuple[dict[str, Any], list[tuple[int, int, int]]]] = []
    for ch in _chunk_indexed_dicts(indexed_preps, "n_opp", cap, pk_key):
        if len(ch) == 1:
            s_i, p0, n0 = ch[0]
            merged_out.append((p0, [(s_i, 0, n0)]))
            continue
        ps, counts = [p for _, p, _ in ch], [n for _, _, n in ch]
        n_tot = sum(counts)
        b_o = _pick_bucket_ge(n_tot, buckets)
        s_map: list[tuple[int, int, int]] = []
        off = 0
        for s_i, _, cnt in ch:
            s_map.append((s_i, off, cnt))
            off += cnt
        if opp_type == "mortal0308":
            fspecs = (
                (("opp_obs_bin", 0), ("opp_obs_cont", 0.0), ("opp_mask46", 1))
                if all("opp_obs_bin" in p for p in ps)
                else (("opp_obs", 0.0), ("opp_mask46", 1))
            )
            md = {"n_opp": n_tot, "b_opp": b_o, **_merge_dict_fields(ps, counts, b_o, fspecs)}
        elif opp_type == "v71":
            fspecs = (("opp_tokens", 0), ("opp_cands", -1), ("opp_n_legal", 1))
            md = {"n_opp": n_tot, "b_opp": b_o, **_merge_dict_fields(ps, counts, b_o, fspecs)}
            if all("v71_cand_words_u32" in p for p in ps):
                cw0 = np.asarray(ps[0]["v71_cand_words_u32"])
                cw_out = np.zeros((cw0.shape[0], b_o, cw0.shape[2]), dtype=cw0.dtype)
                pos = 0
                for p, cnt in zip(ps, counts):
                    cw_out[:, pos : pos + cnt, :] = np.asarray(p["v71_cand_words_u32"])[:, :cnt, :]
                    pos += cnt
                md["v71_cand_words_u32"] = cw_out
        else:
            fspecs = (
                ("opp_tok_pad128_u16", 0),
                ("opp_events_u32", 0),
                ("opp_event_lens", 0),
                ("opp_desc_bk", -1),
                ("opp_legal_counts", 1),
            )
            opts = (("opp_tok_ext_u16", 0), ("opp_cand_feat_u16", 0))
            md = {"n_opp": n_tot, "b_opp": b_o, **_merge_dict_fields(ps, counts, b_o, fspecs, opts)}
        merged_out.append((md, s_map))
    return merged_out


def _merge_mortal_p2_many(
    indexed_p2: Sequence[tuple[int, dict[str, Any]]], p2_buckets: Sequence[int]
) -> list[tuple[dict[str, Any], list[tuple[int, int, int]]]]:
    """Merge non-empty Mortal Pass-2 dicts across active cohorts into `<= p2_buckets[-1]` chunks."""
    out: list[tuple[dict[str, Any], list[tuple[int, int, int]]]] = []
    for ch in _chunk_indexed_dicts(indexed_p2, "n_pass2", int(p2_buckets[-1]), "obs_bin"):
        if len(ch) == 1:
            s_i, d0, n0 = ch[0]
            out.append((d0, [(s_i, 0, n0)]))
            continue
        ds, counts = [d for _, d, _ in ch], [n for _, _, n in ch]
        n_tot = sum(counts)
        b_p2 = _pick_bucket_ge(n_tot, p2_buckets)
        s_map: list[tuple[int, int, int]] = []
        off = 0
        for s_i, _, cnt in ch:
            s_map.append((s_i, off, cnt))
            off += cnt
        fspecs = (
            (("obs_bin", 0), ("obs_cont", 0.0), ("mask46", 1))
            if all("obs_bin" in d for d in ds)
            else (("obs", 0.0), ("mask46", 1))
        )
        out.append(
            (
                {"n_pass2": n_tot, "b_pass2": b_p2, **_merge_dict_fields(ds, counts, b_p2, fspecs)},
                s_map,
            )
        )
    return out


def _resolve_queue_buckets(jobs: Sequence[EvalJobSpec]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    max_cb = max(int(j.cohort_batch) for j in jobs)
    if max_cb >= 128:
        hb = (
            (*UNIFIED_HERO_BUCKETS, max_cb)
            if max_cb > UNIFIED_HERO_BUCKETS[-1]
            else UNIFIED_HERO_BUCKETS
        )
        ob = (
            (*UNIFIED_OPP_BUCKETS, max_cb)
            if max_cb > UNIFIED_OPP_BUCKETS[-1]
            else UNIFIED_OPP_BUCKETS
        )
        return hb, ob
    small = tuple(sorted({max_cb, min(128, max_cb * 2), min(256, max_cb * 4)}))
    return small, small


def _resolve_eps_buckets(cohort_batch: int) -> tuple[int, ...]:
    cb = int(cohort_batch)
    if cb < 64:
        return (cb,)
    vals = [b for b in EPS_SEARCH_OPP_BUCKETS if b <= cb]
    if (not vals) or vals[-1] < cb:
        vals.append(cb)
    return tuple(vals)


@dataclass
class _JobRuntime:
    job_id: int
    spec: EvalJobSpec
    search_cfg: V8SearchConfig
    ext_cfg: Any
    opp_type: str
    opp_key: tuple[str, str, bool]
    num_cohorts: int
    expected_games: int
    opp_buckets: tuple[int, ...]
    pool: Any | None = None
    done_cohorts: int = 0
    retired: bool = False
    t0: float = 0.0


@dataclass
class _ActiveCohort:
    job_id: int
    local_c: int
    vc_id: int
    prep: dict[str, Any]
    n_alive: int


def _create_job_ext_pool(mext: Any, jr: _JobRuntime, *, opp_adapter: Any) -> Any:
    ext_cfg, opp_norm = jr.ext_cfg, jr.opp_type
    req_t = int(ext_cfg.num_threads)
    if req_t <= 0:
        n_cpus = os.cpu_count() or 16
        req_t = min(n_cpus, 24, max(4, n_cpus - 8))
    base_kw: dict[str, Any] = {
        "tables_dir": str(ext_cfg.tables_dir),
        "batch_per_cohort": int(jr.spec.cohort_batch),
        "num_cohorts": int(jr.num_cohorts),
        "num_threads": req_t,
        "opp_type": opp_norm,
        "hero_wire_version": int(ext_cfg.cand_wire_version),
        "opp_wire_version": int(ext_cfg.opp_wire_version),
    }
    extra = (
        {"packed_mortal": True}
        if opp_norm == "mortal0308"
        else ({"epsilon_rel_attr": True} if opp_norm == "epsilon760" else {})
    )
    try:
        pool = mext.ExtEvalPool(**base_kw, **extra)
    except TypeError:
        pool = mext.ExtEvalPool(**base_kw)
    if opp_norm == "mortal0308" and hasattr(pool, "packed_mortal"):
        pool.packed_mortal = True
        if hasattr(opp_adapter, "use_packed_mortal"):
            opp_adapter.use_packed_mortal = True
    if opp_norm == "epsilon760":
        for attr, val in (
            ("epsilon_rel_attr", True),
            ("epsilon_2d_pack", bool(getattr(opp_adapter, "use_pallas", False))),
            ("epsilon_force_max_bucket", True),
        ):
            if hasattr(pool, attr):
                setattr(pool, attr, val)
    return pool


def _reset_job_pool(pool: Any, jr: _JobRuntime) -> None:
    kw: dict[str, Any] = {
        "seed": int(jr.spec.seed),
        "total_games": int(jr.spec.games),
        "bidirectional": bool(jr.spec.bidirectional),
        "indep_dir_seeds": bool(jr.spec.indep_dir_seeds),
        "use_aivat": bool(jr.spec.use_aivat),
        "opp_type": jr.opp_type,
    }
    try:
        pool.reset_ext_eval(
            **kw,
            hero_wire_version=int(jr.ext_cfg.cand_wire_version),
            opp_wire_version=int(jr.ext_cfg.opp_wire_version),
        )
    except TypeError:
        pool.reset_ext_eval(**kw)


def _step_job_cohort(
    pool: Any,
    jr: _JobRuntime,
    lc: int,
    h_act: np.ndarray | None,
    o_act: np.ndarray | None,
    p2_act: np.ndarray | None,
    hb: tuple[int, ...],
    *,
    allow_pause: bool,
) -> dict[str, Any]:
    kw: dict[str, Any] = {"allow_pause_neg1": True} if allow_pause else {}
    if jr.opp_type == "mortal0308":
        return pool.step_and_prepare_mortal(lc, h_act, o_act, p2_act, hb, jr.opp_buckets, **kw)
    fn = getattr(
        pool,
        "step_and_prepare_epsilon"
        if jr.opp_type == "epsilon760"
        else ("step_and_prepare_v71" if jr.opp_type == "v71" else "step_and_prepare_v72"),
    )
    return fn(lc, h_act, o_act, hb, jr.opp_buckets, **kw)


def _d2h_opp_out(o_d: Any, n_o: int) -> np.ndarray | None:
    if o_d is None or n_o <= 0:
        return None
    if isinstance(o_d, np.ndarray):
        return np.ascontiguousarray(o_d[:n_o], dtype=np.int32)
    import jax

    if isinstance(o_d, tuple) and len(o_d) == 5 and o_d[0] == "split":
        _, a0_d, n0, a1_d, n1 = o_d
        a0_r, a1_r = jax.device_get((a0_d, a1_d))
        cat = np.concatenate(
            (
                np.asarray(a0_r, dtype=np.int32)[: int(n0)],
                np.asarray(a1_r, dtype=np.int32)[: int(n1)],
            )
        )
        return np.ascontiguousarray(cat[:n_o], dtype=np.int32)
    return np.ascontiguousarray(
        np.asarray(jax.device_get(o_d), dtype=np.int32)[:n_o], dtype=np.int32
    )


def _warmup_epsilon_once(
    adp: Any,
    sample_ob: dict[str, Any],
    opp_b: tuple[int, ...],
    *,
    force_max: bool,
    use_2d: bool,
    use_flat: bool,
) -> None:
    from hydra3_tpu.ext.eval_ext_tpu import _pack_eps_dict_to_flat, _resolve_eps_warmup_plan

    pack_2d = (
        importlib.import_module("hydra3_tpu.ext.epsilon_vmem").pack_eps_dict_to_2d
        if use_2d
        else None
    )
    w_bs, w_shps = _resolve_eps_warmup_plan(opp_b, force_max_bucket=force_max)
    for bi in w_bs:
        for ev_m, tr_m, act_m in w_shps:
            wb: dict[str, Any] = {}
            for k, v in sample_ob.items():
                if not isinstance(v, np.ndarray):
                    wb[k] = v
                    continue
                shp = [int(bi), *v.shape[1:]]
                if k in ("event_cat", "event_scalar"):
                    shp[1] = ev_m
                elif k == "rel_codes":
                    shp[1], shp[2] = 39 + ev_m, 39 + ev_m
                elif k == "rel_attr":
                    shp[1], shp[2] = 39 + ev_m, 9
                elif k in (
                    "trans_cat",
                    "trans_scalar",
                    "trans_code",
                    "trans_flags",
                    "discard_exact",
                ):
                    shp[1] = tr_m
                elif k in ("action_col", "action_exact", "prior"):
                    shp[1] = act_m
                arr = np.zeros(tuple(shp), dtype=v.dtype)
                if k == "n_events":
                    arr[:] = ev_m
                elif k == "n_actions":
                    arr[:] = min(act_m, 14)
                elif k == "rel_attr":
                    arr[:, 0, 2] = ev_m + 1
                wb[k] = arr
            wp: dict[str, Any] = {"n_opp": int(bi), "opp_batch": wb}
            if pack_2d is not None:
                wp["opp_batch_2d"] = pack_2d(wb)
            elif use_flat:
                wp["opp_batch_flat"] = _pack_eps_dict_to_flat(wb)
            out_w = adp.put_and_launch(wp, False)
            if out_w is not None and hasattr(out_w, "block_until_ready"):
                out_w.block_until_ready()


def run_eval_queue(
    base_cfg: V8SearchConfig,
    jobs: Sequence[EvalJobSpec],
    *,
    watermark: int = 1536,
    max_ticks: int = 0,
    models_override: Any = None,
    search_pool_override: Any = None,
    opp_adapters_override: Mapping[tuple[str, str, bool], Any] | None = None,
    pool_factory_override: Callable[[int, EvalJobSpec, Any, Any], Any] | None = None,
    mext_override: Any = None,
    vgrp_path_override: Path | None = None,
    on_job_retired: Callable[[int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run all queued jobs continuously on ONE resident TPU `V8SearchEngine` + `BeliefSearchPool`."""
    if not jobs:
        raise ValueError("run_eval_queue requires at least one EvalJobSpec")
    if int(watermark) <= 0:
        raise ValueError(f"watermark must be positive, got {watermark}")
    base_cfg.validate()
    for job in jobs:
        job.validate()
    resolved_cfgs = [j.resolve_search_cfg(base_cfg) for j in jobs]
    for job, j_cfg in zip(jobs, resolved_cfgs):
        for sk in _SHARED_MODEL_KEYS:
            if getattr(j_cfg, sk) != getattr(base_cfg, sk):
                raise ValueError(f"Job {job.name!r} overrides shared field {sk}")
        if len(jobs) > 1:
            prop_m = resolve_proposal_mode(
                getattr(j_cfg, "proposal_mode", ""),
                bool(getattr(j_cfg, "constructive_tenpai", False)),
            )
            if prop_m != "defensive_mis":
                raise ValueError(
                    f"Multi-job eval queue requires proposal_mode='defensive_mis' for "
                    f"flush-invariant per-root RNG; job {job.name!r} resolved {prop_m!r}"
                )

    vgrp_path = (
        vgrp_path_override
        if vgrp_path_override is not None
        else resolve_vgrp_ckpt_path(base_cfg.vgrp_ckpt)
    )
    ensure_tpu_import_path()
    cur_libtpu = os.environ.get("LIBTPU_INIT_ARGS", "")
    if "xla_tpu_scoped_vmem_limit_kib" not in cur_libtpu:
        os.environ["LIBTPU_INIT_ARGS"] = (
            cur_libtpu + " --xla_tpu_scoped_vmem_limit_kib=98304"
        ).strip()

    import jax
    from hydra3_tpu.config import detect_tpu_kernel_config, payoff_vector
    from hydra3_tpu.ext.eval_ext_tpu import (
        AIVAT_CHANNELS,
        EvalCombatCounts,
        _OpponentAdapter,
        atomic_write_json,
        build_eval_json_summary,
    )
    from hydra3_tpu.kernels.dispatch import make_kernel_ops

    mext = mext_override if mext_override is not None else importlib.import_module("_mahcu_tpu_ext")
    wire_v, portfolio_paths, packed_tok = (
        int(base_cfg.wire_version),
        base_cfg.portfolio_paths(),
        bool(base_cfg.packed_tok_pub),
    )
    max_k = max(int(c.k_worlds) for c in resolved_cfgs)
    max_m = max(int(c.shortlist_m) for c in resolved_cfgs)
    req_slots = 9 if (len(portfolio_paths) == 3 and bool(base_cfg.fuse_portfolio_waves)) else 6
    sp_cpp: Any | None = search_pool_override
    if models_override is not None:
        models = models_override
    else:
        if packed_tok and sp_cpp is None:
            wc0 = resolve_rollout_wave_cap(
                max_k, max_m, is_cpu=(jax.devices()[0].platform == "cpu")
            )
            sp_cpp = create_belief_search_pool(
                mext,
                base_cfg.tables_dir,
                batch_size=wc0,
                num_threads=base_cfg.num_threads,
                wire_version=wire_v,
                num_slots=req_slots,
                packed_tok_pub=True,
            )
        models = load_tpu_search_models(
            mext=mext,
            cand_ckpt=base_cfg.cand_ckpt,
            portfolio_paths=portfolio_paths,
            wire_v=wire_v,
            k_worlds=max_k,
            shortlist_m=max_m,
            oracle_belief=all(bool(c.oracle_belief) for c in resolved_cfgs),
            infonce_ckpt=base_cfg.infonce_ckpt,
            packed_tok_pub=packed_tok,
            sp=sp_cpp,
        )
    hero_wv = getattr(models.hero_cfg, "wire_version", None)
    if hero_wv is not None and int(hero_wv) != wire_v:
        raise ValueError(
            f"Hero checkpoint {base_cfg.cand_ckpt!r} has wire_version={int(hero_wv)}, "
            f"but --wire-version={wire_v} was passed; pass --wire-version {int(hero_wv)}."
        )
    if sp_cpp is None:
        sp_cpp = create_belief_search_pool(
            mext,
            base_cfg.tables_dir,
            batch_size=models.wave_cap,
            num_threads=base_cfg.num_threads,
            wire_version=wire_v,
            num_slots=req_slots,
            packed_tok_pub=packed_tok,
        )
    if hasattr(sp_cpp, "load_vgrp"):
        sp_cpp.load_vgrp(str(vgrp_path))

    hero_buckets, opp_buckets = _resolve_queue_buckets(jobs)
    p2_buckets = DEFAULT_P2_BUCKETS
    b2_bias = resolve_b2_logit_bias(hero_meta=models.hero_meta, infonce_meta=models.infonce_meta)
    tpu_info = detect_tpu_kernel_config("xla" if models.is_cpu else "tier2")
    tpu_chip = tpu_info.chip_name
    eff_backend = "xla" if models.is_cpu else tpu_info.backend
    hero_directed = bool(getattr(models.hero_cfg, "directed_graph_bias", False))
    rkops_by_directed: dict[bool, dict[str, Any]] = {hero_directed: models.hero_ops}

    def _get_opp_rkops(directed: bool) -> dict[str, Any]:
        flag = bool(directed)
        if flag not in rkops_by_directed:
            rkops_by_directed[flag] = make_kernel_ops(eff_backend, directed_graph_bias=flag)[1]
        return rkops_by_directed[flag]

    adapters: dict[tuple[str, str, bool], Any] = (
        dict(opp_adapters_override) if opp_adapters_override is not None else {}
    )
    opp_v72_cfgs: dict[tuple[str, str, bool], Any] = {}
    for j_spec, j_cfg in zip(jobs, resolved_cfgs):
        okey = j_spec.opp_key()
        if okey in adapters:
            continue
        ot = j_spec.ext_opp_type()
        ov72 = load_ckpt_cfg(j_spec.opp_ckpt, None) if ot == "v72" else None
        opp_v72_cfgs[okey] = ov72
        tmp_ext = build_ext_eval_config(j_cfg, models.hero_cfg.preset, ov72, models.is_cpu)
        opp_rkops = (
            _get_opp_rkops(bool(getattr(ov72, "directed_graph_bias", False)))
            if (ot == "v72" and ov72 is not None)
            else models.hero_ops
        )
        adapters[okey] = _OpponentAdapter(
            ot,
            j_spec.opp_ckpt,
            tmp_ext.opp_arch,
            tmp_ext.resolve_opp_prec()[0],
            opp_rkops,
            models.dev,
            use_pallas=(not models.is_cpu),
            opp_wire_version=tmp_ext.opp_wire_version,
            opp_v72_cfg_override=ov72,
        )

    if not models.is_cpu:
        use_sb = any(
            float(c.safebayes_eta) > 0.0 and not bool(c.oracle_belief) for c in resolved_cfgs
        )
        uniq_k_props = tuple(dict.fromkeys(int(c.k_prop) for c in resolved_cfgs))
        warmup_v8_tpu_buckets(
            root_jit=models.root_jit,
            hero_fwd_p=models.hero_fwd_p,
            hero_buckets=hero_buckets,
            wire_v=wire_v,
            jits_by_cfg=models.jits_by_cfg,
            portfolio_cfgs=models.portfolio_cfgs,
            portfolio_infs=models.portfolio_infs,
            rollout_buckets=models.rollout_buckets,
            pub_splits=models.pub_splits,
            infonce_jit=models.infonce_jit,
            infonce_params=models.infonce_params,
            infonce_use_physics=models.infonce_use_physics,
            hero_width=int(models.hero_cfg.width),
            k_prop=uniq_k_props[0],
            sh=models.sharding,
            sb_actor_jit=models.sb_actor_jit if use_sb else None,
            infonce_indexed_jit=models.infonce_indexed_jit,
            portfolio_bound_jits=models.portfolio_bound_jits or None,
            fused_portfolio_jits=models.fused_portfolio_jits
            if base_cfg.fuse_portfolio_waves
            else None,
            packed_tok_pub=packed_tok,
        )
        if (
            len(uniq_k_props) > 1
            and models.infonce_params is not None
            and (models.infonce_jit is not None or models.infonce_indexed_jit is not None)
        ):
            for extra_kp in uniq_k_props[1:]:
                warmup_v8_tpu_buckets(
                    root_jit=lambda *_a: 0,
                    hero_fwd_p=models.hero_fwd_p,
                    hero_buckets=hero_buckets,
                    wire_v=wire_v,
                    jits_by_cfg={},
                    portfolio_cfgs=(),
                    portfolio_infs=(),
                    rollout_buckets=(),
                    pub_splits={},
                    infonce_jit=models.infonce_jit,
                    infonce_params=models.infonce_params,
                    infonce_use_physics=models.infonce_use_physics,
                    hero_width=int(models.hero_cfg.width),
                    k_prop=extra_kp,
                    sh=models.sharding,
                    sb_actor_jit=None,
                    infonce_indexed_jit=models.infonce_indexed_jit,
                    portfolio_bound_jits=None,
                    fused_portfolio_jits=None,
                    packed_tok_pub=packed_tok,
                )
        for okey, adp in adapters.items():
            if okey[0] != "epsilon760" and hasattr(adp, "warmup_buckets"):
                adp.warmup_buckets(opp_buckets, p2_buckets)

    router = _MultiPoolRouter()
    job_rts: list[_JobRuntime] = []
    tel_by_job: dict[int, V8SearchTelemetry] = {}
    vc_to_job: dict[int, int] = {}
    vc_to_cfg: dict[int, V8SearchConfig] = {}
    vc_to_seed: dict[int, int] = {}
    vc_to_local_c: dict[int, int] = {}
    for jid, (j_spec, j_cfg) in enumerate(zip(jobs, resolved_cfgs)):
        ot, okey, nc = j_spec.ext_opp_type(), j_spec.opp_key(), j_spec.resolved_num_cohorts()
        ext_j = replace(
            build_ext_eval_config(
                j_cfg, models.hero_cfg.preset, opp_v72_cfgs.get(okey), models.is_cpu
            ),
            bidirectional=bool(j_spec.bidirectional),
            indep_dir_seeds=bool(j_spec.indep_dir_seeds),
            use_aivat=bool(j_spec.use_aivat),
            json_out="",
        )
        job_rts.append(
            _JobRuntime(
                jid,
                j_spec,
                j_cfg,
                ext_j,
                ot,
                okey,
                nc,
                j_spec.expected_games(),
                _resolve_eps_buckets(j_spec.cohort_batch) if ot == "epsilon760" else opp_buckets,
            )
        )
        tel_by_job[jid] = V8SearchTelemetry()
        for lc in range(nc):
            vc = jid * VC_STRIDE + lc
            vc_to_job[vc], vc_to_cfg[vc], vc_to_seed[vc], vc_to_local_c[vc] = (
                jid,
                j_cfg,
                int(j_spec.seed),
                lc,
            )

    u_mode: Any = getattr(base_cfg, "utility_mode", "arena") or "arena"
    engine = V8SearchEngine(
        cfg=base_cfg,
        mext=mext,
        eval_pool=router,
        sp=sp_cpp,
        root_actor_fn=make_root_actor_wrapper(models),
        portfolio_infer_params=models.portfolio_infs,
        portfolio_rollout_jits=tuple(models.jits_by_cfg[pc] for pc in models.portfolio_cfgs),
        pub_splits=models.pub_splits,
        rollout_buckets=models.rollout_buckets,
        wave_cap=models.wave_cap,
        u4_payoff=np.asarray(payoff_vector(u_mode), dtype=np.float32),
        sharding=models.sharding,
        b2_logit_bias=b2_bias,
        infonce_score_fn=models.infonce_jit,
        infonce_params=models.infonce_params,
        infonce_use_physics=models.infonce_use_physics,
        is_cpu=models.is_cpu,
        num_slots=req_slots,
        hero_buckets=hero_buckets,
        sb_actor_fn=make_sb_actor_wrapper(models),
        infonce_indexed_fn=models.infonce_indexed_jit,
        infonce_meta=models.infonce_meta,
        portfolio_bound_jits=models.portfolio_bound_jits,
        fused_portfolio_jits=models.fused_portfolio_jits,
        fuse_portfolio_waves=bool(base_cfg.fuse_portfolio_waves),
        packed_tok_pub=packed_tok,
        telemetry_by_job=tel_by_job,
        vc_to_job=vc_to_job,
        vc_to_cfg=vc_to_cfg,
        vc_to_seed=vc_to_seed,
        vc_to_local_c=vc_to_local_c,
    )

    pending: deque[tuple[int, int]] = deque(
        (jr.job_id, lc) for jr in job_rts for lc in range(jr.num_cohorts)
    )
    active_slots: list[_ActiveCohort] = []
    summaries: dict[int, dict[str, Any]] = {}
    eps_warmed: set[tuple[tuple[str, str, bool], tuple[int, ...]]] = set()
    eff_max_ticks = (
        int(max_ticks)
        if int(max_ticks) > 0
        else max(32768, sum(jr.expected_games for jr in job_rts) * 4)
    )

    def _retire_if_ready(jid: int) -> None:
        jr = job_rts[jid]
        if jr.retired or jr.done_cohorts < jr.num_cohorts:
            return
        if engine.pending_hard_root_count(jid) != 0:
            raise RuntimeError(f"Job {jr.spec.name!r} has pending paused roots at retirement")
        assert jr.pool is not None
        h = jr.pool.get_finished_quad_aivat_and_combat()
        q1_p = np.asarray(h.get("quads_1v3_p", np.empty((0, 4))), dtype=np.float64)
        q1_sc = np.asarray(h.get("quads_1v3_score", np.empty((0,))), dtype=np.float64)
        q1_cv = np.asarray(
            h.get("quads_1v3_cv", np.zeros((q1_p.shape[0], AIVAT_CHANNELS))), dtype=np.float64
        )
        q3_p = np.asarray(h.get("quads_3v1_p", np.empty((0, 4))), dtype=np.float64)
        q3_sc = np.asarray(h.get("quads_3v1_score", np.empty((0,))), dtype=np.float64)
        q3_cv = np.asarray(
            h.get("quads_3v1_cv", np.zeros((q3_p.shape[0], AIVAT_CHANNELS))), dtype=np.float64
        )
        games_to = int(h.get("games_timed_out", 0))
        quad_g = (int(q1_p.shape[0]) + (int(q3_p.shape[0]) if jr.spec.bidirectional else 0)) * 4
        fin_g = int(h["games_finished"]) if "games_finished" in h else quad_g
        if games_to > 0 or fin_g != jr.expected_games or quad_g != jr.expected_games:
            raise RuntimeError(
                f"Job {jr.spec.name!r} incomplete: {fin_g}/{quad_g}/{jr.expected_games}"
            )
        raw_eval = build_eval_json_summary(
            jr.ext_cfg,
            quads_1v3_p=q1_p,
            quads_1v3_score=q1_sc,
            quads_1v3_cv=q1_cv,
            quads_3v1_p=q3_p,
            quads_3v1_score=q3_sc,
            quads_3v1_cv=q3_cv,
            combat_1v3=EvalCombatCounts.from_array(h.get("combat_1v3")),
            combat_3v1=EvalCombatCounts.from_array(h.get("combat_3v1")),
            eval_wall_s=max(time.perf_counter() - jr.t0, 1.0e-6),
            games_timed_out=games_to,
            eff_batch_games=jr.spec.cohort_batch * jr.num_cohorts,
            tpu_chip=tpu_chip,
            nn_buckets=hero_buckets,
        )
        j_cfg = jr.search_cfg
        summary = build_v8_summary_dict(
            raw_eval,
            tel_by_job[jid].to_dict(),
            j_cfg,
            vgrp_path=vgrp_path,
            portfolio_paths=portfolio_paths,
            infonce_use_physics=models.infonce_use_physics,
            b2_bias=b2_bias,
        )
        summary.update(
            job_name=jr.spec.name,
            search_mp_pikl_tau=float(j_cfg.mp_pikl_tau),
            search_mp_pikl_leak_weight=float(j_cfg.mp_pikl_leak_weight),
            search_mp_pikl_deterministic=bool(j_cfg.mp_pikl_deterministic),
            search_margin_gate_tau_m=float(j_cfg.margin_gate_tau_m),
            search_ggse_eps=float(j_cfg.ggse_eps),
            search_hard_root_accum_min=int(j_cfg.hard_root_accum_min),
            search_hard_root_accum_max_ticks=int(j_cfg.hard_root_accum_max_ticks),
        )
        if jr.spec.json_out:
            atomic_write_json(jr.spec.json_out, summary)
        summaries[jid], jr.retired = summary, True
        router.unregister_pool(jid)
        jr.pool = None
        print_v8_summary(summary)
        if on_job_retired is not None:
            on_job_retired(jid, summary)

    def _admit() -> None:
        n_alive_tot = sum(a.n_alive for a in active_slots)
        while pending and ((not active_slots) or n_alive_tot <= int(watermark)):
            jid, lc = pending.popleft()
            jr = job_rts[jid]
            if jr.pool is None:
                adp = adapters[jr.opp_key]
                jr.pool = (
                    pool_factory_override(jid, jr.spec, jr.ext_cfg, adp)
                    if pool_factory_override is not None
                    else _create_job_ext_pool(mext, jr, opp_adapter=adp)
                )
                _reset_job_pool(jr.pool, jr)
                router.register_pool(jid, jr.pool)
                jr.t0 = time.perf_counter()
            prep = jr.pool.prepare_cohort_initial(lc, hero_buckets, jr.opp_buckets)
            eps_w_key = (jr.opp_key, jr.opp_buckets)
            if (
                jr.opp_type == "epsilon760"
                and (not models.is_cpu)
                and eps_w_key not in eps_warmed
                and isinstance(prep.get("opp_batch"), dict)
            ):
                adp = adapters[jr.opp_key]
                _warmup_epsilon_once(
                    adp,
                    prep["opp_batch"],
                    jr.opp_buckets,
                    force_max=bool(getattr(jr.pool, "epsilon_force_max_bucket", False)),
                    use_2d=isinstance(prep.get("opp_batch_2d"), dict)
                    and getattr(adp, "eps_jit_2d", None) is not None,
                    use_flat=isinstance(prep.get("opp_batch_flat"), dict),
                )
                eps_warmed.add(eps_w_key)
            if bool(prep.get("cohort_done", False)):
                jr.done_cohorts += 1
                _retire_if_ready(jid)
                continue
            n_al = int(prep.get("n_alive", jr.spec.cohort_batch))
            active_slots.append(_ActiveCohort(jid, lc, jid * VC_STRIDE + lc, prep, n_al))
            n_alive_tot += n_al

    ticks, gc_on = 0, gc.isenabled()
    if gc_on and (not models.is_cpu):
        gc.collect()
        gc.disable()
    try:
        _admit()
        while (active_slots or pending) and ticks < eff_max_ticks:
            _admit()
            if not active_slots:
                break
            opp_pend: list[tuple[Any, list[tuple[int, int, int]]]] = []
            by_okey: dict[tuple[str, str, bool], list[tuple[int, dict[str, Any]]]] = {}
            for s_i, slot in enumerate(active_slots):
                if int(slot.prep.get("n_opp", 0)) > 0:
                    by_okey.setdefault(job_rts[slot.job_id].opp_key, []).append((s_i, slot.prep))
            for okey, items_k in by_okey.items():
                adp = adapters[okey]
                if okey[0] == "epsilon760":
                    for s_i, p_s in items_k:
                        opp_pend.append(
                            (
                                adp.put_and_launch(p_s, models.is_cpu),
                                [(s_i, 0, int(p_s.get("n_opp", 0)))],
                            )
                        )
                else:
                    for m_prep, s_map in _merge_opp_preps_many(
                        items_k, okey[0], opp_buckets, max_batch=MAX_MERGED_OPP_BATCH
                    ):
                        opp_pend.append((adp.put_and_launch(m_prep, models.is_cpu), s_map))

            sum_h = sum(int(a.prep.get("n_hero", 0)) for a in active_slots)
            sum_o = sum(int(a.prep.get("n_opp", 0)) for a in active_slots)
            sum_p = sum(int(a.prep.get("n_paused", 0)) for a in active_slots)
            all_paused = (sum_h == 0) and (sum_o == 0) and (sum_p > 0)
            use_accum = engine.hard_root_accum_enabled and all(
                hasattr(job_rts[a.job_id].pool, "unpause_lanes_with_actions") for a in active_slots
            )
            force_flush = all_paused or (not use_accum) or (ticks + 1 >= eff_max_ticks)
            if sum_h > 0 or force_flush:
                h_acts, unpause_map = engine.step_or_accumulate_merged(
                    [(a.vc_id, a.prep) for a in active_slots],
                    force_flush=force_flush,
                    allow_pause=use_accum and (not force_flush),
                )
            else:
                h_acts, unpause_map = [np.zeros((0,), dtype=np.int32) for _ in active_slots], {}

            opp_acts: list[np.ndarray | None] = [None] * len(active_slots)
            for o_d, s_map in opp_pend:
                o_np = _d2h_opp_out(o_d, sum(cnt for _, _, cnt in s_map))
                if o_np is not None:
                    for s_i, off, cnt in s_map:
                        opp_acts[s_i] = np.ascontiguousarray(o_np[off : off + cnt], dtype=np.int32)

            p2_acts: list[np.ndarray | None] = [None] * len(active_slots)
            p2_by_k: dict[tuple[str, str, bool], list[tuple[int, dict[str, Any]]]] = {}
            for s_i, slot in enumerate(active_slots):
                jr = job_rts[slot.job_id]
                if jr.opp_type == "mortal0308" and opp_acts[s_i] is not None:
                    assert jr.pool is not None
                    p2_d = jr.pool.check_mortal_pass2(slot.local_c, opp_acts[s_i], p2_buckets)
                    if int(p2_d.get("n_pass2", 0)) > 0:
                        p2_by_k.setdefault(jr.opp_key, []).append((s_i, p2_d))
            for okey, p2_items in p2_by_k.items():
                adp = adapters[okey]
                for m_p2, s_map in _merge_mortal_p2_many(p2_items, p2_buckets):
                    p2_all = np.asarray(adp.launch_mortal_p2(m_p2, models.is_cpu), dtype=np.int32)
                    for s_i, off, cnt in s_map:
                        p2_acts[s_i] = np.ascontiguousarray(p2_all[off : off + cnt], dtype=np.int32)

            for u_vc, (u_lanes, u_acts) in unpause_map.items():
                if u_lanes.size > 0:
                    router.unpause_lanes_with_actions(u_vc, u_lanes, u_acts)

            next_active: list[_ActiveCohort] = []
            check_retire: list[int] = []
            for s_i, slot in enumerate(active_slots):
                jr = job_rts[slot.job_id]
                assert jr.pool is not None
                h_act = (
                    np.ascontiguousarray(h_acts[s_i], dtype=np.int32)
                    if int(slot.prep.get("n_hero", 0)) > 0
                    else None
                )
                nxt = _step_job_cohort(
                    jr.pool,
                    jr,
                    slot.local_c,
                    h_act,
                    opp_acts[s_i],
                    p2_acts[s_i],
                    hero_buckets,
                    allow_pause=use_accum,
                )
                if bool(nxt.get("cohort_done", False)):
                    jr.done_cohorts += 1
                    check_retire.append(jr.job_id)
                else:
                    slot.prep, slot.n_alive = nxt, int(nxt.get("n_alive", jr.spec.cohort_batch))
                    next_active.append(slot)
            active_slots = next_active
            for jid in dict.fromkeys(check_retire):
                _retire_if_ready(jid)
            ticks += 1

        if any(not jr.retired for jr in job_rts):
            raise RuntimeError(
                f"Unfinished jobs after {ticks}/{eff_max_ticks}: {[jr.spec.name for jr in job_rts if not jr.retired]}"
            )
    finally:
        engine.close()
        if gc_on and (not models.is_cpu):
            gc.enable()
            gc.collect()
    return [summaries[jid] for jid in range(len(job_rts))]


def build_queue_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser extending `search_v8_tpu.build_arg_parser` with queue options."""
    ap = build_arg_parser()
    ap.description = "Hydra3 v8 Multi-Eval Continuous Refill Queue (Option A2) on TPU v6e-1."
    for act in ap._actions:
        if act.dest == "opp_ckpt":
            act.required = False
            act.default = "__queue__"
    ap.add_argument("--jobs-json", required=True, help="JSON file defining queued EvalJobSpecs.")
    ap.add_argument(
        "--watermark", type=int, default=1536, help="Admit next cohort when n_alive <= watermark."
    )
    ap.add_argument("--max-ticks", type=int, default=0, help="Hard tick cap (0=auto-scale).")
    ap.add_argument("--summary-out", default="", help="Optional combined queue summary JSON path.")
    return ap


def main(argv: list[str] | None = None) -> int:
    ns = build_queue_arg_parser().parse_args(
        _normalize_negative_csv_argv(sys.argv[1:] if argv is None else argv)
    )
    d = vars(ns)
    jobs_json, watermark, max_ticks, summary_out = (
        str(d.pop("jobs_json")),
        int(d.pop("watermark")),
        int(d.pop("max_ticks")),
        str(d.pop("summary_out")),
    )
    base_cfg = V8SearchConfig(**d)
    results = run_eval_queue(
        base_cfg, load_jobs_json(jobs_json, base_cfg), watermark=watermark, max_ticks=max_ticks
    )
    if summary_out:
        from hydra3_tpu.ext.eval_ext_tpu import atomic_write_json

        atomic_write_json(summary_out, {"jobs": results})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
