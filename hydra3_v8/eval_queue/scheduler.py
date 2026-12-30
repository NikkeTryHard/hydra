"""Pool routing, cohort merging, bucket resolution, and per-job scheduling helpers."""

from __future__ import annotations

import importlib
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from hydra3_v8.eval_queue.spec import (
    EPS_SEARCH_OPP_BUCKETS,
    MAX_MERGED_OPP_BATCH,
    UNIFIED_HERO_BUCKETS,
    UNIFIED_OPP_BUCKETS,
    VC_STRIDE,
    EvalJobSpec,
)
from hydra3_v8.search_v8_tpu import V8SearchConfig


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
