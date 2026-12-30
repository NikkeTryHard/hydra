"""Stage 7 (S7) Ron recalibration: wire-v6 features, JSON runtime scorer, and cluster-disjoint CV."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from hydra3_v8.rare_calib_rtpivot import (
    StratumQlloMcgradCalibrator,
    shifted_power_bregman_loss,
    snr_weighted_kuiper_mce,
)

RON_CALIB_SCHEMA_VERSION, RON_CALIB_LOGIT_MAX = 1, 35.0
RON_CALIB_STRATUM_NAMES = ("calm", "open_no_riichi", "single_riichi", "multi_riichi_or_s4w_riichi")
_FN_HEAD = ("b2_max", "b2_sum", "b2_overlap", "round_prog")
_FN_TAIL = ("opp_riichi_frac", "opp_open_frac", "tile_unseen_frac", "is_genbutsu_or_orphan")
RON_CALIB_FEATURE_NAMES: tuple[str, ...] = (*_FN_HEAD, *_FN_TAIL)

# Verified wire-v6/v7 (`token_wire_v71.hpp`, `token_wire_v72.hpp`, `_runtime.py`) indices.
_SEAT_C = np.array([26, 32, 33, 93, 94], np.intp)
_TILE_C = np.array([5, 28, 34, 40, 96, 97, 98], np.intp)
_MATCH_C4, _MATCH_C3 = np.array([7, 9, 10, 107], np.intp), np.array([7, 9, 10], np.intp)
_IS_ORPH = np.isin(np.arange(34, dtype=np.int32), (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33))
_STRAT_LUT = np.array([0, 0, 1, 1, 2, 3, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3], np.int32)
_FRAC3 = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], np.float64)
_Q_KEYS = ("mu", "sd", "au", "bu", "cu", "delta")
_P_KEYS = ("a", "b", "c", *_Q_KEYS, "empirical_rate", "calibrated_rate", "eff_weight")
_U32_16 = np.uint32(16)


class _RonCalibDict(dict[str, Any]):
    __slots__ = ("_plan",)

    def __init__(self, data: Mapping[str, Any], plan: tuple[Any, ...]) -> None:
        super().__init__(data)
        self._plan = plan

    def _ro(self, *_: Any, **__: Any) -> Any:
        raise TypeError("Cached Ron calibrator dict is read-only; copy with dict(cal) to mutate")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = _ro


def _chk_int(v: object, nm: str) -> int:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
        raise TypeError(f"{nm} must be int")
    return int(v)


def _chk_f(v: object, nm: str) -> float:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise TypeError(f"{nm} must be finite float")
    if not math.isfinite(out := float(v)):
        raise ValueError(f"{nm} must be finite, got {v!r}")
    return out


def _has_bool(obj: object) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_
    if isinstance(obj, (list, tuple)):
        return any(_has_bool(x) for x in obj)
    return False


def _fin(a: np.ndarray, nm: str) -> None:
    if a.size == 0:
        return
    with np.errstate(over="ignore", invalid="ignore"):
        s = float(a.sum())
    if not math.isfinite(s) and not bool(np.all(np.isfinite(a))):
        raise ValueError(f"{nm} contains non-finite values")


def _as_f64(arr: object, nm: str, ndim: int, *, allow_bool: bool = False) -> np.ndarray:
    if not allow_bool and _has_bool(arr):
        raise TypeError(f"{nm} must not contain bool values")
    r = np.asarray(arr)
    if r.dtype.kind not in ("iufb" if allow_bool else "iuf"):
        raise TypeError(f"{nm} must be real numeric {ndim}D, got {r.dtype}")
    with np.errstate(over="ignore", invalid="ignore"):
        out = r.astype(np.float64, copy=False)
    if out.ndim != ndim:
        raise ValueError(f"{nm} must be {ndim}D, got {out.shape}")
    _fin(out, nm)
    return out


def _as_i1d(arr: object, nm: str) -> np.ndarray:
    if isinstance(arr, (list, tuple)) and not arr:
        return np.empty(0, np.intp)
    if _has_bool(arr):
        raise TypeError(f"{nm} must be integer 1D, not bool")
    r = np.asarray(arr)
    if r.dtype.kind not in "iu" or r.ndim != 1:
        raise TypeError(f"{nm} must be integer 1D, got dtype={r.dtype} shape={r.shape}")
    return r.astype(np.intp, copy=False)


def _sig(v: np.ndarray, lmax: float) -> np.ndarray:
    if lmax <= 500.0:
        return 1.0 / (1.0 + np.exp(-v))
    ex = np.exp(-np.abs(v))
    return np.where(v >= 0.0, 1.0 / (1.0 + ex), ex / (1.0 + ex))


def extract_ron_calib_strata_and_features_np(
    tok_h: Any, b2_arr: Any, ron_g: Any, ron_f: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Extract 4-way strata (`int32`) and 8-D public features (`float64`) for `(ron_g, ron_f)`."""
    tok, b2 = np.asarray(tok_h), np.asarray(b2_arr)
    is_u16 = tok.dtype == np.uint16
    if not is_u16 and tok.dtype.kind != "f":
        raise TypeError(f"tok_h must be uint16 BF16 or floating, got {tok.dtype}")
    if tok.ndim != 3 or int(tok.shape[1]) < 39 or int(tok.shape[2]) < 99:
        raise ValueError(f"tok_h must have shape (G, >=39, >=99), got {tok.shape}")
    g_sz, r_sz, w_sz = int(tok.shape[0]), int(tok.shape[1]), int(tok.shape[2])
    if b2.dtype.kind not in "iuf":
        raise TypeError(f"b2_arr must be real numeric, got {b2.dtype}")
    if b2.shape not in ((g_sz, 3, 34), (g_sz, 34)):
        raise ValueError(f"Expected b2_arr shape ({g_sz}, 3, 34) or ({g_sz}, 34), got {b2.shape}")
    b2_f = b2 if b2.dtype in (np.float32, np.float64) else b2.astype(np.float64, copy=False)
    _fin(b2_f, "b2_arr")
    rg, rf = _as_i1d(ron_g, "ron_g"), _as_i1d(ron_f, "ron_f")
    if rg.shape != rf.shape:
        raise ValueError(f"ron_g shape {rg.shape} != ron_f shape {rf.shape}")
    if (n_p := int(rg.shape[0])) == 0:
        return np.empty(0, np.int32), np.empty((0, 8), np.float64)
    in_b = 0 <= int(rg.min()) <= int(rg.max()) < g_sz and 0 <= int(rf.min()) <= int(rf.max()) < 34
    if g_sz == 0 or not in_b:
        raise ValueError(f"(ron_g, ron_f) out of bounds for G={g_sz}, F=34")
    mc = _MATCH_C4 if w_sz > 107 else _MATCH_C3
    tf = tok.reshape(-1) if tok.flags.c_contiguous else np.ascontiguousarray(tok).reshape(-1)
    base = rg * r_sz + rf
    base *= w_sz
    raws = (tok[:, 35:38, _SEAT_C], tok[:, 38, mc], tf[base[:, None] + _TILE_C])
    fs, fm, ft = (
        tuple((a.astype(np.uint32) << _U32_16).view(np.float32) for a in raws) if is_u16 else raws
    )
    with np.errstate(over="ignore", invalid="ignore"):
        tok_s = float(fs.sum()) + float(fm.sum()) + float(ft.sum())
    if not math.isfinite(tok_s) and not (
        bool(np.all(np.isfinite(fs)))
        and bool(np.all(np.isfinite(fm)))
        and bool(np.all(np.isfinite(ft)))
    ):
        raise ValueError("tok_h contains non-finite values")
    rii = (fs[:, :, 4] > 0.5) | (fs[:, :, 0] > 0.5)
    opp_rii = rii[:, 0].astype(np.intp) + rii[:, 1] + rii[:, 2]
    opn = (fs[:, :, 3] > 0.125) | (fs[:, :, 1] > 0.125) | (fs[:, :, 2] > 0.125)
    opp_open = opn[:, 0].astype(np.intp) + opn[:, 1] + opn[:, 2]
    s4w = (fm[:, 1] > 0.5) | (fm[:, 2] > 0.5) | ((fm[:, 3] > 0.5) if mc.size == 4 else False)
    strata = _STRAT_LUT[(opp_rii << 2) | ((opn[:, 0] | opn[:, 1] | opn[:, 2]) << 1) | s4w][rg]
    x_out = np.empty((n_p, 8), np.float64, order="F")
    if b2_f.ndim == 3:
        bp = b2_f[rg, :, rf].astype(np.float64, copy=False)
        bp.clip(0.0, 1.0, out=bp)
        p0, p1, p2 = bp[:, 0], bp[:, 1], bp[:, 2]
        np.maximum(p0, p1, out=x_out[:, 0])
        np.maximum(x_out[:, 0], p2, out=x_out[:, 0])
        s01, p01 = p0 + p1, p0 * p1
        x_out[:, 1], x_out[:, 2] = s01 + p2, p01 + (s01 - p01) * p2
    else:
        p0 = b2_f[rg, rf].astype(np.float64, copy=False).clip(0.0, 1.0)
        x_out[:, 0], x_out[:, 1], x_out[:, 2] = p0, p0, 0.0
    x_out[:, 3], x_out[:, 4] = fm[rg, 0], _FRAC3[opp_rii][rg]
    x_out[:, 5], x_out[:, 6] = _FRAC3[opp_open][rg], ft[:, 0]
    gb = ft[:, 1:] > 0.5
    x_out[:, 7] = gb[:, 0] | gb[:, 1] | gb[:, 2] | gb[:, 3] | gb[:, 4] | gb[:, 5] | _IS_ORPH[rf]
    return strata, x_out


def _compile_plan(d: Mapping[str, Any]) -> tuple[Any, ...]:
    if not isinstance(d, Mapping):
        raise TypeError("calib_dict must be a mapping")
    if _chk_int(d.get("schema_version"), "schema_version") != RON_CALIB_SCHEMA_VERSION:
        raise ValueError(f"Expected schema_version={RON_CALIB_SCHEMA_VERSION}")
    eps, lr = _chk_f(d["eps"], "eps"), _chk_f(d["lr"], "lr")
    lmax = _chk_f(d.get("logit_max", RON_CALIB_LOGIT_MAX), "logit_max")
    n_ex = _chk_int(d["n_extra"], "n_extra")
    if not (
        1.0e-15 <= eps < 0.5 and 0.0 < lr <= 2.0 and 0.0 < lmax <= RON_CALIB_LOGIT_MAX and n_ex >= 0
    ):
        raise ValueError("Invalid Ron calibrator scalar bounds")
    fn = d.get("feature_names")
    if (
        not isinstance(fn, list)
        or len(fn) != n_ex
        or any(not isinstance(s, str) or not s for s in fn)
    ):
        raise ValueError(f"feature_names must be a list of {n_ex} non-empty strings")
    raw_sp, raw_tr = d.get("stratum_params"), d.get("trees")
    if not isinstance(raw_sp, Mapping) or not isinstance(raw_tr, list):
        raise TypeError("stratum_params must be mapping and trees must be list")
    sp_map: dict[int, tuple[float, ...]] = {}
    gp: tuple[float, ...] | None = None
    for tag, blk in [(None, d["global_params"]), *raw_sp.items()]:
        if not isinstance(blk, Mapping):
            raise TypeError("QLLO block must be a mapping")
        tup = tuple(_chk_f(blk[k], k) for k in _Q_KEYS)
        if tup[1] < 1.0e-12:
            raise ValueError("QLLO sd must be >= 1e-12")
        for k in ("a", "b", "c"):
            if k in blk:
                _chk_f(blk[k], k)
        if tag is None:
            gp = tup
            continue
        if isinstance(tag, (bool, np.bool_)):
            raise TypeError("stratum key must be int or int string")
        sp_map[int(tag) if isinstance(tag, (int, np.integer)) else int(str(tag).strip())] = tup
    assert gp is not None
    max_f, trees, any_s = 1 + n_ex, [], False
    for ti, td in enumerate(raw_tr):
        if not isinstance(td, Mapping):
            raise TypeError(f"trees[{ti}] must be a mapping")
        rf, lf, rf2 = (_chk_int(td[k], k) for k in ("rf", "lf", "rf2"))
        if min(rf, lf, rf2) < -1 or max(rf, lf, rf2) > max_f:
            raise ValueError(f"trees[{ti}] feature index out of [-1, {max_f}]")
        rt, lt, rt2, th = (_chk_f(td[k], k) for k in ("rt", "lt", "rt2", "theta"))
        if not isinstance(vals := td["vals"], (list, tuple)) or len(vals) != 4:
            raise ValueError(f"trees[{ti}].vals must have length 4")
        lv0, lv1, lv2, lv3 = (lr * _chk_f(vals[j], f"vals[{j}]") for j in range(4))
        if not all(math.isfinite(lv) for lv in (lv0, lv1, lv2, lv3)):
            raise ValueError(f"trees[{ti}] scaled leaf value overflowed FP64")
        ufp = rf >= 0 and (0 in (rf, lf, rf2))
        any_s = any_s or (rf >= 0 and (1 in (rf, lf, rf2)))
        trees.append((rf, rt, lf, lt, rf2, rt2, lv0, lv1, lv2, lv3, th, ufp))
    lut6, max_s = None, -1
    if sp_map and 0 <= min(sp_map) and max(sp_map) <= 64:
        max_s = max(sp_map)
        lut6 = np.broadcast_to(np.asarray(gp, np.float64), (max_s + 2, 6)).copy()
        for sid, tp in sp_map.items():
            lut6[sid] = tp
    return (eps, lmax, n_ex, gp, max_s, lut6, sp_map, tuple(trees), any_s)


def serialize_ron_calibrator(
    calibrator: StratumQlloMcgradCalibrator,
    *,
    metadata: Mapping[str, Any] | None = None,
    feature_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Serialize a fitted `StratumQlloMcgradCalibrator` to a pure JSON `schema_version=1` dict."""
    if not getattr(calibrator, "_fitted", False) or calibrator.global_params is None:
        raise RuntimeError("Cannot serialize an unfitted StratumQlloMcgradCalibrator")
    n_ex = int(calibrator._n_extra)
    def_fn = list(RON_CALIB_FEATURE_NAMES) if n_ex == 8 else [f"x{i}" for i in range(n_ex)]
    fnames = def_fn if feature_names is None else [str(f) for f in feature_names]
    if len(fnames) != n_ex:
        raise ValueError(f"feature_names length {len(fnames)} != n_extra {n_ex}")

    def _pk(q: tuple[float, ...], sp: Any) -> dict[str, Any]:
        vs = [sp.a, sp.b, sp.c, *q[3:8], sp.delta, sp.empirical_rate, sp.calibrated_rate]
        out: dict[str, Any] = {k: _chk_f(v, k) for k, v in zip(_P_KEYS, (*vs, sp.eff_weight))}
        out["n_samples"], out["is_degenerate"] = int(sp.n_samples), bool(sp.is_degenerate)
        return out

    gq, qm = calibrator._gq, calibrator._qmap
    sp_out = {
        str(int(s)): _pk(qm.get(int(s), gq), p)
        for s, p in sorted(calibrator.stratum_params.items())
    }
    tr_out = [
        {
            **{k: int(getattr(t, k)) for k in ("rf", "lf", "rf2")},
            **{k: _chk_f(getattr(t, k), k) for k in ("rt", "lt", "rt2")},
            "vals": [_chk_f(v, "leaf_val") for v in t.vals],
            "theta": _chk_f(th, "theta"),
        }
        for t, th in zip(calibrator.trees_, calibrator.thetas_)
    ]
    payload: dict[str, Any] = {"schema_version": RON_CALIB_SCHEMA_VERSION, "n_extra": n_ex}
    payload["calibrator_type"] = "StratumQlloMcgradCalibrator"
    payload["eps"], payload["lr"] = _chk_f(calibrator.eps, "eps"), _chk_f(calibrator.lr, "lr")
    payload["logit_max"], payload["feature_names"] = RON_CALIB_LOGIT_MAX, fnames
    payload["stratum_names"] = list(RON_CALIB_STRATUM_NAMES)
    payload["global_params"], payload["stratum_params"] = _pk(gq, calibrator.global_params), sp_out
    payload["trees"], payload["metadata"] = tr_out, (dict(metadata) if metadata is not None else {})
    _compile_plan(payload)
    return payload


def save_ron_calibrator_json(
    calibrator: StratumQlloMcgradCalibrator, path: str | Path, *, metadata: Any = None
) -> Path:
    """Serialize and write a `schema_version = 1` Ron calibrator JSON artifact."""
    out = Path(path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = serialize_ron_calibrator(calibrator, metadata=metadata)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", "utf-8")
    return out


@lru_cache(maxsize=16)
def load_ron_calibrator_json_cached(path: str | Path | None = "") -> dict[str, Any] | None:
    """LRU-cached `schema_version = 1` Ron calibrator loader; empty path returns `None`."""
    if not (raw_s := "" if path is None else str(path).strip()):
        return None
    data = json.loads(Path(raw_s).expanduser().read_text("utf-8"))
    return _RonCalibDict(data, _compile_plan(data))


def predict_calibrated_ron_fast_np(
    calib_dict: Mapping[str, Any], raw_p: object, strata: object = None, X: object = None
) -> np.ndarray:
    """Pure-NumPy overflow-safe inference matching `StratumQlloMcgradCalibrator.predict_proba`."""
    plan = calib_dict._plan if isinstance(calib_dict, _RonCalibDict) else _compile_plan(calib_dict)
    eps, lmax, n_ex, gp, max_s, lut6, sp_map, trees, any_s = plan
    pa = _as_f64(raw_p, "raw_p", 1)
    n = int(pa.shape[0])
    sa = np.zeros(n, np.int64) if strata is None else _as_i1d(strata, "strata")
    if int(sa.shape[0]) != n:
        raise ValueError(f"strata shape {sa.shape} != ({n},)")
    if n_ex != 0 and X is None:
        raise ValueError(f"Expected X with {n_ex} features, got None")
    xa = (
        None
        if X is None
        else (
            _as_f64(xr, "X", 1)[:, None] if (xr := np.asarray(X)).ndim == 1 else _as_f64(xr, "X", 2)
        )
    )
    if xa is not None and xa.shape != (n, n_ex):
        raise ValueError(f"X shape {xa.shape} incompatible with ({n}, {n_ex})")
    if n == 0:
        return np.empty(0, np.float64)
    if not (0.0 <= float(pa.min()) and float(pa.max()) <= 1.0):
        raise ValueError("raw_p must lie in [0, 1]")
    pc = pa.clip(eps, 1.0 - eps)
    z = np.log(pc) - np.log1p(-pc)
    with np.errstate(over="ignore", invalid="ignore"):
        if lut6 is not None:
            in_d = 0 <= int(sa.min()) and int(sa.max()) <= max_s
            q = lut6[sa if in_d else np.where((sa >= 0) & (sa <= max_s), sa, max_s + 1)]
            u = (z - q[:, 0]) / q[:, 1]
            eta, deltas = q[:, 2] * u + q[:, 3] * (u * u) + q[:, 4], q[:, 5]
        else:
            u = (z - gp[0]) / gp[1]
            eta, deltas = gp[2] * u + gp[3] * (u * u) + gp[4], np.full(n, gp[5], np.float64)
            for sid, sp in sp_map.items():
                if bool(np.any(m := sa == sid)):
                    us = (z[m] - sp[0]) / sp[1]
                    eta[m], deltas[m] = sp[2] * us + sp[3] * (us * us) + sp[4], sp[5]
        if bool(np.any(np.isnan(eta))):
            raise ValueError("QLLO logit evaluation produced NaN")
        eta.clip(-lmax, lmax, out=eta)
        if trees:
            cols: list[np.ndarray] = [pa, sa.astype(np.float64) if any_s else pa]
            if xa is not None:
                cols.extend(xa[:, j] for j in range(n_ex))
            for rf, rt, lf, lt, rf2, rt2, lv0, lv1, lv2, lv3, th, ufp in trees:
                if rf < 0:
                    eta += lv0
                else:
                    if ufp:
                        cols[0] = _sig(eta, lmax)
                    left: Any = np.where(cols[lf] > lt, lv1, lv0) if lf >= 0 else lv0
                    right: Any = np.where(cols[rf2] > rt2, lv3, lv2) if rf2 >= 0 else lv2
                    eta += np.where(cols[rf] > rt, right, left)
                if th != 1.0:
                    eta *= th
                if bool(np.any(np.isnan(eta))):
                    raise ValueError("MCGrad tree evaluation produced NaN")
                eta.clip(-lmax, lmax, out=eta)
        out_eta = (eta + deltas).clip(-lmax, lmax)
    return np.asarray(_sig(out_eta, lmax), np.float64)


def make_disjoint_cluster_folds(
    cluster_ids: object, n_folds: int = 5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build deterministic LPT size-balanced K-fold `(train_idx, val_idx)` with zero cluster overlap."""
    if (k := _chk_int(n_folds, "n_folds")) < 2:
        raise ValueError(f"n_folds must be >= 2, got {k}")
    c_raw = np.asarray(cluster_ids)
    if c_raw.dtype == np.bool_ or c_raw.ndim != 1 or int(c_raw.shape[0]) == 0:
        raise ValueError(f"cluster_ids must be non-empty non-bool 1D, got {c_raw.shape}")
    if c_raw.dtype.kind == "f" and not bool(np.all(np.isfinite(c_raw))):
        raise ValueError("cluster_ids contains non-finite values")
    uniq_c, inv, counts = np.unique(c_raw, return_inverse=True, return_counts=True)
    if (n_cl := int(uniq_c.size)) < k:
        raise ValueError(f"Need at least n_folds={k} distinct clusters, got {n_cl}")
    loads, c2f = [0] * k, np.empty(n_cl, np.intp)
    for u in sorted(range(n_cl), key=lambda i: (-int(counts[i]), i)):
        bf = min(range(k), key=lambda f: (loads[f], f))
        c2f[u], loads[bf] = bf, loads[bf] + int(counts[u])
    fids = c2f[inv]
    return [
        (np.flatnonzero(fids != f).astype(np.int64), np.flatnonzero(fids == f).astype(np.int64))
        for f in range(k)
    ]


def _eval_group(
    y: np.ndarray, rp: np.ndarray, op: np.ndarray, w: np.ndarray, *, full: bool = False
) -> dict[str, Any]:
    if (n := int(y.size)) == 0 or (w_max := float(np.max(w))) <= 0.0:
        return {"n_samples": n, "obs_rate": 0.0, "raw_pred_rate": 0.0, "oof_pred_rate": 0.0}
    wu = w / w_max
    wn = wu / float(np.sum(wu))
    obs, rm, om = float(np.dot(wn, y)), float(np.dot(wn, rp)), float(np.dot(wn, op))
    rep: dict[str, Any] = {"n_samples": n, "obs_rate": obs}
    rep["raw_pred_rate"], rep["oof_pred_rate"] = rm, om
    rep["eff_weight"] = float(np.sum(wu) * (np.sum(wu) / np.sum(wu * wu)))
    rep["raw_ron_pred_over_obs"] = (rm / obs) if obs > 0.0 else None
    rep["oof_ron_pred_over_obs"] = (om / obs) if obs > 0.0 else None
    rep["raw_kuiper_mce"] = float(snr_weighted_kuiper_mce(y, rp, weights=w))
    rep["oof_kuiper_mce"] = float(snr_weighted_kuiper_mce(y, op, weights=w))
    if full:
        for pfx, pr in (("raw", rp), ("oof", op)):
            pc = pr.clip(1.0e-15, 1.0 - 1.0e-15)
            rep[f"{pfx}_brier"] = float(np.dot(wn, (pr - y) ** 2))
            rep[f"{pfx}_logloss"] = float(-np.dot(wn, y * np.log(pc) + (1.0 - y) * np.log1p(-pc)))
            rep[f"{pfx}_spb_15"] = float(shifted_power_bregman_loss(y, pr, alpha=1.5, weights=w))
            rep[f"{pfx}_spb_20"] = float(shifted_power_bregman_loss(y, pr, alpha=2.0, weights=w))
    return rep


def fit_and_eval_ron_calibrator_cv(
    raw_p: Any,
    y: Any,
    strata: Any,
    X: Any,
    cluster_ids: Any,
    weights: Any = None,
    *,
    n_folds: int = 5,
    **calib_kwargs: Any,
) -> dict[str, Any]:
    """Run leak-free cluster-disjoint K-fold CV, evaluate §5.2 gates, and fit final calibrator."""
    pa, ya = _as_f64(raw_p, "raw_p", 1), _as_f64(y, "y", 1, allow_bool=True)
    if (n := int(pa.shape[0])) == 0 or ya.shape != (n,):
        raise ValueError("raw_p and y must be non-empty matching 1D arrays")
    sa = np.zeros(n, np.int64) if strata is None else _as_i1d(strata, "strata").astype(np.int64)
    xa = None if X is None else _as_f64(X, "X", 2)
    wa = np.ones(n, np.float64) if weights is None else _as_f64(weights, "weights", 1)
    c_arr = np.asarray(cluster_ids)
    if sa.shape != (n,) or c_arr.shape != (n,) or (xa is not None and int(xa.shape[0]) != n):
        raise ValueError("Input array length mismatch")
    if wa.shape != (n,) or bool(np.any(wa < 0.0)) or float(np.max(wa)) <= 0.0:
        raise ValueError("weights must be non-negative length-n with positive sum")
    folds, oof_p = make_disjoint_cluster_folds(c_arr, n_folds=n_folds), np.full(n, np.nan)
    for tr_i, va_i in folds:
        x_tr, x_va = (None, None) if xa is None else (xa[tr_i], xa[va_i])
        cf = StratumQlloMcgradCalibrator(**calib_kwargs).fit(
            pa[tr_i], ya[tr_i], strata=sa[tr_i], X=x_tr, weights=wa[tr_i]
        )
        oof_p[va_i] = cf.predict_proba(pa[va_i], strata=sa[va_i], X=x_va)
    _fin(oof_p, "oof_p")
    rep = _eval_group(ya, pa, oof_p, wa, full=True)
    rg_m, og_m = float(rep["raw_kuiper_mce"]), float(rep["oof_kuiper_mce"])
    if math.isinf(rg_m):
        mce_drop = 1.0 if math.isfinite(og_m) else 0.0
    else:
        mce_drop = ((rg_m - og_m) / rg_m) if rg_m > 0.0 else 0.0
    r_ws = float(snr_weighted_kuiper_mce(ya, pa, weights=wa, strata=sa))
    o_ws = float(snr_weighted_kuiper_mce(ya, oof_p, weights=wa, strata=sa))
    o_rat = rep["oof_ron_pred_over_obs"]
    gates: dict[str, bool] = {"ron_ratio_ok": bool(o_rat is not None and 0.95 <= o_rat <= 1.05)}
    gates["kuiper_mce_drop_ok"] = bool(mce_drop >= 0.40)
    gates["worst_stratum_kuiper_improved"] = bool(o_ws < r_ws)
    gates["spb_15_improved"] = bool(rep["oof_spb_15"] < rep["raw_spb_15"])
    gates["spb_20_improved"] = bool(rep["oof_spb_20"] < rep["raw_spb_20"])
    gates["brier_non_regression"] = bool(rep["oof_brier"] <= rep["raw_brier"])
    gates["logloss_non_regression"] = bool(rep["oof_logloss"] <= rep["raw_logloss"])
    gate_pass = all(v for k, v in gates.items() if k != "worst_stratum_kuiper_improved")

    def _eg(m: np.ndarray) -> dict[str, Any]:
        return _eval_group(ya[m], pa[m], oof_p[m], wa[m])

    rep["n_clusters"], rep["n_folds"] = int(np.unique(c_arr).size), len(folds)
    rep["raw_kuiper_mce_global"], rep["oof_kuiper_mce_global"] = rg_m, og_m
    rep["kuiper_mce_global_drop"], rep["gates"] = mce_drop, gates
    rep["raw_kuiper_mce_worst_stratum"], rep["oof_kuiper_mce_worst_stratum"] = r_ws, o_ws
    rep["groups"] = {"calm": _eg(sa == 0), "threat": _eg(sa >= 1)}
    rep["per_stratum"] = {str(int(s)): _eg(sa == s) for s in np.unique(sa)}
    final_cal = StratumQlloMcgradCalibrator(**calib_kwargs).fit(pa, ya, strata=sa, X=xa, weights=wa)
    cdict = serialize_ron_calibrator(final_cal, metadata={"cv_report": rep, "gate_pass": gate_pass})
    out: dict[str, Any] = {"calibrator": final_cal, "calib_dict": cdict, "cv_report": rep}
    out["gate_pass"], out["oof_p"] = gate_pass, oof_p
    return out
