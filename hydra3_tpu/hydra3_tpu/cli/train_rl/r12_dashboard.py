"""Report #12 5-part online diagnostic dashboard (100% opt-in, resume-safe)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import numpy as np

from hydra3_tpu import config as _cfg
from hydra3_tpu.cli.train_rl import r12_credit_probe as _cp
from hydra3_tpu.cli.train_rl.ckpt_resume import _infer_ckpt_model_cfg
from hydra3_tpu.cli.train_rl.io_utils import _atomic_write_text
from hydra3_tpu.model import ParamsDict
from hydra3_tpu.safetensors_io import load_safetensors_params

_Z_CAP: float = 1.0e6


def parse_r12_dashboard_gens(spec: str) -> frozenset[int]:
    """Parse comma-separated positive generation integers from `--r12-dashboard-gens`."""
    vals = [int(t.strip()) for t in str(spec or "").split(",") if t.strip()]
    if any(v <= 0 for v in vals):
        raise ValueError(f"r12 dashboard gens must be > 0, got {spec!r}")
    return frozenset(vals)


def should_run_r12_dashboard(gen: int, *, every: int, explicit_gens: frozenset[int]) -> bool:
    """Return True iff `gen` is a scheduled Report #12 dashboard cut."""
    g = int(gen)
    return g > 0 and ((g in explicit_gens) or (int(every) > 0 and g % int(every) == 0))


def _write_json(path: Path, obj: Any) -> dict[str, Any]:
    clean = _sanitize_json(obj)
    _atomic_write_text(path, json.dumps(clean, indent=2, allow_nan=False) + "\n")
    return clean


def _atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}.npz")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def _load_prev_cut_slot(path: Path, n_rows: int) -> tuple[np.ndarray, int | None] | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        if "logits" not in z.files or z["logits"].shape != (n_rows, 32):
            return None
        cg = (
            int(z["cut_gen"])
            if "cut_gen" in z.files
            else (int(z["gen"]) if "gen" in z.files else None)
        )
        return np.asarray(z["logits"], np.float32), cg


def _prune_dashboard_jsonl(jsonl_path: Path, start_gen: int) -> None:
    if not jsonl_path.is_file():
        return
    kept, pruned = [], False
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
            g_val = int(rec.get("gen", -1)) if isinstance(rec, dict) else -1
        except (json.JSONDecodeError, TypeError, ValueError):
            pruned = True
            continue
        if g_val >= start_gen:
            pruned = True
            continue
        kept.append(s)
    if pruned:
        _atomic_write_text(jsonl_path, ("\n".join(kept) + "\n") if kept else "")


def _filter_finite_metrics(raw: dict[str, Any]) -> dict[str, float]:
    return {str(k): float(v) for k, v in raw.items() if v is not None and math.isfinite(float(v))}


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (bool, np.bool_, int, np.integer)):
        return bool(obj) if isinstance(obj, (bool, np.bool_)) else int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(float(obj)) else None
    return obj


def _derive_types(desc_bk: np.ndarray, lcs: np.ndarray) -> np.ndarray:
    k = np.asarray(desc_bk[:, :, 1], np.int32)
    v = np.arange(32, dtype=np.int32)[None, :] < lcs[:, None]
    call = np.any(v & (k >= 4) & (k <= 6), axis=1)
    decl = np.any(v & ((k == 3) | (k == 7) | (k == 8) | (k == 11)), axis=1)
    disc = np.any(v, axis=1) & np.all((~v) | (k == 1) | (k == 2), axis=1)
    return np.where(decl, 2, np.where(call, 1, np.where(disc, 0, 3))).astype(np.int32)


def _match_events(ev: np.ndarray, el: np.ndarray, tgt: int) -> tuple[np.ndarray, np.ndarray]:
    n, cur, el_c = int(ev.shape[0]), int(ev.shape[1]), np.clip(el, 0, tgt).astype(np.int32)
    if cur == tgt:
        return np.ascontiguousarray(ev, dtype=np.uint32), el_c
    out = np.zeros((n, tgt), dtype=np.uint32)
    if cur < tgt:
        out[:, :cur] = ev
        return out, el_c
    for i in range(n):
        li = int(min(max(int(el[i]), 0), cur))
        out[i, : min(li, tgt)] = ev[i, max(0, li - tgt) : li]
    return out, el_c


def load_r12_panel(panel_path: str | Path, actor_cfg: _cfg.V72ModelConfig) -> dict[str, Any]:
    """Load and validate a Report #12 Wire-6 or Wire-7 fixed panel `.npz`."""
    p = Path(panel_path)
    if not p.is_file():
        raise FileNotFoundError(f"Report #12 panel not found: {p}")
    with np.load(p, allow_pickle=False) as z:
        fs = set(z.files)
        tkey = next((k for k in ("tok_pub_u16", "tok_pub_pad128_u16") if k in fs), "")
        if not tkey:
            raise ValueError(f"Panel {p} missing 'tok_pub_u16' / 'tok_pub_pad128_u16'")
        traw = np.asarray(z[tkey], dtype=np.uint16)
        s_len, pw = _cfg.SEQ_LEN, _cfg.PUBLIC_WIRE_WIDTH
        if traw.ndim != 3 or traw.shape[1] != s_len or traw.shape[2] < pw:
            raise ValueError(f"Invalid tok_pub shape {traw.shape} in {p}")
        tok_pub = np.ascontiguousarray(traw[:, :, :pw], dtype=np.uint16)
        n = int(tok_pub.shape[0])
        for req in ("events_u32", "event_lens", "desc_bk", "legal_counts"):
            if req not in fs:
                raise ValueError(f"Panel {p} missing required array {req!r}")
        ev_r = np.asarray(z["events_u32"], np.uint32)
        el_r = np.asarray(z["event_lens"], np.int32).reshape(-1)
        lcs = np.ascontiguousarray(z["legal_counts"], np.int32).reshape(-1)
        dbk = np.ascontiguousarray(z["desc_bk"], np.int8)
        ok_ev = ev_r.ndim == 2 and ev_r.shape[0] == n and ev_r.shape[1] in (72, 96)
        if (not ok_ev) or el_r.shape[0] != n or lcs.shape[0] != n or dbk.shape != (n, 32, 16):
            raise ValueError(f"Invalid panel array shapes in {p}")
        ev, el = _match_events(ev_r, el_r, int(actor_cfg.max_events))

        def _req(name: str, sh: tuple[int, ...]) -> np.ndarray:
            if name not in fs or np.asarray(z[name]).shape != sh:
                raise ValueError(f"Panel {p} missing or invalid {name!r} (expected {sh})")
            return np.ascontiguousarray(z[name], dtype=np.uint16)

        e_sh, c_sh = (n, s_len, _cfg.TOK_EXT_COLS_V73), (n, 32, _cfg.CAND_FEAT_COLS_V73)
        t_ext = _req("tok_ext_u16", e_sh) if actor_cfg.has_tok_ext else None
        c_ft = _req("cand_feat_u16", c_sh) if actor_cfg.has_cand_feat else None
        lane = z["lane"].astype(np.int32).reshape(-1) if "lane" in fs else np.arange(n, np.int32)
        acts = np.ascontiguousarray(z["acts"], np.int32) if "acts" in fs else None
        rtype = z["type"].astype(np.int32).reshape(-1) if "type" in fs else _derive_types(dbk, lcs)

    h = hashlib.sha256(p.read_bytes()).hexdigest()
    opp_rii = (tok_pub[:, 38, 102].astype(np.uint32) << np.uint32(16)).view(np.float32)
    omc = (tok_pub[:, 38, 100].astype(np.uint32) << np.uint32(16)).view(np.float32)
    quiet = (rtype == 0) & (lcs >= 2) & (opp_rii < 0.5) & (omc < 0.5)
    res: dict[str, Any] = {"panel_path": str(p), "panel_sha256": h, "n_rows": n}
    res |= {"tok_pub_u16": tok_pub, "events_u32": ev, "event_lens": el, "desc_bk": dbk}
    res |= {"legal_counts": lcs, "tok_ext_u16": t_ext, "cand_feat_u16": c_ft}
    res |= {"lane": lane, "acts": acts, "type": rtype, "quiet_mask": quiet}
    return res


def _masked_log_softmax(z: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    zf = np.where(v, z.astype(np.float64), -np.inf)
    zm = np.max(zf, axis=1, keepdims=True)
    sh = np.where(v, zf - np.where(np.isfinite(zm), zm, 0.0), -np.inf)
    lse = np.log(np.maximum(np.sum(np.where(v, np.exp(sh), 0.0), 1, keepdims=True), 1e-300))
    lp = np.where(v, sh - lse, -np.inf)
    return lp, np.where(v, np.exp(lp), 0.0)


def _cluster_mean_se(x: np.ndarray, lane: np.ndarray) -> tuple[float, float, int]:
    if x.size == 0:
        return 0.0, 0.0, 0
    _, inv = np.unique(lane, return_inverse=True)
    g = int(inv.max()) + 1
    w = np.bincount(inv, minlength=g).astype(np.float64)
    s = np.bincount(inv, weights=np.asarray(x, np.float64), minlength=g).astype(np.float64)
    ws = max(float(np.sum(w)), 1.0)
    m = float(np.sum(s) / ws)
    se = float(np.linalg.norm(s - w * m) * math.sqrt(g / (g - 1.0)) / ws) if g > 1 else 0.0
    return m, se, g


def _kl_rows(p: np.ndarray, lp: np.ndarray, lq: np.ndarray, v: np.ndarray) -> np.ndarray:
    m = v & (p > 0.0) & np.isfinite(lp) & np.isfinite(lq)
    return np.sum(np.where(m, p * (np.where(m, lp, 0.0) - np.where(m, lq, 0.0)), 0.0), axis=1)


def compute_part1_bc_departure(
    cur_z: np.ndarray, bc_z: np.ndarray, panel: dict[str, Any]
) -> dict[str, Any]:
    """Compute Report #12 Part (1): Productive BC Departure across slices & BC gap bins."""
    lc, rt, lane = panel["legal_counts"], panel["type"], panel["lane"]
    v, act = np.arange(32, dtype=np.int32)[None, :] < lc[:, None], lc >= 2
    lp_c, p_c = _masked_log_softmax(cur_z, v)
    lp_b, p_b = _masked_log_softmax(bc_z, v)
    zc_m = np.where(v, cur_z.astype(np.float64), -np.inf)
    zb_m = np.where(v, bc_z.astype(np.float64), -np.inf)
    fl = np.argmax(zc_m, 1) != np.argmax(zb_m, 1)
    tc, tb = np.partition(zc_m, -2, axis=1)[:, -2:], np.partition(zb_m, -2, axis=1)[:, -2:]
    cg = np.where(np.isfinite(tc[:, 1] - tc[:, 0]), tc[:, 1] - tc[:, 0], 0.0)
    bg = np.where(np.isfinite(tb[:, 1] - tb[:, 0]), tb[:, 1] - tb[:, 0], 0.0)
    tv = 0.5 * np.sum(np.where(v, np.abs(p_c - p_b), 0.0), axis=1)
    kl_f, kl_r = _kl_rows(p_b, lp_b, lp_c, v), _kl_rows(p_c, lp_c, lp_b, v)
    ec = -np.sum(np.where(v & (p_c > 0.0), p_c * np.where(v, lp_c, 0.0), 0.0), axis=1)
    eb = -np.sum(np.where(v & (p_b > 0.0), p_b * np.where(v, lp_b, 0.0), 0.0), axis=1)
    slices = [("all", act), ("discard", act & (rt == 0)), ("call", act & (rt == 1))]
    slices += [("declare", act & (rt == 2)), ("quiet", panel["quiet_mask"])]
    out: dict[str, Any] = {}
    for name, m in slices:
        ns = int(np.sum(m))
        if ns == 0:
            out[name] = {"n": 0, "n_clusters": 0}
            continue
        ls = lane[m]
        fm, fse, ncl = _cluster_mean_se(fl[m], ls)
        tm, tse, _ = _cluster_mean_se(tv[m], ls)
        kfm, kfse, _ = _cluster_mean_se(kl_f[m], ls)
        krm, krse, _ = _cluster_mean_se(kl_r[m], ls)
        bins: dict[str, Any] = {}
        for bn, cnd in (("le1", bg <= 1.0), ("1_3", (bg > 1.0) & (bg <= 3.0)), ("gt3", bg > 3.0)):
            bm = m & cnd
            nb = int(np.sum(bm))
            bfm, bfse, _ = _cluster_mean_se(fl[bm], lane[bm]) if nb > 0 else (0.0, 0.0, 0)
            bins[bn] = {"n": nb, "n_flips": int(np.sum(fl[bm])), "flip_rate": bfm, "flip_se": bfse}
        oc, nc = m & (bg > 3.0), m & (bg <= 3.0) & (cg > 3.0)
        rc = oc & (cg > 3.0)
        ct = {"bc_conf_gt3_n": int(np.sum(oc)), "cur_conf_gt3_n": int(np.sum(m & (cg > 3.0)))}
        ct |= {"old_conf_retained_n": int(np.sum(rc)), "newly_conf_n": int(np.sum(nc))}
        ct |= {"old_conf_retained_flips": int(np.sum(rc & fl))}
        ct |= {
            "old_conf_lost_n": int(np.sum(oc & (cg <= 3.0))),
            "newly_conf_flips": int(np.sum(nc & fl)),
        }
        rec: dict[str, Any] = {"n": ns, "n_clusters": ncl, "flip_rate": fm, "flip_se": fse}
        rec |= {"tv_mean": tm, "tv_se": tse, "kl_fwd_mean": kfm, "kl_fwd_se": kfse}
        rec |= {"kl_fwd_p95": float(np.percentile(kl_f[m], 95)), "kl_rev_mean": krm}
        rec |= {"kl_rev_se": krse, "kl_rev_p95": float(np.percentile(kl_r[m], 95))}
        rec |= {"entropy_mean": float(np.mean(ec[m])), "entropy_bc_mean": float(np.mean(eb[m]))}
        out[name] = {**rec, "bc_gap_bins": bins, "confidence_transitions": ct}
    return out


def _eff_rank(feats: np.ndarray) -> float:
    if feats.shape[0] < 2:
        return 1.0
    f = feats.astype(np.float64) - np.mean(feats.astype(np.float64), axis=0, keepdims=True)
    ev = np.clip(np.linalg.eigvalsh(f.T @ f), 0.0, None)
    s = float(np.sum(ev))
    if s <= 1e-30:
        return 1.0
    p = ev / s
    return float(np.exp(-float(np.sum(p * np.log(np.clip(p, 1e-30, None))))))


def _dorm_frac(u: np.ndarray) -> float:
    return float(np.mean(u < 0.01 * max(float(np.mean(u)), 1e-30)))


def compute_part3_plasticity(
    glob_toks: np.ndarray,
    ffn_abs: np.ndarray,
    cur_frob: dict[str, float],
    init_frob: dict[str, float],
    init_ranks: list[float],
) -> dict[str, Any]:
    """Aggregate Report #12 Part (3): layerwise effective rank, dormancy, and Frobenius growth."""
    nd, ir = int(glob_toks.shape[1]), init_ranks
    ranks = [_eff_rank(glob_toks[:, d, :]) for d in range(nd)]
    g_dorm = [_dorm_frac(np.mean(np.abs(glob_toks[:, d].astype(np.float64)), 0)) for d in range(nd)]
    f_dorm = [_dorm_frac(ffn_abs[i].astype(np.float64)) for i in range(int(ffn_abs.shape[0]))]
    drops = [
        (float(ir[i]) - ranks[i]) / max(float(ir[i]), 1e-12) if i < len(ir) else 0.0
        for i in range(nd)
    ]
    warn = any(drops[i] > 0.25 and drops[i + 1] > 0.25 for i in range(max(0, nd - 1)))
    gr = {k: cur_frob[k] / max(init_frob.get(k, cur_frob[k]), 1e-12) for k in cur_frob}
    out: dict[str, Any] = {"n_rows": int(glob_toks.shape[0]), "eff_ranks": ranks}
    out |= {"eff_rank_rel_drop_vs_init": drops, "global_dormant_frac": g_dorm}
    out |= {"ffn_dormant_frac": f_dorm, "frob_norms": cur_frob}
    out |= {"weight_growth_vs_init": gr, "plasticity_rank_drop_warn": bool(warn)}
    return out


def _strategic_drift_vs_ref(
    cur_z: np.ndarray, ref_z: np.ndarray, panel: dict[str, Any]
) -> dict[str, Any]:
    lc, rt, lane = panel["legal_counts"], panel["type"], panel["lane"]
    v, act = np.arange(32, dtype=np.int32)[None, :] < lc[:, None], lc >= 2
    kbk = np.asarray(panel["desc_bk"][:, :, 1], dtype=np.int32)
    rows = np.arange(lc.shape[0], dtype=np.int32)
    kc = kbk[rows, np.argmax(np.where(v, cur_z, -np.inf), axis=1)]
    kr = kbk[rows, np.argmax(np.where(v, ref_z, -np.inf), axis=1)]
    lp_c, _ = _masked_log_softmax(cur_z, v)
    lp_r, p_r = _masked_log_softmax(ref_z, v)
    kl_rn = _kl_rows(p_r, lp_r, lp_c, v)
    km = float(np.mean(kl_rn[act])) if np.any(act) else 0.0
    kp = float(np.percentile(kl_rn[act], 95)) if np.any(act) else 0.0
    out: dict[str, Any] = {"kl_ref_to_cur_mean": km, "kl_ref_to_cur_p95": kp}
    out.update({"any_one_way_warn": False, "any_shift_3se_warn": False})
    specs = (
        ("call", act & (rt == 1), (kc >= 4) & (kc <= 6), (kr >= 4) & (kr <= 6)),
        ("riichi", act & np.any(v & (kbk == 3), axis=1), kc == 3, kr == 3),
        ("tedashi", act & (rt == 0), kc == 1, kr == 1),
    )
    for name, m, ci, ri in specs:
        nm = int(np.sum(m))
        delta = se = zv = dr = c_r = r_r = 0.0
        ncl = nu = ndn = nfl = 0
        if nm > 0:
            diff = ci[m].astype(np.float64) - ri[m].astype(np.float64)
            delta, se, ncl = _cluster_mean_se(diff, lane[m])
            z_raw = abs(delta) / se if se > 1e-12 else (_Z_CAP if abs(delta) > 0.0 else 0.0)
            zv = min(float(z_raw), _Z_CAP)
            nu, ndn = int(np.sum(diff > 0.5)), int(np.sum(diff < -0.5))
            nfl = nu + ndn
            dr = float(max(nu, ndn) / nfl) if nfl > 0 else 0.0
            c_r, r_r = float(np.mean(ci[m])), float(np.mean(ri[m]))
        ow, s3 = bool(nfl >= 50 and dr > 0.90), bool(abs(delta) > 0.005 and zv > 3.0)
        out["any_one_way_warn"] = bool(out["any_one_way_warn"] or ow)
        out["any_shift_3se_warn"] = bool(out["any_shift_3se_warn"] or s3)
        b: dict[str, Any] = {"n": nm, "n_clusters": ncl, "cur_rate": c_r, "ref_rate": r_r}
        b.update({"delta": delta, "se": se, "z": zv, "n_up": nu, "n_dn": ndn, "n_flips": nfl})
        b.update({"directionality": dr, "one_way_warn": ow, "shift_3se_warn": s3})
        out[name] = b
    return out


def compute_part5_numeric_support(cur_z: np.ndarray, panel: dict[str, Any]) -> dict[str, Any]:
    """Compute Report #12 Part (5): legal-action & runner-up probability floor quantiles."""
    lc = panel["legal_counts"]
    v, act = np.arange(32, dtype=np.int32)[None, :] < lc[:, None], lc >= 2
    if not np.any(act):
        return {"n_active_rows": 0}
    _, pc = _masked_log_softmax(cur_z, v)
    av = v & act[:, None]
    pl, rmin = pc[av], np.min(np.where(v, pc, np.inf), axis=1)[act]
    rup = np.sort(np.where(v, pc, -1.0), axis=1)[act][:, -2]
    out: dict[str, Any] = {"n_active_rows": int(np.sum(act)), "n_legal_actions": int(pl.size)}
    out |= {"nonfinite_logit_count": int(np.sum(~np.isfinite(cur_z[av])))}
    out |= {
        "zero_prob_frac": float(np.mean(pl == 0.0)),
        "underflow_1e6_frac": float(np.mean(pl < 1e-6)),
    }
    out |= {"underflow_1e12_frac": float(np.mean(pl < 1e-12))}
    out |= {"row_min_underflow_1e6_frac": float(np.mean(rmin < 1e-6))}
    triples = (("row_min_p", rmin, True), ("all_legal_p", pl, False), ("runner_up_p", rup, True))
    for pref, arr, med in triples:
        out[f"{pref}_min"], out[f"{pref}_p01"] = float(np.min(arr)), float(np.quantile(arr, 0.01))
        out[f"{pref}_p05"] = float(np.quantile(arr, 0.05))
        if med:
            out[f"{pref}_median"] = float(np.quantile(arr, 0.50))
    return out


class R12DashboardRunner:
    """Resume-safe Report #12 5-part online diagnostic dashboard coordinator."""

    def __init__(
        self,
        *,
        out_dir: str | Path,
        panel_path: str | Path,
        actor_cfg: _cfg.V72ModelConfig,
        init_actor_params: ParamsDict,
        bc_logits_path: str = "",
        bc_ckpt_path: str = "",
        every: int = 0,
        explicit_gens: str = "256,512,1024,2048,4096,8192,16384,32768",
        rank_rows: int = 2048,
        credit_audit: bool = True,
        kernel_ops: dict[str, Any] | None = None,
        chunk_size: int = 512,
        start_gen: int | None = None,
    ) -> None:
        self.dash_dir = Path(out_dir) / "r12_dashboard"
        self.dash_dir.mkdir(parents=True, exist_ok=True)
        self.actor_cfg, self.kernel_ops = actor_cfg, kernel_ops
        self.chunk_size, self.every = max(1, int(chunk_size)), max(0, int(every))
        self.explicit_gens = parse_r12_dashboard_gens(explicit_gens)
        self.rank_rows, self.credit_audit = max(2, int(rank_rows)), bool(credit_audit)
        self.panel = load_r12_panel(panel_path, actor_cfg)
        self._pending_pre_actor_np: dict[str, np.ndarray] | None = None
        self._pending_credit_audit: dict[str, Any] | None = None
        self._pending_audit_s, self.prev_cut_logits, self.prev_cut_gen = 0.0, None, None
        self._init_or_load_ref(init_actor_params, bc_logits_path.strip(), bc_ckpt_path.strip())
        n_rows = int(self.panel["n_rows"])
        prev_npz, prev_bak = (
            self.dash_dir / "prev_cut_logits.npz",
            self.dash_dir / "prev_cut_logits.prev.npz",
        )
        if start_gen is not None:
            start_g = int(start_gen)
            _prune_dashboard_jsonl(self.dash_dir / "dashboard.jsonl", start_g)
            for slot_p in (prev_npz, prev_bak):
                slot = _load_prev_cut_slot(slot_p, n_rows)
                if slot is not None and slot[1] is not None and slot[1] < start_g:
                    self.prev_cut_logits, self.prev_cut_gen = slot
                    break
        elif (slot := _load_prev_cut_slot(prev_npz, n_rows)) is not None:
            self.prev_cut_logits, self.prev_cut_gen = slot

    def _init_or_load_ref(self, init_p: ParamsDict, bc_logits_p: str, bc_ckpt_p: str) -> None:
        rjson, rnpz = self.dash_dir / "r12_init_ref.json", self.dash_dir / "r12_init_ref.npz"
        cfg, pan, ops, cs = self.actor_cfg, self.panel, self.kernel_ops, self.chunk_size
        sha, n = pan["panel_sha256"], int(pan["n_rows"])
        if rjson.is_file() and rnpz.is_file():
            meta = json.loads(rjson.read_text(encoding="utf-8"))
            if meta.get("panel_sha256") == sha and int(meta.get("n_rows", -1)) == n:
                with np.load(rnpz, allow_pickle=False) as z:
                    self.bc_logits = np.asarray(z["bc_logits"], np.float32)
                    self.rank_row_indices = np.asarray(z["rank_row_indices"], np.int32)
                fn_d = meta["init_frob_norms"]
                self.init_frob_norms = {str(k): float(v) for k, v in fn_d.items()}
                self.init_eff_ranks = [float(x) for x in meta["init_eff_ranks"]]
                return

        m = min(n, self.rank_rows)
        self.rank_row_indices = np.linspace(0, n - 1, num=m, dtype=np.int32)
        ref_p: ParamsDict | None = None
        bc_cfg, bc_pan, bc_ops = cfg, pan, ops
        if bc_ckpt_p:
            bc_cfg = _infer_ckpt_model_cfg(bc_ckpt_p)
            ref_p = load_safetensors_params(bc_ckpt_p, bc_cfg, strict=True)
            pan_compat = (
                int(bc_cfg.max_events) == int(pan["events_u32"].shape[1])
                and (not bc_cfg.has_tok_ext or pan["tok_ext_u16"] is not None)
                and (not bc_cfg.has_cand_feat or pan["cand_feat_u16"] is not None)
            )
            bc_pan = pan if pan_compat else load_r12_panel(pan["panel_path"], bc_cfg)
            bc_ops = ops if bc_cfg == cfg else None
        if bc_logits_p:
            with np.load(bc_logits_p, allow_pickle=False) as z:
                arr = np.asarray(z["logits" if "logits" in z.files else z.files[0]], np.float32)
            if arr.shape != (n, 32):
                raise ValueError(f"BC logits shape {arr.shape} != {(n, 32)} in {bc_logits_p}")
            self.bc_logits, src = arr, f"logits:{bc_logits_p}"
        elif ref_p is not None:
            self.bc_logits = _cp.run_panel_logits_batched(ref_p, bc_cfg, bc_pan, bc_ops, cs)
            src = f"ckpt:{bc_ckpt_p}"
        else:
            self.bc_logits = _cp.run_panel_logits_batched(init_p, cfg, pan, ops, cs)
            src = "init_actor"
        base_p, base_cfg, base_pan = (
            (ref_p, bc_cfg, bc_pan) if ref_p is not None else (init_p, cfg, pan)
        )
        self.init_frob_norms = _cp.compute_layerwise_frob_norms(base_p)
        g0, f0 = _cp.run_panel_backbone_probes_batched(
            base_p, base_cfg, base_pan, self.rank_row_indices, cs
        )
        p3_0 = compute_part3_plasticity(g0, f0, self.init_frob_norms, self.init_frob_norms, [])
        self.init_eff_ranks = list(p3_0["eff_ranks"])
        _atomic_savez(rnpz, bc_logits=self.bc_logits, rank_row_indices=self.rank_row_indices)
        mo: dict[str, Any] = {"panel_sha256": sha, "bc_source": src, "n_rows": n, "rank_rows": m}
        mo["init_ref_source"] = f"ckpt:{bc_ckpt_p}" if ref_p is not None else "init_actor"
        mo.update({"init_frob_norms": self.init_frob_norms, "init_eff_ranks": self.init_eff_ranks})
        mo["init_ffn_dormant_frac"] = p3_0["ffn_dormant_frac"]
        _write_json(rjson, mo)

    def should_run(self, gen: int) -> bool:
        return should_run_r12_dashboard(gen, every=self.every, explicit_gens=self.explicit_gens)

    def make_pre_actor_audit_fn(self) -> Callable[[Any, Any], Any]:
        """Build pre-actor hook snapshotting actor weights and running Part (2) credit audit."""
        self._pending_pre_actor_np = self._pending_credit_audit = None
        self._pending_audit_s = 0.0

        def _pre_audit(trainer: Any, ctx: Any) -> dict[str, Any] | None:
            t0, ap = time.perf_counter(), ctx.state.actor
            ks = [k for k in ap if not str(k).startswith("_")]
            sn = {str(k): np.asarray(jax.device_get(ap[k]), np.float32) for k in ks}
            self._pending_pre_actor_np = sn
            do_aud = self.credit_audit and not bool(ctx.sched.get("critic_only", False))
            res = _cp.run_credit_quality_audit(trainer, ctx) if do_aud else None
            self._pending_credit_audit, self._pending_audit_s = res, time.perf_counter() - t0
            return res

        return _pre_audit

    def run_cut(
        self,
        *,
        gen: int,
        actor_params: ParamsDict,
        total_decisions: int = 0,
        metrics: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Run Parts (1)-(5), write atomic JSON + JSONL, and return compact `r12/*` summary floats."""
        t0 = time.perf_counter()
        cfg, pan, ops, cs = self.actor_cfg, self.panel, self.kernel_ops, self.chunk_size
        cur_z = _cp.run_panel_logits_batched(actor_params, cfg, pan, ops, cs)
        p1 = compute_part1_bc_departure(cur_z, self.bc_logits, pan)
        p2: dict[str, Any] = dict(self._pending_credit_audit) if self._pending_credit_audit else {}
        if self._pending_credit_audit is not None:
            p2["audit_s"] = float(self._pending_audit_s)
        pre, ridx = self._pending_pre_actor_np, self.rank_row_indices
        if pre is not None:
            p2["layerwise_rel_update_ratios"] = _cp.compute_layerwise_rel_update_ratios(
                pre, actor_params
            )
        self._pending_pre_actor_np = self._pending_credit_audit = None
        gt, fa = _cp.run_panel_backbone_probes_batched(actor_params, cfg, pan, ridx, cs)
        cur_f = _cp.compute_layerwise_frob_norms(actor_params)
        p3 = compute_part3_plasticity(gt, fa, cur_f, self.init_frob_norms, self.init_eff_ranks)
        gen_i = int(gen)
        prev_npz, prev_bak = (
            self.dash_dir / "prev_cut_logits.npz",
            self.dash_dir / "prev_cut_logits.prev.npz",
        )
        same_gen_retry = self.prev_cut_gen is not None and self.prev_cut_gen == gen_i
        if same_gen_retry:
            bak = _load_prev_cut_slot(prev_bak, int(pan["n_rows"]))
            p_prev, p_prev_gen = (
                bak if (bak is not None and bak[1] is not None and bak[1] < gen_i) else (None, None)
            )
        else:
            p_prev, p_prev_gen = self.prev_cut_logits, self.prev_cut_gen
        vs_p = _strategic_drift_vs_ref(cur_z, p_prev, pan) if p_prev is not None else None
        vs_bc = _strategic_drift_vs_ref(cur_z, self.bc_logits, pan)
        p4: dict[str, Any] = {"vs_bc": vs_bc, "prev_cut_gen": p_prev_gen, "vs_prev": vs_p}
        p5, dash_s = compute_part5_numeric_support(cur_z, pan), time.perf_counter() - t0
        snap_ks = ("actor_lr", "entropy", "kl_ema", "approx_kl", "critic_ev")
        snap = {k: float(metrics[k]) for k in snap_ks if metrics and k in metrics}
        rec: dict[str, Any] = {"gen": gen_i, "total_decisions": int(total_decisions)}
        rec.update({"panel_sha256": pan["panel_sha256"], "dashboard_s": float(dash_s)})
        rec.update({"part1_bc_departure": p1, "part2_credit_quality": p2, "part3_plasticity": p3})
        rec.update({"part4_strategic_drift": p4, "part5_numeric_support": p5})
        rec["gen_metrics_snapshot"] = snap
        rec_s = _write_json(self.dash_dir / f"gen{gen_i:05d}.json", rec)
        jsonl_p = self.dash_dir / "dashboard.jsonl"
        if same_gen_retry:
            _prune_dashboard_jsonl(jsonl_p, gen_i)
        with jsonl_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec_s, allow_nan=False) + "\n")
        if (
            self.prev_cut_logits is not None
            and self.prev_cut_gen is not None
            and gen_i > self.prev_cut_gen
        ):
            pg64 = np.asarray(int(self.prev_cut_gen), np.int64)
            _atomic_savez(prev_bak, logits=self.prev_cut_logits, cut_gen=pg64, gen=pg64)
        g64 = np.asarray(gen_i, np.int64)
        _atomic_savez(prev_npz, logits=cur_z, cut_gen=g64, gen=g64)
        self.prev_cut_logits, self.prev_cut_gen = cur_z, gen_i
        d, rk, fd = p1.get("discard", {}), p3["eff_ranks"], p3["ffn_dormant_frac"]
        q3 = p1.get("quiet", {}).get("bc_gap_bins", {}).get("gt3", {}).get("n_flips", 0)
        wg = p3["weight_growth_vs_init"].get("total", 1.0)
        pw = bool(p3["plasticity_rank_drop_warn"])
        out: dict[str, float] = {"r12/disc_flip_bc": float(d.get("flip_rate", 0.0))}
        out |= {"r12/call_flip_bc": float(p1.get("call", {}).get("flip_rate", 0.0))}
        out |= {"r12/decl_flip_bc": float(p1.get("declare", {}).get("flip_rate", 0.0))}
        out |= {"r12/quiet_gt3_flips": float(q3), "r12/disc_tv_bc": float(d.get("tv_mean", 0.0))}
        out |= {"r12/disc_kl_rev_bc": float(d.get("kl_rev_mean", 0.0))}
        out |= {"r12/disc_ent": float(d.get("entropy_mean", 0.0)), "r12/dashboard_s": float(dash_s)}
        out |= {"r12/eff_rank_final": float(rk[-1]) if rk else 0.0}
        out |= {"r12/eff_rank_min": float(min(rk)) if rk else 0.0}
        out |= {"r12/ffn_dormant_max": float(max(fd)) if fd else 0.0}
        out |= {"r12/weight_growth_total": float(wg), "r12/plasticity_rank_drop_warn": float(pw)}
        out |= {"r12/one_way_warn": float(bool(vs_bc["any_one_way_warn"]))}
        out |= {"r12/shift_3se_warn": float(bool(vs_bc["any_shift_3se_warn"]))}
        for k in ("call", "riichi", "tedashi"):
            out[f"r12/{k}_delta_bc"] = float(vs_bc[k]["delta"])
        for k in ("row_min_p_p01", "runner_up_p_p01", "underflow_1e6_frac"):
            out[f"r12/{k}"] = float(p5.get(k, 0.0))
        if "cos_exact_vs_98_98" in p2:
            tx = p2["traces"]["exact"]
            for k in ("cos_exact_vs_98_98", "cos_exact_vs_98_85", "cos_98_98_vs_98_85", "audit_s"):
                out[f"r12/{k}"] = float(p2.get(k, 0.0))
            for k in ("split_half_cos", "grad_norm", "grad_var_x_gen_s"):
                out[f"r12/{k}_exact"] = float(tx[k])
        if "layerwise_rel_update_ratios" in p2:
            out["r12/rel_upd_total"] = float(p2["layerwise_rel_update_ratios"].get("total", 0.0))
        return _filter_finite_metrics(out)
