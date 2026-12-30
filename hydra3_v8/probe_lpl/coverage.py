"""Scarcity proposal coverage evaluation and bank loading for L_PL probe."""

from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from hydra3_v8 import _runtime as rt
from hydra3_v8 import blind_fork_eval as bfe
from hydra3_v8.probe_lpl.core import (
    _ACTOR,
    _CORE,
    _DISC,
    _ORPH,
    _RED5,
    _apply_theta,
    _c,
    _import_mext,
    _pack_genb,
    _witness_phys,
    b1_marginals_from_theta,
    compute_b1_base_theta,
    worlds_34_to_4x37,
)


def _ess_stats(log_w: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    lw = np.asarray(log_w, np.float64)
    val = (np.asarray(valid, np.uint8) > 0) & np.isfinite(lw)
    n_ok = np.sum(val, 1) if (lw.ndim == 2 and lw.shape[1] > 0) else np.zeros((lw.shape[0],), int)
    rok = n_ok > 0
    if not bool(np.any(rok)):
        return {"n_roots": 0.0, "ess_mean": 0.0, "ess_frac_mean": 0.0}
    lv, vv, nv = lw[rok], val[rok], n_ok[rok].astype(np.float64)
    mx = np.max(np.where(vv, lv, -np.inf), 1, keepdims=True)
    mn = np.min(np.where(vv, lv, np.inf), 1, keepdims=True)
    w = np.where(vv, np.exp(np.maximum(lv - mx, -700.0)), 0.0)
    p = w / np.maximum(np.sum(w, 1, keepdims=True), 1e-300)
    ea = 1.0 / np.maximum(np.sum(p * p, 1), 1e-300)
    fa = ea / nv
    mu = np.sum(np.where(vv, lv, 0.0), 1, keepdims=True) / nv[:, None]
    stds = np.sqrt(np.sum(np.where(vv, (lv - mu) ** 2, 0.0), 1) / nv)
    e10, e50, e90 = (float(x) for x in np.percentile(ea, (10, 50, 90)))
    f10, f50 = (float(x) for x in np.percentile(fa, (10, 50)))
    return {
        "n_roots": float(ea.size),
        "valid_world_rate": float(np.mean(val)),
        "ess_mean": float(np.mean(ea)),
        "ess_p10": e10,
        "ess_p50": e50,
        "ess_p90": e90,
        "ess_min": float(np.min(ea)),
        "ess_frac_mean": float(np.mean(fa)),
        "ess_frac_p10": f10,
        "ess_frac_p50": f50,
        "log_w_std_mean": float(np.mean(stds)),
        "log_w_span_mean": float(np.mean((mx - mn)[:, 0])),
    }


def eval_scarcity_proposal_coverage(
    c_supply: np.ndarray,
    seat_cap: np.ndarray,
    seat_mode: np.ndarray,
    genb_mask: np.ndarray,
    true_hands: np.ndarray,
    theta_arms: Mapping[str, np.ndarray],
    *,
    base_theta: np.ndarray | None = None,
    k_samples: int = 192,
    k_seq: int | None = None,
    seed: int = 95003,
    burn_in: int = 8,
    n_chains: int = 16,
    num_threads: int = 16,
    delta: float = 0.05,
    bank_meta: Mapping[str, Any] | None = None,
    tables_dir: str = "mahcu/assets",
    wire_version: int = 6,
    sp: Any | None = None,
    mext: Any | None = None,
) -> dict[str, Any]:
    """Benchmark `scarcity_imh` coverage/danger/invariants + `scarcity_seq` ESS per theta arm."""
    ext, bm = (_import_mext() if mext is None else mext), ({} if bank_meta is None else bank_meta)
    sup, cap = _c(c_supply, np.uint8), _c(seat_cap, np.int32)
    sm, gb = _c(np.asarray(seat_mode, np.uint8) > 0, np.uint8), _c(genb_mask, np.uint64)
    th_t = np.asarray(true_hands, np.uint8)
    g_cnt, k_s = int(sup.shape[0]), int(k_samples)
    k_sq = k_s if k_seq is None else int(k_seq)
    sb_raw, pt_raw = bm.get("state_bytes"), bm.get("phys_true")
    use_real = sb_raw is not None and pt_raw is not None and g_cnt > 0
    sb_l = None if sb_raw is None else list(sb_raw)
    pool = sp
    if use_real and pool is None:
        pool = rt.create_belief_search_pool(
            ext,
            tables_dir,
            batch_size=max(64, g_cnt),
            num_threads=max(1, num_threads),
            wire_version=int(wire_version),
            num_slots=1,
        )
    pt = _c(pt_raw, np.uint32) if use_real else _witness_phys(ext, th_t, cap, gb, sm > 0)
    b1 = (
        b1_marginals_from_theta(base_theta, sup)
        if base_theta is not None
        else np.zeros((g_cnt, 3, 34))
    )
    ru = (
        np.zeros((g_cnt, 3), np.uint8)
        if bm.get("red_unseen") is None
        else np.asarray(bm["red_unseen"], np.uint8)
    )
    db, cs, b2d = bm.get("desc_bk"), bm.get("cand_slots"), bm.get("b2_danger_probs")
    s_base = {"num_threads": int(num_threads), "delta": float(delta)}
    results: dict[str, Any] = {}

    for arm, th_raw in theta_arms.items():
        s_args = (sup, cap, _c(th_raw, np.float64), sm, gb)
        t0 = time.perf_counter()
        out = ext.scarcity_sample_3seat_batch(
            *s_args,
            n_worlds=k_s,
            seed=int(seed),
            mode="scarcity_imh",
            burn_in=int(burn_in),
            n_chains=int(n_chains),
            **s_base,
        )
        w_ms, c_ms = (time.perf_counter() - t0) * 1000.0, float(out["elapsed_ms"])
        hands, wall = np.asarray(out["hands_u8"], np.uint8), np.asarray(out["wall_u8"], np.uint8)
        valid = np.asarray(out["valid_u8"], np.uint8)
        acc, vb = np.asarray(out["accept_rate_f64"], np.float64), valid > 0
        ok_c = np.all((hands.sum(2, dtype=np.int32) + wall.astype(np.int32)) == sup[:, None, :], -1)
        ok_c &= np.all(hands.sum(3, dtype=np.int32) == cap[:, None, :], -1)
        n_val, n_cbad = int(np.sum(vb)), int(np.sum(vb & ~ok_c))
        fg, fk, fs = np.nonzero(vb[:, :, None] & (sm[:, None, :] > 0))
        n_rchk, n_fbad = int(fg.size), 0
        if n_rchk > 0:
            fh = _c(hands[fg, fk, fs], np.uint8)
            fc, fgb = _c(cap[fg, fs], np.int32), _c(gb[fg, fs], np.uint64)
            chk = np.asarray(ext.fast_exact_non_furiten_tenpai_batch(fh, fc, fgb), np.uint8)
            n_fbad = int(np.sum(chk == 0))
        if use_real and pool is not None and sb_l is not None and k_s > 0:
            w4 = worlds_34_to_4x37(hands, wall, ru, seed=int(seed))
            pp = np.asarray(ext.compute_world_physics_batch(pool, sb_l, w4, valid, True), np.uint32)
        else:
            pp = _witness_phys(ext, hands, cap[:, None, :], gb[:, None, :], (sm > 0)[:, None, :])
        rok_u = np.any(vb, axis=1).astype(np.uint8) if k_s > 0 else np.zeros((g_cnt,), np.uint8)
        cov = (
            bfe.proposal_coverage_metrics(pp, pt, sm > 0, valid_true=rok_u)
            if (g_cnt > 0 and k_s > 0)
            else {}
        )
        dan = {}
        if db is not None and cs is not None and g_cnt > 0 and k_s > 0:
            dan = bfe.compare_shortlist_danger_sources(
                pp, vb.astype(np.float64), pt, db, cs, b2_danger_probs=b2d, valid_true=rok_u
            )
        wsum = np.maximum(np.sum(vb, 1, dtype=np.float64), 1.0)[:, None, None]
        mc = np.sum(hands.astype(np.float64) * vb[:, :, None, None], 1) / wsum
        rok = rok_u > 0
        mdt, mdb = mc[rok] - th_t[rok].astype(np.float64), mc[rok] - b1[rok]
        sq = ext.scarcity_sample_3seat_batch(
            *s_args, n_worlds=k_sq, seed=int(seed) ^ 0x53455131, mode="scarcity_seq", **s_base
        )
        sess = _ess_stats(sq["log_weight_f64"], sq["valid_u8"])
        sess["elapsed_ms"] = float(sq["elapsed_ms"])
        sess["ms_per_root"] = float(sq["elapsed_ms"]) / max(g_cnt, 1)
        ems = c_ms if c_ms > 0.0 else max(w_ms, 1e-6)
        a10, a50 = (float(x) for x in np.percentile(acc, (10, 50))) if acc.size else (0.0, 0.0)
        results[arm] = {
            "n_roots": g_cnt,
            "k_samples": k_s,
            "cpp_elapsed_ms": c_ms,
            "wall_elapsed_ms": w_ms,
            "ms_per_root": ems / max(g_cnt, 1),
            "worlds_per_sec": float(g_cnt * k_s) / (ems / 1000.0),
            "valid_world_rate": float(np.mean(vb)) if vb.size else 0.0,
            "imh_accept_rate_mean": float(np.mean(acc)) if acc.size else 0.0,
            "imh_accept_rate_p10": a10,
            "imh_accept_rate_p50": a50,
            "conservation_violations": n_cbad,
            "conservation_pass_rate": 1.0 - n_cbad / max(n_val, 1),
            "furiten_violations": n_fbad,
            "furiten_rate": n_fbad / max(n_rchk, 1) if n_rchk else 0.0,
            "mc_marg_l1_seat": float(np.mean(np.sum(np.abs(mdt), -1))) if mdt.size else 0.0,
            "mc_marg_mse": float(np.mean(mdt * mdt)) if mdt.size else 0.0,
            "mc_marg_l1_vs_b1": float(np.mean(np.abs(mdb)))
            if (base_theta is not None and mdb.size)
            else 0.0,
            "coverage": cov,
            "danger": dan,
            "seq_ess": sess,
        }
    return results


def build_synthetic_conserved_bank(
    n_roots: int = 64,
    *,
    seed: int = 20261226,
    true_alpha_bag: float = 0.65,
    true_alpha_tenpai: float = 0.40,
    num_threads: int = 4,
    mext: Any | None = None,
) -> dict[str, Any]:
    """Build a conserved, 0%-furiten synthetic Mahjong bank with B1 conditioning distortion."""
    ext = _import_mext() if mext is None else mext
    rng, g_cnt = np.random.default_rng(seed), int(n_roots)
    sup, cap = np.full((g_cnt, 34), 3, np.int32), np.full((g_cnt, 3), 13, np.int32)
    sm, gb = np.zeros((g_cnt, 3), np.uint8), np.zeros((g_cnt, 3), np.uint64)
    for g in range(g_cnt):
        sup[g, rng.choice(34, 8, replace=False)] = 4
        sup[g, rng.choice(34, 6, replace=False)] = 2
        if g % 4 in (1, 2):
            cap[g, g % 4] = 10 if g % 4 == 1 else 7
        sm[g, g % 3] = np.uint8(1)
        if g % 5 == 0:
            sm[g, (g + 1) % 3] = np.uint8(1)
        for s in np.flatnonzero(sm[g] > 0).tolist():
            gb[g, s] = np.uint64(sum(1 << int(f) for f in rng.choice(34, 5, replace=False)))
    bth = rng.normal(0.0, 1.0, (g_cnt, 3, 34)).astype(np.float32)
    tb = np.zeros((2, 34), np.float64)
    tb[1, _ORPH], tb[1, ~_ORPH] = 0.35, -0.35 * (np.sum(_ORPH) / np.sum(~_ORPH))
    t_th = _apply_theta(bth, sm, np.array([true_alpha_bag, true_alpha_tenpai]), tb)
    samp = ext.scarcity_sample_3seat_batch(
        _c(sup, np.uint8),
        cap,
        t_th,
        sm,
        gb,
        n_worlds=1,
        seed=int(seed) ^ 0x42414E4B,
        mode="scarcity_imh",
        burn_in=12,
        n_chains=1,
        num_threads=num_threads,
    )
    if not bool(np.all(np.asarray(samp["valid_u8"]) > 0)):
        raise RuntimeError("Synthetic bank generation failed to sample valid conserved worlds")
    db = np.zeros((g_cnt, 6, 8), np.int32)
    for g in range(g_cnt):
        db[g, :4, rt.DESC_COL_KIND] = rt.KIND_DISCARD
        db[g, :4, rt.DESC_COL_PRIMARY_FACE] = rng.choice(34, 4, replace=False)
    return {
        "c_supply": sup,
        "seat_cap": cap,
        "seat_mode": sm,
        "genb_mask": gb,
        "true_hands": _c(samp["hands_u8"][:, 0], np.int32),
        "base_theta": bth,
        "quad_ids": np.arange(g_cnt, dtype=np.int64) // 4,
        "desc_bk": db,
        "cand_slots": [np.arange(4, dtype=np.int32) for _ in range(g_cnt)],
    }


def _load_real_bank(
    path: str | Path, *, cand_ckpt: str, wire_version: int, max_roots: int, mext: Any
) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as zf:
        raw = {k: zf[k] for k in zf.files}
    if "w_true" not in raw:
        req = (*_CORE, "base_theta")
        if any(k not in raw for k in req):
            raise ValueError(
                f"Unrecognized bank schema; missing {[k for k in req if k not in raw]}"
            )
        g_n = int(raw["c_supply"].shape[0])
        sl = slice(0, min(g_n, max_roots)) if max_roots > 0 else slice(None)
        q = raw.get("quad_ids", np.arange(g_n, dtype=np.int64))
        return {**{k: raw[k][sl] for k in req}, "quad_ids": q[sl]}
    n_all = int(raw["w_true"].shape[0])
    keep = (
        np.flatnonzero(np.asarray(raw["w_true_valid"]) > 0)
        if "w_true_valid" in raw
        else np.arange(n_all)
    )
    if 0 < max_roots < keep.size:
        keep = keep[:max_roots]
    wt = np.asarray(raw["w_true"][keep], np.int32)
    h34, w34 = wt[:, :3, :34].copy(), wt[:, 3, :34].copy()
    for r_i, face in enumerate(_RED5):
        h34[:, :, face] += wt[:, :3, 34 + r_i]
        w34[:, face] += wt[:, 3, 34 + r_i]
    sup, cap, col37 = h34.sum(1) + w34, h34.sum(2), wt.sum(1)
    sm = (
        (np.asarray(raw["opp_riichi"][keep]) > 0).astype(np.uint8)
        if "opp_riichi" in raw
        else bfe.decode_world_physics_masks(raw["phys_true"][keep])[3].astype(np.uint8)
    )
    gb = (
        _pack_genb(rt.extract_genbutsu_np(raw["tok_pub"][keep]))
        if "tok_pub" in raw
        else np.zeros((int(keep.size), 3), np.uint64)
    )
    qids, _ = bfe._resolve_cv_group_ids(raw, keep)
    out: dict[str, Any] = {
        "c_supply": sup,
        "seat_cap": cap,
        "seat_mode": sm,
        "genb_mask": gb,
        "true_hands": h34,
        "red_unseen": col37[:, 34:37].astype(np.uint8),
        "quad_ids": np.arange(int(keep.size), dtype=np.int64) if qids is None else qids,
        "state_bytes": [r.tobytes() for r in raw["state_bytes"][keep]]
        if "state_bytes" in raw
        else None,
        "phys_true": np.asarray(raw["phys_true"][keep], np.uint32) if "phys_true" in raw else None,
        "desc_bk": np.asarray(raw["desc_bk"][keep], np.int32) if "desc_bk" in raw else None,
        "b2_danger_probs": None,
    }
    act_lg = None
    if "base_theta" in raw:
        out["base_theta"] = np.asarray(raw["base_theta"][keep], np.float32)
    elif "b1_probs" in raw:
        out["base_theta"], out["b1_exp_hands"] = compute_b1_base_theta(
            raw["b1_probs"][keep], sup, col37
        )
    else:
        if not cand_ckpt:
            raise ValueError("Bank lacks base_theta/b1_probs; provide --cand-ckpt.")
        bfe._ensure_tpu_vmem_96mib()
        mod = rt.load_tpu_search_models(
            mext=mext,
            cand_ckpt=cand_ckpt,
            portfolio_paths=(cand_ckpt,),
            wire_v=wire_version,
            k_worlds=16,
            shortlist_m=4,
            oracle_belief=True,
            infonce_ckpt="",
        )
        sub = {k: raw[k][keep] for k in _ACTOR if k in raw}
        ao = bfe._run_root_actor_batched(mod, sub, None, False, want_b2_danger=True)
        if "b1_probs" not in ao:
            raise RuntimeError("Checkpoint forward pass did not emit b1_probs.")
        out["base_theta"], out["b1_exp_hands"] = compute_b1_base_theta(ao["b1_probs"], sup, col37)
        act_lg, out["b2_danger_probs"] = ao.get("action_logits"), ao.get("b2_danger_probs")
    if out["desc_bk"] is not None and "legal_counts" in raw:
        lc, db = np.asarray(raw["legal_counts"][keep], np.int32), out["desc_bk"]
        tok_k = raw["tok_pub"][keep] if "tok_pub" in raw else None
        eff = (
            rt.apply_root_agari_and_twin_gate_np(act_lg, db, lc, tok_k)[0]
            if act_lg is not None
            else None
        )
        out["cand_slots"] = [
            np.argsort(-eff[g, : int(lc[g])], kind="stable")[:4].astype(np.int32)
            if (eff is not None and int(lc[g]) > 0)
            else np.asarray(
                [s for s in range(int(lc[g])) if int(db[g, s, rt.DESC_COL_KIND]) in _DISC][:4],
                np.int32,
            )
            for g in range(int(keep.size))
        ]
    return out
