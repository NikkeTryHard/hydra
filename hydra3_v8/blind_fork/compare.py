"""HT stratum comparison, H_real grading, and the `compare` subcommand."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from hydra3_v8 import _runtime as rt
from hydra3_v8 import search_v8_tpu as sv8
from hydra3_v8.blind_fork.collect import (
    _load_bank,
    _make_engine,
    _run_root_actor_batched,
    _tpu_ext,
    _validate_bank_wire_compat,
)
from hydra3_v8.blind_fork.common import (
    _PDL_METRIC_NOTE,
    STRATUM_INSIDE_GATE,
    STRATUM_OUTSIDE_CALM,
    STRATUM_OUTSIDE_THREAT,
    _RootIdCopyIdxPoolProxy,
    compute_ht_stratum_weights,
    decode_world_physics_masks,
    grade_paired_disagreements_symmetric,
    match_clustered_delta_stats,
    resolve_bank_root_ids,
    resolve_eval_rollout_portfolio,
    validate_blind_fork_seed,
)
from hydra3_v8.blind_fork.eval_config import _eval_config_on_bank
from hydra3_v8.blind_fork.sampling import _validate_cfg_override_keys
from hydra3_v8.blind_fork.seb import _load_config_override


def compute_compare_stratum_splits(
    deltas: np.ndarray,
    cluster_ids: np.ndarray,
    margins: np.ndarray,
    opp_riichi: np.ndarray,
    is_threat: np.ndarray,
    w_true_valid: np.ndarray,
    disagree_mask: np.ndarray,
    margin_thr: float,
    *,
    weights: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Compute match-clustered delta stats per stratum restricted to `w_true_valid > 0` rows."""
    valid_true = np.asarray(w_true_valid) > 0
    m_arr = np.asarray(margins, dtype=np.float64)
    rii_any = np.any(np.asarray(opp_riichi, dtype=bool), axis=1)
    thr = np.asarray(is_threat, dtype=bool)
    m_thr = float(margin_thr)
    masks = (
        ("all", valid_true),
        ("inside_gate", valid_true & (m_arr < m_thr)),
        ("outside_gate", valid_true & (m_arr >= m_thr)),
        ("opp_riichi", valid_true & rii_any),
        ("threat", valid_true & thr),
    )
    return {
        k: match_clustered_delta_stats(
            deltas, cluster_ids, m, disagree_mask=disagree_mask, weights=weights
        )
        for k, m in masks
    }


def extract_bank_ht_weights(
    bank: Mapping[str, np.ndarray],
    meta: Mapping[str, Any],
    margin_thr: float,
) -> tuple[np.ndarray | None, list[float] | None]:
    """Extract per-root Horvitz-Thompson weights `w_g = seen[s_g] / max(kept[s_g], 1)` from bank."""
    seen_raw = (
        bank["stratum_seen_cnt"] if "stratum_seen_cnt" in bank else meta.get("stratum_seen_cnt")
    )
    kept_raw = (
        bank["stratum_kept_cnt"] if "stratum_kept_cnt" in bank else meta.get("stratum_kept_cnt")
    )
    if seen_raw is None or kept_raw is None:
        return None, None
    seen = np.asarray(seen_raw, dtype=np.float64).reshape(-1)
    kept = np.asarray(kept_raw, dtype=np.float64).reshape(-1)
    if "stratum_id" in bank:
        sid = np.asarray(bank["stratum_id"], dtype=np.int64).reshape(-1)
    else:
        m_arr = np.asarray(bank["margin"], dtype=np.float64).reshape(-1)
        thr = np.asarray(bank["is_threat"], dtype=bool).reshape(-1)
        sid = np.where(
            m_arr < float(margin_thr),
            STRATUM_INSIDE_GATE,
            np.where(thr, STRATUM_OUTSIDE_THREAT, STRATUM_OUTSIDE_CALM),
        ).astype(np.int64)
    w_per_root = compute_ht_stratum_weights(sid, seen, kept)
    per_stratum = (seen / np.maximum(kept, 1.0)).tolist()
    return w_per_root, [float(x) for x in per_stratum]


def _run_hreal_eval_pairs(
    base_cfg: sv8.V8SearchConfig,
    mext: Any,
    sp: Any,
    mod_eval: Any,
    u4: np.ndarray,
    bank: Mapping[str, np.ndarray],
    sb_all: list[bytes],
    k_eval: int,
    eval_seed: int,
    dis_idx: np.ndarray,
    rca_canon: list[np.ndarray],
    *,
    return_cache: dict[tuple[int, int], np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Run paired-CRN `H_real` rollouts on `w_true` with immutable `bank_root_id` tape seeding."""
    dis_arr = np.asarray(dis_idx, dtype=np.int32).reshape(-1)
    d_cnt = int(dis_arr.size)
    if d_cnt == 0:
        return []
    all_root_ids = resolve_bank_root_ids(bank)
    q_out = [np.full((int(rca.size), k_eval), np.nan, np.float64) for rca in rca_canon]

    miss_rows: list[int] = []
    miss_root_ids: list[int] = []
    miss_rcp: list[np.ndarray] = []
    miss_rca: list[np.ndarray] = []
    miss_backmap: list[tuple[int, list[list[int]]]] = []
    for j, gi in enumerate(dis_arr.tolist()):
        rid = int(all_root_ids[gi])
        act_to_pos: dict[int, list[int]] = {}
        act_order: list[int] = []
        for pos, a_val in enumerate(np.asarray(rca_canon[j], dtype=np.int32).tolist()):
            key = (rid, int(a_val))
            if return_cache is not None and key in return_cache:
                q_out[j][pos, :] = return_cache[key]
            else:
                if int(a_val) not in act_to_pos:
                    act_to_pos[int(a_val)] = []
                    act_order.append(int(a_val))
                act_to_pos[int(a_val)].append(pos)
        if act_order:
            miss_rows.append(gi)
            miss_root_ids.append(rid)
            miss_rcp.append(np.arange(len(act_order), dtype=np.int32))
            miss_rca.append(np.asarray(act_order, dtype=np.int32))
            miss_backmap.append((j, [act_to_pos[a] for a in act_order]))

    if not miss_rows:
        return q_out

    miss_rows_arr = np.asarray(miss_rows, dtype=np.int32)
    miss_rids_arr = np.asarray(miss_root_ids, dtype=np.int32)
    m_cnt = len(miss_rows)
    sp_eff = _RootIdCopyIdxPoolProxy(sp, miss_rids_arr) if sp is not None else None
    eval_eng = _make_engine(
        replace(base_cfg, k_worlds=k_eval, shortlist_m=2), mext, sp_eff, mod_eval, u4
    )
    try:
        w_d = np.ascontiguousarray(
            np.broadcast_to(bank["w_true"][miss_rows_arr, None], (m_cnt, k_eval, 4, 37)).copy()
        )
        wtv_src = (
            bank["w_true_valid"]
            if "w_true_valid" in bank
            else np.ones(int(bank["w_true"].shape[0]), dtype=np.uint8)
        )
        wv_d = np.ascontiguousarray(
            np.broadcast_to(wtv_src[miss_rows_arr, None], (m_cnt, k_eval)).copy()
        )
        q_miss = [np.full((int(ca.size), k_eval), np.nan, np.float64) for ca in miss_rca]
        eval_eng._run_stage_rollouts(
            [sb_all[gi] for gi in miss_rows],
            w_d,
            wv_d,
            miss_rcp,
            miss_rca,
            0,
            k_eval,
            eval_seed,
            q_miss,
        )
        for m_i, (j, pos_groups) in enumerate(miss_backmap):
            rid = miss_root_ids[m_i]
            for loc_p, orig_positions in enumerate(pos_groups):
                vec = np.asarray(q_miss[m_i][loc_p], dtype=np.float64).copy()
                for orig_p in orig_positions:
                    q_out[j][orig_p, :] = vec
                if return_cache is not None:
                    return_cache[(rid, int(miss_rca[m_i][loc_p]))] = vec
        return q_out
    finally:
        eval_eng.close()


def run_compare(args: argparse.Namespace) -> dict[str, Any]:
    """Blind A/B comparison on a cached root bank with paired-CRN `H_real` rollouts."""
    eval_seed, k_eval = validate_blind_fork_seed(args.eval_seed), int(args.k_eval)
    if k_eval < 1:
        raise ValueError(f"--k-eval must be >= 1, got {k_eval}")
    mext, t0, bank = _tpu_ext(), time.monotonic(), _load_bank(args.bank)
    from hydra3_tpu.config import payoff_vector
    from hydra3_tpu.ext.eval_ext_tpu import atomic_write_json

    meta = json.loads(str(bank["meta_json"])) if "meta_json" in bank else {}
    sb_all = [row.tobytes() for row in bank["state_bytes"]]
    wv, vgrp_path = int(args.wire_version), rt.resolve_vgrp_ckpt_path(args.vgrp_ckpt)
    cfg_a, cfg_b = _load_config_override(args.config_a), _load_config_override(args.config_b)
    _validate_cfg_override_keys(cfg_a)
    _validate_cfg_override_keys(cfg_b)
    base_cfg = sv8.V8SearchConfig(
        args.cand_ckpt,
        "__offline__",
        args.tables_dir,
        args.rollout_ckpts,
        str(vgrp_path),
        wire_version=wv,
        seed=eval_seed,
        max_rollout_ply=int(args.max_rollout_ply),
        proposal_mode=str(getattr(args, "proposal_mode", "")),
        resampler=str(getattr(args, "resampler", "")),
        lpl_calib_json=str(getattr(args, "lpl_calib_json", "")),
        joint_dfa_mode=str(getattr(args, "joint_dfa_mode", "scarcity_imh")),
        bernoulli_ep_tau=float(getattr(args, "bernoulli_ep_tau", 0.0)),
        bernoulli_ep_eta=float(getattr(args, "bernoulli_ep_eta", 0.70)),
        bernoulli_ep_include_tenpai=bool(getattr(args, "bernoulli_ep_include_tenpai", False)),
        num_threads=int(args.num_threads),
    )

    def _mkey(cd: Mapping[str, Any]) -> tuple[str, tuple[str, ...], str, bool]:
        ck = str(cd.get("cand_ckpt", base_cfg.cand_ckpt))
        rp = str(cd.get("rollout_ckpts", base_cfg.rollout_ckpts))
        pf = tuple(x.strip() for x in rp.split(",") if x.strip()) or (ck,)
        if int(cd.get("k_worlds", base_cfg.k_worlds)) <= 0:
            return ck, pf, "", True
        return ck, pf, str(cd.get("infonce_ckpt", "")).strip(), bool(cd.get("oracle_belief", False))

    def _pf_norm(ck: str, pf: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
        return str(Path(ck).resolve()), tuple(str(Path(p).resolve()) for p in pf)

    key_a, key_b = _mkey(cfg_a), _mkey(cfg_b)
    eval_pf = resolve_eval_rollout_portfolio(
        args.cand_ckpt, getattr(args, "eval_rollout_ckpts", "")
    )
    k_max = max(int(cfg_a.get("k_worlds", 64)), int(cfg_b.get("k_worlds", 64)), k_eval, 16)
    m_max = max(int(cfg_a.get("shortlist_m", 4)), int(cfg_b.get("shortlist_m", 4)), 2)
    m_cache: dict[tuple[str, tuple[str, ...], str, bool], Any] = {}
    for mk in (key_a, key_b):
        if mk not in m_cache:
            m_cache[mk] = rt.load_tpu_search_models(
                mext=mext,
                cand_ckpt=mk[0],
                portfolio_paths=mk[1],
                wire_v=wv,
                k_worlds=k_max,
                shortlist_m=m_max,
                oracle_belief=mk[3],
                infonce_ckpt=mk[2],
            )
    mod_a, mod_b = m_cache[key_a], m_cache[key_b]
    _validate_bank_wire_compat(bank, mod_a, label="arm A")
    _validate_bank_wire_compat(bank, mod_b, label="arm B")
    eval_norm = _pf_norm(str(args.cand_ckpt), eval_pf)
    mod_eval = next((md for mk, md in m_cache.items() if _pf_norm(mk[0], mk[1]) == eval_norm), None)
    if mod_eval is None:
        mod_eval = rt.load_tpu_search_models(
            mext=mext,
            cand_ckpt=str(args.cand_ckpt),
            portfolio_paths=eval_pf,
            wire_v=wv,
            k_worlds=k_max,
            shortlist_m=m_max,
            oracle_belief=True,
            infonce_ckpt="",
        )
    sp = rt.create_belief_search_pool(
        mext,
        args.tables_dir,
        batch_size=max(mod_a.wave_cap, mod_b.wave_cap, mod_eval.wave_cap),
        num_threads=int(args.num_threads),
        wire_version=wv,
        num_slots=6,
    )
    sp.load_vgrp(str(vgrp_path))
    u_mode_cmp: Any = getattr(base_cfg, "utility_mode", "arena") or "arena"
    u4 = np.asarray(payoff_vector(u_mode_cmp), dtype=np.float32)

    same_hero = Path(key_a[0]).resolve() == Path(key_b[0]).resolve()
    same_b2_d_bias = same_hero and (
        rt.resolve_b2_danger_logit_bias(hero_meta=mod_a.hero_meta, infonce_meta=mod_a.infonce_meta)
        == rt.resolve_b2_danger_logit_bias(
            hero_meta=mod_b.hero_meta, infonce_meta=mod_b.infonce_meta
        )
    )
    if same_hero and same_b2_d_bias:
        want_enc = (mod_a.infonce_jit is not None) or (mod_b.infonce_jit is not None)
        a_mod = mod_a if any(k.startswith("belief.") for k in mod_a.hero_fwd_p) else mod_b
        out_a = out_b = _run_root_actor_batched(a_mod, bank, None, want_enc, want_b2_danger=True)
    else:
        out_a = _run_root_actor_batched(
            mod_a, bank, None, mod_a.infonce_jit is not None, want_b2_danger=True
        )
        out_b = _run_root_actor_batched(
            mod_b, bank, None, mod_b.infonce_jit is not None, want_b2_danger=True
        )

    act_a, diag_a = _eval_config_on_bank(
        "A", cfg_a, base_cfg, bank, sb_all, out_a, mod_a, mext, sp, u4
    )
    act_b, diag_b = _eval_config_on_bank(
        "B", cfg_b, base_cfg, bank, sb_all, out_b, mod_b, mext, sp, u4
    )
    for dg, cd in ((diag_a, cfg_a), (diag_b, cfg_b)):
        res_cfg = replace(
            base_cfg,
            **{k: cd[k] for k in sv8.V8SearchConfig.__dataclass_fields__ if k in cd},
        )
        eff_k = max(0, int(res_cfg.k_worlds))
        is_zp = eff_k <= 0
        dg.setdefault("is_zero_ply", is_zp)
        dg.setdefault("k_worlds", eff_k)
        dg.setdefault("effective_k_worlds", eff_k)
        dg.setdefault("effective_tau", None if is_zp else float(res_cfg.tau))
        dg.setdefault("hard_roots", 0 if is_zp else int(dg.get("n_hard", 0)))

    deltas, dis_mask = grade_paired_disagreements_symmetric(
        act_a,
        act_b,
        bank["w_true_valid"],
        lambda di, rca: _run_hreal_eval_pairs(
            base_cfg, mext, sp, mod_eval, u4, bank, sb_all, k_eval, eval_seed, di, rca
        ),
    )

    m_thr = float(meta.get("margin_thr", args.margin_thr))
    cids, margins = bank["match_cluster_id"], bank["margin"]
    opp_rii = (
        bank["opp_riichi"].astype(bool)
        if "opp_riichi" in bank
        else decode_world_physics_masks(bank["phys_true"])[3]
    )
    splits = compute_compare_stratum_splits(
        deltas, cids, margins, opp_rii, bank["is_threat"], bank["w_true_valid"], dis_mask, m_thr
    )
    ht_weights, ht_stratum_w = extract_bank_ht_weights(bank, meta, m_thr)
    ht_splits = (
        compute_compare_stratum_splits(
            deltas,
            cids,
            margins,
            opp_rii,
            bank["is_threat"],
            bank["w_true_valid"],
            dis_mask,
            m_thr,
            weights=ht_weights,
        )
        if ht_weights is not None
        else None
    )
    summary = {
        "bank": str(args.bank),
        "metric": "paired_decision_utility_delta",
        "metric_note": _PDL_METRIC_NOTE,
        "eval_rollout_portfolio": list(eval_pf),
        "k_eval": k_eval,
        "elapsed_s": time.monotonic() - t0,
        "effective_k_worlds": {
            "A": diag_a["effective_k_worlds"],
            "B": diag_b["effective_k_worlds"],
        },
        "effective_tau": {
            "A": diag_a["effective_tau"],
            "B": diag_b["effective_tau"],
        },
        "is_zero_ply": {
            "A": diag_a["is_zero_ply"],
            "B": diag_b["is_zero_ply"],
        },
        "splits": splits,
        "bank_mixture": splits,
        "ht_deployment": ht_splits,
        "ht_stratum_weights": ht_stratum_w,
        "config_a": diag_a,
        "config_b": diag_b,
    }
    print(
        f"[compare] metric=paired_decision_utility_delta (120x single-step utility; != full-match "
        f"PL120 per PDL) eval_portfolio={list(eval_pf)} "
        f"A(k={diag_a['effective_k_worlds']},tau={diag_a['effective_tau']},zero_ply={diag_a['is_zero_ply']},hard={diag_a['hard_roots']}) vs "
        f"B(k={diag_b['effective_k_worlds']},tau={diag_b['effective_tau']},zero_ply={diag_b['is_zero_ply']},hard={diag_b['hard_roots']})",
        flush=True,
    )
    for name, st in splits.items():
        print(
            f"[compare bank_mixture]  {name:12s} paired_decision_utility_delta="
            f"{st['paired_decision_utility_delta']:+.3f} +/- {st['paired_decision_utility_se']:.3f} "
            f"(z={st['z_score']:+.2f}, dis={int(st['n_disagree'])}/{int(st['n_total'])}, "
            f"C={int(st['n_clusters'])})",
            flush=True,
        )
    if ht_splits is not None:
        for name, st in ht_splits.items():
            print(
                f"[compare ht_deployment] {name:12s} paired_decision_utility_delta="
                f"{st['paired_decision_utility_delta']:+.3f} +/- "
                f"{st['paired_decision_utility_se']:.3f} (z={st['z_score']:+.2f}, "
                f"dis={int(st['n_disagree'])}/{int(st['n_total'])}, "
                f"dis_rate={100.0 * st['disagree_rate']:.1f}%, C={int(st['n_clusters'])})",
                flush=True,
            )
    for dg in (diag_a, diag_b):
        dn, cv = dg.get("danger", {}), dg.get("coverage", {})
        if "worlds_any" in dn:
            wa, da = dn["worlds_any"], dn.get("direct_any", {})
            wo, do = dn["worlds_per_opp"], dn.get("direct_per_opp", {})
            print(
                f"  [danger {dg['label']}] any(w_b={wa['brier']:.5f},d_b={da.get('brier', float('nan')):.5f},"
                f"w_ll={wa['log_loss']:.4f},d_ll={da.get('log_loss', float('nan')):.4f}) "
                f"opp(w_b={wo['brier']:.5f},d_b={do.get('brier', float('nan')):.5f})",
                flush=True,
            )
        if "prop_wait_hist_1" in cv:
            print(
                f"  [|W| {dg['label']}] prop=({cv['prop_wait_hist_1']:.2f},{cv['prop_wait_hist_2']:.2f},"
                f"{cv['prop_wait_hist_3']:.2f},{cv['prop_wait_hist_4p']:.2f}) "
                f"true=({cv['true_wait_hist_1']:.2f},{cv['true_wait_hist_2']:.2f},"
                f"{cv['true_wait_hist_3']:.2f},{cv['true_wait_hist_4p']:.2f}) "
                f"hv_ron={cv.get('high_value_legal_ron_cov', 0.0):.3f}(n={int(cv.get('high_value_n_legal_ron', 0.0))})",
                flush=True,
            )
    if args.json_out:
        atomic_write_json(args.json_out, summary)
    return summary
