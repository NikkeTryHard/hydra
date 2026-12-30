"""Bank loading, model/pool setup, and the `collect` subcommand."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from hydra3_v8 import _runtime as rt
from hydra3_v8 import search_v8_tpu as sv8
from hydra3_v8.blind_fork.common import (
    _HERO_BUCKETS,
    _OPP_TYPE_TO_ID,
    STRATUM_INSIDE_GATE,
    STRATUM_OUTSIDE_CALM,
    STRATUM_OUTSIDE_THREAT,
    _ensure_tpu_vmem_96mib,
    make_quad_cluster_id,
    plan_stratified_reservoir_batch,
    validate_blind_fork_seed,
)


def _tpu_ext() -> Any:
    _ensure_tpu_vmem_96mib()
    rt.ensure_tpu_import_path()
    import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

    return mext


def _load_bank(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as zf:
        return {k: zf[k] for k in zf.files}


def _pad_chunk(arr: np.ndarray, off: int, end: int, b_sz: int, fill: int = 0) -> np.ndarray:
    if end - off == b_sz:
        return np.ascontiguousarray(arr[off:end])
    buf = np.full((b_sz, *arr.shape[1:]), fill, dtype=arr.dtype)
    buf[: end - off] = arr[off:end]
    return buf


def _make_engine(
    cfg: sv8.V8SearchConfig, mext: Any, sp: Any, mod: Any, u4: np.ndarray, b2_bias: float = 0.0
) -> sv8.V8SearchEngine:
    jits = tuple(mod.jits_by_cfg[pc] for pc in mod.portfolio_cfgs)
    return sv8.V8SearchEngine(
        cfg,
        mext,
        None,
        sp,
        rt.make_root_actor_wrapper(mod),
        mod.portfolio_infs,
        jits,
        mod.pub_splits,
        mod.rollout_buckets,
        mod.wave_cap,
        u4,
        mod.sharding,
        b2_bias,
        mod.infonce_jit,
        mod.infonce_params,
        mod.infonce_use_physics,
        mod.is_cpu,
        hero_buckets=_HERO_BUCKETS,
        telemetry=sv8.V8SearchTelemetry(),
        sb_actor_fn=rt.make_sb_actor_wrapper(mod),
        infonce_meta=getattr(mod, "infonce_meta", None),
    )


def _run_root_actor_batched(
    mod: Any,
    bank: Mapping[str, np.ndarray],
    idx: np.ndarray | None,
    want_encoded: bool,
    *,
    want_b2_danger: bool = False,
) -> dict[str, np.ndarray]:
    """Static-bucketed root Actor forward pass (including calibrated `b2_danger_probs`)."""
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.model import forward_model
    from jax import lax

    b2_is_nwm = rt.is_nwm_b2_meta(mod.hero_meta)
    b2_danger_bias = rt.resolve_b2_danger_logit_bias(
        hero_meta=mod.hero_meta, infonce_meta=mod.infonce_meta
    )
    has_bh = any(k.startswith("belief.") for k in mod.hero_fwd_p)

    @jax.jit
    def _jit_fn(
        hp: Any,
        tok: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        db: jax.Array,
        lc: jax.Array,
        te: jax.Array | None = None,
        cf: jax.Array | None = None,
    ) -> dict[str, jax.Array]:
        tok_bf16 = lax.bitcast_convert_type(tok, jnp.bfloat16)
        te_bf = None if te is None else lax.bitcast_convert_type(te, jnp.bfloat16)
        cf_bf = None if cf is None else lax.bitcast_convert_type(cf, jnp.bfloat16)
        out = forward_model(
            hp,
            mod.hero_cfg,
            tok_bf16,
            tokens_ext_bf16=te_bf,
            events_u32=ev,
            event_lens=el,
            desc_bk=db,
            cand_feat_bf16=cf_bf,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=not has_bh,
            kernel_ops=mod.hero_ops,
        )
        assert out.action_logits is not None
        res: dict[str, jax.Array] = {"action_logits": out.action_logits.astype(jnp.float32)}
        if out.b1_logits is not None:
            res["b1_probs"] = rt.b1_sinkhorn_probs_from_logits(out.b1_logits, tok_bf16)
        if out.b2_wait_logits is not None:
            res["b2_wait_probs"] = rt.decode_b2_wait_probs_jax(out.b2_wait_logits, is_nwm=b2_is_nwm)
        if want_b2_danger and out.b2_danger_logits is not None:
            b2_d_lg = out.b2_danger_logits.astype(jnp.float32) + jnp.float32(b2_danger_bias)
            res["b2_danger_probs"] = jax.nn.sigmoid(b2_d_lg)
        if want_encoded:
            res["encoded"] = rt.unpack_encoded_b39(out.encoded, int(tok.shape[0]))
        return res

    need_ext = bool(getattr(mod.hero_cfg, "has_tok_ext", False))
    need_cf = bool(getattr(mod.hero_cfg, "has_cand_feat", False))
    if need_ext and ("tok_ext" not in bank):
        raise ValueError(
            f"Hero model (wire_version={getattr(mod.hero_cfg, 'wire_version', '?')}) "
            "requires 'tok_ext', which is missing from the root bank."
        )
    if need_cf and ("cand_feat" not in bank):
        raise ValueError(
            f"Hero model (wire_version={getattr(mod.hero_cfg, 'wire_version', '?')}) "
            "requires 'cand_feat', which is missing from the root bank."
        )
    s = slice(None) if idx is None else idx
    tok, ev, el = bank["tok_pub"][s], bank["events_u32"][s], bank["event_lens"][s]
    db, lc = bank["desc_bk"][s], bank["legal_counts"][s]
    t_ext = bank["tok_ext"][s] if (need_ext and "tok_ext" in bank) else None
    c_feat = bank["cand_feat"][s] if (need_cf and "cand_feat" in bank) else None
    n_tot, max_b = int(tok.shape[0]), _HERO_BUCKETS[-1]
    parts: dict[str, list[np.ndarray]] = {}
    for off in range(0, n_tot, max_b):
        end = min(n_tot, off + max_b)
        m_n, b_sz = end - off, rt.pick_bucket(end - off, _HERO_BUCKETS)
        lc_p = np.maximum(_pad_chunk(lc, off, end, b_sz, 1), np.int32(1))
        raw: tuple[np.ndarray, ...] = (
            _pad_chunk(tok, off, end, b_sz),
            _pad_chunk(ev, off, end, b_sz),
            _pad_chunk(el, off, end, b_sz),
            _pad_chunk(db, off, end, b_sz, -1),
            lc_p,
        )
        if t_ext is not None and c_feat is not None:
            raw = (*raw, _pad_chunk(t_ext, off, end, b_sz), _pad_chunk(c_feat, off, end, b_sz))
        elif t_ext is not None:
            raw = (*raw, _pad_chunk(t_ext, off, end, b_sz))
        if c_feat is not None and t_ext is None:
            dev_base = jax.device_put(raw, mod.sharding)
            dev_cf = jax.device_put(_pad_chunk(c_feat, off, end, b_sz), mod.sharding)
            fwd = _jit_fn(mod.hero_fwd_p, *dev_base, None, dev_cf)
        else:
            fwd = _jit_fn(mod.hero_fwd_p, *jax.device_put(raw, mod.sharding))
        host = fwd if mod.sharding is None else jax.device_get(fwd)
        for k, v in host.items():
            dt = None if k == "encoded" else np.float32
            parts.setdefault(k, []).append(np.asarray(v, dtype=dt)[:m_n])
    return {k: np.concatenate(vs, axis=0) for k, vs in parts.items()}


def _validate_bank_wire_compat(bank: Mapping[str, Any], mod: Any, *, label: str = "hero") -> None:
    """Fail fast when a cached root bank's wire format is incompatible with `mod.hero_cfg`."""
    hero_cfg = getattr(mod, "hero_cfg", None)
    if hero_cfg is None:
        return
    need_ext = bool(getattr(hero_cfg, "has_tok_ext", False))
    need_cf = bool(getattr(hero_cfg, "has_cand_feat", False))
    hero_wv = int(getattr(hero_cfg, "wire_version", 6))
    exp_ev = int(getattr(hero_cfg, "default_max_events", 96 if hero_wv == 7 else 72))

    meta: dict[str, Any] = {}
    if "meta_json" in bank:
        raw_meta = bank["meta_json"]
        try:
            parsed = json.loads(str(raw_meta.item() if hasattr(raw_meta, "item") else raw_meta))
            if isinstance(parsed, dict):
                meta = parsed
        except (ValueError, TypeError):
            meta = {}
    bank_wv_raw = meta.get("wire_version")
    if bank_wv_raw is not None:
        bank_wv = int(bank_wv_raw)
        if need_ext and bank_wv != hero_wv:
            raise ValueError(
                f"Bank meta wire_version={bank_wv} is incompatible with {label} "
                f"wire_version={hero_wv} (re-collect bank with --wire-version {hero_wv})."
            )
    if need_ext and ("tok_ext" not in bank):
        raise ValueError(f"Bank is missing 'tok_ext' required by {label} wire_version={hero_wv}.")
    if need_cf and ("cand_feat" not in bank):
        raise ValueError(f"Bank is missing 'cand_feat' required by {label} wire_version={hero_wv}.")
    if "events_u32" in bank:
        ev_arr = bank["events_u32"]
        if getattr(ev_arr, "ndim", 0) == 2:
            ev_w = int(ev_arr.shape[1])
            if (need_ext and ev_w != exp_ev) or (ev_w < exp_ev):
                raise ValueError(
                    f"Bank events_u32 width ({ev_w}) is incompatible with {label} "
                    f"default_max_events ({exp_ev}) for wire_version={hero_wv}."
                )


def _load_models_and_pool(
    mext: Any,
    ckpt: str,
    pf: tuple[str, ...],
    wv: int,
    k_w: int,
    m_s: int,
    ob: bool,
    ic: str,
    tables_dir: str,
    num_threads: int,
    batch_size: int = 256,
    num_slots: int = 1,
) -> tuple[Any, Any]:
    mod = rt.load_tpu_search_models(
        mext=mext,
        cand_ckpt=ckpt,
        portfolio_paths=pf,
        wire_v=wv,
        k_worlds=k_w,
        shortlist_m=m_s,
        oracle_belief=ob,
        infonce_ckpt=ic,
    )
    bs = max(batch_size, mod.wave_cap) if num_slots > 1 else batch_size
    sp = rt.create_belief_search_pool(
        mext,
        tables_dir,
        batch_size=bs,
        num_threads=num_threads,
        wire_version=wv,
        num_slots=num_slots,
    )
    return mod, sp


def run_collect(args: argparse.Namespace) -> dict[str, Any]:
    """Collect a stratified held-out offline root bank via `ExtEvalPool` + greedy Actor."""
    seed, mext = validate_blind_fork_seed(args.seed), _tpu_ext()
    import jax
    from hydra3_tpu.ext.eval_ext_tpu import create_ext_eval_pool, evaluate_ext_tpu

    wv = int(args.wire_version)
    opp_t = "v71" if str(args.opp_type).lower() == "hydra711" else str(args.opp_type).lower()
    models, sp = _load_models_and_pool(
        mext,
        args.cand_ckpt,
        (args.cand_ckpt,),
        wv,
        16,
        4,
        True,
        "",
        args.tables_dir,
        int(args.num_threads),
    )
    opp_v72 = rt.load_ckpt_cfg(args.opp_ckpt, None) if opp_t == "v72" else None
    dummy_cfg = sv8.V8SearchConfig(
        args.cand_ckpt,
        args.opp_ckpt,
        args.tables_dir,
        opp_type="hydra711" if opp_t == "v71" else opp_t,
        wire_version=wv,
        games=int(args.games),
        cohort_batch=int(args.cohort_batch),
        seed=seed,
        num_threads=int(args.num_threads),
    )
    ext_cfg = rt.build_ext_eval_config(dummy_cfg, models.hero_cfg.preset, opp_v72, models.is_cpu)
    eval_pool, root_fn = (
        create_ext_eval_pool(ext_cfg, is_cpu=models.is_cpu),
        rt.make_root_actor_wrapper(models),
    )

    n_roots_req = max(0, int(args.num_roots))
    n_in = max(0, min(n_roots_req, round(n_roots_req * float(args.inside_frac))))
    n_out = n_roots_req - n_in
    n_ot = round(0.75 * n_out)
    quotas = (n_in, n_ot, n_out - n_ot)
    strata: list[list[dict[str, Any]]] = [[], [], []]
    seen_cnt, rng = [0, 0, 0], np.random.default_rng(seed ^ 0x5A17)
    m_thr = float(args.margin_thr)
    opp_id = _OPP_TYPE_TO_ID[opp_t]
    indep_dirs = bool(getattr(ext_cfg, "indep_dir_seeds", True))

    def _selector(cohort_idx: int, prep: dict[str, Any]) -> np.ndarray:
        n_h = int(prep.get("n_hero", 0))
        if n_h <= 0:
            return np.zeros((0,), dtype=np.int32)
        tok, ev = np.asarray(prep["hero_tok_pad128_u16"]), np.asarray(prep["hero_events_u32"])
        el, db = np.asarray(prep["hero_event_lens"], np.int32), np.asarray(prep["hero_desc_bk"])
        lc_f = np.array(prep["hero_legal_counts"], np.int32, copy=True)
        lc_f[n_h:] = 1
        t_ext = np.asarray(prep["hero_tok_ext_u16"]) if "hero_tok_ext_u16" in prep else None
        c_feat = np.asarray(prep["hero_cand_feat_u16"]) if "hero_cand_feat_u16" in prep else None
        fwd = root_fn(tok, ev, el, db, lc_f, t_ext, c_feat)
        lg = np.asarray(jax.device_get(fwd["action_logits"]), np.float32)[:n_h]
        eff_lg, chosen, has_ct, eff_cnt = rt.apply_root_agari_and_twin_gate_np(
            lg, db[:n_h], lc_f[:n_h], tok[:n_h], agari_certified=True
        )
        top2 = np.partition(eff_lg, 30, axis=-1)[:, 30:32]
        margins = (top2[:, 1] - top2[:, 0]).astype(np.float32)
        is_thr, opp_rii, _, _, _ = rt.detect_threat_turns_np(tok[:n_h], db[:n_h], lc_f[:n_h])
        item_strata: list[tuple[int, int]] = []
        for s_i in np.flatnonzero((eff_cnt >= 2) & (~has_ct)).tolist():
            sid = (
                STRATUM_INSIDE_GATE
                if float(margins[s_i]) < m_thr
                else (STRATUM_OUTSIDE_THREAT if bool(is_thr[s_i]) else STRATUM_OUTSIDE_CALM)
            )
            item_strata.append((s_i, sid))
        pick = plan_stratified_reservoir_batch(
            item_strata, quotas, [len(s) for s in strata], seen_cnt, rng
        )
        if pick:
            h_arr = np.asarray([p[0] for p in pick], np.int32)
            sb_raw, aids = eval_pool.get_hero_state_bytes_and_actions(cohort_idx, h_arr)
            snaps, dbg = (
                eval_pool.get_hero_riichi_snaps(cohort_idx, h_arr),
                eval_pool.debug_cohort_summary(cohort_idx),
            )
            hl, ld = (
                np.asarray(dbg["hero_nn_lanes"], np.int64),
                np.asarray(dbg["lane_dir"], np.int64),
            )
            lq, ls = np.asarray(dbg["lane_quad"], np.int64), np.asarray(dbg["lane_seat"], np.int64)
            for idx, (s_i, sid, slot) in enumerate(pick):
                ln = int(hl[s_i])
                cid = make_quad_cluster_id(
                    opp_id, int(lq[ln]), int(ld[ln]), indep_dir_seeds=indep_dirs
                )
                rec: dict[str, Any] = {
                    "sb": bytes(sb_raw[idx]),
                    "cand_actions": np.asarray(aids[idx], np.int32).copy(),
                    "snaps_bytes": np.asarray(snaps["snaps_bytes"][idx], np.uint8).copy(),
                    "snap_mask": np.uint8(snaps["snap_mask"][idx]),
                    "tok_pub": tok[s_i].copy(),
                    "events_u32": ev[s_i].copy(),
                    "event_lens": np.int32(el[s_i]),
                    "desc_bk": db[s_i].copy(),
                    "legal_counts": np.int32(lc_f[s_i]),
                    "margin": np.float32(margins[s_i]),
                    "match_cluster_id": np.int64(cid),
                    "opp_id": np.int32(opp_id),
                    "quad_id": np.int64(cid & 0xFFFFFFFF),
                    "lane_seat": np.uint8(int(ls[ln]) & 3),
                    "stratum_id": np.uint8(sid),
                    "is_threat": np.uint8(bool(is_thr[s_i])),
                    "opp_riichi": opp_rii[s_i].astype(np.uint8).copy(),
                }
                if t_ext is not None:
                    rec["tok_ext"] = t_ext[s_i].copy()
                if c_feat is not None:
                    rec["cand_feat"] = c_feat[s_i].copy()
                if slot < len(strata[sid]):
                    strata[sid][slot] = rec
                else:
                    assert slot == len(strata[sid])
                    strata[sid].append(rec)
        return chosen

    t0 = time.monotonic()
    evaluate_ext_tpu(
        ext_cfg,
        pool=eval_pool,
        device=models.dev,
        hero_params_override=models.hero_raw,
        hero_cfg_override=models.hero_cfg,
        hero_action_selector=_selector,
    )
    kept_cnt = [len(s) for s in strata]
    recs = strata[0] + strata[1] + strata[2]
    if not recs:
        raise RuntimeError("Collected 0 roots; increase --games or check --num-roots.")
    sb_list = [r["sb"] for r in recs]
    tw = mext.extract_true_worlds_batch(sb_list)
    w_true = np.ascontiguousarray(np.asarray(tw["worlds_4x37"], np.uint8)[:, 0])
    w_tv = np.ascontiguousarray(np.asarray(tw["world_valid"], np.uint8)[:, 0])
    raw_pt = mext.compute_world_physics_batch(sp, sb_list, w_true[:, None], w_tv[:, None], True)
    phys_t = np.ascontiguousarray(np.asarray(raw_pt, np.uint32)[:, 0])
    meta: dict[str, Any] = {
        "seed": seed,
        "opp_type": opp_t,
        "opp_id": opp_id,
        "cand_ckpt": str(args.cand_ckpt),
        "wire_version": wv,
        "margin_thr": m_thr,
        "inside_frac": float(args.inside_frac),
        "n_roots": len(recs),
        "quotas": list(quotas),
        "stratum_seen_cnt": [int(x) for x in seen_cnt],
        "stratum_kept_cnt": [int(x) for x in kept_cnt],
        "cluster_granularity": "opp_quad",
        "indep_dir_seeds": indep_dirs,
    }
    payload: dict[str, Any] = {k: np.asarray([r[k] for r in recs]) for k in recs[0] if k != "sb"}
    payload["bank_root_id"] = np.arange(len(recs), dtype=np.int32)
    payload["state_bytes"] = np.frombuffer(b"".join(sb_list), np.uint8).reshape(len(recs), -1)
    payload["w_true"], payload["w_true_valid"], payload["phys_true"] = w_true, w_tv, phys_t
    payload["stratum_seen_cnt"] = np.asarray(seen_cnt, dtype=np.int64)
    payload["stratum_kept_cnt"] = np.asarray(kept_cnt, dtype=np.int64)
    payload["meta_json"] = np.asarray(json.dumps(meta))
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_p, **payload)
    print(f"[blind-fork collect] saved {len(recs)} roots -> {out_p} ({time.monotonic() - t0:.1f}s)")
    return meta
