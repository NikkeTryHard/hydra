"""K_test loop convergence diagnostics for Hydra v7.2/v7.3 checkpoints."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import numpy as np

from hydra3_tpu.config import (
    WIRE_VERSION_V72,
    V72ModelConfig,
    supports_vertical_vmem_backbone,
)
from hydra3_tpu.eval_tpu import EvalInferParams, pack_eval_infer_params
from hydra3_tpu.ext.eval_ext.config import ExtEvalPool
from hydra3_tpu.ext.eval_ext.json_summary import atomic_write_json
from hydra3_tpu.ext.eval_ext.model_loaders import (
    _apply_rec_loops_override,
    _make_v72_greedy_with_logits_jit,
)
from hydra3_tpu.model import ParamsDict


def _run_ktest_diagnostics(
    *,
    hero_params_raw: ParamsDict,
    hero_ckpt_cfg: V72ModelConfig,
    hero_rkops: dict[str, Any],
    hero_jit: Callable[..., Any],
    hero_inf: EvalInferParams,
    opp_adapter: Any,
    opp_type: str,
    eval_pool: ExtEvalPool,
    buckets: tuple[int, ...],
    p2_buckets: tuple[int, ...],
    device: jax.Device,
    is_cpu: bool,
    diag_out_path: str,
    eff_cand_wv: int,
    eff_opp_wv: int,
    max_turns: int = 4096,
    probe_seed: int = 81000,
) -> dict[str, Any]:
    """Run stratified `k in {1, 2, 3, 4}` loop convergence diagnostics on up to 4,096 turns."""
    sh = jax.sharding.SingleDeviceSharding(device)
    cohort_b = int(eval_pool.batch_per_cohort)
    probe_games = max(4, min(cohort_b, 256))
    reset_need_v73 = eff_cand_wv != WIRE_VERSION_V72 or eff_opp_wv != WIRE_VERSION_V72
    if reset_need_v73:
        try:
            eval_pool.reset_ext_eval(
                seed=int(probe_seed),
                total_games=int(probe_games),
                bidirectional=False,
                indep_dir_seeds=True,
                use_aivat=False,
                opp_type=opp_type,
                hero_wire_version=eff_cand_wv,
                opp_wire_version=eff_opp_wv,
            )
        except TypeError:
            eval_pool.reset_ext_eval(
                seed=int(probe_seed),
                total_games=int(probe_games),
                bidirectional=False,
                indep_dir_seeds=True,
                use_aivat=False,
                opp_type=opp_type,
            )
    else:
        eval_pool.reset_ext_eval(
            seed=int(probe_seed),
            total_games=int(probe_games),
            bidirectional=False,
            indep_dir_seeds=True,
            use_aivat=False,
            opp_type=opp_type,
        )

    tok_chunks: list[np.ndarray] = []
    ev_chunks: list[np.ndarray] = []
    el_chunks: list[np.ndarray] = []
    db_chunks: list[np.ndarray] = []
    lc_chunks: list[np.ndarray] = []
    ext_chunks: list[np.ndarray] = []
    cf_chunks: list[np.ndarray] = []
    collected = 0
    has_tok_ext = hero_ckpt_cfg.has_tok_ext
    has_cand_feat = hero_ckpt_cfg.has_cand_feat
    max_per_tick = 128

    prep = eval_pool.prepare_cohort_initial(0, buckets, buckets)
    has_async_opp = hasattr(opp_adapter, "stage_to_device") and hasattr(
        opp_adapter, "launch_staged"
    )
    probe_ticks = 0
    while (
        (not bool(prep.get("cohort_done", False))) and collected < max_turns and probe_ticks < 2048
    ):
        n_hero = int(prep.get("n_hero", 0))
        h_np: np.ndarray | None = None
        if n_hero > 0:
            tok_h = np.asarray(prep["hero_tok_pad128_u16"])
            ev_h = np.asarray(prep["hero_events_u32"])
            el_h = np.asarray(prep["hero_event_lens"], dtype=np.int32)
            db_h = np.asarray(prep["hero_desc_bk"])
            lc_h = np.asarray(prep["hero_legal_counts"], dtype=np.int32)
            act_ids = np.flatnonzero(lc_h[:n_hero] >= 2)
            if act_ids.size > 0:
                rem = max_turns - collected
                take_n = min(int(act_ids.size), max_per_tick, rem)
                if take_n < int(act_ids.size):
                    stride_idx = np.linspace(0, int(act_ids.size) - 1, take_n, dtype=np.int32)
                    pick = act_ids[stride_idx]
                else:
                    pick = act_ids[:take_n]
                tok_chunks.append(np.array(tok_h[pick], copy=True))
                ev_chunks.append(np.array(ev_h[pick], copy=True))
                el_chunks.append(np.array(el_h[pick], copy=True))
                db_chunks.append(np.array(db_h[pick], copy=True))
                lc_chunks.append(np.array(lc_h[pick], copy=True))
                if has_tok_ext and ("hero_tok_ext_u16" in prep):
                    ext_chunks.append(
                        np.array(np.asarray(prep["hero_tok_ext_u16"])[pick], copy=True)
                    )
                if has_cand_feat and ("hero_cand_feat_u16" in prep):
                    cf_chunks.append(
                        np.array(np.asarray(prep["hero_cand_feat_u16"])[pick], copy=True)
                    )
                collected += int(pick.size)
            h_host: tuple[np.ndarray, ...] = (
                np.array(tok_h, copy=True).reshape(-1) if is_cpu else tok_h.reshape(-1),
                np.array(ev_h, copy=True) if is_cpu else ev_h,
                np.array(el_h, copy=True) if is_cpu else el_h,
                np.array(db_h, copy=True) if is_cpu else db_h,
                np.array(lc_h, copy=True) if is_cpu else lc_h,
            )
            if has_tok_ext and ("hero_tok_ext_u16" in prep):
                te_h = np.asarray(prep["hero_tok_ext_u16"])
                h_host = h_host + (
                    np.array(te_h, copy=True).reshape(-1) if is_cpu else te_h.reshape(-1),
                )
                if has_cand_feat and ("hero_cand_feat_u16" in prep):
                    cf_h = np.asarray(prep["hero_cand_feat_u16"])
                    h_host = h_host + (
                        np.array(cf_h, copy=True).reshape(-1) if is_cpu else cf_h.reshape(-1),
                    )
            h_out = hero_jit(hero_inf, *jax.device_put(h_host, sh))
            h_best_d = h_out[0] if isinstance(h_out, tuple) else h_out
            h_np = np.asarray(jax.device_get(h_best_d), dtype=np.int32)

        o_np: np.ndarray | None = None
        p2_np: np.ndarray | None = None
        if int(prep.get("n_opp", 0)) > 0:
            if has_async_opp:
                o_d = opp_adapter.launch_staged(opp_adapter.stage_to_device(prep, is_cpu))
            else:
                o_d = opp_adapter.put_and_launch(prep, is_cpu)
            if isinstance(o_d, tuple) and len(o_d) == 5 and o_d[0] == "split":
                _, a0_d, n0, a1_d, n1 = o_d
                a0_r, a1_r = jax.device_get((a0_d, a1_d))
                o_np = np.concatenate(
                    (
                        np.asarray(a0_r, dtype=np.int32)[: int(n0)],
                        np.asarray(a1_r, dtype=np.int32)[: int(n1)],
                    ),
                    axis=0,
                )
            else:
                o_np = np.asarray(jax.device_get(o_d), dtype=np.int32)
            if opp_type == "mortal0308":
                p2 = eval_pool.check_mortal_pass2(0, o_np, p2_buckets)
                if int(p2.get("n_pass2", 0)) > 0:
                    p2_np = opp_adapter.launch_mortal_p2(p2, is_cpu)

        if opp_type == "mortal0308":
            prep = eval_pool.step_and_prepare_mortal(0, h_np, o_np, p2_np, buckets, buckets)
        elif opp_type == "epsilon760":
            prep = eval_pool.step_and_prepare_epsilon(0, h_np, o_np, buckets, buckets)
        elif opp_type == "v71":
            prep = eval_pool.step_and_prepare_v71(0, h_np, o_np, buckets, buckets)
        else:
            prep = eval_pool.step_and_prepare_v72(0, h_np, o_np, buckets, buckets)
        probe_ticks += 1

    if collected == 0:
        payload: dict[str, Any] = {
            "preset": hero_ckpt_cfg.preset,
            "k_train": int(hero_ckpt_cfg.rec_loops),
            "probe_seed": int(probe_seed),
            "num_turns": 0,
            "per_k": {},
            "transitions": {},
            "overthinking_flag": False,
            "dead_loop_flag": False,
        }
        atomic_write_json(diag_out_path, payload)
        return payload

    tok_all = np.concatenate(tok_chunks, axis=0)
    ev_all = np.concatenate(ev_chunks, axis=0)
    el_all = np.concatenate(el_chunks, axis=0)
    db_all = np.concatenate(db_chunks, axis=0)
    lc_all = np.concatenate(lc_chunks, axis=0)
    ext_all = np.concatenate(ext_chunks, axis=0) if ext_chunks else None
    cf_all = np.concatenate(cf_chunks, axis=0) if cf_chunks else None

    params_d = jax.device_put(hero_params_raw, sh)
    mega = hero_rkops.get("rollout_mega_6l")
    chunk_sz = min(512, collected)
    k_vals = (1, 2, 3, 4)
    logits_by_k: dict[int, np.ndarray] = {}
    for k_val in k_vals:
        cfg_k = _apply_rec_loops_override(hero_ckpt_cfg, k_val)
        use_mega_k = (
            mega is not None
            and hasattr(mega, "pack_weights")
            and supports_vertical_vmem_backbone(cfg_k)
            and cfg_k.enable_graph_bias
        )
        sw_k = (
            jax.jit(lambda p, _c=cfg_k: mega.pack_weights(p, _c))(params_d) if use_mega_k else None
        )
        inf_k = jax.jit(lambda p, sw, _c=cfg_k: pack_eval_infer_params(p, _c, sw))(params_d, sw_k)
        jit_k = _make_v72_greedy_with_logits_jit(cfg_k, hero_rkops, apply_agari_certified=False)
        lg_parts: list[np.ndarray] = []
        for s_idx in range(0, collected, chunk_sz):
            e_idx = min(collected, s_idx + chunk_sz)
            cur_n = e_idx - s_idx
            pad_n = chunk_sz - cur_n
            if pad_n > 0:
                t_c = np.pad(tok_all[s_idx:e_idx], ((0, pad_n), (0, 0), (0, 0)))
                ev_c = np.pad(ev_all[s_idx:e_idx], ((0, pad_n), (0, 0)))
                el_c = np.pad(el_all[s_idx:e_idx], ((0, pad_n),))
                db_c = np.pad(db_all[s_idx:e_idx], ((0, pad_n), (0, 0), (0, 0)), constant_values=-1)
                lc_c = np.pad(lc_all[s_idx:e_idx], ((0, pad_n),), constant_values=1)
                ext_c = (
                    np.pad(ext_all[s_idx:e_idx], ((0, pad_n), (0, 0), (0, 0)))
                    if ext_all is not None
                    else None
                )
                cf_c = (
                    np.pad(cf_all[s_idx:e_idx], ((0, pad_n), (0, 0), (0, 0)))
                    if cf_all is not None
                    else None
                )
            else:
                t_c = tok_all[s_idx:e_idx]
                ev_c = ev_all[s_idx:e_idx]
                el_c = el_all[s_idx:e_idx]
                db_c = db_all[s_idx:e_idx]
                lc_c = lc_all[s_idx:e_idx]
                ext_c = ext_all[s_idx:e_idx] if ext_all is not None else None
                cf_c = cf_all[s_idx:e_idx] if cf_all is not None else None
            c_in: tuple[np.ndarray, ...] = (t_c.reshape(-1), ev_c, el_c, db_c, lc_c)
            if ext_c is not None:
                c_in = c_in + (ext_c.reshape(-1),)
                if cf_c is not None:
                    c_in = c_in + (cf_c.reshape(-1),)
            _, lg_d = jit_k(inf_k, *jax.device_put(c_in, sh))
            lg_parts.append(np.asarray(jax.device_get(lg_d), dtype=np.float32)[:cur_n])
        logits_by_k[k_val] = np.concatenate(lg_parts, axis=0)

    valid = np.arange(32, dtype=np.int32)[None, :] < lc_all[:, None]
    per_k_stats: dict[str, dict[str, float]] = {}
    probs_by_k: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for k_val in k_vals:
        lg = logits_by_k[k_val].astype(np.float64)
        masked = np.where(valid, lg, -1.0e30)
        mx = np.max(masked, axis=-1, keepdims=True)
        shifted = np.where(valid, masked - mx, -1.0e30)
        ex = np.where(valid, np.exp(np.maximum(shifted, -80.0)), 0.0)
        se = np.maximum(np.sum(ex, axis=-1, keepdims=True), 1.0e-30)
        log_p = np.where(valid, shifted - np.log(se), -1.0e30)
        p = np.where(valid, ex / se, 0.0)
        top1 = np.argmax(masked, axis=-1).astype(np.int32)
        ent = -np.sum(np.where(valid, p * log_p, 0.0), axis=-1)
        probs_by_k[k_val] = (p, log_p, top1)
        per_k_stats[str(k_val)] = {
            "entropy_mean": float(np.mean(ent)),
            "entropy_median": float(np.median(ent)),
            "entropy_p90": float(np.percentile(ent, 90)),
        }

    transitions: dict[str, dict[str, float]] = {}
    for k_cur in (2, 3, 4):
        k_prev = k_cur - 1
        p_prev, lp_prev, t1_prev = probs_by_k[k_prev]
        _, lp_cur, t1_cur = probs_by_k[k_cur]
        d_kl = np.maximum(np.sum(np.where(valid, p_prev * (lp_prev - lp_cur), 0.0), axis=-1), 0.0)
        transitions[f"{k_prev}->{k_cur}"] = {
            "kl_mean": float(np.mean(d_kl)),
            "kl_median": float(np.median(d_kl)),
            "kl_p90": float(np.percentile(d_kl, 90)),
            "p_flip": float(np.mean(t1_prev != t1_cur)),
            "early_exit_1e3_rate": float(np.mean(d_kl < 1.0e-3)),
        }

    kl_12 = transitions["1->2"]["kl_mean"]
    kl_23 = transitions["2->3"]["kl_mean"]
    kl_34 = transitions["3->4"]["kl_mean"]
    pf_12 = transitions["1->2"]["p_flip"]
    pf_34 = transitions["3->4"]["p_flip"]
    dead_loop_flag = bool(hero_ckpt_cfg.rec_loops >= 2 and kl_12 < 1.0e-3 and pf_12 < 0.01)
    overthinking_flag = bool(
        (kl_23 > 1.5 * max(kl_12, 1.0e-4)) or (kl_34 > 1.5 * max(kl_23, 1.0e-4)) or (pf_34 > 0.25)
    )
    payload = {
        "preset": hero_ckpt_cfg.preset,
        "k_train": int(hero_ckpt_cfg.rec_loops),
        "probe_seed": int(probe_seed),
        "num_turns": int(collected),
        "per_k": per_k_stats,
        "transitions": transitions,
        "overthinking_flag": overthinking_flag,
        "dead_loop_flag": dead_loop_flag,
    }
    atomic_write_json(diag_out_path, payload)
    return payload
