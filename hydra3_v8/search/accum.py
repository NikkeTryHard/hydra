"""Hard-root accumulator flushing for buffered E1/S4W roots."""

from __future__ import annotations

from typing import Any

import numpy as np

from hydra3_v8._runtime import align_residual_cv_to_candidates_np, sample_hard_worlds
from hydra3_v8.joint_dfa_proposal import resolve_resampler
from hydra3_v8.search.common import V8SearchConfig
from hydra3_v8.search.halving import _cfg_belief_key, _cfg_rollout_key


class _AccumMixin:
    def _flush_accum_items(
        self,
        items: list[dict[str, Any]],
        *,
        results: list[np.ndarray] | None = None,
    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Run world-sample + physics + InfoNCE + Rank-Cube + shared rollout waves on buffered roots."""
        if not items:
            return {}
        self._accum_flushes += 1
        eff_ic_score_fn = (
            self.infonce_score_fn
            if self.infonce_score_fn is not None
            else getattr(self.infonce_indexed_fn, "score_jit", None)
        )
        eff_ic_idx_fn = None if eff_ic_score_fn is not None else self.infonce_indexed_fn

        # Stage 1: partition sampling by `(job_scope, job_seed, belief_key, rollout_key)` so every
        # job's sampler telemetry, `rank_cube` `seed_cube = job_seed ^ 0x43554245`, and Stage-2
        # `s2_ctx` slices remain 100% isolated with zero cross-job RNG or counter contamination.
        sample_groups: dict[tuple[Any, ...], list[int]] = {}
        is_multi_job = self.telemetry_by_job is not None and len(self.telemetry_by_job) > 1
        for idx, it in enumerate(items):
            cfg_i: V8SearchConfig = it.get("job_cfg", self.cfg)
            jid_i = int(it.get("job_id", 0))
            seed_i = int(it.get("job_seed", int(cfg_i.seed)))
            bkey_i = _cfg_belief_key(cfg_i)
            prop_m_i = bkey_i[0]
            if is_multi_job and prop_m_i != "defensive_mis":
                raise ValueError(
                    "Multi-job eval queue requires proposal_mode='defensive_mis' for "
                    f"flush-invariant per-root RNG, got {prop_m_i!r}"
                )
            rkey_i = _cfg_rollout_key(cfg_i, seed_i)
            scope_j = (
                jid_i if (self.telemetry_by_job is not None or prop_m_i != "defensive_mis") else 0
            )
            sample_groups.setdefault((scope_j, seed_i, bkey_i, rkey_i), []).append(idx)

        sampled_parts: list[dict[str, Any]] = []
        for g_idxs in sample_groups.values():
            sub_items = [items[i] for i in g_idxs]
            cfg_p: V8SearchConfig = sub_items[0].get("job_cfg", self.cfg)
            jid_p = int(sub_items[0].get("job_id", 0))
            seed_p = int(sub_items[0].get("job_seed", int(cfg_p.seed)))
            tel_p = self._telemetry_for_job(jid_p)
            sb_p = [it["sb"] for it in sub_items]
            h_cands_p = [it["h_cand"] for it in sub_items]
            tok_p = np.ascontiguousarray(np.stack([it["tok_hard"] for it in sub_items], axis=0))
            desc_p = np.ascontiguousarray(np.stack([it["desc_hard"] for it in sub_items], axis=0))
            b1_p = (
                np.ascontiguousarray(np.stack([it["b1_h"] for it in sub_items], axis=0))
                if all(it["b1_h"] is not None for it in sub_items)
                else None
            )
            b2_p = (
                np.ascontiguousarray(np.stack([it["b2_h"] for it in sub_items], axis=0))
                if all(it["b2_h"] is not None for it in sub_items)
                else None
            )
            b2d_p = (
                np.ascontiguousarray(np.stack([it["b2_danger_h"] for it in sub_items], axis=0))
                if all(it["b2_danger_h"] is not None for it in sub_items)
                else None
            )
            cm_p = (
                np.ascontiguousarray(np.stack([it["cand_mask"] for it in sub_items], axis=0))
                if all(it["cand_mask"] is not None for it in sub_items)
                else None
            )
            sl_faces_p: np.ndarray | None = None
            if all(it["sl_faces"] is not None for it in sub_items):
                max_m_sl = max(int(it["sl_faces"].shape[0]) for it in sub_items)
                sl_rows: list[np.ndarray] = []
                for it in sub_items:
                    sf = np.asarray(it["sl_faces"], dtype=np.int32).reshape(-1)
                    if sf.size < max_m_sl:
                        pad_sf = np.full((max_m_sl,), -1, dtype=np.int32)
                        pad_sf[: sf.size] = sf
                        sf = pad_sf
                    sl_rows.append(sf)
                sl_faces_p = np.ascontiguousarray(np.stack(sl_rows, axis=0), dtype=np.int32)
            sl_hnd_p = np.ascontiguousarray(
                [bool(it["sl_has_non_discard"]) for it in sub_items], dtype=bool
            )
            snaps_p = (
                np.ascontiguousarray(np.stack([it["snap_bytes"] for it in sub_items], axis=0))
                if all(it["snap_bytes"] is not None for it in sub_items)
                else None
            )
            snap_mask_p = (
                np.ascontiguousarray([it["snap_mask"] for it in sub_items])
                if all(it["snap_mask"] is not None for it in sub_items)
                else None
            )
            enc_p = (
                np.ascontiguousarray(np.stack([it["enc_row"] for it in sub_items], axis=0))
                if all(it["enc_row"] is not None for it in sub_items)
                else None
            )
            rseeds_p = np.ascontiguousarray(
                [int(it["root_seed_u64"]) for it in sub_items], dtype=np.uint64
            )
            ruids_p = np.ascontiguousarray(
                [
                    int(it["root_uid"]) if it["root_uid"] is not None else int(it["root_seed_u64"])
                    for it in sub_items
                ],
                dtype=np.uint64,
            )

            resamp_p = resolve_resampler(
                getattr(cfg_p, "resampler", ""), bool(getattr(cfg_p, "cube_compress", False))
            )
            want_s2_p = (resamp_p == "rank_cube") and (not cfg_p.oracle_belief)
            want_cv_p = bool(getattr(cfg_p, "use_residual_cv", False)) and (not cfg_p.oracle_belief)
            defer_s1_p = (
                want_s2_p
                and bool(cfg_p.seq_halving)
                and (not bool(cfg_p.adaptive_k))
                and int(cfg_p.k_worlds) >= 32
                and (int(cfg_p.k_worlds) % 2) == 0
            )
            s2_ctx_p: dict[str, Any] | None = {} if want_s2_p else None
            cv_ctx_p: dict[str, Any] | None = {} if want_cv_p else None

            shw_kw: dict[str, Any] = {
                "cfg": cfg_p,
                "mext": self.mext,
                "sp": self.sp,
                "telemetry": tel_p,
                "b2_logit_bias": self.b2_logit_bias,
                "infonce_score_fn": eff_ic_score_fn,
                "infonce_params": self.infonce_params,
                "infonce_use_physics": self.infonce_use_physics,
                "sharding": self.sharding,
                "sb_list": sb_p,
                "tok_h": tok_p,
                "b1_h": b1_p,
                "b2_h": b2_p,
                "enc_h": enc_p,
                "seed_u64": seed_p,
                "cand_tile_mask": cm_p,
                "snaps_bytes": snaps_p,
                "snap_mask": snap_mask_p,
                "root_actor_fn": self.root_actor_fn,
                "hero_buckets": self.hero_buckets,
                "sb_actor_fn": self.sb_actor_fn,
                "phys_exec": self._phys_exec,
                "shortlist_tile_faces": sl_faces_p,
                "enc_indices": None,
                "infonce_indexed_fn": eff_ic_idx_fn,
                "rank_cube_stage2_ctx": s2_ctx_p if want_s2_p else None,
                "payoff": self.u4_payoff,
                "infonce_meta": self.infonce_meta,
                "residual_cv_ctx": cv_ctx_p if want_cv_p else None,
                "rank_cube_stage0_only": defer_s1_p,
                "b2_danger_h": b2d_p,
                "root_uids": ruids_p,
            }
            if bool(np.any(sl_hnd_p)):
                shw_kw["shortlist_has_non_discard"] = sl_hnd_p
            if self._mis_accepts_root_seeds:
                try:
                    w_p, wv_p, wt_p = sample_hard_worlds(**shw_kw, root_seeds_u64=rseeds_p)
                except TypeError:
                    self._mis_accepts_root_seeds = False
                    w_p, wv_p, wt_p = sample_hard_worlds(**shw_kw)
            else:
                w_p, wv_p, wt_p = sample_hard_worlds(**shw_kw)

            cv_aligned_p = (
                align_residual_cv_to_candidates_np(cv_ctx_p, desc_p, h_cands_p)
                if want_cv_p and cv_ctx_p is not None
                else None
            )
            sampled_parts.append(
                {
                    "rollout_key": _cfg_rollout_key(cfg_p, seed_p),
                    "orig_idxs": g_idxs,
                    "worlds": w_p,
                    "wv": wv_p,
                    "weights": wt_p,
                    "s2_ctx": s2_ctx_p if (s2_ctx_p is not None and len(s2_ctx_p) > 0) else None,
                    "cv_mean": None if cv_aligned_p is None else cv_aligned_p[0],
                    "cv_sel": None if cv_aligned_p is None else cv_aligned_p[1],
                }
            )

        # Stage 2: merge all sampled partitions sharing one rollout key into a SINGLE mega-batched
        # `_run_hard_roots_rollouts_and_select` call (full TPU wave sharing across Mode A & Mode B).
        rollout_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for sp_d in sampled_parts:
            rollout_groups.setdefault(sp_d["rollout_key"], []).append(sp_d)

        selected_by_orig: list[int | None] = [None] * len(items)
        for rg_parts in rollout_groups.values():
            rg_orig: list[int] = []
            rg_s2_slices: list[tuple[int, int, dict[str, Any]]] = []
            rg_cv_mean: list[np.ndarray | None] = []
            rg_cv_sel: list[np.ndarray | None] = []
            rg_has_cv = False
            for sp_d in rg_parts:
                s_off = len(rg_orig)
                p_idxs: list[int] = sp_d["orig_idxs"]
                rg_orig.extend(p_idxs)
                if sp_d["s2_ctx"] is not None:
                    rg_s2_slices.append((s_off, len(rg_orig), sp_d["s2_ctx"]))
                if sp_d["cv_mean"] is not None and sp_d["cv_sel"] is not None:
                    rg_has_cv = True
                    rg_cv_mean.extend(sp_d["cv_mean"])
                    rg_cv_sel.extend(sp_d["cv_sel"])
                else:
                    rg_cv_mean.extend([None] * len(p_idxs))
                    rg_cv_sel.extend([None] * len(p_idxs))
            rg_items = [items[i] for i in rg_orig]
            hs_rg = (
                np.ascontiguousarray(
                    [0 if it["hero_seat"] is None else int(it["hero_seat"]) for it in rg_items],
                    dtype=np.int32,
                )
                if any(it["hero_seat"] is not None for it in rg_items)
                else None
            )
            rs_rg = (
                np.ascontiguousarray(
                    [0 if it["root_step"] is None else int(it["root_step"]) for it in rg_items],
                    dtype=np.int32,
                )
                if any(it["root_step"] is not None for it in rg_items)
                else None
            )
            rg_sel = self._run_hard_roots_rollouts_and_select(
                [it["sb"] for it in rg_items],
                np.ascontiguousarray(
                    np.stack([it["aids"] for it in rg_items], axis=0), dtype=np.int32
                ),
                [it["h_cand"] for it in rg_items],
                [it["h_lp"] for it in rg_items],
                np.ascontiguousarray(
                    np.concatenate([sp_d["worlds"] for sp_d in rg_parts], axis=0), dtype=np.uint8
                ),
                np.ascontiguousarray(
                    np.concatenate([sp_d["wv"] for sp_d in rg_parts], axis=0), dtype=np.uint8
                ),
                np.ascontiguousarray(
                    np.concatenate([sp_d["weights"] for sp_d in rg_parts], axis=0), dtype=np.float64
                ),
                np.ascontiguousarray([bool(it["is_s4w"]) for it in rg_items], dtype=bool),
                np.ascontiguousarray([int(it["copy_id"]) for it in rg_items], dtype=np.int32),
                desc_hard=np.ascontiguousarray(
                    np.stack([it["desc_hard"] for it in rg_items], axis=0)
                ),
                rank_cube_stage2_slices=rg_s2_slices or None,
                cv_bank_mean=rg_cv_mean if rg_has_cv else None,
                cv_sel=rg_cv_sel if rg_has_cv else None,
                hero_seats=hs_rg,
                root_steps=rs_rg,
                root_job_ids=[int(it.get("job_id", 0)) for it in rg_items],
                root_cfgs=[it.get("job_cfg", self.cfg) for it in rg_items],
                root_seeds=[
                    int(it.get("job_seed", int(it.get("job_cfg", self.cfg).seed)))
                    for it in rg_items
                ],
            )
            for orig_i, best_slot in zip(rg_orig, rg_sel):
                selected_by_orig[orig_i] = best_slot

        unpause_lists: dict[int, tuple[list[int], list[int]]] = {}
        for item, best_slot in zip(items, selected_by_orig):
            eff_cand = int(item["chosen_default"]) if best_slot is None else int(best_slot)
            if best_slot is not None and int(best_slot) != int(item["chosen_default"]):
                self._telemetry_for_job(int(item.get("job_id", 0))).search_overrides += 1
            if bool(item["from_current_tick"]) and results is not None:
                results[int(item["out_idx"])][int(item["slot"])] = eff_cand
            else:
                c_i = int(item["cohort_idx"])
                lanes_l, acts_l = unpause_lists.setdefault(c_i, ([], []))
                lanes_l.append(int(item["lane"]))
                acts_l.append(int(item["aids"][eff_cand]))
        return {
            c_i: (
                np.asarray(lanes_l, dtype=np.int32),
                np.asarray(acts_l, dtype=np.int32),
            )
            for c_i, (lanes_l, acts_l) in unpause_lists.items()
        }
