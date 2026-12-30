"""Merged multi-cohort root forward and shared wave pass selection."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from hydra3_v8._runtime import (
    parse_dep_phys_gamma,
    pick_bucket,
    sample_raw_proposal_worlds,
    score_worlds_infonce_batched,
)
from hydra3_v8.joint_dfa_proposal import (
    derive_joint_root_seed_u64,
    resolve_proposal_mode,
    resolve_resampler,
)
from hydra3_v8.search.common import V8SearchConfig, _concat_pad_hero_arrays
from hydra3_v8.search.halving import _cfg_belief_key


class _MergedCohortMixin:
    def select_merged_cohort_actions(
        self, cohort_preps: Sequence[tuple[int, dict[str, Any]]]
    ) -> list[np.ndarray]:
        """Bit-exact merged dual-cohort God-Equation search sharing 1 root forward + 1 wave pass."""
        n_entries = len(cohort_preps)
        if n_entries == 0:
            return []
        active: list[tuple[int, int, dict[str, Any], int]] = [
            (idx, int(c_idx), prep, int(prep.get("n_hero", 0)))
            for idx, (c_idx, prep) in enumerate(cohort_preps)
            if int(prep.get("n_hero", 0)) > 0
        ]
        results: list[np.ndarray] = [np.zeros((0,), dtype=np.int32) for _ in range(n_entries)]
        if not active:
            return results
        if len(active) == 1:
            idx0, c0, p0, _ = active[0]
            results[idx0] = self.select_cohort_actions(c0, p0)
            return results

        n_h_tot = sum(n_h for _, _, _, n_h in active)
        if self.hero_buckets and n_h_tot > int(self.hero_buckets[-1]):
            for idx, c_idx, prep, _ in active:
                results[idx] = self.select_cohort_actions(c_idx, prep)
            return results

        b_h = pick_bucket(n_h_tot, self.hero_buckets) if self.hero_buckets else n_h_tot
        counts = [n_h for _, _, _, n_h in active]
        tok_m = _concat_pad_hero_arrays(
            [p["hero_tok_pad128_u16"] for _, _, p, _ in active], counts, b_h, 0
        )
        ev_m = _concat_pad_hero_arrays(
            [p["hero_events_u32"] for _, _, p, _ in active], counts, b_h, 0
        )
        el_m = _concat_pad_hero_arrays(
            [np.asarray(p["hero_event_lens"], dtype=np.int32) for _, _, p, _ in active],
            counts,
            b_h,
            0,
        )
        db_m = _concat_pad_hero_arrays(
            [p["hero_desc_bk"] for _, _, p, _ in active], counts, b_h, -1
        )
        lc_m = _concat_pad_hero_arrays(
            [np.asarray(p["hero_legal_counts"], dtype=np.int32) for _, _, p, _ in active],
            counts,
            b_h,
            1,
        )
        has_ext = all("hero_tok_ext_u16" in p for _, _, p, _ in active)
        has_cf = all("hero_cand_feat_u16" in p for _, _, p, _ in active)
        t_ext_m = (
            _concat_pad_hero_arrays(
                [p["hero_tok_ext_u16"] for _, _, p, _ in active], counts, b_h, 0
            )
            if has_ext
            else None
        )
        c_feat_m = (
            _concat_pad_hero_arrays(
                [p["hero_cand_feat_u16"] for _, _, p, _ in active], counts, b_h, 0
            )
            if has_cf
            else None
        )

        fwd = self.root_actor_fn(tok_m, ev_m, el_m, db_m, lc_m, t_ext_m, c_feat_m)
        want_b2d = self._want_b2_danger()
        fetch_keys = (
            ("action_logits", "b1_probs", "b2_wait_probs", "b2_danger_probs")
            if want_b2d
            else ("action_logits", "b1_probs", "b2_wait_probs")
        )
        fetch = {k: fwd[k] for k in fetch_keys if k in fwd}
        if self.sharding is None:
            host = fetch
        else:
            import jax

            host = jax.device_get(fetch)
        logits_all = np.asarray(host["action_logits"], dtype=np.float32)[:n_h_tot]
        b1_m = (
            np.asarray(host["b1_probs"], dtype=np.float32)[:n_h_tot] if "b1_probs" in host else None
        )
        b2_w_m = (
            np.asarray(host["b2_wait_probs"], dtype=np.float32)[:n_h_tot]
            if "b2_wait_probs" in host
            else None
        )
        b2_d_m = (
            np.asarray(host["b2_danger_probs"], dtype=np.float32)[:n_h_tot]
            if "b2_danger_probs" in host
            else None
        )
        enc_full = fwd.get("encoded")

        sb_all: list[bytes] = []
        h_cands_all: list[np.ndarray] = []
        h_lps_all: list[np.ndarray] = []
        aids_parts: list[np.ndarray] = []
        worlds_parts: list[np.ndarray] = []
        wv_parts: list[np.ndarray] = []
        weights_parts: list[np.ndarray] = []
        s4w_parts: list[np.ndarray] = []
        copy_parts: list[np.ndarray] = []
        desc_parts: list[np.ndarray] = []
        hero_seats_parts: list[np.ndarray] = []
        root_steps_parts: list[np.ndarray] = []
        s2_slices_m: list[tuple[int, int, dict[str, Any]]] = []
        cv_mean_all: list[np.ndarray | None] = []
        cv_sel_all: list[np.ndarray | None] = []
        has_cv_all = False
        scatter_map: list[tuple[int, int, int]] = []
        job_ids_all: list[int] = []
        cfgs_all: list[V8SearchConfig] = []
        seeds_all: list[int] = []

        gated_entries: list[tuple[int, dict[str, Any]]] = []
        off = 0
        for out_idx, c_idx, _, n_h in active:
            end = off + n_h
            chosen_c, gated = self._gate_cohort_hard_roots(
                c_idx,
                n_h,
                tok_m[off:end],
                db_m[off:end],
                lc_m[off:end],
                logits_all[off:end],
                b1_m[off:end] if b1_m is not None else None,
                b2_w_m[off:end] if b2_w_m is not None else None,
                b2_d_m[off:end] if b2_d_m is not None else None,
                enc_full,
                enc_row_offset=off,
                event_lens_h=el_m[off:end],
            )
            results[out_idx] = chosen_c
            if gated is not None:
                gated_entries.append((out_idx, gated))
            off = end

        if not gated_entries:
            return results

        # Batch deterministic world physics + TPU InfoNCE scoring across merged cohorts into ONE
        # dispatch while preserving 100% exact per-cohort proposal and resampling RNG seeds.
        can_batch_prep = (
            len(gated_entries) >= 2
            and bool(self.batch_merged_cohort_prep)
            and (self.telemetry_by_job is None)
            and len({int(g["job_id"]) for _, g in gated_entries}) == 1
            and len({_cfg_belief_key(g["job_cfg"]) for _, g in gated_entries}) == 1
            and (not bool(self.cfg.oracle_belief))
            and float(getattr(self.cfg, "safebayes_eta", 0.0)) <= 0.0
        )
        prepared_bundles: list[tuple[int, dict[str, Any]]] = []
        if can_batch_prep:
            use_ic = (
                (self.infonce_score_fn is not None or self.infonce_indexed_fn is not None)
                and self.infonce_params is not None
                and enc_full is not None
            )
            resamp_mode = resolve_resampler(
                getattr(self.cfg, "resampler", ""), bool(getattr(self.cfg, "cube_compress", False))
            )
            use_cube = resamp_mode in ("box_split_cube", "rank_cube")
            use_sqmc_s0 = (not use_ic) and bool(getattr(self.cfg, "sqmc_stage0", False))
            k_w = int(self.cfg.k_worlds)
            k_sample = (
                max(int(self.cfg.k_prop), k_w)
                if use_cube
                else (int(self.cfg.k_prop) if (use_ic or use_sqmc_s0) else k_w)
            )
            dep_g = parse_dep_phys_gamma(getattr(self.cfg, "dep_phys_gamma", ()))
            has_dep_g = len(dep_g) == 6 and any(x != 0.0 for x in dep_g)
            use_bep = float(getattr(self.cfg, "bernoulli_ep_tau", 0.0)) > 0.0
            want_cv = bool(getattr(self.cfg, "use_residual_cv", False))
            need_phys = bool(
                (use_ic and self.infonce_use_physics) or has_dep_g or use_bep or use_cube or want_cv
            )

            prop_mode = resolve_proposal_mode(
                getattr(self.cfg, "proposal_mode", ""),
                bool(getattr(self.cfg, "constructive_tenpai", False)),
            )
            slices: list[tuple[int, int]] = []
            g_off = 0
            for _, g in gated_entries:
                gn = len(g["sb_list"])
                slices.append((g_off, g_off + gn))
                g_off += gn

            sb_batch_all: list[bytes] = []
            for _, g in gated_entries:
                sb_batch_all.extend(g["sb_list"])

            w_raw_batch: np.ndarray | None = None
            wv_raw_batch: np.ndarray | None = None
            proposals: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None]] = []
            used_1call_mis = False
            if prop_mode == "defensive_mis" and self._mis_accepts_root_seeds:
                root_seeds_batch = np.array(
                    [
                        derive_joint_root_seed_u64(int(g["seed_c"]), local_i)
                        for _, g in gated_entries
                        for local_i in range(len(g["sb_list"]))
                    ],
                    dtype=np.uint64,
                )
                tok_batch = np.ascontiguousarray(
                    np.concatenate([g["tok_hard"] for _, g in gated_entries], axis=0)
                )
                b1_batch = (
                    np.ascontiguousarray(
                        np.concatenate([g["b1_h"] for _, g in gated_entries], axis=0)
                    )
                    if all(g["b1_h"] is not None for _, g in gated_entries)
                    else None
                )
                b2_batch = (
                    np.ascontiguousarray(
                        np.concatenate([g["b2_h"] for _, g in gated_entries], axis=0)
                    )
                    if all(g["b2_h"] is not None for _, g in gated_entries)
                    else None
                )
                cm_batch = (
                    np.ascontiguousarray(
                        np.concatenate([g["cand_mask"] for _, g in gated_entries], axis=0)
                    )
                    if all(g["cand_mask"] is not None for _, g in gated_entries)
                    else None
                )
                sl_batch: np.ndarray | None = None
                if all(g["sl_faces"] is not None for _, g in gated_entries):
                    max_m_sl = max(int(g["sl_faces"].shape[1]) for _, g in gated_entries)
                    sl_parts: list[np.ndarray] = []
                    for _, g in gated_entries:
                        sf = np.asarray(g["sl_faces"], dtype=np.int32)
                        if sf.shape[1] < max_m_sl:
                            pad_sf = np.full((sf.shape[0], max_m_sl), -1, dtype=np.int32)
                            pad_sf[:, : sf.shape[1]] = sf
                            sf = pad_sf
                        sl_parts.append(sf)
                    sl_batch = np.ascontiguousarray(
                        np.concatenate(sl_parts, axis=0), dtype=np.int32
                    )
                try:
                    sw_1, w_raw_1, wv_raw_1, seq_lw_1 = sample_raw_proposal_worlds(
                        cfg=self.cfg,
                        mext=self.mext,
                        sp=self.sp,
                        telemetry=self.telemetry,
                        b2_logit_bias=self.b2_logit_bias,
                        sb_list=sb_batch_all,
                        tok_h=tok_batch,
                        b1_h=b1_batch,
                        b2_h=b2_batch,
                        seed_u64=int(gated_entries[0][1]["seed_c"]),
                        use_ic=use_ic,
                        k_sample=k_sample,
                        cand_tile_mask=cm_batch,
                        shortlist_tile_faces=sl_batch,
                        root_actor_fn=self.root_actor_fn,
                        infonce_meta=self.infonce_meta,
                        root_seeds_u64=root_seeds_batch,
                    )
                    used_1call_mis = True
                    self._mis_1call_merges += 1
                    w_raw_batch = w_raw_1
                    wv_raw_batch = wv_raw_1
                    g_tot_m = len(sb_batch_all)
                    for s_a, s_b in slices:
                        sw_sub = {
                            k: (
                                v[s_a:s_b]
                                if isinstance(v, np.ndarray)
                                and v.ndim >= 1
                                and v.shape[0] == g_tot_m
                                else v
                            )
                            for k, v in sw_1.items()
                        }
                        proposals.append(
                            (
                                sw_sub,
                                w_raw_1[s_a:s_b],
                                wv_raw_1[s_a:s_b],
                                None if seq_lw_1 is None else seq_lw_1[s_a:s_b],
                            )
                        )
                except TypeError:
                    self._mis_accepts_root_seeds = False
            if not used_1call_mis:
                proposals = [
                    sample_raw_proposal_worlds(
                        cfg=self.cfg,
                        mext=self.mext,
                        sp=self.sp,
                        telemetry=self.telemetry,
                        b2_logit_bias=self.b2_logit_bias,
                        sb_list=g["sb_list"],
                        tok_h=g["tok_hard"],
                        b1_h=g["b1_h"],
                        b2_h=g["b2_h"],
                        seed_u64=g["seed_c"],
                        use_ic=use_ic,
                        k_sample=k_sample,
                        cand_tile_mask=g["cand_mask"],
                        shortlist_tile_faces=g["sl_faces"],
                        root_actor_fn=self.root_actor_fn,
                        infonce_meta=self.infonce_meta,
                    )
                    for _, g in gated_entries
                ]

            phys_batch: np.ndarray | None = None
            sc_ic_batch: np.ndarray | None = None
            if (need_phys or use_ic) and w_raw_batch is None:
                w_raw_batch = np.ascontiguousarray(
                    np.concatenate([p[1] for p in proposals], axis=0), dtype=np.uint8
                )
            if need_phys:
                assert w_raw_batch is not None
                if wv_raw_batch is None:
                    wv_raw_batch = np.ascontiguousarray(
                        np.concatenate([p[2] for p in proposals], axis=0), dtype=np.uint8
                    )
                phys_batch = np.ascontiguousarray(
                    self.mext.compute_world_physics_batch(
                        self.sp, sb_batch_all, w_raw_batch, wv_raw_batch, True
                    ),
                    dtype=np.uint32,
                )
            if use_ic:
                assert w_raw_batch is not None
                enc_idx_batch = np.concatenate(
                    [np.asarray(g["enc_idx"], dtype=np.int32) for _, g in gated_entries], axis=0
                )
                sc_ic_batch = score_worlds_infonce_batched(
                    self.infonce_score_fn,
                    self.infonce_params,
                    enc_full,
                    w_raw_batch,
                    phys_batch if self.infonce_use_physics else None,
                    use_physics=self.infonce_use_physics,
                    sharding=self.sharding,
                    enc_indices=enc_idx_batch,
                    infonce_indexed_fn=self.infonce_indexed_fn,
                )
            for (out_idx, g), prop, (s_a, s_b) in zip(gated_entries, proposals, slices):
                bundle = self._finalize_cohort_hard_roots(
                    g,
                    precomputed_proposal=prop,
                    precomputed_phys=None if phys_batch is None else phys_batch[s_a:s_b],
                    precomputed_sc_ic=None if sc_ic_batch is None else sc_ic_batch[s_a:s_b],
                )
                prepared_bundles.append((out_idx, bundle))
        else:
            for out_idx, g in gated_entries:
                prepared_bundles.append((out_idx, self._finalize_cohort_hard_roots(g)))

        for out_idx, bundle in prepared_bundles:
            s_off = len(sb_all)
            n_b = len(bundle["sb_list"])
            b_jid = int(bundle.get("job_id", 0))
            b_cfg = bundle.get("job_cfg", self.cfg)
            b_seed = int(bundle.get("job_seed", int(b_cfg.seed)))
            sb_all.extend(bundle["sb_list"])
            h_cands_all.extend(bundle["h_cands"])
            h_lps_all.extend(bundle["h_lps"])
            aids_parts.append(bundle["aids"])
            worlds_parts.append(bundle["worlds"])
            wv_parts.append(bundle["wv"])
            weights_parts.append(bundle["weights"])
            s4w_parts.append(bundle["is_s4w_hard"])
            copy_parts.append(bundle["copy_ids"])
            desc_parts.append(bundle["desc_hard"])
            job_ids_all.extend([b_jid] * n_b)
            cfgs_all.extend([b_cfg] * n_b)
            seeds_all.extend([b_seed] * n_b)
            hs_b = bundle.get("hero_seats")
            if hs_b is not None:
                hero_seats_parts.append(hs_b)
            elif hero_seats_parts:
                hero_seats_parts.append(np.zeros((n_b,), dtype=np.int32))
            rs_b = bundle.get("root_steps")
            if rs_b is not None:
                root_steps_parts.append(rs_b)
            elif root_steps_parts:
                root_steps_parts.append(np.zeros((n_b,), dtype=np.int32))
            s2_c = bundle.get("rank_cube_stage2_ctx")
            if s2_c is not None:
                s2_slices_m.append((s_off, len(sb_all), s2_c))
            cvm_c = bundle.get("cv_bank_mean")
            cvs_c = bundle.get("cv_sel")
            if cvm_c is not None and cvs_c is not None:
                has_cv_all = True
                cv_mean_all.extend(cvm_c)
                cv_sel_all.extend(cvs_c)
            elif has_cv_all:
                cv_mean_all.extend([None] * n_b)
                cv_sel_all.extend([None] * n_b)
            for si in bundle["h_slots"].tolist():
                scatter_map.append((out_idx, int(si), b_jid))

        if not sb_all:
            return results

        if has_cv_all and len(cv_mean_all) < len(sb_all):
            pad_n = len(sb_all) - len(cv_mean_all)
            cv_mean_all = [None] * pad_n + cv_mean_all
            cv_sel_all = [None] * pad_n + cv_sel_all
        if hero_seats_parts and sum(int(x.size) for x in hero_seats_parts) < len(sb_all):
            pad_hs = len(sb_all) - sum(int(x.size) for x in hero_seats_parts)
            hero_seats_parts.insert(0, np.zeros((pad_hs,), dtype=np.int32))
        if root_steps_parts and sum(int(x.size) for x in root_steps_parts) < len(sb_all):
            pad_rs = len(sb_all) - sum(int(x.size) for x in root_steps_parts)
            root_steps_parts.insert(0, np.zeros((pad_rs,), dtype=np.int32))

        selected = self._run_hard_roots_rollouts_and_select(
            sb_all,
            np.concatenate(aids_parts, axis=0),
            h_cands_all,
            h_lps_all,
            np.concatenate(worlds_parts, axis=0),
            np.concatenate(wv_parts, axis=0),
            np.concatenate(weights_parts, axis=0),
            np.concatenate(s4w_parts, axis=0),
            np.concatenate(copy_parts, axis=0),
            desc_hard=np.concatenate(desc_parts, axis=0),
            rank_cube_stage2_slices=s2_slices_m or None,
            cv_bank_mean=cv_mean_all if has_cv_all else None,
            cv_sel=cv_sel_all if has_cv_all else None,
            hero_seats=np.concatenate(hero_seats_parts, axis=0) if hero_seats_parts else None,
            root_steps=np.concatenate(root_steps_parts, axis=0) if root_steps_parts else None,
            root_job_ids=job_ids_all,
            root_cfgs=cfgs_all,
            root_seeds=seeds_all,
        )
        for g, best_slot in enumerate(selected):
            if best_slot is None:
                continue
            out_idx, si, b_jid = scatter_map[g]
            if best_slot != int(results[out_idx][si]):
                self._telemetry_for_job(b_jid).search_overrides += 1
            results[out_idx][si] = best_slot
        return results
