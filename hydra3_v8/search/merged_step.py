"""Hard-root accumulator merged-cohort stepping and pending flush."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from hydra3_v8._runtime import detect_s4w_roots_np, pick_bucket
from hydra3_v8.joint_dfa_proposal import derive_joint_root_seed_u64
from hydra3_v8.search.common import (
    V8SearchConfig,
    _concat_pad_hero_arrays,
    _make_root_copy_id,
    _splitmix64,
)


class _MergedStepMixin:
    def step_or_accumulate_merged(
        self,
        cohort_preps: Sequence[tuple[int, dict[str, Any]]],
        *,
        force_flush: bool = False,
        allow_pause: bool = True,
    ) -> tuple[list[np.ndarray], dict[int, tuple[np.ndarray, np.ndarray]]]:
        """Hard-Root Accumulator merged-cohort step: pause sparse hard roots, flush full E1/S4W batches."""
        n_entries = len(cohort_preps)
        results: list[np.ndarray] = [np.zeros((0,), dtype=np.int32) for _ in range(n_entries)]
        if self._accum_buf_e1:
            self._accum_age_e1 += 1
        if self._accum_buf_s4w:
            self._accum_age_s4w += 1

        active: list[tuple[int, int, dict[str, Any], int]] = [
            (idx, int(c_idx), prep, int(prep.get("n_hero", 0)))
            for idx, (c_idx, prep) in enumerate(cohort_preps)
            if int(prep.get("n_hero", 0)) > 0
        ]

        want_b2d = self._want_b2_danger()
        fetch_keys = (
            ("action_logits", "b1_probs", "b2_wait_probs", "b2_danger_probs")
            if want_b2d
            else ("action_logits", "b1_probs", "b2_wait_probs")
        )
        use_ic_any = (
            self.infonce_score_fn is not None or self.infonce_indexed_fn is not None
        ) and self.infonce_params is not None

        def _run_root_group(
            group: list[tuple[int, int, dict[str, Any], int]],
        ) -> list[tuple[int, dict[str, Any], dict[str, Any], Any | None]]:
            if not group:
                return []
            n_h_tot = sum(n_h for _, _, _, n_h in group)
            b_h = pick_bucket(n_h_tot, self.hero_buckets) if self.hero_buckets else n_h_tot
            counts = [n_h for _, _, _, n_h in group]
            tok_m = _concat_pad_hero_arrays(
                [p["hero_tok_pad128_u16"] for _, _, p, _ in group], counts, b_h, 0
            )
            ev_m = _concat_pad_hero_arrays(
                [p["hero_events_u32"] for _, _, p, _ in group], counts, b_h, 0
            )
            el_m = _concat_pad_hero_arrays(
                [np.asarray(p["hero_event_lens"], dtype=np.int32) for _, _, p, _ in group],
                counts,
                b_h,
                0,
            )
            db_m = _concat_pad_hero_arrays(
                [p["hero_desc_bk"] for _, _, p, _ in group], counts, b_h, -1
            )
            lc_m = _concat_pad_hero_arrays(
                [np.asarray(p["hero_legal_counts"], dtype=np.int32) for _, _, p, _ in group],
                counts,
                b_h,
                1,
            )
            has_ext = all("hero_tok_ext_u16" in p for _, _, p, _ in group)
            has_cf = all("hero_cand_feat_u16" in p for _, _, p, _ in group)
            t_ext_m = (
                _concat_pad_hero_arrays(
                    [p["hero_tok_ext_u16"] for _, _, p, _ in group], counts, b_h, 0
                )
                if has_ext
                else None
            )
            c_feat_m = (
                _concat_pad_hero_arrays(
                    [p["hero_cand_feat_u16"] for _, _, p, _ in group], counts, b_h, 0
                )
                if has_cf
                else None
            )
            fwd = self.root_actor_fn(tok_m, ev_m, el_m, db_m, lc_m, t_ext_m, c_feat_m)
            fetch = {k: fwd[k] for k in fetch_keys if k in fwd}
            if self.sharding is None:
                host = fetch
            else:
                import jax

                host = jax.device_get(fetch)
            logits_all = np.asarray(host["action_logits"], dtype=np.float32)[:n_h_tot]
            b1_m = (
                np.asarray(host["b1_probs"], dtype=np.float32)[:n_h_tot]
                if "b1_probs" in host
                else None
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
            enc_full = fwd.get("encoded") if use_ic_any else None

            out_gated: list[tuple[int, dict[str, Any], dict[str, Any], Any | None]] = []
            off = 0
            for out_idx, c_idx, prep_c, n_h in group:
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
                    out_gated.append((out_idx, prep_c, gated, enc_full))
                off = end
            return out_gated

        gated_records: list[tuple[int, dict[str, Any], dict[str, Any], Any | None]] = []
        if active:
            if self.hero_buckets:
                max_hb = int(self.hero_buckets[-1])
                cur_grp: list[tuple[int, int, dict[str, Any], int]] = []
                cur_n = 0
                for entry in active:
                    n_e = entry[3]
                    if cur_grp and (cur_n + n_e > max_hb):
                        gated_records.extend(_run_root_group(cur_grp))
                        cur_grp = [entry]
                        cur_n = n_e
                    else:
                        cur_grp.append(entry)
                        cur_n += n_e
                if cur_grp:
                    gated_records.extend(_run_root_group(cur_grp))
            else:
                gated_records.extend(_run_root_group(active))

        n_newly_paused = 0
        get_uids_fn = getattr(self.eval_pool, "get_hero_root_uids", None)
        for out_idx, prep_c, g, enc_full in gated_records:
            c_idx = int(g["cohort_idx"])
            job_id_g = int(g.get("job_id", 0))
            job_cfg_g: V8SearchConfig = g.get("job_cfg", self.cfg)
            job_seed_g = int(g.get("job_seed", int(job_cfg_g.seed)))
            h_slots = g["h_slots"]
            n_h_g = int(h_slots.size)
            n_newly_paused += n_h_g
            is_s4w_g = (
                g["is_s4w_hard"]
                if g.get("is_s4w_hard") is not None
                else detect_s4w_roots_np(g["tok_hard"])
            )
            lanes_raw = prep_c.get("hero_nn_lanes")
            lanes_arr = (
                np.asarray(lanes_raw, dtype=np.int32)
                if lanes_raw is not None
                else np.arange(int(prep_c.get("n_hero", n_h_g)), dtype=np.int32)
            )
            uids_arr: np.ndarray | None = None
            if callable(get_uids_fn):
                uids_raw = get_uids_fn(c_idx, h_slots)
                if uids_raw is not None:
                    uids_arr = np.asarray(uids_raw, dtype=np.uint64).reshape(-1)
            enc_hard_host = (
                self._slice_hard_encodings_host(enc_full, g["enc_idx"]) if use_ic_any else None
            )
            seq_c = int(g["seq_c"])
            seed_c = int(g["seed_c"])
            local_c = self._local_c_for_vc(c_idx)
            for i in range(n_h_g):
                slot_i = int(h_slots[i])
                lane_i = int(lanes_arr[slot_i]) if slot_i < int(lanes_arr.size) else slot_i
                uid_i = (
                    int(uids_arr[i]) if (uids_arr is not None and i < int(uids_arr.size)) else None
                )
                root_seed_i = (
                    derive_joint_root_seed_u64(job_seed_g, uid_i)
                    if uid_i is not None
                    else derive_joint_root_seed_u64(seed_c, i)
                )
                copy_id_i = (
                    int(_splitmix64(uid_i ^ 0x434F5059) & 0x7FFFFFFF)
                    if uid_i is not None
                    else _make_root_copy_id(local_c, slot_i, seq_c)
                )
                item_d: dict[str, Any] = {
                    "cohort_idx": c_idx,
                    "job_id": job_id_g,
                    "job_cfg": job_cfg_g,
                    "job_seed": job_seed_g,
                    "out_idx": out_idx,
                    "slot": slot_i,
                    "lane": lane_i,
                    "from_current_tick": True,
                    "chosen_default": int(results[out_idx][slot_i]),
                    "sb": g["sb_list"][i],
                    "aids": np.ascontiguousarray(g["aids"][i], dtype=np.int32),
                    "h_cand": g["h_cands"][i],
                    "h_lp": g["h_lps"][i],
                    "tok_hard": np.array(g["tok_hard"][i], copy=True),
                    "desc_hard": np.array(g["desc_hard"][i], copy=True),
                    "b1_h": None if g["b1_h"] is None else np.array(g["b1_h"][i], copy=True),
                    "b2_h": None if g["b2_h"] is None else np.array(g["b2_h"][i], copy=True),
                    "b2_danger_h": (
                        None
                        if g["b2_danger_h"] is None
                        else np.array(g["b2_danger_h"][i], copy=True)
                    ),
                    "enc_row": None
                    if enc_hard_host is None
                    else np.array(enc_hard_host[i], copy=True),
                    "cand_mask": (
                        None if g["cand_mask"] is None else np.array(g["cand_mask"][i], copy=True)
                    ),
                    "sl_faces": (
                        None if g["sl_faces"] is None else np.array(g["sl_faces"][i], copy=True)
                    ),
                    "sl_has_non_discard": (
                        False
                        if g.get("sl_has_non_discard") is None
                        else bool(g["sl_has_non_discard"][i])
                    ),
                    "snap_bytes": (
                        None
                        if g["snaps_bytes"] is None
                        else np.array(g["snaps_bytes"][i], copy=True)
                    ),
                    "snap_mask": (None if g["snap_mask"] is None else g["snap_mask"][i]),
                    "hero_seat": None if g["hero_seats"] is None else int(g["hero_seats"][i]),
                    "root_step": None if g["root_steps"] is None else int(g["root_steps"][i]),
                    "is_s4w": bool(is_s4w_g[i]),
                    "seed_c": seed_c,
                    "seq_c": seq_c,
                    "local_g": i,
                    "root_uid": uid_i,
                    "root_seed_u64": root_seed_i,
                    "copy_id": copy_id_i,
                }
                if bool(is_s4w_g[i]):
                    self._accum_buf_s4w.append(item_d)
                else:
                    self._accum_buf_e1.append(item_d)

        n_unpaused_rem = (
            sum(
                int(p.get("n_alive", int(p.get("n_hero", 0)))) - int(p.get("n_paused", 0))
                for _, p in cohort_preps
            )
            - n_newly_paused
        )
        accum_min = max(1, int(getattr(self.cfg, "hard_root_accum_min", 0)))
        accum_max_ticks = max(1, int(getattr(self.cfg, "hard_root_accum_max_ticks", 8)))
        must_flush_all = bool(force_flush) or (not bool(allow_pause)) or (n_unpaused_rem <= 0)
        flush_e1 = bool(self._accum_buf_e1) and (
            must_flush_all
            or len(self._accum_buf_e1) >= accum_min
            or self._accum_age_e1 >= accum_max_ticks
        )
        flush_s4w = bool(self._accum_buf_s4w) and (
            must_flush_all
            or len(self._accum_buf_s4w) >= accum_min
            or self._accum_age_s4w >= accum_max_ticks
        )

        # Mark newly gated roots staying paused with `-1` so C++ ExtEvalPool pauses those lanes.
        if not flush_e1:
            for it in self._accum_buf_e1:
                if bool(it["from_current_tick"]):
                    results[int(it["out_idx"])][int(it["slot"])] = -1
                    it["from_current_tick"] = False
                    self._accum_paused_roots += 1
        if not flush_s4w:
            for it in self._accum_buf_s4w:
                if bool(it["from_current_tick"]):
                    results[int(it["out_idx"])][int(it["slot"])] = -1
                    it["from_current_tick"] = False
                    self._accum_paused_roots += 1

        to_flush: list[dict[str, Any]] = []
        if flush_s4w:
            to_flush.extend(self._accum_buf_s4w)
            self._accum_buf_s4w = []
            self._accum_age_s4w = 0
        if flush_e1:
            to_flush.extend(self._accum_buf_e1)
            self._accum_buf_e1 = []
            self._accum_age_e1 = 0

        unpause_by_cohort = self._flush_accum_items(to_flush, results=results) if to_flush else {}
        return results, unpause_by_cohort

    def flush_pending_hard_actions(self) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Flush all remaining buffered E1 & S4W paused roots and leave both buffers empty."""
        to_flush: list[dict[str, Any]] = []
        if self._accum_buf_s4w:
            to_flush.extend(self._accum_buf_s4w)
            self._accum_buf_s4w = []
            self._accum_age_s4w = 0
        if self._accum_buf_e1:
            to_flush.extend(self._accum_buf_e1)
            self._accum_buf_e1 = []
            self._accum_age_e1 = 0
        if not to_flush:
            return {}
        for it in to_flush:
            it["from_current_tick"] = False
        return self._flush_accum_items(to_flush, results=None)
