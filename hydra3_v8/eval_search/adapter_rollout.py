"""Stage-2 rollout setup mixin for the TPU search adapter."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future
from typing import Any

import numpy as np

from hydra3_v8.eval_search.constants import (
    _DESC_COL_DECLARE_RIICHI,
    _DESC_COL_KIND,
    _DESC_COL_PRIMARY_FACE,
    _KIND_DISCARD,
    _KIND_RIICHI_DISCARD,
    _KIND_TSUMOGIRI,
)
from hydra3_v8.eval_search.planning import (
    _build_world_style_map,
    _plan_s2_ragged_waves,
    _plan_s2_subwaves,
)
from hydra3_v8.eval_search.rollout_context import _RolloutRun


class _AdapterRolloutMixin:
    def rollout_shortlist(
        self,
        game_indices: np.ndarray,
        shortlist_mask: np.ndarray,
        k_worlds: int,
        rollout_depth: int,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]:

        desc_bk_roots = kwargs.get("desc_bk")
        lc_roots = kwargs.get("legal_counts")
        oo_depth = int(kwargs.get("oorasu_rollout_depth", rollout_depth))
        deep_raw = kwargs.get("deep_root_mask")
        deep_mask: np.ndarray | None = (
            None if deep_raw is None else np.asarray(deep_raw, dtype=np.bool_).reshape(-1)
        )
        open_leaf_mode = str(kwargs.get("open_leaf_mode", self.open_leaf_mode))
        compact_active_lanes = bool(kwargs.get("compact_active_lanes", self.compact_active_lanes))
        vgrp_oracle = kwargs.get("vgrp_oracle", self.vgrp_oracle)
        slots = np.asarray(game_indices, dtype=np.int32).reshape(-1)
        sl_m = np.asarray(shortlist_mask, dtype=np.bool_)
        g_cnt = int(slots.size)
        u_leaf = np.zeros((g_cnt, k_worlds, 32), dtype=np.float32)
        leaf_latched = np.zeros((g_cnt, k_worlds, 32), dtype=np.bool_)
        if g_cnt == 0 or (rollout_depth <= 0 and oo_depth <= 0):
            return {"u_leaf": u_leaf, "leaf_latched": leaf_latched}

        # Precompute per-root tenpai-preserving Dama candidate slots (root has legal Riichi &
        # shortlist slot is a non-Riichi DISCARD/TSUMOGIRI matching a legal Riichi discard face).
        dama_slot_mask = np.zeros((g_cnt, 32), dtype=np.bool_)
        if desc_bk_roots is not None and lc_roots is not None:
            desc_r = np.asarray(desc_bk_roots, dtype=np.int8)
            lc_r = np.asarray(lc_roots, dtype=np.int32)
            valid_r = np.arange(32, dtype=np.int32)[None, :] < lc_r[:, None]
            kind_r = desc_r[:, :, _DESC_COL_KIND].astype(np.int32)
            face_r = desc_r[:, :, _DESC_COL_PRIMARY_FACE].astype(np.int32)
            decl_r = desc_r[:, :, _DESC_COL_DECLARE_RIICHI].astype(np.int32)
            is_rii_r = valid_r & ((kind_r == _KIND_RIICHI_DISCARD) | (decl_r > 0))
            has_rii_r = np.any(is_rii_r, axis=-1)
            if bool(np.any(has_rii_r)):
                matches_rii_f = np.any(
                    is_rii_r[:, None, :]
                    & (face_r[:, None, :] >= 0)
                    & (face_r[:, :, None] == face_r[:, None, :]),
                    axis=2,
                )
                is_non_rii_disc = (
                    valid_r
                    & ((kind_r == _KIND_DISCARD) | (kind_r == _KIND_TSUMOGIRI))
                    & (decl_r <= 0)
                )
                dama_slot_mask = has_rii_r[:, None] & is_non_rii_disc & matches_rii_f

        # H6 + S2 + PathB-P0-3 + SOL-Fix #2: When BeliefSearchPool exposes load_stage2_wave_ragged,
        # pack ragged (root, cand_action, max_ply) pairs grouped ONLY by style_id (never splitting
        # by m_g or mixed positive depths); fall back cleanly to rectangular waves for legacy mocks.
        self._call_seq += 1
        base_s = (self.seed ^ (self._call_seq * 0x517CC1B727220A95)) & ((1 << 64) - 1)
        m_per_root = np.sum(sl_m, axis=-1).astype(np.int32)
        distinct_m = sorted({int(x) for x in m_per_root.tolist() if int(x) > 0})
        if not distinct_m:
            return {"u_leaf": u_leaf, "leaf_latched": leaf_latched}
        n_styles = len(self.style_actor_params)
        use_world_styles = (n_styles > 0) and (self.rollout_style_mode == "world")
        use_root_styles = (n_styles > 0) and (self.rollout_style_mode == "root")
        kw_style_map = _build_world_style_map(k_worlds, n_styles) if use_world_styles else None
        n_all_styles = 1 + n_styles
        root_style_ids = (
            (np.arange(g_cnt, dtype=np.int32) % n_all_styles)
            if use_root_styles
            else np.zeros((g_cnt,), dtype=np.int32)
        )
        use_deep_split = (
            deep_mask is not None and int(deep_mask.shape[0]) == g_cnt and oo_depth != rollout_depth
        )
        has_ragged_load = hasattr(self.sp, "load_stage2_wave_ragged")
        count_steppable_fn = getattr(self.sp, "count_steppable_active", None)
        count_nonhero_fn = getattr(self.sp, "count_nonhero_active", None)

        pending_rect: deque[tuple[np.ndarray, int, int, int]] = deque()
        pending_ragged: deque[tuple[np.ndarray, np.ndarray, np.ndarray, int, int]] = deque()
        if has_ragged_load:
            p_g_l: list[int] = []
            p_cs_l: list[int] = []
            p_mp_l: list[int] = []
            p_st_l: list[int] = []
            for gi in range(g_cnt):
                picks = np.flatnonzero(sl_m[gi])
                if picks.size == 0:
                    continue
                mp_g = (
                    oo_depth
                    if (
                        deep_mask is not None
                        and int(deep_mask.shape[0]) == g_cnt
                        and bool(deep_mask[gi])
                    )
                    else int(rollout_depth)
                )
                st_g = int(root_style_ids[gi]) if use_root_styles else 0
                for pk in picks.tolist():
                    p_g_l.append(gi)
                    p_cs_l.append(int(pk))
                    p_mp_l.append(mp_g)
                    p_st_l.append(st_g)
            if p_g_l:
                ragged_waves = _plan_s2_ragged_waves(
                    np.asarray(p_g_l, dtype=np.int32),
                    np.asarray(p_cs_l, dtype=np.int32),
                    np.asarray(p_mp_l, dtype=np.int32),
                    np.asarray(p_st_l, dtype=np.int32),
                    k_worlds,
                    self.s2_cap,
                    self.s2_buckets,
                )
                pending_ragged.extend(ragged_waves)
        else:
            planned: list[tuple[np.ndarray, int, int, int]] = []
            for m_g in distinct_m:
                grp_idx = np.flatnonzero(m_per_root == m_g).astype(np.int32)
                if use_deep_split:
                    assert deep_mask is not None
                    is_d = deep_mask[grp_idx]
                    sub_groups: tuple[np.ndarray, ...] = (grp_idx[~is_d], grp_idx[is_d])
                else:
                    sub_groups = (grp_idx,)
                for sg_idx in sub_groups:
                    if sg_idx.size == 0:
                        continue
                    style_iter = range(n_all_styles) if use_root_styles else (0,)
                    for s_id in style_iter:
                        st_idx = (
                            sg_idx[root_style_ids[sg_idx] == s_id] if use_root_styles else sg_idx
                        )
                        if st_idx.size == 0:
                            continue
                        grp_waves = _plan_s2_subwaves(
                            int(st_idx.size), k_worlds * m_g, self.s2_cap, self.s2_buckets
                        )
                        for sub_loc, bucket in grp_waves:
                            planned.append((st_idx[sub_loc], bucket, m_g, int(s_id)))
            pending_rect.extend(planned)

        active_slots: list[dict[str, Any] | None] = [None, None]
        in_flight: deque[int] = deque()
        ragged_wave_seq = 0
        prefetched_wave: tuple[str, Future[Any]] | None = None

        has_pack_pub = hasattr(self.sp, "pack_slot_flat_pub_u32")
        has_pack_pub_idx = hasattr(self.sp, "pack_slot_flat_pub_indexed_u32")
        has_pack_boot = hasattr(self.sp, "pack_slot_flat_boot_u32")
        has_pack_boot_idx = getattr(self.sp, "pack_slot_flat_boot_indexed_u32", None) is not None
        h2d_exec = self._get_h2d_exec() if self._async_h2d else None
        prep_exec = (
            self._get_prep_exec()
            if (self._async_h2d and (len(pending_ragged) + len(pending_rect)) > 1)
            else None
        )
        bf16_dtype = (
            self._get_bf16_np_dtype()
            if (self._stage2_pub_split_specs or self._stage2_boot_split_specs)
            else None
        )
        use_all_seats_root_style = (
            (kw_style_map is None)
            and bool(getattr(self, "rollout_style_all_seats", False))
            and (len(self.style_actor_params) > 0)
        )

        run = _RolloutRun(
            self,
            active_slots=active_slots,
            base_s=base_s,
            bf16_dtype=bf16_dtype,
            compact_active_lanes=compact_active_lanes,
            count_nonhero_fn=count_nonhero_fn,
            count_steppable_fn=count_steppable_fn,
            dama_slot_mask=dama_slot_mask,
            deep_mask=deep_mask,
            g_cnt=g_cnt,
            h2d_exec=h2d_exec,
            has_pack_boot=has_pack_boot,
            has_pack_boot_idx=has_pack_boot_idx,
            has_pack_pub=has_pack_pub,
            has_pack_pub_idx=has_pack_pub_idx,
            in_flight=in_flight,
            k_worlds=k_worlds,
            kw_style_map=kw_style_map,
            leaf_latched=leaf_latched,
            oo_depth=oo_depth,
            open_leaf_mode=open_leaf_mode,
            pending_ragged=pending_ragged,
            pending_rect=pending_rect,
            prefetched_wave=prefetched_wave,
            prep_exec=prep_exec,
            ragged_wave_seq=ragged_wave_seq,
            rollout_depth=rollout_depth,
            sl_m=sl_m,
            slots=slots,
            u_leaf=u_leaf,
            vgrp_oracle=vgrp_oracle,
            use_all_seats_root_style=use_all_seats_root_style,
        )
        return run.run()
