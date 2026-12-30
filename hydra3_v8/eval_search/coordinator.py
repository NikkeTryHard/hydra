"""Design-C 2-stage search coordinator and Stage-2 shortlist selection."""

from __future__ import annotations

import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol, runtime_checkable

import numpy as np

from hydra3_v8.eval_search.args import SearchEvalConfig
from hydra3_v8.eval_search.bank_io import OpdShardWriter
from hydra3_v8.eval_search.constants import (
    _DESC_COL_KIND,
    _DESC_COL_PRIMARY_FACE,
    _KIND_DISCARD,
    _KIND_TSUMOGIRI,
)
from hydra3_v8.eval_search.coordinator_select import _CoordinatorSelectMixin
from hydra3_v8.eval_search.select_prepare import _CoordinatorPrepareMixin
from hydra3_v8.eval_search.telemetry import SearchTelemetryAccumulator


@runtime_checkable
class BeliefSearchPool(Protocol):
    """Host belief sampling & Stage-2 paired-CRN rollout pool contract."""

    def sample_worlds(
        self, game_indices: np.ndarray, k_worlds: int, **kwargs: Any
    ) -> dict[str, np.ndarray]: ...

    def rollout_shortlist(
        self,
        game_indices: np.ndarray,
        shortlist_mask: np.ndarray,
        k_worlds: int,
        rollout_depth: int,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]: ...


class DesignCSearchCoordinator(_CoordinatorPrepareMixin, _CoordinatorSelectMixin):
    """Mega-batched 2-stage TPU search coordinator wiring Stages 0, 1, and 2."""

    def __init__(
        self,
        cfg: SearchEvalConfig,
        *,
        actor_forward_fn: Callable[..., dict[str, Any]],
        eq_forward_fn: Callable[..., Any] | None = None,
        stage1_privq_fn: Callable[..., Any] | None = None,
        privq_params: Any = None,
        search_pool: BeliefSearchPool | None = None,
        vgrp_oracle: Any | None = None,
        sharding: Any = None,
        opd_shard_writer: OpdShardWriter | None = None,
    ) -> None:
        cfg.validate()
        if (
            cfg.search_mode != "0ply"
            and float(cfg.beta_mag) > 0.0
            and eq_forward_fn is None
            and not cfg.allow_self_eq
            and str(cfg.eq_ckpt or "").strip().lower() != "self"
        ):
            raise ValueError(
                "DesignCSearchCoordinator: beta_mag > 0 requires eq_forward_fn (--eq-ckpt); "
                "set --beta-mag 0.0 or --allow-self-eq to explicitly use cand_ckpt as self-anchor."
            )
        self.cfg = cfg
        self.actor_forward_fn = actor_forward_fn
        self.eq_forward_fn = eq_forward_fn
        self.stage1_privq_fn = stage1_privq_fn
        self.privq_params = privq_params
        self.search_pool = search_pool
        self.vgrp_oracle = vgrp_oracle
        self.sharding = sharding
        self.telemetry = SearchTelemetryAccumulator()
        self.opd_shard_writer: OpdShardWriter | None = (
            opd_shard_writer
            if opd_shard_writer is not None
            else (
                OpdShardWriter(
                    cfg.dump_opd_shards_out.strip(),
                    int(cfg.opd_shard_size),
                    wire_version=int(cfg.wire_version),
                )
                if str(cfg.dump_opd_shards_out or "").strip()
                else None
            )
        )
        self.record_debug_meta: bool = False
        self.last_batch_debug: dict[str, np.ndarray] | None = None
        self._last_sashikomi_count: int = 0
        self._last_sashikomi_slot: np.ndarray = np.zeros((0,), dtype=np.int32)
        self._s1_wave_seq: int = 0
        self._rb_dealin_seq: int = 0
        self._warned_rb_mfmc: bool = False
        self._warned_rb_unweighted: bool = False
        self._prefetch_pool: ThreadPoolExecutor | None = None

    def close(self) -> None:
        writer = getattr(self, "opd_shard_writer", None)
        if writer is not None:
            writer.flush()
            self.telemetry.opd_roots_dumped = writer.total_written
            self.telemetry.opd_shards_written = writer.shards_written
        pool = getattr(self, "_prefetch_pool", None)
        if pool is not None:
            self._prefetch_pool = None
            pool.shutdown(wait=True)
        sp_close = getattr(getattr(self, "search_pool", None), "close", None)
        if callable(sp_close):
            sp_close()

    def __del__(self) -> None:
        if not sys.is_finalizing():
            self.close()

    def pop_last_batch_debug(self) -> dict[str, np.ndarray] | None:
        meta = self.last_batch_debug
        self.last_batch_debug = None
        return meta

    def _build_shortlist_mask(
        self,
        lg_arr: np.ndarray,
        q0: np.ndarray,
        lcs: np.ndarray,
        cb: np.ndarray,
        *,
        desc_arr: np.ndarray | None = None,
        deal_in_prob: np.ndarray | None = None,
        ron_util_delta: np.ndarray | None = None,
        ron_util_delta_red5: np.ndarray | None = None,
        is_oorasu: np.ndarray | None = None,
        hero_rank: np.ndarray | None = None,
    ) -> np.ndarray:
        """Select top-`m` deduplicated Stage-2 shortlist (prior + Sashikomi + def anchor + top Q)."""
        g_sz, k_max = int(q0.shape[0]), int(q0.shape[1])
        mask = np.zeros((g_sz, k_max), dtype=np.bool_)
        self._last_sashikomi_count = 0
        self._last_sashikomi_slot = np.full((g_sz,), -1, dtype=np.int32)
        if g_sz == 0:
            return mask
        m, tau = int(self.cfg.shortlist_m), np.float32(self.cfg.tau)
        def_frac = float(self.cfg.opd_defensive_anchor_frac)

        lcs_i = np.asarray(lcs, dtype=np.int32)
        cb_b = np.asarray(cb, dtype=np.bool_)
        valid = np.arange(k_max, dtype=np.int32)[None, :] < lcs_i[:, None]
        has_non_cb = np.any(valid & (~cb_b), axis=-1, keepdims=True)
        ok = np.where(has_non_cb, valid & (~cb_b), valid)
        has_any = lcs_i > 0

        neg_inf = np.float32(-1.0e30)
        lg = np.where(ok, np.asarray(lg_arr, dtype=np.float32), neg_inf)
        # Pin prior_best strictly to true 0-ply argmax BEFORE twin mass merging.
        rows = np.arange(g_sz, dtype=np.int32)
        prior_best = np.argmax(lg, axis=-1).astype(np.int32)

        # Deduplicate same-tile (DISCARD, TSUMOGIRI) twins onto their higher-logit canonical slot,
        # preserving exact total tile mass via logaddexp(lg[keep], lg[drop]) before softmax.
        ok_dedup = ok.copy()
        lg_merged = lg
        kind: np.ndarray | None = None
        face: np.ndarray | None = None
        red: np.ndarray | None = None
        if desc_arr is not None:
            from hydra3_tpu.search_opd_tpu import DESC_COL_PRIMARY_RED

            kind = np.asarray(desc_arr[:, :, _DESC_COL_KIND], dtype=np.int32)
            face = np.asarray(desc_arr[:, :, _DESC_COL_PRIMARY_FACE], dtype=np.int32)
            red = np.asarray(desc_arr[:, :, DESC_COL_PRIMARY_RED], dtype=np.int32)
            opp_k = (
                (kind[:, :, None] == _KIND_DISCARD) & (kind[:, None, :] == _KIND_TSUMOGIRI)
            ) | ((kind[:, :, None] == _KIND_TSUMOGIRI) & (kind[:, None, :] == _KIND_DISCARD))
            same_t = (
                (face[:, :, None] >= 0)
                & (face[:, :, None] == face[:, None, :])
                & (red[:, :, None] == red[:, None, :])
            )
            twin_ij = ok[:, :, None] & ok[:, None, :] & opp_k & same_t
            idx_k = np.arange(k_max, dtype=np.int32)
            other_beats = (lg[:, None, :] > lg[:, :, None]) | (
                (lg[:, None, :] == lg[:, :, None]) & (idx_k[None, None, :] < idx_k[None, :, None])
            )
            is_dup = np.any(twin_ij & other_beats, axis=-1)
            ok_dedup = ok & (~is_dup)
            dup_match = twin_ij & ok_dedup[:, :, None] & is_dup[:, None, :]
            has_dup = np.any(dup_match, axis=-1)
            dup_idx = np.argmax(dup_match.astype(np.int32), axis=-1)
            dup_lg = np.take_along_axis(lg, dup_idx, axis=-1)
            safe_dup = np.where(has_dup, dup_lg, neg_inf)
            lg_merged = np.where(has_dup, np.logaddexp(lg, safe_dup), lg)

        lg_dedup = np.where(ok_dedup, lg_merged, neg_inf)
        mx_d = np.max(lg_dedup, axis=-1, keepdims=True)
        ex_d = np.where(
            ok_dedup, np.exp(np.maximum(lg_dedup - mx_d, np.float32(-80.0))), np.float32(0.0)
        )
        se_d = np.maximum(np.sum(ex_d, axis=-1, keepdims=True), np.float32(1.0e-30))
        pi_eff = np.where(ok_dedup, ex_d / se_d, np.float32(0.0))

        use_dynamic_m = bool(self.cfg.dynamic_shortlist_m) and (m >= 3)
        m_eff = min(m, 3) if use_dynamic_m else m
        cap = np.minimum(m_eff, np.sum(ok_dedup, axis=-1))
        log_pi = np.where(ok_dedup, np.log(np.maximum(pi_eff, np.float32(1.0e-30))), neg_inf)
        if bool(self.cfg.skip_stage1_privq):
            score = np.where(ok_dedup, log_pi, neg_inf)
        else:
            score = np.where(ok_dedup, np.asarray(q0, dtype=np.float32) + tau * log_pi, neg_inf)

        mask[rows[has_any], prior_best[has_any]] = True

        if use_dynamic_m:
            # S2 Dynamic Shortlist m in {2, 3}: always keep prior_best + #2 canonical candidate
            # whenever n_avail >= 2, then add a 3rd slot ONLY if (a) Sashikomi triggered,
            # (b) defensive anchor triggered, or (c) #3 canonical has pi_canon >= guard_min_pi.
            rem_after_pri = ok_dedup & (~mask)
            need_slot2 = has_any & (cap >= 2) & np.any(rem_after_pri, axis=-1)
            if bool(np.any(need_slot2)):
                s2_key = np.where(rem_after_pri, -score, np.float32(1.0e30))
                slot2_idx = np.argmin(s2_key, axis=-1).astype(np.int32)
                mask[rows[need_slot2], slot2_idx[need_slot2]] = True

            is_prior = np.arange(k_max, dtype=np.int32)[None, :] == prior_best[:, None]
            if (
                self.cfg.enable_sashikomi_shortlist
                and desc_arr is not None
                and kind is not None
                and face is not None
                and red is not None
                and ron_util_delta is not None
                and is_oorasu is not None
            ):
                not_4th = (
                    np.ones((g_sz,), dtype=np.bool_)
                    if hero_rank is None
                    else (np.asarray(hero_rank, dtype=np.int32) <= 3)
                )
                oo_b = np.asarray(is_oorasu, dtype=np.bool_) & not_4th & has_any & (cap >= 2)
                if bool(np.any(oo_b)):
                    rud_arr = np.asarray(ron_util_delta, dtype=np.float32)
                    rud_r5 = (
                        None
                        if ron_util_delta_red5 is None
                        else np.asarray(ron_util_delta_red5, dtype=np.float32)
                    )
                    is_disc_s = (
                        ((kind == _KIND_DISCARD) | (kind == _KIND_TSUMOGIRI))
                        & (face >= 0)
                        & (face < 34)
                    )
                    sash_cand = ok_dedup & (~is_prior) & is_disc_s & oo_b[:, None]
                    safe_f = np.where(is_disc_s, face, 0)
                    cand_rud = rud_arr[rows[:, None], safe_f]
                    if rud_r5 is not None:
                        for suit_i, f5 in enumerate((4, 13, 22)):
                            is_r5_slot = is_disc_s & (face == f5) & (red > 0)
                            cand_rud = np.where(
                                is_r5_slot, rud_r5[:, suit_i : suit_i + 1], cand_rud
                            )
                    rud_masked = np.where(sash_cand, cand_rud, neg_inf)
                    best_sash = np.argmax(rud_masked, axis=-1).astype(np.int32)
                    best_rud_val = rud_masked[rows, best_sash]
                    take_sash = oo_b & (best_rud_val > np.float32(0.015))
                    if bool(np.any(take_sash)):
                        add_sash = take_sash & (cap >= 3) & (~mask[rows, best_sash])
                        if bool(np.any(add_sash)):
                            mask[rows[add_sash], best_sash[add_sash]] = True
                        in_mask_sash = take_sash & mask[rows, best_sash]
                        self._last_sashikomi_count = int(np.sum(in_mask_sash))
                        self._last_sashikomi_slot = np.where(in_mask_sash, best_sash, -1).astype(
                            np.int32
                        )

            if (
                def_frac > 0.0
                and desc_arr is not None
                and kind is not None
                and face is not None
                and deal_in_prob is not None
            ):
                di_arr = np.asarray(deal_in_prob, dtype=np.float32)
                used_now = np.sum(mask, axis=-1)
                row_def_on = (
                    has_any & (cap > used_now) & (np.max(di_arr, axis=-1) > np.float32(0.02))
                )
                if bool(np.any(row_def_on)):
                    is_disc = (
                        ((kind == _KIND_DISCARD) | (kind == _KIND_TSUMOGIRI))
                        & (face >= 0)
                        & (face < 34)
                    )
                    def_cand = ok_dedup & (~is_prior) & is_disc & row_def_on[:, None]
                    has_def = np.any(def_cand, axis=-1)
                    if bool(np.any(has_def)):
                        safe_face = np.where(is_disc, face, 0)
                        cand_di = di_arr[rows[:, None], safe_face]
                        pos_inf = np.float32(1.0e30)
                        key_di = np.where(def_cand, cand_di, pos_inf)
                        key_ns = np.where(def_cand, -score, pos_inf)
                        ord1 = np.argsort(key_ns, axis=-1, kind="stable")
                        di_by_ord1 = np.take_along_axis(key_di, ord1, axis=-1)
                        ord2 = np.argsort(di_by_ord1, axis=-1, kind="stable")
                        best_def = np.take_along_axis(ord1, ord2, axis=-1)[:, 0].astype(np.int32)
                        add_def = has_def & (~mask[rows, best_def])
                        if bool(np.any(add_def)):
                            mask[rows[add_def], best_def[add_def]] = True

            used_now = np.sum(mask, axis=-1)
            need_slot3 = has_any & (cap > used_now)
            if bool(np.any(need_slot3)):
                pi_thr = np.float32(self.cfg.shortlist_slot3_min_pi)
                rem_cand3 = ok_dedup & (~mask) & (pi_eff >= pi_thr) & need_slot3[:, None]
                has_slot3 = np.any(rem_cand3, axis=-1)
                if bool(np.any(has_slot3)):
                    s3_key = np.where(rem_cand3, -score, np.float32(1.0e30))
                    slot3_idx = np.argmin(s3_key, axis=-1).astype(np.int32)
                    mask[rows[has_slot3], slot3_idx[has_slot3]] = True
            return mask

        # Fixed shortlist_m path (used when --no-dynamic-shortlist-m or shortlist_m <= 2).
        # Weapon 2: Oorasu Sashikomi shortlist slot (non-4th hero_rank <= 3 and ron_util_delta > 0.015).
        if (
            self.cfg.enable_sashikomi_shortlist
            and m >= 2
            and desc_arr is not None
            and kind is not None
            and face is not None
            and red is not None
            and ron_util_delta is not None
            and is_oorasu is not None
        ):
            not_4th = (
                np.ones((g_sz,), dtype=np.bool_)
                if hero_rank is None
                else (np.asarray(hero_rank, dtype=np.int32) <= 3)
            )
            oo_b = np.asarray(is_oorasu, dtype=np.bool_) & not_4th & has_any & (cap >= 2)
            if bool(np.any(oo_b)):
                rud_arr = np.asarray(ron_util_delta, dtype=np.float32)
                rud_r5 = (
                    None
                    if ron_util_delta_red5 is None
                    else np.asarray(ron_util_delta_red5, dtype=np.float32)
                )
                is_disc_s = (
                    ((kind == _KIND_DISCARD) | (kind == _KIND_TSUMOGIRI))
                    & (face >= 0)
                    & (face < 34)
                )
                sash_cand = ok_dedup & (~mask) & is_disc_s & oo_b[:, None]
                safe_f = np.where(is_disc_s, face, 0)
                cand_rud = rud_arr[rows[:, None], safe_f]
                if rud_r5 is not None:
                    for suit_i, f5 in enumerate((4, 13, 22)):
                        is_r5_slot = is_disc_s & (face == f5) & (red > 0)
                        cand_rud = np.where(is_r5_slot, rud_r5[:, suit_i : suit_i + 1], cand_rud)
                rud_masked = np.where(sash_cand, cand_rud, neg_inf)
                best_sash = np.argmax(rud_masked, axis=-1)
                best_rud_val = rud_masked[rows, best_sash]
                take_sash = oo_b & (best_rud_val > np.float32(0.015))
                if bool(np.any(take_sash)):
                    mask[rows[take_sash], best_sash[take_sash]] = True
                    self._last_sashikomi_count = int(np.sum(take_sash))
                    self._last_sashikomi_slot = np.where(take_sash, best_sash, -1).astype(np.int32)

        if (
            def_frac > 0.0
            and m >= 2
            and desc_arr is not None
            and kind is not None
            and face is not None
            and deal_in_prob is not None
        ):
            di_arr = np.asarray(deal_in_prob, dtype=np.float32)
            used_now = np.sum(mask, axis=-1)
            row_def_on = has_any & (cap > used_now) & (np.max(di_arr, axis=-1) > np.float32(0.02))
            if bool(np.any(row_def_on)):
                is_disc = (
                    ((kind == _KIND_DISCARD) | (kind == _KIND_TSUMOGIRI))
                    & (face >= 0)
                    & (face < 34)
                )
                def_cand = ok_dedup & (~mask) & is_disc & row_def_on[:, None]
                safe_face = np.where(is_disc, face, 0)
                cand_di = di_arr[rows[:, None], safe_face]
                pos_inf = np.float32(1.0e30)
                key_di = np.where(def_cand, cand_di, pos_inf)
                key_ns = np.where(def_cand, -score, pos_inf)
                ord1 = np.argsort(key_ns, axis=-1, kind="stable")
                di_by_ord1 = np.take_along_axis(key_di, ord1, axis=-1)
                ord2 = np.argsort(di_by_ord1, axis=-1, kind="stable")
                def_order = np.take_along_axis(ord1, ord2, axis=-1)
                def_slots_base = max(1, round(m * def_frac))
                def_slots = np.where(row_def_on, np.minimum(cap - used_now, def_slots_base), 0)
                n_take_def = np.minimum(def_slots, np.sum(def_cand, axis=-1))
                max_def = int(np.max(n_take_def))
                if max_def > 0:
                    top_def = def_order[:, :max_def]
                    take_m = np.arange(max_def, dtype=np.int32)[None, :] < n_take_def[:, None]
                    r_idx, c_idx = np.nonzero(take_m)
                    mask[r_idx, top_def[r_idx, c_idx]] = True

        rem_cand = ok_dedup & (~mask)
        rem_need = np.maximum(0, cap - np.sum(mask, axis=-1))
        max_rem = int(np.max(rem_need))
        if max_rem > 0:
            rem_key = np.where(rem_cand, -score, np.float32(1.0e30))
            rem_order = np.argsort(rem_key, axis=-1, kind="stable")[:, :max_rem]
            n_take_rem = np.minimum(rem_need, np.sum(rem_cand, axis=-1))
            take_r = np.arange(max_rem, dtype=np.int32)[None, :] < n_take_rem[:, None]
            r_idx, c_idx = np.nonzero(take_r)
            mask[r_idx, rem_order[r_idx, c_idx]] = True
        return mask
