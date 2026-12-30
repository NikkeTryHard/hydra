"""CRN counterfactual fork helpers mixin."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

from ..config import (
    PRIV_EXTRA_COLS,
    TOK_EXT_COLS_V73,
)
from .sampling_helpers import (
    _DESC_COL_DECLARE_RIICHI,
    _DESC_COL_KIND,
    _DESC_COL_PRIMARY_FACE,
    _KIND_DISCARD,
    _KIND_RIICHI_DISCARD,
    _KIND_TSUMOGIRI,
    _select_prism_bifurcation_slots,
)


class _CrnForkHelpersMixin:
    @staticmethod
    def _extract_aids_bk_np(v: dict[str, Any], lanes: np.ndarray) -> np.ndarray:
        """Vectorized `[len(lanes), 32]` external action IDs for fork root selection."""
        if "cand_action_id_bk" in v:
            return np.asarray(v["cand_action_id_bk"][lanes], dtype=np.int32)
        offs = np.asarray(v["cand_offsets"], dtype=np.int32)[lanes]
        lcs = np.asarray(v["legal_counts"], dtype=np.int32)[lanes]
        aids_flat = np.asarray(v["cand_action_id"], dtype=np.int32)
        tc_max = max(int(aids_flat.shape[0]) - 1, 0)
        slot_k = np.arange(32, dtype=np.int32)[None, :]
        valid = slot_k < lcs[:, None]
        src = np.where(valid, np.minimum(offs[:, None] + slot_k, tc_max), 0)
        return np.where(valid, aids_flat[src], -1).astype(np.int32)

    @staticmethod
    def _select_fork_root_actions_vec(
        logits0: np.ndarray,  # [P, 32] f32
        qvals0: np.ndarray,  # [P, 32] f32
        lcs_root: np.ndarray,  # [P] i32
        aids_root: np.ndarray,  # [P, 32] i32
        desc_bk_root: np.ndarray,  # [P, 32, 16] i8
        rng: np.random.Generator,
        ref_action_ids_np: np.ndarray | None,
        *,
        prism_regime_splits: bool = False,
        tok_pub_root: np.ndarray | None = None,
        unif_mask: np.ndarray | None = None,
        return_dama_flags: bool = False,
        return_slot_indices: bool = False,
    ) -> tuple[Any, ...]:
        """100% vectorized NumPy root selection (50% actor / 25% critic / 25% unif != k_ch)."""
        P = int(lcs_root.shape[0])
        p_ar = np.arange(P, dtype=np.int32)
        slot_k = np.arange(32, dtype=np.int32)[None, :]
        valid_bk = slot_k < lcs_root[:, None]

        z_m = np.where(valid_bk, logits0, -1.0e30)
        top1_a = np.argmax(z_m, axis=1).astype(np.int32)
        z_m2 = z_m.copy()
        z_m2[p_ar, top1_a] = -2.0e30
        top2_a = np.argmax(z_m2, axis=1).astype(np.int32)

        q_m = np.where(valid_bk, qvals0, -1.0e30)
        top1_q = np.argmax(q_m, axis=1).astype(np.int32)
        q_m2 = q_m.copy()
        q_m2[p_ar, top1_q] = -2.0e30
        top2_q = np.argmax(q_m2, axis=1).astype(np.int32)

        k_ch = top1_a.copy()
        if ref_action_ids_np is not None:
            ref_ids = np.asarray(ref_action_ids_np[:P], dtype=np.int32)
            match_bk = valid_bk & (aids_root == ref_ids[:, None])
            has_match = (ref_ids >= 0) & np.any(match_bk, axis=1)
            first_match = np.argmax(match_bk, axis=1).astype(np.int32)
            k_ch = np.where(has_match, first_match, k_ch)

        u_mix = rng.random(P)
        alt_a = np.where(top1_a == k_ch, top2_a, top1_a)
        alt_q = np.where(top1_q == k_ch, top2_q, top1_q)
        r_alt = (rng.random(P) * np.maximum(lcs_root - 1, 1)).astype(np.int32)
        alt_u = np.where(r_alt < k_ch, r_alt, r_alt + 1)
        k_alt_raw = np.where(u_mix < 0.50, alt_a, np.where(u_mix < 0.75, alt_q, alt_u))
        k_alt = np.where(lcs_root >= 2, k_alt_raw, k_ch)

        if prism_regime_splits:
            prism_res = _select_prism_bifurcation_slots(
                logits0,
                lcs_root,
                desc_bk_root,
                k_ch,
                k_alt,
                tok_pub_root=tok_pub_root,
                unif_mask=unif_mask,
                return_dama_flags=True,
            )
            k_ch, k_alt, forced_mask, dama_is_k0, dama_is_k1 = prism_res
        else:
            forced_mask = np.zeros((P,), dtype=np.bool_)
            dama_is_k0 = np.zeros((P,), dtype=np.bool_)
            dama_is_k1 = np.zeros((P,), dtype=np.bool_)

        has_legal = lcs_root > 0
        valid_p = (lcs_root >= 2) & (k_alt != k_ch)
        aid_ch = np.where(has_legal, aids_root[p_ar, k_ch], 0).astype(np.int32)
        aid_alt = np.where(has_legal, aids_root[p_ar, k_alt], 0).astype(np.int32)
        desc_ch = np.where(has_legal[:, None], desc_bk_root[p_ar, k_ch], np.int8(0)).astype(np.int8)
        desc_alt = np.where(has_legal[:, None], desc_bk_root[p_ar, k_alt], np.int8(0)).astype(
            np.int8
        )
        if return_dama_flags:
            res_dama: tuple[Any, ...] = (
                aid_ch,
                aid_alt,
                desc_ch,
                desc_alt,
                valid_p,
                forced_mask,
                dama_is_k0,
                dama_is_k1,
            )
            return res_dama + (k_ch, k_alt) if return_slot_indices else res_dama
        res_base: tuple[Any, ...] = (aid_ch, aid_alt, desc_ch, desc_alt, valid_p, forced_mask)
        return res_base + (k_ch, k_alt) if return_slot_indices else res_base

    @staticmethod
    def _select_fork_root_actions_k3_vec(
        logits0: np.ndarray,  # [P, 32] f32
        qvals0: np.ndarray,  # [P, 32] f32
        lcs_root: np.ndarray,  # [P] i32
        aids_root: np.ndarray,  # [P, 32] i32
        desc_bk_root: np.ndarray,  # [P, 32, 16] i8
        rng: np.random.Generator,
        ref_action_ids_np: np.ndarray | None,
        *,
        prism_regime_splits: bool = False,
        tok_pub_root: np.ndarray | None = None,
        unif_mask: np.ndarray | None = None,
        return_dama_flags: bool = False,
        return_slot_indices: bool = False,
    ) -> tuple[Any, ...]:
        """Vectorized 3-action Triangle K=3 root selection: distinct (a_0, a_1, a_2) when lc >= 3.

        - a_0: executed rollout action (fallback actor top-1)
        - a_1: actor top-2 or critic top-1 != a_0
        - a_2: distinct critic top or uniform alt != {a_0, a_1} (if lc == 2: a_2 = a_1, valid_alt2 = False)
        """
        P = int(lcs_root.shape[0])
        p_ar = np.arange(P, dtype=np.int32)
        slot_k = np.arange(32, dtype=np.int32)[None, :]
        valid_bk = slot_k < lcs_root[:, None]

        z_m = np.where(valid_bk, logits0, -1.0e30)
        q_m = np.where(valid_bk, qvals0, -1.0e30)
        top1_a = np.argmax(z_m, axis=1).astype(np.int32)

        k_0 = top1_a.copy()
        if ref_action_ids_np is not None:
            ref_ids = np.asarray(ref_action_ids_np[:P], dtype=np.int32)
            match_bk = valid_bk & (aids_root == ref_ids[:, None])
            has_match = (ref_ids >= 0) & np.any(match_bk, axis=1)
            first_match = np.argmax(match_bk, axis=1).astype(np.int32)
            k_0 = np.where(has_match, first_match, k_0)

        # a_1 != a_0: actor top-1/top-2 (50%) or critic top-1/top-2 (50%) excluding k_0
        z_no0 = z_m.copy()
        z_no0[p_ar, k_0] = -2.0e30
        best_a_no0 = np.argmax(z_no0, axis=1).astype(np.int32)

        q_no0 = q_m.copy()
        q_no0[p_ar, k_0] = -2.0e30
        best_q_no0 = np.argmax(q_no0, axis=1).astype(np.int32)

        k_1_raw = np.where(rng.random(P) < 0.50, best_a_no0, best_q_no0)
        k_1 = np.where(lcs_root >= 2, k_1_raw, k_0)

        if prism_regime_splits:
            prism_res = _select_prism_bifurcation_slots(
                logits0,
                lcs_root,
                desc_bk_root,
                k_0,
                k_1,
                tok_pub_root=tok_pub_root,
                unif_mask=unif_mask,
                return_dama_flags=True,
            )
            k_0, k_1, forced_mask, dama_is_k0, dama_is_k1 = prism_res
        else:
            forced_mask = np.zeros((P,), dtype=np.bool_)
            dama_is_k0 = np.zeros((P,), dtype=np.bool_)
            dama_is_k1 = np.zeros((P,), dtype=np.bool_)

        # a_2 != {a_0, a_1}: distinct critic top (50%) or uniform distinct alt (50%) when lc >= 3
        q_no01 = q_m.copy()
        q_no01[p_ar, k_0] = -2.0e30
        q_no01[p_ar, k_1] = -2.0e30
        best_q_no01 = np.argmax(q_no01, axis=1).astype(np.int32)

        lo01 = np.minimum(k_0, k_1)
        hi01 = np.maximum(k_0, k_1)
        r2 = (rng.random(P) * np.maximum(lcs_root - 2, 1)).astype(np.int32)
        u2 = np.where(r2 >= lo01, r2 + 1, r2)
        u2 = np.where(u2 >= hi01, u2 + 1, u2)
        k_2_raw = np.where(rng.random(P) < 0.50, best_q_no01, u2)
        k_2 = np.where(lcs_root >= 3, k_2_raw, k_1)

        has_legal = lcs_root > 0
        valid_p = (lcs_root >= 2) & (k_1 != k_0)
        valid_alt2 = valid_p & (lcs_root >= 3) & (k_2 != k_0) & (k_2 != k_1)
        # Algo-BUG-3 Triangle K=3: mark branch 2 `dama_lane=True` whenever branch 0/1 has a
        # Regime-2 Dama fork AND branch 2 is also a yaku-valid tenpai-preserving Dama discard.
        dama_is_k2 = np.zeros((P,), dtype=np.bool_)
        has_r2_dama = (dama_is_k0 | dama_is_k1) & valid_alt2
        if bool(np.any(has_r2_dama)):
            kind_all = desc_bk_root[:, :, _DESC_COL_KIND].astype(np.int32)
            face_all = desc_bk_root[:, :, _DESC_COL_PRIMARY_FACE].astype(np.int32)
            decl_all = desc_bk_root[:, :, _DESC_COL_DECLARE_RIICHI].astype(np.int32)
            is_rii_all = valid_bk & ((kind_all == _KIND_RIICHI_DISCARD) | (decl_all > 0))
            k2_kind = kind_all[p_ar, k_2]
            k2_face = face_all[p_ar, k_2]
            k2_decl = decl_all[p_ar, k_2]
            k2_matches_rii = np.any(
                is_rii_all & (face_all >= 0) & (face_all == k2_face[:, None]), axis=1
            )
            if (
                tok_pub_root is not None
                and tok_pub_root.ndim == 3
                and tok_pub_root.shape[-1] >= 113
            ):
                if tok_pub_root.dtype == np.uint16:
                    dy_34 = (
                        np.asarray(tok_pub_root[:, :34, 112], dtype=np.uint32) << np.uint32(16)
                    ).view(np.float32)
                else:
                    dy_34 = np.asarray(tok_pub_root[:, :34, 112], dtype=np.float32)
                k2_yaku_ok = (
                    (k2_face >= 0) & (k2_face < 34) & (dy_34[p_ar, np.clip(k2_face, 0, 33)] >= 0.5)
                )
            else:
                k2_yaku_ok = np.ones((P,), dtype=np.bool_)
            dama_is_k2 = (
                has_r2_dama
                & ((k2_kind == _KIND_DISCARD) | (k2_kind == _KIND_TSUMOGIRI))
                & (k2_decl == 0)
                & k2_matches_rii
                & k2_yaku_ok
            ).astype(np.bool_)
        aid_0 = np.where(has_legal, aids_root[p_ar, k_0], 0).astype(np.int32)
        aid_1 = np.where(has_legal, aids_root[p_ar, k_1], 0).astype(np.int32)
        aid_2 = np.where(has_legal, aids_root[p_ar, k_2], 0).astype(np.int32)
        desc_0 = np.where(has_legal[:, None], desc_bk_root[p_ar, k_0], np.int8(0)).astype(np.int8)
        desc_1 = np.where(has_legal[:, None], desc_bk_root[p_ar, k_1], np.int8(0)).astype(np.int8)
        desc_2 = np.where(has_legal[:, None], desc_bk_root[p_ar, k_2], np.int8(0)).astype(np.int8)
        if return_dama_flags:
            res_k3_dama: tuple[Any, ...] = (
                aid_0,
                aid_1,
                aid_2,
                desc_0,
                desc_1,
                desc_2,
                valid_p,
                valid_alt2,
                forced_mask,
                dama_is_k0,
                dama_is_k1,
                dama_is_k2,
            )
            return res_k3_dama + (k_0, k_1, k_2) if return_slot_indices else res_k3_dama
        res_k3: tuple[Any, ...] = (
            aid_0,
            aid_1,
            aid_2,
            desc_0,
            desc_1,
            desc_2,
            valid_p,
            valid_alt2,
            forced_mask,
        )
        return res_k3 + (k_0, k_1, k_2) if return_slot_indices else res_k3

    def _get_imag_pad_bufs(self) -> tuple[np.ndarray, ...]:
        """Fixed-shape `[chunk_b, ...]` host tail-padding scratch buffers (0 recompiles across gens)."""
        if self._imag_pad_bufs is None:
            cb = self._imag_chunk_b
            base: tuple[np.ndarray, ...] = (
                np.zeros((cb, 39, 128), dtype=np.uint16),
                np.zeros((cb, 39, PRIV_EXTRA_COLS), dtype=np.uint16),
                np.zeros((cb, self._max_events), dtype=np.uint32),
                np.zeros((cb,), dtype=np.int32),
                np.zeros((cb,), dtype=np.int32),
            )
            self._imag_pad_bufs = (
                base + (np.zeros((cb, 39, TOK_EXT_COLS_V73), dtype=np.uint16),)
                if self._has_tok_ext
                else base
            )
        return self._imag_pad_bufs

    def _get_zero_ch20_d(self) -> jax.Array:
        """Cached all-zero `[C, T, Bc, 4]` device buffer for zero-kyoku VR-2 gens (0 H2D, 0 recompiles)."""
        if self._zero_ch20_d is None:
            rl_cfg = self.rl_cfg
            self._zero_ch20_d = jax.device_put(
                np.zeros(
                    (rl_cfg.num_cohorts, rl_cfg.horizon, rl_cfg.batch_per_cohort, 4),
                    dtype=np.float32,
                ),
                self._sharding,
            )
        return self._zero_ch20_d
