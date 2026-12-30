"""Vectorized CRN fork root action selection and candidate feature extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class RootSelection:
    aid_ch: np.ndarray
    aid_alt: np.ndarray
    aid_alt2: np.ndarray | None
    desc_ch: np.ndarray
    desc_alt: np.ndarray
    desc_alt2: np.ndarray | None
    valid_p: np.ndarray
    valid_alt2: np.ndarray | None
    dama_is_k0: np.ndarray
    dama_is_k1: np.ndarray
    dama_is_k2: np.ndarray | None
    cf_ch: np.ndarray | None
    cf_alt: np.ndarray | None
    cf_alt2: np.ndarray | None


def select_crn_root_actions(
    trainer: Any,
    *,
    logits0: np.ndarray,
    qvals0: np.ndarray,
    root_lcs: np.ndarray,
    aids_root: np.ndarray,
    root_desc_bk: np.ndarray,
    root_tok_p128: np.ndarray,
    root_cand_feat: np.ndarray | None,
    unif_mask_np: np.ndarray,
    P: int,
    k_br: int,
    use_prism_splits: bool,
    rng: np.random.Generator,
    ref_action_ids_np: np.ndarray | None,
) -> RootSelection:
    desc_alt2: np.ndarray | None = None
    valid_alt2: np.ndarray | None = None
    dama_is_k2: np.ndarray | None = None
    k_alt2_idx: np.ndarray | None = None
    if k_br == 3:
        (
            aid_ch,
            aid_alt,
            aid_alt2,
            desc_ch,
            desc_alt,
            desc_alt2,
            valid_p,
            valid_alt2,
            prism_forced,
            dama_is_k0,
            dama_is_k1,
            dama_is_k2,
            k_ch_idx,
            k_alt_idx,
            k_alt2_idx,
        ) = trainer._select_fork_root_actions_k3_vec(
            logits0,
            qvals0,
            root_lcs,
            aids_root,
            root_desc_bk,
            rng,
            ref_action_ids_np,
            prism_regime_splits=use_prism_splits,
            tok_pub_root=root_tok_p128,
            unif_mask=unif_mask_np[:P],
            return_dama_flags=True,
            return_slot_indices=True,
        )
    else:
        (
            aid_ch,
            aid_alt,
            desc_ch,
            desc_alt,
            valid_p,
            prism_forced,
            dama_is_k0,
            dama_is_k1,
            k_ch_idx,
            k_alt_idx,
        ) = trainer._select_fork_root_actions_vec(
            logits0,
            qvals0,
            root_lcs,
            aids_root,
            root_desc_bk,
            rng,
            ref_action_ids_np,
            prism_regime_splits=use_prism_splits,
            tok_pub_root=root_tok_p128,
            unif_mask=unif_mask_np[:P],
            return_dama_flags=True,
            return_slot_indices=True,
        )
        aid_alt2 = None
    cf_ch: np.ndarray | None = None
    cf_alt: np.ndarray | None = None
    cf_alt2: np.ndarray | None = None
    if root_cand_feat is not None:
        p_ar_f = np.arange(P, dtype=np.int32)
        has_leg_f = root_lcs > 0
        cf_ch = np.where(has_leg_f[:, None], root_cand_feat[p_ar_f, k_ch_idx], np.uint16(0)).astype(
            np.uint16
        )
        cf_alt = np.where(
            has_leg_f[:, None], root_cand_feat[p_ar_f, k_alt_idx], np.uint16(0)
        ).astype(np.uint16)
        if k_alt2_idx is not None:
            cf_alt2 = np.where(
                has_leg_f[:, None], root_cand_feat[p_ar_f, k_alt2_idx], np.uint16(0)
            ).astype(np.uint16)
    if use_prism_splits:
        n_valid_f = int(np.sum(valid_p))
        trainer._last_fork_prism_forced_frac = (
            float(np.sum(prism_forced & valid_p)) / float(n_valid_f) if n_valid_f > 0 else 0.0
        )
    else:
        trainer._last_fork_prism_forced_frac = 0.0
    return RootSelection(
        aid_ch=aid_ch,
        aid_alt=aid_alt,
        aid_alt2=aid_alt2,
        desc_ch=desc_ch,
        desc_alt=desc_alt,
        desc_alt2=desc_alt2,
        valid_p=valid_p,
        valid_alt2=valid_alt2,
        dama_is_k0=dama_is_k0,
        dama_is_k1=dama_is_k1,
        dama_is_k2=dama_is_k2,
        cf_ch=cf_ch,
        cf_alt=cf_alt,
        cf_alt2=cf_alt2,
    )
