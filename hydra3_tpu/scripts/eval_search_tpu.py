"""Design-C 2-Stage Mega-Batched TPU Search Evaluator CLI (Phase 4C / P1-25).

Evaluates Hydra3 v7.2 Hero across `--search-mode {0ply,stage1_privq,design_c_2stage}`
against Mortal-0308 (FP32), Epsilon-Prism v760 (TF32), Hydra 7.1.1 (BF16), or Hydra 7.2
(BF16) natively on TPU v6e-1 while recording all mandatory P1-25 search telemetry fields:
`riichi_invalid_worlds`, `agari_cert_applied`, `bayes_ess_ratio`, `jensen_gap`,
`hard_turn_rate`, `tier1_resolve_rate`, and `search_override_rate`.
"""

from __future__ import annotations

import argparse
import functools
import math
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

SearchMode = Literal["0ply", "stage1_privq", "design_c_2stage"]
_ORPHAN_FACES: tuple[int, ...] = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)
_DESC_COL_KIND: int = 1
_DESC_COL_PRIMARY_FACE: int = 3
_KIND_DISCARD: int = 1
_KIND_TSUMOGIRI: int = 2
_DEFENSIVE_WORLD_TEMP: float = 1.35
_DEFENSIVE_WAIT_TEMP: float = 1.15
_FURITEN_RIICHI_LL_PENALTY: float = -2.5


def _tok_to_f32_np(tok: np.ndarray) -> np.ndarray:
    """Decode uint16-bitcast BF16 (or float) public tokens to float32 on host."""
    arr = np.asarray(tok)
    if arr.dtype == np.uint16:
        return (arr.astype(np.uint32) << 16).view(np.float32)
    return arr.astype(np.float32)


def _extract_genbutsu_np(tok_pub_128: np.ndarray) -> np.ndarray:
    """Extract strictly public `[B, 3, 34]` bool genbutsu mask from v7.2 public tokens."""
    tok_f = _tok_to_f32_np(tok_pub_128)
    gb_base = np.stack([tok_f[:, 0:34, 28], tok_f[:, 0:34, 34], tok_f[:, 0:34, 40]], axis=1) > 0.5
    gb_pass = np.swapaxes(tok_f[:, 0:34, 96:99], 1, 2) > 0.5
    return gb_base | gb_pass


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float32), -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-xc))).astype(np.float32)


@functools.lru_cache(maxsize=65536)
def _suit_can_all_melds_9(counts: tuple[int, ...]) -> bool:
    for i, ci in enumerate(counts):
        if ci == 0:
            continue
        if ci >= 3:
            nxt = counts[:i] + (ci - 3,) + counts[i + 1 :]
            if _suit_can_all_melds_9(nxt):
                return True
        if i <= 6 and counts[i + 1] > 0 and counts[i + 2] > 0:
            nxt = counts[:i] + (ci - 1, counts[i + 1] - 1, counts[i + 2] - 1) + counts[i + 3 :]
            if _suit_can_all_melds_9(nxt):
                return True
        return False
    return True


@functools.lru_cache(maxsize=65536)
def _suit_can_meld_9(counts: tuple[int, ...]) -> tuple[bool, bool]:
    rem = sum(counts) % 3
    if rem == 1:
        return False, False
    if rem == 0:
        return _suit_can_all_melds_9(counts), False
    for i, ci in enumerate(counts):
        if ci >= 2:
            nxt = counts[:i] + (ci - 2,) + counts[i + 1 :]
            if _suit_can_all_melds_9(nxt):
                return False, True
    return False, False


def _is_agari_34(c: list[int], meld_count: int) -> bool:
    h_bad = False
    h_pairs = 0
    for f in range(27, 34):
        cf = c[f]
        if cf == 2:
            h_pairs += 1
        elif cf not in (0, 3):
            h_bad = True
            break
    if not h_bad and h_pairs <= 1:
        m0, p0 = _suit_can_meld_9(tuple(c[0:9]))
        m1, p1 = _suit_can_meld_9(tuple(c[9:18]))
        m2, p2 = _suit_can_meld_9(tuple(c[18:27]))
        if (h_pairs == 1 and m0 and m1 and m2) or (
            h_pairs == 0 and ((p0 and m1 and m2) or (m0 and p1 and m2) or (m0 and m1 and p2))
        ):
            return True
    if meld_count == 0:
        if sum(1 for x in c if x == 2) == 7:
            return True
        if sum(c[f] for f in _ORPHAN_FACES) == 14 and all(c[f] >= 1 for f in _ORPHAN_FACES):
            return True
    return False


def _hand_wait_mask_34(hand37: np.ndarray) -> int:
    """Exact 34-bit formal tenpai wait mask for a 37-face concealed hand (karaten-excluded)."""
    c = [int(hand37[f]) for f in range(34)]
    c[4] += int(hand37[34])
    c[13] += int(hand37[35])
    c[22] += int(hand37[36])
    tot = sum(c)
    if tot not in (1, 4, 7, 10, 13):
        return 0
    mc = (13 - tot) // 3
    koku_cand = mc == 0 and sum(c[f] for f in _ORPHAN_FACES) == 13
    wmask = 0
    for f in range(34):
        if c[f] >= 4:
            continue
        if not koku_cand:
            if f < 27:
                s0 = (f // 9) * 9
                lo, hi = max(s0, f - 2), min(s0 + 8, f + 2)
                if not any(c[j] > 0 for j in range(lo, hi + 1)):
                    continue
            elif c[f] == 0:
                continue
        c[f] += 1
        if _is_agari_34(c, mc):
            wmask |= 1 << f
        c[f] -= 1
    return wmask


def _apply_riichi_checks_to_worlds(
    w_u8: np.ndarray,
    wv_u8: np.ndarray,
    ll_k: np.ndarray,
    riichi_mask: int,
    genbutsu_3x34: np.ndarray | None,
    *,
    check_tenpai: bool,
) -> None:
    """Validate Riichi tenpai (`world_valid`) and apply furiten-only Residual Bayes penalty."""
    if riichi_mask == 0:
        return
    gb_bits = [0, 0, 0]
    if genbutsu_3x34 is not None:
        for z in range(3):
            mask_z = 0
            for f in np.flatnonzero(genbutsu_3x34[z]):
                mask_z |= 1 << int(f)
            gb_bits[z] = mask_z
    for kw in range(int(w_u8.shape[0])):
        if wv_u8[kw] == 0:
            continue
        for z in range(3):
            if ((riichi_mask >> z) & 1) == 0:
                continue
            wm = _hand_wait_mask_34(w_u8[kw, z])
            if check_tenpai and wm == 0:
                wv_u8[kw] = 0
                ll_k[kw] = 0.0
                break
            if wm != 0 and genbutsu_3x34 is not None and (wm & ~gb_bits[z]) == 0:
                ll_k[kw] += _FURITEN_RIICHI_LL_PENALTY


def _compute_b1_residual_bayes_ll(
    w_u8: np.ndarray,
    wv_u8: np.ndarray,
    b1_probs: np.ndarray | None,
    zone_sz: np.ndarray,
    *,
    def_count: int,
    def_temp: float,
    riichi_mask: int,
    genbutsu_3x34: np.ndarray | None,
) -> np.ndarray:
    """Lightweight public Residual Bayes `log_lik_delta [K]` for Actor B1/B2 worlds."""
    k_w = int(w_u8.shape[0])
    ll = np.zeros((k_w,), dtype=np.float32)
    valid = wv_u8 > 0
    if not bool(np.any(valid)):
        return ll
    if b1_probs is not None:
        rc = np.maximum(np.asarray(zone_sz, dtype=np.float32), 1.0)[:, None]
        log_b1 = np.log(np.maximum(np.asarray(b1_probs, dtype=np.float32) / rc, 1.0e-5))
        s_b1 = np.einsum("kzt,zt->k", w_u8.astype(np.float32), log_b1)
        k_main = max(0, k_w - max(0, int(def_count)))
        main_v = valid.copy()
        main_v[k_main:] = False
        ref_v = main_v if bool(np.any(main_v)) else valid
        ref_mean = float(np.mean(s_b1[ref_v]))
        if def_count > 0 and k_main < k_w and def_temp > 1.0:
            inv_gap = 1.0 - (1.0 / float(def_temp))
            ll[k_main:] += inv_gap * (s_b1[k_main:] - ref_mean)
        if riichi_mask != 0:
            # Post-SWAR-repair B1 consistency reweighting on Riichi-repaired worlds.
            ll += 0.25 * (s_b1 - float(np.mean(s_b1[valid])))
    _apply_riichi_checks_to_worlds(w_u8, wv_u8, ll, riichi_mask, genbutsu_3x34, check_tenpai=False)
    ll = np.where(wv_u8 > 0, np.clip(ll, -12.0, 12.0), 0.0).astype(np.float32)
    return ll


_OPP_TYPE_TO_EXT: dict[str, str] = {
    "mortal0308": "mortal0308",
    "epsilon760": "epsilon760",
    "hydra711": "v71",
    "v71": "v71",
    "v72": "v72",
}


@dataclass(frozen=True)
class SearchEvalConfig:
    """Configuration for Design-C 2-stage mega-batched TPU search evaluation."""

    search_mode: SearchMode = "design_c_2stage"
    cand_ckpt: str = ""
    cand_arch: str = "14m"
    privq_ckpt: str = ""
    privq_arch: str = ""
    bnet_ckpt: str = ""
    vgrp_ckpt: str = ""
    opp_type: str = "mortal0308"
    opp_ckpt: str = ""
    opp_arch: str = "14m"
    opp_prec: str = "auto"
    opp_fp32: bool = False
    tables_dir: str = "mahcu/assets"
    games: int = 8192
    cohort_batch: int = 1024
    seed: int = 91000
    bidirectional: bool = True
    indep_dir_seeds: bool = True
    use_aivat: bool = True
    utility_mode: str = "arena"
    uma_lambda: float = 8.5
    k_worlds: int = 32
    shortlist_m: int = 4
    rollout_depth: int = 6
    wave_size: int = 512
    tau: float = 0.03
    oorasu_tau: float = 0.015
    beta_mag: float = 0.002
    margin_thr: float = 1.40
    margin_delta: float = 0.035
    target_ess_ratio: float = 0.45
    opd_defensive_anchor_frac: float = 0.15
    apply_cert_bottom_0ply: bool = True
    obscuro_topk: int = 0
    obscuro_min_prob: float = 0.05
    kernel_backend: str = "tier2"
    num_threads: int = 0
    max_ticks: int = 0
    json_out: str = ""
    dump_replays_out: str = ""
    dump_replays_games: int = 0
    profile_xprof_dir: str = ""

    @classmethod
    def from_namespace(cls, args: argparse.Namespace) -> SearchEvalConfig:
        return cls(**{f.name: getattr(args, f.name) for f in fields(cls) if hasattr(args, f.name)})

    def ext_opp_type(self) -> str:
        key = str(self.opp_type).strip().lower()
        if key not in _OPP_TYPE_TO_EXT:
            raise ValueError(f"Unsupported opp_type={self.opp_type!r}")
        return _OPP_TYPE_TO_EXT[key]

    def resolved_privq_arch(self) -> str:
        return str(self.privq_arch).strip() or str(self.cand_arch)

    def validate(self) -> None:
        if self.search_mode not in ("0ply", "stage1_privq", "design_c_2stage"):
            raise ValueError(f"Unsupported search_mode={self.search_mode!r}")
        if not self.cand_ckpt or (self.search_mode != "0ply" and not self.privq_ckpt):
            raise ValueError("--cand-ckpt (and --privq-ckpt when searching) required")
        self.ext_opp_type()
        if int(self.games) <= 0 or int(self.k_worlds) <= 0:
            raise ValueError("games and k_worlds must be positive")
        if int(self.wave_size) < int(self.k_worlds) or (int(self.wave_size) % int(self.k_worlds)):
            raise ValueError(f"wave_size={self.wave_size} must be divisible by {self.k_worlds}")
        if not (1 <= int(self.shortlist_m) <= 32) or int(self.rollout_depth) < 0:
            raise ValueError("shortlist_m must be in 1..32 and rollout_depth >= 0")
        if float(self.tau) < 0.0 or float(self.beta_mag) < 0.0:
            raise ValueError("tau and beta_mag must be non-negative")
        if not (0.0 <= float(self.opd_defensive_anchor_frac) < 1.0):
            raise ValueError("opd_defensive_anchor_frac must be in [0.0, 1.0)")
        if int(self.obscuro_topk) < 0 or not (0.0 <= float(self.obscuro_min_prob) <= 1.0):
            raise ValueError("obscuro_topk must be >= 0 and obscuro_min_prob in [0.0, 1.0]")
        if int(self.dump_replays_games) < 0:
            raise ValueError("dump_replays_games must be >= 0 (0=disabled)")


@dataclass
class SearchTelemetryAccumulator:
    """Running P1-25 telemetry accumulator for Design-C 2-stage TPU search."""

    decision_turns: int = 0
    hard_turns: int = 0
    tier1_resolved_turns: int = 0
    stage2_turns: int = 0
    searched_turns: int = 0
    search_overrides: int = 0
    riichi_invalid_worlds: int = 0
    total_worlds_sampled: int = 0
    agari_cert_applied: int = 0
    bayes_ess_ratio_sum: float = 0.0
    jensen_gap_sum: float = 0.0
    purif_gamma_sum: float = 0.0

    def record_stage0(self, *, lc_ge2_count: int, hard_count: int, cert_count: int = 0) -> None:
        self.decision_turns += int(lc_ge2_count)
        self.hard_turns += int(hard_count)
        self.agari_cert_applied += int(cert_count)

    def record_search_batch(self, **counts: float) -> None:
        for attr, key in (
            ("searched_turns", "n_searched"),
            ("tier1_resolved_turns", "n_tier1_resolved"),
            ("stage2_turns", "n_stage2"),
            ("search_overrides", "n_overrides"),
            ("riichi_invalid_worlds", "n_riichi_invalid"),
            ("total_worlds_sampled", "n_worlds_total"),
            ("agari_cert_applied", "n_cert_applied"),
        ):
            setattr(self, attr, getattr(self, attr) + int(counts.get(key, 0)))
        self.bayes_ess_ratio_sum += float(counts["ess_ratio_sum"])
        self.jensen_gap_sum += float(counts["jensen_gap_sum"])
        self.purif_gamma_sum += float(counts["purif_gamma_sum"])

    def to_dict(self) -> dict[str, Any]:
        """Emit all mandatory P1-25 search telemetry fields for ClearML/JSON logging."""
        n_s, w_tot = float(self.searched_turns), float(self.total_worlds_sampled)
        d_t, h_t = float(self.decision_turns), float(self.hard_turns)
        return {
            "riichi_invalid_worlds": int(self.riichi_invalid_worlds),
            "riichi_invalid_world_rate": self.riichi_invalid_worlds / w_tot if w_tot > 0 else 0.0,
            "agari_cert_applied": int(self.agari_cert_applied),
            "bayes_ess_ratio": self.bayes_ess_ratio_sum / n_s if n_s > 0.0 else 1.0,
            "jensen_gap": self.jensen_gap_sum / n_s if n_s > 0.0 else 0.0,
            "hard_turn_rate": h_t / d_t if d_t > 0 else 0.0,
            "tier1_resolve_rate": self.tier1_resolved_turns / h_t if h_t > 0 else 1.0,
            "search_override_rate": self.search_overrides / n_s if n_s > 0.0 else 0.0,
            "search_purif_gamma": self.purif_gamma_sum / n_s if n_s > 0.0 else 1.0,
            "search_decision_turns": int(self.decision_turns),
            "search_hard_turns": int(self.hard_turns),
            "search_tier1_resolved_turns": int(self.tier1_resolved_turns),
            "search_stage2_turns": int(self.stage2_turns),
            "search_total_worlds_sampled": int(self.total_worlds_sampled),
        }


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


class DesignCSearchCoordinator:
    """Mega-batched 2-stage TPU search coordinator wiring Stages 0, 1, and 2."""

    def __init__(
        self,
        cfg: SearchEvalConfig,
        *,
        actor_forward_fn: Callable[..., dict[str, Any]],
        stage1_privq_fn: Callable[..., Any] | None = None,
        privq_params: Any = None,
        search_pool: BeliefSearchPool | None = None,
        vgrp_oracle: Any | None = None,
    ) -> None:
        cfg.validate()
        self.cfg = cfg
        self.actor_forward_fn = actor_forward_fn
        self.stage1_privq_fn = stage1_privq_fn
        self.privq_params = privq_params
        self.search_pool = search_pool
        self.vgrp_oracle = vgrp_oracle
        self.telemetry = SearchTelemetryAccumulator()
        self.record_debug_meta: bool = False
        self.last_batch_debug: dict[str, np.ndarray] | None = None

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
    ) -> np.ndarray:
        """Select top-`m` Stage-2 shortlist per root (prior_best + defensive anchor + top Q)."""
        g_sz, k_max = q0.shape
        m, tau = int(self.cfg.shortlist_m), float(self.cfg.tau)
        def_frac = float(self.cfg.opd_defensive_anchor_frac)
        mask = np.zeros((g_sz, k_max), dtype=np.bool_)
        for i in range(g_sz):
            lc = int(lcs[i])
            if lc <= 0:
                continue
            valid = np.arange(k_max) < lc
            ok = valid & (~cb[i]) if np.any(valid & (~cb[i])) else valid
            lg = np.where(ok, lg_arr[i], -1.0e30)
            mx = float(np.max(lg))
            log_pi = lg - (mx + float(np.log(np.sum(np.exp(np.maximum(lg - mx, -80.0))))))
            score = np.where(ok, q0[i] + tau * log_pi, -1.0e30)
            cap = min(m, int(np.sum(ok)))
            picks = [int(np.argmax(lg))]
            if (
                def_frac > 0.0
                and cap >= 2
                and desc_arr is not None
                and deal_in_prob is not None
                and float(np.max(deal_in_prob[i])) > 0.02
            ):
                def_slots = min(cap - 1, max(1, round(m * def_frac)))
                def_cands: list[tuple[float, float, int]] = []
                for a_idx in range(lc):
                    if not ok[a_idx] or a_idx in picks:
                        continue
                    kind_a = int(desc_arr[i, a_idx, _DESC_COL_KIND])
                    face_a = int(desc_arr[i, a_idx, _DESC_COL_PRIMARY_FACE])
                    if kind_a in (_KIND_DISCARD, _KIND_TSUMOGIRI) and 0 <= face_a < 34:
                        def_cands.append(
                            (float(deal_in_prob[i, face_a]), -float(score[a_idx]), a_idx)
                        )
                def_cands.sort()
                for _, _, a_idx in def_cands[:def_slots]:
                    if len(picks) >= cap:
                        break
                    picks.append(a_idx)
            for idx in np.argsort(-score):
                if len(picks) >= cap:
                    break
                if ok[int(idx)] and int(idx) not in picks:
                    picks.append(int(idx))
            mask[i, picks] = True
        return mask

    def select_actions(
        self,
        tok_pub_128: np.ndarray,
        events_u32: np.ndarray,
        event_lens: np.ndarray,
        desc_bk: np.ndarray,
        legal_counts: np.ndarray,
        game_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Select Hero action indices `[B]` int32 across Stage 0 -> Stage 1 -> Stage 2."""
        import jax.numpy as jnp
        from hydra3_tpu.search_opd_tpu import (
            compute_ess_bayes_weights,
            compute_hard_turn_mask,
            compute_purified_search_target,
            extract_public_turn_flags,
            purify_hard_topk_support,
            select_stage2_escalation,
        )

        bsz = int(tok_pub_128.shape[0])
        g_idx = (
            np.arange(bsz, dtype=np.int32)
            if game_indices is None
            else np.asarray(game_indices, dtype=np.int32)
        )
        a_out = self.actor_forward_fn(tok_pub_128, events_u32, event_lens, desc_bk, legal_counts)
        lg_j = jnp.asarray(a_out["action_logits"], dtype=jnp.float32)
        lc_j = jnp.asarray(legal_counts, dtype=jnp.int32)
        desc_j, tok_j = jnp.asarray(desc_bk, dtype=jnp.int8), jnp.asarray(tok_pub_128)

        flags = extract_public_turn_flags(desc_j, lc_j, tok_j)
        hard_np = np.asarray(
            compute_hard_turn_mask(
                lg_j, lc_j, desc_j, tok_j, margin_thr=float(self.cfg.margin_thr)
            ),
            dtype=np.bool_,
        )
        lg_np = np.asarray(lg_j, dtype=np.float32)
        cb_np = np.asarray(flags.cert_bottom_mask, dtype=np.bool_)
        ct_np = np.asarray(flags.cert_top_mask, dtype=np.bool_)
        rii_np = np.asarray(flags.is_riichi_node, dtype=np.bool_)
        oo_np = np.asarray(flags.is_oorasu, dtype=np.bool_)
        lc_np = np.asarray(legal_counts, dtype=np.int32)

        valid_np = np.arange(lg_np.shape[-1], dtype=np.int32)[None, :] < lc_np[:, None]
        raw_prior = np.argmax(np.where(valid_np, lg_np, -1.0e30), axis=-1).astype(np.int32)
        safe_ok = np.where(
            np.any(valid_np & (~cb_np), axis=-1, keepdims=True), valid_np & (~cb_np), valid_np
        )
        safe_prior = np.argmax(np.where(safe_ok, lg_np, -1.0e30), axis=-1).astype(np.int32)
        has_ct = np.any(ct_np, axis=-1)
        ct_act = np.argmax(ct_np.astype(np.int32), axis=-1).astype(np.int32)
        chosen = np.where(has_ct, ct_act, safe_prior).astype(np.int32)

        if self.cfg.search_mode == "0ply":
            if not self.cfg.apply_cert_bottom_0ply:
                self.telemetry.record_stage0(
                    lc_ge2_count=int(np.sum(lc_np >= 2)), hard_count=0, cert_count=0
                )
                if self.record_debug_meta:
                    self.last_batch_debug = {
                        "logits": lg_np,
                        "base_action": raw_prior,
                        "search_action": raw_prior,
                        "hard_turn": np.zeros((bsz,), dtype=np.bool_),
                        "stage2_used": np.zeros((bsz,), dtype=np.bool_),
                    }
                return raw_prior
            cert_fired = (np.any(cb_np, axis=-1) | has_ct) & (chosen != raw_prior)
            self.telemetry.record_stage0(
                lc_ge2_count=int(np.sum(lc_np >= 2)),
                hard_count=0,
                cert_count=int(np.sum(cert_fired)),
            )
            if self.record_debug_meta:
                self.last_batch_debug = {
                    "logits": lg_np,
                    "base_action": raw_prior,
                    "search_action": chosen,
                    "hard_turn": np.zeros((bsz,), dtype=np.bool_),
                    "stage2_used": np.zeros((bsz,), dtype=np.bool_),
                }
            return chosen

        if self.stage1_privq_fn is None or self.search_pool is None:
            raise RuntimeError(
                f"search_mode={self.cfg.search_mode!r} requires stage1_privq_fn and search_pool"
            )

        hard_ids = np.flatnonzero(hard_np)
        self.telemetry.record_stage0(
            lc_ge2_count=int(np.sum(lc_np >= 2)),
            hard_count=int(hard_ids.size),
            cert_count=int(np.sum((~hard_np) & (np.any(cb_np, axis=-1) | has_ct))),
        )
        if hard_ids.size == 0:
            if self.record_debug_meta:
                self.last_batch_debug = {
                    "logits": lg_np,
                    "base_action": raw_prior,
                    "search_action": chosen,
                    "hard_turn": hard_np,
                    "stage2_used": np.zeros((bsz,), dtype=np.bool_),
                }
            return chosen

        stage2_used_np = np.zeros((bsz,), dtype=np.bool_) if self.record_debug_meta else None

        k_w = int(self.cfg.k_worlds)
        g_wave = max(1, int(self.cfg.wave_size) // k_w)
        def_count = (
            max(0, min(k_w - 1, round(k_w * float(self.cfg.opd_defensive_anchor_frac))))
            if k_w >= 2
            else 0
        )
        obscuro_k = int(self.cfg.obscuro_topk)
        obscuro_min_p = float(self.cfg.obscuro_min_prob)
        b1_all = a_out.get("b1_probs")
        b2w_logits_all = a_out.get("b2_wait_logits")
        b2w_probs_all = a_out.get("b2_wait_probs")
        b2d_all = a_out.get("b2_danger_logits")
        enc_all = a_out.get("encoded")
        b1_np = None if b1_all is None else np.asarray(b1_all)
        b2w_l_np = None if b2w_logits_all is None else np.asarray(b2w_logits_all)
        b2w_p_np = None if b2w_probs_all is None else np.asarray(b2w_probs_all)
        b2d_np = None if b2d_all is None else np.asarray(b2d_all)
        for start in range(0, int(hard_ids.size), g_wave):
            chunk = hard_ids[start : start + g_wave]
            n_real = int(chunk.size)
            w_ids = (
                np.concatenate([chunk, np.repeat(chunk[-1:], g_wave - n_real)])
                if n_real < g_wave
                else chunk
            )
            ws = self.search_pool.sample_worlds(
                g_idx[w_ids],
                k_w,
                n_real=n_real,
                defensive_count=def_count,
                tok_pub_128=tok_pub_128[w_ids],
                encoded=None if enc_all is None else enc_all[w_ids],
                b1_probs=None if b1_np is None else b1_np[w_ids],
                b2_wait_logits=None if b2w_l_np is None else b2w_l_np[w_ids],
                b2_wait_probs=None if b2w_p_np is None else b2w_p_np[w_ids],
                b2_danger_logits=None if b2d_np is None else b2d_np[w_ids],
            )
            q_priv = jnp.asarray(
                self.stage1_privq_fn(
                    self.privq_params,
                    jnp.asarray(tok_pub_128[w_ids]),
                    jnp.asarray(events_u32[w_ids], jnp.uint32),
                    jnp.asarray(event_lens[w_ids], jnp.int32),
                    jnp.asarray(desc_bk[w_ids], jnp.int8),
                    jnp.asarray(lc_np[w_ids], jnp.int32),
                    jnp.asarray(ws["priv_extra"]),
                ),
                jnp.float32,
            )[:n_real]

            w_val = np.asarray(ws["world_valid"])[:n_real]
            deal_in_raw = ws.get("deal_in_prob")
            deal_in_r = None if deal_in_raw is None else np.asarray(deal_in_raw)[:n_real]
            w_norm, ess_j, vfrac_j = compute_ess_bayes_weights(
                jnp.asarray(ws["log_lik_delta"], jnp.float32)[:n_real],
                jnp.asarray(w_val),
                float(self.cfg.target_ess_ratio),
            )
            q_bar_0 = jnp.einsum("gk,gka->ga", w_norm, q_priv)
            lg_r, lc_r, cb_r, ct_r = (
                jnp.asarray(lg_np[chunk], jnp.float32),
                jnp.asarray(lc_np[chunk], jnp.int32),
                jnp.asarray(cb_np[chunk], jnp.bool_),
                jnp.asarray(ct_np[chunk], jnp.bool_),
            )
            tau_r = jnp.asarray(
                np.where(oo_np[chunk], self.cfg.oorasu_tau, self.cfg.tau), jnp.float32
            )
            if self.cfg.search_mode == "design_c_2stage" and int(self.cfg.rollout_depth) > 0:
                esc_np = np.asarray(
                    select_stage2_escalation(
                        lg_r,
                        q_bar_0,
                        lc_r,
                        jnp.asarray(rii_np[chunk]),
                        jnp.asarray(oo_np[chunk]),
                        float(self.cfg.tau),
                        float(self.cfg.margin_delta),
                    ),
                    dtype=np.bool_,
                )
            else:
                esc_np = np.zeros((n_real,), dtype=np.bool_)
            s1 = compute_purified_search_target(
                lg_r,
                lc_r,
                q_priv,
                w_norm,
                ess_j,
                vfrac_j,
                cert_bottom_mask=cb_r,
                cert_top_mask=ct_r,
                tau_opd=tau_r,
                beta_eq=float(self.cfg.beta_mag),
                c_q=1.0,
            )
            if obscuro_k > 0:
                sig_s1 = purify_hard_topk_support(
                    s1.sigma_star, s1.q_completed, lc_r, top_k=obscuro_k, min_prob=obscuro_min_p
                )
                v_r = jnp.arange(sig_s1.shape[-1], dtype=jnp.int32)[None, :] < lc_r[:, None]
                best_c = np.array(
                    jnp.argmax(jnp.where(v_r, sig_s1, -1.0), axis=-1), dtype=np.int32, copy=True
                )
                ov_c = np.array(
                    (lc_np[chunk] >= 2) & (best_c != safe_prior[chunk]), dtype=np.bool_, copy=True
                )
            else:
                best_c = np.array(s1.best_idx, dtype=np.int32, copy=True)
                ov_c = np.array(s1.override_mask, dtype=np.bool_, copy=True)
            jen_c = np.array(s1.delta_jensen, dtype=np.float32, copy=True)
            pur_c = np.array(s1.gamma_purif, dtype=np.float32, copy=True)
            cert_c = (np.any(cb_np[chunk], axis=-1) | np.any(ct_np[chunk], axis=-1)).copy()

            esc_loc = np.flatnonzero(esc_np)
            if int(self.cfg.rollout_depth) > 0 and esc_loc.size > 0:
                esc_g = chunk[esc_loc]
                if stage2_used_np is not None:
                    stage2_used_np[esc_g] = True
                sl_m = self._build_shortlist_mask(
                    lg_np[esc_g],
                    np.asarray(q_bar_0)[esc_loc],
                    lc_np[esc_g],
                    cb_np[esc_g],
                    desc_arr=desc_bk[esc_g],
                    deal_in_prob=None if deal_in_r is None else deal_in_r[esc_loc],
                )
                r2 = self.search_pool.rollout_shortlist(
                    g_idx[esc_g],
                    sl_m,
                    k_w,
                    int(self.cfg.rollout_depth),
                    vgrp_oracle=self.vgrp_oracle,
                )
                ct_raw, q1_raw = r2.get("cert_top_mask"), r2.get("q_1ply")
                ct_s2 = (
                    ct_r[esc_loc]
                    if ct_raw is None
                    else (ct_r[esc_loc] | jnp.asarray(ct_raw, jnp.bool_))
                )
                s2 = compute_purified_search_target(
                    lg_r[esc_loc],
                    lc_r[esc_loc],
                    q_priv[esc_loc],
                    w_norm[esc_loc],
                    ess_j[esc_loc],
                    vfrac_j[esc_loc],
                    shortlist_mask=jnp.asarray(sl_m, jnp.bool_),
                    u_leaf=jnp.asarray(r2["u_leaf"], jnp.float32),
                    q_1ply=None if q1_raw is None else jnp.asarray(q1_raw, jnp.float32),
                    cert_bottom_mask=cb_r[esc_loc],
                    cert_top_mask=ct_s2,
                    tau_opd=tau_r[esc_loc],
                    beta_eq=float(self.cfg.beta_mag),
                    c_q=1.0,
                )
                if obscuro_k > 0:
                    sig_s2 = purify_hard_topk_support(
                        s2.sigma_star,
                        s2.q_completed,
                        lc_r[esc_loc],
                        top_k=obscuro_k,
                        min_prob=obscuro_min_p,
                    )
                    v_s2 = (
                        jnp.arange(sig_s2.shape[-1], dtype=jnp.int32)[None, :]
                        < lc_r[esc_loc][:, None]
                    )
                    b_s2 = np.asarray(
                        jnp.argmax(jnp.where(v_s2, sig_s2, -1.0), axis=-1), dtype=np.int32
                    )
                    best_c[esc_loc] = b_s2
                    ov_c[esc_loc] = (lc_np[esc_g] >= 2) & (b_s2 != safe_prior[esc_g])
                else:
                    best_c[esc_loc] = np.asarray(s2.best_idx, dtype=np.int32)
                    ov_c[esc_loc] = np.asarray(s2.override_mask, dtype=np.bool_)
                jen_c[esc_loc] = np.asarray(s2.delta_jensen, dtype=np.float32)
                pur_c[esc_loc] = np.asarray(s2.gamma_purif, dtype=np.float32)
                if ct_raw is not None:
                    cert_c[esc_loc] |= np.any(np.asarray(ct_raw), axis=-1)

            chosen[chunk] = best_c
            self.telemetry.record_search_batch(
                n_searched=n_real,
                n_tier1_resolved=n_real - int(esc_loc.size),
                n_stage2=int(esc_loc.size),
                n_overrides=int(np.sum(ov_c)),
                n_riichi_invalid=int(np.sum(w_val <= 0)),
                n_worlds_total=n_real * k_w,
                ess_ratio_sum=float(np.sum(np.asarray(ess_j, np.float64))),
                jensen_gap_sum=float(np.sum(jen_c.astype(np.float64))),
                purif_gamma_sum=float(np.sum(pur_c.astype(np.float64))),
                n_cert_applied=int(np.sum(cert_c)),
            )
        if self.record_debug_meta:
            assert stage2_used_np is not None
            self.last_batch_debug = {
                "logits": lg_np,
                "base_action": raw_prior,
                "search_action": chosen,
                "hard_turn": hard_np,
                "stage2_used": stage2_used_np,
            }
        return chosen


def attach_search_telemetry(
    summary: dict[str, Any], cfg: SearchEvalConfig, telemetry: SearchTelemetryAccumulator
) -> dict[str, Any]:
    """Merge P1-25 search telemetry & run metadata into a ClearML-compatible eval JSON dict."""
    t_dict = telemetry.to_dict()
    keys = (
        "k_worlds",
        "shortlist_m",
        "rollout_depth",
        "tau",
        "oorasu_tau",
        "beta_mag",
        "opd_defensive_anchor_frac",
        "apply_cert_bottom_0ply",
        "obscuro_topk",
        "obscuro_min_prob",
        "privq_ckpt",
        "bnet_ckpt",
        "vgrp_ckpt",
    )
    meta = {f"search_{k}": getattr(cfg, k) for k in keys}
    return {**summary, **t_dict, "search_mode": cfg.search_mode, **meta, "search_telemetry": t_dict}


class NativeBeliefSearchAdapter:
    """Adapter binding `_mahcu_tpu_ext.BeliefSearchPool` + `ExtEvalPool` to `DesignCSearchCoordinator`."""

    def __init__(
        self,
        mext: Any,
        eval_pool: Any,
        search_pool_cpp: Any,
        *,
        stage2_actor_fn: Callable[..., Any],
        stage2_boot_fn: Callable[..., Any],
        actor_params: Any,
        privq_boot_params: Any,
        payoff: np.ndarray,
        sharding: Any,
        s2_cap: int = 512,
        seed: int = 91000,
        bnet_sample_fn: Callable[..., Any] | None = None,
        bnet_params: Any = None,
        defensive_temp: float = _DEFENSIVE_WORLD_TEMP,
    ) -> None:
        self.mext = mext
        self.eval_pool = eval_pool
        self.sp = search_pool_cpp
        self.stage2_actor_fn = stage2_actor_fn
        self.stage2_boot_fn = stage2_boot_fn
        self.actor_params = actor_params
        self.privq_boot_params = privq_boot_params
        self.payoff = np.asarray(payoff, dtype=np.float32)
        self.sharding = sharding
        self.s2_cap = int(s2_cap)
        self.seed = int(seed)
        self.bnet_sample_fn = bnet_sample_fn
        self.bnet_params = bnet_params
        self.defensive_temp = float(defensive_temp)
        self.active_cohort: int = 0
        self._call_seq: int = 0
        self._last_worlds: dict[int, tuple[bytes, np.ndarray, np.ndarray, np.ndarray]] = {}

    def sample_worlds(
        self, game_indices: np.ndarray, k_worlds: int, **kwargs: Any
    ) -> dict[str, np.ndarray]:
        slots = np.asarray(game_indices, dtype=np.int32).reshape(-1)
        g_cnt = int(slots.size)
        n_real = max(0, min(int(kwargs.get("n_real", g_cnt)), g_cnt))
        def_count = (
            max(0, min(k_worlds - 1, int(kwargs.get("defensive_count", 0)))) if k_worlds >= 2 else 0
        )
        sb_list, act_ids_32 = self.eval_pool.get_hero_state_bytes_and_actions(
            self.active_cohort, slots
        )
        act_ids_np = np.asarray(act_ids_32, dtype=np.int32)
        b1_p = kwargs.get("b1_probs")
        b2_w_logits = kwargs.get("b2_wait_logits")
        b2_w_probs = kwargs.get("b2_wait_probs")
        tok_pub = kwargs.get("tok_pub_128")
        enc_dev = kwargs.get("encoded")
        gb_all = None if tok_pub is None else _extract_genbutsu_np(tok_pub)
        priv_out = np.zeros((g_cnt, k_worlds, 39, 16), dtype=np.uint16)
        wvalid_out = np.zeros((g_cnt, k_worlds), dtype=np.uint8)
        ll_out = np.zeros((g_cnt, k_worlds), dtype=np.float32)
        dealin_out = np.zeros((g_cnt, 34), dtype=np.float32)
        self._call_seq += 1
        base_s = (self.seed ^ (self._call_seq * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)

        use_bnet = (
            self.bnet_sample_fn is not None
            and self.bnet_params is not None
            and enc_dev is not None
            and tok_pub is not None
        )
        if use_bnet and n_real > 0:
            import jax

            row_sums = np.zeros((g_cnt, 4), dtype=np.int32)
            col_sums = np.zeros((g_cnt, 37), dtype=np.int32)
            rii_masks = np.zeros((g_cnt,), dtype=np.int32)
            sb_real: list[bytes] = []
            for i in range(n_real):
                sb = bytes(sb_list[i])
                sb_real.append(sb)
                sw0 = self.mext.sample_conserved_worlds_b1_b2(
                    self.sp, sb, K=0, seed=(base_s + i * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
                )
                row_sums[i] = np.asarray(sw0["zone_sz"], dtype=np.int32)
                col_sums[i] = np.asarray(sw0["unseen_37"], dtype=np.int32)
                rii_masks[i] = int(sw0["riichi_mask"])
            for i in range(n_real, g_cnt):
                row_sums[i] = row_sums[n_real - 1]
                col_sums[i] = col_sums[n_real - 1]

            b2w_in = (
                np.zeros((g_cnt, 3, 34), dtype=np.float32)
                if b2_w_logits is None
                else np.ascontiguousarray(b2_w_logits, dtype=np.float32)
            )
            rng_key = jax.random.PRNGKey(int(base_s & 0xFFFFFFFF))
            enc_in = (
                enc_dev
                if isinstance(enc_dev, jax.Array)
                else jax.device_put(np.asarray(enc_dev), self.sharding)
            )
            w_dev, ll_dev = self.bnet_sample_fn(
                self.bnet_params,
                rng_key,
                enc_in,
                jax.device_put(np.asarray(tok_pub), self.sharding),
                jax.device_put(row_sums, self.sharding),
                jax.device_put(col_sums, self.sharding),
                jax.device_put(b2w_in, self.sharding),
            )
            w_all = np.asarray(jax.device_get(w_dev), dtype=np.uint8)
            ll_all = np.asarray(jax.device_get(ll_dev), dtype=np.float32)
            for i in range(n_real):
                sb = sb_real[i]
                r_seed = (base_s + i * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
                w_u8 = np.ascontiguousarray(w_all[i], dtype=np.uint8)
                wv_u8 = np.ones((k_worlds,), dtype=np.uint8)
                ll_i = np.array(ll_all[i], dtype=np.float32, copy=True)
                _apply_riichi_checks_to_worlds(
                    w_u8,
                    wv_u8,
                    ll_i,
                    int(rii_masks[i]),
                    None if gb_all is None else gb_all[i],
                    check_tenpai=True,
                )
                inj = self.mext.inject_worlds_priv_extra_and_dealin(
                    self.sp, sb, w_u8, wv_u8, seed=r_seed ^ 0x517CC1B727220A95, payoff=self.payoff
                )
                priv_out[i] = np.asarray(inj["priv_extra_u16"], dtype=np.uint16)
                wvalid_out[i] = wv_u8
                ll_out[i] = np.where(wv_u8 > 0, np.clip(ll_i, -12.0, 12.0), 0.0)
                dealin_out[i] = np.asarray(inj["deal_in_prob"], dtype=np.float32)
                # P1-13: only write _last_worlds for real slots (never padded dummy indices!).
                self._last_worlds[int(slots[i])] = (sb, w_u8, wv_u8, act_ids_np[i].copy())
            for i in range(n_real, g_cnt):
                priv_out[i] = priv_out[n_real - 1]
                wvalid_out[i] = wvalid_out[n_real - 1]
                ll_out[i] = ll_out[n_real - 1]
                dealin_out[i] = dealin_out[n_real - 1]
        else:
            for i in range(n_real):
                sb = bytes(sb_list[i])
                r_seed = (base_s + i * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
                b1_i = None if b1_p is None else np.ascontiguousarray(b1_p[i], dtype=np.float32)
                # P0-08: always pass sigmoid probabilities (never raw logits) as b2_wait_probs!
                if b2_w_probs is not None:
                    b2_i = np.ascontiguousarray(b2_w_probs[i], dtype=np.float32)
                elif b2_w_logits is not None:
                    b2_i = np.ascontiguousarray(_sigmoid_np(b2_w_logits[i]), dtype=np.float32)
                else:
                    b2_i = None
                sw = self.mext.sample_conserved_worlds_b1_b2(
                    self.sp,
                    sb,
                    b1_probs=b1_i,
                    b2_wait_probs=b2_i,
                    K=k_worlds,
                    seed=r_seed,
                    defensive_temp=self.defensive_temp,
                    defensive_count=def_count,
                )
                w_u8 = np.asarray(sw["worlds_4x37"], dtype=np.uint8)
                wv_u8 = np.asarray(sw["world_valid"], dtype=np.uint8)
                ll_i = _compute_b1_residual_bayes_ll(
                    w_u8,
                    wv_u8,
                    b1_i,
                    np.asarray(sw["zone_sz"], dtype=np.int32),
                    def_count=def_count,
                    def_temp=self.defensive_temp,
                    riichi_mask=int(sw["riichi_mask"]),
                    genbutsu_3x34=None if gb_all is None else gb_all[i],
                )
                inj = self.mext.inject_worlds_priv_extra_and_dealin(
                    self.sp, sb, w_u8, wv_u8, seed=r_seed ^ 0x517CC1B727220A95, payoff=self.payoff
                )
                priv_out[i] = np.asarray(inj["priv_extra_u16"], dtype=np.uint16)
                wvalid_out[i] = wv_u8
                ll_out[i] = ll_i
                dealin_out[i] = np.asarray(inj["deal_in_prob"], dtype=np.float32)
                # P1-13: strictly gate _last_worlds writes on i < n_real.
                self._last_worlds[int(slots[i])] = (sb, w_u8, wv_u8, act_ids_np[i].copy())
            if n_real > 0:
                for i in range(n_real, g_cnt):
                    priv_out[i] = priv_out[n_real - 1]
                    wvalid_out[i] = wvalid_out[n_real - 1]
                    ll_out[i] = ll_out[n_real - 1]
                    dealin_out[i] = dealin_out[n_real - 1]
        return {
            "priv_extra": priv_out,
            "log_lik_delta": ll_out,
            "world_valid": wvalid_out,
            "deal_in_prob": dealin_out,
        }

    def rollout_shortlist(
        self,
        game_indices: np.ndarray,
        shortlist_mask: np.ndarray,
        k_worlds: int,
        rollout_depth: int,
        **kwargs: Any,
    ) -> dict[str, np.ndarray]:
        del kwargs
        import jax

        slots = np.asarray(game_indices, dtype=np.int32).reshape(-1)
        sl_m = np.asarray(shortlist_mask, dtype=np.bool_)
        g_cnt = int(slots.size)
        m_sh = max(1, int(np.max(np.sum(sl_m, axis=-1)))) if g_cnt > 0 else 1
        u_leaf = np.zeros((g_cnt, k_worlds, 32), dtype=np.float32)
        if g_cnt == 0 or rollout_depth <= 0:
            return {"u_leaf": u_leaf}

        s2_cap = self.s2_cap
        g_wave = max(1, s2_cap // max(1, k_worlds * m_sh))
        base_s = (self.seed ^ (self._call_seq * 0x517CC1B727220A95)) & ((1 << 64) - 1)
        for off in range(0, g_cnt, g_wave):
            sub_idx = np.arange(off, min(g_cnt, off + g_wave), dtype=np.int32)
            gs = int(sub_idx.size)
            cands = np.full((gs, m_sh), -1, dtype=np.int32)
            cand_slots = np.zeros((gs, m_sh), dtype=np.int32)
            sb_list: list[bytes] = []
            w_sub = np.zeros((gs, k_worlds, 4, 37), dtype=np.uint8)
            wv_sub = np.zeros((gs, k_worlds), dtype=np.uint8)
            for li, gi in enumerate(sub_idx):
                sb, w_u8, wv_u8, aids = self._last_worlds[int(slots[gi])]
                sb_list.append(sb)
                w_sub[li] = w_u8
                wv_sub[li] = wv_u8
                picks = np.flatnonzero(sl_m[gi])[:m_sh]
                for si, pk in enumerate(picks):
                    cand_slots[li, si] = int(pk)
                    cands[li, si] = int(aids[int(pk)])
            self.sp.load_stage2_wave(
                0,
                sb_list,
                w_sub,
                cands,
                world_valid=wv_sub,
                wave_seed=(base_s + off * 1315423911) & ((1 << 64) - 1),
                payoff=self.payoff,
            )
            n_lanes = gs * m_sh * k_worlds
            for _ in range(rollout_depth):
                sv = self.sp.get_slot_views(0)
                if int(sv["n_active"]) == 0:
                    break
                acts_full = np.asarray(
                    jax.device_get(
                        self.stage2_actor_fn(
                            self.actor_params,
                            jax.device_put(np.asarray(sv["tok_pub_u16"][:s2_cap]), self.sharding),
                            jax.device_put(np.asarray(sv["events_u32"][:s2_cap]), self.sharding),
                            jax.device_put(
                                np.asarray(sv["event_lens"][:s2_cap], dtype=np.int32), self.sharding
                            ),
                            jax.device_put(np.asarray(sv["desc_bk"][:s2_cap]), self.sharding),
                            jax.device_put(
                                np.maximum(
                                    np.asarray(sv["legal_counts"][:s2_cap], dtype=np.int32), 1
                                ),
                                self.sharding,
                            ),
                        )
                    ),
                    dtype=np.int32,
                )
                self.sp.step_wave(
                    0, acts_full[:n_lanes], actions_are_cand_idx=True, payoff=self.payoff
                )
            self.sp.encode_open_leaves_priv(0)
            sv_f = self.sp.get_slot_views(0)
            leaf_u = np.asarray(sv_f["leaf_util"][:n_lanes], dtype=np.float32).copy()
            open_f = np.asarray(sv_f["active"][:n_lanes]) > 0
            if bool(np.any(open_f)):
                # P0-04: PrivQ rank4_logits axis-1 is actor-relative (0=actor..3=kami);
                # pass rel_hero = (root_seat - actor_seat) & 3 so 100% of open leaves read Hero!
                rel_hero = (
                    np.asarray(sv_f["root_seat"][:s2_cap], dtype=np.int32)
                    - np.asarray(sv_f["actor_seat"][:s2_cap], dtype=np.int32)
                ) & 3
                boot_full = np.asarray(
                    jax.device_get(
                        self.stage2_boot_fn(
                            self.privq_boot_params,
                            jax.device_put(np.asarray(sv_f["tok_pub_u16"][:s2_cap]), self.sharding),
                            jax.device_put(
                                np.asarray(sv_f["priv_extra_u16"][:s2_cap]), self.sharding
                            ),
                            jax.device_put(np.asarray(sv_f["events_u32"][:s2_cap]), self.sharding),
                            jax.device_put(
                                np.asarray(sv_f["event_lens"][:s2_cap], dtype=np.int32),
                                self.sharding,
                            ),
                            jax.device_put(rel_hero, self.sharding),
                        )
                    ),
                    dtype=np.float32,
                )
                leaf_u = np.where(open_f, boot_full[:n_lanes], leaf_u)
            for li, gi in enumerate(sub_idx):
                for si in range(m_sh):
                    if cands[li, si] < 0:
                        continue
                    pk = int(cand_slots[li, si])
                    for kw in range(k_worlds):
                        lane = (li * m_sh + si) * k_worlds + kw
                        if lane < n_lanes:
                            u_leaf[gi, kw, pk] = leaf_u[lane]
        return {"u_leaf": u_leaf}


def evaluate_search_tpu(
    cfg: SearchEvalConfig,
    *,
    eval_pool: Any | None = None,
    search_pool: BeliefSearchPool | None = None,
) -> dict[str, Any]:
    """Run canonical TPU search evaluation and emit ClearML-compatible JSON with P1-25 fields."""
    cfg.validate()
    import jax
    import jax.numpy as jnp
    from hydra3_tpu.config import V72ModelConfig, detect_tpu_kernel_config, payoff_vector
    from hydra3_tpu.eval_tpu import eval_infer_params_to_dict, pack_eval_infer_params
    from hydra3_tpu.ext.eval_ext_tpu import (
        ExtEvalConfig,
        atomic_write_json,
        create_ext_eval_pool,
        evaluate_ext_tpu,
    )
    from hydra3_tpu.kernels.dispatch import make_kernel_ops
    from hydra3_tpu.model import forward_model
    from hydra3_tpu.safetensors_io import load_safetensors_params
    from hydra3_tpu.search_opd_tpu import make_stage1_privq_broadcast_fn
    from hydra3_tpu.trainer import boot_val_infer_params_to_dict, pack_boot_val_infer_params
    from jax import lax

    ext_kw = {
        f.name: getattr(cfg, f.name)
        for f in fields(ExtEvalConfig)
        if hasattr(cfg, f.name) and f.name not in ("opp_type", "json_out", "profile_xprof_dir")
    }
    ext_cfg = ExtEvalConfig(opp_type=cfg.ext_opp_type(), json_out="", **ext_kw)
    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    is_cpu = dev.platform == "cpu"
    kcfg = detect_tpu_kernel_config("xla" if is_cpu else cfg.kernel_backend)  # type: ignore[arg-type]
    _, rkops = make_kernel_ops("xla" if is_cpu else kcfg.backend)

    hero_cfg = V72ModelConfig.from_preset(cfg.cand_arch, is_priv_qcritic=False)
    if cfg.search_mode == "0ply":
        print(
            f"[eval-search-tpu] 0ply mode: apply_cert_bottom_0ply={bool(cfg.apply_cert_bottom_0ply)}",
            flush=True,
        )
        if not cfg.apply_cert_bottom_0ply:
            summary = attach_search_telemetry(
                evaluate_ext_tpu(ext_cfg, pool=eval_pool, device=dev),
                cfg,
                SearchTelemetryAccumulator(),
            )
            if cfg.json_out:
                atomic_write_json(cfg.json_out, summary)
            return summary
        hero_p_0 = jax.device_put(load_safetensors_params(cfg.cand_ckpt, hero_cfg, strict=True), sh)
        hero_inf_0 = pack_eval_infer_params(hero_p_0, hero_cfg, None)

        @jax.jit
        def _hero_0ply_jit(
            h_inf: Any,
            tok_u16: jax.Array,
            ev: jax.Array,
            el: jax.Array,
            db: jax.Array,
            lc: jax.Array,
        ) -> dict[str, jax.Array]:
            out = forward_model(
                eval_infer_params_to_dict(h_inf),
                hero_cfg,
                lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
                events_u32=ev,
                event_lens=el,
                desc_bk=db,
                legal_counts=lc,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=rkops,
            )
            assert out.action_logits is not None
            return {"action_logits": out.action_logits.astype(jnp.float32)}

        def _actor_0ply_wrapper(
            tok: np.ndarray, ev: np.ndarray, el: np.ndarray, db: np.ndarray, lc: np.ndarray
        ) -> dict[str, Any]:
            return _hero_0ply_jit(
                hero_inf_0,
                jax.device_put(tok, sh),
                jax.device_put(ev, sh),
                jax.device_put(el, sh),
                jax.device_put(db, sh),
                jax.device_put(lc, sh),
            )

        coord_0 = DesignCSearchCoordinator(cfg, actor_forward_fn=_actor_0ply_wrapper)
        replay_on = bool(str(cfg.dump_replays_out).strip()) and int(cfg.dump_replays_games) > 0
        coord_0.record_debug_meta = replay_on

        def _hero_0ply_selector(_cohort_idx: int, prep: dict[str, Any]) -> np.ndarray:
            n_hero = int(prep.get("n_hero", 0))
            lc_hero = np.array(prep["hero_legal_counts"], dtype=np.int32, copy=True)
            if n_hero < lc_hero.shape[0]:
                lc_hero[n_hero:] = 0
            chosen = coord_0.select_actions(
                np.asarray(prep["hero_tok_pad128_u16"]),
                np.asarray(prep["hero_events_u32"]),
                np.asarray(prep["hero_event_lens"], dtype=np.int32),
                np.asarray(prep["hero_desc_bk"]),
                lc_hero,
                game_indices=np.arange(int(lc_hero.shape[0]), dtype=np.int32),
            )
            return np.asarray(chosen[:n_hero], dtype=np.int32)

        summary = attach_search_telemetry(
            evaluate_ext_tpu(
                ext_cfg,
                pool=eval_pool,
                device=dev,
                hero_params_override=hero_p_0,
                hero_action_selector=_hero_0ply_selector,
                replay_search_meta_fn=coord_0.pop_last_batch_debug if replay_on else None,
            ),
            cfg,
            coord_0.telemetry,
        )
        if cfg.json_out:
            atomic_write_json(cfg.json_out, summary)
        return summary

    privq_cfg = V72ModelConfig.from_preset(cfg.resolved_privq_arch(), is_priv_qcritic=True)
    # P0-08: keep full hero_p (including belief.* params!) for Actor B1/B2 & B-Net encoding.
    hero_p = jax.device_put(load_safetensors_params(cfg.cand_ckpt, hero_cfg, strict=True), sh)
    privq_p = jax.device_put(load_safetensors_params(cfg.privq_ckpt, privq_cfg, strict=True), sh)
    hero_inf = pack_eval_infer_params(hero_p, hero_cfg, None)
    privq_inf = pack_eval_infer_params(privq_p, privq_cfg, None)
    privq_boot = pack_boot_val_infer_params(privq_p, privq_cfg, None)
    u4_np = np.asarray(payoff_vector(cfg.utility_mode, cfg.uma_lambda), dtype=np.float32)
    u4_d = jax.device_put(jnp.asarray(u4_np, dtype=jnp.float32), sh)

    use_bnet = bool(cfg.bnet_ckpt.strip())
    bnet_params: Any = None
    bnet_sample_jit: Any = None
    if use_bnet:
        from hydra3_tpu.bnet_tpu import (
            bnet_v73_log_prob,
            bnet_v73_sample_worlds,
            load_bnet_v73_safetensors,
        )

        bnet_p_raw, bnet_cfg, _ = load_bnet_v73_safetensors(cfg.bnet_ckpt.strip(), strict=True)
        if bnet_cfg.enc_dim != hero_cfg.width:
            raise ValueError(f"B-Net enc_dim={bnet_cfg.enc_dim} != Actor width={hero_cfg.width}")
        bnet_params = jax.device_put(bnet_p_raw, sh)
        k_w_static = int(cfg.k_worlds)
        def_n_static = (
            max(
                0,
                min(k_w_static - 1, round(k_w_static * float(cfg.opd_defensive_anchor_frac))),
            )
            if k_w_static >= 2
            else 0
        )
        k_main_static = k_w_static - def_n_static

        @jax.jit
        def _bnet_sample_jit(
            bn_p: Any,
            rng_key: jax.Array,
            enc_final: jax.Array,
            tok_u16: jax.Array,
            row_sums: jax.Array,
            col_sums: jax.Array,
            b2w_logits: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            g_sz = enc_final.shape[0]
            tok_f = (
                lax.bitcast_convert_type(tok_u16, jnp.bfloat16).astype(jnp.float32)
                if tok_u16.dtype == jnp.uint16
                else tok_u16.astype(jnp.float32)
            )
            opp_rii = tok_f[:, 35:38, 94] > 0.5
            gb_base = (
                jnp.stack([tok_f[:, 0:34, 28], tok_f[:, 0:34, 34], tok_f[:, 0:34, 40]], axis=1)
                > 0.5
            )
            gb_pass = jnp.swapaxes(tok_f[:, 0:34, 96:99], 1, 2) > 0.5
            gb = gb_base | gb_pass
            ex = tok_f[:, 0:34, 12] > 0.5
            if def_n_static <= 0:
                s_all = bnet_v73_sample_worlds(
                    bn_p,
                    bnet_cfg,
                    rng_key,
                    enc_final,
                    row_sums,
                    col_sums,
                    num_worlds_per_state=k_w_static,
                    b2_wait_logits=b2w_logits,
                    opp_riichi=opp_rii,
                    genbutsu_mask=gb,
                    exhausted_mask=ex,
                    temperature=1.0,
                    wait_temperature=1.0,
                )
                return (
                    s_all.worlds.reshape(g_sz, k_w_static, 4, 37),
                    jnp.zeros((g_sz, k_w_static), dtype=jnp.float32),
                )

            k1, k2 = jax.random.split(rng_key, 2)
            s_main = bnet_v73_sample_worlds(
                bn_p,
                bnet_cfg,
                k1,
                enc_final,
                row_sums,
                col_sums,
                num_worlds_per_state=k_main_static,
                b2_wait_logits=b2w_logits,
                opp_riichi=opp_rii,
                genbutsu_mask=gb,
                exhausted_mask=ex,
                temperature=1.0,
                wait_temperature=1.0,
            )
            s_def = bnet_v73_sample_worlds(
                bn_p,
                bnet_cfg,
                k2,
                enc_final,
                row_sums,
                col_sums,
                num_worlds_per_state=def_n_static,
                b2_wait_logits=b2w_logits,
                opp_riichi=opp_rii,
                genbutsu_mask=gb,
                exhausted_mask=ex,
                temperature=_DEFENSIVE_WORLD_TEMP,
                wait_temperature=_DEFENSIVE_WAIT_TEMP,
            )
            lp_m_def = bnet_v73_log_prob(
                bn_p,
                bnet_cfg,
                jnp.repeat(enc_final, k_main_static, axis=0),
                s_main.worlds,
                s_main.wait_u,
                jnp.repeat(row_sums, k_main_static, axis=0),
                jnp.repeat(col_sums, k_main_static, axis=0),
                b2_wait_logits=jnp.repeat(b2w_logits, k_main_static, axis=0),
                opp_riichi=jnp.repeat(opp_rii, k_main_static, axis=0),
                genbutsu_mask=jnp.repeat(gb, k_main_static, axis=0),
                exhausted_mask=jnp.repeat(ex, k_main_static, axis=0),
                temperature=_DEFENSIVE_WORLD_TEMP,
                wait_temperature=_DEFENSIVE_WAIT_TEMP,
            ).log_prob
            lp_d_tgt = bnet_v73_log_prob(
                bn_p,
                bnet_cfg,
                jnp.repeat(enc_final, def_n_static, axis=0),
                s_def.worlds,
                s_def.wait_u,
                jnp.repeat(row_sums, def_n_static, axis=0),
                jnp.repeat(col_sums, def_n_static, axis=0),
                b2_wait_logits=jnp.repeat(b2w_logits, def_n_static, axis=0),
                opp_riichi=jnp.repeat(opp_rii, def_n_static, axis=0),
                genbutsu_mask=jnp.repeat(gb, def_n_static, axis=0),
                exhausted_mask=jnp.repeat(ex, def_n_static, axis=0),
                temperature=1.0,
                wait_temperature=1.0,
            ).log_prob
            worlds = jnp.concatenate(
                [
                    s_main.worlds.reshape(g_sz, k_main_static, 4, 37),
                    s_def.worlds.reshape(g_sz, def_n_static, 4, 37),
                ],
                axis=1,
            )
            lp_tgt = jnp.concatenate(
                [
                    s_main.log_prob.reshape(g_sz, k_main_static),
                    lp_d_tgt.reshape(g_sz, def_n_static),
                ],
                axis=1,
            )
            lp_def = jnp.concatenate(
                [
                    lp_m_def.reshape(g_sz, k_main_static),
                    s_def.log_prob.reshape(g_sz, def_n_static),
                ],
                axis=1,
            )
            log_1mr = jnp.float32(math.log(float(k_main_static) / float(k_w_static)))
            log_r = jnp.float32(math.log(float(def_n_static) / float(k_w_static)))
            log_q_mix = jnp.logaddexp(log_1mr + lp_tgt, log_r + lp_def)
            ll_is = jnp.where(jnp.isfinite(lp_tgt - log_q_mix), lp_tgt - log_q_mix, 0.0)
            return worlds, ll_is

        bnet_sample_jit = _bnet_sample_jit

    hero_ops = {**rkops, "use_tiled_enc_sb": False}

    @jax.jit
    def _hero_fwd_jit(
        h_params: Any,
        tok_u16: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        db: jax.Array,
        lc: jax.Array,
    ) -> dict[str, jax.Array]:
        tok_bf = lax.bitcast_convert_type(tok_u16, jnp.bfloat16)
        b_sz = tok_bf.shape[0]
        out = forward_model(
            h_params,
            hero_cfg,
            tok_bf,
            events_u32=ev,
            event_lens=el,
            desc_bk=db,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=False,
            kernel_ops=hero_ops,
        )
        assert out.action_logits is not None
        res: dict[str, jax.Array] = {"action_logits": out.action_logits.astype(jnp.float32)}
        if out.b1_logits is not None:
            res["b1_probs"] = jax.nn.softmax(out.b1_logits.astype(jnp.float32), axis=-2)
        if out.b2_wait_logits is not None:
            b2w_f = out.b2_wait_logits.astype(jnp.float32)
            res["b2_wait_logits"] = b2w_f
            res["b2_wait_probs"] = jax.nn.sigmoid(b2w_f)
        if out.b2_danger_logits is not None:
            res["b2_danger_logits"] = out.b2_danger_logits.astype(jnp.float32)
        if use_bnet:
            enc_out = out.encoded
            if enc_out.shape[1] != 39:
                enc_out = enc_out[:, :117, :].reshape(-1, 39, enc_out.shape[-1])[:b_sz]
            res["encoded"] = enc_out
        return res

    @jax.jit
    def _s2_actor_jit(
        h_inf: Any, tok_u16: jax.Array, ev: jax.Array, el: jax.Array, db: jax.Array, lc: jax.Array
    ) -> jax.Array:
        out = forward_model(
            eval_infer_params_to_dict(h_inf),
            hero_cfg,
            lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
            events_u32=ev,
            event_lens=el,
            desc_bk=db,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops=rkops,
        )
        assert out.action_logits is not None
        valid = jnp.arange(32, dtype=jnp.int32)[None, :] < lc[:, None]
        return jnp.argmax(
            jnp.where(valid, out.action_logits.astype(jnp.float32), -1.0e30), axis=-1
        ).astype(jnp.int32)

    @jax.jit
    def _s2_boot_jit(
        qb_inf: Any,
        tok_u16: jax.Array,
        priv_u16: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        rel_hero: jax.Array,
    ) -> jax.Array:
        out = forward_model(
            boot_val_infer_params_to_dict(qb_inf),
            privq_cfg,
            lax.bitcast_convert_type(tok_u16, jnp.bfloat16),
            tokens_priv_extra_bf16=lax.bitcast_convert_type(priv_u16, jnp.bfloat16),
            events_u32=ev,
            event_lens=el,
            skip_belief_heads=True,
            kernel_ops=rkops,
        )
        assert out.rank4_logits is not None
        rp = jax.nn.softmax(out.rank4_logits.astype(jnp.float32), axis=-1)
        idx = jnp.arange(rel_hero.shape[0], dtype=jnp.int32)
        return jnp.einsum("nr,r->n", rp[idx, rel_hero & 3], u4_d)

    def _actor_fwd_wrapper(
        tok: np.ndarray, ev: np.ndarray, el: np.ndarray, db: np.ndarray, lc: np.ndarray
    ) -> dict[str, Any]:
        return _hero_fwd_jit(
            hero_p,
            jax.device_put(tok, sh),
            jax.device_put(ev, sh),
            jax.device_put(el, sh),
            jax.device_put(db, sh),
            jax.device_put(lc, sh),
        )

    stage1_fn = make_stage1_privq_broadcast_fn(
        privq_cfg, num_worlds=int(cfg.k_worlds), kernel_ops=rkops, u4=u4_d
    )
    pool_obj = eval_pool if eval_pool is not None else create_ext_eval_pool(ext_cfg, is_cpu=is_cpu)
    adapter: Any = search_pool
    if adapter is None:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

        if getattr(mext, "BeliefSearchPool", None) is None:
            raise RuntimeError("`_mahcu_tpu_ext.BeliefSearchPool` missing in this build.")
        # P2-11: size s2_cap >= k_worlds * shortlist_m so large k*m configs never fail wave load.
        min_s2_lanes = max(16, int(cfg.k_worlds) * int(cfg.shortlist_m))
        s2_cap = max(int(cfg.wave_size), min_s2_lanes) if (not is_cpu) else min_s2_lanes
        n_thr = (
            int(cfg.num_threads)
            if int(cfg.num_threads) > 0
            else max(4, min(32, os.cpu_count() or 8))
        )
        sp_cpp = mext.BeliefSearchPool(
            cfg.tables_dir, batch_size=max(512, s2_cap), num_threads=n_thr
        )
        if cfg.vgrp_ckpt and hasattr(sp_cpp, "load_vgrp"):
            sp_cpp.load_vgrp(cfg.vgrp_ckpt)
        adapter = NativeBeliefSearchAdapter(
            mext,
            pool_obj,
            sp_cpp,
            stage2_actor_fn=_s2_actor_jit,
            stage2_boot_fn=_s2_boot_jit,
            actor_params=hero_inf,
            privq_boot_params=privq_boot,
            payoff=u4_np,
            sharding=sh,
            s2_cap=s2_cap,
            seed=int(cfg.seed),
            bnet_sample_fn=bnet_sample_jit,
            bnet_params=bnet_params,
        )

    coord = DesignCSearchCoordinator(
        cfg,
        actor_forward_fn=_actor_fwd_wrapper,
        stage1_privq_fn=stage1_fn,
        privq_params=privq_inf,
        search_pool=adapter,
    )
    replay_on = bool(str(cfg.dump_replays_out).strip()) and int(cfg.dump_replays_games) > 0
    coord.record_debug_meta = replay_on

    xprof_dir = str(cfg.profile_xprof_dir or "").strip()
    xprof_state = {"tick": 0, "active": False}

    def _hero_selector(cohort_idx: int, prep: dict[str, Any]) -> np.ndarray:
        xprof_state["tick"] += 1
        tick = xprof_state["tick"]
        if xprof_dir and tick == 12 and not xprof_state["active"]:
            jax.profiler.start_trace(xprof_dir)
            xprof_state["active"] = True
        n_hero = int(prep.get("n_hero", 0))
        if isinstance(adapter, NativeBeliefSearchAdapter):
            adapter.active_cohort = int(cohort_idx)
        lc_hero = np.array(prep["hero_legal_counts"], dtype=np.int32, copy=True)
        if n_hero < lc_hero.shape[0]:
            lc_hero[n_hero:] = 0
        chosen = coord.select_actions(
            np.asarray(prep["hero_tok_pad128_u16"]),
            np.asarray(prep["hero_events_u32"]),
            np.asarray(prep["hero_event_lens"], dtype=np.int32),
            np.asarray(prep["hero_desc_bk"]),
            lc_hero,
            game_indices=np.arange(int(lc_hero.shape[0]), dtype=np.int32),
        )
        if xprof_state["active"] and tick == 32:
            jax.profiler.stop_trace()
            xprof_state["active"] = False
        return np.asarray(chosen[:n_hero], dtype=np.int32)

    try:
        raw_eval = evaluate_ext_tpu(
            ext_cfg,
            pool=pool_obj,
            device=dev,
            hero_params_override=hero_p,
            hero_action_selector=_hero_selector,
            replay_search_meta_fn=coord.pop_last_batch_debug if replay_on else None,
        )
    finally:
        if xprof_state["active"]:
            jax.profiler.stop_trace()
            xprof_state["active"] = False

    summary = attach_search_telemetry(
        raw_eval,
        cfg,
        coord.telemetry,
    )
    if cfg.json_out:
        atomic_write_json(cfg.json_out, summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Phase 4C Design-C mega-batched TPU search evaluation."""
    ap = argparse.ArgumentParser(description="Design-C 2-stage mega-batched TPU search evaluator.")
    ap.add_argument("--tables", "--assets-dir", dest="tables_dir", default="mahcu/assets")
    choices_map: dict[str, tuple[str, ...]] = {
        "search_mode": ("0ply", "stage1_privq", "design_c_2stage"),
        "opp_type": ("mortal0308", "epsilon760", "hydra711", "v72"),
        "opp_prec": ("auto", "fp32", "tf32", "bf16"),
        "utility_mode": ("arena", "tenhou", "mean_rank"),
        "kernel_backend": ("xla", "tier15", "tier2"),
    }
    for f in fields(SearchEvalConfig):
        if f.name == "tables_dir":
            continue
        flag, choices = f"--{f.name.replace('_', '-')}", choices_map.get(f.name)
        if f.name == "opd_defensive_anchor_frac":
            ap.add_argument(
                flag,
                "--defensive-anchor-frac",
                dest="opd_defensive_anchor_frac",
                type=float,
                default=f.default,
            )
        elif f.name in ("cand_ckpt", "opp_type"):
            ap.add_argument(flag, required=True, **({"choices": choices} if choices else {}))
        elif f.name == "opp_fp32":
            ap.add_argument(flag, action="store_true")
        elif isinstance(f.default, bool):
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        elif choices is not None:
            ap.add_argument(flag, default=f.default, choices=choices)
        else:
            ap.add_argument(flag, type=type(f.default), default=f.default)
    ap.add_argument("--scoped-vmem-kib", type=int, default=98304)
    ap.add_argument("--clearml-log", action="store_true")
    ap.add_argument("--clearml-project", default="Hydra3/v7.2")
    ap.add_argument("--clearml-name", default="")
    ap.add_argument("--clearml-iter", type=int, default=0)
    ap.add_argument("--clearml-tags", default="v7.2,tpu,search,design_c,plackett_luce,aivat")
    return ap


def _print_search_summary(rec: dict[str, Any]) -> None:
    print(
        f"[eval-search-tpu] mode={rec.get('search_mode')} opp={rec.get('opp_type')} "
        f"games={rec.get('games_completed', 0)} PL120={float(rec.get('aivat_arena_pl120', 0.0)):+.2f}"
        f" +/- {float(rec.get('aivat_arena_pl120_se', 0.0)):.2f} | "
        f"hard={100.0 * float(rec.get('hard_turn_rate', 0.0)):.1f}% "
        f"tier1={100.0 * float(rec.get('tier1_resolve_rate', 1.0)):.1f}% "
        f"ov={100.0 * float(rec.get('search_override_rate', 0.0)):.1f}% "
        f"ess={float(rec.get('bayes_ess_ratio', 1.0)):.3f} "
        f"jensen={float(rec.get('jensen_gap', 0.0)):.4f} "
        f"riichi_inv={int(rec.get('riichi_invalid_worlds', 0))} "
        f"cert={int(rec.get('agari_cert_applied', 0))}"
    )


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.clearml_log and not args.json_out:
        raise ValueError("--clearml-log requires --json-out <path>")

    cur = os.environ.get("LIBTPU_INIT_ARGS", "")
    if "xla_tpu_scoped_vmem_limit_kib" not in cur:
        os.environ["LIBTPU_INIT_ARGS"] = (
            f"{cur} --xla_tpu_scoped_vmem_limit_kib={int(args.scoped_vmem_kib)}".strip()
        )
    if os.environ.get("JAX_COMPILATION_CACHE_DIR"):
        for k, v in (
            ("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0"),
            ("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1"),
            ("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all"),
            ("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296"),
        ):
            os.environ.setdefault(k, v)

    pkg_root = str(Path(__file__).resolve().parents[1])
    if pkg_root not in sys.path:
        sys.path.insert(0, pkg_root)

    cfg = SearchEvalConfig.from_namespace(args)
    summary = evaluate_search_tpu(cfg)
    _print_search_summary(summary)
    if args.clearml_log:
        log_script = Path(__file__).resolve().parents[2] / "scripts" / "v72_clearml_eval_log.py"
        name = (
            args.clearml_name
            or f"tpu_search_{args.search_mode}_{args.cand_arch}_vs_{args.opp_type}_s{args.seed}"
        )
        cmd = [
            sys.executable,
            str(log_script),
            "--project",
            str(args.clearml_project),
            "--name",
            name,
            "--iter",
            str(int(args.clearml_iter)),
            "--tags",
            str(args.clearml_tags),
            str(args.json_out),
        ]
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
