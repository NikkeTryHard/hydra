"""Design-C 2-Stage Mega-Batched TPU Search Evaluator CLI (Phase 4C / P1-25).

Evaluates Hydra3 v7.2 Hero across `--search-mode {0ply,stage1_privq,design_c_2stage}`
against Mortal-0308 (FP32), Epsilon-Prism v760 (TF32), Hydra 7.1.1 (BF16), or Hydra 7.2
(BF16) natively on TPU v6e-1 while recording all mandatory P1-25 search telemetry fields:
`riichi_invalid_worlds`, `agari_cert_applied`, `bayes_ess_ratio`, `jensen_gap`,
`hard_turn_rate`, `tier1_resolve_rate`, and `search_override_rate`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

SearchMode = Literal["0ply", "stage1_privq", "design_c_2stage"]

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
    kernel_backend: str = "tier2"
    num_threads: int = 0
    max_ticks: int = 0
    json_out: str = ""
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

    def _build_shortlist_mask(
        self, lg_arr: np.ndarray, q0: np.ndarray, lcs: np.ndarray, cb: np.ndarray
    ) -> np.ndarray:
        """Select top-`m` Stage-2 shortlist per root, always keeping prior_best."""
        g_sz, k_max = q0.shape
        m, tau = int(self.cfg.shortlist_m), float(self.cfg.tau)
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
            picks = [int(np.argmax(lg))]
            for idx in np.argsort(-score):
                if len(picks) >= min(m, int(np.sum(ok))):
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
        rii_np = np.asarray(flags.is_riichi_node, dtype=np.bool_)
        oo_np = np.asarray(flags.is_oorasu, dtype=np.bool_)
        lc_np = np.asarray(legal_counts, dtype=np.int32)

        valid_np = np.arange(lg_np.shape[-1], dtype=np.int32)[None, :] < lc_np[:, None]
        raw_prior = np.argmax(np.where(valid_np, lg_np, -1.0e30), axis=-1)
        safe_ok = np.where(
            np.any(valid_np & (~cb_np), axis=-1, keepdims=True), valid_np & (~cb_np), valid_np
        )
        chosen = np.argmax(np.where(safe_ok, lg_np, -1.0e30), axis=-1).astype(np.int32)

        if self.cfg.search_mode == "0ply":
            self.telemetry.record_stage0(
                lc_ge2_count=int(np.sum(lc_np >= 2)),
                hard_count=0,
                cert_count=int(np.sum(np.any(cb_np, axis=-1) & (chosen != raw_prior))),
            )
            return chosen

        if self.stage1_privq_fn is None or self.search_pool is None:
            raise RuntimeError(
                f"search_mode={self.cfg.search_mode!r} requires stage1_privq_fn and search_pool"
            )

        hard_ids = np.flatnonzero(hard_np)
        self.telemetry.record_stage0(
            lc_ge2_count=int(np.sum(lc_np >= 2)),
            hard_count=int(hard_ids.size),
            cert_count=int(np.sum((~hard_np) & np.any(cb_np, axis=-1))),
        )
        if hard_ids.size == 0:
            return chosen

        k_w = int(self.cfg.k_worlds)
        g_wave = max(1, int(self.cfg.wave_size) // k_w)
        b1_all, b2w_all, b2d_all = (
            a_out.get("b1_probs"),
            a_out.get("b2_wait_logits"),
            a_out.get("b2_danger_logits"),
        )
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
                b1_probs=None if b1_all is None else np.asarray(b1_all)[w_ids],
                b2_wait_logits=None if b2w_all is None else np.asarray(b2w_all)[w_ids],
                b2_danger_logits=None if b2d_all is None else np.asarray(b2d_all)[w_ids],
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
            w_norm, ess_j, vfrac_j = compute_ess_bayes_weights(
                jnp.asarray(ws["log_lik_delta"], jnp.float32)[:n_real],
                jnp.asarray(w_val),
                float(self.cfg.target_ess_ratio),
            )
            q_bar_0 = jnp.einsum("gk,gka->ga", w_norm, q_priv)
            lg_r, lc_r, cb_r = (
                jnp.asarray(lg_np[chunk], jnp.float32),
                jnp.asarray(lc_np[chunk], jnp.int32),
                jnp.asarray(cb_np[chunk], jnp.bool_),
            )
            tau_r = jnp.asarray(
                np.where(oo_np[chunk], self.cfg.oorasu_tau, self.cfg.tau), jnp.float32
            )
            if self.cfg.search_mode == "design_c_2stage":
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
                tau_opd=tau_r,
                beta_eq=float(self.cfg.beta_mag),
                c_q=1.0,
            )
            best_c = np.array(s1.best_idx, dtype=np.int32, copy=True)
            ov_c = np.array(s1.override_mask, dtype=np.bool_, copy=True)
            jen_c = np.array(s1.delta_jensen, dtype=np.float32, copy=True)
            pur_c = np.array(s1.gamma_purif, dtype=np.float32, copy=True)
            cert_c = np.any(cb_np[chunk], axis=-1).copy()

            esc_loc = np.flatnonzero(esc_np)
            if esc_loc.size > 0:
                esc_g = chunk[esc_loc]
                sl_m = self._build_shortlist_mask(
                    lg_np[esc_g], np.asarray(q_bar_0)[esc_loc], lc_np[esc_g], cb_np[esc_g]
                )
                r2 = self.search_pool.rollout_shortlist(
                    g_idx[esc_g],
                    sl_m,
                    k_w,
                    int(self.cfg.rollout_depth),
                    vgrp_oracle=self.vgrp_oracle,
                )
                ct_raw, q1_raw = r2.get("cert_top_mask"), r2.get("q_1ply")
                s2 = compute_purified_search_target(
                    lg_r[esc_loc],
                    lc_r[esc_loc],
                    q_priv[esc_loc],
                    w_norm[esc_loc],
                    ess_j[esc_loc],
                    vfrac_j[esc_loc],
                    shortlist_mask=jnp.asarray(sl_m, jnp.bool_),
                    u_leaf=jnp.asarray(r2["u_leaf"], jnp.float32),
                    q_1ply=q_priv[esc_loc] if q1_raw is None else jnp.asarray(q1_raw, jnp.float32),
                    cert_bottom_mask=cb_r[esc_loc],
                    cert_top_mask=None if ct_raw is None else jnp.asarray(ct_raw, jnp.bool_),
                    tau_opd=tau_r[esc_loc],
                    beta_eq=float(self.cfg.beta_mag),
                    c_q=1.0,
                )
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
        self.active_cohort: int = 0
        self._call_seq: int = 0
        self._last_worlds: dict[int, tuple[bytes, np.ndarray, np.ndarray, np.ndarray]] = {}

    def sample_worlds(
        self, game_indices: np.ndarray, k_worlds: int, **kwargs: Any
    ) -> dict[str, np.ndarray]:
        slots = np.asarray(game_indices, dtype=np.int32).reshape(-1)
        g_cnt = int(slots.size)
        sb_list, act_ids_32 = self.eval_pool.get_hero_state_bytes_and_actions(
            self.active_cohort, slots
        )
        act_ids_np = np.asarray(act_ids_32, dtype=np.int32)
        b1_p = kwargs.get("b1_probs")
        b2_w = kwargs.get("b2_wait_logits")
        priv_out = np.zeros((g_cnt, k_worlds, 39, 16), dtype=np.uint16)
        wvalid_out = np.zeros((g_cnt, k_worlds), dtype=np.uint8)
        ll_out = np.zeros((g_cnt, k_worlds), dtype=np.float32)
        self._call_seq += 1
        base_s = (self.seed ^ (self._call_seq * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
        for i in range(g_cnt):
            sb = bytes(sb_list[i])
            r_seed = (base_s + i * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
            b1_i = None if b1_p is None else np.ascontiguousarray(b1_p[i], dtype=np.float32)
            b2_i = None if b2_w is None else np.ascontiguousarray(b2_w[i], dtype=np.float32)
            sw = self.mext.sample_conserved_worlds_b1_b2(
                self.sp, sb, b1_probs=b1_i, b2_wait_probs=b2_i, K=k_worlds, seed=r_seed
            )
            w_u8 = np.asarray(sw["worlds_4x37"], dtype=np.uint8)
            wv_u8 = np.asarray(sw["world_valid"], dtype=np.uint8)
            inj = self.mext.inject_worlds_priv_extra_and_dealin(
                self.sp, sb, w_u8, wv_u8, seed=r_seed ^ 0x517CC1B727220A95, payoff=self.payoff
            )
            priv_out[i] = np.asarray(inj["priv_extra_u16"], dtype=np.uint16)
            wvalid_out[i] = wv_u8
            self._last_worlds[int(slots[i])] = (sb, w_u8, wv_u8, act_ids_np[i].copy())
        return {
            "priv_extra": priv_out,
            "log_lik_delta": ll_out,
            "world_valid": wvalid_out,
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
                            jax.device_put(
                                np.asarray(sv_f["root_seat"][:s2_cap], dtype=np.int32),
                                self.sharding,
                            ),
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
        if hasattr(cfg, f.name) and f.name not in ("opp_type", "json_out")
    }
    ext_cfg = ExtEvalConfig(opp_type=cfg.ext_opp_type(), json_out="", **ext_kw)
    if cfg.search_mode == "0ply":
        summary = attach_search_telemetry(
            evaluate_ext_tpu(ext_cfg, pool=eval_pool), cfg, SearchTelemetryAccumulator()
        )
        if cfg.json_out:
            atomic_write_json(cfg.json_out, summary)
        return summary

    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    is_cpu = dev.platform == "cpu"
    kcfg = detect_tpu_kernel_config("xla" if is_cpu else cfg.kernel_backend)  # type: ignore[arg-type]
    _, rkops = make_kernel_ops("xla" if is_cpu else kcfg.backend)

    hero_cfg = V72ModelConfig.from_preset(cfg.cand_arch, is_priv_qcritic=False)
    privq_cfg = V72ModelConfig.from_preset(cfg.resolved_privq_arch(), is_priv_qcritic=True)
    hero_p = jax.device_put(load_safetensors_params(cfg.cand_ckpt, hero_cfg, strict=True), sh)
    privq_p = jax.device_put(load_safetensors_params(cfg.privq_ckpt, privq_cfg, strict=True), sh)
    hero_inf = pack_eval_infer_params(hero_p, hero_cfg, None)
    privq_inf = pack_eval_infer_params(privq_p, privq_cfg, None)
    privq_boot = pack_boot_val_infer_params(privq_p, privq_cfg, None)
    u4_np = np.asarray(payoff_vector(cfg.utility_mode, cfg.uma_lambda), dtype=np.float32)
    u4_d = jax.device_put(jnp.asarray(u4_np, dtype=jnp.float32), sh)

    @jax.jit
    def _hero_fwd_jit(
        h_inf: Any, tok_u16: jax.Array, ev: jax.Array, el: jax.Array, db: jax.Array, lc: jax.Array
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
        seat: jax.Array,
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
        idx = jnp.arange(seat.shape[0], dtype=jnp.int32)
        return jnp.einsum("nr,r->n", rp[idx, seat & 3], u4_d)

    def _actor_fwd_wrapper(
        tok: np.ndarray, ev: np.ndarray, el: np.ndarray, db: np.ndarray, lc: np.ndarray
    ) -> dict[str, Any]:
        return _hero_fwd_jit(
            hero_inf,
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
        s2_cap = (
            int(cfg.wave_size)
            if (not is_cpu)
            else min(int(cfg.wave_size), max(16, int(cfg.k_worlds) * int(cfg.shortlist_m)))
        )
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
        )

    coord = DesignCSearchCoordinator(
        cfg,
        actor_forward_fn=_actor_fwd_wrapper,
        stage1_privq_fn=stage1_fn,
        privq_params=privq_inf,
        search_pool=adapter,
    )

    def _hero_selector(cohort_idx: int, prep: dict[str, Any]) -> np.ndarray:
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
        return np.asarray(chosen[:n_hero], dtype=np.int32)

    summary = attach_search_telemetry(
        evaluate_ext_tpu(
            ext_cfg,
            pool=pool_obj,
            device=dev,
            hero_params_override=hero_p,
            hero_action_selector=_hero_selector,
        ),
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
        if f.name in ("cand_ckpt", "opp_type"):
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
