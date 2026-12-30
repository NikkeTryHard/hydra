"""Running P1-25 search telemetry accumulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class SearchTelemetryAccumulator:
    """Running P1-25 telemetry accumulator for Design-C 2-stage TPU search."""

    decision_turns: int = 0
    hard_turns: int = 0
    tier1_resolved_turns: int = 0
    stage2_turns: int = 0
    live_wall_le3_turns: int = 0
    sashikomi_slots: int = 0
    searched_turns: int = 0
    search_overrides: int = 0
    riichi_invalid_worlds: int = 0
    total_worlds_sampled: int = 0
    agari_cert_applied: int = 0
    bayes_ess_ratio_sum: float = 0.0
    jensen_gap_sum: float = 0.0
    purif_gamma_sum: float = 0.0
    infonce_ess_frac_sum: float = 0.0
    infonce_roots: int = 0
    opd_roots_dumped: int = 0
    opd_shards_written: int = 0
    loop_kl_sum: float = 0.0
    loop_kl_count: int = 0
    loop_early_exit_turns: int = 0
    loop_kl_samples: list[np.ndarray] = field(default_factory=list)
    _loop_kl_sample_count: int = 0

    def record_stage0(self, *, lc_ge2_count: int, hard_count: int, cert_count: int = 0) -> None:
        self.decision_turns += int(lc_ge2_count)
        self.hard_turns += int(hard_count)
        self.agari_cert_applied += int(cert_count)

    def record_loop_kl(self, d_kl_vals: np.ndarray, *, early_exit_skipped: int = 0) -> None:
        arr = np.asarray(d_kl_vals, dtype=np.float32).reshape(-1)
        if arr.size > 0:
            finite = arr[np.isfinite(arr)]
            if finite.size > 0:
                self.loop_kl_sum += float(np.sum(finite, dtype=np.float64))
                self.loop_kl_count += int(finite.size)
                cap = 262144
                if self._loop_kl_sample_count < cap:
                    take = min(int(finite.size), cap - self._loop_kl_sample_count)
                    self.loop_kl_samples.append(
                        np.array(finite[:take], dtype=np.float32, copy=True)
                    )
                    self._loop_kl_sample_count += take
        self.loop_early_exit_turns += int(early_exit_skipped)

    def record_infonce(self, ess_frac_arr: np.ndarray) -> None:
        arr = np.asarray(ess_frac_arr, dtype=np.float64).reshape(-1)
        if arr.size > 0:
            self.infonce_ess_frac_sum += float(np.sum(arr))
            self.infonce_roots += int(arr.size)

    def record_search_batch(self, **counts: float) -> None:
        for attr, key in (
            ("searched_turns", "n_searched"),
            ("tier1_resolved_turns", "n_tier1_resolved"),
            ("stage2_turns", "n_stage2"),
            ("live_wall_le3_turns", "n_lw3"),
            ("sashikomi_slots", "n_sashikomi"),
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
        n_ic = float(self.infonce_roots)
        if self.loop_kl_count > 0:
            loop_kl_mean = self.loop_kl_sum / float(self.loop_kl_count)
            if self.loop_kl_samples:
                loop_kl_p90 = float(np.percentile(np.concatenate(self.loop_kl_samples, axis=0), 90))
            else:
                loop_kl_p90 = 0.0
        else:
            loop_kl_mean = 0.0
            loop_kl_p90 = 0.0
        pre_exit_hard = self.hard_turns + self.loop_early_exit_turns
        loop_early_exit_rate = (
            float(self.loop_early_exit_turns) / float(pre_exit_hard) if pre_exit_hard > 0 else 0.0
        )
        return {
            "riichi_invalid_worlds": int(self.riichi_invalid_worlds),
            "riichi_invalid_world_rate": self.riichi_invalid_worlds / w_tot if w_tot > 0 else 0.0,
            "agari_cert_applied": int(self.agari_cert_applied),
            "bayes_ess_ratio": self.bayes_ess_ratio_sum / n_s if n_s > 0.0 else 1.0,
            "infonce_ess_frac": self.infonce_ess_frac_sum / n_ic if n_ic > 0.0 else 1.0,
            "jensen_gap": self.jensen_gap_sum / n_s if n_s > 0.0 else 0.0,
            "hard_turn_rate": h_t / d_t if d_t > 0 else 0.0,
            "tier1_resolve_rate": self.tier1_resolved_turns / h_t if h_t > 0 else 1.0,
            "search_calls": int(self.searched_turns),
            "search_overrides": int(self.search_overrides),
            "search_override_rate": self.search_overrides / n_s if n_s > 0.0 else 0.0,
            "search_purif_gamma": self.purif_gamma_sum / n_s if n_s > 0.0 else 1.0,
            "search_decision_turns": int(self.decision_turns),
            "search_hard_turns": int(self.hard_turns),
            "search_tier1_resolved_turns": int(self.tier1_resolved_turns),
            "search_stage2_turns": int(self.stage2_turns),
            "search_live_wall_le3_turns": int(self.live_wall_le3_turns),
            "search_sashikomi_slots": int(self.sashikomi_slots),
            "search_total_worlds_sampled": int(self.total_worlds_sampled),
            "opd_roots_dumped": int(self.opd_roots_dumped),
            "opd_shards_written": int(self.opd_shards_written),
            "loop_kl_mean": float(loop_kl_mean),
            "loop_kl_p90": float(loop_kl_p90),
            "loop_early_exit_rate": float(loop_early_exit_rate),
            "loop_early_exit_turns": int(self.loop_early_exit_turns),
        }
