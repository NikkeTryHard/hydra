"""VR-3 host buffers and ABC distillation buffer storage."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import numpy as np

from ..config import VR2_AIVAT_CHANNELS
from .host_put import _BF16_NP_DTYPE, VR3_AIVAT_V28_CHANNELS


class Vr3HostBuffers:
    """Opt-in host-RAM storage for dynamic AIVAT-20/28, DrawCV-37, and 4-Cat Opp Q-Boost.

    Allocates strictly 0 bytes for every disabled feature (0 overhead on A1c..A5).
    """

    def __init__(
        self,
        num_cohorts: int,
        horizon: int,
        batch_per_cohort: int,
        *,
        enable_aivat: bool = False,
        aivat_cols: int = VR2_AIVAT_CHANNELS,
        enable_draw_cv37: bool = False,
        enable_opp_cv4_cat: bool = False,
    ) -> None:
        self.num_cohorts = int(num_cohorts)
        self.horizon = int(horizon)
        self.batch_per_cohort = int(batch_per_cohort)
        self.enable_aivat = bool(enable_aivat)
        self.aivat_cols = int(aivat_cols)
        if self.enable_aivat and self.aivat_cols not in (
            VR2_AIVAT_CHANNELS,
            VR3_AIVAT_V28_CHANNELS,
        ):
            raise ValueError(
                f"aivat_cols must be 20 or 28 when enable_aivat=True, got {self.aivat_cols}"
            )
        self.enable_draw_cv37 = bool(enable_draw_cv37)
        self.enable_opp_cv4_cat = bool(enable_opp_cv4_cat)

        c, t, bc = self.num_cohorts, self.horizon, self.batch_per_cohort
        self.aivat_delta: np.ndarray | None = (
            np.zeros((c, t, bc, 4, self.aivat_cols), dtype=np.float32)
            if self.enable_aivat
            else None
        )
        self.draw_u37_u8: np.ndarray | None = (
            np.zeros((c, t, bc, 37), dtype=np.uint8) if self.enable_draw_cv37 else None
        )
        self.draw_obs_tile37: np.ndarray | None = (
            np.full((c, t, bc), -1, dtype=np.int8) if self.enable_draw_cv37 else None
        )
        self.draw_is_new: np.ndarray | None = (
            np.zeros((c, t, bc), dtype=np.uint8) if self.enable_draw_cv37 else None
        )
        self.draw_seat: np.ndarray | None = (
            np.zeros((c, t, bc), dtype=np.uint8) if self.enable_draw_cv37 else None
        )
        self.opp_cv4_cat_tb: np.ndarray | None = (
            np.zeros((t, c * bc, 4), dtype=np.float32) if self.enable_opp_cv4_cat else None
        )

    @property
    def allocated_bytes(self) -> int:
        total = 0
        for arr in (
            self.aivat_delta,
            self.draw_u37_u8,
            self.draw_obs_tile37,
            self.draw_is_new,
            self.draw_seat,
            self.opp_cv4_cat_tb,
        ):
            if arr is not None:
                total += int(arr.nbytes)
        return total

    def copy_step_from_views(self, cohort: int, tick: int, views: Mapping[str, Any]) -> None:
        """Copy one rollout tick's AIVAT (20 or 28 cols) and optional DrawCV-37 fields in-place."""
        if self.aivat_delta is not None:
            key = (
                "aivat_delta28" if self.aivat_cols == VR3_AIVAT_V28_CHANNELS else "aivat_step_delta"
            )
            src = views.get(key)
            if src is None and key == "aivat_delta28":
                src = views.get("aivat_step_delta")
            if src is not None:
                np.copyto(self.aivat_delta[cohort, tick], src)
        if self.enable_draw_cv37:
            assert (
                self.draw_u37_u8 is not None
                and self.draw_obs_tile37 is not None
                and self.draw_is_new is not None
                and self.draw_seat is not None
            )
            if "draw_u37_u8" in views:
                np.copyto(self.draw_u37_u8[cohort, tick], views["draw_u37_u8"])
            if "draw_obs_tile37" in views:
                np.copyto(self.draw_obs_tile37[cohort, tick], views["draw_obs_tile37"])
            if "draw_is_new" in views:
                np.copyto(self.draw_is_new[cohort, tick], views["draw_is_new"])
            if "draw_seat" in views:
                np.copyto(self.draw_seat[cohort, tick], views["draw_seat"])

    def merged_draw_cv37_tb(self) -> dict[str, np.ndarray] | None:
        """Return `[T, C*Bc, ...]` views of DrawCV-37 arrays (or None when disabled)."""
        if not self.enable_draw_cv37:
            return None
        assert (
            self.draw_u37_u8 is not None
            and self.draw_obs_tile37 is not None
            and self.draw_is_new is not None
            and self.draw_seat is not None
        )
        t = self.horizon
        b_tot = self.num_cohorts * self.batch_per_cohort
        return {
            "draw_u37_u8": np.swapaxes(self.draw_u37_u8, 0, 1).reshape(t, b_tot, 37),
            "draw_obs_tile37": np.swapaxes(self.draw_obs_tile37, 0, 1).reshape(t, b_tot),
            "draw_is_new": np.swapaxes(self.draw_is_new, 0, 1).reshape(t, b_tot),
            "draw_seat": np.swapaxes(self.draw_seat, 0, 1).reshape(t, b_tot),
        }


class AbcDistillBuffers:
    """Opt-in compact BF16 storage for ABC-1b (`Q_pub_rank4`) and ABC-2 (`ActorVH` soft distill).

    Allocates strictly 0 bytes when both `enable_qpub=False` and `enable_vh_blend=False`
    (0 overhead on A1c..A5). At 65,536 decisions: `priv_q_rank4_probs` = 16.0 MiB BF16
    (or 0.5 MiB for `taken_only`), `priv_v_rank4_probs` = 2.0 MiB BF16,
    `priv_v_hlg_probs` = 2.625 MiB BF16.
    """

    def __init__(
        self,
        num_groups: int,
        batch_micro: int,
        *,
        enable_qpub: bool = False,
        qpub_mode: str = "beh_p0",
        enable_vh_blend: bool = False,
    ) -> None:
        self.num_groups = int(num_groups)
        self.batch_micro = int(batch_micro)
        self.enable_qpub = bool(enable_qpub)
        self.qpub_mode = str(qpub_mode).strip().lower()
        self.enable_vh_blend = bool(enable_vh_blend)

        g, bm = self.num_groups, self.batch_micro
        if self.enable_qpub:
            if self.qpub_mode == "taken_only":
                self.priv_q_rank4_probs: np.ndarray | None = np.zeros(
                    (g, bm, 4), dtype=_BF16_NP_DTYPE
                )
            else:
                self.priv_q_rank4_probs = np.zeros((g, bm, 32, 4), dtype=_BF16_NP_DTYPE)
        else:
            self.priv_q_rank4_probs = None

        if self.enable_vh_blend:
            self.priv_v_rank4_probs: np.ndarray | None = np.zeros(
                (g, bm, 4, 4), dtype=_BF16_NP_DTYPE
            )
            self.priv_v_hlg_probs: np.ndarray | None = np.zeros((g, bm, 21), dtype=_BF16_NP_DTYPE)
        else:
            self.priv_v_rank4_probs = None
            self.priv_v_hlg_probs = None

    @property
    def allocated_bytes(self) -> int:
        total = 0
        for arr in (
            self.priv_q_rank4_probs,
            self.priv_v_rank4_probs,
            self.priv_v_hlg_probs,
        ):
            if arr is not None:
                total += int(arr.nbytes)
        return total

    def store_group(
        self,
        group_idx: int,
        *,
        priv_q_rank4_probs: np.ndarray | None = None,
        priv_v_rank4_probs: np.ndarray | None = None,
        priv_v_hlg_probs: np.ndarray | None = None,
    ) -> None:
        """Write one microbatch group's detached `privq_ema` teacher distributions in BF16."""
        if self.priv_q_rank4_probs is not None and priv_q_rank4_probs is not None:
            self.priv_q_rank4_probs[group_idx] = np.asarray(
                priv_q_rank4_probs, dtype=_BF16_NP_DTYPE
            )
        if self.priv_v_rank4_probs is not None and priv_v_rank4_probs is not None:
            self.priv_v_rank4_probs[group_idx] = np.asarray(
                priv_v_rank4_probs, dtype=_BF16_NP_DTYPE
            )
        if self.priv_v_hlg_probs is not None and priv_v_hlg_probs is not None:
            self.priv_v_hlg_probs[group_idx] = np.asarray(priv_v_hlg_probs, dtype=_BF16_NP_DTYPE)

    def to_device(
        self, device: jax.Device
    ) -> tuple[jax.Array | None, jax.Array | None, jax.Array | None]:
        """Transfer active BF16 distillation buffers to `device` (None for disabled fields)."""
        pq = (
            jax.device_put(self.priv_q_rank4_probs, device)
            if self.priv_q_rank4_probs is not None
            else None
        )
        pv = (
            jax.device_put(self.priv_v_rank4_probs, device)
            if self.priv_v_rank4_probs is not None
            else None
        )
        ph = (
            jax.device_put(self.priv_v_hlg_probs, device)
            if self.priv_v_hlg_probs is not None
            else None
        )
        return pq, pv, ph
