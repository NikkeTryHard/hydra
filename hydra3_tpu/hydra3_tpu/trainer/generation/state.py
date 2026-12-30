"""Typed per-generation state for the Hydra3 trainer generation stages."""

from __future__ import annotations

from dataclasses import dataclass

from .state_capture import CaptureState
from .state_rollout import RolloutRuntimeState
from .state_setup import RolloutSetupState
from .state_sweep import SweepState
from .state_telemetry import TelemetryState
from .state_updates import UpdateState


@dataclass
class GenerationState(
    RolloutSetupState,
    RolloutRuntimeState,
    CaptureState,
    SweepState,
    UpdateState,
    TelemetryState,
):
    """Mutable per-generation state carried across semantic generation stages."""
