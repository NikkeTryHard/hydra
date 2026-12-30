"""Cohesive stages of the trainer per-generation rollout, sweep, update, and telemetry pipeline."""

from __future__ import annotations

from .state import GenerationState

__all__ = ["GenerationState"]
