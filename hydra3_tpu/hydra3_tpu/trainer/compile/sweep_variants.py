from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .compiled_fns import CompileInputs


@dataclass
class SweepVariantsFns:
    sweep_and_gae_compact_fn: Any
    sweep_and_gae_ema_compact_fn: Any
    sweep_and_gae_ema_compact_sp_fn: Any
    sweep_and_gae_full_fn: Any
    sweep_and_gae_no_ema_fn: Any


def build_sweep_variants(inputs: CompileInputs, *, _make_sweep_and_gae_fn: Any) -> SweepVariantsFns:
    sweep_and_gae_full_fn = _make_sweep_and_gae_fn(run_actor_ema=True)
    sweep_and_gae_no_ema_fn = _make_sweep_and_gae_fn(run_actor_ema=False)
    sweep_and_gae_compact_fn = sweep_and_gae_full_fn
    sweep_and_gae_ema_compact_fn = (
        _make_sweep_and_gae_fn(run_actor_ema=True, ema_compact_groups=inputs._ema_compact_groups)
        if inputs._can_compact_ema
        else None
    )
    sweep_and_gae_ema_compact_sp_fn = (
        sweep_and_gae_ema_compact_fn
        if (inputs._can_compact_ema and inputs._ema_compact_groups_sp == inputs._ema_compact_groups)
        else (
            _make_sweep_and_gae_fn(
                run_actor_ema=True, ema_compact_groups=inputs._ema_compact_groups_sp
            )
            if inputs._ema_compact_groups_sp > 0
            else None
        )
    )
    return SweepVariantsFns(
        sweep_and_gae_compact_fn=sweep_and_gae_compact_fn,
        sweep_and_gae_ema_compact_fn=sweep_and_gae_ema_compact_fn,
        sweep_and_gae_ema_compact_sp_fn=sweep_and_gae_ema_compact_sp_fn,
        sweep_and_gae_full_fn=sweep_and_gae_full_fn,
        sweep_and_gae_no_ema_fn=sweep_and_gae_no_ema_fn,
    )
