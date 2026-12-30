"""Optimizer package facade preserving the original hydra3_tpu.optim module API."""

from __future__ import annotations

from .adamw_cautious import (
    _ADAMW_PACK_MAX_ELEMS,
    _cautious_adamw_packed,
    _cautious_adamw_tensor,
    _cautious_adamw_update,
)
from .grad_utils import (
    _NAP_W_OUT_CAP_KEYS,
    _V73_REGION_B_KEYS,
    OptMetrics,
    OptState,
    _apply_nap_gamma_decay,
    _apply_nap_w_out_cap,
    _is_belief_key,
    _is_smooth_gpa_active,
    _is_tied_core_layer_key,
    _is_zero_grad_wd_gated_key,
    _simbav2_row_l2_proj,
    init_opt_state,
    is_simbav2_row_unit,
    param_allows_wd,
    region_a_slice_counts,
    resolve_core_muon_lr_mult,
)
from .hyperball import optimizer_step, recover_gpa_primal_x
from .muon import (
    _muon_step_slices_batch,
    _ns_wide,
    _pion_s1_spectral_guard_batch,
    _polar_express_5_wide,
)
from .schedule import (
    edm2_power_ema_beta,
    edm2_sigma_rel_to_gamma,
    generation_schedule,
    resolve_opt_mode,
    scheduled_kl_ema_beta,
    scheduled_kl_unif,
    scheduled_lr,
    update_ema,
    v73_new_layer_lr_mult_for_gen,
)

__all__ = [
    "_ADAMW_PACK_MAX_ELEMS",
    "_NAP_W_OUT_CAP_KEYS",
    "_V73_REGION_B_KEYS",
    "OptMetrics",
    "OptState",
    "_apply_nap_gamma_decay",
    "_apply_nap_w_out_cap",
    "_cautious_adamw_packed",
    "_cautious_adamw_tensor",
    "_cautious_adamw_update",
    "_is_belief_key",
    "_is_smooth_gpa_active",
    "_is_tied_core_layer_key",
    "_is_zero_grad_wd_gated_key",
    "_muon_step_slices_batch",
    "_ns_wide",
    "_pion_s1_spectral_guard_batch",
    "_polar_express_5_wide",
    "_simbav2_row_l2_proj",
    "edm2_power_ema_beta",
    "edm2_sigma_rel_to_gamma",
    "generation_schedule",
    "init_opt_state",
    "is_simbav2_row_unit",
    "optimizer_step",
    "param_allows_wd",
    "recover_gpa_primal_x",
    "region_a_slice_counts",
    "resolve_core_muon_lr_mult",
    "resolve_opt_mode",
    "scheduled_kl_ema_beta",
    "scheduled_kl_unif",
    "scheduled_lr",
    "update_ema",
    "v73_new_layer_lr_mult_for_gen",
]

_SUBMODULES = ("grad_utils", "schedule", "adamw_cautious", "muon", "hyperball")


def __getattr__(name: str):
    if name.startswith("__"):
        raise AttributeError(name)
    from importlib import import_module

    for sub in _SUBMODULES:
        mod = import_module(f"{__name__}.{sub}")
        if hasattr(mod, name):
            val = getattr(mod, name)
            globals()[name] = val
            return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
