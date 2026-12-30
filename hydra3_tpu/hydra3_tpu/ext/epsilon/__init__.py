"""Epsilon-Prism v760 external opponent engine package."""

from __future__ import annotations

from ..epsilon_vmem import pack_eps_dict_to_2d
from . import encoder, infer, policy_head, weights
from .policy_head import epsilon_forward_single

for _mod in (weights, encoder, policy_head, infer):
    for _name in dir(_mod):
        if not _name.startswith("__"):
            globals()[_name] = getattr(_mod, _name)

__all__ = [
    "EPS_ATTN_DIM",
    "EPS_CAND_CODES",
    "EPS_EXPECTED_PARAMS",
    "EPS_EXPECTED_TENSORS",
    "EPS_FFN",
    "EPS_FIXED",
    "EPS_GATE_KINDS",
    "EPS_HEADS",
    "EPS_HEAD_DIM",
    "EPS_HIDDEN",
    "EPS_MAX_ACTIONS",
    "EPS_MAX_EVENTS",
    "EPS_MAX_SEQ",
    "EPS_MAX_TRANS",
    "EpsilonPrismParams",
    "count_epsilon_params",
    "eps_pack_2d_spec",
    "epsilon_forward_batch",
    "epsilon_forward_single",
    "epsilon_prism_forward",
    "get_epsilon_forward_jit",
    "load_epsilon_params",
    "load_epsilon_v760_params",
    "load_epsilon_weights",
    "pack_eps_dict_to_2d",
]
