"""Phase 4C Design-C Mega-Batched TPU Search & K=1 Online OPD Engine.

Plugs into the 14m Dual-512 Pallas forward API (`forward_model`, `RolloutInferParams`,
`PUBLIC_WIRE_WIDTH=128`, `PRIV_EXTRA_COLS=16`):
- Strictly public VoI trigger (`compute_hard_turn_mask`) & Tier-1 escalation gate
  (`select_stage2_escalation`) with 0% hidden-state selection bias.
- Shared-public broadcast Stage-1 PrivQ forward (`make_stage1_privq_broadcast_fn`),
  running Event-GRU once on `G = B_wave // K` roots.
- 12-step bisection Kish-ESS Bayes weights (`compute_ess_bayes_weights`), Rao-Blackwellized
  CV, Action-Specific Gumbel Completed-Q, Theorem-G4 Jensen Gap, Obscuro Soft Margin
  Purification, Dual-KL God Equation (`CertBottom`/`CertTop` hard masks), and KataGo `w_surp`.
- Full-support 32-action analytical asymmetric clipped `0.85 SRKL(0.10) + 0.15 SKL(0.10)`
  OPD loss (`opd_skew_kl_loss`) & holdout override calibration slope canary.
"""

from __future__ import annotations

from importlib import import_module as _import_module
from re import findall as _findall
from typing import Any as _Any

from .search_opd._facade import install_forwarder as _install_forwarder

_EXPORTS_BY_NAME: dict[str, str] = {
    **dict.fromkeys(
        _findall(
            r"\S+",
            "Any Callable DESC_COL_ACTION_ID DESC_COL_DECLARE_RIICHI DESC_COL_DRAWN_DISCARD "
            "DESC_COL_KIND DESC_COL_PRIMARY_FACE DESC_COL_PRIMARY_RED EvalInferParams KIND_ANKAN "
            "KIND_CHI KIND_DAIMINKAN KIND_DISCARD KIND_KAKAN KIND_PASS KIND_PON "
            "KIND_RIICHI_DISCARD KIND_RON KIND_TSUMO KIND_TSUMOGIRI MAX_ACTIONS_BK NamedTuple "
            "PRIV_EXTRA_COLS PUBLIC_WIRE_WIDTH ParamsDict PublicTurnFlags RolloutInferParams "
            "SEQ_LEN TOK_HERO_SEAT_ROW TOK_MATCH_COL_CERT_BOTTOM TOK_MATCH_COL_CERT_TOP "
            "TOK_MATCH_COL_IS_HAITEI TOK_MATCH_COL_LIVE_WALL TOK_MATCH_COL_LIVE_WALL_LT4 "
            "TOK_MATCH_COL_MAX_OPP_MELDS TOK_MATCH_COL_OORASU TOK_MATCH_COL_OPP_RIICHI_ANY "
            "TOK_MATCH_COL_ROUND_IDX2 TOK_MATCH_COL_ROUND_IDX3 TOK_MATCH_COL_ROUND_SOUTH "
            "TOK_MATCH_COL_ROUND_WEST TOK_MATCH_COL_SOUTH_PLUS TOK_MATCH_COL_STILL_4TH_ENDS "
            "TOK_MATCH_COL_WEST_CONT TOK_MATCH_ROW TOK_OPP_SEAT_SLICE TOK_SEAT_COL_RIICHI "
            "V72ModelConfig _CachedEventGruOp _EVENT_GRU_KEYS _NEG_INF_MASK "
            "_masked_log_softmax_probs _same_tile_discard_twin_mask _select_event_gru_fused_40_op "
            "_tokens_to_f32 _valid_mask _weighted_pair_var compute_ess_bayes_weights "
            "compute_hard_turn_mask eval_infer_params_to_dict event_gru_forward "
            "extract_public_turn_flags forward_model jax jnp lax make_stage1_privq_broadcast_fn "
            "select_stage2_escalation",
        ),
        ".search_opd.primitives",
    ),
    **dict.fromkeys(
        _findall(
            r"\S+",
            "PurifiedSearchTarget _merge_twin_logits _pairwise_discard_twins _soft_value_star",
        ),
        ".search_opd.target_types",
    ),
    **dict.fromkeys(("compute_purified_search_target",), ".search_opd.target"),
    **dict.fromkeys(
        _findall(
            r"\S+",
            "Literal grpd_advantage_gate opd_override_calibration_slope opd_skew_kl_loss "
            "opd_skew_kl_per_row overload purify_hard_topk_support",
        ),
        ".search_opd.loss",
    ),
}


def __getattr__(name: str) -> _Any:
    mod = _EXPORTS_BY_NAME.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(_import_module(mod, __package__), name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS_BY_NAME))


_install_forwarder(
    __name__, __package__, _EXPORTS_BY_NAME, ("primitives", "target_types", "target", "loss")
)
