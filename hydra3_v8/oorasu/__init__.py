"""16-Profile 4-Player Oorasu QRE Solver, Contraction Certificate & Kingmaking Detector.

Pure NumPy vectorized implementation of Hydra3 v8 Deep Report #4 Part IV (§12-§16),
backed 1:1 by the machine-verified Lean 4 proofs in
`experiments/lean/HydraProofs/V8MultiplayerQreContract.lean`:

  - `sigmoid_lipschitz_quarter`: exact global 1/4-Lipschitz logistic sigmoid.
  - `thm79_qre_mixed_diff_lipschitz_bound`: exact mixed second-difference
    interaction matrix `M_{ij} = 0.25 * inv_tau_i * C_{ij}` (`M_{ii} = 0`)
    bounding `|F_i(p) - F_i(q)| <= sum_j M_{ij} |p_j - q_j|`.
  - `thm80_weighted_norm_contraction_unique_qre_and_aposteriori_bound`:
    strictly positive weight certificate `w > 0`, `M w <= c w` (`c < 1`) giving
    unique interior QRE `p*`, geometric Picard convergence, and exact a posteriori
    error bound `||p - p*||_w <= ||F(p) - p||_w / (1 - c)`.
  - `thm80_kingmaking_one_directional_corollary`: one-directional kingmaking
    admits certified strict contraction even when unweighted L_inf fails, paired
    with exact kingmaking width `K_{j->H}^eps` and opponent rationality sweeps.
  - `hydra_arena_utility_constant_sum_4p`: constant-sum verification for Hydra's
    4-player Arena utility `u = (1.0, 0.6, 0.0, -1.2)` (sum `0.4 = 2/5`).

Tensor conventions:
  - Payoff tensor `U` has shape `(4, 2, 2, 2, 2)` (single game) or
    `(B, 4, 2, 2, 2, 2)` (batched), indexed `U[..., i, a0, a1, a2, a3]` with
    seat `0` = Hero, seats `1, 2, 3` = opponents, and action `0` = fold/safe,
    `1` = push/attack.
  - Strategy vector `p` has shape `(4,)` or `(B, 4)` in `[0, 1]^4`, where `p[..., i]`
    is seat `i`'s probability of action `1` (push/attack).
  - Rationality `inv_tau = 1 / tau > 0` matches Lean's `1 / tau_i` scaling.
"""

from __future__ import annotations

import sys as _sys
import types as _types
from importlib import import_module as _import_module

from hydra3_v8.oorasu import payoff as _payoff
from hydra3_v8.oorasu import qre_solver as _qre_solver
from hydra3_v8.oorasu.payoff import (
    _FLIP_SIGN_TOL,
    _ONE_DIR_TOL,
    _WELL_COND_MIN_W,
    HYDRA_ARENA_CONSTANT_SUM,
    HYDRA_ARENA_UTILITY,
    NUM_ACTIONS,
    NUM_PLAYERS,
    NUM_PROFILES,
    ConstantSumCheckResult,
    KingmakingAnalysis,
    QreSolveResult,
    _broadcast_batch,
    _extract_action_tables,
    _normalize_payoffs,
    _normalize_seat_vec,
    _opponent_profile_weights,
    _qre_step_from_diff,
    _sq,
    aposteriori_qre_bound,
    compute_interaction_matrix,
    compute_mixed_diff_matrix,
    compute_unilateral_regret,
    expected_action_payoffs,
    expected_payoffs_and_advantages,
    qre_sigmoid,
    qre_step,
    verify_constant_sum_arena,
    weighted_norm,
)
from hydra3_v8.oorasu.qre_solver import (
    _resolvent_refine_batch,
    analyze_kingmaking,
    compute_contraction_certificate,
    solve_qre_4p,
)

_MISSING: object = object()
_PKG_NAME = "hydra3_v8.oorasu"
_SUBMODULE_PREFIX = "hydra3_v8.oorasu."
_SUBMODULES: tuple[str, ...] = ("payoff", "qre_solver")


def _collect_targets(self_mod: _types.ModuleType, name: str) -> list[_types.ModuleType]:
    loaded: list[_types.ModuleType] = []
    pkg_mod = (
        _sys.modules.get(_PKG_NAME) if _PKG_NAME in _sys.modules else _import_module(_PKG_NAME)
    )
    if isinstance(pkg_mod, _types.ModuleType):
        loaded.append(pkg_mod)
    for sub in _SUBMODULES:
        full_name = f"{_SUBMODULE_PREFIX}{sub}"
        mod = (
            _sys.modules.get(full_name) if full_name in _sys.modules else _import_module(full_name)
        )
        if isinstance(mod, _types.ModuleType):
            loaded.append(mod)
    loaded.extend((_payoff, _qre_solver))
    for mod_name, mod in list(_sys.modules.items()):
        if mod_name.startswith(_SUBMODULE_PREFIX) and isinstance(mod, _types.ModuleType):
            loaded.append(mod)
    targets: list[_types.ModuleType] = []
    seen: set[int] = set()
    for mod in loaded:
        mod_id = id(mod)
        if mod is self_mod or mod_id in seen:
            continue
        seen.add(mod_id)
        if name in mod.__dict__:
            targets.append(mod)
    return targets


def _restore_target_attr(
    mod: _types.ModuleType,
    name: str,
    existed_in_dict: bool,
    orig: object,
) -> None:
    if existed_in_dict:
        setattr(mod, name, orig)
    elif type(mod) is _types.ModuleType:
        mod.__dict__.pop(name, None)
    elif name in mod.__dict__ or (
        isinstance(mod.__dict__.get("_orig_sub_attrs"), dict)
        and name in mod.__dict__["_orig_sub_attrs"]
    ):
        delattr(mod, name)


class _OorasuReexportModule(_types.ModuleType):
    _orig_sub_attrs: dict[str, list[tuple[_types.ModuleType, bool, object]]]

    def __setattr__(self, name: str, value: object) -> None:
        if (name.startswith("__") and name.endswith("__")) or name == "_orig_sub_attrs":
            super().__setattr__(name, value)
            return
        targets = _collect_targets(self, name)
        orig_map: dict[str, list[tuple[_types.ModuleType, bool, object]]] | None = (
            self.__dict__.get("_orig_sub_attrs")
        )
        if orig_map is None:
            orig_map = {}
            object.__setattr__(self, "_orig_sub_attrs", orig_map)
        if name not in orig_map:
            saved: list[tuple[_types.ModuleType, bool, object]] = []
            for mod in targets:
                existed_in_dict = name in mod.__dict__
                orig_val = mod.__dict__[name] if existed_in_dict else getattr(mod, name, _MISSING)
                saved.append((mod, existed_in_dict, orig_val))
            if saved:
                orig_map[name] = saved
            for mod in targets:
                setattr(mod, name, value)
        else:
            saved = orig_map[name]
            if all(value is orig for _, _, orig in saved):
                for mod, existed_in_dict, orig in saved:
                    _restore_target_attr(mod, name, existed_in_dict, orig)
                orig_map.pop(name, None)
            else:
                saved_ids = {id(mod) for mod, _, _ in saved}
                for mod in targets:
                    if id(mod) not in saved_ids:
                        existed_in_dict = name in mod.__dict__
                        orig_val = (
                            mod.__dict__[name] if existed_in_dict else getattr(mod, name, _MISSING)
                        )
                        saved.append((mod, existed_in_dict, orig_val))
                        saved_ids.add(id(mod))
                for mod, _, _ in saved:
                    setattr(mod, name, value)
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if (name.startswith("__") and name.endswith("__")) or name == "_orig_sub_attrs":
            super().__delattr__(name)
            return
        orig_map: dict[str, list[tuple[_types.ModuleType, bool, object]]] | None = (
            self.__dict__.get("_orig_sub_attrs")
        )
        saved = orig_map.pop(name, None) if orig_map is not None else None
        if saved is not None:
            for mod, existed_in_dict, orig in saved:
                _restore_target_attr(mod, name, existed_in_dict, orig)
        if name in self.__dict__ or saved is None:
            super().__delattr__(name)


_module = _sys.modules[__name__]
object.__setattr__(_module, "_orig_sub_attrs", {})
_module.__class__ = _OorasuReexportModule

__all__ = [
    "HYDRA_ARENA_CONSTANT_SUM",
    "HYDRA_ARENA_UTILITY",
    "NUM_ACTIONS",
    "NUM_PLAYERS",
    "NUM_PROFILES",
    "_FLIP_SIGN_TOL",
    "_ONE_DIR_TOL",
    "_WELL_COND_MIN_W",
    "ConstantSumCheckResult",
    "KingmakingAnalysis",
    "QreSolveResult",
    "_broadcast_batch",
    "_extract_action_tables",
    "_normalize_payoffs",
    "_normalize_seat_vec",
    "_opponent_profile_weights",
    "_qre_step_from_diff",
    "_resolvent_refine_batch",
    "_sq",
    "analyze_kingmaking",
    "aposteriori_qre_bound",
    "compute_contraction_certificate",
    "compute_interaction_matrix",
    "compute_mixed_diff_matrix",
    "compute_unilateral_regret",
    "expected_action_payoffs",
    "expected_payoffs_and_advantages",
    "qre_sigmoid",
    "qre_step",
    "solve_qre_4p",
    "verify_constant_sum_arena",
    "weighted_norm",
]
