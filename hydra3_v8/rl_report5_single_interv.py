"""Deep Report #5 (sections 2-5): Rao-Blackwellized Single-Intervention Pure-V PPO.

Pure-NumPy, vectorized implementation aligned 1:1 with the machine-verified Lean 4
theorems in `experiments/lean/HydraProofs/V8Report5RlEstimator.lean` (Theorems 82-86)
and `experiments/lean/HydraProofs/V8Report5RegAndRepr.lean` (Theorems 87-88):

1. Theorem 82 & section 2.3 (`CategoryBudgetSpec`, `TableExplorationState`,
   `query_table_intervention`, `step_table_scheduler`, `reset_completed_tables`,
   `begin_rollout_segment`): predictable geometric category budgets and persistent
   physical-table single-U interval scheduling equivalent to conditional hazard
   `h_t = alpha_t / (1 - A_{t-1})`, plus section 4.4 conditional chunk weighting.
2. Theorem 83 & section 3.1: two-scalar nonnegative recurrence `D_t = (1 - A_t) + B_t`
   continuing hypothetical accumulation after realized intervention, guaranteeing
   `0 < W_t = 1 / D_t <= 1 / (1 - eps)` independent of horizon.
3. Theorem 84 & section 3.2 (`compute_ess_metrics`): defensive-mixture population ESS
   lower bound `(E_q[W_T])^2 / E_q[W_T^2] >= 1 - eps`.
4. Section 2.4 & Theorem 86 (`build_balanced_gate_policy`, `match_strict_riichi_dama_pairs`,
   `partial_gate_policy_from_z`, `partial_gate_score`): balanced binary-gate exploratory
   policy with exact partial-mass Fisher `H = m * p * (1 - p)` and strict MahCu
   Riichi/dama pair matching preserving face, red-5 identity, and discard provenance.
5. Theorems 85 & 87 & section 5 (`compute_intervention_responsibilities`,
   `compute_rnad_gate_kl_term`, `compute_gate_gradient_replacement`): Rao-Blackwellized
   intervention responsibilities `psi_t = alpha_t * L_t / D_T`, exact reverse-KL gate
   derivative `K_gate = (z - z_ref) + K_1 - K_0`, and non-double-counting regularized
   natural-gradient replacement.
6. Theorem 88 & sections 3.3 & 4.3 (`compute_corrected_ppo_surrogate`,
   `compute_prefix_weighted_semi_mdp_gae`): four-policy external PPO surrogate weighting,
   prefix-weighted reverse-KL, prefix-weighted 4-seat semi-MDP GAE, and frozen-hanchan
   reference cohort evaluation (`FrozenHanchanRecord`, `evaluate_frozen_hanchan_cohort`).
"""

from __future__ import annotations

from hydra3_v8.rl import single_interv as _impl

ACTION_DISCARD_FIRST = _impl.ACTION_DISCARD_FIRST
ACTION_DISCARD_LAST = _impl.ACTION_DISCARD_LAST
ACTION_SELF_KAN_FIRST = _impl.ACTION_SELF_KAN_FIRST
ACTION_SELF_KAN_LAST = _impl.ACTION_SELF_KAN_LAST
ACTION_TSUMOGIRI = _impl.ACTION_TSUMOGIRI
ACTION_RIICHI_LEGACY = _impl.ACTION_RIICHI_LEGACY
ACTION_TSUMO = _impl.ACTION_TSUMO
ACTION_RON = _impl.ACTION_RON
ACTION_PON = _impl.ACTION_PON
ACTION_PON_RED = _impl.ACTION_PON_RED
ACTION_OPEN_KAN = _impl.ACTION_OPEN_KAN
ACTION_CHI_FIRST = _impl.ACTION_CHI_FIRST
ACTION_CHI_LAST = _impl.ACTION_CHI_LAST
ACTION_PASS = _impl.ACTION_PASS
ACTION_KYUUSHU = _impl.ACTION_KYUUSHU
ACTION_DUMMY = _impl.ACTION_DUMMY
ACTION_RIICHI_DISCARD_FIRST = _impl.ACTION_RIICHI_DISCARD_FIRST
ACTION_RIICHI_DISCARD_LAST = _impl.ACTION_RIICHI_DISCARD_LAST
ACTION_RIICHI_TSUMOGIRI = _impl.ACTION_RIICHI_TSUMOGIRI
NUM_ACTIONS_V71 = _impl.NUM_ACTIONS_V71

TILE37_RED_5M = _impl.TILE37_RED_5M
TILE37_RED_5P = _impl.TILE37_RED_5P
TILE37_RED_5S = _impl.TILE37_RED_5S

CAT_NONE = _impl.CAT_NONE
CAT_RIICHI_DAMA = _impl.CAT_RIICHI_DAMA
CAT_CALL_PASS = _impl.CAT_CALL_PASS
CAT_MUST_PUSH = _impl.CAT_MUST_PUSH
CAT_KAN = _impl.CAT_KAN

_LOG_TWO = _impl._LOG_TWO

tile37_to_face = _impl.tile37_to_face
tile37_is_red = _impl.tile37_is_red
CategoryBudgetSpec = _impl.CategoryBudgetSpec
TableExplorationState = _impl.TableExplorationState
reset_completed_tables = _impl.reset_completed_tables
begin_rollout_segment = _impl.begin_rollout_segment
InterventionQuery = _impl.InterventionQuery
query_table_intervention = _impl.query_table_intervention
SchedulerStepResult = _impl.SchedulerStepResult
step_table_scheduler = _impl.step_table_scheduler
BalancedGatePolicy = _impl.BalancedGatePolicy
build_balanced_gate_policy = _impl.build_balanced_gate_policy
partial_gate_policy_from_z = _impl.partial_gate_policy_from_z
partial_gate_score = _impl.partial_gate_score
StrictRiichiDamaMatch = _impl.StrictRiichiDamaMatch
_decode_mahcu_discard_attributes = _impl._decode_mahcu_discard_attributes
match_strict_riichi_dama_pairs = _impl.match_strict_riichi_dama_pairs
CorrectedPPOSurrogateResult = _impl.CorrectedPPOSurrogateResult
compute_corrected_ppo_surrogate = _impl.compute_corrected_ppo_surrogate
compute_prefix_weighted_semi_mdp_gae = _impl.compute_prefix_weighted_semi_mdp_gae
EssMetrics = _impl.EssMetrics
compute_ess_metrics = _impl.compute_ess_metrics
compute_intervention_responsibilities = _impl.compute_intervention_responsibilities
compute_balanced_gate_delta_hat = _impl.compute_balanced_gate_delta_hat
compute_within_group_kl = _impl.compute_within_group_kl
compute_rnad_gate_kl_term = _impl.compute_rnad_gate_kl_term
compute_gate_gradient_replacement = _impl.compute_gate_gradient_replacement
FrozenHanchanRecord = _impl.FrozenHanchanRecord
FrozenHanchanCohortSummary = _impl.FrozenHanchanCohortSummary
evaluate_frozen_hanchan_cohort = _impl.evaluate_frozen_hanchan_cohort
