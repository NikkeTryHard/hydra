"""Fast CPU unit tests for `hydra3_tpu/hydra3_tpu/single_interv.py` (Report #5 §§2-5).

Verifies Lean 4 Theorems 82-88, exact numerical parity with
`hydra3_v8/rl_report5_single_interv.py`, FP32 (`x64=False`) stress stability at
`k = 100` and `log pi_0 = -100`, all 4 semantic gates, Trust-Region clamping,
Reverse-KL Theorem 87 FD derivatives, and zero dot/MXU ops in lowered XLA HLO.
"""

# ruff: noqa: E402
from __future__ import annotations

import ast
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
for _p in (str(_TPU_PKG_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.single_interv import (
    CAT_CALL_PASS,
    CAT_KAN_DECLINE,
    CAT_NONE,
    CAT_PUSH_RETREAT,
    CAT_RIICHI_DAMA,
    GATE_G0,
    GATE_G1,
    GATE_OUT,
    RBGateSurrogateOut,
    SingleIntervConfig,
    TableExplorationState,
    _masked_lse_diff,
    begin_rollout_segment,
    compute_balanced_gate_delta_hat,
    compute_rb_gate_surrogate,
    compute_segment_weights_and_rb_psi,
    detect_semantic_gates_dense_bk,
    init_table_exploration_state,
    reset_completed_tables,
    sample_single_intervention_dense_bk,
)

from hydra3_v8 import rl_report5_single_interv as v8_si

_SINGLE_INTERV_PATH = _TPU_PKG_ROOT / "hydra3_tpu" / "single_interv.py"


def _make_empty_batch(
    B: int, K: int = 32, C: int = 128
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Allocate clean zeroed `(pi0_bk, legal_bk, desc_bk, tok_pub)` synthetic buffers."""
    pi0 = np.zeros((B, K), dtype=np.float32)
    legal = np.zeros((B, K), dtype=bool)
    desc = np.full((B, K, 16), -1, dtype=np.int8)
    tok = np.zeros((B, 39, C), dtype=np.float32)
    return pi0, legal, desc, tok


def _set_cand(
    desc: np.ndarray,
    legal: np.ndarray,
    pi0: np.ndarray,
    b: int,
    k: int,
    *,
    kind: int,
    face: int = -1,
    red: int = 0,
    from_draw: int = 0,
    decl_riichi: int = 0,
    prob: float = 0.0,
) -> None:
    desc[b, k, 0] = k
    desc[b, k, 1] = kind
    desc[b, k, 3] = face
    desc[b, k, 4] = red
    desc[b, k, 5] = from_draw
    desc[b, k, 6] = decl_riichi
    legal[b, k] = True
    pi0[b, k] = prob


def _probs_to_logp(pi0: np.ndarray, legal: np.ndarray) -> np.ndarray:
    out = np.full(pi0.shape, -1.0e30, dtype=np.float32)
    mask = legal & (pi0 > 0.0)
    out[mask] = np.log(pi0[mask]).astype(np.float32)
    return out


def test_no_hydra3_v8_import_and_config_guards() -> None:
    """Keep `hydra3_tpu/single_interv.py` 100% self-contained and validate config bounds."""
    tree = ast.parse(_SINGLE_INTERV_PATH.read_text("utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("hydra3_v8"), (
                    f"Forbidden hydra3_v8 import at line {node.lineno}"
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("hydra3_v8"), (
                f"Forbidden hydra3_v8 from-import at line {node.lineno}"
            )

    cfg = SingleIntervConfig()
    assert math.isclose(cfg.eps, 0.25, rel_tol=0.0, abs_tol=1.0e-12)
    assert math.isclose(cfg.max_weight, 4.0 / 3.0, rel_tol=0.0, abs_tol=1.0e-12)
    assert math.isclose(cfg.min_ess_frac, 0.75, rel_tol=0.0, abs_tol=1.0e-12)

    bad_kwargs_list: list[dict[str, object]] = [
        {"eps_cats": (0.0, 0.0, 0.0, 0.0)},
        {"eps_cats": (0.30, 0.30, 0.30, 0.10)},
        {"eps_cats": (-0.01, 0.10, 0.10, 0.05)},
        {"hazards": (0.0, 0.25, 0.25, 0.50)},
        {"hazards": (1.2, 0.25, 0.25, 0.50)},
        {"min_gate_mass": -0.01},
        {"min_arm_prob": 0.6},
        {"rb_kappa": -0.1},
        {"rb_c_scale": 0.0},
        {"rb_delta_z_max": 0.0},
    ]
    for kwargs in bad_kwargs_list:
        raised = False
        try:
            SingleIntervConfig(**kwargs)  # type: ignore[arg-type]
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for invalid config {kwargs}"


def test_state_lifecycle_and_cross_gen_segment_scan() -> None:
    """Verify state init/reset/segment snapshot and cross-gen §4.4 reverse-scan invariants."""
    st = init_table_exploration_state(4)
    assert st.a_cum.shape == (4,) and st.cat_k.shape == (4, 4)
    assert bool(jnp.all(st.a_cum == 0.0))
    assert bool(jnp.all(jnp.isneginf(st.log_b_cum)))
    assert bool(jnp.all(jnp.isneginf(st.log_b_seg)))
    assert bool(jnp.all(~st.intervened)) and bool(jnp.all(~st.seg_spent_at_start))

    # Populate non-zero state across 4 tables, reset only tables 1 and 3.
    st_live = TableExplorationState(
        a_cum=jnp.array([0.10, 0.18, 0.20, 0.05], dtype=jnp.float32),
        log_b_cum=jnp.array([-2.0, -1.5, -0.5, -3.0], dtype=jnp.float32),
        a_start=jnp.array([0.04, 0.10, 0.12, 0.0], dtype=jnp.float32),
        log_b_seg=jnp.array([-2.5, -1.8, -0.9, -3.0], dtype=jnp.float32),
        cat_k=jnp.array([[2, 1, 0, 0], [3, 2, 1, 0], [1, 1, 2, 1], [0, 0, 0, 1]], dtype=jnp.int32),
        intervened=jnp.array([False, True, True, False]),
        seg_spent_at_start=jnp.array([False, False, True, False]),
    )
    st_reset = reset_completed_tables(st_live, jnp.array([False, True, False, True]))
    np.testing.assert_allclose(np.asarray(st_reset.a_cum), [0.10, 0.0, 0.20, 0.0])
    assert bool(jnp.isneginf(st_reset.log_b_cum[1])) and bool(jnp.isneginf(st_reset.log_b_cum[3]))
    assert float(st_reset.log_b_cum[0]) == -2.0 and float(st_reset.log_b_cum[2]) == -0.5
    np.testing.assert_array_equal(np.asarray(st_reset.cat_k[1]), [0, 0, 0, 0])
    np.testing.assert_array_equal(np.asarray(st_reset.cat_k[2]), [1, 1, 2, 1])
    np.testing.assert_array_equal(np.asarray(st_reset.intervened), [False, False, True, False])

    st_seg = begin_rollout_segment(st_reset)
    np.testing.assert_allclose(np.asarray(st_seg.a_start), np.asarray(st_reset.a_cum))
    np.testing.assert_array_equal(
        np.asarray(st_seg.seg_spent_at_start), np.asarray(st_reset.intervened)
    )
    assert bool(jnp.all(jnp.isneginf(st_seg.log_b_seg)))

    # Cross-gen reverse scan: table 0 spent at start then finishes at t=1 and starts fresh at t=2..3.
    # Table 1 unspent at start (a_start=0.20) with extreme L_t=1000 at t=1 so sum(psi) stays <= 1.
    a_start_1 = 0.20
    a_end_1 = 0.22
    alpha_seg_1 = 0.02 / (1.0 - a_start_1)
    log_al_1 = math.log(alpha_seg_1 * 1000.0)
    log_d_1 = math.log((1.0 - a_end_1) / (1.0 - a_start_1) + alpha_seg_1 * 1000.0)

    log_d_after = jnp.array(
        [
            [0.0, math.log(1.0)],
            [0.0, log_d_1],
            [math.log(0.98 + 0.04), log_d_1],
            [math.log(0.96 + 0.04 + 0.06), log_d_1],
        ],
        dtype=jnp.float32,
    )
    log_alpha_seg_l = jnp.array(
        [
            [-jnp.inf, -jnp.inf],
            [-jnp.inf, log_al_1],
            [math.log(0.04), -jnp.inf],
            [math.log(0.06), -jnp.inf],
        ],
        dtype=jnp.float32,
    )
    done_hanchan = jnp.array(
        [
            [False, False],
            [True, False],
            [False, False],
            [False, True],
        ],
        dtype=jnp.bool_,
    )
    spent_init = jnp.array([True, False], dtype=jnp.bool_)
    spent_tb = jnp.array(
        [[True, False], [True, False], [False, False], [False, False]], dtype=jnp.bool_
    )

    w_1d, psi_1d = compute_segment_weights_and_rb_psi(
        log_d_after, log_alpha_seg_l, done_hanchan, spent_init
    )
    w_2d, psi_2d = compute_segment_weights_and_rb_psi(
        log_d_after, log_alpha_seg_l, done_hanchan, spent_tb
    )
    np.testing.assert_allclose(np.asarray(w_1d), np.asarray(w_2d), atol=1.0e-7)
    np.testing.assert_allclose(np.asarray(psi_1d), np.asarray(psi_2d), atol=1.0e-7)

    # Pre-spent segment (t=0,1 on table 0) gets exact w=1, psi=0; fresh segment (t=2,3) gets exact w, psi.
    np.testing.assert_allclose(np.asarray(w_1d[:2, 0]), [1.0, 1.0], atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(psi_1d[:2, 0]), [0.0, 0.0], atol=1.0e-7)
    expected_d_fresh = 0.96 + 0.04 + 0.06
    np.testing.assert_allclose(np.asarray(w_1d[2:, 0]), [1.0 / expected_d_fresh] * 2, rtol=1.0e-6)
    np.testing.assert_allclose(
        np.asarray(psi_1d[2:, 0]), [0.04 / expected_d_fresh, 0.06 / expected_d_fresh], rtol=1.0e-6
    )
    # Cross-gen unspent table 1 with L_t=1000 still satisfies sum(psi) < 1.0 strictly!
    assert 0.0 < float(psi_1d[1, 1]) < 1.0
    assert float(jnp.sum(psi_1d[:, 1])) < 1.0
    assert 0.0 < float(w_1d[0, 1]) <= 4.0 / 3.0


def test_semantic_gate_detector_all_4_categories_and_edge_cases() -> None:
    """Verify all 4 disjoint semantic gates, strict matching, Win exclusion, and held-out mask."""
    # Batch of 11 distinct scenarios:
    # 0: Cat 0 Riichi vs Dama (multiple pairs -> picks max mass; ignores red-5/from_draw mismatch)
    # 1: Cat 0 rejected by require_dama_yaku=True -> falls through to Cat 2 Push vs Retreat!
    # 2: Cat 1 Call (CHI/PON/DAIMINKAN) vs Pass
    # 3: Cat 2 Push vs Retreat with multi-opp threats (opp1 riichi + opp2 2 open melds, opp3 calm)
    # 4: Cat 2 with NO opp threat -> ineligible
    # 5: Cat 3 Kan (ANKAN/KAKAN) vs Decline
    # 6: Win exclusion (RON alongside Call vs Pass) -> ineligible
    # 7: Win exclusion (TSUMO alongside Riichi vs Dama + Kan) -> ineligible
    # 8: Cat 0 low mass (< min_gate_mass) -> rejected
    # 9: Cat 1 degenerate arm (min(p, 1-p) < min_arm_prob) -> rejected
    # 10: Cat 2 East-1 vs South-1 restriction when push_require_south_or_oorasu=True
    B = 11
    pi0, legal, desc, tok = _make_empty_batch(B)

    # Row 0: Cat 0 with red-5 mismatch, from_draw mismatch, and two valid pairs (pair B has larger mass).
    # Face 4 (5m): black tedashi dama (slot 0) vs RED tedashi riichi (slot 1) -> red-5 MISMATCH
    # Face 14 (6p): black tsumogiri dama (slot 2) vs black tedashi riichi (slot 3) -> from_draw MISMATCH
    # Face 6 (7m): black tedashi dama (slot 4, p=0.08) vs black tedashi riichi (slot 5, p=0.07) -> mass 0.15
    # Face 13 (5p): RED tsumogiri dama (slot 6, p=0.08) vs RED tsumogiri riichi (slot 7, p=0.09) -> mass 0.17 (wins!)
    _set_cand(desc, legal, pi0, 0, 0, kind=1, face=4, red=0, from_draw=0, decl_riichi=0, prob=0.10)
    _set_cand(desc, legal, pi0, 0, 1, kind=3, face=4, red=1, from_draw=0, decl_riichi=1, prob=0.38)
    _set_cand(desc, legal, pi0, 0, 2, kind=2, face=14, red=0, from_draw=1, decl_riichi=0, prob=0.10)
    _set_cand(desc, legal, pi0, 0, 3, kind=3, face=14, red=0, from_draw=0, decl_riichi=1, prob=0.10)
    _set_cand(desc, legal, pi0, 0, 4, kind=1, face=6, red=0, from_draw=0, decl_riichi=0, prob=0.08)
    _set_cand(desc, legal, pi0, 0, 5, kind=3, face=6, red=0, from_draw=0, decl_riichi=1, prob=0.07)
    _set_cand(desc, legal, pi0, 0, 6, kind=2, face=13, red=1, from_draw=1, decl_riichi=0, prob=0.08)
    _set_cand(desc, legal, pi0, 0, 7, kind=3, face=13, red=1, from_draw=1, decl_riichi=1, prob=0.09)
    tok[0, [4, 6, 13, 14], 112] = 1.0

    # Row 1: Riichi/Dama pair on face 7 has NO dama yaku (col 112 = 0.0), opp1 in riichi,
    # face 1 is genbutsu to opp1 (G_0), face 7 is non-genbutsu best-shanten (G_1).
    _set_cand(desc, legal, pi0, 1, 0, kind=1, face=1, red=0, from_draw=0, decl_riichi=0, prob=0.35)
    _set_cand(desc, legal, pi0, 1, 1, kind=1, face=7, red=0, from_draw=0, decl_riichi=0, prob=0.25)
    _set_cand(desc, legal, pi0, 1, 2, kind=3, face=7, red=0, from_draw=0, decl_riichi=1, prob=0.40)
    tok[1, 35, 26] = 1.0  # opp 1 riichi
    tok[1, 1, 28] = 1.0  # face 1 genbutsu to opp 1
    tok[1, 7, 22] = 1.0  # face 7 best shanten
    tok[1, 7, 112] = 0.0  # NO dama yaku

    # Row 2: Cat 1 Call vs Pass (PASS=0, CHI=4, PON=5, DAIMINKAN=6).
    _set_cand(desc, legal, pi0, 2, 0, kind=0, face=-1, prob=0.55)
    _set_cand(desc, legal, pi0, 2, 1, kind=4, face=5, prob=0.20)
    _set_cand(desc, legal, pi0, 2, 2, kind=5, face=5, prob=0.15)
    _set_cand(desc, legal, pi0, 2, 3, kind=6, face=5, prob=0.10)

    # Row 3: Cat 2 multi-opp threats (opp 1 riichi col 26=1, opp 2 open melds col 33=0.5, opp 3 calm).
    # slot 0 (face 2): genb to opp1 & opp2 (NOT opp3) -> G_0
    # slot 1 (face 3): genb to opp1 ONLY, NOT opp2, NOT best shanten -> GATE_OUT
    # slot 2 (face 8): NOT genb to opp1/opp2, best shanten -> G_1
    # slot 3 (face 9): NOT genb, decl_riichi=1 (even with best_sh=0) -> G_1
    # slot 4 (face 2): genb to opp1 & opp2, decl_riichi=1 -> NOT in G_0 (and not non-genb) -> GATE_OUT
    _set_cand(desc, legal, pi0, 3, 0, kind=1, face=2, prob=0.30)
    _set_cand(desc, legal, pi0, 3, 1, kind=2, face=3, from_draw=1, prob=0.20)
    _set_cand(desc, legal, pi0, 3, 2, kind=1, face=8, prob=0.25)
    _set_cand(desc, legal, pi0, 3, 3, kind=3, face=9, decl_riichi=1, prob=0.15)
    _set_cand(desc, legal, pi0, 3, 4, kind=3, face=2, decl_riichi=1, prob=0.10)
    tok[3, 35, 26] = 1.0  # opp 1 riichi
    tok[3, 36, 33] = 0.5  # opp 2 has 2 open melds
    tok[3, 2, 28] = 1.0
    tok[3, 2, 34] = 1.0
    tok[3, 2, 40] = 0.0  # calm opp 3 ignored!
    tok[3, 3, 28] = 1.0
    tok[3, 3, 34] = 0.0  # unsafe to opp 2 -> NOT genbutsu to all threats!
    tok[3, 8, 22] = 1.0  # best shanten push

    # Row 4: Same discards as Row 3 but ZERO active opponent threats -> ineligible.
    _set_cand(desc, legal, pi0, 4, 0, kind=1, face=2, prob=0.50)
    _set_cand(desc, legal, pi0, 4, 1, kind=1, face=8, prob=0.50)
    tok[4, 2, 28] = 1.0
    tok[4, 8, 22] = 1.0
    tok[4, 36, 33] = 0.25  # only 1 open meld (< 0.5) -> not a threat

    # Row 5: Cat 3 Kan (ANKAN=7, KAKAN=8) vs Decline (discards).
    _set_cand(desc, legal, pi0, 5, 0, kind=1, face=10, prob=0.45)
    _set_cand(desc, legal, pi0, 5, 1, kind=2, face=11, from_draw=1, prob=0.25)
    _set_cand(desc, legal, pi0, 5, 2, kind=7, face=12, prob=0.20)
    _set_cand(desc, legal, pi0, 5, 3, kind=8, face=14, prob=0.10)

    # Row 6: Win exclusion (RON kind=9 alongside Call vs Pass).
    _set_cand(desc, legal, pi0, 6, 0, kind=0, prob=0.20)
    _set_cand(desc, legal, pi0, 6, 1, kind=5, face=5, prob=0.20)
    _set_cand(desc, legal, pi0, 6, 2, kind=9, face=5, prob=0.60)

    # Row 7: Win exclusion (TSUMO kind=10 alongside Riichi/Dama + Kan).
    _set_cand(desc, legal, pi0, 7, 0, kind=1, face=6, prob=0.15)
    _set_cand(desc, legal, pi0, 7, 1, kind=3, face=6, decl_riichi=1, prob=0.15)
    _set_cand(desc, legal, pi0, 7, 2, kind=7, face=12, prob=0.10)
    _set_cand(desc, legal, pi0, 7, 3, kind=10, face=6, prob=0.60)
    tok[7, 6, 112] = 1.0

    # Row 8: Cat 0 mass = 0.04 < min_gate_mass (0.05) -> rejected.
    _set_cand(desc, legal, pi0, 8, 0, kind=1, face=6, prob=0.02)
    _set_cand(desc, legal, pi0, 8, 1, kind=3, face=6, decl_riichi=1, prob=0.02)
    _set_cand(desc, legal, pi0, 8, 2, kind=1, face=20, prob=0.96)
    tok[8, 6, 112] = 1.0

    # Row 9: Cat 1 arm prob = 1e-5 < min_arm_prob (1e-4) -> rejected.
    _set_cand(desc, legal, pi0, 9, 0, kind=0, prob=1.0 - 1.0e-5)
    _set_cand(desc, legal, pi0, 9, 1, kind=5, face=5, prob=1.0e-5)

    # Row 10: Cat 2 in East 1 (row 38 col 0 = 1.0, col 1/2/9/10 = 0.0).
    _set_cand(desc, legal, pi0, 10, 0, kind=1, face=2, prob=0.50)
    _set_cand(desc, legal, pi0, 10, 1, kind=1, face=8, prob=0.50)
    tok[10, 35, 26] = 1.0
    tok[10, 2, 28] = 1.0
    tok[10, 8, 22] = 1.0
    tok[10, 38, 0] = 1.0

    detect_jit = jax.jit(detect_semantic_gates_dense_bk, static_argnames=("cfg",))
    sample_jit = jax.jit(sample_single_intervention_dense_bk, static_argnames=("cfg",))
    cfg = SingleIntervConfig()
    # Test both bfloat16 and uint16 raw BF16 bitcast inputs!
    tok_bf16 = jnp.asarray(tok, dtype=jnp.bfloat16)
    tok_u16 = jax.lax.bitcast_convert_type(tok_bf16, jnp.uint16)
    g01, cat_id, elig = detect_jit(
        jnp.asarray(pi0), jnp.asarray(legal), jnp.asarray(desc), tok_bf16, cfg
    )
    g01_u16, cat_u16, elig_u16 = detect_jit(
        jnp.asarray(pi0), jnp.asarray(legal), jnp.asarray(desc), tok_u16, cfg
    )
    np.testing.assert_array_equal(np.asarray(g01), np.asarray(g01_u16))
    np.testing.assert_array_equal(np.asarray(cat_id), np.asarray(cat_u16))
    np.testing.assert_array_equal(np.asarray(elig), np.asarray(elig_u16))

    g01_np = np.asarray(g01)
    cat_np = np.asarray(cat_id)
    elig_np = np.asarray(elig)

    # Cross-check row 0 against hydra3_v8.match_strict_riichi_dama_pairs.
    v8_m = v8_si.match_strict_riichi_dama_pairs(
        face=desc[0, :, 3].astype(np.int64),
        is_red=desc[0, :, 4] == 1,
        is_tsumogiri=desc[0, :, 5] == 1,
        is_riichi=desc[0, :, 6] == 1,
        is_discard=np.isin(desc[0, :, 1], [1, 2, 3]),
        legal_mask=legal[0],
        pi0=pi0[0].astype(np.float64),
    )
    assert bool(v8_m.eligible)
    assert int(v8_m.selected_dama_slot) == 6 and int(v8_m.selected_riichi_slot) == 7

    assert elig_np[0] and cat_np[0] == CAT_RIICHI_DAMA
    assert g01_np[0, 6] == GATE_G0 and g01_np[0, 7] == GATE_G1
    assert int(np.sum(g01_np[0] != GATE_OUT)) == 2

    # Row 1: require_dama_yaku=True skips Cat 0 and falls through to Cat 2!
    assert elig_np[1] and cat_np[1] == CAT_PUSH_RETREAT
    assert g01_np[1, 0] == GATE_G0 and g01_np[1, 1] == GATE_G1 and g01_np[1, 2] == GATE_G1

    # With require_dama_yaku=False, Row 1 picks Cat 0 (slots 1 vs 2)!
    cfg_no_yaku = SingleIntervConfig(require_dama_yaku=False)
    g01_ny, cat_ny, elig_ny = detect_jit(
        jnp.asarray(pi0), jnp.asarray(legal), jnp.asarray(desc), tok_bf16, cfg_no_yaku
    )
    assert bool(elig_ny[1]) and int(cat_ny[1]) == CAT_RIICHI_DAMA
    assert int(g01_ny[1, 1]) == GATE_G0 and int(g01_ny[1, 2]) == GATE_G1

    # Row 2: Cat 1 Call vs Pass.
    assert elig_np[2] and cat_np[2] == CAT_CALL_PASS
    assert g01_np[2, 0] == GATE_G0
    assert list(g01_np[2, 1:4]) == [GATE_G1, GATE_G1, GATE_G1]

    # Row 3: Cat 2 multi-opp genbutsu.
    assert elig_np[3] and cat_np[3] == CAT_PUSH_RETREAT
    assert list(g01_np[3, :5]) == [GATE_G0, GATE_OUT, GATE_G1, GATE_G1, GATE_OUT]

    # Row 4: No threat -> ineligible.
    assert (not elig_np[4]) and cat_np[4] == CAT_NONE

    # Row 5: Cat 3 Kan vs Decline.
    assert elig_np[5] and cat_np[5] == CAT_KAN_DECLINE
    assert list(g01_np[5, :4]) == [GATE_G0, GATE_G0, GATE_G1, GATE_G1]

    # Rows 6, 7: Win exclusion; Rows 8, 9: mass/arm thresholds.
    for row_i in (6, 7, 8, 9):
        assert (not elig_np[row_i]) and cat_np[row_i] == CAT_NONE
        assert np.all(g01_np[row_i] == GATE_OUT)

    # Row 10: allowed by default, blocked in East-1 when push_require_south_or_oorasu=True.
    assert elig_np[10] and cat_np[10] == CAT_PUSH_RETREAT
    cfg_south = SingleIntervConfig(push_require_south_or_oorasu=True)
    _, cat_s, elig_s = detect_jit(
        jnp.asarray(pi0), jnp.asarray(legal), jnp.asarray(desc), tok_bf16, cfg_south
    )
    assert (not bool(elig_s[10])) and int(cat_s[10]) == CAT_NONE
    tok_south = tok.copy()
    tok_south[10, 38, 1] = 1.0  # South round
    _, cat_s2, elig_s2 = detect_jit(
        jnp.asarray(pi0),
        jnp.asarray(legal),
        jnp.asarray(desc),
        jnp.asarray(tok_south, dtype=jnp.bfloat16),
        cfg_south,
    )
    assert bool(elig_s2[10]) and int(cat_s2[10]) == CAT_PUSH_RETREAT

    # Held-out and inactive lane exclusion in sampler: state stays completely untouched!
    st0 = init_table_exploration_state(B)
    old_lp = jnp.asarray(_probs_to_logp(pi0, legal))
    heldout = jnp.array([True, False, True, False, False, True, False, False, False, False, False])
    active = jnp.array([True, True, True, False, True, True, True, True, True, True, True])
    cfg_hi = SingleIntervConfig(eps_cats=(0.24, 0.24, 0.24, 0.24), hazards=(1.0, 1.0, 1.0, 1.0))
    res = sample_jit(
        jax.random.PRNGKey(123),
        old_lp,
        jnp.asarray(legal),
        jnp.asarray(desc),
        tok_bf16,
        st0,
        cfg_hi,
        active_mask=active,
        heldout_mask=heldout,
    )
    for blocked_i in (0, 2, 3, 5):
        assert not bool(res.elig_mask[blocked_i])
        assert not bool(res.trigger_now[blocked_i])
        assert float(res.next_state.a_cum[blocked_i]) == 0.0
        assert bool(jnp.isneginf(res.next_state.log_b_cum[blocked_i]))
        assert int(jnp.sum(res.next_state.cat_k[blocked_i])) == 0
        assert float(res.log_d_after[blocked_i]) == 0.0
        assert bool(jnp.isneginf(res.log_alpha_seg_l[blocked_i]))
    assert bool(res.elig_mask[1]) and bool(res.elig_mask[10])


def test_exact_parity_vs_hydra3_v8_multi_step() -> None:
    """Bit-accurate FP32 parity vs `hydra3_v8/rl_report5_single_interv.py` over multi-step rollouts."""
    B, T = 10, 14
    cfg = SingleIntervConfig(
        eps_cats=(0.10, 0.09, 0.07, 0.04),
        hazards=(0.25, 0.30, 0.20, 0.50),
        require_dama_yaku=True,
    )
    v8_spec = v8_si.CategoryBudgetSpec(eps_cats=cfg.eps_cats, h_cats=cfg.hazards)
    np_rng = np.random.default_rng(2026)

    st_jax = init_table_exploration_state(B)
    st_v8 = v8_si.TableExplorationState.init(B, np_rng, v8_spec)
    key = jax.random.PRNGKey(42)
    step_jit = jax.jit(
        lambda k, lp, leg, d, tk, st: sample_single_intervention_dense_bk(
            k, lp, leg, d, tk, st, cfg
        )
    )

    # Pre-build a 4-category rotating scenario deck plus ineligible/outside-gate actions.
    log_d_list: list[jax.Array] = []
    log_al_list: list[jax.Array] = []
    done_list: list[jax.Array] = []
    spent_list: list[jax.Array] = []
    v8_seg_alpha: list[np.ndarray] = []
    v8_seg_l: list[np.ndarray] = []
    v8_seg_d_end = np.ones((B,), dtype=np.float64)

    saw_post_interv_update = False

    for t in range(T):
        # Cross-generation segment boundary at t == 5 (tests §4.4 live cross-gen carryover!).
        if t == 5:
            st_jax = begin_rollout_segment(st_jax)
            st_v8 = v8_si.begin_rollout_segment(st_v8)
            log_d_list.clear()
            log_al_list.clear()
            done_list.clear()
            spent_list.clear()
            v8_seg_alpha.clear()
            v8_seg_l.clear()

        pi0, legal, desc, tok = _make_empty_batch(B)
        for b in range(B):
            mode = (t + b) % 5
            if mode == 0:
                # Cat 0 Riichi vs Dama + outside action (mass < 1)
                p0, p1 = 0.25, 0.35
                _set_cand(desc, legal, pi0, b, 0, kind=1, face=5, prob=p0)
                _set_cand(desc, legal, pi0, b, 1, kind=3, face=5, decl_riichi=1, prob=p1)
                _set_cand(desc, legal, pi0, b, 2, kind=1, face=10, prob=1.0 - p0 - p1)
                tok[b, 5, 112] = 1.0
            elif mode == 1:
                # Cat 1 Call vs Pass
                _set_cand(desc, legal, pi0, b, 0, kind=0, prob=0.60)
                _set_cand(desc, legal, pi0, b, 1, kind=4, face=3, prob=0.25)
                _set_cand(desc, legal, pi0, b, 2, kind=5, face=3, prob=0.15)
            elif mode == 2:
                # Cat 2 Push vs Retreat + outside non-best-shanten discard
                _set_cand(desc, legal, pi0, b, 0, kind=1, face=1, prob=0.30)
                _set_cand(desc, legal, pi0, b, 1, kind=1, face=8, prob=0.45)
                _set_cand(desc, legal, pi0, b, 2, kind=1, face=15, prob=0.25)
                tok[b, 35, 26] = 1.0
                tok[b, 1, 28] = 1.0
                tok[b, 8, 22] = 1.0
            elif mode == 3:
                # Cat 3 Kan vs Decline
                _set_cand(desc, legal, pi0, b, 0, kind=1, face=12, prob=0.70)
                _set_cand(desc, legal, pi0, b, 1, kind=7, face=14, prob=0.30)
            else:
                # Ineligible turn (plain discards, no threat)
                _set_cand(desc, legal, pi0, b, 0, kind=1, face=2, prob=0.50)
                _set_cand(desc, legal, pi0, b, 1, kind=1, face=9, prob=0.50)

        key, step_key = jax.random.split(key)
        was_intervened = np.asarray(st_jax.intervened).copy()
        prev_a = np.asarray(st_jax.a_cum).copy()
        prev_k = np.asarray(st_jax.cat_k).copy()

        res = step_jit(
            step_key,
            jnp.asarray(_probs_to_logp(pi0, legal)),
            jnp.asarray(legal),
            jnp.asarray(desc),
            jnp.asarray(tok, dtype=jnp.bfloat16),
            st_jax,
        )

        # Verify Theorem 83 post-intervention invariant on already-intervened eligible tables.
        elig_np = np.asarray(res.elig_mask)
        post_elig = was_intervened & elig_np
        if bool(np.any(post_elig)):
            saw_post_interv_update = True
            assert np.all(np.asarray(res.next_state.a_cum)[post_elig] > prev_a[post_elig])
            assert np.all(
                np.sum(np.asarray(res.next_state.cat_k)[post_elig], axis=1)
                == np.sum(prev_k[post_elig], axis=1) + 1
            )
            assert not bool(np.any(np.asarray(res.trigger_now)[post_elig]))

        # Feed exact realized actions & gates into hydra3_v8 reference!
        g01_np = np.asarray(res.gate_g01_u8)
        cat_np = np.asarray(res.cat_id_i8).astype(np.int64)
        ch_np = np.asarray(res.chosen_local)
        log_m0 = np.zeros((B,), dtype=np.float64)
        log_m1 = np.zeros((B,), dtype=np.float64)
        ch_grp = np.full((B,), -1, dtype=np.int64)
        for b in range(B):
            if cat_np[b] >= 0:
                m0 = float(np.sum(pi0[b, g01_np[b] == GATE_G0]))
                m1 = float(np.sum(pi0[b, g01_np[b] == GATE_G1]))
                log_m0[b] = math.log(m0)
                log_m1[b] = math.log(m1)
                g_val = int(g01_np[b, ch_np[b]])
                ch_grp[b] = 0 if g_val == GATE_G0 else (1 if g_val == GATE_G1 else -1)

        # Force v8_state.intervened to match JAX trigger history so seg_spent_at_start matches at t=5.
        v8_res = v8_si.step_table_scheduler(st_v8, cat_np, log_m0, log_m1, ch_grp)
        # Override v8 intervened bit to mirror JAX conditional-hazard draw for exact §4.4 parity.
        st_v8 = v8_si.TableExplorationState(
            u_draw=v8_res.state.u_draw,
            a_cum=v8_res.state.a_cum,
            b_cum=v8_res.state.b_cum,
            cat_k=v8_res.state.cat_k,
            intervened=np.asarray(res.next_state.intervened, dtype=bool),
            a_start=v8_res.state.a_start,
            b_seg=v8_res.state.b_seg,
            seg_spent_at_start=v8_res.state.seg_spent_at_start,
            spec=v8_spec,
        )

        # Assert exact parity on ALL state & step quantities!
        np.testing.assert_allclose(
            np.asarray(res.alpha_t), v8_res.alpha_t, rtol=1.0e-5, atol=1.0e-7
        )
        np.testing.assert_allclose(
            np.asarray(res.h_actual), v8_res.h_actual, rtol=1.0e-5, atol=1.0e-7
        )
        np.testing.assert_allclose(
            np.asarray(res.next_state.a_cum), v8_res.state.a_cum, rtol=1.0e-5, atol=1.0e-7
        )
        np.testing.assert_allclose(
            np.exp(np.asarray(res.next_state.log_b_cum)),
            v8_res.state.b_cum,
            rtol=1.0e-5,
            atol=1.0e-6,
        )
        np.testing.assert_array_equal(np.asarray(res.next_state.cat_k), v8_res.state.cat_k)
        np.testing.assert_allclose(
            np.asarray(res.w_prefix_before), v8_res.w_prev, rtol=1.0e-5, atol=1.0e-6
        )
        np.testing.assert_allclose(
            np.exp(np.asarray(res.log_d_cum_after)), v8_res.d_t, rtol=1.0e-5, atol=1.0e-6
        )
        np.testing.assert_allclose(
            np.exp(np.asarray(res.log_d_after)), v8_res.d_seg, rtol=1.0e-5, atol=1.0e-6
        )

        # Record segment arrays for t >= 5 (no mid-segment reset on tables 0..7; reset tables 8..9 at t=9).
        done_t = np.zeros((B,), dtype=bool)
        if t == 9:
            done_t[8:] = True
        if t >= 5:
            log_d_list.append(res.log_d_after)
            log_al_list.append(res.log_alpha_seg_l)
            done_list.append(jnp.asarray(done_t))
            spent_list.append(st_jax.seg_spent_at_start)
            alpha_seg_v8 = np.where(
                v8_res.state.seg_spent_at_start, 0.0, v8_res.alpha_t / (1.0 - v8_res.state.a_start)
            )
            v8_seg_alpha.append(alpha_seg_v8)
            v8_seg_l.append(v8_res.l_t)
            if t == T - 1:
                v8_seg_d_end = v8_res.d_seg.copy()

        st_jax = reset_completed_tables(res.next_state, jnp.asarray(done_t))
        st_v8 = v8_si.reset_completed_tables(st_v8, done_t, np_rng)

    assert saw_post_interv_update, "Expected at least one post-intervention eligible step"

    # Compare reverse-scan w_traj & psi_rb on non-reset tables (0..7) against hydra3_v8!
    w_traj, psi_rb = compute_segment_weights_and_rb_psi(
        jnp.stack(log_d_list, axis=0),
        jnp.stack(log_al_list, axis=0),
        jnp.stack(done_list, axis=0),
        jnp.stack(spent_list, axis=0),
    )
    w_np = np.asarray(w_traj)[:, :8]
    psi_np = np.asarray(psi_rb)[:, :8]
    alpha_seg_tb = np.stack(v8_seg_alpha, axis=0)[:, :8]
    l_tb = np.stack(v8_seg_l, axis=0)[:, :8]
    v8_psi = v8_si.compute_intervention_responsibilities(alpha_seg_tb.T, l_tb.T, v8_seg_d_end[:8]).T
    np.testing.assert_allclose(
        w_np, np.broadcast_to(1.0 / v8_seg_d_end[:8], w_np.shape), rtol=1.0e-5
    )
    np.testing.assert_allclose(psi_np, v8_psi, rtol=1.0e-5, atol=1.0e-6)
    assert np.all(np.sum(psi_np, axis=0) <= 1.0 + 1.0e-6)


def test_monte_carlo_unbiasedness_ess_and_rb_thm82_85() -> None:
    """Monte Carlo proof of Lean Thms 82-85 & 88: E[W]=1, E[W f]=E_p0[f], ESS>=1-eps, RB unbiased."""
    B, T = 8192, 8
    cfg = SingleIntervConfig(
        eps_cats=(0.080, 0.080, 0.065, 0.025),
        hazards=(0.25, 0.25, 0.25, 0.50),
    )

    # Fixed 4-action synthetic step templates for all T steps (cycles across Cat 0, 1, 2, 3).
    # Each step has actions 0 (G_0), 1 (G_1), 2 (outside) with known pi_0 and step payoffs r_a.
    pi0_steps = np.zeros((T, 32), dtype=np.float32)
    legal_steps = np.zeros((T, 32), dtype=bool)
    desc_steps = np.full((T, 32, 16), -1, dtype=np.int8)
    tok_steps = np.zeros((T, 39, 128), dtype=np.float32)
    payoff_steps = np.zeros((T, 32), dtype=np.float32)

    step_specs = [
        (0, 0.20, 0.50, 0.30, 0.4, 1.8, -0.3),  # Cat 0
        (1, 0.65, 0.35, 0.00, -0.5, 1.1, 0.0),  # Cat 1
        (2, 0.30, 0.40, 0.30, 0.2, -0.9, 0.5),  # Cat 2
        (3, 0.80, 0.20, 0.00, 0.1, 1.5, 0.0),  # Cat 3
        (0, 0.45, 0.25, 0.30, 0.9, -0.4, 0.2),  # Cat 0
        (1, 0.50, 0.50, 0.00, -0.2, 0.7, 0.0),  # Cat 1
        (2, 0.25, 0.55, 0.20, 0.6, 1.2, -0.7),  # Cat 2
        (3, 0.75, 0.25, 0.00, -0.3, 0.8, 0.0),  # Cat 3
    ]
    exact_e_f_pi0 = 0.0
    exact_rb_target = 0.0
    cat_counts = [0, 0, 0, 0]
    for t, (cat, p0, p1, p2, r0, r1, r2) in enumerate(step_specs):
        payoff_steps[t, 0], payoff_steps[t, 1], payoff_steps[t, 2] = r0, r1, r2
        exact_e_f_pi0 += p0 * r0 + p1 * r1 + p2 * r2
        alpha_t = (
            cfg.eps_cats[cat] * cfg.hazards[cat] * ((1.0 - cfg.hazards[cat]) ** cat_counts[cat])
        )
        cat_counts[cat] += 1
        exact_rb_target += alpha_t * (r1 - r0)

        if cat == 0:
            _set_cand(desc_steps, legal_steps, pi0_steps, t, 0, kind=1, face=6, prob=p0)
            _set_cand(
                desc_steps, legal_steps, pi0_steps, t, 1, kind=3, face=6, decl_riichi=1, prob=p1
            )
            _set_cand(desc_steps, legal_steps, pi0_steps, t, 2, kind=1, face=10, prob=p2)
            tok_steps[t, 6, 112] = 1.0
        elif cat == 1:
            _set_cand(desc_steps, legal_steps, pi0_steps, t, 0, kind=0, prob=p0)
            _set_cand(desc_steps, legal_steps, pi0_steps, t, 1, kind=5, face=4, prob=p1)
        elif cat == 2:
            _set_cand(desc_steps, legal_steps, pi0_steps, t, 0, kind=1, face=2, prob=p0)
            _set_cand(desc_steps, legal_steps, pi0_steps, t, 1, kind=1, face=8, prob=p1)
            _set_cand(desc_steps, legal_steps, pi0_steps, t, 2, kind=1, face=15, prob=p2)
            tok_steps[t, 35, 26] = 1.0
            tok_steps[t, 2, 28] = 1.0
            tok_steps[t, 8, 22] = 1.0
        else:
            _set_cand(desc_steps, legal_steps, pi0_steps, t, 0, kind=1, face=12, prob=p0)
            _set_cand(desc_steps, legal_steps, pi0_steps, t, 1, kind=7, face=14, prob=p1)

    old_lp_steps = jnp.asarray(_probs_to_logp(pi0_steps, legal_steps))
    legal_j = jnp.asarray(legal_steps)
    desc_j = jnp.asarray(desc_steps)
    tok_j = jnp.asarray(tok_steps, dtype=jnp.bfloat16)
    payoff_j = jnp.asarray(payoff_steps)

    @jax.jit
    def _run_mc(
        root_key: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        st0 = init_table_exploration_state(B)
        keys = jax.random.split(root_key, T)

        def _body(
            st: TableExplorationState,
            xs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[
            TableExplorationState,
            tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ]:
            k_t, lp_t, leg_t, desc_t, tok_t, pay_t = xs
            res = sample_single_intervention_dense_bk(
                k_t,
                jnp.broadcast_to(lp_t[None, :], (B, 32)),
                jnp.broadcast_to(leg_t[None, :], (B, 32)),
                jnp.broadcast_to(desc_t[None, :, :], (B, 32, 16)),
                jnp.broadcast_to(tok_t[None, :, :], (B, 39, 128)),
                st,
                cfg,
            )
            r_t = pay_t[res.chosen_local]
            ch_g01 = res.gate_g01_u8[jnp.arange(B), res.chosen_local]
            return res.next_state, (
                res.log_d_after,
                res.log_alpha_seg_l,
                res.trigger_now,
                r_t,
                ch_g01,
                res.w_prefix_before,
            )

        _, (log_d_tb, log_al_tb, trig_tb, r_tb, ch_g01_tb, w_pref_tb) = jax.lax.scan(
            _body, st0, (keys, old_lp_steps, legal_j, desc_j, tok_j, payoff_j)
        )
        done_tb = jnp.zeros((T, B), dtype=jnp.bool_).at[-1].set(True)
        w_tb, psi_tb = compute_segment_weights_and_rb_psi(
            log_d_tb, log_al_tb, done_tb, jnp.zeros((B,), dtype=jnp.bool_)
        )
        return w_tb[-1], psi_tb, trig_tb, r_tb, ch_g01_tb, w_pref_tb

    w_term, psi_tb, trig_tb, r_tb, ch_g01_tb, w_pref_tb = _run_mc(jax.random.PRNGKey(777))
    w_np = np.asarray(w_term, dtype=np.float64)
    psi_np = np.asarray(psi_tb, dtype=np.float64)
    trig_np = np.asarray(trig_tb, dtype=np.int32)
    r_np = np.asarray(r_tb, dtype=np.float64)

    # Thm 82: at most one intervention per hanchan; empirical rate matches A_T within 3 SE.
    trig_per_h = np.sum(trig_np, axis=0)
    assert int(np.max(trig_per_h)) <= 1
    expected_a_t = sum(
        cfg.eps_cats[g] * (1.0 - (1.0 - cfg.hazards[g]) ** cat_counts[g]) for g in range(4)
    )
    emp_rate = float(np.mean(trig_per_h))
    se_rate = math.sqrt(expected_a_t * (1.0 - expected_a_t) / B)
    assert abs(emp_rate - expected_a_t) < 3.5 * se_rate, (emp_rate, expected_a_t, se_rate)

    # Thm 83 & 84: strict weight ceiling and ESS >= 1 - eps.
    ess = v8_si.compute_ess_metrics(w_np, cfg.eps, bound_tol=1.0e-5, floor_tol=0.01)
    assert ess.weight_bound_satisfied, ess
    assert ess.meets_pop_floor, ess

    # Exact E_q[W_T] == 1.0 and E_q[W_T * f(tau)] == E_{pi_0}[f(tau)] within 3.5 SE.
    se_w = float(np.std(w_np, ddof=1) / math.sqrt(B))
    assert abs(float(np.mean(w_np)) - 1.0) < 3.0 * se_w, (float(np.mean(w_np)), se_w)

    f_tau = np.sum(r_np, axis=0)
    wf = w_np * f_tau
    se_wf = float(np.std(wf, ddof=1) / math.sqrt(B))
    assert abs(float(np.mean(wf)) - exact_e_f_pi0) < 3.5 * se_wf, (
        float(np.mean(wf)),
        exact_e_f_pi0,
        se_wf,
    )

    # Thm 88 prefix weight unbiasedness at midpoint t=4: E_q[w_prefix_before[4]] == 1.0 within 3 SE.
    w_mid = np.asarray(w_pref_tb[4], dtype=np.float64)
    se_wmid = float(np.std(w_mid, ddof=1) / math.sqrt(B))
    assert abs(float(np.mean(w_mid)) - 1.0) < 3.0 * se_wmid, (float(np.mean(w_mid)), se_wmid)

    # Thm 85: 0 <= psi_rb, sum_t psi_rb <= 1, and unbiased RB gate advantage recovery!
    assert float(np.min(psi_np)) >= 0.0
    assert float(np.max(np.sum(psi_np, axis=0))) <= 1.0 + 1.0e-6
    y_total = jnp.broadcast_to(jnp.sum(r_tb, axis=0)[None, :], (T, B))
    delta_hat_tb = compute_balanced_gate_delta_hat(ch_g01_tb, y_total, baseline=exact_e_f_pi0)
    rb_per_h = np.sum(psi_np * np.asarray(delta_hat_tb, dtype=np.float64), axis=0)
    se_rb = float(np.std(rb_per_h, ddof=1) / math.sqrt(B))
    assert abs(float(np.mean(rb_per_h)) - exact_rb_target) < 3.5 * se_rb, (
        float(np.mean(rb_per_h)),
        exact_rb_target,
        se_rb,
    )


def test_fp32_stress_k100_and_logp_minus100() -> None:
    """FP32 (`x64=False`) stress: k=100 (no A+alpha underflow) & log pi_0=-100 (no B_t overflow)."""
    assert not jax.config.jax_enable_x64

    # Stress A: k = 100 on Cat 0 (h_0 = 0.25 -> (0.75)^100 = 3.21e-13, alpha = 6.41e-15).
    sample_jit = jax.jit(sample_single_intervention_dense_bk, static_argnames=("cfg",))
    cfg = SingleIntervConfig(min_gate_mass=0.0, min_arm_prob=0.0)
    B = 4
    pi0, legal, desc, tok = _make_empty_batch(B)
    for b in range(B):
        _set_cand(desc, legal, pi0, b, 0, kind=1, face=5, prob=0.5)
        _set_cand(desc, legal, pi0, b, 1, kind=3, face=5, decl_riichi=1, prob=0.5)
        tok[b, 5, 112] = 1.0
    old_lp = jnp.asarray(_probs_to_logp(pi0, legal))

    a_k100 = float(cfg.eps_cats[0] * (1.0 - (1.0 - cfg.hazards[0]) ** 100))
    st_k100 = TableExplorationState(
        a_cum=jnp.full((B,), a_k100, dtype=jnp.float32),
        log_b_cum=jnp.full((B,), -jnp.inf, dtype=jnp.float32),
        a_start=jnp.zeros((B,), dtype=jnp.float32),
        log_b_seg=jnp.full((B,), -jnp.inf, dtype=jnp.float32),
        cat_k=jnp.broadcast_to(jnp.array([[100, 0, 0, 0]], dtype=jnp.int32), (B, 4)),
        intervened=jnp.zeros((B,), dtype=jnp.bool_),
        seg_spent_at_start=jnp.zeros((B,), dtype=jnp.bool_),
    )
    res_k100 = sample_jit(
        jax.random.PRNGKey(9),
        old_lp,
        jnp.asarray(legal),
        jnp.asarray(desc),
        jnp.asarray(tok, dtype=jnp.bfloat16),
        st_k100,
        cfg,
    )
    expected_alpha = cfg.eps_cats[0] * cfg.hazards[0] * ((1.0 - cfg.hazards[0]) ** 100)
    assert np.all(np.asarray(res_k100.alpha_t) > 0.0)
    assert np.all(np.asarray(res_k100.h_actual) > 0.0)
    np.testing.assert_allclose(np.asarray(res_k100.alpha_t), expected_alpha, rtol=1.0e-4)
    assert bool(jnp.all(jnp.isfinite(res_k100.log_d_after)))
    assert bool(jnp.all(res_k100.next_state.a_cum <= cfg.eps))

    # Stress B: log pi_0 = -100.0 on arm 1 (exp(+99.3) overflows FP32 linear B_t, safe in log space!).
    lp_extreme = np.full((B, 32), -1.0e30, dtype=np.float32)
    lp_extreme[:, 0] = 0.0
    lp_extreme[:, 1] = -100.0
    # Force high probability of trigger on step 0 so arm 1 (with log_pi0 = -100) is sampled ~50% of time.
    cfg_trig = SingleIntervConfig(
        eps_cats=(0.90, 0.02, 0.02, 0.02),
        hazards=(1.0, 0.5, 0.5, 0.5),
        min_gate_mass=0.0,
        min_arm_prob=0.0,
    )
    B_ex = 64
    _, leg_ex, desc_ex, tok_ex = _make_empty_batch(B_ex)
    for b in range(B_ex):
        _set_cand(desc_ex, leg_ex, np.zeros((B_ex, 32), np.float32), b, 0, kind=1, face=5, prob=1.0)
        _set_cand(
            desc_ex, leg_ex, np.zeros((B_ex, 32), np.float32), b, 1, kind=3, face=5, decl_riichi=1
        )
        tok_ex[b, 5, 112] = 1.0
    lp_ex = jnp.broadcast_to(jnp.asarray(lp_extreme[:1]), (B_ex, 32))
    res_ex = sample_jit(
        jax.random.PRNGKey(314),
        lp_ex,
        jnp.asarray(leg_ex),
        jnp.asarray(desc_ex),
        jnp.asarray(tok_ex, dtype=jnp.bfloat16),
        init_table_exploration_state(B_ex),
        cfg_trig,
    )
    hit_extreme_arm = (np.asarray(res_ex.chosen_local) == 1) & np.asarray(res_ex.trigger_now)
    assert int(np.sum(hit_extreme_arm)) > 5, "Expected multiple draws of the log_pi0=-100 arm"
    assert bool(jnp.all(jnp.isfinite(res_ex.log_d_after)))
    assert bool(jnp.all(jnp.isfinite(res_ex.next_state.log_b_cum)))
    assert bool(jnp.all(jnp.isfinite(res_ex.next_state.log_b_seg)))
    # On extreme-arm draws, log_l_t = log(0.5) - (-100) = +99.307, log_b_cum ~ +99.2!
    assert float(np.max(np.asarray(res_ex.next_state.log_b_cum)[hit_extreme_arm])) > 90.0

    w_ex, psi_ex = compute_segment_weights_and_rb_psi(
        res_ex.log_d_after[None, :],
        res_ex.log_alpha_seg_l[None, :],
        jnp.ones((1, B_ex), dtype=jnp.bool_),
        jnp.zeros((B_ex,), dtype=jnp.bool_),
    )
    assert bool(jnp.all(jnp.isfinite(w_ex))) and bool(jnp.all(jnp.isfinite(psi_ex)))
    assert float(jnp.min(w_ex)) >= 0.0 and float(jnp.max(w_ex)) <= cfg_trig.max_weight + 1.0e-4
    assert float(jnp.min(psi_ex)) >= 0.0 and float(jnp.max(psi_ex)) <= 1.0 + 1.0e-6
    # On extreme-arm draws, psi_rb should saturate cleanly to ~1.0 (zero inf/inf NaN!).
    np.testing.assert_allclose(np.asarray(psi_ex)[0, hit_extreme_arm], 1.0, atol=1.0e-5)

    # Simultaneous k=100 AND log pi_0=-100 stress (log_alpha=-32.68, log_l=+99.31 -> log_b=+66.63).
    res_both = sample_jit(
        jax.random.PRNGKey(404),
        jnp.broadcast_to(jnp.asarray(lp_extreme[:1]), (B, 32)),
        jnp.asarray(legal),
        jnp.asarray(desc),
        jnp.asarray(tok, dtype=jnp.bfloat16),
        st_k100,
        cfg,
    )
    assert bool(jnp.all(jnp.isfinite(res_both.log_d_after)))
    assert bool(jnp.all(res_both.next_state.a_cum <= cfg.eps))


def test_rb_gate_surrogate_thm87_fd_and_tr_clamp() -> None:
    """Verify Thm 87 Reverse-KL FD derivative, v8 parity, exact grads, TR clamp, and double-where."""
    # Row 0: multi-element gate (|G_0|=3, |G_1|=2, plus 1 outside action) -> nonzero K_1 - K_0.
    # Row 1: singleton gate (|G_0|=1, |G_1|=1, plus 1 outside action) -> exact K_0 = K_1 = 0.
    # Row 2: ineligible row (all GATE_OUT) with -inf logits -> exact 0 loss & 0 finite grad.
    # Row 3: inactive row (active_mask=False) with valid gate -> exact 0 loss & 0 finite grad.
    B, K = 4, 32
    rng = np.random.default_rng(99)
    old_lp = np.full((B, K), -1.0e30, dtype=np.float32)
    ema_lp = np.full((B, K), -1.0e30, dtype=np.float32)
    g01 = np.zeros((B, K), dtype=np.uint8)

    # Row 0: G_0 = {0, 1, 2}, G_1 = {3, 4}, out = {5}
    p0_r0 = np.array([0.12, 0.08, 0.10, 0.25, 0.15, 0.30], dtype=np.float64)
    pr_r0 = np.array([0.05, 0.20, 0.15, 0.10, 0.20, 0.30], dtype=np.float64)
    old_lp[0, :6] = np.log(p0_r0)
    ema_lp[0, :6] = np.log(pr_r0)
    g01[0, 0:3] = GATE_G0
    g01[0, 3:5] = GATE_G1

    # Row 1: singleton G_0 = {0}, G_1 = {1}, out = {2}
    p0_r1 = np.array([0.35, 0.25, 0.40], dtype=np.float64)
    pr_r1 = np.array([0.15, 0.45, 0.40], dtype=np.float64)
    old_lp[1, :3] = np.log(p0_r1)
    ema_lp[1, :3] = np.log(pr_r1)
    g01[1, 0] = GATE_G0
    g01[1, 1] = GATE_G1

    # Row 2: ineligible, populate -inf to stress double-where grad protection!
    old_lp[2, :] = -np.inf
    ema_lp[2, :] = -np.inf

    # Row 3: valid gate but masked inactive.
    old_lp[3, :3] = np.log(p0_r1)
    ema_lp[3, :3] = np.log(pr_r1)
    g01[3, 0] = GATE_G0
    g01[3, 1] = GATE_G1

    # Theorem 87 exact FD check on Row 0 and Row 1: d/dz D_KL(pi_z || pi_ref) == H * K_gate!
    def _kl_at_z(
        p0_vec: np.ndarray, pr_vec: np.ndarray, idx0: list[int], idx1: list[int], z: float
    ) -> float:
        m0, m1 = float(np.sum(p0_vec[idx0])), float(np.sum(p0_vec[idx1]))
        m = m0 + m1
        q0, q1 = p0_vec[idx0] / m0, p0_vec[idx1] / m1
        pz = 1.0 / (1.0 + math.exp(-z))
        pi_z = p0_vec.copy()
        pi_z[idx0] = m * (1.0 - pz) * q0
        pi_z[idx1] = m * pz * q1
        return float(np.sum(pi_z * np.log(pi_z / pr_vec)))

    cfg = SingleIntervConfig(rb_kappa=0.8, rb_c_scale=0.25, rb_delta_z_max=0.25)
    psi_rb = jnp.array([0.35, 0.22, 0.50, 0.40], dtype=jnp.float32)
    d_term = jnp.array([1.2, -0.8, 2.0, 1.5], dtype=jnp.float32)
    d_prod = jnp.array([0.5, -0.3, 1.0, 0.7], dtype=jnp.float32)
    active = jnp.array([True, True, True, False], dtype=jnp.bool_)
    beta_kl = 0.04
    inv_scale = 1.25

    logits_0 = jnp.asarray(old_lp.copy())
    # Put -inf on unused slots in row 0, 1, 2 to verify zero-NaN gradients!
    logits_0 = logits_0.at[0, 6:].set(-jnp.inf).at[1, 3:].set(-jnp.inf).at[2, :].set(-jnp.inf)

    out = compute_rb_gate_surrogate(
        logits_0,
        jnp.asarray(old_lp),
        jnp.asarray(ema_lp),
        jnp.asarray(g01),
        psi_rb,
        d_term,
        d_prod,
        beta_kl,
        cfg,
        inv_adv_scale=inv_scale,
        active_mask=active,
    )

    # Check Theorem 87 FD derivative and hydra3_v8 parity on Row 0 and Row 1.
    eps_fd = 1.0e-5
    for row_i, p0_v, pr_v, i0, i1 in (
        (0, p0_r0, pr_r0, [0, 1, 2], [3, 4]),
        (1, p0_r1, pr_r1, [0], [1]),
    ):
        z0 = math.log(float(np.sum(p0_v[i1])) / float(np.sum(p0_v[i0])))
        zr = math.log(float(np.sum(pr_v[i1])) / float(np.sum(pr_v[i0])))
        fd_dkl = (
            _kl_at_z(p0_v, pr_v, i0, i1, z0 + eps_fd) - _kl_at_z(p0_v, pr_v, i0, i1, z0 - eps_fd)
        ) / (2.0 * eps_fd)
        hk = float(out.h_gate[row_i]) * float(out.k_gate[row_i])
        assert abs(fd_dkl - hk) < 1.0e-4, (row_i, fd_dkl, hk)

        v8_kg = float(
            v8_si.compute_rnad_gate_kl_term(z0, zr, p0_v[i0], p0_v[i1], pr_v[i0], pr_v[i1])
        )
        assert abs(float(out.k_gate[row_i]) - v8_kg) < 1.0e-5
        if row_i == 1:
            assert abs(float(out.k_gate[1]) - (z0 - zr)) < 1.0e-6  # singleton K_0 = K_1 = 0!

        m_val = float(np.sum(p0_v[i0]) + np.sum(p0_v[i1]))
        p_val = float(np.sum(p0_v[i1])) / m_val
        v8_coeff = float(
            v8_si.compute_gate_gradient_replacement(
                float(psi_rb[row_i]),
                m_val,
                p_val,
                float(d_term[row_i]) * inv_scale,
                float(d_prod[row_i]) * inv_scale,
                v8_kg,
                beta_kl,
                kappa=cfg.rb_kappa,
                c_scale=cfg.rb_c_scale,
            )
        )
        assert abs(float(out.rb_coeff[row_i]) - v8_coeff) < 1.0e-5

    # Check exact gradient at dz = 0 (epoch 0) and double-where zero-grad on rows 2, 3 and outside slots.
    @jax.jit
    def _eval_and_grad(lg: jax.Array) -> tuple[RBGateSurrogateOut, jax.Array]:
        def _loss_sum(x: jax.Array) -> jax.Array:
            return jnp.sum(
                compute_rb_gate_surrogate(
                    x,
                    jnp.asarray(old_lp),
                    jnp.asarray(ema_lp),
                    jnp.asarray(g01),
                    psi_rb,
                    d_term,
                    d_prod,
                    beta_kl,
                    cfg,
                    inv_adv_scale=inv_scale,
                    active_mask=active,
                ).loss_per_row
            )

        res_o = compute_rb_gate_surrogate(
            lg,
            jnp.asarray(old_lp),
            jnp.asarray(ema_lp),
            jnp.asarray(g01),
            psi_rb,
            d_term,
            d_prod,
            beta_kl,
            cfg,
            inv_adv_scale=inv_scale,
            active_mask=active,
        )
        return res_o, jax.grad(_loss_sum)(lg)

    _, g_logits = _eval_and_grad(logits_0)
    assert bool(jnp.all(jnp.isfinite(g_logits)))
    g_np = np.asarray(g_logits)
    # Rows 2 (ineligible) and 3 (inactive) have exact zero grad & zero loss.
    assert float(out.loss_per_row[2]) == 0.0 and float(out.loss_per_row[3]) == 0.0
    np.testing.assert_array_equal(g_np[2], 0.0)
    np.testing.assert_array_equal(g_np[3], 0.0)
    # Row 0: d(loss)/d(logits) = -rb_coeff * q_1 on G_1, +rb_coeff * q_0 on G_0, 0 outside!
    c0 = float(out.rb_coeff[0])
    q0_r0 = p0_r0[0:3] / np.sum(p0_r0[0:3])
    q1_r0 = p0_r0[3:5] / np.sum(p0_r0[3:5])
    np.testing.assert_allclose(g_np[0, 0:3], c0 * q0_r0, rtol=1.0e-5, atol=1.0e-6)
    np.testing.assert_allclose(g_np[0, 3:5], -c0 * q1_r0, rtol=1.0e-5, atol=1.0e-6)
    np.testing.assert_array_equal(g_np[0, 5:], 0.0)

    # Trust-region clamp test across all 4 sign x overshoot combinations!
    # Row 0 has rb_coeff > 0 (since d_term=1.2 > 0); Row 1 has rb_coeff < 0 (d_term=-0.8 < 0).
    assert float(out.rb_coeff[0]) > 0.0 and float(out.rb_coeff[1]) < 0.0

    # Push BOTH rows beyond TR in their IMPROVING directions: row 0 dz=+0.40, row 1 dz=-0.40 -> clipped!
    lg_over = logits_0.at[0, 3:5].add(0.40).at[1, 1].add(-0.40)
    out_over, g_over_j = _eval_and_grad(lg_over)
    g_over = np.asarray(g_over_j)
    assert bool(out_over.tr_clipped[0]) and bool(out_over.tr_clipped[1])
    np.testing.assert_array_equal(g_over[0], 0.0)
    np.testing.assert_array_equal(g_over[1], 0.0)

    # Push BOTH rows beyond TR in the WORSE (pull-back) direction: row 0 dz=-0.40, row 1 dz=+0.40 -> ACTIVE!
    lg_back = logits_0.at[0, 3:5].add(-0.40).at[1, 1].add(+0.40)
    out_back, g_back_j = _eval_and_grad(lg_back)
    g_back = np.asarray(g_back_j)
    assert (not bool(out_back.tr_clipped[0])) and (not bool(out_back.tr_clipped[1]))
    assert float(np.sum(np.abs(g_back[0, 3:5]))) > 0.0
    assert float(np.abs(g_back[1, 1])) > 0.0
    # Silence unused rng warning while also checking random logits & 2D [T, B, 32] batch shape.
    lg_rand = jnp.asarray(rng.normal(0.0, 0.1, (B, K)).astype(np.float32))
    assert bool(jnp.all(jnp.isfinite(_eval_and_grad(lg_rand)[1])))
    out_2d = compute_rb_gate_surrogate(
        logits_0[None, :, :],
        jnp.asarray(old_lp)[None, :, :],
        jnp.asarray(ema_lp)[None, :, :],
        jnp.asarray(g01)[None, :, :],
        psi_rb[None, :],
        d_term[None, :],
        d_prod[None, :],
        beta_kl,
        cfg,
        inv_adv_scale=inv_scale,
        active_mask=active[None, :],
    )
    np.testing.assert_allclose(
        np.asarray(out_2d.loss_per_row[0]), np.asarray(out.loss_per_row), atol=1.0e-6
    )


def test_p0_nan_inf_sentinel_and_ftz_safety() -> None:
    """Adversarial regression suite for P0-1..P0-4 and P2-1..P2-3 (Wave-51A-Audit)."""
    # P0-1: Zero subnormal 1e-38 literals remain in single_interv.py.
    src_text = _SINGLE_INTERV_PATH.read_text("utf-8")
    assert "e-38" not in src_text.lower(), "Found subnormal 1e-38 literal in single_interv.py"

    # P0-2a: Direct _masked_lse_diff probes with -1e35, -inf, +inf, NaN slots.
    lse_vg = jax.jit(jax.value_and_grad(lambda x, m: jnp.sum(_masked_lse_diff(x, m)), argnums=0))
    lse_cases: list[tuple[str, list[float], list[bool], float, list[float]]] = [
        (
            "minus1e35_and_neginf_masked",
            [-1.0e35, -math.inf, 10.0, math.nan],
            [True, True, False, False],
            -1.0e35,
            [1.0, 0.0, 0.0, 0.0],
        ),
        (
            "pair_minus1e35_and_neginf",
            [-1.0e35, -1.0e35, -math.inf, math.inf],
            [True, True, True, False],
            -1.0e35,
            [0.5, 0.5, 0.0, 0.0],
        ),
        (
            "all_nonfinite_masked",
            [-math.inf, -math.inf, math.nan, math.inf],
            [True, True, True, True],
            0.0,
            [0.0, 0.0, 0.0, 0.0],
        ),
        (
            "finite_with_minus1e35_and_nan",
            [-1.0, -1.0e35, -math.inf, math.nan],
            [True, True, True, True],
            -1.0,
            [1.0, 0.0, 0.0, 0.0],
        ),
    ]
    for label, vals, mask_b, exp_val, exp_grad in lse_cases:
        val_j, grad_j = lse_vg(
            jnp.asarray([vals], dtype=jnp.float32), jnp.asarray([mask_b], dtype=jnp.bool_)
        )
        assert bool(jnp.isfinite(val_j)), f"{label}: non-finite value {val_j}"
        assert bool(jnp.all(jnp.isfinite(grad_j))), f"{label}: non-finite grad {grad_j}"
        np.testing.assert_allclose(float(val_j), exp_val, rtol=1.0e-5, atol=1.0e-6)
        np.testing.assert_allclose(np.asarray(grad_j)[0], exp_grad, rtol=1.0e-5, atol=1.0e-6)

    # Shared 2-row surrogate template: row 0 = clean parity anchor, row 1 = poisoned probe.
    B, K = 2, 32
    p0_clean = np.array([0.12, 0.08, 0.10, 0.25, 0.15, 0.30], dtype=np.float64)
    pr_clean = np.array([0.05, 0.20, 0.15, 0.10, 0.20, 0.30], dtype=np.float64)
    clean_old = np.full((B, K), -1.0e30, dtype=np.float32)
    clean_ema = np.full((B, K), -1.0e30, dtype=np.float32)
    clean_lg = np.full((B, K), -1.0e30, dtype=np.float32)
    clean_g01 = np.zeros((B, K), dtype=np.uint8)
    for r in range(B):
        clean_old[r, :6] = np.log(p0_clean)
        clean_ema[r, :6] = np.log(pr_clean)
        clean_lg[r, :6] = np.log(p0_clean) + np.array([0.02, -0.01, 0.03, 0.05, -0.02, 0.0])
        clean_g01[r, 0:3] = GATE_G0
        clean_g01[r, 3:5] = GATE_G1

    d_term = jnp.array([1.2, 0.9], dtype=jnp.float32)
    d_prod = jnp.array([0.5, 0.4], dtype=jnp.float32)

    def _make_surrogate_vg(kappa: float):
        cfg_k = SingleIntervConfig(rb_kappa=kappa, rb_c_scale=0.25, rb_delta_z_max=0.25)

        @jax.jit
        def _run(
            lg: jax.Array,
            olp: jax.Array,
            elp: jax.Array,
            g01: jax.Array,
            psi: jax.Array,
            beta: jax.Array,
            act: jax.Array,
        ) -> tuple[RBGateSurrogateOut, jax.Array]:
            def _loss(x: jax.Array) -> jax.Array:
                return compute_rb_gate_surrogate(
                    x, olp, elp, g01, psi, d_term, d_prod, beta, cfg_k, active_mask=act
                ).loss_mean

            out = compute_rb_gate_surrogate(
                lg, olp, elp, g01, psi, d_term, d_prod, beta, cfg_k, active_mask=act
            )
            return out, jax.grad(_loss)(lg)

        return _run

    runners = {1.0: _make_surrogate_vg(1.0), 0.0: _make_surrogate_vg(0.0)}
    act_both = jnp.array([True, True], dtype=jnp.bool_)
    act_r0_only = jnp.array([True, False], dtype=jnp.bool_)

    def _clean_ref(
        kappa: float, beta_v: float, psi_v: float, act: jax.Array
    ) -> tuple[RBGateSurrogateOut, jax.Array]:
        return runners[kappa](
            jnp.asarray(clean_lg),
            jnp.asarray(clean_old),
            jnp.asarray(clean_ema),
            jnp.asarray(clean_g01),
            jnp.full((B,), psi_v, dtype=jnp.float32),
            jnp.float32(beta_v),
            act,
        )

    # P0-2b: logits_bk = NaN / +inf / -inf on active_mask=False, half-gate, active G_1 (full & sub).
    for kappa in (1.0, 0.0):
        ref_both, ref_g_both = _clean_ref(kappa, 0.05, 0.5, act_both)
        ref_r0, ref_g_r0 = _clean_ref(kappa, 0.05, 0.5, act_r0_only)
        psi_half = jnp.full((B,), 0.5, dtype=jnp.float32)
        beta_05 = jnp.float32(0.05)

        for bad_val in (np.nan, np.inf, -np.inf):
            # (1) active_mask=False with non-finite logits on row 1.
            lg_inact = clean_lg.copy()
            lg_inact[1, :] = bad_val
            out, g = runners[kappa](
                jnp.asarray(lg_inact),
                jnp.asarray(clean_old),
                jnp.asarray(clean_ema),
                jnp.asarray(clean_g01),
                psi_half,
                beta_05,
                act_r0_only,
            )
            assert bool(jnp.isfinite(out.loss_mean)) and bool(jnp.all(jnp.isfinite(g)))
            assert float(out.loss_per_row[1]) == 0.0
            np.testing.assert_array_equal(np.asarray(g)[1], 0.0)
            np.testing.assert_array_equal(
                np.asarray(out.loss_per_row)[0], np.asarray(ref_r0.loss_per_row)[0]
            )
            np.testing.assert_array_equal(np.asarray(g)[0], np.asarray(ref_g_r0)[0])

            # (2) Half-gate (only G_0 present, G_1 absent) with non-finite logits.
            lg_half = clean_lg.copy()
            lg_half[1, :5] = bad_val
            g01_half = clean_g01.copy()
            g01_half[1, 3:5] = GATE_OUT
            out, g = runners[kappa](
                jnp.asarray(lg_half),
                jnp.asarray(clean_old),
                jnp.asarray(clean_ema),
                jnp.asarray(g01_half),
                psi_half,
                beta_05,
                act_both,
            )
            assert bool(jnp.isfinite(out.loss_mean)) and bool(jnp.all(jnp.isfinite(g)))
            assert float(out.loss_per_row[1]) == 0.0
            np.testing.assert_array_equal(np.asarray(g)[1], 0.0)
            np.testing.assert_array_equal(
                np.asarray(out.loss_per_row)[0], np.asarray(ref_both.loss_per_row)[0]
            )
            np.testing.assert_array_equal(np.asarray(g)[0], np.asarray(ref_g_both)[0])

            # (3) Active full G_1 = non-finite (including rb_kappa=0.0 -> zero 0.0 * inf NaN!).
            lg_g1_all = clean_lg.copy()
            lg_g1_all[1, 3:5] = bad_val
            out, g = runners[kappa](
                jnp.asarray(lg_g1_all),
                jnp.asarray(clean_old),
                jnp.asarray(clean_ema),
                jnp.asarray(clean_g01),
                psi_half,
                beta_05,
                act_both,
            )
            assert bool(jnp.isfinite(out.loss_mean)) and bool(jnp.all(jnp.isfinite(g)))
            assert float(out.loss_per_row[1]) == 0.0
            np.testing.assert_array_equal(np.asarray(g)[1], 0.0)
            np.testing.assert_array_equal(
                np.asarray(out.loss_per_row)[0], np.asarray(ref_both.loss_per_row)[0]
            )
            np.testing.assert_array_equal(np.asarray(g)[0], np.asarray(ref_g_both)[0])

            # (4) Active 1 sub-action of multi-slot G_1 = non-finite.
            lg_g1_sub = clean_lg.copy()
            lg_g1_sub[1, 4] = bad_val
            out, g = runners[kappa](
                jnp.asarray(lg_g1_sub),
                jnp.asarray(clean_old),
                jnp.asarray(clean_ema),
                jnp.asarray(clean_g01),
                psi_half,
                beta_05,
                act_both,
            )
            assert bool(jnp.isfinite(out.loss_mean)) and bool(jnp.all(jnp.isfinite(g)))
            assert float(g[1, 4]) == 0.0
            assert float(jnp.max(jnp.abs(g[1]))) < 1.0
            np.testing.assert_array_equal(
                np.asarray(out.loss_per_row)[0], np.asarray(ref_both.loss_per_row)[0]
            )
            np.testing.assert_array_equal(np.asarray(g)[0], np.asarray(ref_g_both)[0])

            # (5) Active row with non-finite logits on G_OUT slots -> exact clean parity!
            lg_gout = clean_lg.copy()
            lg_gout[1, 5:] = bad_val
            out, g = runners[kappa](
                jnp.asarray(lg_gout),
                jnp.asarray(clean_old),
                jnp.asarray(clean_ema),
                jnp.asarray(clean_g01),
                psi_half,
                beta_05,
                act_both,
            )
            assert bool(jnp.isfinite(out.loss_mean)) and bool(jnp.all(jnp.isfinite(g)))
            np.testing.assert_array_equal(np.asarray(g)[1, 5:], 0.0)
            np.testing.assert_array_equal(
                np.asarray(out.loss_per_row), np.asarray(ref_both.loss_per_row)
            )
            np.testing.assert_array_equal(np.asarray(g), np.asarray(ref_g_both))

        # (6) Extreme finite logits causing z_th = (+3e38) - (-3e38) = +inf -> zero 0.0 * inf NaN.
        lg_ovf = clean_lg.copy()
        lg_ovf[1, 0:3] = -3.0e38
        lg_ovf[1, 3:5] = 3.0e38
        out, g = runners[kappa](
            jnp.asarray(lg_ovf),
            jnp.asarray(clean_old),
            jnp.asarray(clean_ema),
            jnp.asarray(clean_g01),
            psi_half,
            beta_05,
            act_both,
        )
        assert bool(jnp.isfinite(out.loss_mean)) and bool(jnp.all(jnp.isfinite(g)))
        assert float(out.loss_per_row[1]) == 0.0
        np.testing.assert_array_equal(np.asarray(g)[1], 0.0)
        np.testing.assert_array_equal(
            np.asarray(out.loss_per_row)[0], np.asarray(ref_both.loss_per_row)[0]
        )
        np.testing.assert_array_equal(np.asarray(g)[0], np.asarray(ref_g_both)[0])

    # P0-3 & P0-4a: ema_logp_bk = -inf and -1.0e30 on entire G_1 & 1 sub-action of G_1 (and G_0),
    # across full grid kl_ema_beta in {0.05, 0.0}, rb_kappa in {1.0, 0.0}, psi_rb in {0.5, 0.0}.
    for beta_v in (0.05, 0.0):
        for kappa in (1.0, 0.0):
            for psi_v in (0.5, 0.0):
                ref_out, ref_g = _clean_ref(kappa, beta_v, psi_v, act_both)
                psi_arr = jnp.full((B,), psi_v, dtype=jnp.float32)
                for bad_val in (-np.inf, -1.0e30):
                    for cols in (slice(3, 5), slice(4, 5), slice(0, 3), slice(2, 3)):
                        ema_bad = clean_ema.copy()
                        ema_bad[1, cols] = bad_val
                        out, g = runners[kappa](
                            jnp.asarray(clean_lg),
                            jnp.asarray(clean_old),
                            jnp.asarray(ema_bad),
                            jnp.asarray(clean_g01),
                            psi_arr,
                            jnp.float32(beta_v),
                            act_both,
                        )
                        assert bool(jnp.isfinite(out.loss_mean))
                        assert bool(jnp.all(jnp.isfinite(out.loss_per_row)))
                        assert bool(jnp.all(jnp.isfinite(g)))
                        assert float(out.k_gate[1]) == 0.0
                        assert float(jnp.max(jnp.abs(g[1]))) < 1.0
                        if kappa == 0.0 or psi_v == 0.0:
                            assert float(out.loss_per_row[1]) == 0.0
                            np.testing.assert_array_equal(np.asarray(g)[1], 0.0)
                        np.testing.assert_array_equal(
                            np.asarray(out.loss_per_row)[0], np.asarray(ref_out.loss_per_row)[0]
                        )
                        np.testing.assert_array_equal(np.asarray(g)[0], np.asarray(ref_g)[0])

    # P0-3 & P0-4b: old_logp_bk = -inf and -1.0e30 on entire G_1 (and G_0) -> finite & zero grad.
    for beta_v in (0.05, 0.0):
        for kappa in (1.0, 0.0):
            ref_out, ref_g = _clean_ref(kappa, beta_v, 0.5, act_both)
            for bad_val in (-np.inf, -1.0e30):
                for cols in (slice(3, 5), slice(0, 3)):
                    old_bad = clean_old.copy()
                    old_bad[1, cols] = bad_val
                    out, g = runners[kappa](
                        jnp.asarray(clean_lg),
                        jnp.asarray(old_bad),
                        jnp.asarray(clean_ema),
                        jnp.asarray(clean_g01),
                        jnp.full((B,), 0.5, dtype=jnp.float32),
                        jnp.float32(beta_v),
                        act_both,
                    )
                    assert bool(jnp.isfinite(out.loss_mean))
                    assert bool(jnp.all(jnp.isfinite(out.loss_per_row)))
                    assert bool(jnp.all(jnp.isfinite(g)))
                    assert float(out.loss_per_row[1]) == 0.0
                    assert float(out.rb_coeff[1]) == 0.0
                    assert float(out.k_gate[1]) == 0.0
                    np.testing.assert_array_equal(np.asarray(g)[1], 0.0)
                    np.testing.assert_array_equal(
                        np.asarray(out.loss_per_row)[0], np.asarray(ref_out.loss_per_row)[0]
                    )
                    np.testing.assert_array_equal(np.asarray(g)[0], np.asarray(ref_g)[0])

    # P2-1: FTZ consistency when log_alpha < -90 and log_l_t = +95 (or high log_l_t in_gate).
    sample_jit = jax.jit(sample_single_intervention_dense_bk, static_argnames=("cfg",))
    cfg_ftz = SingleIntervConfig(min_gate_mass=0.0, min_arm_prob=0.0)
    b_ftz = 128
    _, leg_f, desc_f, tok_f = _make_empty_batch(b_ftz)
    for b in range(b_ftz):
        _set_cand(desc_f, leg_f, np.zeros((b_ftz, 32), np.float32), b, 0, kind=1, face=5, prob=1.0)
        _set_cand(
            desc_f, leg_f, np.zeros((b_ftz, 32), np.float32), b, 1, kind=3, face=5, decl_riichi=1
        )
        _set_cand(desc_f, leg_f, np.zeros((b_ftz, 32), np.float32), b, 2, kind=1, face=10)
        tok_f[b, 5, 112] = 1.0
    # k=300 on Cat 0 (eps=0.08, h=0.25): log_alpha = log(0.02) + 300*log(0.75) = -90.22 < -90.
    a_sat = float(cfg_ftz.eps_cats[0])
    st_ftz = TableExplorationState(
        a_cum=jnp.full((b_ftz,), a_sat, dtype=jnp.float32),
        log_b_cum=jnp.full((b_ftz,), -jnp.inf, dtype=jnp.float32),
        a_start=jnp.full((b_ftz,), a_sat, dtype=jnp.float32),
        log_b_seg=jnp.full((b_ftz,), -jnp.inf, dtype=jnp.float32),
        cat_k=jnp.broadcast_to(jnp.array([[300, 0, 0, 0]], dtype=jnp.int32), (b_ftz, 4)),
        intervened=jnp.zeros((b_ftz,), dtype=jnp.bool_),
        seg_spent_at_start=jnp.zeros((b_ftz,), dtype=jnp.bool_),
    )
    # Probe A: G_0=0.0, G_1=-95.7 (log_l_t(G_1)=+95.0), G_OUT=-inf (100% in_gate!).
    lp_ftz_a = np.full((b_ftz, 32), -1.0e30, dtype=np.float32)
    lp_ftz_a[:, 0] = 0.0
    lp_ftz_a[:, 1] = -95.7
    # Probe B: G_OUT=0.0, G_0=-3.8, G_1=-3.8 -> multiple lanes sample in_gate with log_l_t~+3.1
    # so log_alpha + log_l_t ~ -87.1 > -87.3 (normal FP32 > 0 without P2-1!).
    lp_ftz_b = np.full((b_ftz, 32), -1.0e30, dtype=np.float32)
    lp_ftz_b[:, 0] = -3.8
    lp_ftz_b[:, 1] = -3.8
    lp_ftz_b[:, 2] = 0.0
    for lp_ftz, req_in_gate in ((lp_ftz_a, True), (lp_ftz_b, True)):
        res_f = sample_jit(
            jax.random.PRNGKey(2027),
            jnp.asarray(lp_ftz),
            jnp.asarray(leg_f),
            jnp.asarray(desc_f),
            jnp.asarray(tok_f, dtype=jnp.bfloat16),
            st_ftz,
            cfg_ftz,
        )
        assert bool(jnp.all(res_f.elig_mask))
        if req_in_gate:
            assert int(jnp.sum((res_f.chosen_local == 0) | (res_f.chosen_local == 1))) > 0
        assert bool(jnp.all(res_f.alpha_t == 0.0))
        assert bool(jnp.all(res_f.h_actual == 0.0))
        assert bool(jnp.all(~res_f.trigger_now))
        assert bool(jnp.all(jnp.isneginf(res_f.next_state.log_b_cum)))
        assert bool(jnp.all(jnp.isneginf(res_f.next_state.log_b_seg)))
        assert bool(jnp.all(jnp.isneginf(res_f.log_alpha_seg_l)))
        w_f, psi_f = compute_segment_weights_and_rb_psi(
            res_f.log_d_after[None, :],
            res_f.log_alpha_seg_l[None, :],
            jnp.ones((1, b_ftz), dtype=jnp.bool_),
            jnp.zeros((b_ftz,), dtype=jnp.bool_),
        )
        np.testing.assert_allclose(np.asarray(w_f), 1.0, atol=1.0e-6)
        np.testing.assert_array_equal(np.asarray(psi_f), 0.0)

    # P2-2: 32-bit u_trig has P(u == 0) == 0 -> tiny h_actual < 2^-33 never phantom-triggers.
    st_tiny = TableExplorationState(
        a_cum=jnp.full((b_ftz,), a_sat, dtype=jnp.float32),
        log_b_cum=jnp.full((b_ftz,), -jnp.inf, dtype=jnp.float32),
        a_start=jnp.zeros((b_ftz,), dtype=jnp.float32),
        log_b_seg=jnp.full((b_ftz,), -jnp.inf, dtype=jnp.float32),
        cat_k=jnp.broadcast_to(jnp.array([[72, 0, 0, 0]], dtype=jnp.int32), (b_ftz, 4)),
        intervened=jnp.zeros((b_ftz,), dtype=jnp.bool_),
        seg_spent_at_start=jnp.zeros((b_ftz,), dtype=jnp.bool_),
    )
    res_tiny = sample_jit(
        jax.random.PRNGKey(909),
        jnp.asarray(lp_ftz_a),
        jnp.asarray(leg_f),
        jnp.asarray(desc_f),
        jnp.asarray(tok_f, dtype=jnp.bfloat16),
        st_tiny,
        cfg_ftz,
    )
    assert bool(jnp.all(res_tiny.h_actual > 0.0)) and bool(jnp.all(res_tiny.h_actual < 2.0**-33))
    assert bool(jnp.all(~res_tiny.trigger_now))

    # P2-3: Gumbel-max gated on (g0 | g1) & lp_ok never picks sentinel/-inf legal sub-actions in G_1.
    _, leg_p, desc_p, tok_p = _make_empty_batch(b_ftz)
    lp_p = np.full((b_ftz, 32), -1.0e30, dtype=np.float32)
    for b in range(b_ftz):
        _set_cand(desc_p, leg_p, np.zeros((b_ftz, 32), np.float32), b, 0, kind=0, face=-1)
        _set_cand(desc_p, leg_p, np.zeros((b_ftz, 32), np.float32), b, 1, kind=4, face=5)
        _set_cand(desc_p, leg_p, np.zeros((b_ftz, 32), np.float32), b, 2, kind=5, face=5)
        _set_cand(desc_p, leg_p, np.zeros((b_ftz, 32), np.float32), b, 3, kind=6, face=5)
    lp_p[:, 0] = -0.6931472
    lp_p[:, 1] = -0.6931472
    lp_p[:, 2] = -1.0e30
    lp_p[:, 3] = -np.inf
    cfg_p23 = SingleIntervConfig(
        eps_cats=(0.02, 0.90, 0.02, 0.02),
        hazards=(0.5, 1.0, 0.5, 0.5),
        min_gate_mass=0.0,
        min_arm_prob=0.0,
    )
    res_p23 = sample_jit(
        jax.random.PRNGKey(555),
        jnp.asarray(lp_p),
        jnp.asarray(leg_p),
        jnp.asarray(desc_p),
        jnp.asarray(tok_p, dtype=jnp.bfloat16),
        init_table_exploration_state(b_ftz),
        cfg_p23,
    )
    assert int(jnp.sum(res_p23.trigger_now)) > 80
    ch_np = np.asarray(res_p23.chosen_local)
    assert bool(np.all((ch_np == 0) | (ch_np == 1))), f"Selected invalid lp_ok=False slot: {ch_np}"
    assert bool(jnp.all(jnp.isfinite(res_p23.chosen_pi0_logp)))
    assert bool(jnp.all(jnp.isfinite(res_p23.chosen_beh_logp)))
    assert bool(jnp.all(jnp.isfinite(res_p23.log_d_after)))
    assert bool(jnp.all(jnp.isfinite(res_p23.next_state.log_b_cum)))


def test_zero_dot_mxu_ops_in_lowered_hlo() -> None:
    """Prove 0 dot/MXU ops across ALL lowered StableHLO & XLA HLO computations."""
    B, T = 16, 8
    cfg = SingleIntervConfig(rb_kappa=0.5)
    pi0 = jnp.full((B, 32), 1.0 / 32.0, dtype=jnp.float32)
    old_lp = jnp.log(pi0)
    legal = jnp.ones((B, 32), dtype=jnp.bool_)
    desc = jnp.zeros((B, 32, 16), dtype=jnp.int8)
    tok = jnp.zeros((B, 39, 128), dtype=jnp.bfloat16)
    st = init_table_exploration_state(B)
    key = jax.random.PRNGKey(0)

    log_d = jnp.zeros((T, B), dtype=jnp.float32)
    log_al = jnp.full((T, B), -jnp.inf, dtype=jnp.float32)
    done = jnp.zeros((T, B), dtype=jnp.bool_)
    spent = jnp.zeros((B,), dtype=jnp.bool_)

    g01 = jnp.zeros((B, 32), dtype=jnp.uint8).at[:, 0].set(GATE_G0).at[:, 1].set(GATE_G1)
    psi = jnp.full((B,), 0.1, dtype=jnp.float32)
    d_term = jnp.ones((B,), dtype=jnp.float32)
    d_prod = jnp.ones((B,), dtype=jnp.float32)

    dot_re = re.compile(r"(?:stablehlo\.dot|dot_general|\bdot\()")

    computations = [
        (
            "detect_semantic_gates_dense_bk",
            jax.jit(lambda p, leg, d, tk: detect_semantic_gates_dense_bk(p, leg, d, tk, cfg)).lower(
                pi0, legal, desc, tok
            ),
        ),
        (
            "sample_single_intervention_dense_bk",
            jax.jit(
                lambda k, lp, leg, d, tk, s: sample_single_intervention_dense_bk(
                    k, lp, leg, d, tk, s, cfg
                )
            ).lower(key, old_lp, legal, desc, tok, st),
        ),
        (
            "compute_segment_weights_and_rb_psi",
            jax.jit(compute_segment_weights_and_rb_psi).lower(log_d, log_al, done, spent),
        ),
        (
            "compute_rb_gate_surrogate_value_and_grad",
            jax.jit(
                jax.value_and_grad(
                    lambda lg, olp, elp, g, ps, dt, dp: (
                        compute_rb_gate_surrogate(lg, olp, elp, g, ps, dt, dp, 0.05, cfg).loss_mean
                    )
                )
            ).lower(old_lp, old_lp, old_lp, g01, psi, d_term, d_prod),
        ),
    ]
    for name, lowered in computations:
        for dialect in ("stablehlo", "hlo"):
            ir_text = lowered.as_text(dialect)
            hits = dot_re.findall(ir_text)
            assert not hits, f"Found forbidden dot/MXU op(s) {hits} in {name} ({dialect})"


def test_rl_loss_single_interv_external_weights_and_rb_gate() -> None:
    """Verify `actor_minibatch_loss` single-interv external W_T, prefix W_{t-1}, and §5.4 RB gate."""
    from hydra3_tpu.config import V72ModelConfig, V72RlConfig
    from hydra3_tpu.rl_loss import SingleIntervActorBatch, actor_minibatch_loss
    from hydra3_tpu.safetensors_io import init_model_params

    a_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=6,
        enable_event_gru=False,
        is_priv_qcritic=False,
    )
    params = init_model_params(a_cfg, seed=5401)
    B, K = 8, 32
    rng = np.random.default_rng(5402)
    tok = jnp.asarray(rng.normal(0.0, 0.2, (B, 39, 128)), dtype=jnp.bfloat16)
    ev = jnp.zeros((B, 72), dtype=jnp.uint32)
    el = jnp.ones((B,), dtype=jnp.int32)
    lc = jnp.full((B,), 4, dtype=jnp.int32)
    desc = np.full((B, K, 16), -1, dtype=np.int8)
    for b in range(B):
        desc[b, 0, [0, 1, 3, 4, 5, 6]] = [0, 1, 5, 0, 0, 0]
        desc[b, 1, [0, 1, 3, 4, 5, 6]] = [1, 3, 5, 0, 0, 1]
        desc[b, 2, [0, 1, 3, 4, 5, 6]] = [2, 1, 10, 0, 0, 0]
        desc[b, 3, [0, 1, 3, 4, 5, 6]] = [3, 1, 12, 0, 0, 0]
    desc_j = jnp.asarray(desc)
    ch_local = jnp.array([0, 1, 0, 1, 2, 1, 0, 1], dtype=jnp.int32)

    old_lp = np.full((B, K), -1.0e30, dtype=np.float32)
    ema_lp = np.full((B, K), -1.0e30, dtype=np.float32)
    for b in range(B):
        p0 = np.array([0.30, 0.25, 0.25, 0.20], dtype=np.float32)
        pe = np.array([0.20, 0.35, 0.25, 0.20], dtype=np.float32)
        old_lp[b, :4] = np.log(p0)
        ema_lp[b, :4] = np.log(pe)
    old_lp_j = jnp.asarray(old_lp)
    ema_lp_j = jnp.asarray(ema_lp)
    q_zero = jnp.zeros((B, K), dtype=jnp.float32)
    adv_td = jnp.array([2.5, -1.8, 6.5, -7.0, 0.4, 1.2, -0.9, 0.7], dtype=jnp.float32)
    hero_m = jnp.array([True, True, True, True, True, True, False, True], dtype=jnp.bool_)
    rk4 = jnp.zeros((B, 4, 4), dtype=jnp.float32)
    hlg = jnp.zeros((B,), dtype=jnp.float32)
    hlgm = jnp.zeros((B,), dtype=jnp.float32)
    b1 = jnp.zeros((B, 4, 37), dtype=jnp.uint8)
    b2 = jnp.zeros((B, 3, 2), dtype=jnp.uint32)

    rl_base = V72RlConfig(
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.05,
        kl_ema_forward=False,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        ent_cat_weights=(0.0, 0.0, 0.0, 0.0),
        adv_clip=5.0,
        adv_fixed_scale=0.25,
    )
    common_kw: dict[str, Any] = {
        "tokens_bf16": tok,
        "events_u32": ev,
        "event_lens": el,
        "desc_bk": desc_j,
        "legal_counts": lc,
        "chosen_local": ch_local,
        "old_logp": old_lp_j,
        "ema_logp": ema_lp_j,
        "q_priv": q_zero,
        "adv_td": adv_td,
        "hero_mask": hero_m,
        "rank4_soft_tgt": rk4,
        "hlgauss_tgt": hlg,
        "hlgauss_mask": hlgm,
        "b1_target_u8": b1,
        "b2_wait_u64": b2,
        "b2_danger_u64": b2,
        "alpha_q": jnp.float32(0.0),
        "ent_scale": jnp.float32(0.0),
        "skip_actor_value_head": True,
    }

    # 1. si_batch=None -> exact 0.00e+00 parity and zero si_* telemetry.
    (l0, aux0), g0 = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, a_cfg, rl_base, **common_kw), has_aux=True
    )(params)
    for k_si in (
        "si_w_traj_mean",
        "si_w_traj_max",
        "si_ess_frac",
        "si_psi_sum",
        "si_rb_loss",
        "si_rb_tr_clip_frac",
    ):
        assert float(aux0[k_si]) == 0.0, (k_si, aux0[k_si])

    g01 = np.zeros((B, K), dtype=np.uint8)
    g01[:, 0] = GATE_G0
    g01[:, 1] = GATE_G1
    g01_j = jnp.asarray(g01)
    cat_j = jnp.full((B,), CAT_RIICHI_DAMA, dtype=jnp.int8)
    ret_term = jnp.array([1.0, -0.6, 0.8, -1.2, 0.2, 0.9, -0.4, 0.5], dtype=jnp.float32)
    v_state = jnp.array([0.1, 0.0, 0.2, -0.1, 0.0, 0.2, 0.0, 0.1], dtype=jnp.float32)

    # 2. External w_traj outside BOTH PPO ratio & advantage clips + prefix w_prefix on Reverse-KL!
    rl_si_no_rb = V72RlConfig(
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.05,
        kl_ema_forward=False,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        ent_cat_weights=(0.0, 0.0, 0.0, 0.0),
        adv_clip=5.0,
        adv_fixed_scale=0.25,
        single_interv_eps=0.25,
        rb_gate_kappa=0.0,
    )
    si_unit = SingleIntervActorBatch(
        w_traj=jnp.ones((B,), dtype=jnp.float32),
        w_prefix=jnp.ones((B,), dtype=jnp.float32),
        psi_rb=jnp.zeros((B,), dtype=jnp.float32),
        gate_g01_u8=g01_j,
        ret_term=ret_term,
        v_state=v_state,
        cat_id_i8=cat_j,
    )
    (l1, aux1), g1 = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, a_cfg, rl_si_no_rb, si_batch=si_unit, **common_kw),
        has_aux=True,
    )(params)
    assert abs(float(l1) - float(l0)) < 1.0e-6
    assert abs(float(aux1["si_w_traj_mean"]) - 1.0) < 1.0e-6
    assert abs(float(aux1["si_ess_frac"]) - 1.0) < 1.0e-6
    for k_p in params:
        np.testing.assert_allclose(np.asarray(g1[k_p]), np.asarray(g0[k_p]), atol=1.0e-6)

    # Scaling w_traj by 1.25 and w_prefix by 0.80 scales loss_pg by 1.25x (even on clipped adv_td=6.5!)
    # and scales kl_ema by 0.80x EXACTLY!
    si_scaled = SingleIntervActorBatch(
        w_traj=jnp.full((B,), 1.25, dtype=jnp.float32),
        w_prefix=jnp.full((B,), 0.80, dtype=jnp.float32),
        psi_rb=jnp.full((B,), 0.15, dtype=jnp.float32),
        gate_g01_u8=g01_j,
        ret_term=ret_term,
        v_state=v_state,
        cat_id_i8=cat_j,
    )
    l_sc, aux_sc = actor_minibatch_loss(params, a_cfg, rl_si_no_rb, si_batch=si_scaled, **common_kw)
    np.testing.assert_allclose(float(aux_sc["loss_pg"]), 1.25 * float(aux0["loss_pg"]), rtol=1.0e-5)
    np.testing.assert_allclose(float(aux_sc["kl_ema"]), 0.80 * float(aux0["kl_ema"]), rtol=1.0e-5)
    assert float(aux_sc["si_rb_loss"]) == 0.0
    assert abs(float(aux_sc["si_w_traj_max"]) - 1.25) < 1.0e-6
    assert abs(float(aux_sc["si_psi_sum"]) - 7.0 * 0.15) < 1.0e-5  # 7 active hero rows

    # 3. rb_gate_kappa > 0.0 adds non-zero finite RB gate loss & gradients!
    rl_si_rb = V72RlConfig(
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.05,
        kl_ema_forward=False,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        ent_cat_weights=(0.0, 0.0, 0.0, 0.0),
        adv_clip=5.0,
        adv_fixed_scale=0.25,
        single_interv_eps=0.25,
        rb_gate_kappa=0.50,
    )
    (l_rb_tot, aux_rb), g_rb = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, a_cfg, rl_si_rb, si_batch=si_scaled, **common_kw),
        has_aux=True,
    )(params)
    assert math.isfinite(float(l_rb_tot))
    assert float(aux_rb["si_rb_loss"]) != 0.0
    np.testing.assert_allclose(
        float(l_rb_tot) - float(l_sc), float(aux_rb["si_rb_loss"]), atol=1.0e-5
    )
    grad_diff_norm = math.sqrt(
        sum(
            float(jnp.sum((g_rb[k_p] - g1[k_p]) ** 2))
            for k_p in params
            if jnp.all(jnp.isfinite(g_rb[k_p]))
        )
    )
    assert all(bool(jnp.all(jnp.isfinite(g_rb[k_p]))) for k_p in params)
    assert grad_diff_norm > 1.0e-4


def test_trainer_e2e_single_interv_pipelined_parity_and_bounds() -> None:
    """E2E trainer test: config/CLI guards, eps=0 parity, pipelined SOL + bounds + resume."""
    from hydra3_tpu.config import V72ModelConfig, V72RlConfig
    from hydra3_tpu.safetensors_io import init_model_params
    from hydra3_tpu.trainer import Hydra3TpuTrainer, make_initial_train_state
    from scripts.train_tpu_v72 import parse_args
    from tests.test_wave28_rl_perf import _MockFlatRawKPool

    # 1. V72RlConfig fail-closed guards & to_single_interv_config() scaling.
    assert V72RlConfig().to_single_interv_config() is None
    cfg_scaled = V72RlConfig(single_interv_eps=0.125).to_single_interv_config()
    assert cfg_scaled is not None
    assert math.isclose(cfg_scaled.eps, 0.125, abs_tol=1.0e-12)
    assert cfg_scaled.eps_cats == (0.040, 0.040, 0.0325, 0.0125)
    cfg_explicit = V72RlConfig(
        single_interv_eps=0.20,
        single_interv_eps_cats=(0.05, 0.05, 0.05, 0.05),
    ).to_single_interv_config()
    assert cfg_explicit is not None and cfg_explicit.eps_cats == (0.05, 0.05, 0.05, 0.05)

    for bad_kw in (
        {"single_interv_eps": 0.25, "q_beh_commit_floor": 0.025},
        {"single_interv_eps": -0.01},
        {"single_interv_eps": 0.99},
        {"rb_gate_kappa": 0.25, "single_interv_eps": 0.0, "kl_ema_forward": False},
        {"rb_gate_kappa": 0.25, "single_interv_eps": 0.25, "kl_ema_forward": True},
    ):
        raised = False
        try:
            V72RlConfig(**bad_kw)  # type: ignore[arg-type]
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for V72RlConfig({bad_kw})"

    # CLI flags smoke + fail-closed check (including --retro-event-residual bonus add-on).
    cli_base = ["--tables-dir", "mahcu/assets", "--out-dir", "tmp_si_test"]
    parsed_ok = parse_args(
        cli_base
        + [
            "--single-interv-eps",
            "0.25",
            "--no-kl-ema-forward",
            "--rb-gate-kappa",
            "0.25",
            "--rb-gate-c-scale",
            "0.25",
            "--rb-gate-delta-z-max",
            "0.25",
            "--single-interv-push-late-only",
            "--no-single-interv-require-dama-yaku",
            "--retro-event-residual",
        ]
    )
    assert float(parsed_ok.single_interv_eps) == 0.25
    assert float(parsed_ok.rb_gate_kappa) == 0.25
    assert bool(parsed_ok.single_interv_push_late_only) is True
    assert bool(parsed_ok.single_interv_require_dama_yaku) is False
    assert bool(parsed_ok.retro_event_residual) is True
    for bad_cli in (
        ["--single-interv-eps", "0.25", "--q-beh-commit-floor", "0.025"],
        ["--rb-gate-kappa", "0.25", "--no-kl-ema-forward"],
        ["--single-interv-eps", "0.25", "--rb-gate-kappa", "0.25", "--kl-ema-forward"],
    ):
        raised_cli = False
        try:
            parse_args(cli_base + bad_cli)
        except ValueError:
            raised_cli = True
        assert raised_cli, f"Expected ValueError for parse_args({bad_cli})"

    class _GatedFlatRawKPool(_MockFlatRawKPool):
        """Mock flat raw-K pool injecting all 4 semantic gate categories + periodic hanchans."""

        def _populate_cohort_obs(self, c: int, tick: int) -> None:
            super()._populate_cohort_obs(c, tick)
            v = self._views[c]
            bc = self.batch_per_cohort
            bf16_one = np.uint16(0x3F80)  # bfloat16(1.0)
            bf16_half = np.uint16(0x3F00)  # bfloat16(0.5)
            v["legal_counts"][:] = 4
            v["desc_bk"].fill(-1)
            v["cand_action_id_bk"].fill(0)
            for b in range(bc):
                mode = (b + tick + c) % 4
                if mode == 0:
                    # Cat 0: Riichi vs matched Dama on face 5 with dama_yaku=1.0
                    v["desc_bk"][b, 0, [0, 1, 3, 4, 5, 6]] = [0, 1, 5, 0, 0, 0]
                    v["desc_bk"][b, 1, [0, 1, 3, 4, 5, 6]] = [1, 3, 5, 0, 0, 1]
                    v["desc_bk"][b, 2, [0, 1, 3, 4, 5, 6]] = [2, 1, 10, 0, 0, 0]
                    v["desc_bk"][b, 3, [0, 1, 3, 4, 5, 6]] = [3, 1, 12, 0, 0, 0]
                    v["tok_pub_pad128_u16"][b, 5, 112] = bf16_one
                elif mode == 1:
                    # Cat 1: Call (CHI/PON) vs Pass
                    v["desc_bk"][b, 0, [0, 1, 3, 4, 5, 6]] = [0, 0, -1, 0, 0, 0]
                    v["desc_bk"][b, 1, [0, 1, 3, 4, 5, 6]] = [1, 4, 6, 0, 0, 0]
                    v["desc_bk"][b, 2, [0, 1, 3, 4, 5, 6]] = [2, 5, 6, 0, 0, 0]
                    v["desc_bk"][b, 3, [0, 1, 3, 4, 5, 6]] = [3, 6, 6, 0, 0, 0]
                elif mode == 2:
                    # Cat 2: Push vs Retreat under opp 1 riichi + opp 2 2-meld threat
                    v["desc_bk"][b, 0, [0, 1, 3, 4, 5, 6]] = [0, 1, 1, 0, 0, 0]
                    v["desc_bk"][b, 1, [0, 1, 3, 4, 5, 6]] = [1, 1, 8, 0, 0, 0]
                    v["desc_bk"][b, 2, [0, 1, 3, 4, 5, 6]] = [2, 1, 15, 0, 0, 0]
                    v["desc_bk"][b, 3, [0, 1, 3, 4, 5, 6]] = [3, 2, 16, 0, 1, 0]
                    v["tok_pub_pad128_u16"][b, 35, 26] = bf16_one
                    v["tok_pub_pad128_u16"][b, 36, 33] = bf16_half
                    v["tok_pub_pad128_u16"][b, 1, 28] = bf16_one
                    v["tok_pub_pad128_u16"][b, 1, 34] = bf16_one
                    v["tok_pub_pad128_u16"][b, 8, 22] = bf16_one
                    v["tok_pub_pad128_u16"][b, 8, 28] = np.uint16(0)
                    v["tok_pub_pad128_u16"][b, 8, 34] = np.uint16(0)
                else:
                    # Cat 3: Kan vs Decline
                    v["desc_bk"][b, 0, [0, 1, 3, 4, 5, 6]] = [0, 1, 11, 0, 0, 0]
                    v["desc_bk"][b, 1, [0, 1, 3, 4, 5, 6]] = [1, 2, 13, 0, 1, 0]
                    v["desc_bk"][b, 2, [0, 1, 3, 4, 5, 6]] = [2, 7, 14, 0, 0, 0]
                    v["desc_bk"][b, 3, [0, 1, 3, 4, 5, 6]] = [3, 8, 17, 0, 0, 0]
                v["cand_action_id_bk"][b, :4] = [0, 1, 2, 3]

    def _make_pool(
        num_cohorts: int,
        batch_per_cohort: int,
        seed: int,
        *,
        wire_version: int = 7,
    ) -> Any:
        try:
            import _mahcu_tpu_ext as mext

            assets_dir = _REPO_ROOT / "mahcu" / "assets"
            if assets_dir.is_dir():
                pool_c = mext.MahCuTpuPool(
                    str(assets_dir),
                    batch_per_cohort,
                    num_cohorts,
                    2,
                    seed,
                    0,
                    16,
                    wire_version=wire_version,
                )
                for c_r in range(num_cohorts):
                    pool_c.reset_cohort(c_r, True)
                return pool_c
        except ImportError:
            pass
        return _GatedFlatRawKPool(
            num_cohorts=num_cohorts,
            batch_per_cohort=batch_per_cohort,
            wire_version=6,
            seed=seed,
        )

    using_native_pool = False
    try:
        import _mahcu_tpu_ext as _mext_chk

        using_native_pool = hasattr(_mext_chk, "MahCuTpuPool") and (
            (_REPO_ROOT / "mahcu" / "assets").is_dir()
        )
    except ImportError:
        using_native_pool = False
    eff_wv = 7 if using_native_pool else 6

    a_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=eff_wv,
        enable_event_gru=False,
        is_priv_qcritic=False,
    )
    q_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=eff_wv,
        enable_event_gru=False,
        is_priv_qcritic=True,
    )
    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=5411)
    qp = init_model_params(q_cfg, seed=5412)
    opp_p = init_model_params(a_cfg, seed=5413)
    opp_p1 = init_model_params(a_cfg, seed=5414)
    opp_p2 = init_model_params(a_cfg, seed=5415)

    # 2a. Exact 0.00e+00 parity when single_interv_eps=0.0 vs baseline (pipelined SOL ON!).
    Bc, C, T, K = 64, 2, 16, 4
    base_rl_kw: dict[str, Any] = {
        "gens": 4,
        "batch_per_cohort": Bc,
        "num_cohorts": C,
        "horizon": T,
        "ppo_epochs": 1,
        "critic_epochs": 1,
        "critic_warmup_gens": 0,
        "num_minibatches": 1,
        "use_muon": False,
        "opt_mode": "adamw",
        "use_q_boost": False,
        "alpha_q_start": 0.0,
        "alpha_q_end": 0.0,
        "kl_ema_beta": 0.04,
        "kl_ema_forward": False,
        "b1_weight": 0.0,
        "b2_weight": 0.0,
        "skip_actor_value_head": True,
        "tv_critic_slots": 4,
        "tv_critic_cap": 256,
        "tv_batch_size": 64,
        "tv_min_fill": 1024,
        "fork_max_count": 0,
        "critic_replay_gens": 0,
        "league_table_mix": (0.60, 0.25, 0.05, 0.10),
        "wire_version": eff_wv,
    }
    rl_off_a = V72RlConfig(**base_rl_kw)
    rl_off_b = V72RlConfig(**base_rl_kw, single_interv_eps=0.0, rb_gate_kappa=0.0)
    st_a = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=5414, device=dev, use_muon=False, opt_mode="adamw"
    )
    st_b = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=5414, device=dev, use_muon=False, opt_mode="adamw"
    )
    tr_a = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_off_a, pack_steps=K, device=dev, seed=5415, auto_warmup_compile=False
    )
    tr_b = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_off_b, pack_steps=K, device=dev, seed=5415, auto_warmup_compile=False
    )
    try:
        p_a = _make_pool(C, Bc, seed=5416, wire_version=eff_wv)
        p_b = _make_pool(C, Bc, seed=5416, wire_version=eff_wv)
        st_a1, m_a1 = tr_a.run_generation(st_a, p_a, gen=1, league_opp=opp_p)
        st_b1, m_b1 = tr_b.run_generation(st_b, p_b, gen=1, league_opp=opp_p)
        assert tr_a._last_gen_used_pipelined_sweep and tr_b._last_gen_used_pipelined_sweep
        assert tr_a._pure_v_sweep and tr_b._pure_v_sweep
        assert m_a1["actor_stepped"] == 1.0 and m_b1["actor_stepped"] == 1.0
        for k_p in st_a1.actor:
            diff_a = float(jnp.max(jnp.abs(st_a1.actor[k_p] - st_b1.actor[k_p])))
            assert diff_a == 0.0, f"eps=0 actor drift on {k_p}: {diff_a}"
        for k_p in st_a1.privq:
            diff_q = float(jnp.max(jnp.abs(st_a1.privq[k_p] - st_b1.privq[k_p])))
            assert diff_q == 0.0, f"eps=0 privq drift on {k_p}: {diff_q}"
        assert "si_ess_frac" not in m_a1 and "si_ess_frac" not in m_b1
    finally:
        tr_a.close()
        tr_b.close()

    # 2b. Live pipelined E2E with eps=0.25, kappa=0.0 (1-opp) AND eps=0.25, kappa=0.25 (3-opp)!
    for rb_kappa, opp_kw in (
        (0.0, {"league_opp": opp_p}),
        (0.25, {"league_pool": [opp_p, opp_p1, opp_p2]}),
    ):
        rl_si = V72RlConfig(
            **base_rl_kw,
            single_interv_eps=0.25,
            rb_gate_kappa=rb_kappa,
            rb_gate_c_scale=0.25,
            rb_gate_delta_z_max=0.25,
        )
        st_si = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=5420, device=dev, use_muon=False, opt_mode="adamw"
        )
        tr_si = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_si, pack_steps=K, device=dev, seed=5421, auto_warmup_compile=False
        )
        try:
            pool_si = _make_pool(C, Bc, seed=5422, wire_version=eff_wv)
            saw_elig = False
            saw_trig = False
            for g_i in (1, 2):
                st_si, m_si = tr_si.run_generation(st_si, pool_si, gen=g_i, **opp_kw)
                assert tr_si._last_gen_used_pipelined_sweep is True, (
                    f"Pipelined sweep MUST stay ON under single_interv (kappa={rb_kappa})"
                )
                assert tr_si._pure_v_sweep is True, (
                    f"_pure_v_sweep MUST stay ON under single_interv (kappa={rb_kappa})"
                )
                assert m_si["actor_stepped"] == 1.0
                assert m_si["nonfinite"] == 0.0
                assert all(bool(jnp.all(jnp.isfinite(v))) for v in st_si.actor.values())
                assert all(bool(jnp.all(jnp.isfinite(v))) for v in st_si.privq.values())
                assert 0.0 < m_si["si_w_traj_max"] <= (1.0 / (1.0 - 0.25)) + 1.0e-5, m_si
                assert m_si["si_ess_frac"] >= 0.75 - 1.0e-4, m_si
                if m_si["si_elig_rate"] > 0.0:
                    saw_elig = True
                if m_si["si_trig_rate"] > 0.0:
                    saw_trig = True
                if rb_kappa == 0.0:
                    assert m_si["si_rb_loss"] == 0.0
                else:
                    assert math.isfinite(m_si["si_rb_loss"])
            assert saw_elig, f"Expected eligible semantic gates in rollout (kappa={rb_kappa})"
            assert saw_trig, f"Expected at least one intervention trigger (kappa={rb_kappa})"

            # Verify 1/8 held-out TV calibration lanes remained 100% pure pi_0 (never touched!).
            assert tr_si._tv_ring is not None
            for c_i in range(C):
                ho_c = tr_si._tv_ring._heldout_mask_cohort(c_i)
                assert bool(np.any(ho_c))
                st_c = tr_si._si_state[c_i]
                assert bool(np.all(np.asarray(st_c.a_cum)[ho_c] == 0.0))
                assert bool(np.all(~np.asarray(st_c.intervened)[ho_c]))
                assert bool(np.all(np.asarray(st_c.cat_k)[ho_c] == 0))
                assert bool(np.all(np.isneginf(np.asarray(st_c.log_b_cum)[ho_c])))

            # Strict JSON export_trainer_state / restore_trainer_state bit-exact round-trip!
            exported = tr_si.export_trainer_state()
            encoded = json.dumps(exported, allow_nan=False)
            reloaded = json.loads(encoded)
            tr_res = Hydra3TpuTrainer(
                a_cfg, q_cfg, rl_si, pack_steps=K, device=dev, seed=5421, auto_warmup_compile=False
            )
            try:
                tr_res.restore_trainer_state(reloaded)
                for c_i in range(C):
                    for fld in (
                        "a_cum",
                        "log_b_cum",
                        "a_start",
                        "log_b_seg",
                        "cat_k",
                        "intervened",
                        "seg_spent_at_start",
                    ):
                        np.testing.assert_array_equal(
                            np.asarray(getattr(tr_res._si_state[c_i], fld)),
                            np.asarray(getattr(tr_si._si_state[c_i], fld)),
                        )
                    np.testing.assert_array_equal(
                        tr_res._si_pending_term_done[c_i],
                        tr_si._si_pending_term_done[c_i],
                    )
            finally:
                tr_res.close()
        finally:
            tr_si.close()

    # 2c. Non-flat small-Bc fallback (Bc=32, C=2, T=16, K=4) exercises rollout_step_league_full_w8_si.
    rl_small = V72RlConfig(
        **{**base_rl_kw, "batch_per_cohort": 32, "horizon": 16, "tv_critic_slots": 0},
        single_interv_eps=0.25,
        rb_gate_kappa=0.25,
    )
    st_sm = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=5430, device=dev, use_muon=False, opt_mode="adamw"
    )
    tr_sm = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_small, pack_steps=4, device=dev, seed=5431, auto_warmup_compile=False
    )
    try:
        pool_sm = _make_pool(2, 32, seed=5432, wire_version=eff_wv)
        st_sm, m_sm = tr_sm.run_generation(st_sm, pool_sm, gen=1, league_opp=opp_p)
        assert tr_sm._pure_v_sweep is True
        assert m_sm["actor_stepped"] == 1.0
        assert m_sm["nonfinite"] == 0.0
        assert 0.0 < m_sm["si_w_traj_max"] <= (1.0 / (1.0 - 0.25)) + 1.0e-5
        assert m_sm["si_ess_frac"] >= 0.75 - 1.0e-4
        assert all(bool(jnp.all(jnp.isfinite(v))) for v in st_sm.actor.values())
        assert all(bool(jnp.all(jnp.isfinite(v))) for v in st_sm.privq.values())
    finally:
        tr_sm.close()


def test_phase2b_chunk_update_and_concat_hlo_and_parity() -> None:
    """Phase-2B (C=2, T=1024, Bc=128, K_stage=4): <=20 concat leaves, <50 KiB HLO, 0.00e+00 parity."""
    from hydra3_tpu.config import V72ModelConfig, V72RlConfig
    from hydra3_tpu.trainer import Hydra3TpuTrainer, SingleIntervStepRec

    C, T, Bc, K = 2, 1024, 128, 8
    a_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=6,
        enable_event_gru=False,
        is_priv_qcritic=False,
    )
    q_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=6,
        enable_event_gru=False,
        is_priv_qcritic=True,
    )
    rl_p2b = V72RlConfig(
        gens=2,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        ppo_epochs=1,
        critic_epochs=1,
        critic_warmup_gens=0,
        num_minibatches=1,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.04,
        kl_ema_forward=False,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        single_interv_eps=0.25,
        rb_gate_kappa=0.25,
        wire_version=6,
    )
    dev = jax.devices()[0]
    tr = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_p2b, pack_steps=K, device=dev, seed=5601, auto_warmup_compile=False
    )
    try:
        assert not hasattr(tr, "_stack_si_raw_fn"), (
            "Legacy 14,338-leaf _stack_si_raw_fn must be gone"
        )
        K_stage = tr._resolve_pipe_k(can_pipeline=True, pipe_mode="flat_split_bf16")
        assert K_stage == 4, f"Expected Phase-2B K_stage=4, got {K_stage}"
        K_si = tr._resolve_si_chunk_k(K_stage)
        assert K_si == 4, f"Expected K_si=4, got {K_si}"

        sh = jax.sharding.SingleDeviceSharding(dev)

        def _sds(shape: tuple[int, ...], dtype: Any) -> jax.ShapeDtypeStruct:
            return jax.ShapeDtypeStruct(shape, jnp.dtype(dtype), sharding=sh)

        step_sds = SingleIntervStepRec(
            log_d_after=_sds((Bc,), jnp.float32),
            log_alpha_seg_l=_sds((Bc,), jnp.float32),
            w_prefix_before=_sds((Bc,), jnp.float32),
            gate_g01_u8=_sds((Bc, 32), jnp.uint8),
            cat_id_i8=_sds((Bc,), jnp.int8),
            elig_mask=_sds((Bc,), jnp.bool_),
            trigger_now=_sds((Bc,), jnp.bool_),
        )
        buf_sds = SingleIntervStepRec(
            log_d_after=_sds((T, Bc), jnp.float32),
            log_alpha_seg_l=_sds((T, Bc), jnp.float32),
            w_prefix_before=_sds((T, Bc), jnp.float32),
            gate_g01_u8=_sds((T, Bc, 32), jnp.uint8),
            cat_id_i8=_sds((T, Bc), jnp.int8),
            elig_mask=_sds((T, Bc), jnp.bool_),
            trigger_now=_sds((T, Bc), jnp.bool_),
        )
        spent_sds = tuple(_sds((Bc,), jnp.bool_) for _ in range(C))
        bufs_sds = tuple(buf_sds for _ in range(C))

        # 1. Verify si_concat_cohorts has <= 20 leaves (16) and < 50 KiB StableHLO at full Phase-2B scale.
        concat_leaves = len(jax.tree.leaves((bufs_sds, spent_sds)))
        assert concat_leaves <= 20, f"si_concat_cohorts leaf count {concat_leaves} > 20"
        lo_concat = tr._si_concat_cohorts_fn.lower(bufs_sds, spent_sds)
        concat_hlo_bytes = len(lo_concat.as_text("stablehlo").encode("utf-8"))
        assert concat_hlo_bytes < 50 * 1024, (
            f"si_concat_cohorts StableHLO too big: {concat_hlo_bytes} B"
        )

        # 2. Verify si_update_chunk has 36 tiny leaves (7 buf + 28 chunk + 1 start) and < 50 KiB StableHLO.
        upd_fn = tr._get_si_update_chunk_fn(K_si)
        chunk_sds = tuple(step_sds for _ in range(K_si))
        s_i32 = _sds((), jnp.int32)
        upd_leaves = len(jax.tree.leaves((buf_sds, chunk_sds, s_i32)))
        assert upd_leaves == 7 + 7 * K_si + 1, f"Unexpected si_update_chunk leaves: {upd_leaves}"
        lo_upd = upd_fn.lower(buf_sds, chunk_sds, s_i32)
        upd_hlo_bytes = len(lo_upd.as_text("stablehlo").encode("utf-8"))
        assert upd_hlo_bytes < 50 * 1024, f"si_update_chunk StableHLO too big: {upd_hlo_bytes} B"
        print(
            f"[SI-HLO Phase-2B C={C} T={T} Bc={Bc} K_stage={K_si}] "
            f"concat: {concat_leaves} leaves, {concat_hlo_bytes} B StableHLO; "
            f"update_chunk: {upd_leaves} leaves, {upd_hlo_bytes} B StableHLO"
        )

        # 3. Bit-exact 0.00e+00 parity vs naive jnp.stack on ALL 8 SingleIntervRawAll fields!
        rng = np.random.default_rng(5602)
        T_par = 16
        rl_par = V72RlConfig(
            **{**rl_p2b.__dict__, "horizon": T_par},
        )
        tr_par = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_par, pack_steps=4, device=dev, seed=5603, auto_warmup_compile=False
        )
        try:
            tr_par._ensure_si_cohort_bufs()
            upd_par = tr_par._get_si_update_chunk_fn(4)
            starts_par = tr_par._get_si_chunk_starts_d(4)
            recs_by_c: list[list[SingleIntervStepRec]] = [[] for _ in range(C)]
            for c_i in range(C):
                for _t_i in range(T_par):
                    rec_t = SingleIntervStepRec(
                        log_d_after=jax.device_put(
                            rng.normal(0.0, 0.5, (Bc,)).astype(np.float32), sh
                        ),
                        log_alpha_seg_l=jax.device_put(
                            np.where(
                                rng.random((Bc,)) < 0.3,
                                rng.normal(-2.0, 1.0, (Bc,)),
                                -np.inf,
                            ).astype(np.float32),
                            sh,
                        ),
                        w_prefix_before=jax.device_put(
                            rng.uniform(0.5, 1.33, (Bc,)).astype(np.float32), sh
                        ),
                        gate_g01_u8=jax.device_put(
                            rng.integers(0, 3, size=(Bc, 32), dtype=np.uint8), sh
                        ),
                        cat_id_i8=jax.device_put(
                            rng.integers(-1, 4, size=(Bc,), dtype=np.int8), sh
                        ),
                        elig_mask=jax.device_put(rng.random((Bc,)) < 0.4, sh),
                        trigger_now=jax.device_put(rng.random((Bc,)) < 0.1, sh),
                    )
                    recs_by_c[c_i].append(rec_t)
                for p_i in range(T_par // 4):
                    chunk_t = tuple(recs_by_c[c_i][p_i * 4 : (p_i + 1) * 4])
                    tr_par._si_cohort_bufs[c_i] = upd_par(
                        tr_par._si_cohort_bufs[c_i], chunk_t, starts_par[p_i]
                    )
            spent_list = tuple(jax.device_put(rng.random((Bc,)) < 0.25, sh) for _ in range(C))
            chunked_raw = tr_par._si_concat_cohorts_fn(tuple(tr_par._si_cohort_bufs), spent_list)
            flat_recs = [r for c_i in range(C) for r in recs_by_c[c_i]]
            naive_fields = {
                "log_d_after": jnp.stack([r.log_d_after for r in flat_recs], axis=0),
                "log_alpha_seg_l": jnp.stack([r.log_alpha_seg_l for r in flat_recs], axis=0),
                "w_prefix_before": jnp.stack([r.w_prefix_before for r in flat_recs], axis=0),
                "gate_g01_u8": jnp.stack([r.gate_g01_u8 for r in flat_recs], axis=0),
                "cat_id_i8": jnp.stack([r.cat_id_i8 for r in flat_recs], axis=0),
                "elig_mask": jnp.stack([r.elig_mask for r in flat_recs], axis=0),
                "trigger_now": jnp.stack([r.trigger_now for r in flat_recs], axis=0),
                "seg_spent_init": jnp.stack(spent_list, axis=0),
            }
            for fname, exp_arr in naive_fields.items():
                got_arr = getattr(chunked_raw, fname)
                np.testing.assert_array_equal(np.asarray(got_arr), np.asarray(exp_arr))
        finally:
            tr_par.close()
    finally:
        tr.close()


def test_reset_single_interv_state_and_seg_prefix_consistency() -> None:
    """Verify reset_single_interv_state() clears stale state and w_prefix uses w_seg_prefix_before."""
    from hydra3_tpu.config import V72ModelConfig, V72RlConfig
    from hydra3_tpu.trainer import Hydra3TpuTrainer, _sample_single_interv_hero_step

    Bc, C = 8, 2
    a_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=6,
        enable_event_gru=False,
        is_priv_qcritic=False,
    )
    q_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=6,
        enable_event_gru=False,
        is_priv_qcritic=True,
    )
    rl_si = V72RlConfig(
        gens=2,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=8,
        ppo_epochs=1,
        critic_epochs=1,
        critic_warmup_gens=0,
        num_minibatches=1,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.04,
        kl_ema_forward=False,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        single_interv_eps=0.25,
        wire_version=6,
    )
    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    tr_src = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_si, pack_steps=4, device=dev, seed=5610, auto_warmup_compile=False
    )
    tr_res = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_si, pack_steps=4, device=dev, seed=5610, auto_warmup_compile=False
    )
    tr_off = Hydra3TpuTrainer(
        a_cfg,
        q_cfg,
        V72RlConfig(**{**rl_si.__dict__, "single_interv_eps": 0.0}),
        pack_steps=4,
        device=dev,
        seed=5610,
        auto_warmup_compile=False,
    )
    try:
        # 1. Populate stale mid-hanchan state, export -> restore -> reset_single_interv_state().
        for c_i in range(C):
            tr_src._si_state[c_i] = TableExplorationState(
                a_cum=jax.device_put(np.full((Bc,), 0.15, dtype=np.float32), sh),
                log_b_cum=jax.device_put(np.full((Bc,), -1.25, dtype=np.float32), sh),
                a_start=jax.device_put(np.full((Bc,), 0.08, dtype=np.float32), sh),
                log_b_seg=jax.device_put(np.full((Bc,), -2.0, dtype=np.float32), sh),
                cat_k=jax.device_put(np.full((Bc, 4), 2, dtype=np.int32), sh),
                intervened=jax.device_put(np.ones((Bc,), dtype=np.bool_), sh),
                seg_spent_at_start=jax.device_put(np.ones((Bc,), dtype=np.bool_), sh),
            )
            tr_src._si_pending_term_done[c_i][:] = True

        reloaded = json.loads(json.dumps(tr_src.export_trainer_state(), allow_nan=False))
        tr_res.restore_trainer_state(reloaded)
        # Before reset: restored state preserves mid-hanchan values for in-process callers.
        assert bool(np.all(np.asarray(tr_res._si_state[0].intervened)))
        assert bool(np.all(tr_res._si_pending_term_done[0]))

        # After reset_single_interv_state(): exact East-1 zero state!
        tr_res.reset_single_interv_state()
        fresh = init_table_exploration_state(Bc)
        for c_i in range(C):
            for fld in (
                "a_cum",
                "log_b_cum",
                "a_start",
                "log_b_seg",
                "cat_k",
                "intervened",
                "seg_spent_at_start",
            ):
                np.testing.assert_array_equal(
                    np.asarray(getattr(tr_res._si_state[c_i], fld)),
                    np.asarray(getattr(fresh, fld)),
                )
            assert not bool(np.any(tr_res._si_pending_term_done[c_i]))
        # Safe no-op when single_interv is disabled.
        tr_off.reset_single_interv_state()

        # 2. Fix 4: _sample_single_interv_hero_step records w_prefix_before == res.w_seg_prefix_before.
        si_cfg = SingleIntervConfig()
        pi0, legal, desc, tok = _make_empty_batch(Bc)
        for b in range(Bc):
            _set_cand(desc, legal, pi0, b, 0, kind=1, face=5, prob=0.4)
            _set_cand(desc, legal, pi0, b, 1, kind=3, face=5, decl_riichi=1, prob=0.6)
            tok[b, 5, 112] = 1.0
        logits_j = jnp.asarray(_probs_to_logp(pi0, legal))
        lc_j = jnp.full((Bc,), 2, dtype=jnp.int32)
        desc_j = jnp.asarray(desc)
        tok_j = jnp.asarray(tok, dtype=jnp.bfloat16)
        pend_z = jnp.zeros((Bc,), dtype=jnp.bool_)
        ho_z = jnp.zeros((Bc,), dtype=jnp.bool_)
        key = jax.random.PRNGKey(5611)

        # Case A (a_start == 0, seg_spent_at_start == False, log_b_seg == log_b_cum): 0.00e+00 identical!
        st_zero_start = TableExplorationState(
            a_cum=jnp.full((Bc,), 0.10, dtype=jnp.float32),
            log_b_cum=jnp.full((Bc,), -1.8, dtype=jnp.float32),
            a_start=jnp.zeros((Bc,), dtype=jnp.float32),
            log_b_seg=jnp.full((Bc,), -1.8, dtype=jnp.float32),
            cat_k=jnp.ones((Bc, 4), dtype=jnp.int32),
            intervened=jnp.zeros((Bc,), dtype=jnp.bool_),
            seg_spent_at_start=jnp.zeros((Bc,), dtype=jnp.bool_),
        )
        res_ref_a = sample_single_intervention_dense_bk(
            key, logits_j, jnp.asarray(legal), desc_j, tok_j, st_zero_start, si_cfg
        )
        _, _, _, rec_dense_a = _sample_single_interv_hero_step(
            key, logits_j, lc_j, desc_j, tok_j, st_zero_start, pend_z, ho_z, si_cfg
        )
        np.testing.assert_array_equal(
            np.asarray(rec_dense_a.w_prefix_before), np.asarray(res_ref_a.w_prefix_before)
        )
        np.testing.assert_array_equal(
            np.asarray(rec_dense_a.w_prefix_before), np.asarray(res_ref_a.w_seg_prefix_before)
        )

        # Case B (cross-gen segment a_start > 0, plus pre-spent lanes): equals w_seg_prefix_before!
        st_cross = TableExplorationState(
            a_cum=jnp.full((Bc,), 0.18, dtype=jnp.float32),
            log_b_cum=jnp.full((Bc,), -1.2, dtype=jnp.float32),
            a_start=jnp.full((Bc,), 0.12, dtype=jnp.float32),
            log_b_seg=jnp.full((Bc,), -3.0, dtype=jnp.float32),
            cat_k=jnp.full((Bc, 4), 2, dtype=jnp.int32),
            intervened=jnp.array([True, False, True, False, True, False, True, False]),
            seg_spent_at_start=jnp.array([True, False, True, False, True, False, True, False]),
        )
        res_ref_b = sample_single_intervention_dense_bk(
            key, logits_j, jnp.asarray(legal), desc_j, tok_j, st_cross, si_cfg
        )
        _, _, _, rec_dense_b = _sample_single_interv_hero_step(
            key, logits_j, lc_j, desc_j, tok_j, st_cross, pend_z, ho_z, si_cfg
        )
        np.testing.assert_array_equal(
            np.asarray(rec_dense_b.w_prefix_before), np.asarray(res_ref_b.w_seg_prefix_before)
        )
        assert not np.allclose(
            np.asarray(rec_dense_b.w_prefix_before), np.asarray(res_ref_b.w_prefix_before)
        )
        # Pre-spent lanes get exact 1.0 under segment-conditional measure P(. | s_start)!
        np.testing.assert_array_equal(np.asarray(rec_dense_b.w_prefix_before)[0::2], 1.0)

        # Also verify the partitioned `hero_gids != None` branch!
        gids = jnp.array([0, 1, 2, 3, Bc, Bc, Bc, Bc], dtype=jnp.int32)
        _, _, _, rec_part_b = _sample_single_interv_hero_step(
            key, logits_j, lc_j, desc_j, tok_j, st_cross, pend_z, ho_z, si_cfg, hero_gids=gids
        )
        np.testing.assert_array_equal(
            np.asarray(rec_part_b.w_prefix_before)[:4],
            np.asarray(res_ref_b.w_seg_prefix_before)[:4],
        )
        np.testing.assert_array_equal(np.asarray(rec_part_b.w_prefix_before)[4:], 1.0)
    finally:
        tr_src.close()
        tr_res.close()
        tr_off.close()


def test_warmup_compile_single_interv_and_boot_kernels() -> None:
    """Verify warmup_compile pre-lowers si_begin_segment, si_reset_tables, chunk/concat & boot JITs."""
    from hydra3_tpu.config import V72ModelConfig, V72RlConfig
    from hydra3_tpu.safetensors_io import init_model_params
    from hydra3_tpu.trainer import Hydra3TpuTrainer, make_initial_train_state
    from tests.test_wave28_rl_perf import _make_part_slices, _make_raw_k_slices

    Bc, C, T, K = 64, 2, 16, 4
    a_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=6,
        enable_event_gru=False,
        is_priv_qcritic=False,
    )
    q_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=6,
        enable_event_gru=False,
        is_priv_qcritic=True,
    )
    rl_wu = V72RlConfig(
        gens=2,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        ppo_epochs=1,
        critic_epochs=1,
        critic_warmup_gens=0,
        num_minibatches=1,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.04,
        kl_ema_forward=False,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.60, 0.25, 0.05, 0.10),
        unify_trunc_head=True,
        single_interv_eps=0.25,
        rb_gate_kappa=0.25,
        wire_version=6,
    )
    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=5620)
    qp = init_model_params(q_cfg, seed=5621)
    opp_p = init_model_params(a_cfg, seed=5622)
    st = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=5623, device=dev, use_muon=False, opt_mode="adamw"
    )
    tr = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_wu, pack_steps=K, device=dev, seed=5624, auto_warmup_compile=False
    )
    try:
        timings = tr.warmup_compile(
            st,
            league_opp=opp_p,
            use_host_partition=True,
            use_flat_rollout=True,
            use_flat_raw_k=True,
            flat_part_slices_fn=_make_part_slices,
            flat_raw_k_slices_fn=_make_raw_k_slices,
            use_flat_rollout_split=True,
            max_workers=4,
            force_on_cpu=True,
        )
        for req_key in (
            "compile_si_begin_segment_s",
            "compile_si_reset_tables_s",
            "compile_si_update_chunk_s",
            "compile_si_concat_cohorts_s",
            "compile_rollout_league_flat_split_bf16_s",
            "compile_rollout_league_flat_split_bf16_boot_s",
        ):
            assert req_key in timings, f"Missing warmup key {req_key}; got {sorted(timings)}"
        if "compile_rollout_league_3opp_flat_split_bf16_s" in timings:
            assert "compile_rollout_league_3opp_flat_split_bf16_boot_s" in timings
        assert "compile_stack_si_raw_s" not in timings
    finally:
        tr.close()


def test_validate_league_anchor_cfg_compat_retro_residual() -> None:
    """Verify _validate_league_anchor_cfg_compat guards legacy retro vs residual retro actors."""
    from hydra3_tpu.config import READOUT_MODE_EDIT, V72ModelConfig
    from hydra3_tpu.safetensors_io import (
        init_model_params,
        params_to_numpy_f32,
        save_safetensors_numpy,
    )
    from scripts.train_tpu_v72 import _validate_league_anchor_cfg_compat

    cfg_v6 = V72ModelConfig.from_preset(
        "4m", readout_mode=READOUT_MODE_EDIT, retro_event_pool=False, retro_event_residual=False
    )
    cfg_legacy_retro = V72ModelConfig.from_preset(
        "4m", readout_mode=READOUT_MODE_EDIT, retro_event_pool=True, retro_event_residual=False
    )
    cfg_res_only = V72ModelConfig.from_preset(
        "4m", readout_mode=READOUT_MODE_EDIT, retro_event_pool=False, retro_event_residual=True
    )
    cfg_pool_and_res = V72ModelConfig.from_preset(
        "4m", readout_mode=READOUT_MODE_EDIT, retro_event_pool=True, retro_event_residual=True
    )

    p_base_np = params_to_numpy_f32(init_model_params(cfg_v6, seed=5630))
    p_res_np = params_to_numpy_f32(init_model_params(cfg_res_only, seed=5631))

    with tempfile.TemporaryDirectory(prefix="w56_retro_compat_") as td:
        td_p = Path(td)
        f_v6 = td_p / "v6_base.safetensors"
        f_legacy = td_p / "legacy_retro.safetensors"
        f_res = td_p / "res_only.safetensors"
        f_pool_res = td_p / "pool_and_res.safetensors"

        save_safetensors_numpy(f_v6, p_base_np, cfg=cfg_v6)
        save_safetensors_numpy(f_legacy, p_base_np, cfg=cfg_legacy_retro)
        save_safetensors_numpy(f_res, p_res_np, cfg=cfg_res_only)
        save_safetensors_numpy(f_pool_res, p_res_np, cfg=cfg_pool_and_res)

        # Allowed pairs: v6 (pool=False, res=False) under (pool=True, res=True) & (pool=False, res=True).
        for anc_f, act_c in (
            (f_v6, cfg_v6),
            (f_v6, cfg_pool_and_res),
            (f_v6, cfg_res_only),
            (f_legacy, cfg_legacy_retro),
            (f_res, cfg_res_only),
            (f_res, cfg_pool_and_res),
            (f_pool_res, cfg_pool_and_res),
            (f_pool_res, cfg_res_only),
        ):
            _validate_league_anchor_cfg_compat(str(anc_f), act_c)

        # Rejected pairs: legacy replacement-mode (pool=True, res=False) under res=True actors,
        # and residual actors under non-residual actors!
        for anc_f, act_c, exp_field in (
            (f_legacy, cfg_pool_and_res, "retro_event_residual"),
            (f_legacy, cfg_res_only, "retro_event_residual"),
            (f_legacy, cfg_v6, "retro_event_pool"),
            (f_v6, cfg_legacy_retro, "retro_event_pool"),
            (f_res, cfg_v6, "retro_event_residual"),
            (f_res, cfg_legacy_retro, "retro_event_residual"),
            (f_pool_res, cfg_v6, "retro_event_residual"),
            (f_pool_res, cfg_legacy_retro, "retro_event_residual"),
        ):
            raised = False
            try:
                _validate_league_anchor_cfg_compat(str(anc_f), act_c)
            except ValueError as exc:
                raised = exp_field in str(exc)
            assert raised, f"Expected ValueError mentioning {exp_field} for {anc_f.name} vs {act_c}"


def main() -> int:
    tests = [
        test_no_hydra3_v8_import_and_config_guards,
        test_state_lifecycle_and_cross_gen_segment_scan,
        test_semantic_gate_detector_all_4_categories_and_edge_cases,
        test_exact_parity_vs_hydra3_v8_multi_step,
        test_monte_carlo_unbiasedness_ess_and_rb_thm82_85,
        test_fp32_stress_k100_and_logp_minus100,
        test_rb_gate_surrogate_thm87_fd_and_tr_clamp,
        test_p0_nan_inf_sentinel_and_ftz_safety,
        test_zero_dot_mxu_ops_in_lowered_hlo,
        test_rl_loss_single_interv_external_weights_and_rb_gate,
        test_trainer_e2e_single_interv_pipelined_parity_and_bounds,
        test_phase2b_chunk_update_and_concat_hlo_and_parity,
        test_reset_single_interv_state_and_seg_prefix_consistency,
        test_warmup_compile_single_interv_and_boot_kernels,
        test_validate_league_anchor_cfg_compat_retro_residual,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} SINGLE-INTERVENTION TPU UNIT TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
