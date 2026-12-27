"""Exact finite-MDP oracle, sequential sampler, JAX grad parity, and CLI tests for Breakthrough #9."""

# ruff: noqa: E402
from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import V72ModelConfig
from hydra3_tpu.paired_pg import (
    PLACEMENT_COMPONENTS,
    U_AVOID4,
    U_FIRST,
    U_TOP2,
    U_TOTAL,
    paired_pg_component_grads,
    paired_pg_surrogate_loss,
    placement_contrast_components,
    placement_utility_components,
    rollout_paired_continuations_tpu,
    sample_distinct_action_pair_np,
    sample_paired_gumbel_actions_dense_bk,
)
from hydra3_tpu.safetensors_io import init_model_params

_PAIRED_PG_PATH = _TPU_PKG_ROOT / "hydra3_tpu" / "paired_pg.py"
_DIAG_CLI_PATH = _TPU_PKG_ROOT / "scripts" / "diag_paired_pg_tpu.py"
_TEST_PATH = Path(__file__).resolve()


def _load_diag_cli_module() -> Any:
    mod_name = "_diag_paired_pg_tpu_under_test"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(mod_name, str(_DIAG_CLI_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _softmax_f64(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    ex = np.exp(shifted)
    return ex / np.sum(ex)


def test_no_hydra3_v8_imports_and_pl120_identities() -> None:
    """Verify strict `hydra3_tpu` self-containment and exact PL120 decomposition identities."""
    for path in (_PAIRED_PG_PATH, _DIAG_CLI_PATH, _TEST_PATH):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("hydra3_v8"), (
                        f"Forbidden hydra3_v8 import in {path.name}:{node.lineno}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("hydra3_v8"), (
                    f"Forbidden hydra3_v8 from-import in {path.name}:{node.lineno}"
                )

    assert U_TOTAL == (90.0, 50.0, -10.0, -130.0)
    assert U_FIRST == (30.0, -10.0, -10.0, -10.0)
    assert U_TOP2 == (30.0, 30.0, -30.0, -30.0)
    assert U_AVOID4 == (30.0, 30.0, 30.0, -90.0)

    ranks_all = np.arange(4, dtype=np.int32)
    u_tot, u_f, u_t, u_a = placement_utility_components(ranks_all, dtype=np.float64)
    assert np.array_equal(u_tot, np.array(U_TOTAL, dtype=np.float64))
    assert np.array_equal(u_f + u_t + u_a, u_tot)
    assert float(np.mean(u_tot)) == 0.0

    ra = np.repeat(ranks_all, 4)
    rb = np.tile(ranks_all, 4)
    du_tot, du_f, du_t, du_a = placement_contrast_components(ra, rb, dtype=np.float64)
    assert np.array_equal(du_f + du_t + du_a, du_tot)
    assert np.array_equal(du_tot, u_tot[ra] - u_tot[rb])


def test_1_exact_finite_mdp_oracle_fp64() -> None:
    """Exhaustively enumerate all `a != b` pairs across `K in {2, 3, 5, 8}` and sharp `max(pi)=0.985`."""
    rng = np.random.default_rng(116001)
    cases: list[tuple[str, np.ndarray]] = []
    for k in (2, 3, 5, 8):
        logits = rng.normal(0.0, 1.1, size=(k,)).astype(np.float64)
        cases.append((f"rand_K{k}", _softmax_f64(logits)))
    # Sharp low-entropy policy: max(pi) = 0.985, Z_ne ~ 0.0297.
    cases.append(("sharp_K5", np.array([0.985, 0.006, 0.004, 0.003, 0.002], dtype=np.float64)))
    cases.append(("sharp_K2", np.array([0.985, 0.015], dtype=np.float64)))

    u_tot4, u_f4, u_t4, u_a4 = placement_utility_components(
        np.arange(4, dtype=np.int32), dtype=np.float64
    )
    ranks4 = np.arange(4, dtype=np.int32)

    for label, pi in cases:
        k = int(pi.shape[0])
        assert abs(float(np.sum(pi)) - 1.0) < 1.0e-15
        z_ne = 1.0 - float(np.sum(pi * pi))
        assert z_ne > 0.0

        # Exact softmax score matrix s[a] = e_a - pi in R^K (satisfies sum_a pi[a] s[a] == 0).
        scores = np.eye(k, dtype=np.float64) - pi[None, :]
        assert float(np.max(np.abs(pi @ scores))) < 1.0e-15

        # Per-action 4-rank outcome probabilities P(rank | a) -> exact Q components.
        rank_probs = rng.dirichlet(np.ones(4, dtype=np.float64), size=(k,))
        q_comps = {
            "total": rank_probs @ u_tot4,
            "first": rank_probs @ u_f4,
            "top2": rank_probs @ u_t4,
            "avoid4": rank_probs @ u_a4,
        }
        r_sum = 0.0
        g_pair = {c: np.zeros((k,), dtype=np.float64) for c in PLACEMENT_COMPONENTS}
        g_exact = {
            c: np.sum((pi * q_comps[c])[:, None] * scores, axis=0) for c in PLACEMENT_COMPONENTS
        }

        # Exhaustive enumeration over all ordered distinct action pairs (a, b) AND rank pairs (ra, rb).
        for a in range(k):
            for b in range(k):
                if a == b:
                    continue
                r_ab = (pi[a] * pi[b]) / z_ne
                r_sum += r_ab
                ds = scores[a] - scores[b]
                p_ra_rb = np.outer(rank_probs[a], rank_probs[b])
                ra_grid = np.repeat(ranks4, 4)
                rb_grid = np.tile(ranks4, 4)
                w_grid = p_ra_rb.reshape(-1)
                du_tot, du_f, du_t, du_a = placement_contrast_components(
                    ra_grid, rb_grid, dtype=np.float64
                )
                coeff = 0.5 * z_ne * r_ab
                g_pair["total"] += coeff * float(np.dot(w_grid, du_tot)) * ds
                g_pair["first"] += coeff * float(np.dot(w_grid, du_f)) * ds
                g_pair["top2"] += coeff * float(np.dot(w_grid, du_t)) * ds
                g_pair["avoid4"] += coeff * float(np.dot(w_grid, du_a)) * ds

        assert abs(r_sum - 1.0) < 1.0e-14, f"{label}: sum r(a,b)={r_sum}"
        for comp in PLACEMENT_COMPONENTS:
            err = float(np.max(np.abs(g_pair[comp] - g_exact[comp])))
            assert err < 1.0e-12, f"{label}/{comp}: max_err={err:.3e}"
        lin_err = float(
            np.max(np.abs((g_pair["first"] + g_pair["top2"] + g_pair["avoid4"]) - g_pair["total"]))
        )
        assert lin_err < 1.0e-12, f"{label}: linear decomp err={lin_err:.3e}"


def test_2_sequential_sampler_empirical_sharp_policy() -> None:
    """100,000 draws on sharp `max(pi)=0.99`: 0 diagonal draws, exact TV, and 3.5 SE zero-bias MC."""
    n_draws = 100_000
    pi = np.array([0.99, 0.005, 0.003, 0.0015, 0.0005], dtype=np.float64)
    k = int(pi.shape[0])
    z_ne_true = float(np.sum(pi * (1.0 - pi)))

    probs_batch = np.broadcast_to(pi[None, :], (n_draws, k)).copy()
    lc_batch = np.full((n_draws,), k, dtype=np.int32)
    rng = np.random.default_rng(20261227)

    act_a, act_b, z_ne_arr, active = sample_distinct_action_pair_np(probs_batch, lc_batch, rng)
    assert bool(np.all(active))
    assert int(np.sum(act_a == act_b)) == 0, "Diagonal a == b draw encountered!"
    assert bool(np.all((act_a >= 0) & (act_a < k) & (act_b >= 0) & (act_b < k)))
    assert float(np.max(np.abs(z_ne_arr.astype(np.float64) - z_ne_true))) < 1.0e-6

    # Also verify zero retries / zero diagonal at extreme max(pi) = 0.9999.
    pi_ext = np.array([0.9999, 0.00006, 0.00004], dtype=np.float64)
    a_ext, b_ext, z_ext, act_ext = sample_distinct_action_pair_np(
        np.broadcast_to(pi_ext[None, :], (4096, 3)), np.full((4096,), 3, dtype=np.int32), rng
    )
    assert bool(np.all(act_ext))
    assert int(np.sum(a_ext == b_ext)) == 0
    assert abs(float(z_ext[0]) - float(np.sum(pi_ext * (1.0 - pi_ext)))) < 1.0e-6

    # Exact r(a, b) empirical distribution & TV check within 3.5 SE.
    r_exact = np.outer(pi, pi) / z_ne_true
    np.fill_diagonal(r_exact, 0.0)
    counts = np.zeros((k, k), dtype=np.float64)
    np.add.at(counts, (act_a, act_b), 1.0)
    r_hat = counts / float(n_draws)
    tv = 0.5 * float(np.sum(np.abs(r_hat - r_exact)))
    tv_se_scale = 0.5 * float(np.sum(np.sqrt(r_exact * (1.0 - r_exact) / float(n_draws))))
    assert tv < 3.5 * tv_se_scale, f"TV={tv:.6f} exceeded 3.5*SE_scale={3.5 * tv_se_scale:.6f}"
    for a in range(k):
        for b in range(k):
            if a == b:
                assert counts[a, b] == 0.0
                continue
            se_ab = math.sqrt(r_exact[a, b] * (1.0 - r_exact[a, b]) / float(n_draws))
            if r_exact[a, b] * n_draws >= 25.0:
                z_ab = abs(r_hat[a, b] - r_exact[a, b]) / max(se_ab, 1.0e-15)
                assert z_ab < 3.5, f"Cell ({a},{b}) z={z_ab:.2f} >= 3.5"

    # Monte Carlo zero-bias gradient check across Total / First / Top-2 / Avoid4 within 3.5 SE.
    rank_probs = np.array(
        [
            [0.24, 0.25, 0.26, 0.25],
            [0.34, 0.28, 0.22, 0.16],
            [0.18, 0.22, 0.26, 0.34],
            [0.30, 0.30, 0.25, 0.15],
            [0.20, 0.25, 0.25, 0.30],
        ],
        dtype=np.float64,
    )
    # Correlated CRN uniform copula preserves exact per-action marginal rank_probs.
    u_shared = rng.random(size=(n_draws,))
    cdf_r = np.cumsum(rank_probs, axis=-1)
    cdf_r[:, -1] = 1.0
    ra = np.argmax(cdf_r[act_a] > u_shared[:, None], axis=-1).astype(np.int32)
    rb = np.argmax(cdf_r[act_b] > u_shared[:, None], axis=-1).astype(np.int32)
    du_tot, du_f, du_t, du_a = placement_contrast_components(ra, rb, dtype=np.float64)

    scores = np.eye(k, dtype=np.float64) - pi[None, :]
    ds = scores[act_a] - scores[act_b]
    u_tot4, u_f4, u_t4, u_a4 = placement_utility_components(
        np.arange(4, dtype=np.int32), dtype=np.float64
    )
    for name, du_vec, u4_vec in (
        ("total", du_tot, u_tot4),
        ("first", du_f, u_f4),
        ("top2", du_t, u_t4),
        ("avoid4", du_a, u_a4),
    ):
        q_exact = rank_probs @ u4_vec
        g_exact = np.sum((pi * q_exact)[:, None] * scores, axis=0)
        g_samples = (0.5 * z_ne_true * du_vec)[:, None] * ds
        g_mean = np.mean(g_samples, axis=0)
        g_se = np.std(g_samples, axis=0, ddof=1) / math.sqrt(float(n_draws))
        max_z = float(np.max(np.abs(g_mean - g_exact) / np.maximum(g_se, 1.0e-15)))
        assert max_z < 3.5, f"{name}: MC zero-bias max|z|={max_z:.2f} >= 3.5"


def test_3_jax_surrogate_loss_and_component_grad_parity() -> None:
    """Verify `-grad L_pair` == analytical `0.5 * z_ne * delta_y * (s(a) - s(b))` & NaN safety."""
    rng = np.random.default_rng(314159)
    bsz, k_max = 8, 10
    logits_np = rng.normal(0.0, 1.2, size=(bsz, k_max)).astype(np.float32)
    lc_np = np.array([5, 4, 2, 1, 0, 8, 3, 6], dtype=np.int32)
    act_a_np = np.array([0, 2, 1, 0, 0, 7, 1, 4], dtype=np.int32)
    act_b_np = np.array([3, 1, 0, 0, 0, 2, 2, 0], dtype=np.int32)
    z_ne_np = np.array([0.62, 0.45, 0.18, 0.0, 0.0, 0.77, 0.51, 0.69], dtype=np.float32)
    active_np = np.array([True, True, True, True, True, True, False, True], dtype=np.bool_)
    ra_np = np.array([0, 3, 1, 2, 0, 3, 1, 0], dtype=np.int32)
    rb_np = np.array([3, 1, 2, 0, 3, 0, 3, 2], dtype=np.int32)
    du_tot_np, du_f_np, du_t_np, du_a_np = placement_contrast_components(ra_np, rb_np)

    # Unit-scale delta_y exact < 1e-6 absolute FP32 parity against analytical 0.5*Z_ne*dy*(s(a)-s(b)).
    dy_unit = (du_tot_np / 120.0).astype(np.float32)
    loss_u, grad_u = jax.value_and_grad(paired_pg_surrogate_loss, argnums=0)(
        jnp.asarray(logits_np),
        jnp.asarray(lc_np),
        jnp.asarray(act_a_np),
        jnp.asarray(act_b_np),
        jnp.asarray(z_ne_np),
        jnp.asarray(dy_unit),
        jnp.asarray(active_np),
    )
    assert np.isfinite(float(loss_u))
    ascent_u = -np.asarray(grad_u, dtype=np.float64)
    assert np.all(np.isfinite(ascent_u))

    eff_active = active_np & (lc_np >= 2)
    n_act = float(np.sum(eff_active))
    expected_u = np.zeros((bsz, k_max), dtype=np.float64)
    for i in range(bsz):
        if not eff_active[i]:
            continue
        k = int(lc_np[i])
        pi = _softmax_f64(logits_np[i, :k].astype(np.float64))
        s_a = -pi.copy()
        s_a[act_a_np[i]] += 1.0
        s_b = -pi.copy()
        s_b[act_b_np[i]] += 1.0
        expected_u[i, :k] = (0.5 * float(z_ne_np[i]) * float(dy_unit[i]) / n_act) * (s_a - s_b)
    max_err_u = float(np.max(np.abs(ascent_u - expected_u)))
    assert max_err_u < 1.0e-6, f"Unit-scale logit grad parity err={max_err_u:.3e}"
    # Inactive, lc=1, and lc=0 rows MUST have exact 0.0 gradient.
    for dead_row in (3, 4, 6):
        assert float(np.max(np.abs(ascent_u[dead_row]))) == 0.0

    # Also check PL120-scale relative error < 1e-6.
    loss_val, grad_logits = jax.value_and_grad(paired_pg_surrogate_loss, argnums=0)(
        jnp.asarray(logits_np),
        jnp.asarray(lc_np),
        jnp.asarray(act_a_np),
        jnp.asarray(act_b_np),
        jnp.asarray(z_ne_np),
        jnp.asarray(du_tot_np),
        jnp.asarray(active_np),
    )
    assert np.isfinite(float(loss_val))
    ascent_logits = -np.asarray(grad_logits, dtype=np.float64)
    expected_pl = expected_u * 120.0
    rel_err = float(np.max(np.abs(ascent_logits - expected_pl))) / max(
        float(np.max(np.abs(expected_pl))), 1.0
    )
    assert rel_err < 1.0e-6, f"PL120-scale relative logit grad parity err={rel_err:.3e}"

    # All-inactive batch -> exact 0 loss and 0 grad with zero NaNs.
    loss0, g0 = jax.value_and_grad(paired_pg_surrogate_loss, argnums=0)(
        jnp.asarray(logits_np),
        jnp.asarray(lc_np),
        jnp.asarray(act_a_np),
        jnp.asarray(act_b_np),
        jnp.asarray(z_ne_np),
        jnp.asarray(du_tot_np),
        jnp.zeros((bsz,), dtype=jnp.bool_),
    )
    assert float(loss0) == 0.0
    assert float(jnp.max(jnp.abs(g0))) == 0.0

    # Parameterized forward_fn: check component grads match direct jax.grad & sum to g_total.
    x_in = jnp.asarray(rng.normal(0.0, 0.5, size=(bsz, 6)).astype(np.float32))
    params = {
        "w": jnp.asarray(rng.normal(0.0, 0.3, size=(6, k_max)).astype(np.float32)),
        "b": jnp.asarray(rng.normal(0.0, 0.1, size=(k_max,)).astype(np.float32)),
    }
    batch = {
        "x": x_in,
        "legal_counts": jnp.asarray(lc_np),
        "act_a": jnp.asarray(act_a_np),
        "act_b": jnp.asarray(act_b_np),
        "z_ne": jnp.asarray(z_ne_np),
        "active_mask": jnp.asarray(active_np),
    }

    def _lin_fwd(p: dict[str, jax.Array], b: dict[str, Any]) -> jax.Array:
        return b["x"] @ p["w"] + p["b"][None, :]

    c_grads = paired_pg_component_grads(
        params,
        _lin_fwd,
        batch,
        jnp.asarray(du_f_np),
        jnp.asarray(du_t_np),
        jnp.asarray(du_a_np),
    )
    direct_tot = jax.grad(
        lambda p: paired_pg_surrogate_loss(
            _lin_fwd(p, batch),
            batch["legal_counts"],
            batch["act_a"],
            batch["act_b"],
            batch["z_ne"],
            jnp.asarray(du_tot_np),
            batch["active_mask"],
        )
    )(params)
    for k_name in ("w", "b"):
        g_tot = np.asarray(c_grads["total"][k_name], dtype=np.float64)
        g_dir = -np.asarray(direct_tot[k_name], dtype=np.float64)
        g_sum = (
            np.asarray(c_grads["first"][k_name], dtype=np.float64)
            + np.asarray(c_grads["top2"][k_name], dtype=np.float64)
            + np.asarray(c_grads["avoid4"][k_name], dtype=np.float64)
        )
        assert float(np.max(np.abs(g_tot - g_dir))) < 1.0e-5
        assert float(np.max(np.abs(g_sum - g_tot))) < 1.0e-5

    # Shared per-pair Gumbel noise produces identical continuation picks on identical branch logits.
    pair_logits = jnp.repeat(jnp.asarray(logits_np[:4]), 2, axis=0)
    pair_lc = jnp.repeat(jnp.array([5, 4, 2, 6], dtype=jnp.int32), 2, axis=0)
    ch_pair, _, _ = sample_paired_gumbel_actions_dense_bk(
        jax.random.PRNGKey(99), pair_logits, pair_lc
    )
    ch_pair_np = np.asarray(ch_pair, dtype=np.int32)
    assert np.array_equal(ch_pair_np[0::2], ch_pair_np[1::2])


def test_4_diag_cli_parser_and_synthetic_smoke() -> None:
    """Verify `diag_paired_pg_tpu.build_arg_parser()`, paired rollout mock, and CPU smoke."""
    cli = _load_diag_cli_module()
    parser = cli.build_arg_parser()

    args = parser.parse_args(
        [
            "--actor-ckpt",
            "/tmp/actor.safetensors",
            "--tables-dir",
            "/tmp/assets",
            "--stratum",
            "s34_close",
            "--pairs-per-wave",
            "64",
            "--waves",
            "8",
            "--no-per-seat-draw-queues",
            "--json-out",
            "/tmp/out.json",
        ]
    )
    assert args.actor_ckpt == "/tmp/actor.safetensors"
    assert args.tables_dir == "/tmp/assets"
    assert args.stratum == "s34_close"
    assert args.pairs_per_wave == 64
    assert args.waves == 8
    assert args.per_seat_draw_queues is False
    assert args.json_out == "/tmp/out.json"

    args_default = parser.parse_args(["--per-seat-draw-queues"])
    assert args_default.stratum == "uniform"
    assert args_default.per_seat_draw_queues is True

    # Mock MahCuTpuPool contract verification for `rollout_paired_continuations_tpu`.
    class _MockPool:
        batch_per_cohort = 8

        def __init__(self) -> None:
            self.mat_calls: list[dict[str, Any]] = []
            self.step_calls: list[dict[str, Any]] = []
            self.tick = 0
            self.n_lanes = 0
            self._views: dict[str, np.ndarray] = {}

        def materialize_crn_forks_indexed(
            self,
            dst_cohort: int,
            snap_indices: np.ndarray,
            k_branches: int,
            pair_seed_base: int,
            **kw: Any,
        ) -> None:
            self.mat_calls.append(
                {
                    "dst_cohort": dst_cohort,
                    "snap_indices": snap_indices.copy(),
                    "k_branches": k_branches,
                    "pair_seed_base": pair_seed_base,
                    **kw,
                }
            )
            self.tick = 0
            self.n_lanes = int(snap_indices.shape[0]) * int(k_branches)
            bc = self.batch_per_cohort
            lc = np.zeros((bc,), dtype=np.int32)
            lc[: self.n_lanes] = 4
            cids = np.tile(np.arange(32, dtype=np.int32)[None, :], (bc, 1))
            self._views = {
                "tok_pub_u16": np.zeros((bc, 39, 128), dtype=np.uint16),
                "events_u32": np.zeros((bc, 72), dtype=np.uint32),
                "event_lens": np.ones((bc,), dtype=np.int32),
                "desc_bk": np.zeros((bc, 32, 16), dtype=np.int8),
                "legal_counts": lc,
                "cand_action_id_bk": cids,
                "actor_seat": np.array([1, 1, 2, 2, 0, 0, 0, 0], dtype=np.int32),
                "is_terminated": np.zeros((bc,), dtype=np.uint8),
                "term_done": np.zeros((bc,), dtype=np.uint8),
                "term_rank4": np.zeros((bc, 4), dtype=np.int32),
            }

        def views(self, _cohort: int) -> dict[str, np.ndarray]:
            return self._views

        def step_and_encode(self, cohort: int, actions: np.ndarray, **kw: Any) -> int:
            self.step_calls.append({"cohort": cohort, "actions": actions.copy(), **kw})
            self.tick += 1
            self._views["term_done"][:] = 0
            if self.tick == 2:
                # Terminate pair 0 branch a (lane 0) after 1 continuation decision.
                self._views["term_done"][0] = 1
                self._views["is_terminated"][0] = 1
                self._views["legal_counts"][0] = 0
                self._views["term_rank4"][0] = np.array([3, 0, 2, 1], dtype=np.int32)
            elif self.tick == 3:
                # Terminate remaining lanes 1, 2, 3 after 2 continuation decisions.
                for ln, rk in ((1, [0, 3, 1, 2]), (2, [2, 1, 0, 3]), (3, [1, 0, 2, 3])):
                    self._views["term_done"][ln] = 1
                    self._views["is_terminated"][ln] = 1
                    self._views["legal_counts"][ln] = 0
                    self._views["term_rank4"][ln] = np.array(rk, dtype=np.int32)
            return 0

    cfg = V72ModelConfig(
        preset="tiny_pg_test",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        enable_event_gru=False,
        enable_attn_res=False,
    )
    params = init_model_params(cfg, seed=42)
    mock_pool = _MockPool()
    res = rollout_paired_continuations_tpu(
        mock_pool,
        params,
        cfg,
        np.array([10, 20, 30], dtype=np.int32),
        np.array([0, 2, 1], dtype=np.int32),
        np.array([3, 0, 2], dtype=np.int32),
        active_mask=np.array([True, False, True], dtype=np.bool_),
        dst_cohort=1,
        pair_seed_base=77,
        per_seat_draw_queues=True,
        step_fn=lambda *_args: jnp.zeros((6,), dtype=jnp.int32),
    )
    assert len(mock_pool.mat_calls) == 1
    assert mock_pool.mat_calls[0]["k_branches"] == 2
    assert mock_pool.mat_calls[0]["encode_priv"] is False
    assert mock_pool.mat_calls[0]["skip_compact"] is True
    assert mock_pool.mat_calls[0]["per_seat_draw_queues"] is True
    assert np.array_equal(mock_pool.mat_calls[0]["snap_indices"], np.array([10, 30]))
    assert all(
        (c["encode_priv"] is False)
        and (c["auto_reset"] is False)
        and (c["skip_compact"] is True)
        and (c["stop_at_kyoku"] is False)
        for c in mock_pool.step_calls
    )
    # Pair 0 (seat 1): rank_a=0, rank_b=3, cont=(1, 2); Pair 1 inactive; Pair 2 (seat 2): (0, 2), cont=(2, 2).
    assert np.array_equal(res.rank_a, np.array([0, 0, 0], dtype=np.int32))
    assert np.array_equal(res.rank_b, np.array([3, 0, 2], dtype=np.int32))
    assert np.array_equal(res.cont_dec_a, np.array([1, 0, 2], dtype=np.int32))
    assert np.array_equal(res.cont_dec_b, np.array([2, 0, 2], dtype=np.int32))
    assert res.total_cont_dec == 7
    assert np.array_equal(res.finished_mask, np.array([True, False, True], dtype=np.bool_))

    # Verify out-of-fold zero-bias t-test stays unbiased when Var(pair) << Var(std) AND catches bias.
    zb_rng = np.random.default_rng(7788)
    dim_zb, k_zb = 2048, 16
    mu_true = zb_rng.normal(0.0, 0.05, size=(dim_zb,))
    g_std_w = [mu_true + zb_rng.normal(0.0, 1.0, size=(dim_zb,)) for _ in range(k_zb)]
    g_pair_w = [mu_true + zb_rng.normal(0.0, 0.2, size=(dim_zb,)) for _ in range(k_zb)]
    zb_unbiased = cli.compute_paired_zero_bias_test(
        [g_pair_w[i] - g_std_w[i] for i in range(k_zb)],
        np.mean(np.stack(g_std_w, axis=0), axis=0),
        slice(0, 64),
        base_waves=[0.5 * (g_pair_w[i] + g_std_w[i]) for i in range(k_zb)],
        seed=99,
    )
    assert zb_unbiased["passed"], f"Unbiased VR test failed: {zb_unbiased}"
    # Inject genuine directional bias along mu_true -> MUST fail zero-bias gate.
    mu_unit = mu_true / np.linalg.norm(mu_true)
    g_biased_w = [g_pair_w[i] + 6.0 * mu_unit for i in range(k_zb)]
    zb_biased = cli.compute_paired_zero_bias_test(
        [g_biased_w[i] - g_std_w[i] for i in range(k_zb)],
        np.mean(np.stack(g_std_w, axis=0), axis=0),
        slice(0, 64),
        base_waves=[0.5 * (g_biased_w[i] + g_std_w[i]) for i in range(k_zb)],
        seed=99,
    )
    assert not zb_biased["passed"], f"Biased test should fail: {zb_biased}"

    # Run tiny 2-wave synthetic diagnostic end-to-end on CPU.
    rep = cli.run_diagnostic(
        actor_params=params,
        actor_cfg=cfg,
        stratum="s34_close",
        pairs_per_wave=4,
        waves=2,
        per_seat_draw_queues=True,
        seed=42,
        synthetic_smoke=True,
    )
    assert rep["verdict"] in ("PROMOTE", "KILL")
    assert set(rep["components"]) == set(PLACEMENT_COMPONENTS)
    # Strict RFC-8259 JSON serialization (zero NaN/Infinity tokens).
    encoded = json.dumps(rep, allow_nan=False)
    assert '"verdict"' in encoded
    for comp in PLACEMENT_COMPONENTS:
        c = rep["components"][comp]
        assert np.isfinite(c["pair"]["rho"])
        assert np.isfinite(c["zero_bias"]["max_abs_z"])
        assert np.isfinite(c["snr_per_extra_dec"])


def main() -> int:
    tests = [
        test_no_hydra3_v8_imports_and_pl120_identities,
        test_1_exact_finite_mdp_oracle_fp64,
        test_2_sequential_sampler_empirical_sharp_policy,
        test_3_jax_surrogate_loss_and_component_grad_parity,
        test_4_diag_cli_parser_and_synthetic_smoke,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} PAIRED_PG ORACLE TESTS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
