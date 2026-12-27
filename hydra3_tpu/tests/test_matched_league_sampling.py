"""CPU-only unit tests for Wave-113C matched weighted league sampling, asymmetric 3-opp buckets, and Pure-TV refill guard.

Covers:
- Exact water-filling PPS + Madow palette sampling (`_draw_cohort_palette`) across K=1..8 and
  skewed simplexes (`sum(p_pal) == 1.0`, `len(set(pal)) == min(K_pos, 3)`, exact marginal `w_i`).
- Weighted table sampling (`_sample_league_tables`, `_sample_league_tables_batch_vec`) preserving
  exact marginal seat shares on BOTH homogeneous and heterogeneous (`is_mixed=True`) halves, plus
  uniform `p_pal=None` backward compatibility.
- Asymmetric 24-aligned `(B_o0, B_o1, B_o2)` 3-opp bucket sizing (`compute_3opp_bucket_caps`)
  achieving `< 1e-4` overflow on `w = [0.70, 0.20, 0.10]` (`eff_opp_p = 0.27075`) and end-to-end
  C++ `FlatPart4Buffer` + JAX `rollout_step_league_3opp_flat_split_bf16_fn` compatibility.
- Pure-TV refill guard skipping `critic_mb_fn` completely when `critic_rollout_weight == 0.0` and
  `not tv_active` while leaving `critic_rollout_weight > 0` paths untouched.
- `train_tpu_v72.py` wiring for `league_opp_weights`, static-weight deficit suppression, and
  `--new-stage` preserving explicit `--init-eval-ema`.
"""

# ruff: noqa: E402
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import importlib.machinery
import importlib.util
import logging
import math
import sys
import types
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

_TPU_PKG_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _TPU_PKG_ROOT.parent
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

# Allow running under `.pixi/envs/default/bin/pytest` without optional `safetensors`.
if "safetensors" not in sys.modules and importlib.util.find_spec("safetensors") is None:
    _st_mod = types.ModuleType("safetensors")
    _st_np_mod = types.ModuleType("safetensors.numpy")
    _st_mod.__spec__ = importlib.machinery.ModuleSpec("safetensors", loader=None)
    _st_np_mod.__spec__ = importlib.machinery.ModuleSpec("safetensors.numpy", loader=None)
    _st_mod.__dict__["safe_open"] = None
    _st_mod.__dict__["numpy"] = _st_np_mod
    _st_np_mod.__dict__["load_file"] = None
    _st_np_mod.__dict__["save_file"] = None
    sys.modules["safetensors"] = _st_mod
    sys.modules["safetensors.numpy"] = _st_np_mod

from hydra3_tpu.config import V72ModelConfig, V72RlConfig
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.trainer import (
    Hydra3TpuTrainer,
    _assign_3opp_buckets_u8,
    _flat_part4_split_bounds,
    compute_3opp_bucket_caps,
    compute_generation_exposure_metrics,
    make_initial_train_state,
)

_TRAIN_SCRIPT_PATH = _TPU_PKG_ROOT / "scripts" / "train_tpu_v72.py"


def _tiny_cfgs(*, wire_version: int = 6) -> tuple[V72ModelConfig, V72ModelConfig]:
    a_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        wire_version=wire_version,
        enable_event_gru=False,
        enable_graph_bias=False,
    )
    q_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=True,
        wire_version=wire_version,
        enable_event_gru=False,
        enable_graph_bias=False,
    )
    return a_cfg, q_cfg


def _make_league_trainer(
    *,
    batch_per_cohort: int = 16,
    league_mixed_table_frac: float = 0.5,
    league_table_mix: tuple[float, float, float, float] | None = (0.0, 0.0, 0.0, 1.0),
    league_opp_weights: list[float] | np.ndarray | None = None,
    seed: int = 11301,
) -> Hydra3TpuTrainer:
    a_cfg, q_cfg = _tiny_cfgs()
    rl_cfg = V72RlConfig(
        gens=4,
        batch_per_cohort=batch_per_cohort,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        use_muon=False,
        opt_mode="adamw",
        b1_weight=0.0,
        b2_weight=0.0,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_mixed_table_frac=league_mixed_table_frac,
        league_table_mix=league_table_mix,
        kl_ema_beta=0.0,
    )
    return Hydra3TpuTrainer(
        a_cfg,
        q_cfg,
        rl_cfg,
        pack_steps=2,
        seed=seed,
        auto_warmup_compile=False,
        league_opp_weights=league_opp_weights,
    )


def test_waterfill_pps_palette_invariants_all_k_and_skewed_simplexes() -> None:
    """Exact water-filling PPS preserves sum(p_pal)==1, distinct slots, and exact marginal w_i."""
    cases: list[tuple[str, list[float]]] = [
        ("k1", [1.0]),
        ("k2_skew", [0.80, 0.20]),
        ("k2_even", [0.50, 0.50]),
        ("k3_skew90", [0.90, 0.05, 0.05]),
        ("k3_order4", [0.70, 0.20, 0.10]),
        ("k3_unif", [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
        ("k4_skew70", [0.70, 0.15, 0.10, 0.05]),
        ("k4_extreme95", [0.95, 0.02, 0.02, 0.01]),
        ("k4_unpinned", [0.30, 0.30, 0.20, 0.20]),
        ("k5_two_pinned", [0.45, 0.40, 0.05, 0.05, 0.05]),
        ("k6_one_pinned", [0.55, 0.15, 0.10, 0.08, 0.07, 0.05]),
        ("k8_long_tail", [0.40, 0.20, 0.10, 0.08, 0.07, 0.06, 0.05, 0.04]),
        ("k5_sparse_zeros", [0.70, 0.0, 0.20, 0.0, 0.10]),
    ]
    tr = _make_league_trainer(seed=11302)
    try:
        for name, w_list in cases:
            w = np.asarray(w_list, dtype=np.float64)
            w = w / float(np.sum(w))
            k = int(w.size)
            k_pos = int(np.sum(w > 1.0e-12))
            n_draws = 20_000 if k_pos >= 4 else 1_000
            marg_accum = np.zeros(k, dtype=np.float64)
            # Adversarial deficit array should never distort exact weighted marginals.
            adv_def = np.arange(k, dtype=np.float64) * 100.0
            for _ in range(n_draws):
                pal, p_pal = tr._draw_cohort_palette(k, opp_weights=w, deficit=adv_def)
                assert len(pal) == 3 and len(p_pal) == 3, f"{name}: bad tuple len"
                assert len(set(pal)) == min(k_pos, 3), (
                    f"{name}: expected {min(k_pos, 3)} distinct slots, got pal={pal}"
                )
                assert all(0.0 <= float(q) <= 1.0 for q in p_pal), f"{name}: bad p_pal={p_pal}"
                assert abs(float(sum(p_pal)) - 1.0) < 1.0e-12, (
                    f"{name}: sum(p_pal)={sum(p_pal):.16f} != 1.0"
                )
                for s_j, q_j in zip(pal, p_pal, strict=True):
                    marg_accum[int(s_j)] += float(q_j)
            emp_marg = marg_accum / float(n_draws)
            max_err = float(np.max(np.abs(emp_marg - w)))
            tol = 1.0e-12 if k_pos <= 3 else 0.008
            assert max_err < tol, (
                f"{name}: marginal mismatch max_err={max_err:.6f} >= {tol} "
                f"(emp={np.round(emp_marg, 5)}, target={np.round(w, 5)})"
            )
    finally:
        tr.close()


def test_weighted_table_sampling_exact_marginals_hom_and_mix() -> None:
    """Monte Carlo seat shares over 20,000 draws match w_i within < 0.008 on BOTH hom and mix."""
    cases: list[tuple[str, list[float]]] = [
        ("k1", [1.0]),
        ("k2", [0.75, 0.25]),
        ("k3_skew90", [0.90, 0.05, 0.05]),
        ("k4_skew70", [0.70, 0.15, 0.10, 0.05]),
        ("k5_two_pinned", [0.45, 0.40, 0.05, 0.05, 0.05]),
        ("k6_skew", [0.50, 0.18, 0.12, 0.08, 0.07, 0.05]),
        ("k8_skew", [0.42, 0.18, 0.12, 0.08, 0.07, 0.05, 0.04, 0.04]),
    ]
    n_draws = 20_000
    for mixed_frac, mode_tag in ((0.0, "hom"), (1.0, "mix")):
        tr = _make_league_trainer(
            league_mixed_table_frac=mixed_frac,
            league_table_mix=(0.0, 0.0, 0.0, 1.0),
            seed=11310 + int(mixed_frac * 100),
        )
        try:
            for name, w_list in cases:
                w = np.asarray(w_list, dtype=np.float64)
                w = w / float(np.sum(w))
                k = int(w.size)
                k_pos = int(np.sum(w > 1.0e-12))
                counts = np.zeros(k, dtype=np.int64)
                if k_pos <= 3:
                    # K <= 3 palette is deterministic; draw all 20,000 tables in one vectorized call.
                    pal, p_pal = tr._draw_cohort_palette(k, opp_weights=w)
                    hm, sos = tr._sample_league_tables(
                        n_draws, k, palette=pal, palette_probs=p_pal, opp_mass=1.0
                    )
                    assert np.array_equal(hm, sos == -1)
                    opp_vals = sos[sos >= 0]
                    counts += np.bincount(opp_vals, minlength=k)
                    if mixed_frac == 0.0:
                        # Homogeneous: all 3 opponent seats on every table share one slot.
                        opp_rows = sos[~hm].reshape(n_draws, 3)
                        assert bool(np.all(opp_rows == opp_rows[:, :1]))
                else:
                    # K >= 4: 20,000 independent cohort palette draws (4 tables/cohort -> 0.008 > 4.5 SE).
                    for _ in range(n_draws):
                        pal, p_pal = tr._draw_cohort_palette(k, opp_weights=w)
                        hm, sos = tr._sample_league_tables(
                            4, k, palette=pal, palette_probs=p_pal, opp_mass=1.0
                        )
                        opp_vals = sos[sos >= 0]
                        for sv in opp_vals.tolist():
                            counts[int(sv)] += 1
                        if mixed_frac == 0.0:
                            opp_rows = sos[~hm].reshape(4, 3)
                            assert bool(np.all(opp_rows == opp_rows[:, :1]))
                emp = counts.astype(np.float64) / float(np.sum(counts))
                max_err = float(np.max(np.abs(emp - w)))
                assert max_err < 0.008, (
                    f"{mode_tag}/{name}: empirical seat share drift max_err={max_err:.5f} >= 0.008 "
                    f"(emp={np.round(emp, 5)}, target={np.round(w, 5)})"
                )
        finally:
            tr.close()

    # Backwards compatibility: palette_probs=None defaults to exact uniform [1/3, 1/3, 1/3].
    tr_u = _make_league_trainer(
        league_mixed_table_frac=0.5,
        league_table_mix=(0.0, 0.0, 0.0, 1.0),
        seed=11399,
    )
    try:
        # 80,000 CRN-aligned games == 20,000 independent 4-seat quads.
        hm_u, sos_u = tr_u._sample_league_tables(
            80_000, 3, palette=(0, 1, 2), opp_mass=1.0, crn_quad_aligned=True
        )
        assert np.array_equal(hm_u, sos_u == -1)
        opp_u = sos_u[sos_u >= 0]
        emp_u = np.bincount(opp_u, minlength=3).astype(np.float64) / float(opp_u.size)
        assert float(np.max(np.abs(emp_u - (1.0 / 3.0)))) < 0.008
    finally:
        tr_u.close()


def _binom_tail_gt(n: int, p: float, cap: int) -> float:
    """Exact P(Binomial(n, p) > cap) in float64."""
    if cap >= n:
        return 0.0
    if cap < 0:
        return 1.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0 if n > cap else 0.0
    q = 1.0 - p
    total = 0.0
    for k in range(cap + 1, n + 1):
        log_pmf = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
        log_pmf += k * math.log(p) + (n - k) * math.log(q)
        total += math.exp(log_pmf)
    return total


def test_asymmetric_3opp_bucket_caps_and_overflow_rate() -> None:
    """Asymmetric (B_o0, B_o1, B_o2) gives < 1e-4 overflow on w=[0.70, 0.20, 0.10] (eff_opp_p=0.27075)."""
    # Uniform / None must stay bit-identical to legacy symmetric bucket caps.
    bh_128, bo_128 = compute_3opp_bucket_caps(128, 0.1625, None)
    assert bh_128 == 120 and bo_128 == (24, 24, 24)
    bh_256, bo_256 = compute_3opp_bucket_caps(256, 0.1625, None)
    assert bh_256 == 256 and bo_256 == (48, 48, 48)
    bh_u3, bo_u3 = compute_3opp_bucket_caps(256, 0.27075, [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    bh_none, bo_none = compute_3opp_bucket_caps(256, 0.27075, None)
    assert bh_u3 == bh_none == 240
    assert bo_u3 == bo_none == (48, 48, 48)

    # Report #7 Order 4 target: w = [0.70, 0.20, 0.10], eff_opp_p = 0.27075.
    w = [0.70, 0.20, 0.10]
    eff_opp_p = 0.27075
    rng = np.random.default_rng(11355)
    for bc in (64, 128, 256, 512):
        b_h3, (b_o0, b_o1, b_o2) = compute_3opp_bucket_caps(bc, eff_opp_p, w)
        assert b_h3 % 24 == 0 or b_h3 == bc
        assert all((b % 24 == 0 and b >= 24) for b in (b_o0, b_o1, b_o2))
        assert b_o0 >= b_o1 >= b_o2
        if bc == 256:
            assert b_h3 == 240
            assert (b_o0, b_o1, b_o2) == (96, 48, 24)

        # Exact union bound on Binomial bucket tails must be << 1e-4.
        p_ovf_ub = sum(
            _binom_tail_gt(bc, eff_opp_p * wj, cap_j)
            for wj, cap_j in zip(w, (b_o0, b_o1, b_o2), strict=True)
        )
        assert p_ovf_ub < 1.0e-4, f"Bc={bc}: Binomial tail union bound {p_ovf_ub:.3e} >= 1e-4"

        # Monte Carlo verification on 100,000 multinomial ticks (matching C++ descending sort).
        p4 = [1.0 - eff_opp_p, eff_opp_p * 0.70, eff_opp_p * 0.20, eff_opp_p * 0.10]
        draws = rng.multinomial(bc, p4, size=100_000)
        hero_ovf = draws[:, 0] > b_h3
        opp_sorted = np.sort(draws[:, 1:], axis=1)[:, ::-1]
        opp_ovf = (opp_sorted[:, 0] > b_o0) | (opp_sorted[:, 1] > b_o1) | (opp_sorted[:, 2] > b_o2)
        emp_ovf = float(np.mean(hero_ovf | opp_ovf))
        assert emp_ovf < 1.0e-4, f"Bc={bc}: empirical overflow rate {emp_ovf:.6e} >= 1e-4"

    # Trainer wiring preserves asymmetric caps from `league_opp_weights` kwarg.
    # mix = (0.378, 0.25, 0.273, 0.099) -> eff_opp_p = 0.25*0.25 + 0.5*0.273 + 0.75*0.099 = 0.27325
    tr = _make_league_trainer(
        batch_per_cohort=256,
        league_table_mix=(0.378, 0.25, 0.273, 0.099),
        league_opp_weights=[0.70, 0.20, 0.10],
        seed=11356,
    )
    try:
        assert tr._b_hero_3 == 240
        assert tr._b_opp_3_caps == (96, 48, 24)
        assert tr._b_opp_3 == 96
        assert tr._flat_league_total_rows >= 240 + 96 + 48 + 24 + tr._b_strag
    finally:
        tr.close()

    # K=4 / K=5 water-filling bucket sizing reflects true conditional palette shares:
    # K=4 [0.70, 0.15, 0.10, 0.05] -> q=(0.70, 0.15, 0.15): E+4.25*std = 10.40+13.42 = 23.82 -> 24.
    _, caps_k4 = compute_3opp_bucket_caps(256, 0.27075, [0.70, 0.15, 0.10, 0.05])
    assert caps_k4 == (96, 24, 24)
    _, caps_k5 = compute_3opp_bucket_caps(256, 0.27075, [0.45, 0.40, 0.05, 0.05, 0.05])
    assert caps_k5 == (72, 72, 24)


def test_asymmetric_flat_part4_cpp_and_jax_3opp_rollout_compat() -> None:
    """Verify C++ FlatPart4Buffer + JAX rollout_step_league_3opp_flat_split_bf16_fn accept asymmetric caps."""
    try:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
    except ImportError:
        return

    bc = 64
    a_cfg, q_cfg = _tiny_cfgs(wire_version=7)
    rl_cfg = V72RlConfig(
        gens=1,
        batch_per_cohort=bc,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        use_muon=False,
        opt_mode="adamw",
        b1_weight=0.0,
        b2_weight=0.0,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.378, 0.25, 0.273, 0.099),
        kl_ema_beta=0.0,
        wire_version=7,
    )
    tr = Hydra3TpuTrainer(
        a_cfg,
        q_cfg,
        rl_cfg,
        pack_steps=2,
        seed=11360,
        auto_warmup_compile=False,
        league_opp_weights=[0.70, 0.20, 0.10],
    )
    try:
        b_h = tr._b_hero_3
        b_o0, b_o1, b_o2 = tr._b_opp_3_caps
        assert (b_h, b_o0, b_o1, b_o2) == (64, 48, 24, 24)
        slices = mext.flat_part4_slices(b_h, b_o0, b_o1, b_o2, 7)
        can_split, s_tail = _flat_part4_split_bounds(slices, b_h, b_o0, b_o1, b_o2)
        assert can_split and s_tail > 0

        pool = mext.MahCuTpuPool(
            str(_REPO_ROOT / "mahcu" / "assets"),
            batch_per_cohort=bc,
            num_cohorts=2,
            num_threads=2,
            seed=11361,
            wire_version=7,
        )
        # Put 30 games in hero (0), 26 in o0 (1), 5 in o1 (2), 3 in o2 (3) — exercises b_o0 > b_o1!
        bid = np.zeros((bc,), dtype=np.uint8)
        bid[30:56] = 1
        bid[56:61] = 2
        bid[61:64] = 3
        comb = np.zeros((bc,), dtype=np.int32)
        bf16_u16, tail_u32, counts4, ovf, *_ = pool.pack_and_stage_flat_3opp_split(
            0, bid, b_h, b_o0, b_o1, b_o2, comb_out=comb
        )
        assert not ovf
        assert tuple(int(x) for x in counts4) == (30, 26, 5, 3)
        assert int(comb[30]) == b_h
        assert int(comb[56]) == b_h + b_o0
        assert int(comb[61]) == b_h + b_o0 + b_o1

        fn_3opp = tr._get_rollout_step_league_3opp_flat_split_bf16_fn(slices, with_si=False)
        ap = init_model_params(a_cfg, seed=11362)
        a_inf = tr._with_actor_infer(ap)
        rk = jax.random.key_data(jax.random.key(11363))
        _, all_ch, all_lp = fn_3opp(
            a_inf,
            a_inf,
            a_inf,
            a_inf,
            jnp.asarray(bf16_u16.view(np.dtype(jnp.bfloat16))),
            jnp.asarray(tail_u32),
            rk,
            jnp.float32(1.0),
        )
        assert all_ch.shape == (tr._flat_league_total_rows,)
        assert all_lp.shape == (tr._flat_league_total_rows, 32)
        assert bool(jnp.all(jnp.isfinite(all_lp)))
    finally:
        tr.close()


class _TinyNoTermMockPool:
    """Minimal CPU mock pool with zero terminal hanchans so tv_ring stays unfilled on Gen 1."""

    def __init__(self, *, num_cohorts: int = 2, batch: int = 8, seed: int = 11370) -> None:
        self.num_cohorts = num_cohorts
        self.batch = batch
        self._rng = np.random.default_rng(seed)
        self._views: list[dict[str, np.ndarray]] = [self._make_views(c) for c in range(num_cohorts)]

    def _make_views(self, cohort: int) -> dict[str, np.ndarray]:
        b = self.batch
        rng = np.random.default_rng(11370 + cohort)
        tok = rng.normal(0.0, 0.1, size=(b, 39, 128)).astype(np.float32)
        tok_bf = jnp.asarray(tok, dtype=jnp.bfloat16)
        tok_u16 = np.asarray(jax.lax.bitcast_convert_type(tok_bf, jnp.uint16), dtype=np.uint16)
        priv_u16 = np.zeros((b, 39, 16), dtype=np.uint16)
        desc_bk = np.zeros((b, 32, 16), dtype=np.int8)
        for k in range(4):
            desc_bk[:, k, 0] = k
        return {
            "tok_pub_pad128_u16": tok_u16,
            "priv_extra_u16": priv_u16,
            "events_u32": np.zeros((b, 72), dtype=np.uint32),
            "event_lens": np.zeros((b,), dtype=np.int32),
            "desc_bk": desc_bk,
            "cand_action_id_bk": np.broadcast_to(
                np.arange(32, dtype=np.int32)[None, :], (b, 32)
            ).copy(),
            "legal_counts": np.full((b,), 4, dtype=np.int32),
            "actor_seat": np.zeros((b,), dtype=np.int32),
            "b1_cd1_u8": np.zeros((b, 4, 37), dtype=np.uint8),
            "b2_wait_u32": np.zeros((b, 6), dtype=np.uint32),
            "b2_danger_u32": np.zeros((b, 6), dtype=np.uint32),
            "term_done": np.zeros((b,), dtype=np.uint8),
            "kyoku_done": np.zeros((b,), dtype=np.uint8),
            "term_rank4": np.tile(np.array([0, 1, 2, 3], dtype=np.int32), (b, 1)),
            "ds4_pts": np.zeros((b, 4), dtype=np.float32),
            "step_stats_u32": np.zeros((10,), dtype=np.uint32),
        }

    def views(self, cohort: int) -> dict[str, np.ndarray]:
        return self._views[cohort]

    def step_and_encode(
        self, cohort: int, _actions: Any, _encode_priv: bool = True, _auto_reset: bool = True
    ) -> int:
        v = self._views[cohort]
        v["actor_seat"][:] = (v["actor_seat"] + 1) & 3
        return int(self.batch * 4)


def test_pure_tv_refill_guard_skips_critic_mb_fn_when_tv_inactive() -> None:
    """critic_rollout_weight==0 & not tv_active skips critic_mb_fn; critic_rollout_weight>0 stays untouched."""
    a_cfg, q_cfg = _tiny_cfgs(wire_version=6)
    rl_pure_tv = V72RlConfig(
        gens=4,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        use_muon=False,
        opt_mode="adamw",
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        use_q_boost=False,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        critic_rollout_weight=0.0,
        critic_replay_gens=0,
        tv_critic_slots=4,
        tv_critic_cap=256,
        tv_batch_size=16,
        tv_min_fill=64,
        tv_critic_weight=1.0,
        tv_critic_passes=1,
        tv_uniform_train=True,
        fork_max_count=0,
        kl_ema_beta=0.0,
    )
    ap = init_model_params(a_cfg, seed=11380)
    qp = init_model_params(q_cfg, seed=11381)
    st0 = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=11382, use_muon=False, opt_mode="adamw"
    )
    tr = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_pure_tv, pack_steps=2, seed=11383, auto_warmup_compile=False
    )
    pool = _TinyNoTermMockPool(num_cohorts=2, batch=8, seed=11384)
    try:
        critic_calls = 0
        orig_get_crit = tr._get_critic_mb_step_fn

        def _counting_get_crit(pion_act: bool, hb_act: bool) -> Any:
            fn = orig_get_crit(pion_act, hb_act)

            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                nonlocal critic_calls
                critic_calls += 1
                return fn(*args, **kwargs)

            return _wrapped

        tr._get_critic_mb_step_fn = _counting_get_crit  # type: ignore[method-assign]

        privq_before = {k: np.array(v, copy=True) for k, v in st0.privq.items()}
        st1, m1 = tr.run_generation(st0, pool, gen=1)
        assert m1["nonfinite"] == 0.0
        assert m1["tv_active"] == 0.0
        assert m1["actor_stepped"] == 1.0
        assert critic_calls == 0, (
            f"Expected 0 critic_mb_fn calls during TV refill, got {critic_calls}"
        )
        assert tr.critic_opt_steps == 0
        assert tr.tv_opt_steps == 0
        for k, arr_before in privq_before.items():
            assert np.array_equal(np.asarray(st1.privq[k]), arr_before), (
                f"Warm-started privq[{k}] mutated while TV ring was refilling!"
            )

        # Once TV ring fills past tv_min_fill, critic_mb_fn activates cleanly on pure TV (crit_slab=None).
        assert tr._tv_ring is not None
        tr._tv_ring.v_fill = 64
        tr._tv_ring.v_ptr = 64
        tr._tv_ring.v_committed_total = 64
        tr._tv_ring._v_dirty_count = 64
        tr._tv_ring.v_rk4[:64, :, 0] = 1.0
        tr._tv_ring.v_ret[:64] = 1.0
        st2, m2 = tr.run_generation(st1, pool, gen=2)
        assert m2["nonfinite"] == 0.0
        assert m2["tv_active"] == 1.0
        assert critic_calls == 1
        assert tr.critic_opt_steps == 1
        assert tr.tv_opt_steps == 1
        assert np.isfinite(m2["critic/q_act_rk4_ce"])
        assert any(
            not np.array_equal(np.asarray(st2.privq[k]), arr_before)
            for k, arr_before in privq_before.items()
        )
    finally:
        tr.close()

    # Rollout-critic path (critic_rollout_weight > 0, e.g. from_scratch) remains 100% untouched.
    rl_ro = V72RlConfig(**{**rl_pure_tv.__dict__, "critic_rollout_weight": 1.0})
    tr_ro = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_ro, pack_steps=2, seed=11385, auto_warmup_compile=False
    )
    try:
        st_ro0 = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=11386, use_muon=False, opt_mode="adamw"
        )
        _, m_ro = tr_ro.run_generation(st_ro0, pool, gen=1)
        assert m_ro["nonfinite"] == 0.0
        assert m_ro["tv_active"] == 0.0
        assert tr_ro.critic_opt_steps == 1
        assert np.isfinite(m_ro["critic/q_act_rk4_ce"])
    finally:
        tr_ro.close()


def test_asymmetric_3opp_sibling_bucket_spill_zero_spurious_stragglers() -> None:
    """n_distinct in {1, 2} spills to sibling buckets before straggling (0 spurious stragglers)."""
    # Case A: n_distinct == 2 with asymmetric caps (96, 48, 24), cnt(s0)=80, cnt(s1)=16.
    bc = 256
    seat_slot = np.full((bc,), -1, dtype=np.int32)
    seat_slot[:80] = 0
    seat_slot[80:96] = 1
    is_frz = seat_slot >= 0
    ordered = [(80, 0), (16, 1)]
    bid2, strag2, b_slots2 = _assign_3opp_buckets_u8(
        is_frz, seat_slot, ordered, (0, 1, 2), 96, 48, 24
    )
    assert b_slots2 == (0, 1, 0)
    assert strag2 == []
    assert int(np.sum(bid2 == 255)) == 0
    assert int(np.sum(bid2 == 1)) == 56
    assert int(np.sum(bid2 == 2)) == 16
    assert int(np.sum(bid2 == 3)) == 24
    assert int(np.sum(bid2 == 0)) == bc - 96

    # Case A overflow: cnt(s0)=130 > 96+24=120 -> fills both sibling buckets (96, 24) and spills only 10.
    seat_slot_ov = np.full((bc,), -1, dtype=np.int32)
    seat_slot_ov[:130] = 0
    seat_slot_ov[130:140] = 1
    bid2_ov, strag2_ov, _ = _assign_3opp_buckets_u8(
        seat_slot_ov >= 0, seat_slot_ov, [(130, 0), (10, 1)], (0, 1, 2), 96, 48, 24
    )
    assert int(np.sum(bid2_ov == 1)) == 96
    assert int(np.sum(bid2_ov == 2)) == 10
    assert int(np.sum(bid2_ov == 3)) == 24
    assert int(np.sum(bid2_ov == 255)) == 10
    assert len(strag2_ov) == 1 and strag2_ov[0][0] == 0 and int(np.sum(strag2_ov[0][1])) == 10

    # Case B: n_distinct == 1 with asymmetric caps (72, 24, 72), cnt(s0)=120 <= 168 -> 0 stragglers.
    seat_slot1 = np.full((bc,), -1, dtype=np.int32)
    seat_slot1[:120] = 0
    bid1, strag1, b_slots1 = _assign_3opp_buckets_u8(
        seat_slot1 >= 0, seat_slot1, [(120, 0)], (0, 1, 2), 72, 24, 72
    )
    assert b_slots1 == (0, 0, 0)
    assert strag1 == []
    assert int(np.sum(bid1 == 255)) == 0
    assert int(np.sum(bid1 == 1)) <= 72
    assert int(np.sum(bid1 == 2)) == 24
    assert int(np.sum(bid1 == 3)) <= 72
    assert int(np.sum(bid1 == 1) + np.sum(bid1 == 2) + np.sum(bid1 == 3)) == 120

    # Case B overflow: cnt(s0)=180 > 72+24+72=168 -> fills all 3 buckets (72, 24, 72) and spills only 12.
    seat_slot1_ov = np.full((bc,), -1, dtype=np.int32)
    seat_slot1_ov[:180] = 0
    bid1_ov, strag1_ov, _ = _assign_3opp_buckets_u8(
        seat_slot1_ov >= 0, seat_slot1_ov, [(180, 0)], (0, 1, 2), 72, 24, 72
    )
    assert int(np.sum(bid1_ov == 1)) == 72
    assert int(np.sum(bid1_ov == 2)) == 24
    assert int(np.sum(bid1_ov == 3)) == 72
    assert int(np.sum(bid1_ov == 255)) == 12
    assert len(strag1_ov) == 1 and strag1_ov[0][0] == 0 and int(np.sum(strag1_ov[0][1])) == 12


def test_legacy_checkpoint_resume_recomputes_cohort_palette_probs() -> None:
    """Restoring a legacy checkpoint without cohort_palette_probs refreshes p_pal immediately on Gen 1."""
    a_cfg, q_cfg = _tiny_cfgs(wire_version=6)
    rl_cfg = V72RlConfig(
        gens=32,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        use_muon=False,
        opt_mode="adamw",
        b1_weight=0.0,
        b2_weight=0.0,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        frozen_league_frac=0.25,
        league_rotate_gens=64,
        kl_ema_beta=0.0,
    )
    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=2, seed=11390, auto_warmup_compile=False)
    pool = _TinyNoTermMockPool(num_cohorts=2, batch=8, seed=11391)
    try:
        # Simulate legacy trainer_state JSON (has cohort_palette, no cohort_palette_probs, mid-rotation).
        legacy_state = tr.export_trainer_state()
        legacy_state["cohort_palette"] = [[0, 1, 2], [1, 2, 3]]
        legacy_state["cohort_last_rot_gen"] = [10, 10]
        legacy_state.pop("cohort_palette_probs", None)
        tr.restore_trainer_state(legacy_state)
        assert tr._cohort_palette_probs_restored is False
        assert tr._cohort_palette_probs == [
            (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
            (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        ]

        ap = init_model_params(a_cfg, seed=11392)
        qp = init_model_params(q_cfg, seed=11393)
        opps = [init_model_params(a_cfg, seed=11400 + i) for i in range(4)]
        st = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=11394, use_muon=False, opt_mode="adamw"
        )
        w4 = np.array([0.70, 0.15, 0.10, 0.05], dtype=np.float64)
        st, m = tr.run_generation(st, pool, gen=15, league_pool=opps, league_opp_weights=w4)
        assert m["nonfinite"] == 0.0
        assert tr._cohort_palette_probs_restored is True
        # Exact water-filling for [0.70, 0.15, 0.10, 0.05] pins slots 0 & 1 -> p_pal == (0.70, 0.15, 0.15).
        for c in range(2):
            assert abs(tr._cohort_palette_probs[c][0] - 0.70) < 1.0e-9
            assert abs(tr._cohort_palette_probs[c][1] - 0.15) < 1.0e-9
            assert abs(tr._cohort_palette_probs[c][2] - 0.15) < 1.0e-9
    finally:
        tr.close()


def test_train_tpu_v72_new_stage_eval_ema_and_static_weights_wiring() -> None:
    """Verify --new-stage preserves explicit --init-eval-ema and static weights disable deficit."""
    src = _TRAIN_SCRIPT_PATH.read_text(encoding="utf-8")
    assert 'init_eval_ema_path = str(args.init_eval_ema or "").strip()' in src
    assert "league_opp_weights=static_league_opp_weights," in src
    assert "if (league_pool and static_league_opp_weights is None)" in src


class _ExposureMockPool(_TinyNoTermMockPool):
    """Deterministic CPU mock pool with configurable forced turns (lc=1) and optional mid-gen term."""

    def __init__(
        self,
        *,
        num_cohorts: int = 2,
        batch: int = 30,
        forced_after_step: int | None = None,
        term_at_step: int | None = None,
        seed: int = 12500,
    ) -> None:
        super().__init__(num_cohorts=num_cohorts, batch=batch, seed=seed)
        self._forced_after_step = forced_after_step
        self._term_at_step = term_at_step
        self._step_c = [0] * num_cohorts

    def step_and_encode(
        self, cohort: int, _actions: Any, _encode_priv: bool = True, _auto_reset: bool = True
    ) -> int:
        v = self._views[cohort]
        cur_step = self._step_c[cohort]
        self._step_c[cohort] = cur_step + 1
        v["actor_seat"][:] = (v["actor_seat"] + 1) & 3
        if self._forced_after_step is not None and (cur_step + 1) >= self._forced_after_step:
            v["legal_counts"][:] = 1
        else:
            v["legal_counts"][:] = 4
        if self._term_at_step is not None and cur_step == self._term_at_step:
            v["term_done"][:] = 1
            v["step_stats_u32"][9] = self.batch
        else:
            v["term_done"][:] = 0
            v["step_stats_u32"][9] = 0
        return int(self.batch * 4)


def _assign_exact_table_counts(tr: Hydra3TpuTrainer, counts4: tuple[int, int, int, int]) -> None:
    """Deterministically set per-table `(4v0, 3v1, 2v2, 1v3)` seat masks across cohorts."""
    c_num = tr.rl_cfg.num_cohorts
    bc = tr.rl_cfg.batch_per_cohort
    assert sum(counts4) == c_num * bc
    rows_sos: list[np.ndarray] = []
    for n_opp, cnt in enumerate(counts4):
        for _ in range(cnt):
            row = np.full((4,), -1, dtype=np.int32)
            if n_opp > 0:
                row[4 - n_opp :] = 0
            rows_sos.append(row)
    all_sos = np.stack(rows_sos, axis=0).reshape(c_num, bc, 4)
    tr._seat_opp_slot = [all_sos[c].copy() for c in range(c_num)]
    tr._seat_hero_mask = [(all_sos[c] == -1).copy() for c in range(c_num)]


def test_live_exposure_telemetry_exact_mixes_and_zero_double_dilution() -> None:
    """Verify exact Report #8 §1.4 exposure shares, zero double-dilution, and live trainer metrics."""
    mix_cases: list[
        tuple[str, tuple[float, float, float, float], tuple[int, int, int, int], float]
    ] = [
        ("prop_50_0_15_35", (0.50, 0.0, 0.15, 0.35), (30, 0, 9, 21), 7.0 / 53.0),
        ("solo55_45_0_0_55", (0.45, 0.0, 0.0, 0.55), (27, 0, 0, 33), 11.0 / 47.0),
        ("order4_50_167_083_25", (0.50, 1.0 / 6.0, 1.0 / 12.0, 0.25), (30, 10, 5, 15), 3.0 / 35.0),
    ]

    # 1. Pure host helper: verify exact shares for BOTH all-4-seat buffers and learner-only rows
    # with forced/padded active_mask=False entries (proving ZERO double-dilution!).
    for name, probs4, counts4, exp_solo in mix_cases:
        # (a) All-4-seat rollout buffer with 25% forced (lc < 2) active_mask=False turns.
        tt_all_parts: list[np.ndarray] = []
        mask_all_parts: list[np.ndarray] = []
        for tid, (nt, nl) in enumerate(zip(counts4, (4, 3, 2, 1), strict=True)):
            if nt == 0:
                continue
            tt_all_parts.append(np.full(nt * 4 * 20, tid, dtype=np.uint8))
            act = np.tile(np.repeat(np.arange(4), 20), nt) < nl
            act &= (np.tile(np.arange(20), 4 * nt) % 4) != 0
            mask_all_parts.append(act)
        tt_all = np.concatenate(tt_all_parts)
        mask_all = np.concatenate(mask_all_parts)
        for tp_arg in (probs4, None):
            m_all = compute_generation_exposure_metrics(
                tt_all, mask_all, table_probs=tp_arg, all_seat_rows=True
            )
            assert m_all["exp_solo_row_share"] == pytest.approx(exp_solo, abs=1e-14), name
            assert m_all["exp_solo_pg_share"] == pytest.approx(exp_solo, abs=1e-14), name
            assert m_all["exp_solo_reg_share"] == pytest.approx(exp_solo, abs=1e-14), name
            assert m_all["exp_solo_theoretical_share"] == pytest.approx(exp_solo, abs=1e-14), name
            assert abs(m_all["exp_solo_pg_delta"]) < 1e-14, name
            assert m_all["exp_max_pg_reg_share_gap"] == 0.0, name
            assert m_all["exp_active_rows_total"] == float(np.sum(mask_all)), name
            assert (
                m_all["exp_4v0_pg_share"]
                + m_all["exp_3v1_pg_share"]
                + m_all["exp_2v2_pg_share"]
                + m_all["exp_1v3_pg_share"]
            ) == pytest.approx(1.0, abs=1e-14), name

        # (b) Learner-only rows with 20% forced/padded active_mask=False (ZERO double-dilution!).
        tt_learn = np.concatenate(
            [
                np.full(nt * nl * 25, tid, dtype=np.int64)
                for tid, (nt, nl) in enumerate(zip(counts4, (4, 3, 2, 1), strict=True))
                if nt > 0
            ]
        )
        mask_learn = np.ones(tt_learn.size, dtype=np.bool_)
        mask_learn[::5] = False
        m_learn = compute_generation_exposure_metrics(
            tt_learn, mask_learn, table_probs=None, all_seat_rows=False
        )
        assert m_learn["exp_solo_pg_share"] == pytest.approx(exp_solo, abs=1e-14), name
        assert m_learn["exp_solo_theoretical_share"] == pytest.approx(exp_solo, abs=1e-14), name
        assert abs(m_learn["exp_solo_pg_delta"]) < 1e-14, name

    # Decimal Order-4 (50, 16.67, 8.33, 25) matches 0.08571 cleanly.
    m_empty = compute_generation_exposure_metrics(
        np.zeros((2, 4, 8), dtype=np.uint8),
        np.zeros((2, 4, 8), dtype=np.bool_),
        table_probs=(0.50, 0.1667, 0.0833, 0.25),
        all_seat_rows=True,
    )
    assert m_empty["exp_active_rows_total"] == 0.0
    assert m_empty["exp_solo_pg_share"] == 0.0
    assert m_empty["exp_solo_theoretical_share"] == pytest.approx(0.0857133061, abs=1e-6)

    # 2. End-to-end Hydra3TpuTrainer.run_generation across all 3 mixes with 50% forced lc=1 ticks.
    a_cfg, q_cfg = _tiny_cfgs(wire_version=6)
    opp = init_model_params(a_cfg, seed=12512)
    for idx, (name, probs4, counts4, exp_solo) in enumerate(mix_cases):
        ap = init_model_params(a_cfg, seed=12510)
        qp = init_model_params(q_cfg, seed=12511)
        st_cur = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=12513 + idx, use_muon=False, opt_mode="adamw"
        )
        rl_cfg = V72RlConfig(
            gens=4,
            batch_per_cohort=30,
            num_cohorts=2,
            horizon=8,
            ppo_epochs=1,
            num_minibatches=1,
            critic_warmup_gens=0,
            use_muon=False,
            opt_mode="adamw",
            b1_weight=0.0,
            b2_weight=0.0,
            tv_critic_slots=0,
            fork_max_count=0,
            critic_replay_gens=0,
            league_table_mix=probs4,
            kl_ema_beta=0.0,
        )
        tr = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_cfg, pack_steps=4, seed=12520 + idx, auto_warmup_compile=False
        )
        pool = _ExposureMockPool(num_cohorts=2, batch=30, forced_after_step=4, seed=12530 + idx)
        try:
            _assign_exact_table_counts(tr, counts4)
            _, m = tr.run_generation(st_cur, pool, gen=1, league_pool=[opp])
            exp_active = float(4 * counts4[0] + 3 * counts4[1] + 2 * counts4[2] + 1 * counts4[3])
            assert m["nonfinite"] == 0.0
            assert m["exp_active_rows_total"] == exp_active, name
            assert m["exp_solo_row_share"] == pytest.approx(exp_solo, abs=1e-14), name
            assert m["exp_solo_pg_share"] == pytest.approx(exp_solo, abs=1e-14), name
            assert m["exp_solo_reg_share"] == pytest.approx(exp_solo, abs=1e-14), name
            assert m["exp_solo_theoretical_share"] == pytest.approx(exp_solo, abs=1e-14), name
            assert abs(m["exp_solo_pg_delta"]) < 1e-14, name
            assert m["exp_max_pg_reg_share_gap"] == 0.0, name
            assert m["exp_4v0_pg_share"] == pytest.approx(4 * counts4[0] / exp_active, abs=1e-14)
            assert m["exp_3v1_pg_share"] == pytest.approx(3 * counts4[1] / exp_active, abs=1e-14)
            assert m["exp_2v2_pg_share"] == pytest.approx(2 * counts4[2] / exp_active, abs=1e-14)
            assert m["exp_1v3_pg_share"] == pytest.approx(1 * counts4[3] / exp_active, abs=1e-14)
        finally:
            tr.close()

    # 3. Live mid-rollout hanchan termination: 4v0 on ticks 0..3 -> resamples to 1v3 on ticks 4..7.
    rl_mid = V72RlConfig(
        gens=4,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=8,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        use_muon=False,
        opt_mode="adamw",
        b1_weight=0.0,
        b2_weight=0.0,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.0, 0.0, 0.0, 1.0),
        kl_ema_beta=0.0,
    )
    tr_mid = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_mid, pack_steps=4, seed=12540, auto_warmup_compile=False
    )
    pool_mid = _ExposureMockPool(num_cohorts=2, batch=8, term_at_step=3, seed=12541)
    st_mid = make_initial_train_state(
        init_model_params(a_cfg, seed=12542),
        init_model_params(q_cfg, seed=12543),
        a_cfg,
        q_cfg,
        seed=12544,
        use_muon=False,
        opt_mode="adamw",
    )
    try:
        # Start all 16 lanes as 4v0; after tick 3 term_done resamples every lane into 1v3.
        _assign_exact_table_counts(tr_mid, (16, 0, 0, 0))
        _, m_mid = tr_mid.run_generation(st_mid, pool_mid, gen=1, league_pool=[opp])
        assert m_mid["nonfinite"] == 0.0
        # Ticks 0..3: 16 * 4 = 64 active 4v0 rows; ticks 4..7: 16 * 1 = 16 active 1v3 rows.
        assert m_mid["exp_active_rows_total"] == 80.0
        assert m_mid["exp_4v0_pg_share"] == pytest.approx(0.8, abs=1e-14)
        assert m_mid["exp_1v3_pg_share"] == pytest.approx(0.2, abs=1e-14)
        assert m_mid["exp_solo_pg_share"] == pytest.approx(0.2, abs=1e-14)
        assert m_mid["exp_solo_theoretical_share"] == pytest.approx(1.0, abs=1e-14)
        assert m_mid["exp_solo_pg_delta"] == pytest.approx(-0.8, abs=1e-14)
    finally:
        tr_mid.close()


def test_pure_4v0_selfplay_no_exposure_warning_and_backward_compat(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Pure 4v0 self-play emits zero solo-dilution warnings and keeps metrics backward-compatible."""
    a_cfg, q_cfg = _tiny_cfgs(wire_version=6)
    for idx, mix_val in enumerate((None, (1.0, 0.0, 0.0, 0.0))):
        st_sp = make_initial_train_state(
            init_model_params(a_cfg, seed=12550),
            init_model_params(q_cfg, seed=12551),
            a_cfg,
            q_cfg,
            seed=12552 + idx,
            use_muon=False,
            opt_mode="adamw",
        )
        rl_sp = V72RlConfig(
            gens=2,
            batch_per_cohort=8,
            num_cohorts=2,
            horizon=4,
            ppo_epochs=1,
            num_minibatches=1,
            critic_warmup_gens=0,
            use_muon=False,
            opt_mode="adamw",
            b1_weight=0.0,
            b2_weight=0.0,
            tv_critic_slots=0,
            fork_max_count=0,
            critic_replay_gens=0,
            frozen_league_frac=0.0,
            league_table_mix=mix_val,
            kl_ema_beta=0.0,
        )
        pool = _TinyNoTermMockPool(num_cohorts=2, batch=8, seed=12555 + idx)
        with caplog.at_level(logging.WARNING, logger="hydra3_tpu.trainer"):
            caplog.clear()
            tr = Hydra3TpuTrainer(
                a_cfg, q_cfg, rl_sp, pack_steps=2, seed=12560 + idx, auto_warmup_compile=False
            )
            try:
                assert tr._league_theo_solo_share == 0.0
                assert tr._solo_exposure_warned is False
                _, m = tr.run_generation(st_sp, pool, gen=1)
                assert m["nonfinite"] == 0.0
                assert m["league_1v3_frac"] == 0.0
                assert m["league_opp_frac"] == 0.0
                assert m["league_mid_hanchan_scrambles"] == 0.0
                assert not any(k.startswith("exp_") for k in m), (
                    f"Pure 4v0 self-play leaked exposure keys: {[k for k in m if k.startswith('exp_')]}"
                )
            finally:
                tr.close()
        exp_warns = [r for r in caplog.records if "[EXPOSURE]" in r.getMessage()]
        assert len(exp_warns) == 0, f"Unexpected solo dilution warning in pure 4v0: {exp_warns}"


def test_solo_exposure_dilution_warning_threshold_and_once_guard(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Diluted league (<15% solo share) logs once; >=15% or p_solo==0 logs none; opp_mass guarded."""
    a_cfg, q_cfg = _tiny_cfgs(wire_version=6)
    ap = init_model_params(a_cfg, seed=12570)
    qp = init_model_params(q_cfg, seed=12571)
    opp = init_model_params(a_cfg, seed=12572)
    st0 = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=12573, use_muon=False, opt_mode="adamw"
    )
    pool = _TinyNoTermMockPool(num_cohorts=2, batch=8, seed=12574)

    # 1. Diluted Order-4 (p_solo=0.25 -> 8.57% < 15%): warns ONCE at gen 0, never spams gen 1..2.
    with caplog.at_level(logging.WARNING, logger="hydra3_tpu.trainer"):
        caplog.clear()
        tr_dil = _make_league_trainer(
            batch_per_cohort=8,
            league_table_mix=(0.50, 1.0 / 6.0, 1.0 / 12.0, 0.25),
            seed=12575,
        )
        try:
            assert tr_dil._league_theo_solo_share == pytest.approx(3.0 / 35.0, abs=1e-14)
            assert tr_dil._solo_exposure_warned is True
            warns_init = [r for r in caplog.records if "[EXPOSURE]" in r.getMessage()]
            assert len(warns_init) == 1
            assert "8.57%" in warns_init[0].getMessage()
            assert "15.0%" in warns_init[0].getMessage()
            st1, m1 = tr_dil.run_generation(st0, pool, gen=1, league_pool=[opp])
            _, m2 = tr_dil.run_generation(st1, pool, gen=2, league_pool=[opp])
            assert m1["nonfinite"] == 0.0 and m2["nonfinite"] == 0.0
            warns_after = [r for r in caplog.records if "[EXPOSURE]" in r.getMessage()]
            assert len(warns_after) == 1, (
                f"Expected single one-time warning, got {len(warns_after)}"
            )
        finally:
            tr_dil.close()

    # 2. Sufficient solo share (p_solo=0.55 -> 23.40% >= 15%): ZERO warnings across init + gens.
    st_ok = make_initial_train_state(
        init_model_params(a_cfg, seed=12570),
        init_model_params(q_cfg, seed=12571),
        a_cfg,
        q_cfg,
        seed=12578,
        use_muon=False,
        opt_mode="adamw",
    )
    with caplog.at_level(logging.WARNING, logger="hydra3_tpu.trainer"):
        caplog.clear()
        tr_ok = _make_league_trainer(
            batch_per_cohort=8,
            league_table_mix=(0.45, 0.0, 0.0, 0.55),
            seed=12576,
        )
        try:
            assert tr_ok._league_theo_solo_share == pytest.approx(11.0 / 47.0, abs=1e-14)
            assert tr_ok._solo_exposure_warned is False
            st1, m1 = tr_ok.run_generation(st_ok, pool, gen=1, league_pool=[opp])
            assert m1["nonfinite"] == 0.0
            assert m1["exp_solo_theoretical_share"] == pytest.approx(11.0 / 47.0, abs=1e-14)
            warns_ok = [r for r in caplog.records if "[EXPOSURE]" in r.getMessage()]
            assert len(warns_ok) == 0, f"Unexpected warning for 23.4% solo share: {warns_ok}"

            # Dynamic opp_mass=0.30 drops effective solo share to 0.165 / 3.505 = 4.71% < 15% -> warns once!
            w_low = np.array([0.30], dtype=np.float64)
            st2, m2 = tr_ok.run_generation(
                st1, pool, gen=2, league_pool=[opp], league_opp_weights=w_low
            )
            _, m3 = tr_ok.run_generation(
                st2, pool, gen=3, league_pool=[opp], league_opp_weights=w_low
            )
            assert m2["nonfinite"] == 0.0 and m3["nonfinite"] == 0.0
            assert m2["exp_solo_theoretical_share"] == pytest.approx(0.165 / 3.505, abs=1e-14)
            warns_dyn = [r for r in caplog.records if "[EXPOSURE]" in r.getMessage()]
            assert len(warns_dyn) == 1
            assert "4.71%" in warns_dyn[0].getMessage()
        finally:
            tr_ok.close()

    # 3. Mixed league with p_solo=0.0 triggers NO spurious solo-dilution warning.
    with caplog.at_level(logging.WARNING, logger="hydra3_tpu.trainer"):
        caplog.clear()
        tr_nosolo = _make_league_trainer(
            batch_per_cohort=8,
            league_table_mix=(0.50, 0.25, 0.25, 0.0),
            seed=12577,
        )
        try:
            assert tr_nosolo._league_theo_solo_share == 0.0
            assert tr_nosolo._solo_exposure_warned is False
            warns_ns = [r for r in caplog.records if "[EXPOSURE]" in r.getMessage()]
            assert len(warns_ns) == 0
        finally:
            tr_nosolo.close()
