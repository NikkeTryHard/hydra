"""Fast CPU verification suite for Wave-126H Upgrade #2 (`PS-WF-DFA` SMC)."""

from __future__ import annotations

import ast
import math
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hydra3_v8.ps_wf_dfa_smc import (  # noqa: E402
    bisect_tempering_beta_np,
    combine_two_stage_balance_mis_np,
    compute_allocation_log_target_np,
    locally_balanced_conserved_swap_chain_np,
    locally_balanced_swap_transition_probs_np,
    run_wf_swap_rejuv_batch_fast_np,
    score_waste_free_smc_pool_np,
    waste_free_resample_ancestors_np,
)


def _enumerate_conserved_allocs(caps: tuple[int, ...], supply: tuple[int, ...]) -> list[np.ndarray]:
    n_z, n_f = len(caps), len(supply)
    out: list[np.ndarray] = []
    grid, rr, rc = np.zeros((n_z, n_f), dtype=np.int64), list(caps), list(supply)

    def _dfs(z: int, f: int) -> None:
        if z == n_z - 1:
            if all(0 <= c <= rr[z] for c in rc) and sum(rc) == rr[z]:
                grid[z, :] = rc
                out.append(grid.copy())
            return
        rng_v = (
            [rr[z]]
            if f == n_f - 1
            else range(max(0, rr[z] - sum(rc[f + 1 :])), min(rr[z], rc[f]) + 1)
        )
        for v in rng_v:
            if 0 <= v <= rc[f]:
                grid[z, f], rr[z], rc[f] = v, rr[z] - v, rc[f] - v
                _dfs(z + 1, 0) if f == n_f - 1 else _dfs(z, f + 1)
                rr[z], rc[f] = rr[z] + v, rc[f] + v

    _dfs(0, 0)
    return out


def _sample_deal(caps: np.ndarray, supply: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    perm = rng.permutation(np.repeat(np.arange(supply.size, dtype=np.int64), supply))
    out, off = np.zeros((4, supply.size), dtype=np.int64), 0
    for z, c in enumerate(caps.tolist()):
        if c > 0:
            out[z] = np.bincount(perm[off : off + c], minlength=supply.size)
            off += c
    return out


def _log_norm(x: np.ndarray, mu: float, sd: float) -> np.ndarray:
    z = (x - mu) / sd
    return np.asarray(-0.5 * math.log(2.0 * math.pi) - math.log(sd) - 0.5 * z * z, dtype=np.float64)


def _log_bimodal(
    x: np.ndarray, w0: float, m0: float, s0: float, m1: float, s1: float
) -> np.ndarray:
    a, b = math.log(w0) + _log_norm(x, m0, s0), math.log(1.0 - w0) + _log_norm(x, m1, s1)
    hi = np.maximum(a, b)
    return np.asarray(hi + np.log1p(np.exp(np.minimum(a, b) - hi)), dtype=np.float64)


def _check_exact_db(
    states: list[np.ndarray],
    lp: np.ndarray,
    efn: Callable[[np.ndarray], float] | None,
    beta: float,
) -> np.ndarray:
    """Build exact transition matrix on `states` and assert stochasticity, DB, and stationarity."""
    k2i = {s.tobytes(): i for i, s in enumerate(states)}
    lps = np.array(
        [compute_allocation_log_target_np(s, lp, energy_fn=efn, beta=beta)[0] for s in states]
    )
    m = float(np.max(lps))
    keep = lps >= m - 700.0
    pi = np.where(keep, np.exp(np.where(keep, lps - m, 0.0)), 0.0)
    pi /= float(np.sum(pi))
    trans = np.zeros((len(states), len(states)), dtype=np.float64)
    for i, st in enumerate(states):
        td = locally_balanced_swap_transition_probs_np(st, lp, energy_fn=efn, beta=beta)
        assert math.isclose(float(np.sum(td.probs)), 1.0, abs_tol=1.0e-14)
        assert float(np.min(td.probs)) >= 0.0 and float(np.max(td.probs)) <= 1.0
        for ns, pr in zip(td.next_states, td.probs.tolist()):
            trans[i, k2i[ns.astype(np.int64).tobytes()]] += pr
    assert float(np.max(np.abs(np.sum(trans, axis=1) - 1.0))) < 1.0e-14
    assert float(np.max(np.abs(pi[:, None] * trans - pi[None, :] * trans.T))) < 1.0e-13
    assert float(np.max(np.abs(pi @ trans - pi))) < 1.0e-13
    return trans


def test_locally_balanced_conserved_swap_exact_detailed_balance_and_conservation() -> None:
    """Verify exact pi-reversibility (<1e-13), stationarity, and 2,000 Mahjong-sized chains."""
    states = _enumerate_conserved_allocs((2, 1, 1, 2), (2, 2, 1, 1))
    n_s = len(states)
    assert n_s > 20
    k2i = {s.tobytes(): i for i, s in enumerate(states)}
    lp = np.array(
        [
            [0.85, -0.4, 0.55, -0.15],
            [-0.3, 0.9, -0.6, 0.25],
            [0.45, 0.15, 0.7, -0.8],
            [-0.2, -0.1, 0.3, 0.6],
        ],
        dtype=np.float64,
    )

    def _nl(h: np.ndarray) -> float:
        return 0.35 * float(np.sum(h * (h - 1))) + 0.25 * float(
            h[0, 0] * h[1, 1] - h[0, 2] * h[2, 0]
        )

    cases: list[tuple[Callable[[np.ndarray], float] | None, float]] = [(None, 1.0), (_nl, 0.85)]
    for efn, beta in cases:
        trans = _check_exact_db(states, lp, efn, beta)
        i0, nd = n_s // 2, 4000
        rng_e = np.random.default_rng(12801 if efn is None else 12802)
        emp = np.zeros(n_s, dtype=np.int64)
        for _ in range(nd):
            r1 = locally_balanced_conserved_swap_chain_np(
                states[i0], lp, 1, energy_fn=efn, beta=beta, rng=rng_e
            )
            emp[k2i[r1.states[0].astype(np.int64).tobytes()]] += 1
        tp = trans[i0]
        se = np.sqrt(np.maximum(tp * (1.0 - tp), 1.0e-6) / float(nd))
        assert float(np.max(np.abs(emp / float(nd) - tp) / se)) < 4.0

    r_inc = locally_balanced_conserved_swap_chain_np(states[0], lp, 4, include_initial=True, rng=7)
    assert (
        r_inc.states.shape == (4, 4, 4)
        and r_inc.n_steps == 3
        and np.array_equal(r_inc.states[0], states[0])
    )

    # 2,000 random Mahjong-sized chains (4 x 34, 13-tile opponent hands + 84-tile wall).
    rng_mj = np.random.default_rng(12803)
    mj_caps = np.array([13, 13, 13, 84], dtype=np.int64)
    hero = rng_mj.multinomial(13, np.full(34, 1.0 / 34.0))
    mj_sup = np.maximum(0, 4 - np.minimum(4, hero))
    deficit = int(np.sum(mj_caps)) - int(np.sum(mj_sup))
    for f in range(34):
        if deficit <= 0:
            break
        add = min(deficit, 4 - int(mj_sup[f]))
        mj_sup[f], deficit = mj_sup[f] + add, deficit - add
    inits = [_sample_deal(mj_caps, mj_sup, rng_mj) for _ in range(25)]
    acc_sum, moved = 0.0, 0
    for tr in range(2000):
        h0 = inits[tr % 25].astype(np.uint8)
        lp_m = rng_mj.normal(0.0, 0.35, size=(4, 34))
        ch = locally_balanced_conserved_swap_chain_np(h0, lp_m, chain_length=4, rng=rng_mj)
        assert ch.states.shape == (4, 4, 34) and ch.states.dtype == np.uint8 and ch.n_steps == 4
        s64 = ch.states.astype(np.int64)
        assert bool(np.all(s64 >= 0)) and bool(np.all(np.sum(s64, axis=2) == mj_caps[None, :]))
        assert bool(np.all(np.sum(s64, axis=1) == mj_sup[None, :]))
        if tr < 20:
            for t in range(4):
                lt, lm, en = compute_allocation_log_target_np(ch.states[t], lp_m)
                assert math.isclose(float(ch.log_targets[t]), lt, rel_tol=1.0e-12, abs_tol=1.0e-12)
                assert math.isclose(
                    float(ch.log_multiplicities[t]), lm, rel_tol=1.0e-12, abs_tol=1.0e-12
                )
                assert math.isclose(float(ch.log_energies[t]), en, rel_tol=1.0e-12, abs_tol=1.0e-12)
        acc_sum, moved = (
            acc_sum + ch.accept_rate,
            moved + int(not np.array_equal(ch.states[-1], h0)),
        )
    assert acc_sum / 2000.0 > 0.25 and moved > 1800


def test_waste_free_smc_and_balance_mis_raise_ess_dramatically_without_bias() -> None:
    """Verify exact MIS unbiasedness (2,000 trials), >3x ESS gain, and >3x MSE reduction."""
    rng = np.random.default_rng(12810)
    n1, n2, n_tr = 192, 48 * 4, 2000
    w0, m0, s0, m1, s1, q1_sd, q2_w0, q2_s = 0.65, -2.40, 0.24, 2.40, 0.24, 2.70, 0.60, 0.45
    true_h = 0.6 * (w0 * m0 + (1.0 - w0) * m1) + 0.35 * (
        w0 * (m0 * m0 + s0 * s0) + (1.0 - w0) * (m1 * m1 + s1 * s1)
    )

    zh, muu, mu1, muc, ess1, essc = (np.empty(n_tr, dtype=np.float64) for _ in range(6))
    for t in range(n_tr):
        x1 = rng.normal(0.0, q1_sd, size=n1)
        x2 = np.where(
            rng.random(n2) < q2_w0, rng.normal(-2.3, q2_s, size=n2), rng.normal(2.3, q2_s, size=n2)
        )
        res = combine_two_stage_balance_mis_np(
            _log_bimodal(x1, w0, m0, s0, m1, s1),
            _log_norm(x1, 0.0, q1_sd),
            _log_bimodal(x1, q2_w0, -2.3, q2_s, 2.3, q2_s),
            _log_bimodal(x2, w0, m0, s0, m1, s1),
            _log_bimodal(x2, q2_w0, -2.3, q2_s, 2.3, q2_s),
            _log_norm(x2, 0.0, q1_sd),
        )
        h1, ha = (
            0.6 * x1 + 0.35 * x1 * x1,
            np.concatenate((0.6 * x1 + 0.35 * x1 * x1, 0.6 * x2 + 0.35 * x2 * x2)),
        )
        zh[t], muu[t] = math.exp(res.log_z_hat_combined), float(np.mean(np.exp(res.log_w) * ha))
        mu1[t], muc[t], ess1[t], essc[t] = (
            float(np.dot(res.w_stage1, h1)),
            float(np.dot(res.w_comb, ha)),
            res.ess_stage1,
            res.ess_combined,
        )

    assert abs(float(np.mean(zh)) - 1.0) < 3.0 * float(np.std(zh, ddof=1)) / math.sqrt(float(n_tr))
    assert abs(float(np.mean(muu)) - true_h) < 3.0 * float(np.std(muu, ddof=1)) / math.sqrt(
        float(n_tr)
    )
    assert 22.0 <= float(np.mean(ess1)) <= 36.0
    assert float(np.mean(essc)) > 100.0 and float(np.mean(essc)) / float(np.mean(ess1)) > 3.0
    assert float(np.mean((mu1 - true_h) ** 2)) / float(np.mean((muc - true_h) ** 2)) > 3.0

    # End-to-end discrete 2-stage PS-WF-DFA (M=48 x P=4) on conserved tile allocations (4 x 6).
    d_caps, d_sup = (
        np.array([3, 3, 3, 5], dtype=np.int64),
        np.array([3, 3, 2, 2, 2, 2], dtype=np.int64),
    )
    lp_d = 0.58 * np.array(
        [
            [1.45, 0.90, -0.70, -0.60, 0.25, -0.50],
            [-0.55, 1.35, 0.85, -0.75, -0.40, 0.30],
            [-0.60, -0.50, 1.40, 0.95, -0.35, 0.20],
            [-0.30, -0.45, -0.20, -0.10, 0.15, 0.10],
        ],
        dtype=np.float64,
    )

    def _syn(h: np.ndarray) -> float:
        return 0.10 * float(h[0, 0] * h[1, 1] + h[2, 2] * h[2, 3])

    def _feat(h: np.ndarray) -> float:
        return float(h[0, 0] + 0.8 * h[1, 1] + 0.6 * h[2, 2] - 0.5 * h[0, 2])

    rng_r, ref_n = np.random.default_rng(12811), 40000
    rs, rf = np.empty(ref_n), np.empty(ref_n)
    for i in range(ref_n):
        hw = _sample_deal(d_caps, d_sup, rng_r)
        rs[i], rf[i] = float(np.sum(hw * lp_d)) + _syn(hw), _feat(hw)
    rw = np.exp(rs - float(np.max(rs)))
    true_d = float(np.dot(rw / float(np.sum(rw)), rf))

    rng_p, n_p = np.random.default_rng(12812), 24
    de1, de_wf, de_mis, er1, er_wf, er_mis = (np.empty(n_p) for _ in range(6))
    for tr in range(n_p):
        w1 = [_sample_deal(d_caps, d_sup, rng_p) for _ in range(192)]
        es1 = np.array([float(np.sum(h * lp_d)) for h in w1])
        et1 = np.array([es1[i] + _syn(w1[i]) for i in range(192)])
        f1 = np.array([_feat(h) for h in w1])
        tb = bisect_tempering_beta_np(es1, target_ess_frac=0.35)
        ra = waste_free_resample_ancestors_np(tb.weights, n_ancestors=48, rng=rng_p)
        b1 = tb.beta
        be1 = b1 * es1
        bm = float(np.max(be1))
        lz_s = bm + math.log(float(np.mean(np.exp(be1 - bm))))
        s2_s, s2_t, f2 = (np.empty((48, 4)) for _ in range(3))
        for mi, anc in enumerate(ra.anc_idx.tolist()):
            ch = locally_balanced_conserved_swap_chain_np(w1[anc], lp_d, 4, beta=b1, rng=rng_p)
            for pi in range(4):
                hp, es = ch.states[pi], float(ch.log_energies[pi])
                s2_s[mi, pi], s2_t[mi, pi], f2[mi, pi] = es, es + _syn(hp), _feat(hp)
        wf = score_waste_free_smc_pool_np(
            s2_t, b1 * s2_s, anc_weights=ra.anc_weights, log_z_rejuv=lz_s
        )
        ms = combine_two_stage_balance_mis_np(
            et1,
            np.zeros(192),
            b1 * es1 - lz_s,
            s2_t.ravel(),
            b1 * s2_s.ravel() - lz_s,
            np.zeros(192),
        )
        de1[tr], de_wf[tr], de_mis[tr] = ms.ess_stage1, wf.ess_pool, ms.ess_combined
        er1[tr] = float(np.dot(ms.w_stage1, f1)) - true_d
        er_wf[tr] = float(np.sum(wf.weights * f2)) - true_d
        er_mis[tr] = float(np.dot(ms.w_comb, np.concatenate((f1, f2.ravel())))) - true_d
    assert 22.0 <= float(np.mean(de1)) <= 36.0
    assert float(np.mean(de_wf)) > 3.0 * float(np.mean(de1)) and float(np.mean(de_wf)) > 100.0
    assert float(np.mean(de_mis)) > 4.0 * float(np.mean(de1)) and float(np.mean(de_mis)) > 150.0
    assert float(np.mean(er1**2)) / float(np.mean(er_mis**2)) > 1.8
    assert float(np.mean(er1**2)) / float(np.mean(er_wf**2)) > 1.8


def test_waste_free_systematic_resampling_exact_marginals() -> None:
    """Over 20,000 trials, prove E[count_k] == M * p[k] within <3*SE and exact sum == M."""
    raw = np.zeros(32, dtype=np.float64)
    raw[:4], raw[4:28] = np.array([14.0, 9.5, 5.0, 3.2]), np.linspace(2.2, 0.15, 24)
    p, m_anc = raw / float(np.sum(raw)), 8
    exp = float(m_anc) * p
    lo_c, hi_c = np.floor(exp).astype(np.int64), np.ceil(exp).astype(np.int64)
    frac, exp_ess = exp - lo_c, 1.0 / float(np.sum(p * p))

    for preserve in (False, True):
        rng = np.random.default_rng(12820 if not preserve else 12821)
        tot = np.zeros(32, dtype=np.int64)
        for tr in range(20000):
            res = waste_free_resample_ancestors_np(p, m_anc, preserve_heavy_exact=preserve, rng=rng)
            assert res.anc_idx.shape == (m_anc,) and int(np.sum(res.counts)) == m_anc
            assert bool(np.all((res.counts >= lo_c) & (res.counts <= hi_c))) and bool(
                np.all(res.counts[28:] == 0)
            )
            if tr == 0:
                assert math.isclose(res.ess_stage1, exp_ess, rel_tol=1.0e-13)
                np.testing.assert_allclose(res.anc_weights, np.full(m_anc, 1.0 / float(m_anc)))
                np.testing.assert_array_equal(
                    res.heavy_counts, lo_c if preserve else np.zeros(32, dtype=np.int64)
                )
            tot += res.counts
        stoch = frac > 1.0e-12
        se = np.sqrt(frac[stoch] * (1.0 - frac[stoch]) / 20000.0)
        assert float(np.max(np.abs(tot[stoch] / 20000.0 - exp[stoch]) / se)) < 3.0

    raw192 = np.concatenate((np.linspace(12.0, 0.2, 188), np.zeros(4)))
    r192 = waste_free_resample_ancestors_np(
        raw192 / float(np.sum(raw192)), 48, preserve_heavy_exact=True, rng=12822
    )
    assert r192.anc_idx.shape == (48,) and int(np.sum(r192.counts)) == 48
    assert bool(np.all(r192.counts >= r192.heavy_counts)) and bool(np.all(r192.counts[188:] == 0))


def test_fail_closed_validation_and_extreme_fp64_regimes() -> None:
    """Verify AST zero-JAX/Torch/SciPy imports, fail-closed checks, dead -inf, +-1e4, 0-swap."""
    tree = ast.parse((_REPO_ROOT / "hydra3_v8" / "ps_wf_dfa_smc.py").read_text(encoding="utf-8"))
    forb = ("jax", "torch", "scipy", "cupy", "numba")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not a.name.startswith(forb) for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith(forb)

    p4 = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64)
    for bad in (np.array([True, False]), np.array([0.5 + 0.0j, 0.5 + 0.0j])):
        with pytest.raises(TypeError):
            waste_free_resample_ancestors_np(bad, 1)
    for bad_p in (np.array([np.nan, 1.0]), np.array([np.inf, 0.0]), np.array([-0.1, 1.1])):
        with pytest.raises(ValueError):
            waste_free_resample_ancestors_np(bad_p, 1)
    for bad_m in (True, np.bool_(True), 1.5):
        with pytest.raises(TypeError):
            waste_free_resample_ancestors_np(p4, bad_m)  # type: ignore[arg-type]
    for bad_mv in (0, -2, 5):
        with pytest.raises(ValueError):
            waste_free_resample_ancestors_np(p4, bad_mv)

    h_ok = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 0], [0, 1, 1]], dtype=np.int32)
    lp_ok = np.zeros((4, 3), dtype=np.float64)
    for bad_t in (
        lambda: locally_balanced_conserved_swap_chain_np(h_ok.astype(bool), lp_ok),
        lambda: locally_balanced_conserved_swap_chain_np(h_ok.astype(np.float64), lp_ok),
        lambda: locally_balanced_conserved_swap_chain_np(h_ok, lp_ok.astype(np.complex128)),
        lambda: locally_balanced_conserved_swap_chain_np(h_ok, lp_ok, chain_length=True),  # type: ignore[arg-type]
    ):
        with pytest.raises(TypeError):
            bad_t()
    h_neg = h_ok.copy()
    h_neg[0, 0] = -1
    for fn_call in (
        lambda: locally_balanced_conserved_swap_chain_np(h_neg, lp_ok),
        lambda: locally_balanced_conserved_swap_chain_np(h_ok, lp_ok, chain_length=0),
        lambda: locally_balanced_conserved_swap_chain_np(h_ok, lp_ok, beta=-0.1),
        lambda: locally_balanced_conserved_swap_chain_np(h_ok, np.full((4, 3), math.nan)),
        lambda: locally_balanced_conserved_swap_chain_np(h_ok, lp_ok, energy_fn=lambda _: math.inf),
    ):
        with pytest.raises(ValueError):
            fn_call()

    # Dead -inf worlds in MIS & Waste-Free SMC: zero warnings, exact 0.0 weight, clean fail-closed.
    md = combine_two_stage_balance_mis_np(
        np.array([0.0, -math.inf, 1.2, -math.inf]),
        np.array([-0.5, -math.inf, -0.4, -0.3]),
        np.array([-0.2, -math.inf, -0.6, -math.inf]),
        np.array([-math.inf, 1.5, 0.8, -math.inf]),
        np.array([-math.inf, -0.3, -0.5, -0.4]),
        np.array([-math.inf, -math.inf, -0.7, -0.2]),
    )
    assert np.all(md.w_comb[[1, 3, 4, 7]] == 0.0) and math.isclose(
        float(np.sum(md.w_comb)), 1.0, abs_tol=1.0e-14
    )
    wfd = score_waste_free_smc_pool_np(
        np.array([[0.5, -math.inf], [-math.inf, 1.2]]), np.array([[0.1, -math.inf], [0.2, 0.3]])
    )
    assert (
        wfd.weights[0, 1] == 0.0
        and wfd.weights[1, 0] == 0.0
        and math.isclose(float(np.sum(wfd.weights)), 1.0, abs_tol=1.0e-14)
    )
    z2 = np.zeros(2)
    for bad_mis in (
        lambda: combine_two_stage_balance_mis_np(
            np.full(2, -math.inf), z2, z2, np.full(2, -math.inf), z2, z2
        ),
        lambda: combine_two_stage_balance_mis_np(
            np.array([0.0, 0.5]), np.array([0.0, -math.inf]), z2, z2, z2, z2
        ),
        lambda: combine_two_stage_balance_mis_np(np.array([math.inf, 0.0]), z2, z2, z2, z2, z2),
        lambda: score_waste_free_smc_pool_np(np.array([0.5, 0.2]), np.array([0.1, -math.inf])),
    ):
        with pytest.raises(ValueError):
            bad_mis()

    # +-1e4 log-shift invariance (1e4 * eps ~= 2.2e-12 IEEE-754 precision floor).
    rng_s = np.random.default_rng(12830)
    a1, b1, c1 = rng_s.normal(0.0, 1.0, (3, 16))
    a2, b2, c2 = rng_s.normal(0.0, 1.0, (3, 16))
    rm = combine_two_stage_balance_mis_np(a1, b1, c1, a2, b2, c2)
    rwf = score_waste_free_smc_pool_np(a2.reshape(4, 4), b2.reshape(4, 4))
    rtb = bisect_tempering_beta_np(a1, target_ess_frac=0.5)
    lp_b = rng_s.normal(0.0, 0.8, size=(4, 3))
    rtd = locally_balanced_swap_transition_probs_np(h_ok, lp_b)
    for sh in (1.0e4, -1.0e4):
        sm = combine_two_stage_balance_mis_np(a1 + sh, b1, c1, a2 + sh, b2, c2)
        np.testing.assert_allclose(sm.w_comb, rm.w_comb, rtol=1.0e-11, atol=1.0e-13)
        assert math.isclose(sm.log_z_hat_combined, rm.log_z_hat_combined + sh, rel_tol=1.0e-11)
        sq = combine_two_stage_balance_mis_np(a1, b1 + sh, c1 + sh, a2, b2 + sh, c2 + sh)
        np.testing.assert_allclose(sq.w_comb, rm.w_comb, rtol=1.0e-11, atol=1.0e-13)
        swf = score_waste_free_smc_pool_np((a2 + sh).reshape(4, 4), b2.reshape(4, 4))
        np.testing.assert_allclose(swf.weights, rwf.weights, rtol=1.0e-11, atol=1.0e-13)
        sb = bisect_tempering_beta_np(a1 + sh, 0.5).beta
        assert math.isclose(sb, rtb.beta, rel_tol=1.0e-10, abs_tol=1.0e-10)
        std = locally_balanced_swap_transition_probs_np(h_ok, lp_b + sh).probs
        np.testing.assert_allclose(std, rtd.probs, rtol=1.0e-11, atol=1.0e-13)

    # Single-feasible-state allocations (0 legal swaps -> clean no-op self-loop).
    for za in (
        np.array([[2], [1], [0], [3]], dtype=np.int32),
        np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0], [2, 1, 3]], dtype=np.int32),
        np.array([[2, 0, 0], [1, 0, 0], [0, 0, 0], [3, 0, 0]], dtype=np.int32),
    ):
        lpz = np.full(za.shape, 0.5, dtype=np.float64)
        tdz = locally_balanced_swap_transition_probs_np(za, lpz)
        chz = locally_balanced_conserved_swap_chain_np(za, lpz, 4, rng=99)
        assert tdz.self_loop_prob == 1.0 and tdz.probs.shape == (1,) and chz.accept_rate == 0.0
        assert chz.n_legal_moves_init == 0 and not bool(np.any(chz.accepted))
        assert all(np.array_equal(chz.states[t], za) for t in range(4))


def test_hostile_audit_regressions_neginf_extreme_fp64_and_guards() -> None:
    """Regression suite for all P0/P1/P2 audit findings: -inf support, +-1e17/1e308, guards."""
    states = _enumerate_conserved_allocs((2, 1, 1, 2), (2, 2, 1, 1))
    lp_std = np.array(
        [
            [0.6, -0.3, 0.4, -0.1],
            [-0.2, 0.7, -0.5, 0.2],
            [0.3, 0.1, 0.5, -0.6],
            [-0.1, -0.2, 0.2, 0.4],
        ]
    )

    # P0-1: Hard -inf forbidden states (exact DB at beta=1.0 & beta=0.0, all-forbidden self-loop).
    def _forbid(h: np.ndarray) -> float:
        return -math.inf if int(h[0, 0]) > 0 else 0.25 * float(h[1, 1])

    forb_st = next(s for s in states if int(s[0, 0]) > 0)
    alive_st = [s for s in states if int(s[0, 0]) == 0]
    for bv in (1.0, 0.0):
        lt_f, _, en_f = compute_allocation_log_target_np(
            forb_st, lp_std, energy_fn=_forbid, beta=bv
        )
        assert lt_f == -math.inf and en_f == -math.inf
        with pytest.raises(ValueError):
            locally_balanced_swap_transition_probs_np(forb_st, lp_std, energy_fn=_forbid, beta=bv)
        with pytest.raises(ValueError):
            locally_balanced_conserved_swap_chain_np(
                forb_st, lp_std, 2, energy_fn=_forbid, beta=bv, rng=5
            )
        _check_exact_db(alive_st, lp_std, _forbid, bv)

    h_iso = alive_st[0]
    iso_k = h_iso.tobytes()

    def _only_iso(h: np.ndarray) -> float:
        return 0.0 if h.tobytes() == iso_k else -math.inf

    td_iso = locally_balanced_swap_transition_probs_np(h_iso, lp_std, energy_fn=_only_iso)
    ch_iso = locally_balanced_conserved_swap_chain_np(h_iso, lp_std, 4, energy_fn=_only_iso, rng=11)
    assert td_iso.self_loop_prob == 1.0 and ch_iso.n_legal_moves_init == 0
    assert all(np.array_equal(ch_iso.states[t], h_iso) for t in range(4))

    # P0-2 & P1-1: Large log_pot=+-1e17 exact DB, +-1e300 execution, and 0-weight tail exclusion.
    lp_17 = np.diag([1.0e17, -1.0e17, 1.0e17, -1.0e17])
    _check_exact_db(states, lp_17, None, 1.0)
    lp_300 = np.diag([1.0e300, -1.0e300, 1.0e300, -1.0e300])
    td300 = locally_balanced_swap_transition_probs_np(states[0], lp_300)
    assert math.isclose(float(np.sum(td300.probs)), 1.0, abs_tol=1.0e-14)
    ch300 = locally_balanced_conserved_swap_chain_np(states[0], lp_300, 4, rng=19)
    assert ch300.states.shape == (4, 4, 4)
    lp_tail = np.diag([1.0e4, -1.0e4, 1.0e4, -1.0e4])
    td_t = locally_balanced_swap_transition_probs_np(states[0], lp_tail)
    pos_k = {
        ns.astype(np.int64).tobytes() for ns, p in zip(td_t.next_states, td_t.probs) if p > 0.0
    }
    assert len(pos_k) < td_t.next_states.shape[0]
    rng_t = np.random.default_rng(29)
    for _ in range(100):
        st1 = locally_balanced_conserved_swap_chain_np(states[0], lp_tail, 1, rng=rng_t).states[0]
        assert st1.astype(np.int64).tobytes() in pos_k

    # P0-3: bisect_tempering_beta_np at +-1e308 and 1e20 span without overflow or beta->0 collapse.
    tb_e = bisect_tempering_beta_np(np.array([-1.0e308, 0.0, 1.0e308]), 0.5)
    assert math.isclose(tb_e.ess, 1.5, rel_tol=1.0e-9) and math.isclose(
        float(np.sum(tb_e.weights)), 1.0
    )
    tb_20 = bisect_tempering_beta_np(np.array([0.0, -1.0e20, -2.0e20]), 0.5)
    assert tb_20.beta > 0.0 and math.isclose(tb_20.ess, 1.5, rel_tol=1.0e-9)
    tb_eq = bisect_tempering_beta_np(np.array([-1.0e308, -1.0e308]), 0.5)
    assert tb_eq.beta == 1.0 and tb_eq.ess == 2.0

    # P0-4 / P1-2 / P1-3 / P2-1: extreme 5e307 MIS/WF, beta=0 at +-1e308, overflow guards, uint64.
    p5, n5, z2 = np.array([5.0e307, -5.0e307]), np.array([-5.0e307, 5.0e307]), np.zeros(2)
    m5 = combine_two_stage_balance_mis_np(p5, n5, n5, p5, n5, n5)
    w5 = score_waste_free_smc_pool_np(p5[None, :], n5[None, :])
    assert math.isclose(float(np.sum(m5.w_comb)), 1.0, abs_tol=1.0e-14)
    assert math.isclose(float(np.sum(w5.weights)), 1.0, abs_tol=1.0e-14)
    lp_308 = np.full((4, 4), 1.0e308, dtype=np.float64)
    lp_308[:, 1] = -1.0e308
    ch_b0 = locally_balanced_conserved_swap_chain_np(states[0], lp_308, 4, beta=0.0, rng=23)
    assert ch_b0.states.shape == (4, 4, 4) and np.all(np.isfinite(ch_b0.log_targets))
    h_u64 = states[0].astype(np.uint64)
    h_u64[0, 0] = np.uint64(1 << 63)
    p1e, n1e = np.array([1.0e308, 0.0]), np.array([-1.0e308, 0.0])
    q_bad = np.array([0.0, -math.inf])
    for bad_call in (
        lambda: combine_two_stage_balance_mis_np(p1e, n1e, n1e, z2, z2, z2),
        lambda: score_waste_free_smc_pool_np(p1e, n1e),
        lambda: combine_two_stage_balance_mis_np(z2, z2, z2, np.array([0.0, 0.5]), q_bad, z2),
        lambda: locally_balanced_conserved_swap_chain_np(states[0], lp_308, 2, beta=1.0, rng=1),
        lambda: locally_balanced_conserved_swap_chain_np(
            states[0], np.full((4, 4), 1e100), 2, beta=1e250, rng=1
        ),
        lambda: locally_balanced_conserved_swap_chain_np(h_u64, lp_std, 2, rng=1),
    ):
        with pytest.raises(ValueError):
            bad_call()


def test_wf_swap_batch_lazy_import_lock_and_mocked_cpp_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PEP 489 concurrent-import lock, non-poisoning, and mocked C++ dispatch contract."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    import hydra3_v8.ps_wf_dfa_smc as smc

    baseline_fn = smc._get_cpp_wf_swap_batch()
    calls: list[dict[str, object]] = []

    def _spy_wf(
        init_u8: np.ndarray,
        lp_f64: np.ndarray | None,
        forb_u8: np.ndarray | None,
        p_steps: int,
        beta: float,
        seed: int,
        include_initial: bool,
        num_threads: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        calls.append(
            {
                "init_shape": init_u8.shape,
                "init_dtype": init_u8.dtype,
                "lp_shape": None if lp_f64 is None else lp_f64.shape,
                "forb_shape": None if forb_u8 is None else forb_u8.shape,
                "p_steps": p_steps,
                "beta": beta,
                "seed": seed,
                "include_initial": include_initial,
                "num_threads": num_threads,
            }
        )
        g_sz, m_sz, _, f_sz = init_u8.shape
        st = np.broadcast_to(init_u8[:, :, None, :, :], (g_sz, m_sz, p_steps, 4, f_sz)).copy()
        return (
            st,
            np.zeros((g_sz, m_sz, p_steps), dtype=np.float64),
            np.zeros((g_sz, m_sz), np.int32),
        )

    fake_mod = SimpleNamespace(wf_swap_rejuv_batch=_spy_wf)
    real_import = smc.importlib.import_module
    import_calls = 0

    with monkeypatch.context() as mp_cold:

        def _fake_import_ok(name: str, package: str | None = None) -> object:
            nonlocal import_calls
            if name == "_mahcu_tpu_ext":
                import_calls += 1
                mp_cold.setitem(sys.modules, name, fake_mod)
                return fake_mod
            return real_import(name, package)

        mp_cold.delenv("HYDRA3_DISABLE_CPP_WF_SWAP", raising=False)
        mp_cold.delitem(sys.modules, "_mahcu_tpu_ext", raising=False)
        mp_cold.setattr(smc, "_CPP_WFS_TRIED_IMPORT", False)
        mp_cold.setattr(smc.importlib, "import_module", _fake_import_ok)

        path_before = list(sys.path)
        with monkeypatch.context() as mp_blk:
            mp_blk.setitem(sys.modules, "_mahcu_tpu_ext", None)
            assert smc._get_cpp_wf_swap_batch() is None
            assert smc._CPP_WFS_TRIED_IMPORT is False and import_calls == 0
            assert sys.path == path_before

        with monkeypatch.context() as mp_env:
            mp_env.setenv("HYDRA3_DISABLE_CPP_WF_SWAP", "1")
            assert smc._get_cpp_wf_swap_batch() is None
            assert smc._CPP_WFS_TRIED_IMPORT is False and import_calls == 0

        assert smc._get_cpp_wf_swap_batch() is _spy_wf and import_calls == 1
        assert smc._get_cpp_wf_swap_batch() is _spy_wf and import_calls == 1

        # Verify mocked C++ dispatch contract + fallback gates (use_cpp=False, F>34, >255, G=0).
        h0 = np.array([[[[1, 0, 1], [0, 1, 0], [1, 0, 0], [0, 1, 1]]]], dtype=np.int32)
        lp0 = np.zeros((1, 4, 3), dtype=np.float64)
        fb0 = np.zeros((1, 4, 3), dtype=bool)
        r_cpp = run_wf_swap_rejuv_batch_fast_np(
            h0,
            lp0,
            forbidden_zone_face=fb0,
            chain_length=3,
            beta=0.75,
            include_initial=True,
            seed=12345,
            num_threads=2,
            use_cpp=True,
        )
        assert r_cpp.used_cpp is True and len(calls) == 1
        assert calls[0] == {
            "init_shape": (1, 1, 4, 3),
            "init_dtype": np.uint8,
            "lp_shape": (1, 4, 3),
            "forb_shape": (1, 4, 3),
            "p_steps": 3,
            "beta": 0.75,
            "seed": 12345,
            "include_initial": True,
            "num_threads": 2,
        }
        assert run_wf_swap_rejuv_batch_fast_np(h0, lp0, use_cpp=False).used_cpp is False
        h_wide = np.zeros((1, 1, 4, 35), dtype=np.int32)
        h_wide[0, 0, 0, 0], h_wide[0, 0, 1, 1] = 1, 1
        assert (
            run_wf_swap_rejuv_batch_fast_np(h_wide, np.zeros((1, 4, 35)), use_cpp=True).used_cpp
            is False
        )
        h_big = np.array([[[[200, 100], [100, 200], [0, 0], [0, 0]]]], dtype=np.int64)
        assert (
            run_wf_swap_rejuv_batch_fast_np(h_big, np.zeros((1, 4, 2)), use_cpp=True).used_cpp
            is False
        )
        h_ovf = np.full((1, 1, 4, 2), 1 << 61, dtype=np.int64)
        r_ovf = run_wf_swap_rejuv_batch_fast_np(h_ovf, np.zeros((1, 4, 2)), use_cpp=True)
        assert r_ovf.used_cpp is False and r_ovf.states.dtype == np.int64
        assert int(np.min(r_ovf.states)) >= (1 << 61) - 4
        r_g0 = run_wf_swap_rejuv_batch_fast_np(
            np.empty((0, 4, 4, 3), dtype=np.uint8), np.empty((0, 4, 3), dtype=np.float64)
        )
        assert r_g0.used_cpp is False and r_g0.states.shape == (0, 4, 4, 4, 3)

    # PEP 489 concurrent import race: racers must block until exec_module binds symbol.
    phase1, allow_phase2 = threading.Event(), threading.Event()
    half_mod = SimpleNamespace()
    race_imports = 0
    with monkeypatch.context() as mp_race:

        def _two_phase(name: str, package: str | None = None) -> object:
            nonlocal race_imports
            if name == "_mahcu_tpu_ext":
                race_imports += 1
                mp_race.setitem(sys.modules, name, half_mod)
                phase1.set()
                assert allow_phase2.wait(timeout=5.0)
                half_mod.wf_swap_rejuv_batch = _spy_wf
                return half_mod
            return real_import(name, package)

        mp_race.delenv("HYDRA3_DISABLE_CPP_WF_SWAP", raising=False)
        mp_race.delitem(sys.modules, "_mahcu_tpu_ext", raising=False)
        mp_race.setattr(smc, "_CPP_WFS_TRIED_IMPORT", False)
        mp_race.setattr(smc.importlib, "import_module", _two_phase)
        n_racers = 4
        barrier = threading.Barrier(n_racers + 1)

        def _racer() -> object:
            assert phase1.wait(timeout=5.0)
            barrier.wait(timeout=5.0)
            return smc._get_cpp_wf_swap_batch()

        with ThreadPoolExecutor(max_workers=n_racers + 1) as ex:
            f0 = ex.submit(smc._get_cpp_wf_swap_batch)
            futs = [ex.submit(_racer) for _ in range(n_racers)]
            assert phase1.wait(timeout=5.0)
            barrier.wait(timeout=5.0)
            time.sleep(0.02)
            assert not any(f.done() for f in futs)
            allow_phase2.set()
            res_all = [f0.result(timeout=5.0), *[f.result(timeout=5.0) for f in futs]]
        assert race_imports == 1 and all(r is _spy_wf for r in res_all)

    # Genuine ImportError caches _CPP_WFS_TRIED_IMPORT=True; old module falls back cleanly.
    fail_calls = 0

    def _fail_import(name: str, package: str | None = None) -> object:
        nonlocal fail_calls
        if name == "_mahcu_tpu_ext":
            fail_calls += 1
            raise ImportError("simulated missing")
        return real_import(name, package)

    with monkeypatch.context() as mp_err:
        mp_err.delenv("HYDRA3_DISABLE_CPP_WF_SWAP", raising=False)
        mp_err.delitem(sys.modules, "_mahcu_tpu_ext", raising=False)
        mp_err.setattr(smc, "_CPP_WFS_TRIED_IMPORT", False)
        mp_err.setattr(smc.importlib, "import_module", _fail_import)
        assert smc._get_cpp_wf_swap_batch() is None and smc._CPP_WFS_TRIED_IMPORT is True
        assert smc._get_cpp_wf_swap_batch() is None and fail_calls == 1
    with monkeypatch.context() as mp_old:
        mp_old.delenv("HYDRA3_DISABLE_CPP_WF_SWAP", raising=False)
        mp_old.setitem(sys.modules, "_mahcu_tpu_ext", SimpleNamespace())
        assert smc._get_cpp_wf_swap_batch() is None
    assert smc._get_cpp_wf_swap_batch() is baseline_fn


def test_wf_swap_batch_numpy_fallback_conservation_masks_and_fail_closed() -> None:
    """Verify pure-NumPy batch helper conservation, masks, beta=0/None, and fail-closed checks."""
    rng = np.random.default_rng(13301)
    g_sz, m_sz, p_len, f_sz = 3, 6, 4, 34
    caps = np.array([13, 13, 13, 70], dtype=np.int64)
    inits = np.zeros((g_sz, m_sz, 4, f_sz), dtype=np.uint8)
    lp = rng.normal(0.0, 0.5, size=(g_sz, 4, f_sz))
    forb = np.zeros((g_sz, 4, f_sz), dtype=bool)
    for g in range(g_sz):
        sup = np.full(f_sz, 4, dtype=np.int64)
        for f in range(27):
            sup[f] -= 1
        for m in range(m_sz):
            inits[g, m] = _sample_deal(caps, sup, rng).astype(np.uint8)
        for z in range(3):
            empty_f = np.flatnonzero(np.all(inits[g, :, z, :] == 0, axis=0))
            if empty_f.size > 0:
                forb[g, z, empty_f[:2]] = True

    r1 = run_wf_swap_rejuv_batch_fast_np(
        inits, lp, forbidden_zone_face=forb, chain_length=p_len, beta=0.85, seed=77, use_cpp=False
    )
    r2 = run_wf_swap_rejuv_batch_fast_np(
        inits, lp, forbidden_zone_face=forb, chain_length=p_len, beta=0.85, seed=77, use_cpp=False
    )
    assert r1.used_cpp is False and r1.states.shape == (g_sz, m_sz, p_len, 4, f_sz)
    assert r1.states.dtype == np.uint8 and r1.accept_counts.dtype == np.int32
    assert np.array_equal(r1.states, r2.states) and np.array_equal(r1.log_targets, r2.log_targets)
    assert np.array_equal(r1.accept_counts, r2.accept_counts)
    assert float(np.mean(r1.accept_counts)) / float(p_len) > 0.25

    for g in range(g_sz):
        for m in range(m_sz):
            h0 = inits[g, m].astype(np.int64)
            sup0, cap0 = np.sum(h0, axis=0), np.sum(h0, axis=1)
            for p in range(p_len):
                hs = r1.states[g, m, p].astype(np.int64)
                assert np.array_equal(np.sum(hs, axis=0), sup0)
                assert np.array_equal(np.sum(hs, axis=1), cap0)
                assert not bool(np.any(hs[forb[g]] > 0))
                lt_ref, _, _ = compute_allocation_log_target_np(hs, lp[g], beta=0.85)
                assert math.isclose(float(r1.log_targets[g, m, p]), lt_ref, abs_tol=1.0e-12)

    r_b0 = run_wf_swap_rejuv_batch_fast_np(
        inits,
        None,
        forbidden_zone_face=forb,
        chain_length=3,
        beta=0.0,
        include_initial=True,
        seed=5,
        use_cpp=False,
    )
    assert np.array_equal(r_b0.states[:, :, 0], inits) and np.all(np.isfinite(r_b0.log_targets))

    bad_forb = forb.copy()
    nz0 = tuple(int(i) for i in np.argwhere(inits[0, 0] > 0)[0])
    bad_forb[0, nz0[0], nz0[1]] = True
    lp_nan = lp.copy()
    lp_nan[0, 0, 0] = math.nan
    for bad_fn in (
        lambda: run_wf_swap_rejuv_batch_fast_np(
            inits, lp, forbidden_zone_face=bad_forb, use_cpp=False
        ),
        lambda: run_wf_swap_rejuv_batch_fast_np(inits, None, beta=1.0, use_cpp=False),
        lambda: run_wf_swap_rejuv_batch_fast_np(inits, lp_nan, beta=0.0, use_cpp=False),
        lambda: run_wf_swap_rejuv_batch_fast_np(inits, lp, beta=-0.1, use_cpp=False),
        lambda: run_wf_swap_rejuv_batch_fast_np(inits, lp, chain_length=0, use_cpp=False),
        lambda: run_wf_swap_rejuv_batch_fast_np(inits, lp, num_threads=-1, use_cpp=False),
    ):
        with pytest.raises(ValueError):
            bad_fn()


def test_live_cpp_wf_swap_rejuv_batch_parity_and_determinism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live C++23 wf_swap_rejuv_batch: 58-state DB parity vs NumPy, 1T==MT, conservation, errors."""
    import hydra3_v8.ps_wf_dfa_smc as smc

    monkeypatch.delenv("HYDRA3_DISABLE_CPP_WF_SWAP", raising=False)
    if smc._get_cpp_wf_swap_batch() is None:
        pytest.skip("_mahcu_tpu_ext.wf_swap_rejuv_batch not available in current Python ABI")

    # 1. Empirical 1-step transition parity against exact NumPy transition matrix (with & w/o mask).
    states = _enumerate_conserved_allocs((2, 1, 1, 2), (2, 2, 1, 1))
    lp4 = np.array(
        [
            [0.85, -0.4, 0.55, -0.15],
            [-0.3, 0.9, -0.6, 0.25],
            [0.45, 0.15, 0.7, -0.8],
            [-0.2, -0.1, 0.3, 0.6],
        ],
        dtype=np.float64,
    )
    fb4 = np.zeros((1, 4, 4), dtype=bool)
    fb4[0, 0, 0], fb4[0, 2, 3] = True, True
    alive_fb = [s for s in states if s[0, 0] == 0 and s[2, 3] == 0]
    for st_list, forb_arg, seed_v in ((states, None, 13311), (alive_fb, fb4, 13312)):
        k2i = {s.tobytes(): i for i, s in enumerate(st_list)}
        i0 = len(st_list) // 2
        efn_ref = (
            None
            if forb_arg is None
            else (lambda h, m=forb_arg[0]: -math.inf if bool(np.any(h[m] > 0)) else 0.0)
        )
        td = locally_balanced_swap_transition_probs_np(st_list[i0], lp4, energy_fn=efn_ref)
        ref_p = np.zeros(len(st_list), dtype=np.float64)
        for ns, pr in zip(td.next_states, td.probs.tolist()):
            ref_p[k2i[ns.astype(np.int64).tobytes()]] += pr
        nd = 4000
        init_b = np.broadcast_to(
            st_list[i0].astype(np.uint8)[None, None, :, :], (1, nd, 4, 4)
        ).copy()
        rc = run_wf_swap_rejuv_batch_fast_np(
            init_b,
            lp4[None, :, :],
            forbidden_zone_face=forb_arg,
            chain_length=1,
            beta=1.0,
            seed=seed_v,
            num_threads=4,
            use_cpp=True,
        )
        assert rc.used_cpp is True
        emp = np.zeros(len(st_list), dtype=np.int64)
        for k in range(nd):
            emp[k2i[rc.states[0, k, 0].astype(np.int64).tobytes()]] += 1
        se = np.sqrt(np.maximum(ref_p * (1.0 - ref_p), 1.0e-6) / float(nd))
        assert float(np.max(np.abs(emp / float(nd) - ref_p) / se)) < 4.0

    # 2. Realistic Mahjong batch (G=16, M=24, P=4, F=34): 1T==4T==MT, bool==u8, conservation, lt.
    rng = np.random.default_rng(13313)
    g_sz, m_sz, p_len, f_sz = 16, 24, 4, 34
    caps = np.array([13, 13, 13, 70], dtype=np.int64)
    inits = np.zeros((g_sz, m_sz, 4, f_sz), dtype=np.uint8)
    lp_m = rng.normal(0.0, 0.6, size=(g_sz, 4, f_sz))
    forb_m = np.zeros((g_sz, 4, f_sz), dtype=bool)
    for g in range(g_sz):
        sup = np.full(f_sz, 4, dtype=np.int64)
        for f in range(27):
            sup[f] -= 1
        for m in range(m_sz):
            inits[g, m] = _sample_deal(caps, sup, rng).astype(np.uint8)
        for z in range(3):
            empty_f = np.flatnonzero(np.all(inits[g, :, z, :] == 0, axis=0))
            if empty_f.size > 0:
                forb_m[g, z, empty_f[:2]] = True

    r1t = run_wf_swap_rejuv_batch_fast_np(
        inits,
        lp_m,
        forbidden_zone_face=forb_m,
        chain_length=p_len,
        beta=0.85,
        seed=999,
        num_threads=1,
        use_cpp=True,
    )
    r4t = run_wf_swap_rejuv_batch_fast_np(
        inits,
        lp_m,
        forbidden_zone_face=forb_m,
        chain_length=p_len,
        beta=0.85,
        seed=999,
        num_threads=4,
        use_cpp=True,
    )
    rmt = run_wf_swap_rejuv_batch_fast_np(
        inits,
        lp_m,
        forbidden_zone_face=forb_m.astype(np.uint8),
        chain_length=p_len,
        beta=0.85,
        seed=999,
        num_threads=0,
        use_cpp=True,
    )
    assert r1t.used_cpp is True and r4t.used_cpp is True and rmt.used_cpp is True
    for r_cmp in (r4t, rmt):
        assert np.array_equal(r1t.states, r_cmp.states)
        assert np.array_equal(r1t.log_targets, r_cmp.log_targets)
        assert np.array_equal(r1t.accept_counts, r_cmp.accept_counts)
    assert float(np.mean(r1t.accept_counts)) / float(p_len) > 0.25

    for g in range(g_sz):
        for m in range(m_sz):
            h0 = inits[g, m].astype(np.int64)
            sup0, cap0 = np.sum(h0, axis=0), np.sum(h0, axis=1)
            for p in range(p_len):
                hs = r1t.states[g, m, p].astype(np.int64)
                assert np.array_equal(np.sum(hs, axis=0), sup0)
                assert np.array_equal(np.sum(hs, axis=1), cap0)
                assert not bool(np.any(hs[forb_m[g]] > 0))
                if g < 2 and m < 4:
                    lt_ref, _, _ = compute_allocation_log_target_np(hs, lp_m[g], beta=0.85)
                    assert math.isclose(float(r1t.log_targets[g, m, p]), lt_ref, abs_tol=1.0e-12)

    # 3. include_initial=True, beta=0/log_pot=None, G=0, and fail-closed ValueError from C++.
    r_inc = run_wf_swap_rejuv_batch_fast_np(
        inits[:2, :4],
        None,
        forbidden_zone_face=forb_m[:2],
        chain_length=3,
        beta=0.0,
        include_initial=True,
        seed=17,
        use_cpp=True,
    )
    assert r_inc.used_cpp is True and np.array_equal(r_inc.states[:, :, 0], inits[:2, :4])
    assert np.all(np.isfinite(r_inc.log_targets))
    bad_forb = forb_m[:1].copy()
    nz0 = tuple(int(i) for i in np.argwhere(inits[0, 0] > 0)[0])
    bad_forb[0, nz0[0], nz0[1]] = True
    with pytest.raises(ValueError):
        run_wf_swap_rejuv_batch_fast_np(
            inits[:1, :2], lp_m[:1], forbidden_zone_face=bad_forb, use_cpp=True
        )
    cpp_fn = smc._get_cpp_wf_swap_batch()
    assert cpp_fn is not None
    st0, lt0, ac0 = cpp_fn(
        np.empty((0, 4, 4, 34), dtype=np.uint8),
        np.empty((0, 4, 34), dtype=np.float64),
        None,
        4,
        1.0,
        0,
    )
    assert st0.shape == (0, 4, 4, 4, 34) and lt0.shape == (0, 4, 4) and ac0.shape == (0, 4)
    lp_nan = lp_m[:1].copy()
    lp_nan[0, 0, 0] = math.nan
    for bad_raw in (
        lambda: cpp_fn(inits[:1, :2], lp_nan, None, 4, 1.0, 0),
        lambda: cpp_fn(inits[:1, :2], lp_nan, None, 4, 0.0, 0),
        lambda: cpp_fn(inits[:1, :2], None, None, 4, 1.0, 0),
        lambda: cpp_fn(inits[:1, :2], lp_m[:1], bad_forb, 4, 1.0, 0),
        lambda: cpp_fn(inits[:1, :2].astype(np.int32), lp_m[:1], None, 4, 1.0, 0),
        lambda: cpp_fn(inits[:1, :2], lp_m[:1], None, 0, 1.0, 0),
        lambda: cpp_fn(inits[:1, :2], lp_m[:1], None, 4, -0.1, 0),
        lambda: cpp_fn(inits[:1, :2], lp_m[:1], None, 4, 1.0, 0, False, -1),
    ):
        with pytest.raises(ValueError):
            bad_raw()
