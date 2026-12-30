"""Fast CPU-only JAX unit tests for Decoupled-GAE, HL-Gauss/Rank-4 CE, NaP, and DAPO/CISPO.

Runnable both via `pytest` and standalone `python3 hydra3_tpu/tests/test_decoupled_hlgauss_nap.py`.
"""

from __future__ import annotations

# ruff: noqa: E402
import importlib.util
import math
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")

import jax
import jax.numpy as jnp
import numpy as np

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "hydra3_tpu" / "decoupled_hlgauss_nap" / "__init__.py"
)
_REPORT: dict[str, dict[str, float]] = {}

if TYPE_CHECKING:
    from hydra3_tpu.decoupled_hlgauss_nap import (
        DEFAULT_RANK4_UTILITIES,
        apply_nap_and_readout_cap_jax,
        cispo_policy_loss_jax,
        compute_decoupled_gae_jax,
        dapo_clip_higher_loss_jax,
        extract_frob_norms_jax,
        hl_gauss_ce_loss_and_expectation_jax,
        hl_gauss_targets_jax,
        rank4_ce_loss_and_utility_jax,
        safe_frob_norm_jax,
    )
else:
    _spec = importlib.util.spec_from_file_location("hydra3_tpu_decoupled_hlgauss_nap", _MODULE_PATH)
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _mod
    _spec.loader.exec_module(_mod)
    DEFAULT_RANK4_UTILITIES = _mod.DEFAULT_RANK4_UTILITIES
    apply_nap_and_readout_cap_jax = _mod.apply_nap_and_readout_cap_jax
    cispo_policy_loss_jax = _mod.cispo_policy_loss_jax
    compute_decoupled_gae_jax = _mod.compute_decoupled_gae_jax
    dapo_clip_higher_loss_jax = _mod.dapo_clip_higher_loss_jax
    extract_frob_norms_jax = _mod.extract_frob_norms_jax
    hl_gauss_ce_loss_and_expectation_jax = _mod.hl_gauss_ce_loss_and_expectation_jax
    hl_gauss_targets_jax = _mod.hl_gauss_targets_jax
    rank4_ce_loss_and_utility_jax = _mod.rank4_ce_loss_and_utility_jax
    safe_frob_norm_jax = _mod.safe_frob_norm_jax


def _assert_raises_ve(fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError from {fn.__name__}")


def _exact_mc_np(r: np.ndarray, d: np.ndarray, nv: np.ndarray, gamma: float) -> np.ndarray:
    t_len, b_sz = r.shape
    out = np.zeros((t_len, b_sz), dtype=np.float64)
    run = nv.astype(np.float64).copy()
    for t in range(t_len - 1, -1, -1):
        run = r[t].astype(np.float64) + gamma * np.where(d[t], 0.0, 1.0) * run
        out[t] = run
    return out


def test_decoupled_gae_unbiased_mc_critic_and_multiepisode_isolation() -> None:
    """Prove lambda_critic=1.0 recovers exact MC return, isolates boundaries & rejects bad dones."""
    rng = np.random.default_rng(250301491)
    t_len, batch = 128, 6
    rew_np = np.zeros((t_len, batch), dtype=np.float32)
    don_np = np.zeros((t_len, batch), dtype=np.bool_)
    utils = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)
    ep_ends = [[35, 91, 127], [18, 64, 110], [127], [40, 80, 119, 127], [12, 55, 100], [63, 127]]
    for b, ends in enumerate(ep_ends):
        for i_end in ends:
            don_np[i_end, b] = True
            rew_np[i_end, b] = utils[int(rng.integers(0, 4))]
        rew_np[:, b] += rng.normal(0.0, 0.01, size=(t_len,)).astype(np.float32)

    val_bad = jnp.asarray(rng.uniform(-1e3, 1e3, size=(t_len, batch)), dtype=jnp.float32)
    nv_bad = jnp.asarray(rng.uniform(-1e3, 1e3, size=(batch,)), dtype=jnp.float32)
    nv_unit = jnp.asarray(rng.uniform(-1.0, 1.0, size=(batch,)), dtype=jnp.float32)
    rew, don_b = jnp.asarray(rew_np), jnp.asarray(don_np)

    gae_jit = jax.jit(compute_decoupled_gae_jax, static_argnums=(4, 5, 6, 7, 8))
    adv_a, ret_c, adv_c = gae_jit(rew, val_bad, don_b, nv_bad, 1.0, 0.97, 1.0)
    adv_ai, ret_ci, adv_ci = gae_jit(rew, val_bad, don_b.astype(jnp.int32), nv_bad, 1.0, 0.97, 1.0)
    assert bool(jnp.array_equal(ret_c, ret_ci)) and bool(jnp.array_equal(adv_a, adv_ai))
    assert bool(jnp.array_equal(adv_c, adv_ci))

    mc_bad = _exact_mc_np(rew_np, don_np, np.asarray(nv_bad), gamma=1.0)
    _, ret_c_z, _ = gae_jit(
        rew, jnp.zeros_like(val_bad), don_b, jnp.zeros_like(nv_bad), 1.0, 0.97, 1.0
    )
    max_comp_err = 0.0
    for b, ends in enumerate(ep_ends):
        sl = slice(0, ends[-1] + 1)
        max_comp_err = max(
            max_comp_err, float(np.max(np.abs(np.asarray(ret_c[sl, b]) - mc_bad[sl, b])))
        )
        assert float(jnp.max(jnp.abs(ret_c[sl, b] - ret_c_z[sl, b]))) == 0.0
    assert max_comp_err < 1e-6 and float(jnp.max(jnp.abs(adv_c - (ret_c - val_bad)))) < 1e-6

    _, ret_unit, _ = gae_jit(rew, val_bad, don_b, nv_unit, 1.0, 0.97, 1.0)
    max_all_err = float(
        np.max(
            np.abs(np.asarray(ret_unit) - _exact_mc_np(rew_np, don_np, np.asarray(nv_unit), 1.0))
        )
    )
    assert max_all_err < 1e-6 and float(jnp.max(jnp.abs(adv_a - adv_c))) > 10.0

    # P1-2: inf/NaN next_value never leaks across dones[-1]=True or gamma=0.0; non-binary dones -> NaN.
    nv_poison = jnp.asarray(
        [jnp.inf, jnp.nan, -jnp.inf, jnp.nan, jnp.inf, jnp.nan], dtype=jnp.float32
    )
    don_term = don_b.at[-1, :].set(True)
    aa_p, rc_p, ac_p = gae_jit(rew, val_bad, don_term, nv_poison, 1.0, 0.97, 1.0)
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in (aa_p, rc_p, ac_p))
    aa_g0, rc_g0, _ = gae_jit(rew, val_bad, don_b, nv_poison, 0.0, 0.97, 0.95)
    assert bool(jnp.all(jnp.isfinite(aa_g0))) and bool(jnp.allclose(rc_g0, rew, atol=1e-6))
    for bad_val in (0.5, -1.0, 2.0, float("inf"), float("nan")):
        bad_d = jnp.zeros((4, 2), dtype=jnp.float32).at[1, 0].set(bad_val)
        a_bad, r_bad, c_bad = compute_decoupled_gae_jax(
            rew[:4, :2], val_bad[:4, :2], bad_d, nv_unit[:2]
        )
        assert all(bool(jnp.all(jnp.isnan(x))) for x in (a_bad, r_bad, c_bad))

    # Interior boundary isolation + VAPO adaptive + fp32/bf16 grads + np.bool_ rejection (P2-3).
    adv_am, ret_cm, adv_cm = gae_jit(
        rew.at[36:, 0].add(777.0), val_bad.at[36:, 0].add(-555.0), don_b, nv_bad, 1.0, 0.97, 1.0
    )
    assert float(jnp.max(jnp.abs(adv_a[:36, 0] - adv_am[:36, 0]))) == 0.0
    assert float(jnp.max(jnp.abs(ret_c[:36, 0] - ret_cm[:36, 0]))) == 0.0
    assert float(jnp.max(jnp.abs(adv_c[:36, 0] - adv_cm[:36, 0]))) == 0.0

    adv_vapo, ret_vapo, _ = gae_jit(rew, val_bad, don_b, nv_unit, 1.0, 0.97, 1.0, True, 0.30)
    assert (
        bool(jnp.all(jnp.isfinite(adv_vapo)))
        and float(jnp.max(jnp.abs(ret_vapo - ret_unit))) == 0.0
    )
    assert float(jnp.max(jnp.abs(adv_vapo - adv_a))) > 1e-2

    for dt in (jnp.float32, jnp.bfloat16):
        grads = jax.grad(
            lambda r, v, nv: jnp.sum(
                compute_decoupled_gae_jax(r, v, don_b, nv, 0.99, 0.97, 0.95)[0]
            ),
            argnums=(0, 1, 2),
        )(rew.astype(dt), (val_bad * 1e-3).astype(dt), nv_unit.astype(dt))
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads)

    _assert_raises_ve(compute_decoupled_gae_jax, rew[0], val_bad, don_b, nv_bad)
    _assert_raises_ve(compute_decoupled_gae_jax, rew, val_bad, don_b, nv_bad, gamma=np.bool_(True))  # type: ignore[arg-type]
    _assert_raises_ve(compute_decoupled_gae_jax, rew, val_bad, don_b, nv_bad, alpha_len=-0.1)
    _REPORT["decoupled_gae"] = {"completed_mc_err": max_comp_err, "all_mc_err": max_all_err}


def test_hl_gauss_and_rank4_ce_exact_expectation_and_gradients() -> None:
    """Verify HL-Gauss, Rank-4 utility, masked NaN/inf isolation (P1-1), bf16 3e38 (P1-4), P2-1/2."""
    vmin, vmax, k, sr = -1.5, 1.5, 101, 0.75
    bw = (vmax - vmin) / k
    centers = jnp.linspace(vmin + 0.5 * bw, vmax - 0.5 * bw, k, dtype=jnp.float32)

    interior = jnp.asarray([-1.0, -0.37, 0.0, 0.42, 1.0], dtype=jnp.float32)
    p_int = jax.jit(hl_gauss_targets_jax, static_argnums=(1, 2, 3, 4))(interior, vmin, vmax, k, sr)
    sum_err = float(jnp.max(jnp.abs(jnp.sum(p_int, axis=-1) - 1.0)))
    mean_err = float(jnp.max(jnp.abs(jnp.sum(p_int * centers, axis=-1) - interior)))
    assert p_int.shape == (5, k) and sum_err < 1e-6 and mean_err < 1e-4

    # P2-1: tiny sigma_ratio=1e-40 never triggers float32 cast overflow warning under -W error.
    p_tiny = hl_gauss_targets_jax(interior, vmin, vmax, num_bins=k, sigma_ratio=1e-40)
    assert (
        bool(jnp.all(jnp.isfinite(p_tiny)))
        and float(jnp.max(jnp.abs(jnp.sum(p_tiny, axis=-1) - 1.0))) < 1e-6
    )

    p_ext = hl_gauss_targets_jax(
        jnp.asarray([-100.0, vmin, vmax, 100.0], dtype=jnp.float32), vmin, vmax, k, sr
    )
    assert bool(jnp.allclose(p_ext[0], p_ext[1], atol=1e-7)) and bool(
        jnp.allclose(p_ext[2], p_ext[3], atol=1e-7)
    )

    rng = np.random.default_rng(240303950)
    logits = jnp.asarray(rng.normal(0.0, 1.0, size=(8, k)), dtype=jnp.float32)
    targets = jnp.asarray(rng.uniform(-1.1, 1.1, size=(8,)), dtype=jnp.float32)
    mask = jnp.asarray([True, True, False, True, False, True, True, False])

    # P1-1: NaN/inf logits & NaN targets on mask=False rows give finite loss & exact 0.0 grads.
    logits_bad = logits.at[2, :].set(jnp.nan).at[4, 0].set(jnp.inf).at[7, :].set(-jnp.inf)
    targets_bad = targets.at[2].set(jnp.nan).at[4].set(jnp.inf)
    l_hl, g_hl = jax.value_and_grad(
        lambda lg: hl_gauss_ce_loss_and_expectation_jax(
            lg, targets_bad, vmin, vmax, num_bins=k, mask=mask
        )[0]
    )(logits_bad)
    assert bool(jnp.isfinite(l_hl)) and bool(jnp.all(jnp.isfinite(g_hl)))
    assert (
        bool(jnp.all(g_hl[2] == 0.0))
        and bool(jnp.all(g_hl[4] == 0.0))
        and bool(jnp.all(g_hl[7] == 0.0))
    )

    # P1-4: extreme bf16 logits +/-3e38 avoid 0.0 * (-inf) = NaN in HL-Gauss and Rank-4 CE.
    lg_ext = jnp.full((2, k), -3e38, dtype=jnp.bfloat16).at[:, 50].set(jnp.bfloat16(3e38))
    tg_ext = jnp.asarray([0.0, 0.0], dtype=jnp.bfloat16)
    l_ext, g_ext = jax.value_and_grad(
        lambda lg: hl_gauss_ce_loss_and_expectation_jax(
            lg, tg_ext, vmin, vmax, num_bins=k, sigma_ratio=0.05
        )[0]
    )(lg_ext)
    assert bool(jnp.isfinite(l_ext)) and bool(jnp.all(jnp.isfinite(g_ext)))

    # P2-2: float mask containing NaN propagates NaN instead of silently dropping it.
    nan_mask = jnp.asarray([1.0, float("nan"), 1.0, 0.0, 1.0, 1.0, 1.0, 0.0], dtype=jnp.float32)
    assert bool(
        jnp.isnan(
            hl_gauss_ce_loss_and_expectation_jax(logits, targets, vmin, vmax, mask=nan_mask)[0]
        )
    )

    logits_4 = jnp.asarray(
        [
            [2.0, 0.5, -0.5, -1.0],
            [-1.0, 1.5, 0.2, 0.1],
            [0.0, 0.0, 0.0, 0.0],
            [-2.0, -1.0, 0.0, 3.0],
        ],
        dtype=jnp.float32,
    )
    rank_idx = jnp.asarray([0, 1, 2, 3], dtype=jnp.int32)
    r4_loss, r4_util = jax.jit(rank4_ce_loss_and_utility_jax)(logits_4, rank_idx)
    u_ref = jax.nn.softmax(logits_4, axis=-1) @ jnp.asarray(
        DEFAULT_RANK4_UTILITIES, dtype=jnp.float32
    )
    r4_err = float(jnp.max(jnp.abs(r4_util - u_ref)))
    assert r4_err < 1e-6 and abs(float(r4_util[2]) - 0.1) < 1e-6 and math.isfinite(float(r4_loss))

    # P1-1 + P1-4 on Rank-4: masked NaN/inf logits + bf16 +/-3e38 logits.
    lg4_bad = logits_4.at[2, :].set(
        jnp.asarray([jnp.nan, jnp.inf, -jnp.inf, 0.0], dtype=jnp.float32)
    )
    r4_pad, r4_m = (
        jnp.asarray([0, 1, -1, 3], dtype=jnp.int32),
        jnp.asarray([True, True, False, True]),
    )
    l4_m, g4_m = jax.value_and_grad(
        lambda lg: rank4_ce_loss_and_utility_jax(lg, r4_pad, mask=r4_m)[0]
    )(lg4_bad)
    assert (
        bool(jnp.isfinite(l4_m))
        and bool(jnp.all(jnp.isfinite(g4_m)))
        and bool(jnp.all(g4_m[2] == 0.0))
    )

    lg4_ext = jnp.asarray(
        [[3e38, -3e38, -3e38, -3e38], [-3e38, -3e38, -3e38, 3e38]], dtype=jnp.bfloat16
    )
    l4_e, g4_e = jax.value_and_grad(
        lambda lg: rank4_ce_loss_and_utility_jax(lg, jnp.asarray([0, 3], dtype=jnp.int32))[0]
    )(lg4_ext)
    assert float(l4_e) == 0.0 and bool(jnp.all(jnp.isfinite(g4_e)))

    _assert_raises_ve(hl_gauss_targets_jax, interior, 1.0, 1.0)
    _assert_raises_ve(hl_gauss_targets_jax, interior, -1.0, 1.0, sigma_ratio=np.bool_(True))  # type: ignore[arg-type]
    _assert_raises_ve(rank4_ce_loss_and_utility_jax, logits_4, jnp.asarray([0.0, 1.0, 2.0, 3.0]))
    _REPORT["hl_gauss_rank4"] = {"sum_err": sum_err, "mean_err": mean_err, "rank4_err": r4_err}


def test_nap_projection_preserves_rmsnorm_forward_and_caps_readout() -> None:
    """Verify NaP + real 5m_clean schema (P0-1/P0-2), 0/1e20/1e30 safety (P1-5), and P2-4."""
    rng = np.random.default_rng(240701800)
    # Realistic 5m_clean parameter tree (including zero-init 2D params, 1D scorer.w_out, w_out_proj).
    init_p = {
        "layers.0.w_qgkv": jnp.asarray(rng.normal(0.0, 0.15, (64, 32)), dtype=jnp.float32),
        "layers.0.w_o": jnp.asarray(rng.normal(0.0, 0.2, (32, 32)), dtype=jnp.float32),
        "layers.0.b_graph": jnp.zeros((4, 16), dtype=jnp.float32),
        "layers.0.gamma_pre_attn": jnp.ones((32,), dtype=jnp.float32),
        "event_gru.w_out_proj": jnp.asarray(rng.normal(0.0, 0.2, (32, 32)), dtype=jnp.float32),
        "stem.pos_emb": jnp.asarray(rng.normal(0.0, 0.5, (39, 32)), dtype=jnp.float32),
        "scorer.w_glob": jnp.asarray(rng.normal(0.0, 0.2, (32, 32)), dtype=jnp.float32),
        "scorer.w_out": jnp.asarray(rng.normal(0.0, 0.25, (32,)), dtype=jnp.float32),
        "scorer.b_out": jnp.zeros((1,), dtype=jnp.float32),
        "readout.w_tile": jnp.asarray(rng.normal(0.0, 0.25, (16, 32)), dtype=jnp.float32),
        "readout.b_tile": jnp.zeros((16,), dtype=jnp.float32),
        "readout.w_glob": jnp.asarray(rng.normal(0.0, 0.25, (4, 32)), dtype=jnp.float32),
        "critic.pma_seeds": jnp.asarray(rng.normal(0.0, 0.2, (4, 32)), dtype=jnp.float32),
        "critic.w_sb1": jnp.asarray(rng.normal(0.0, 0.2, (32, 32)), dtype=jnp.float32),
        "critic.w_hlgauss": jnp.asarray(rng.normal(0.0, 0.2, (101, 32)), dtype=jnp.float32),
        "critic.w_rank4": jnp.asarray(rng.normal(0.0, 0.2, (16, 32)), dtype=jnp.float32),
        "belief.b1_bias": jnp.zeros((4, 37), dtype=jnp.float32),
        "belief.w_b2_danger": jnp.asarray(rng.normal(0.0, 0.2, (3, 32)), dtype=jnp.float32),
    }
    init_n = extract_frob_norms_jax(init_p)
    drifted = {k: v * 3.0 for k, v in init_p.items()}
    drifted["layers.0.b_graph"] = jnp.full((4, 16), 0.25, dtype=jnp.float32)
    drifted["belief.b1_bias"] = jnp.full((4, 37), -0.4, dtype=jnp.float32)
    drifted["scorer.w_out"] = init_p["scorer.w_out"] * 8.0
    drifted["scorer.b_out"] = jnp.asarray([5.0], dtype=jnp.float32)
    drifted["readout.b_tile"] = jnp.full((16,), 5.0, dtype=jnp.float32)
    drifted["critic.w_hlgauss"] = init_p["critic.w_hlgauss"] * 1.1
    drifted["critic.w_rank4"] = init_p["critic.w_rank4"] * 1.1

    max_ro = 2.0
    nap_jit = jax.jit(lambda p, ref: apply_nap_and_readout_cap_jax(p, ref, readout_max_norm=max_ro))
    proj = nap_jit(drifted, init_p)
    proj_n = nap_jit(drifted, init_n)
    assert all(float(jnp.max(jnp.abs(proj[k] - proj_n[k]))) < 1e-6 for k in drifted)

    # P0-1: zero-init 2D params are NOT wiped to 0.0 (even if exclude_leaf_names=() & shrink_beta>0!).
    assert bool(jnp.array_equal(proj["layers.0.b_graph"], drifted["layers.0.b_graph"]))
    assert bool(jnp.array_equal(proj["belief.b1_bias"], drifted["belief.b1_bias"]))
    proj_no_ex = apply_nap_and_readout_cap_jax(
        drifted, init_p, exclude_leaf_names=(), shrink_beta=0.1, rng_key=jax.random.PRNGKey(7)
    )
    assert bool(jnp.array_equal(proj_no_ex["layers.0.b_graph"], drifted["layers.0.b_graph"]))
    assert bool(jnp.array_equal(proj_no_ex["belief.b1_bias"], drifted["belief.b1_bias"]))
    assert bool(jnp.array_equal(proj["critic.pma_seeds"], drifted["critic.pma_seeds"]))
    assert bool(jnp.array_equal(proj["critic.w_sb1"], drifted["critic.w_sb1"]))
    assert bool(jnp.array_equal(proj["stem.pos_emb"], drifted["stem.pos_emb"]))

    # P0-2: 1D scorer.w_out IS capped; event_gru.w_out_proj is projected to init_norm (NOT crushed!);
    # critic.w_hlgauss & critic.w_rank4 are treated as readouts (not pinned to init_norm when < cap).
    ro_1d_norm = float(safe_frob_norm_jax(proj["scorer.w_out"]))
    assert abs(ro_1d_norm - max_ro) < 1e-5
    assert bool(jnp.array_equal(proj["scorer.b_out"], drifted["scorer.b_out"]))
    assert bool(jnp.array_equal(proj["readout.b_tile"], drifted["readout.b_tile"]))
    gru_err = abs(
        float(safe_frob_norm_jax(proj["event_gru.w_out_proj"]))
        - float(init_n["event_gru.w_out_proj"])
    )
    assert gru_err < 1e-5 and float(safe_frob_norm_jax(proj["event_gru.w_out_proj"])) > max_ro
    assert (
        abs(float(safe_frob_norm_jax(proj["scorer.w_glob"])) - float(init_n["scorer.w_glob"]))
        < 1e-5
    )
    assert abs(float(safe_frob_norm_jax(proj["readout.w_glob"])) - max_ro) < 1e-5
    proj_nocap = apply_nap_and_readout_cap_jax(drifted, init_p, readout_max_norm=None)
    assert bool(jnp.array_equal(proj_nocap["critic.w_hlgauss"], drifted["critic.w_hlgauss"]))
    assert bool(jnp.array_equal(proj_nocap["critic.w_rank4"], drifted["critic.w_rank4"]))
    assert bool(jnp.array_equal(proj_nocap["belief.w_b2_danger"], drifted["belief.w_b2_danger"]))

    # RMSNorm(x @ W) invariance < 1e-6 on projected trunk weight.
    x = jnp.asarray(rng.normal(0.0, 1.0, (12, 32)), dtype=jnp.float32)

    def _rmsnorm(h: jax.Array) -> jax.Array:
        return h * jax.lax.rsqrt(jnp.mean(h * h, axis=-1, keepdims=True) + 1e-8)

    rms_diff = float(
        jnp.max(jnp.abs(_rmsnorm(x @ drifted["layers.0.w_o"]) - _rmsnorm(x @ proj["layers.0.w_o"])))
    )
    assert rms_diff < 1e-6

    # P1-5: 0.0 weight with target_norm=1e30 never yields 0*inf=NaN; 1e20 bf16/fp32 finite grads.
    ext_p = {
        "layers.0.w_zero": jnp.zeros((16, 16), dtype=jnp.float32),
        "layers.0.w_huge": jnp.full((16, 16), 1e20, dtype=jnp.float32),
        "readout_w_out": jnp.full((16, 4), 1e20, dtype=jnp.float32),
    }
    ext_r = {
        "layers.0.w_zero": jnp.float32(1e30),
        "layers.0.w_huge": jnp.float32(2.5),
        "readout_w_out": jnp.float32(1.0),
    }
    for dt in (jnp.float32, jnp.bfloat16):
        ep_dt = {k: v.astype(dt) for k, v in ext_p.items()}
        out_dt = apply_nap_and_readout_cap_jax(ep_dt, ext_r, readout_max_norm=3.0)
        assert all(v.dtype == dt and bool(jnp.all(jnp.isfinite(v))) for v in out_dt.values())
        assert bool(jnp.all(out_dt["layers.0.w_zero"] == 0.0))
        grads = jax.grad(
            lambda p: sum(
                jnp.sum(v.astype(jnp.float32) ** 2)
                for v in apply_nap_and_readout_cap_jax(p, ext_r, readout_max_norm=3.0).values()
            )
        )(ep_dt)
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads.values())

    # P1-5 negative 0-D ref rejection + P2-4 readout ref shape validation when shrink_beta == 0.0.
    _assert_raises_ve(
        apply_nap_and_readout_cap_jax,
        {"layers.0.w": jnp.ones((4, 4))},
        {"layers.0.w": np.array(-1.0)},
    )
    _assert_raises_ve(
        apply_nap_and_readout_cap_jax,
        {"layers.0.w": jnp.ones((4, 4))},
        {"layers.0.w": jnp.float32(-1.0)},
    )
    _assert_raises_ve(
        apply_nap_and_readout_cap_jax,
        {"scorer.w_out": jnp.ones((8,))},
        {"scorer.w_out": jnp.ones((4,))},
    )
    _assert_raises_ve(apply_nap_and_readout_cap_jax, {}, {})
    _REPORT["nap_readout"] = {
        "gru_err": gru_err,
        "rmsnorm_diff": rms_diff,
        "ro_1d_norm": ro_1d_norm,
    }


def test_dapo_clip_higher_and_cispo_preserve_rare_action_gradients() -> None:
    """Verify symmetric PPO vs DAPO/CISPO, masked -inf/NaN (P1-1), active NaN (P1-3), P2-2/5."""
    lp_old = jnp.asarray([-4.6, -3.2, -2.0, -5.0], dtype=jnp.float32)
    adv_pos = jnp.asarray([1.5, 0.8, 2.0, 1.2], dtype=jnp.float32)
    lp_125, lp_200 = lp_old + math.log(1.25), lp_old + math.log(2.0)

    (_, m_sym), g_sym = jax.value_and_grad(
        lambda lp: dapo_clip_higher_loss_jax(lp, lp_old, adv_pos, eps_low=0.20, eps_high=0.20),
        has_aux=True,
    )(lp_125)
    assert bool(jnp.all(g_sym == 0.0)) and abs(float(m_sym["clip_frac_high"]) - 1.0) < 1e-6

    (_, m_dapo), g_dapo = jax.jit(
        jax.value_and_grad(
            lambda lp: dapo_clip_higher_loss_jax(lp, lp_old, adv_pos, eps_low=0.20, eps_high=0.28),
            has_aux=True,
        )
    )(lp_125)
    assert float(jnp.max(jnp.abs(g_dapo - (-(1.25 * adv_pos) / float(adv_pos.size))))) < 1e-6
    assert bool(jnp.all(g_dapo < 0.0)) and float(m_dapo["clip_frac_high"]) == 0.0

    (_, m_cispo), g_cispo = jax.jit(
        jax.value_and_grad(
            lambda lp: cispo_policy_loss_jax(lp, lp_old, adv_pos, eps_low=0.20, eps_high=0.28),
            has_aux=True,
        )
    )(lp_200)
    assert float(jnp.max(jnp.abs(g_cispo - (-(1.28 * adv_pos) / float(adv_pos.size))))) < 1e-6
    assert bool(jnp.all(g_cispo < 0.0)) and abs(float(m_cispo["clip_frac_high"]) - 1.0) < 1e-6

    # P1-1: masked-out logp=-inf and adv=NaN give finite loss and exact 0.0 masked gradient.
    m_part = jnp.asarray([True, False, True, False])
    lp_n_bad = lp_125.at[1].set(-jnp.inf).at[3].set(jnp.nan)
    lp_o_bad = lp_old.at[1].set(-jnp.inf).at[3].set(jnp.nan)
    adv_m_bad = adv_pos.at[1].set(jnp.nan).at[3].set(jnp.inf)
    for fn in (dapo_clip_higher_loss_jax, cispo_policy_loss_jax):
        l_b, g_b = jax.value_and_grad(lambda lp, f=fn: f(lp, lp_o_bad, adv_m_bad, mask=m_part)[0])(
            lp_n_bad
        )
        assert bool(jnp.isfinite(l_b)) and bool(jnp.all(jnp.isfinite(g_b)))
        assert float(g_b[1]) == 0.0 and float(g_b[3]) == 0.0

    # P1-3: active NaN in adv under top_adv_frac < 1.0 propagates NaN (never swallowed to 0.0).
    adv_nan_act = jnp.asarray([1.0, float("nan"), 2.0, 3.0], dtype=jnp.float32)
    l_nan_top, _ = dapo_clip_higher_loss_jax(lp_125, lp_old, adv_nan_act, top_adv_frac=0.25)
    assert bool(jnp.isnan(l_nan_top))
    l_nan_m, _ = dapo_clip_higher_loss_jax(
        lp_125, lp_old, adv_pos, mask=jnp.asarray([1.0, float("nan"), 1.0, 1.0]), top_adv_frac=0.5
    )
    assert bool(jnp.isnan(l_nan_m))

    adv_mix = jnp.asarray([-2.0, -0.5, 0.25, 3.0], dtype=jnp.float32)
    g_top = jax.grad(
        lambda lp: dapo_clip_higher_loss_jax(lp, lp_old, adv_mix, top_adv_frac=0.25)[0]
    )(lp_125)
    assert bool(jnp.all(g_top[:3] == 0.0)) and abs(float(g_top[3]) - (-1.25 * 3.0)) < 1e-5

    # P2-5: eps_low=0.0 rejected (strict 0 < eps_low < 1); bf16 finite grads verified.
    _assert_raises_ve(dapo_clip_higher_loss_jax, lp_old, lp_old, adv_pos, eps_low=0.0)
    _assert_raises_ve(cispo_policy_loss_jax, lp_old, lp_old, adv_pos, eps_low=0.0)
    _assert_raises_ve(dapo_clip_higher_loss_jax, lp_old, lp_old, adv_pos, eps_low=1.0)
    _assert_raises_ve(dapo_clip_higher_loss_jax, lp_old, lp_old, adv_pos, top_adv_frac=0.0)
    for fn in (dapo_clip_higher_loss_jax, cispo_policy_loss_jax):
        l_bf, g_bf = jax.value_and_grad(
            lambda lp, f=fn: f(lp, lp_old.astype(jnp.bfloat16), adv_pos.astype(jnp.bfloat16))[0]
        )(lp_200.astype(jnp.bfloat16))
        assert bool(jnp.isfinite(l_bf)) and bool(jnp.all(jnp.isfinite(g_bf)))

    _REPORT["dapo_cispo"] = {
        "sym_r125_max_grad": float(jnp.max(jnp.abs(g_sym))),
        "dapo_r125_min_grad": float(jnp.min(g_dapo)),
        "cispo_r200_min_grad": float(jnp.min(g_cispo)),
    }


def main() -> None:
    test_decoupled_gae_unbiased_mc_critic_and_multiepisode_isolation()
    test_hl_gauss_and_rank4_ce_exact_expectation_and_gradients()
    test_nap_projection_preserves_rmsnorm_forward_and_caps_readout()
    test_dapo_clip_higher_and_cispo_preserve_rare_action_gradients()
    for name, metrics in _REPORT.items():
        print(f"PASS {name}: {metrics}")


if __name__ == "__main__":
    main()
