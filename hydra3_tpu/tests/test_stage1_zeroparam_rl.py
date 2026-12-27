"""Fast CPU-only unit tests for Stage-1 Zero-Added-Parameter RL & Pure Zero-RL Safety Guards.

Covers:
  1. V72RlConfig & train_tpu_v72 CLI defaults, bounds, and mutual-exclusion guards.
  2. Bit-exact default-off parity for CISPO (cispo_weight=0.0) across dense [B, 32] & ragged [TC].
  3. Exact CISPO gradient identity (including nonzero gradient on clipped large-ratio transitions
     where standard PPO clips to 0.0, value alignment at ratio == 1.0, convex blend, DR parity,
     explicit cispo_eps_lo/hi overrides, and masked/padded -inf safety).
  4. Split signed/unsigned clip_frac_low & clip_frac_high telemetry consistency + bit-identical
     clip_frac under PPO/DAPO and CISPO.
  5. NaP DEFAULT_READOUT_KEYS (w_q_rank4*), exclude_prefixes (frozen belief./critic. untouched
     even under shrink_beta > 0), readout_max_norm=None safety, and trainer state export/restore
     + donated JIT projection.
  6. Decoupled-GAE gae_lambda_critic pass-through and Pure Zero-RL --from-scratch guards
     ("none"/"null" normalization, early-gen entropy_explosion ceiling 2.80, critic_divergence
     min gen 100).
"""

from __future__ import annotations

# ruff: noqa: E402
import importlib.util
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_ROOT = Path(__file__).resolve().parents[1]
if str(_TPU_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_ROOT))

os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, V72ModelConfig, V72RlConfig
from hydra3_tpu.decoupled_hlgauss_nap import (
    DEFAULT_READOUT_KEYS,
    apply_nap_and_readout_cap_jax,
    apply_singular_clip_jax,
    extract_frob_norms_jax,
    safe_frob_norm_jax,
)
from hydra3_tpu.model import forward_model
from hydra3_tpu.rl_loss import actor_minibatch_loss, compute_semimdp_gae
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.trainer import Hydra3TpuTrainer, _aggregate_actor_aux_host


def _assert_raises_ve(fn: Any, *args: Any, match: str = "", **kwargs: Any) -> None:
    try:
        fn(*args, **kwargs)
    except ValueError as exc:
        if match and match not in str(exc):
            raise AssertionError(f"Expected ValueError containing {match!r}, got {exc!r}") from exc
        return
    raise AssertionError(f"Expected ValueError from {getattr(fn, '__name__', repr(fn))}")


def _load_train_tpu_v72_module() -> Any:
    """Load `hydra3_tpu/scripts/train_tpu_v72.py` without executing `main()`."""
    mod_name = "train_tpu_v72_stage1_test"
    cached = sys.modules.get(mod_name)
    if cached is not None:
        return cached
    script_path = _TPU_ROOT / "scripts" / "train_tpu_v72.py"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _tiny_actor_cfg() -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_stage1",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        enable_event_gru=False,
        enable_attn_res=False,
        enable_graph_bias=True,
        enable_dist_q_rank4=False,
        logit_softcap=18.0,
    )


def _make_dense_batch(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    *,
    b_sz: int = 6,
    seed: int = 134,
    lc_vals: list[int] | None = None,
    hero_vals: list[bool] | None = None,
    target_ratios: list[float] | None = None,
    adv_vals: list[float] | None = None,
    alpha_q: float = 0.0,
    poison_invalid_old_lp: bool = False,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Construct a dense [B, 32] actor minibatch with exact chosen-action importance ratios."""
    rng = np.random.default_rng(seed)
    lcs = np.asarray(
        lc_vals if lc_vals is not None else [4, 5, 3, 4, 5, 1][:b_sz],
        dtype=np.int32,
    )
    hero = np.asarray(
        hero_vals if hero_vals is not None else [True] * b_sz,
        dtype=np.bool_,
    )
    tok = rng.normal(0.0, 0.35, (b_sz, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    ev = np.zeros((b_sz, 72), dtype=np.uint32)
    el = np.ones((b_sz,), dtype=np.int32)
    desc_bk = np.full((b_sz, 32, 16), -1, dtype=np.int8)
    q_priv = np.zeros((b_sz, 32), dtype=np.float32)
    chosen = np.zeros((b_sz,), dtype=np.int32)

    for b in range(b_sz):
        lc = int(lcs[b])
        for k in range(lc):
            desc_bk[b, k, 0] = 1
            desc_bk[b, k, 1] = 1
            desc_bk[b, k, 3] = (b * 3 + k) % 34
        if lc > 0:
            q_priv[b, :lc] = rng.normal(0.0, 0.3, size=(lc,)).astype(np.float32)
            chosen[b] = int(b % lc)

    out_cur = forward_model(
        params,
        cfg,
        jnp.asarray(tok, dtype=jnp.bfloat16),
        events_u32=jnp.asarray(ev),
        event_lens=jnp.asarray(el),
        desc_bk=jnp.asarray(desc_bk),
        legal_counts=jnp.asarray(lcs),
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    assert out_cur.action_logits is not None
    cur_logits = np.asarray(out_cur.action_logits, dtype=np.float32)
    old_lp = np.full((b_sz, 32), -np.inf if poison_invalid_old_lp else -1.0e30, dtype=np.float32)
    cur_lp_chosen = np.zeros((b_sz,), dtype=np.float32)

    for b in range(b_sz):
        lc = int(lcs[b])
        if lc <= 0:
            continue
        z = cur_logits[b, :lc]
        z_shift = z - np.max(z)
        cur_lp = z_shift - np.log(np.sum(np.exp(z_shift)))
        ch = int(chosen[b])
        cur_lp_chosen[b] = float(cur_lp[ch])
        if target_ratios is None:
            old_lp[b, :lc] = cur_lp
        else:
            r_tgt = float(target_ratios[b])
            p_cur = np.exp(cur_lp)
            p_old = np.copy(p_cur)
            p_ch_old = min(max(float(p_cur[ch]) / r_tgt, 1.0e-5), 1.0 - 1.0e-5)
            if lc == 1:
                p_old[0] = 1.0
            else:
                rem_cur = max(1.0 - float(p_cur[ch]), 1.0e-8)
                scale_rem = (1.0 - p_ch_old) / rem_cur
                for k in range(lc):
                    p_old[k] = p_ch_old if k == ch else max(float(p_cur[k]) * scale_rem, 1.0e-7)
                p_old /= np.sum(p_old)
            old_lp[b, :lc] = np.log(p_old).astype(np.float32)

    adv_td = (
        np.asarray(adv_vals, dtype=np.float32)
        if adv_vals is not None
        else rng.normal(0.0, 0.8, size=(b_sz,)).astype(np.float32)
    )
    batch = {
        "tokens_bf16": jnp.asarray(tok, dtype=jnp.bfloat16),
        "events_u32": jnp.asarray(ev),
        "event_lens": jnp.asarray(el),
        "desc_bk": jnp.asarray(desc_bk),
        "legal_counts": jnp.asarray(lcs),
        "chosen_local": jnp.asarray(chosen),
        "old_logp": jnp.asarray(old_lp),
        "ema_logp": jnp.asarray(old_lp),
        "q_priv": jnp.asarray(q_priv),
        "adv_td": jnp.asarray(adv_td),
        "hero_mask": jnp.asarray(hero),
        "rank4_soft_tgt": jnp.full((b_sz, 4, 4), 0.25, dtype=jnp.float32),
        "hlgauss_tgt": jnp.zeros((b_sz,), dtype=jnp.float32),
        "hlgauss_mask": jnp.ones((b_sz,), dtype=jnp.float32),
        "b1_target_u8": jnp.ones((b_sz, 4, 37), dtype=jnp.uint8),
        "b2_wait_u64": jnp.zeros((b_sz, 3, 2), dtype=jnp.uint32),
        "b2_danger_u64": jnp.zeros((b_sz, 3, 2), dtype=jnp.uint32),
        "alpha_q": jnp.float32(alpha_q),
        "ent_scale": jnp.float32(0.0),
        "skip_actor_value_head": True,
    }
    return batch, cur_logits, cur_lp_chosen


def _dense_to_ragged(batch: dict[str, Any]) -> dict[str, Any]:
    desc_bk = np.asarray(batch["desc_bk"])
    lcs = np.asarray(batch["legal_counts"], dtype=np.int32)
    ch_local = np.asarray(batch["chosen_local"], dtype=np.int32)
    old_bk = np.asarray(batch["old_logp"])
    ema_bk = np.asarray(batch["ema_logp"])
    q_bk = np.asarray(batch["q_priv"])
    b_sz = int(lcs.shape[0])
    total_cands = max(1, int(np.sum(lcs)))
    tc_pad = total_cands + 4

    desc_i8 = np.full((tc_pad, 16), -1, dtype=np.int8)
    gid = np.full((tc_pad,), b_sz, dtype=np.int32)
    old_flat = np.full((tc_pad,), -1.0e30, dtype=np.float32)
    ema_flat = np.full((tc_pad,), -1.0e30, dtype=np.float32)
    q_flat = np.zeros((tc_pad,), dtype=np.float32)
    ch_flat = np.zeros((b_sz,), dtype=np.int32)

    cur = 0
    for b in range(b_sz):
        lc = int(lcs[b])
        if lc > 0:
            desc_i8[cur : cur + lc] = desc_bk[b, :lc]
            gid[cur : cur + lc] = b
            old_flat[cur : cur + lc] = old_bk[b, :lc]
            ema_flat[cur : cur + lc] = ema_bk[b, :lc]
            q_flat[cur : cur + lc] = q_bk[b, :lc]
            ch_flat[b] = cur + int(ch_local[b])
            cur += lc
    rag = dict(batch)
    rag.pop("desc_bk")
    rag.pop("chosen_local")
    rag["desc_i8"] = jnp.asarray(desc_i8)
    rag["cand_game_id"] = jnp.asarray(gid)
    rag["chosen_flat"] = jnp.asarray(ch_flat)
    rag["old_logp"] = jnp.asarray(old_flat)
    rag["ema_logp"] = jnp.asarray(ema_flat)
    rag["q_priv"] = jnp.asarray(q_flat)
    return rag


def test_config_and_cli_defaults_and_validation() -> None:
    """Verify exact Stage-1 V72RlConfig defaults, validation, and train_tpu_v72 CLI parsing."""
    cfg = V72RlConfig()
    assert cfg.gae_lambda_critic == 1.0
    assert cfg.cispo_weight == 0.0
    assert cfg.cispo_eps_lo == -1.0
    assert cfg.cispo_eps_hi == -1.0
    assert cfg.nap_every == 0
    assert cfg.nap_target == "actor"
    assert cfg.nap_shrink_beta == 0.0
    assert cfg.nap_start_gen == 0

    _assert_raises_ve(V72RlConfig, gae_lambda_critic=1.1, match="gae_lambda_critic")
    _assert_raises_ve(V72RlConfig, cispo_weight=-0.1, match="cispo_weight")
    _assert_raises_ve(V72RlConfig, cispo_eps_lo=0.0, match="cispo_eps_lo")
    _assert_raises_ve(V72RlConfig, cispo_eps_lo=1.0, match="cispo_eps_lo")
    _assert_raises_ve(V72RlConfig, cispo_weight=0.5, use_hbspo=True, match="use_hbspo")
    _assert_raises_ve(V72RlConfig, nap_every=-1, match="nap_every")
    _assert_raises_ve(V72RlConfig, nap_target="unknown", match="nap_target")
    _assert_raises_ve(V72RlConfig, nap_shrink_beta=1.0, match="nap_shrink_beta")
    _assert_raises_ve(V72RlConfig, nap_start_gen=-2, match="nap_start_gen")
    _assert_raises_ve(V72RlConfig, nap_every=1, enable_hyperball=True, match="enable_hyperball")
    _assert_raises_ve(
        V72RlConfig, nap_every=1, actor_gpa_mu_x=0.98, actor_gpa_mu_y=0.65, match="Smooth GPA"
    )

    mod = _load_train_tpu_v72_module()
    base_argv = ["--tables-dir", "/tmp/t", "--out-dir", "/tmp/o"]
    a_def = mod.parse_args(base_argv)
    assert a_def.gae_lambda_critic == 1.0
    assert a_def.cispo_weight == 0.0
    assert a_def.cispo_eps_lo == -1.0
    assert a_def.cispo_eps_hi == -1.0
    assert a_def.nap_every == 0
    assert a_def.nap_target == "actor"
    assert a_def.nap_shrink_beta == 0.0
    assert a_def.nap_start_gen == 0

    a_custom = mod.parse_args(
        base_argv
        + [
            "--gae-lambda-critic",
            "0.95",
            "--cispo-weight",
            "0.5",
            "--cispo-eps-lo",
            "0.15",
            "--cispo-eps-hi",
            "0.25",
            "--nap-every",
            "16",
            "--nap-target",
            "both",
            "--nap-shrink-beta",
            "0.05",
            "--nap-start-gen",
            "32",
        ]
    )
    assert a_custom.gae_lambda_critic == 0.95
    assert a_custom.cispo_weight == 0.5
    assert a_custom.cispo_eps_lo == 0.15
    assert a_custom.cispo_eps_hi == 0.25
    assert a_custom.nap_every == 16
    assert a_custom.nap_target == "both"
    assert a_custom.nap_shrink_beta == 0.05
    assert a_custom.nap_start_gen == 32

    _assert_raises_ve(
        mod.parse_args, base_argv + ["--cispo-weight", "1.0", "--use-hbspo"], match="use-hbspo"
    )
    _assert_raises_ve(
        mod.parse_args,
        base_argv + ["--nap-every", "4", "--enable-hyperball"],
        match="enable-hyperball",
    )


def test_cispo_default_off_parity_gradient_identity_and_dr() -> None:
    """Verify bit-exact cispo_weight=0 parity, nonzero clipped-ratio CISPO grad, blend & DR."""
    cfg = _tiny_actor_cfg()
    params = init_model_params(cfg, seed=13401)

    rl_base = V72RlConfig(
        clip_lo=0.20,
        clip_hi=0.28,
        dual_clip=2.0,
        kl_ema_beta=0.0,
        kl_old_beta=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        rank4_weight=0.0,
        hlgauss_weight=0.0,
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        dr_control_variate=False,
    )

    # 1. All-clipped large-ratio batch (r=2.0 > 1.28 with adv > 0, and r=0.5 < 0.80 with adv < 0)
    # plus inactive lc=1 and hero=False rows and -inf padded invalid old_logp.
    ratios_clip = [2.0, 1.9, 0.5, 0.45, 2.0, 2.0]
    advs_clip = [1.5, 0.8, -1.2, -0.9, 2.0, 1.0]
    batch_clip, _, _ = _make_dense_batch(
        params,
        cfg,
        b_sz=6,
        seed=13402,
        lc_vals=[4, 5, 4, 4, 4, 1],
        hero_vals=[True, True, True, True, False, True],
        target_ratios=ratios_clip,
        adv_vals=advs_clip,
        alpha_q=0.0,
        poison_invalid_old_lp=True,
    )

    # Bit-exact default-off parity: cispo_weight=0.0 with explicit eps still does zero CISPO work.
    rl_off_explicit = V72RlConfig(
        **{**rl_base.__dict__, "cispo_weight": 0.0, "cispo_eps_lo": 0.10, "cispo_eps_hi": 0.10}
    )
    (l0, aux0), g0 = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_base, **batch_clip), has_aux=True
    )(params)
    (l0b, aux0b), g0b = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_off_explicit, **batch_clip), has_aux=True
    )(params)
    assert bool(jnp.array_equal(l0, l0b))
    for k in aux0:
        assert bool(jnp.array_equal(aux0[k], aux0b[k])), f"aux mismatch on {k}"
    for k in params:
        assert bool(jnp.array_equal(g0[k], g0b[k])), f"grad mismatch on {k}"

    # Under standard PPO (dual_clip=0.0 so negative-adv rows stay clipped at 1-eps_lo without
    # triggering dual clip floor), EVERY active row is clipped -> exact 0.0 policy gradient!
    rl_ppo_nocap = V72RlConfig(**{**rl_base.__dict__, "dual_clip": 0.0})
    rl_cispo_full = V72RlConfig(**{**rl_ppo_nocap.__dict__, "cispo_weight": 1.0})
    rl_cispo_half = V72RlConfig(**{**rl_ppo_nocap.__dict__, "cispo_weight": 0.5})
    rl_cispo_blend = V72RlConfig(**{**rl_ppo_nocap.__dict__, "cispo_weight": 0.35})

    (l_ppo, _aux_ppo), g_ppo = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_ppo_nocap, **batch_clip), has_aux=True
    )(params)
    (l_cis, aux_cis), g_cis = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_cispo_full, **batch_clip), has_aux=True
    )(params)
    (l_half, _), g_half = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_cispo_half, **batch_clip), has_aux=True
    )(params)
    (l_bld, _), g_bld = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_cispo_blend, **batch_clip), has_aux=True
    )(params)

    max_ppo_grad = max(float(jnp.max(jnp.abs(v))) for v in g_ppo.values())
    max_cis_grad = max(float(jnp.max(jnp.abs(v))) for v in g_cis.values())
    assert max_ppo_grad == 0.0
    assert max_cis_grad > 1.0e-3
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in g_cis.values())
    assert float(aux_cis["dual_clip_frac"]) == 0.0
    assert abs(float(l_half) - (0.5 * float(l_ppo) + 0.5 * float(l_cis))) < 1.0e-6
    assert abs(float(l_bld) - (0.65 * float(l_ppo) + 0.35 * float(l_cis))) < 1.0e-6
    for k in params:
        # Power-of-two weight 0.5 shifts only BF16 exponent -> exact <1e-6 gradient identity.
        assert float(jnp.max(jnp.abs(g_half[k] - (0.5 * g_ppo[k] + 0.5 * g_cis[k])))) < 1.0e-6
        expected_g = 0.65 * g_ppo[k] + 0.35 * g_cis[k]
        l2_exp = float(jnp.linalg.norm(expected_g))
        if l2_exp > 1.0e-7:
            assert float(jnp.linalg.norm(g_bld[k] - expected_g)) / l2_exp < 1.5e-2
        else:
            assert float(jnp.max(jnp.abs(g_bld[k] - expected_g))) < 1.0e-6

    # Exact CISPO gradient identity vs analytic stop_gradient(clip(r, r_lo, r_hi)) * logp * adv
    # directly through scorer.w_out.
    def _ref_cispo_loss(p: dict[str, jax.Array]) -> jax.Array:
        out_f = forward_model(
            p,
            cfg,
            batch_clip["tokens_bf16"],
            events_u32=batch_clip["events_u32"],
            event_lens=batch_clip["event_lens"],
            desc_bk=batch_clip["desc_bk"],
            legal_counts=batch_clip["legal_counts"],
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
        )
        assert out_f.action_logits is not None
        lcs = batch_clip["legal_counts"].astype(jnp.int32)
        valid = jnp.arange(32, dtype=jnp.int32)[None, :] < lcs[:, None]
        lp = jnp.where(valid, jax.nn.log_softmax(jnp.where(valid, out_f.action_logits, -1e30)), 0.0)
        ch_m = jnp.arange(32, dtype=jnp.int32)[None, :] == batch_clip["chosen_local"][:, None]
        ch_lp = jnp.sum(jnp.where(ch_m & valid, lp, 0.0), axis=-1)
        ch_old = jnp.sum(
            jnp.where(ch_m & valid, jnp.where(valid, batch_clip["old_logp"], 0.0), 0.0), axis=-1
        )
        r = jnp.exp(jnp.clip(ch_lp - ch_old, -20.0, 20.0))
        act = (lcs >= 2) & batch_clip["hero_mask"]
        adv = batch_clip["adv_td"]
        w_is = jax.lax.stop_gradient(jnp.clip(r, 1.0 - 0.20, 1.0 + 0.28))
        return -jnp.sum(jnp.where(act, w_is * ch_lp * adv, 0.0)) / jnp.sum(act.astype(jnp.float32))

    g_ref = jax.grad(_ref_cispo_loss)(params)
    for k in params:
        assert float(jnp.max(jnp.abs(g_cis[k] - g_ref[k]))) < 1.0e-5, f"CISPO grad drift on {k}"

    # Value-alignment check: at r == 1.0, loss_pg with cispo_weight=1.0 equals PPO loss_pg.
    batch_onpol, _, _ = _make_dense_batch(
        params, cfg, b_sz=4, seed=13403, lc_vals=[4, 4, 4, 4], target_ratios=None
    )
    _, aux_on_ppo = actor_minibatch_loss(params, cfg, rl_ppo_nocap, **batch_onpol)
    _, aux_on_cis = actor_minibatch_loss(params, cfg, rl_cispo_full, **batch_onpol)
    assert abs(float(aux_on_ppo["loss_pg"]) - float(aux_on_cis["loss_pg"])) < 1.0e-6

    # Explicit cispo_eps_lo / cispo_eps_hi override clip_lo / clip_hi.
    rl_cispo_tight = V72RlConfig(
        **{**rl_cispo_full.__dict__, "cispo_eps_lo": 0.05, "cispo_eps_hi": 0.05}
    )
    (_, aux_tight), g_tight = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_cispo_tight, **batch_clip), has_aux=True
    )(params)
    assert float(jnp.max(jnp.abs(g_tight["scorer.w_out"] - g_cis["scorer.w_out"]))) > 1.0e-4
    assert abs(float(aux_tight["clip_frac"]) - 1.0) < 1.0e-6

    # Dense [B, 32] vs Ragged [TC] parity with DR control variate active (alpha_q=0.5).
    batch_dr, _, _ = _make_dense_batch(
        params,
        cfg,
        b_sz=6,
        seed=13404,
        lc_vals=[4, 5, 3, 4, 5, 1],
        hero_vals=[True, True, True, True, False, True],
        target_ratios=[1.5, 0.7, 1.05, 0.95, 1.8, 1.0],
        adv_vals=[1.0, -0.8, 0.5, -0.4, 2.0, 0.3],
        alpha_q=0.5,
    )
    rag_dr = _dense_to_ragged(batch_dr)
    rl_dr_cispo = V72RlConfig(
        **{
            **rl_ppo_nocap.__dict__,
            "dr_control_variate": True,
            "use_q_boost": True,
            "alpha_q_start": 0.5,
            "alpha_q_end": 0.5,
            "cispo_weight": 0.6,
        }
    )
    (ld, ad), gd = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_dr_cispo, **batch_dr), has_aux=True
    )(params)
    (lr, ar), gr = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_dr_cispo, **rag_dr), has_aux=True
    )(params)
    assert abs(float(ld) - float(lr)) < 1.0e-5
    for k in ("clip_frac", "clip_frac_low", "clip_frac_high", "loss_pg"):
        assert abs(float(ad[k]) - float(ar[k])) < 1.0e-6
    for k in params:
        assert float(jnp.max(jnp.abs(gd[k] - gr[k]))) < 1.0e-5


def test_split_clip_frac_low_and_high_telemetry_consistency() -> None:
    """Verify signed PPO/DAPO vs unsigned CISPO split clip_frac_low / clip_frac_high telemetry."""
    cfg = _tiny_actor_cfg()
    params = init_model_params(cfg, seed=13405)
    # 5 active rows covering all 4 ratio-vs-adv quadrants + 1 unclipped row, plus 1 inactive row.
    # clip_lo=0.20 (r_lo=0.80), clip_hi=0.28 (r_hi=1.28):
    # row 0: r=0.60 (<0.80), adv=-1.0  -> PPO low=True,  high=False | CISPO low=True,  high=False
    # row 1: r=0.60 (<0.80), adv=+1.0  -> PPO low=False, high=False | CISPO low=True,  high=False
    # row 2: r=1.60 (>1.28), adv=+1.0  -> PPO low=False, high=True  | CISPO low=False, high=True
    # row 3: r=1.60 (>1.28), adv=-1.0  -> PPO low=False, high=False | CISPO low=False, high=True
    # row 4: r=1.00 (in),    adv=+1.0  -> PPO low=False, high=False | CISPO low=False, high=False
    # row 5: hero=False (ignored despite r=2.0)
    batch, _, _ = _make_dense_batch(
        params,
        cfg,
        b_sz=6,
        seed=13406,
        lc_vals=[4, 4, 4, 4, 4, 4],
        hero_vals=[True, True, True, True, True, False],
        target_ratios=[0.60, 0.60, 1.60, 1.60, 1.00, 2.00],
        adv_vals=[-1.0, 1.0, 1.0, -1.0, 1.0, 1.0],
    )
    rag = _dense_to_ragged(batch)
    rl_ppo = V72RlConfig(
        clip_lo=0.20,
        clip_hi=0.28,
        kl_ema_beta=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
    )
    rl_cispo = V72RlConfig(**{**rl_ppo.__dict__, "cispo_weight": 1.0})

    _, aux_ppo_d = actor_minibatch_loss(params, cfg, rl_ppo, **batch)
    _, aux_ppo_r = actor_minibatch_loss(params, cfg, rl_ppo, **rag)
    assert abs(float(aux_ppo_d["clip_frac"]) - 0.8) < 1.0e-6
    assert abs(float(aux_ppo_d["clip_frac_low"]) - 0.2) < 1.0e-6
    assert abs(float(aux_ppo_d["clip_frac_high"]) - 0.2) < 1.0e-6
    assert (
        float(aux_ppo_d["clip_frac_low"]) + float(aux_ppo_d["clip_frac_high"])
        <= float(aux_ppo_d["clip_frac"]) + 1.0e-6
    )
    for k in ("clip_frac", "clip_frac_low", "clip_frac_high"):
        assert abs(float(aux_ppo_d[k]) - float(aux_ppo_r[k])) < 1.0e-6

    _, aux_cis_d = actor_minibatch_loss(params, cfg, rl_cispo, **batch)
    _, aux_cis_r = actor_minibatch_loss(params, cfg, rl_cispo, **rag)
    assert abs(float(aux_cis_d["clip_frac"]) - 0.8) < 1.0e-6
    assert abs(float(aux_cis_d["clip_frac_low"]) - 0.4) < 1.0e-6
    assert abs(float(aux_cis_d["clip_frac_high"]) - 0.4) < 1.0e-6
    assert (
        abs(
            (float(aux_cis_d["clip_frac_low"]) + float(aux_cis_d["clip_frac_high"]))
            - float(aux_cis_d["clip_frac"])
        )
        < 1.0e-6
    )
    assert float(aux_cis_d["dual_clip_frac"]) == 0.0
    for k in ("clip_frac", "clip_frac_low", "clip_frac_high"):
        assert abs(float(aux_cis_d[k]) - float(aux_cis_r[k])) < 1.0e-6

    agg = _aggregate_actor_aux_host(
        [
            {"clip_frac": 0.8, "clip_frac_low": 0.2, "clip_frac_high": 0.4},
            {"clip_frac": 0.4, "clip_frac_low": 0.0, "clip_frac_high": 0.2},
        ],
        ppo_epochs=1,
        num_minibatches=2,
    )
    assert abs(agg["clip_frac_low"] - 0.1) < 1.0e-6
    assert abs(agg["clip_frac_high"] - 0.3) < 1.0e-6


def test_nap_readout_keys_exclude_prefixes_and_trainer_state_roundtrip() -> None:
    """Verify w_q_rank4* readout classification, exclude_prefixes under shrink_beta>0 & trainer hook."""
    for rk in ("w_q_rank4", "w_q_rank4_opp", "w_q_pub_rank4"):
        assert rk in DEFAULT_READOUT_KEYS

    rng = np.random.default_rng(13407)
    init_p = {
        "layers.0.w_qgkv": jnp.asarray(rng.normal(0.0, 0.2, (64, 32)), dtype=jnp.float32),
        "scorer.w_glob": jnp.asarray(rng.normal(0.0, 0.2, (32, 32)), dtype=jnp.float32),
        "scorer.w_out": jnp.asarray(rng.normal(0.0, 0.25, (32,)), dtype=jnp.float32),
        "scorer.w_q_rank4": jnp.asarray(rng.normal(0.0, 0.25, (4, 32)), dtype=jnp.float32),
        "scorer.w_q_rank4_opp": jnp.asarray(rng.normal(0.0, 0.25, (12, 32)), dtype=jnp.float32),
        "scorer.w_q_pub_rank4": jnp.asarray(rng.normal(0.0, 0.25, (4, 32)), dtype=jnp.float32),
        "critic.w_in": jnp.asarray(rng.normal(0.0, 0.2, (32, 32)), dtype=jnp.float32),
        "critic.w_rank4": jnp.asarray(rng.normal(0.0, 0.2, (16, 32)), dtype=jnp.float32),
        "critic.w_hlgauss": jnp.asarray(rng.normal(0.0, 0.2, (21, 32)), dtype=jnp.float32),
        "belief.w_b1_seat": jnp.asarray(rng.normal(0.0, 0.2, (16, 32)), dtype=jnp.float32),
        "belief.w_b2_wait": jnp.asarray(rng.normal(0.0, 0.2, (3, 32)), dtype=jnp.float32),
        "belief.w_b2_danger": jnp.asarray(rng.normal(0.0, 0.2, (3, 32)), dtype=jnp.float32),
    }
    init_n = extract_frob_norms_jax(init_p)
    drifted = {k: v * 2.5 for k, v in init_p.items()}

    # readout_max_norm=None leaves ALL readout heads (including w_q_rank4*) untouched while
    # projecting 2D trunk weights back to exact init_norms.
    proj = apply_nap_and_readout_cap_jax(drifted, init_n, readout_max_norm=None)
    for k_ro in (
        "scorer.w_out",
        "scorer.w_q_rank4",
        "scorer.w_q_rank4_opp",
        "scorer.w_q_pub_rank4",
        "critic.w_rank4",
        "critic.w_hlgauss",
        "belief.w_b2_wait",
        "belief.w_b2_danger",
    ):
        assert bool(jnp.array_equal(proj[k_ro], drifted[k_ro])), f"readout altered: {k_ro}"
    for k_tr in ("layers.0.w_qgkv", "scorer.w_glob", "critic.w_in", "belief.w_b1_seat"):
        assert abs(float(safe_frob_norm_jax(proj[k_tr])) - float(init_n[k_tr])) < 1.0e-5

    # exclude_prefixes=("belief.", "critic.") prevents ANY perturbation even with shrink_beta > 0.
    proj_ex = apply_nap_and_readout_cap_jax(
        drifted,
        init_n,
        readout_max_norm=None,
        exclude_prefixes=("belief.", "critic."),
        shrink_beta=0.25,
        rng_key=jax.random.PRNGKey(134),
    )
    for k, v_d in drifted.items():
        if k.startswith(("belief.", "critic.")):
            assert bool(jnp.array_equal(proj_ex[k], v_d)), f"frozen leaf moved: {k}"
    assert (
        abs(
            float(safe_frob_norm_jax(proj_ex["layers.0.w_qgkv"])) - float(init_n["layers.0.w_qgkv"])
        )
        < 1.0e-5
    )
    assert not bool(jnp.allclose(proj_ex["layers.0.w_qgkv"], proj["layers.0.w_qgkv"]))

    # Passing "belief." / "critic." via exclude_key_substrings also guards frozen readouts.
    proj_sub = apply_nap_and_readout_cap_jax(
        drifted,
        init_n,
        readout_max_norm=None,
        exclude_key_substrings=("embed", "emb", "belief.", "critic."),
        shrink_beta=0.25,
        rng_key=jax.random.PRNGKey(134),
    )
    for k, v_d in drifted.items():
        if k.startswith(("belief.", "critic.")):
            assert bool(jnp.array_equal(proj_sub[k], v_d)), f"frozen sub leaf moved: {k}"

    # Verify trainer helper methods directly (donated JIT + frozen-head exclusion + norm roundtrip).
    stub: Any = Hydra3TpuTrainer.__new__(Hydra3TpuTrainer)
    stub.actor_cfg = _tiny_actor_cfg()
    stub.privq_cfg = V72ModelConfig(**{**stub.actor_cfg.__dict__, "is_priv_qcritic": True})
    stub.rl_cfg = V72RlConfig(
        nap_every=1,
        nap_target="actor",
        nap_shrink_beta=0.1,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
    )
    dev = jax.devices()[0]
    stub._sharding = jax.sharding.SingleDeviceSharding(dev)
    stub._actor_nap_init_norms = None
    stub._privq_nap_init_norms = None
    stub._nap_project_actor_fn = None
    stub._nap_project_privq_fn = None

    norms_d = Hydra3TpuTrainer._ensure_nap_init_norms(stub, None, init_p)
    stub._actor_nap_init_norms = norms_d
    exported = {k: float(v) for k, v in stub._actor_nap_init_norms.items()}
    stub._actor_nap_init_norms = None
    Hydra3TpuTrainer.set_nap_init_norms(stub, actor_norms=exported, force=True)
    assert stub._actor_nap_init_norms is not None
    assert all(abs(float(stub._actor_nap_init_norms[k]) - exported[k]) < 1.0e-6 for k in exported)

    nap_fn = Hydra3TpuTrainer._get_nap_project_fn(stub, is_privq=False)
    drifted_copy = {k: jnp.array(v, copy=True) for k, v in drifted.items()}
    out_tr = nap_fn(drifted_copy, stub._actor_nap_init_norms, jax.random.PRNGKey(9))
    for k, v_d in drifted.items():
        if k.startswith(("belief.", "critic.")):
            assert bool(jnp.array_equal(out_tr[k], v_d))
    assert (
        abs(float(safe_frob_norm_jax(out_tr["layers.0.w_qgkv"])) - float(init_n["layers.0.w_qgkv"]))
        < 1.0e-5
    )


def test_decoupled_gae_lambda_critic_and_pure_zerorl_safety_guards() -> None:
    """Verify gae_lambda_critic independence and all 3 Pure Zero-RL --from-scratch safety guards."""
    t_len, b_sz = 16, 4
    rng = np.random.default_rng(13408)
    actor_seat = jnp.asarray(
        np.tile(np.arange(4, dtype=np.int32)[:, None], (t_len // 4, b_sz))[:t_len, :b_sz]
    )
    rewards4 = jnp.asarray(rng.normal(0.0, 0.2, (t_len, b_sz, 4)), dtype=jnp.float32)
    ds4_pts = jnp.zeros((t_len, b_sz, 4), dtype=jnp.float32)
    term_done = jnp.zeros((t_len, b_sz), dtype=jnp.bool_).at[-1, :].set(True)
    kyoku_done = jnp.zeros((t_len, b_sz), dtype=jnp.bool_).at[7, :].set(True).at[-1, :].set(True)
    term_rk4 = jnp.tile(jnp.asarray([0, 1, 2, 3], dtype=jnp.int32)[None, None, :], (t_len, b_sz, 1))
    v_exp = jnp.asarray(rng.normal(0.0, 0.5, (t_len, b_sz)), dtype=jnp.float32)
    q_ch = v_exp + jnp.asarray(rng.normal(0.0, 0.1, (t_len, b_sz)), dtype=jnp.float32)
    boot_rp = jnp.full((b_sz, 4, 4), 0.25, dtype=jnp.float32)
    u4 = jnp.asarray([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32)

    out_c1 = compute_semimdp_gae(
        actor_seat=actor_seat,
        rewards4=rewards4,
        ds4_pts=ds4_pts,
        term_done=term_done,
        kyoku_done=kyoku_done,
        term_rank4_abs=term_rk4,
        v_exp=v_exp,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.95,
        gae_lambda_critic=1.0,
        use_q_boost=False,
    )
    out_c05 = compute_semimdp_gae(
        actor_seat=actor_seat,
        rewards4=rewards4,
        ds4_pts=ds4_pts,
        term_done=term_done,
        kyoku_done=kyoku_done,
        term_rank4_abs=term_rk4,
        v_exp=v_exp,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.95,
        gae_lambda_critic=0.5,
        use_q_boost=False,
    )
    assert bool(jnp.array_equal(out_c1.adv_td, out_c05.adv_td))
    assert float(jnp.max(jnp.abs(out_c1.returns - out_c05.returns))) > 1.0e-2

    mod = _load_train_tpu_v72_module()

    # Guard (a): "none" / "null" (case-insensitive) optional ckpt normalization.
    for raw in ("", "  ", "none", "None", "NONE", "null", "NULL", " Null "):
        assert mod._normalize_optional_ckpt_path(raw) == ""
    assert mod._normalize_optional_ckpt_path("/tmp/actor.safetensors") == "/tmp/actor.safetensors"

    parsed = mod.parse_args(
        [
            "--tables-dir",
            "/tmp/t",
            "--out-dir",
            "/tmp/o",
            "--init-actor",
            "NONE",
            "--init-privq",
            "null",
            "--init-actor-ema",
            "None",
            "--init-privq-ema",
            "NULL",
            "--init-eval-ema",
            "none",
            "--kl-ref-ckpt",
            "Null",
            "--eval-ref-ckpt",
            "none",
        ]
    )
    for attr in (
        "init_actor",
        "init_privq",
        "init_actor_ema",
        "init_privq_ema",
        "init_eval_ema",
        "kl_ref_ckpt",
        "eval_ref_ckpt",
    ):
        assert getattr(parsed, attr) == "", f"{attr} was not normalized: {getattr(parsed, attr)!r}"

    # Guard (b): entropy_explosion ceiling 2.80 ONLY when from_scratch and g < 64.
    def _rules(m: dict[str, Any]) -> set[tuple[str, str]]:
        return {(a["level"], a["rule"]) for a in mod._check_alerts(m)}

    m_ent_265_s1 = {"gen": 1, "from_scratch": True, "actor_stepped": 1.0, "actor/entropy": 2.65}
    m_ent_265_s63 = {"gen": 63, "from_scratch": True, "actor_stepped": 1.0, "actor/entropy": 2.65}
    m_ent_285_s63 = {"gen": 63, "from_scratch": True, "actor_stepped": 1.0, "actor/entropy": 2.85}
    m_ent_265_s64 = {"gen": 64, "from_scratch": True, "actor_stepped": 1.0, "actor/entropy": 2.65}
    m_ent_265_bc = {"gen": 1, "from_scratch": False, "actor_stepped": 1.0, "actor/entropy": 2.65}
    assert ("RED", "entropy_explosion") not in _rules(m_ent_265_s1)
    assert ("RED", "entropy_explosion") not in _rules(m_ent_265_s63)
    assert ("RED", "entropy_explosion") in _rules(m_ent_285_s63)
    assert ("RED", "entropy_explosion") in _rules(m_ent_265_s64)
    assert ("RED", "entropy_explosion") in _rules(m_ent_265_bc)

    # Guard (c): critic_divergence starts at g >= 100 ONLY when from_scratch (else g >= 50).
    m_cd_s50 = {"gen": 50, "from_scratch": True, "critic/q_act_rk4_ce": 1.50}
    m_cd_s99 = {"gen": 99, "from_scratch": True, "critic/q_act_rk4_ce": 1.50}
    m_cd_s100 = {"gen": 100, "from_scratch": True, "critic/q_act_rk4_ce": 1.50}
    m_cd_bc50 = {"gen": 50, "from_scratch": False, "critic/q_act_rk4_ce": 1.50}
    assert ("RED", "critic_divergence") not in _rules(m_cd_s50)
    assert ("RED", "critic_divergence") not in _rules(m_cd_s99)
    assert ("RED", "critic_divergence") in _rules(m_cd_s100)
    assert ("RED", "critic_divergence") in _rules(m_cd_bc50)
    assert math.isfinite(float(out_c1.adv_td[0, 0]))


def test_wave135c_hostile_audit_regressions() -> None:
    """Regression suite for all 4 Wave-135C hostile-audit defects (1 CRITICAL, 1 MAJOR, 2 MINOR)."""
    cfg = _tiny_actor_cfg()
    params = init_model_params(cfg, seed=13501)

    # Defect 1a (CRITICAL): valid_bk == True non-chosen slot with old_logp == -inf under BOTH
    # Pure-V (alpha_q=0.0) and DR (alpha_q=0.5), dense [B, 32] & ragged [TC], with cispo_weight=1.0.
    for alpha_q_val in (0.0, 0.5):
        batch_inf, _, _ = _make_dense_batch(
            params,
            cfg,
            b_sz=4,
            seed=13502,
            lc_vals=[4, 5, 4, 3],
            hero_vals=[True, True, True, True],
            target_ratios=[1.4, 0.7, 1.8, 0.9],
            adv_vals=[1.2, -0.9, 0.6, -0.5],
            alpha_q=alpha_q_val,
        )
        old_inf_np = np.array(batch_inf["old_logp"], dtype=np.float32, copy=True)
        ch_np = np.asarray(batch_inf["chosen_local"], dtype=np.int32)
        for b in range(4):
            non_ch = (int(ch_np[b]) + 1) % int(batch_inf["legal_counts"][b])
            old_inf_np[b, non_ch] = -np.inf
        batch_inf["old_logp"] = jnp.asarray(old_inf_np)
        batch_inf["ema_logp"] = jnp.asarray(old_inf_np)
        rag_inf = _dense_to_ragged(batch_inf)

        rl_inf = V72RlConfig(
            clip_lo=0.20,
            clip_hi=0.28,
            cispo_weight=1.0,
            kl_ema_beta=0.0,
            kl_old_beta=0.0,
            b1_weight=0.0,
            b2_weight=0.0,
            rank4_weight=0.0,
            hlgauss_weight=0.0,
            use_q_boost=alpha_q_val > 0.0,
            alpha_q_start=alpha_q_val,
            alpha_q_end=alpha_q_val,
            dr_control_variate=alpha_q_val > 0.0,
        )
        (ld, ad), gd = jax.value_and_grad(
            lambda p, r=rl_inf, b=batch_inf: actor_minibatch_loss(p, cfg, r, **b), has_aux=True
        )(params)
        (lr, ar), gr = jax.value_and_grad(
            lambda p, r=rl_inf, b=rag_inf: actor_minibatch_loss(p, cfg, r, **b), has_aux=True
        )(params)
        assert bool(jnp.isfinite(ld)) and bool(jnp.isfinite(lr))
        assert abs(float(ld) - float(lr)) < 1.0e-5
        assert all(not bool(jnp.isnan(v)) for v in ad.values())
        assert all(not bool(jnp.isnan(v)) for v in ar.values())
        for k_fin in (
            "loss_total",
            "loss_pg",
            "clip_frac",
            "clip_frac_low",
            "clip_frac_high",
            "dual_clip_frac",
            "ratio_dev_mean",
        ):
            assert bool(jnp.isfinite(ad[k_fin])) and bool(jnp.isfinite(ar[k_fin]))
        assert all(bool(jnp.all(jnp.isfinite(v))) for v in gd.values())
        assert all(bool(jnp.all(jnp.isfinite(v))) for v in gr.values())
        for k in params:
            assert float(jnp.max(jnp.abs(gd[k] - gr[k]))) < 1.0e-5

    # Defect 1b (CRITICAL): hero_mask == False inactive row with old_logp[b, chosen] == -inf,
    # adv_td[b] == 0.0, opd_lambda == 0.25, cispo_weight == 1.0 (covers main loss & _pg_logits_loss).
    batch_opd, _, _ = _make_dense_batch(
        params,
        cfg,
        b_sz=4,
        seed=13503,
        lc_vals=[4, 4, 4, 4],
        hero_vals=[True, True, True, False],
        target_ratios=[1.5, 0.7, 1.1, 1.0],
        adv_vals=[1.0, -0.8, 0.5, 0.0],
        alpha_q=0.0,
    )
    old_opd_np = np.array(batch_opd["old_logp"], dtype=np.float32, copy=True)
    ch_inact = int(batch_opd["chosen_local"][3])
    old_opd_np[3, ch_inact] = -np.inf
    batch_opd["old_logp"] = jnp.asarray(old_opd_np)
    batch_opd["ema_logp"] = jnp.asarray(old_opd_np)
    sigma_star = np.zeros((4, 32), dtype=np.float32)
    sigma_star[:, :4] = 0.25
    rl_opd = V72RlConfig(
        clip_lo=0.20,
        clip_hi=0.28,
        cispo_weight=1.0,
        opd_lambda=0.25,
        opd_loss_scale=0.04,
        kl_ema_beta=0.0,
        kl_old_beta=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        rank4_weight=0.0,
        hlgauss_weight=0.0,
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        dr_control_variate=False,
    )
    (l_opd, aux_opd), g_opd = jax.value_and_grad(
        lambda p: actor_minibatch_loss(
            p,
            cfg,
            rl_opd,
            opd_sigma_star=jnp.asarray(sigma_star),
            opd_hard_mask=jnp.asarray([True, True, False, True]),
            **batch_opd,
        ),
        has_aux=True,
    )(params)
    assert bool(jnp.isfinite(l_opd))
    assert all(bool(jnp.isfinite(v)) for v in aux_opd.values())
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in g_opd.values())
    assert float(aux_opd["opd_g_pg_sq"]) > 0.0

    # Defect 2 (MAJOR): enable_s3_equiv=True, b1_weight>0, nap_shrink_beta=0.25 preserves BOTH
    # exact S3-tying AND exact Frobenius norm on belief.w_b1_red5.
    rng = np.random.default_rng(13504)
    r_dim, w_dim = 16, 32
    base_slice = rng.normal(0.0, 0.2, (r_dim, w_dim)).astype(np.float32)
    s3_red5 = np.concatenate([base_slice, base_slice, base_slice], axis=0)
    s3_init_p = {
        "layers.0.w_qgkv": jnp.asarray(rng.normal(0.0, 0.2, (64, w_dim)), dtype=jnp.float32),
        "belief.w_b1_red5": jnp.asarray(s3_red5, dtype=jnp.float32),
    }
    s3_init_n = extract_frob_norms_jax(s3_init_p)
    s3_drifted = {k: v * 2.2 for k, v in s3_init_p.items()}

    dev = jax.devices()[0]
    stub_s3: Any = Hydra3TpuTrainer.__new__(Hydra3TpuTrainer)
    stub_s3.actor_cfg = V72ModelConfig(**{**cfg.__dict__, "enable_s3_equiv": True})
    stub_s3.privq_cfg = V72ModelConfig(
        **{**cfg.__dict__, "is_priv_qcritic": True, "enable_s3_equiv": True}
    )
    stub_s3.rl_cfg = V72RlConfig(
        nap_every=1,
        nap_target="actor",
        nap_shrink_beta=0.25,
        b1_weight=0.10,
        b2_weight=0.0,
        skip_actor_value_head=True,
    )
    stub_s3._sharding = jax.sharding.SingleDeviceSharding(dev)
    stub_s3._nap_project_actor_fn = None
    stub_s3._nap_project_privq_fn = None

    nap_s3_fn = Hydra3TpuTrainer._get_nap_project_fn(stub_s3, is_privq=False)
    out_s3 = nap_s3_fn(
        {k: jnp.array(v, copy=True) for k, v in s3_drifted.items()},
        s3_init_n,
        jax.random.PRNGKey(135),
    )
    w_r5 = out_s3["belief.w_b1_red5"]
    ratio_r5 = float(safe_frob_norm_jax(w_r5)) / float(s3_init_n["belief.w_b1_red5"])
    assert abs(ratio_r5 - 1.0) < 1.0e-5, f"belief.w_b1_red5 norm ratio drifted: {ratio_r5}"
    sl0, sl1, sl2 = w_r5[0:r_dim], w_r5[r_dim : 2 * r_dim], w_r5[2 * r_dim : 3 * r_dim]
    assert bool(jnp.array_equal(sl0, sl1)) and bool(jnp.array_equal(sl0, sl2))

    # Defect 3 (MINOR): verify stage_gen modulo cadence in trainer.py (not global gen modulo).
    trainer_src = (_TPU_ROOT / "hydra3_tpu" / "trainer.py").read_text(encoding="utf-8")
    assert "(stage_gen % rl_cfg.nap_every == 0)" in trainer_src
    assert "(gen % rl_cfg.nap_every == 0)" not in trainer_src

    # Defect 4 (MINOR): Pure-V PrivQ excludes dead scorer.* leaves under nap_shrink_beta > 0.
    privq_init_p = {
        "layers.0.w_qgkv": jnp.asarray(rng.normal(0.0, 0.2, (64, w_dim)), dtype=jnp.float32),
        "critic.w_in": jnp.asarray(rng.normal(0.0, 0.2, (w_dim, w_dim)), dtype=jnp.float32),
        "scorer.w_glob": jnp.asarray(rng.normal(0.0, 0.2, (w_dim, w_dim)), dtype=jnp.float32),
        "scorer.w_out": jnp.asarray(rng.normal(0.0, 0.25, (w_dim,)), dtype=jnp.float32),
        "scorer.w_q_rank4": jnp.asarray(rng.normal(0.0, 0.25, (4, w_dim)), dtype=jnp.float32),
    }
    privq_init_n = extract_frob_norms_jax(privq_init_p)
    privq_drifted = {k: v * 2.0 for k, v in privq_init_p.items()}
    stub_pq: Any = Hydra3TpuTrainer.__new__(Hydra3TpuTrainer)
    stub_pq.actor_cfg = cfg
    stub_pq.privq_cfg = V72ModelConfig(**{**cfg.__dict__, "is_priv_qcritic": True})
    stub_pq.rl_cfg = V72RlConfig(
        nap_every=1,
        nap_target="critic",
        nap_shrink_beta=0.25,
        use_q_boost=False,
        q_rk4_weight=0.0,
        q_mse_weight=0.0,
    )
    stub_pq._sharding = jax.sharding.SingleDeviceSharding(dev)
    stub_pq._nap_project_actor_fn = None
    stub_pq._nap_project_privq_fn = None

    nap_pq_fn = Hydra3TpuTrainer._get_nap_project_fn(stub_pq, is_privq=True)
    out_pq = nap_pq_fn(
        {k: jnp.array(v, copy=True) for k, v in privq_drifted.items()},
        privq_init_n,
        jax.random.PRNGKey(270),
    )
    for k, v_d in privq_drifted.items():
        if k.startswith("scorer."):
            assert bool(jnp.array_equal(out_pq[k], v_d)), f"dead PrivQ leaf moved: {k}"
    assert (
        abs(
            float(safe_frob_norm_jax(out_pq["layers.0.w_qgkv"]))
            - float(privq_init_n["layers.0.w_qgkv"])
        )
        < 1.0e-5
    )
    assert (
        abs(float(safe_frob_norm_jax(out_pq["critic.w_in"])) - float(privq_init_n["critic.w_in"]))
        < 1.0e-5
    )


def test_singular_clip_default_off_5m_clean_kappa_and_trainer_hook() -> None:
    """Verify SingularClip default-off validation, 5m_clean 35-matrix kappa<=4.0, and trainer hook."""
    # 1. Config & CLI defaults and validation.
    cfg_def = V72RlConfig()
    assert cfg_def.singular_clip_every == 0
    assert cfg_def.singular_clip_cmax == 2.0
    _assert_raises_ve(V72RlConfig, singular_clip_every=-1, match="singular_clip_every")
    _assert_raises_ve(V72RlConfig, singular_clip_cmax=0.99, match="singular_clip_cmax")
    _assert_raises_ve(
        V72RlConfig, singular_clip_every=64, enable_hyperball=True, match="enable_hyperball"
    )
    _assert_raises_ve(
        V72RlConfig,
        singular_clip_every=64,
        actor_gpa_mu_x=0.98,
        actor_gpa_mu_y=0.65,
        match="Smooth GPA",
    )

    mod = _load_train_tpu_v72_module()
    base_argv = ["--tables-dir", "/tmp/t", "--out-dir", "/tmp/o"]
    a_def = mod.parse_args(base_argv)
    assert a_def.singular_clip_every == 0 and a_def.singular_clip_cmax == 2.0
    a_on = mod.parse_args(
        base_argv + ["--singular-clip-every", "64", "--singular-clip-cmax", "2.5"]
    )
    assert a_on.singular_clip_every == 64 and a_on.singular_clip_cmax == 2.5
    _assert_raises_ve(
        mod.parse_args,
        base_argv + ["--singular-clip-every", "64", "--enable-hyperball"],
        match="enable-hyperball",
    )

    # 2. Full 5m_clean Actor (102 tensors) anisotropic collapse -> all 35 projected 2D trunk
    # matrices satisfy kappa <= c_max^2 = 4.0 while readouts & excluded belief./critic. stay bit-identical.
    actor_5m_cfg = V72ModelConfig.from_preset("5m_clean", is_priv_qcritic=False)
    p_5m = init_model_params(actor_5m_cfg, seed=13601)
    assert len(p_5m) == 102
    # Add PrivQ readout keys + an exact zero 2D leaf + an extreme 1e20 matrix to cover all edge cases.
    rng = np.random.default_rng(13602)
    aniso_p: dict[str, jax.Array] = {}
    for k, v in p_5m.items():
        if v.ndim == 2:
            # Make every 2D leaf strongly ill-conditioned (rank-1 spike + tiny floor).
            u_col = jnp.asarray(rng.normal(0.0, 1.0, (v.shape[0], 1)), dtype=jnp.float32)
            v_row = jnp.asarray(rng.normal(0.0, 1.0, (1, v.shape[1])), dtype=jnp.float32)
            aniso_p[k] = (v.astype(jnp.float32) * 1.0e-3 + 5.0 * (u_col @ v_row)).astype(v.dtype)
        else:
            aniso_p[k] = v
    aniso_p["scorer.w_q_rank4"] = jnp.asarray(rng.normal(0.0, 5.0, (4, 256)), dtype=jnp.float32)
    aniso_p["scorer.w_q_rank4_opp"] = jnp.asarray(
        rng.normal(0.0, 5.0, (12, 256)), dtype=jnp.float32
    )
    aniso_p["scorer.w_q_pub_rank4"] = jnp.asarray(rng.normal(0.0, 5.0, (4, 256)), dtype=jnp.float32)
    aniso_p["scorer.w_zero_init"] = jnp.zeros((16, 16), dtype=jnp.float32)
    aniso_p["layers.0.w_huge"] = jnp.full((8, 8), 1.0e20, dtype=jnp.float32)

    clipped = apply_singular_clip_jax(
        aniso_p,
        c_max=2.0,
        exclude_prefixes=("belief.", "critic."),
    )
    n_projected_5m = 0
    for k, orig in aniso_p.items():
        out_v = clipped[k]
        assert out_v.dtype == orig.dtype and bool(jnp.all(jnp.isfinite(out_v)))
        if k in p_5m and (not bool(jnp.array_equal(out_v, orig))):
            n_projected_5m += 1
            s_vals = np.linalg.svd(np.asarray(out_v, dtype=np.float32), compute_uv=False)
            assert float(s_vals[0]) <= 2.0 + 1.0e-4, f"{k} s_max={s_vals[0]}"
            assert float(s_vals[-1]) >= 0.5 - 1.0e-4, f"{k} s_min={s_vals[-1]}"
            assert float(s_vals[0] / s_vals[-1]) <= 4.0 + 1.0e-3, f"{k} kappa too high"
    assert n_projected_5m == 35, (
        f"Expected 35 projected 5m_clean trunk 2D matrices, got {n_projected_5m}"
    )

    # Readouts, excluded belief./critic., embeddings, 1D norms, biases, and exact zero 2D stay bit-identical.
    for k_keep in (
        "scorer.w_out",
        "critic.w_in",
        "critic.w_rank4",
        "critic.w_hlgauss",
        "scorer.w_q_rank4",
        "scorer.w_q_rank4_opp",
        "scorer.w_q_pub_rank4",
        "belief.w_b1_seat",
        "belief.w_b1_red5",
        "belief.w_b2_wait",
        "belief.w_b2_danger",
        "stem.pos_emb",
        "event_gru.emb_table",
        "layers.0.b_graph",
        "scorer.w_zero_init",
    ):
        assert bool(jnp.array_equal(clipped[k_keep], aniso_p[k_keep])), (
            f"untouched leaf changed: {k_keep}"
        )
    s_huge = np.linalg.svd(
        np.asarray(clipped["layers.0.w_huge"], dtype=np.float32), compute_uv=False
    )
    assert float(s_huge[0]) <= 2.0 + 1.0e-4 and float(s_huge[-1]) >= 0.5 - 1.0e-4

    # 3. Trainer donated JIT hook: SingularClip before NaP preserves BOTH kappa<=4.0 AND exact NaP norm,
    # preserves S3 tying on belief.w_b1_red5, and skips dead PrivQ scorer.* under Pure-V.
    tiny_cfg = _tiny_actor_cfg()
    dev = jax.devices()[0]
    w_dim = 32
    r_dim = 8
    base_sl = rng.normal(0.0, 0.2, (r_dim, w_dim)).astype(np.float32)
    small_p = {
        "layers.0.w_qgkv": jnp.asarray(
            rng.normal(0.0, 1e-3, (64, w_dim))
            + 6.0 * rng.normal(0.0, 1.0, (64, 1)) @ rng.normal(0.0, 1.0, (1, w_dim)),
            dtype=jnp.float32,
        ),
        "belief.w_b1_red5": jnp.asarray(
            np.concatenate([base_sl, base_sl, base_sl], axis=0), dtype=jnp.float32
        ),
        "critic.w_in": jnp.asarray(rng.normal(0.0, 0.2, (w_dim, w_dim)), dtype=jnp.float32),
        "scorer.w_glob": jnp.asarray(rng.normal(0.0, 0.2, (w_dim, w_dim)), dtype=jnp.float32),
    }
    small_n = extract_frob_norms_jax(small_p)

    stub: Any = Hydra3TpuTrainer.__new__(Hydra3TpuTrainer)
    stub.actor_cfg = V72ModelConfig(**{**tiny_cfg.__dict__, "enable_s3_equiv": True})
    stub.privq_cfg = V72ModelConfig(**{**tiny_cfg.__dict__, "is_priv_qcritic": True})
    stub.rl_cfg = V72RlConfig(
        nap_every=1,
        singular_clip_every=1,
        singular_clip_cmax=2.0,
        b1_weight=0.10,
        b2_weight=0.0,
        skip_actor_value_head=True,
        use_q_boost=False,
        q_rk4_weight=0.0,
        q_mse_weight=0.0,
    )
    stub._sharding = jax.sharding.SingleDeviceSharding(dev)
    stub._nap_project_actor_fn = None
    stub._nap_project_privq_fn = None
    stub._singular_clip_actor_fn = None
    stub._singular_clip_privq_fn = None

    sclip_a = Hydra3TpuTrainer._get_singular_clip_fn(stub, is_privq=False)
    nap_a = Hydra3TpuTrainer._get_nap_project_fn(stub, is_privq=False)
    out_sc = sclip_a({k: jnp.array(v, copy=True) for k, v in small_p.items()})
    out_both = nap_a(out_sc, small_n)
    s_qgkv = np.linalg.svd(
        np.asarray(out_both["layers.0.w_qgkv"], dtype=np.float32), compute_uv=False
    )
    assert float(s_qgkv[0] / s_qgkv[-1]) <= 4.0 + 1.0e-3
    assert (
        abs(
            float(safe_frob_norm_jax(out_both["layers.0.w_qgkv"]))
            / float(small_n["layers.0.w_qgkv"])
            - 1.0
        )
        < 1.0e-5
    )
    r5 = out_both["belief.w_b1_red5"]
    assert bool(jnp.array_equal(r5[:r_dim], r5[r_dim : 2 * r_dim]))
    assert bool(jnp.array_equal(r5[:r_dim], r5[2 * r_dim : 3 * r_dim]))
    assert bool(jnp.array_equal(out_both["critic.w_in"], small_p["critic.w_in"]))

    sclip_q = Hydra3TpuTrainer._get_singular_clip_fn(stub, is_privq=True)
    out_q = sclip_q({k: jnp.array(v, copy=True) for k, v in small_p.items()})
    assert bool(jnp.array_equal(out_q["scorer.w_glob"], small_p["scorer.w_glob"]))


def main() -> None:
    test_config_and_cli_defaults_and_validation()
    test_cispo_default_off_parity_gradient_identity_and_dr()
    test_split_clip_frac_low_and_high_telemetry_consistency()
    test_nap_readout_keys_exclude_prefixes_and_trainer_state_roundtrip()
    test_decoupled_gae_lambda_critic_and_pure_zerorl_safety_guards()
    test_wave135c_hostile_audit_regressions()
    test_singular_clip_default_off_5m_clean_kappa_and_trainer_hook()
    print("PASS test_stage1_zeroparam_rl: all 7 Stage-1 unit tests passed")


if __name__ == "__main__":
    main()
